"""
Trainer of the self-supervised task: the loaders of the 'labels.json' manifests keeping every image, the two random
views of every training and validation image drawn on the device before the forward pass by the data augmentation with
the self-supervised strengths (DataAugmenter.create_views of Data.data_augmentation), the loss and batch metrics of the
method (SimCLR or Barlow Twins) tracked on every batch, and the evaluation of the representations of the checkpoints on
the test split (k-nearest neighbour classification of the labelled test images by a fixed sample of labelled training
images, encoded with the evaluated weights, effective rank and standard deviation of the representations). With the
DINO method, the step also draws the local views and the token masks, asks the moving average of the weights, the
teacher, for the targets of the student (run_dino_forward_pass), weights the losses for the iteration
(get_loss_weights), clips the gradients of the backbone and of each head and leaves the prototype layers unchanged
during the first iterations (apply_optimizer_step). Once its Gram anchoring has started, the step also compares the
patch similarities of the student with those of the Gram teacher, a frozen copy of the backbone of the teacher kept
by the trainer, refreshed from the teacher (refresh_gram_teacher) and saved in the checkpoints. The rates
read by a person (the k-NN metrics of the report and the positive pair accuracy of the SimCLR console summary) are
written as percentages ("94.03 %"), while class_metrics.csv, TensorBoard and the checkpoint selection keep them between
0 and 1; the effective rank, the standard deviations, the correlations of Barlow Twins and the cosine similarity of the
sample images keep their values. Registered for the "self_supervised" task; the backbone it trains then initialises
the other tasks through 'Backbone.pretrained'.
"""

import copy
import numpy as np
import os
import random
import torch

from collections import Counter
from pathlib import Path
from torch.nn import functional as torch_functional
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Any, Dict, Iterable, List, Optional, Tuple

from vision_training.core.contracts import (IGNORED_LABEL_INDEX, LOSS_KEY_SUFFIX, SAMPLE_IDENTIFIERS_KEY,
                                            EvaluationResults, SelfSupervisedBatch)
from vision_training.data.augmentations import MULTI_CROP_GLOBAL_AREA_RANGE, NUMBER_VIEWS, AugmentationReport
from vision_training.data.grouped_batch_sampler import GroupedBatchSampler
from vision_training.data.label_mapping import get_class_names
from vision_training.data.loaders import build_native_loader, get_classification_dataloaders
from vision_training.data.manifest_cache import read_manifest
from vision_training.data.split_description import count_split_samples
from vision_training.data.token_masks import draw_token_masks
from vision_training.evaluation.classification.class_metrics_report import (build_class_metric_scalars,
                                                                             build_class_metrics_rows,
                                                                             build_class_metrics_table)
from vision_training.evaluation.classification.classification_metrics import (MAXIMUM_DENSE_CONFUSION_CLASSES,
                                                                              compute_confusion_matrix,
                                                                              compute_metrics_from_confusion_matrix)
from vision_training.evaluation.evaluation_report import write_class_metrics_file
from vision_training.evaluation.recall_intervals import (CLOPPER_PEARSON_DESCRIPTION, build_recall_interval_table,
                                                         compute_clopper_pearson_intervals)
from vision_training.evaluation.self_supervised.representation_metrics import (compute_effective_rank,
                                                                               compute_nearest_neighbour_predictions,
                                                                               select_reference_samples)
from vision_training.losses.self_supervised_losses import (compute_embedding_standard_deviation,
                                                            compute_patch_similarities)
from vision_training.models.model_registry import TASK_MODEL_CLASSES
from vision_training.models.task_model import TaskModel
from vision_training.trainers.base_trainer import AVERAGED_WEIGHTS_LABEL, BaseTrainer, TrainingStopError
from vision_training.trainers.checkpointing import (EXPONENTIAL_MOVING_AVERAGE_STATE_KEY, GRAM_TEACHER_STATE_KEY,
                                                    get_checkpoint_file, load_checkpoint)
from vision_training.trainers.dino_schedules import (GRADIENT_CLIPPING_NORM, compute_dino_loss_weights,
                                                     compute_ramped_weight, compute_teacher_temperature,
                                                     count_gram_teacher_updates)
from vision_training.trainers.weight_averaging import AVERAGED_MODEL_STATE_KEY
from vision_training.utilities.os_utilities import print_color
from vision_training.utilities.tensor_utilities import fork_random_state
from vision_training.utilities.visualization import (ViewerWindow, add_caption_bar, build_batch_mosaic,
                                                     convert_image_to_array, draw_patch_similarity_maps,
                                                     show_viewer_windows, view_input_data)

# Metrics tracked on every training and validation batch for each self-supervised method, with their display names
METHOD_TRACKED_METRICS = {"simclr": {"total_loss": "Total Loss", "info_nce_loss": "InfoNCE Loss",
                                     "positive_pair_accuracy": "Positive Pair Accuracy",
                                     "embedding_standard_deviation": "Embedding Standard Deviation"},
                          "barlow_twins": {"total_loss": "Total Loss", "barlow_twins_loss": "Barlow Twins Loss",
                                           "cross_correlation_diagonal": "Diagonal Correlation",
                                           "cross_correlation_off_diagonal": "Off-Diagonal Correlation",
                                           "embedding_standard_deviation": "Embedding Standard Deviation"},
                          "dino": {"total_loss": "Total Loss", "dino_global_loss": "DINO Global Loss",
                                   "dino_local_loss": "DINO Local Loss", "ibot_loss": "iBOT Loss",
                                   "koleo_loss": "KoLeo Loss",
                                   "image_token_standard_deviation": "Image Token Standard Deviation"}}

# Tracked metrics of every method written as percentages in the console summary: the positive pair accuracy of SimCLR
# is a rate, while the correlations of Barlow Twins, the standard deviations and the losses of DINO are not
METHOD_PERCENT_TRACKED_METRICS = {"simclr": ["positive_pair_accuracy"], "barlow_twins": [], "dino": []}

# Largest number of local views of the DINO method shown for an image by the input viewer and the input samples of a
# training launch, next to its two global views
MAXIMUM_DISPLAYED_LOCAL_VIEWS = 2

# Display name of the Gram loss, tracked by the DINO runs whose Gram anchoring is activated
GRAM_LOSS_DISPLAY_NAME = "Gram Loss"

# Positions of the final feature map whose patch similarities the sample images of a DINO evaluation draw, as
# shares of its height and of its width: three positions on its diagonal
PATCH_SIMILARITY_REFERENCE_SHARES = (0.25, 0.5, 0.75)

# Names of the per-class table and of the per-class recall table of the k-nearest neighbour classification, worst
# classes first
NEAREST_NEIGHBOUR_TABLE_TITLE = "Per Class k-NN Metrics"
NEAREST_NEIGHBOUR_RECALL_TABLE_TITLE = "Per Class k-NN Recall"

# Caption of an image without mapped category in the sample images and the input viewer
UNLABELLED_CAPTION = "unlabelled"

# Title of the window of the batch mosaic of the input viewer
BATCH_WINDOW_TITLE = "Training Batch"

# Offset of the seed of the views of every sample image, added to its sample identifier, so that every evaluation and
# both the trained and the averaged weights compare the same two views of an image
SAMPLE_VIEWS_SEED = 20_000


class SelfSupervisedTrainer(BaseTrainer):
    """
    Trainer of the self-supervised task: the backbone, the global pooling and the projection head learn from two random
    views of every image, pulled together by the loss of 'ProjectionHead.method'. The views are drawn by the data
    augmentation ('Data.data_augmentation', with the stronger SELF_SUPERVISED_AUGMENTATION_STRENGTHS) in the forward
    pass of the training and the validation batches alike, the validation loss needing views too. Every evaluated
    checkpoint is scored without training any classifier: its representations classify the labelled test images by their
    nearest neighbours among the reference images, a fixed sample of labelled training images encoded with the same
    weights at every evaluation (accuracy, balanced accuracy, macro F1 and per-class metrics), and their effective rank
    and standard deviation watch the collapse, the only metrics of a test split without labels.
    """

    TASK_NAME = "self_supervised"

    # The training loader leaves out the last incomplete batch (see get_classification_dataloaders), the losses
    # comparing the samples of a full batch
    DROPS_LAST_TRAINING_BATCH = True

    # The data augmentation draws the two views of every image, with the self-supervised strengths
    SELF_SUPERVISED_AUGMENTATION = True

    # The input samples of the validation split are drawn as views too, its passes drawing the views of every image
    AUGMENTED_INPUT_SPLITS = ["Training", "Validation"]

    def __init__(self, experiment_configuration: Dict[str, Any], model_configuration: Dict[str, Any],
                 configuration_path: str | Path) -> None:
        """
        Reads the self-supervised settings used by the hooks, prepares the training run through the general trainer,
        which builds the data augmentation drawing the views, then chooses the reference images of the k-nearest
        neighbour evaluation among the training images (build_reference_dataloader).

        Args:
            experiment_configuration (Dict[str, Any]): The processed 'ExperimentConfiguration' section.
            model_configuration (Dict[str, Any]): The processed model sections (Data, Backbone, ProjectionHead).
            configuration_path (str | Path): The file path to the original YAML configuration used for this run.
        """
        # Method of the run, giving its tracked metrics, the number of neighbours voting in the evaluation and the
        # largest number of reference images of a class they are chosen among
        self.method = model_configuration["ProjectionHead"]["method"]

        # Settings of the DINO method, the iteration of the training step giving its schedules (the first one until
        # a step runs), and the starting weights of its prototype layers while they are kept unchanged
        self.dino_configuration = model_configuration["ProjectionHead"]["dino"]
        self.current_iteration = 1
        self.frozen_prototype_weights = None

        # Gram anchoring of the DINO method: its settings, the Gram teacher, a frozen copy of the backbone of the
        # teacher built when the anchoring starts or read from a checkpoint, the number of its refreshes, and the
        # last iteration whose step moved the teacher (the iteration of the checkpoint for a resumed run)
        self.gram_configuration = self.dino_configuration["gram_anchoring"]
        self.gram_teacher = None
        self.gram_teacher_updates = 0
        self.last_stepped_iteration = 0
        self.number_neighbours = experiment_configuration["evaluation"]["number_neighbours"]
        self.number_reference_images_per_class = experiment_configuration["evaluation"][
            "number_reference_images_per_class"]
        super().__init__(experiment_configuration=experiment_configuration, model_configuration=model_configuration,
                         configuration_path=configuration_path)
        self.reference_dataloader, self.reference_notes = self.build_reference_dataloader()

    def build_reference_dataloader(self) -> Tuple[Optional[DataLoader], List[str]]:
        """
        Chooses the reference images of the k-nearest neighbour evaluation, the labelled training images that every
        labelled test image is compared with: at most 'evaluation.number_reference_images_per_class' images of every
        class, the same at every evaluation (select_reference_samples), read in their order without augmentation like
        the test images. Every class of the training split is kept, a class without labelled test image being a
        possible wrong prediction as for a classifier of every class, and a test class without labelled training image
        is announced, its test images never being classified correctly. Nothing is chosen without classes or without
        labelled test image, the k-NN being then skipped.

        Returns:
            Tuple[Optional[DataLoader], List[str]]: The loader of the reference images (None without k-NN), and the
                notes describing them in the report of every evaluation.

        Raises:
            ValueError: If the test split holds labelled images but the training split none, the k-NN having then no
                reference image to compare them with.
        """
        test_classes = {sample["class_indices"][0] for sample in self.test_dataloader.dataset.samples
                        if len(sample["class_indices"]) == 1}
        if not self.class_names or not test_classes:
            return None, []

        # Reference images of every class of the training split, none for a training split without labels
        training_dataset = self.train_dataloader.dataset
        reference_samples = select_reference_samples(
            samples=training_dataset.samples, number_images_per_class=self.number_reference_images_per_class)
        if not reference_samples:
            raise ValueError(f"The k-nearest neighbour evaluation compares the labelled test images with labelled "
                             f"training images, but the training split "
                             f"({self.experiment_configuration['train_data_folder']}) holds none: label some training "
                             f"images, or give the test split no labels for an evaluation by the effective rank only.")
        reference_classes = {sample["class_indices"][0] for sample in reference_samples}

        # Test classes the reference images cannot predict, and reference classes without labelled test image
        notes = [f"k-NN : {self.number_neighbours} neighbours among {len(reference_samples)} labelled training "
                 f"images of {len(reference_classes)} classes ({self.number_reference_images_per_class} per class at "
                 f"most)"]
        missing_test_classes = sorted(test_classes - reference_classes)
        if missing_test_classes:
            missing_class_names = ", ".join(self.class_names[class_index] for class_index in missing_test_classes[:10])
            warning = (f"k-NN : {len(missing_test_classes)} test classes without labelled training image, their test "
                       f"images never classified correctly ({missing_class_names}"
                       f"{', ...' if len(missing_test_classes) > 10 else ''})")
            print_color(color="yellow", output=warning)
            notes.append(warning)
        number_distractor_classes = len(reference_classes - test_classes)
        if number_distractor_classes:
            notes.append(f"k-NN : {number_distractor_classes} training classes without labelled test image, kept as "
                         f"possible predictions")

        # Loader of the reference images in their order, encoded like the test images at every evaluation
        reference_dataset = training_dataset.select_samples(samples=reference_samples)
        return build_native_loader(dataset=reference_dataset, batch_size=self.batch_size, shuffle=False), notes

    def list_dataloaders(self) -> List[Iterable]:
        """
        Lists the training, validation and test loaders and the loader of the reference images of the k-nearest
        neighbour evaluation, so that the workers of every one stop at the end of the training.

        Returns:
            List[Iterable]: The loaders of the trainer.
        """
        reference_loaders = [] if self.reference_dataloader is None else [self.reference_dataloader]
        return super().list_dataloaders() + reference_loaders

    def encode_reference_images(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encodes the reference images of the k-nearest neighbour evaluation with the weights being evaluated (the
        trained ones, or the averaged ones within use_averaged_weights), through predict_batch and within the
        evaluation context like the test images, so that both are pooled the same way and without augmentation.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The [M, F] representations of the reference images, on the CPU, and their
                [M] class indices.
        """
        # Representations and classes of every batch of reference images, encoded like a test batch
        representations, labels = [], []
        weights_description = f" ({AVERAGED_WEIGHTS_LABEL})" if self.evaluating_averaged_weights else ""
        with self.evaluation_context(), torch.no_grad():
            for reference_batch in tqdm(self.reference_dataloader, total=len(self.reference_dataloader),
                                        desc=f"k-NN Reference Images{weights_description}"):
                reference_batch = self.prepare_batch(batch=reference_batch)
                predictions = self.predict_batch(batch=reference_batch)
                representations.append(predictions["representations"].detach().float().cpu())
                labels.append(reference_batch["labels"].detach().cpu())
        return torch.cat(tensors=representations, dim=0), torch.cat(tensors=labels, dim=0)

    def build_dataloaders(self) -> Tuple[Iterable, Optional[Iterable], Iterable]:
        """
        Builds the loaders of the three splits from their classification manifests, every image being kept and the
        training and validation batches full, and names the classes of the k-nearest neighbour evaluation after the
        categories of the three manifests, so that a class absent from the test manifest keeps its category name. The
        validation manifest is read for its categories alone when its loader is not built (builds_validation_loader),
        so that the class names never depend on the validation of the run.

        Returns:
            Tuple[Iterable, Optional[Iterable], Iterable]: The training, validation (None when it is not
                built) and test loaders.
        """
        loaders = get_classification_dataloaders(experiment_configuration=self.experiment_configuration,
                                                 model_configuration=self.model_configuration,
                                                 batch_size=self.batch_size, self_supervised=True,
                                                 build_validation_loader=self.builds_validation_loader)

        # Categories of the three manifests, the validation one read from its manifest without a validation loader
        split_categories = []
        for loader in loaders:
            if loader is None:
                validation_labels_file = os.path.join(str(self.experiment_configuration["validation_data_folder"]),
                                                      "labels.json")
                split_categories.append(read_manifest(labels_path=validation_labels_file)["categories"])
            else:
                split_categories.append(loader.dataset.categories)

        # Categories by identifier, the first split naming a category giving its name
        merged_categories = {}
        for categories in split_categories:
            for category in categories:
                merged_categories.setdefault(category["id"], category)
        class_names = get_class_names(categories=list(merged_categories.values()),
                                      label_dictionary=self.model_configuration["Data"]["label_dictionary"])
        self.class_names = [class_names[class_index] for class_index in range(len(class_names))]
        return loaders

    def list_class_names(self) -> Optional[List[str]]:
        """
        Gives the class names of the k-nearest neighbour evaluation for the record of the data of the run, None for a
        dataset without classes.

        Returns:
            Optional[List[str]]: The class names, in class index order, or None.
        """
        return self.class_names if self.class_names else None

    def build_model(self) -> TaskModel:
        """
        Builds the self-supervised model of the task from the model registry.

        Returns:
            TaskModel: The untrained model.
        """
        return TASK_MODEL_CLASSES[self.TASK_NAME](configuration=self.model_configuration, device=self.device,
                                                  dtype=self.dtype)

    def get_tracked_metrics(self) -> Dict[str, str]:
        """
        Lists the loss and the batch metrics of the method of the run, tracked on every training and validation batch,
        without the DINO loss of the local views for a DINO run drawing none, and with the Gram loss, after the
        other losses, for a DINO run whose Gram anchoring is activated.

        Returns:
            Dict[str, str]: The display name of every tracked metric.
        """
        tracked_metrics = dict(METHOD_TRACKED_METRICS[self.method])
        if self.method != "dino":
            return tracked_metrics
        if self.dino_configuration["number_local_views"] == 0:
            del tracked_metrics["dino_local_loss"]

        # Gram loss written after the KoLeo loss, before the standard deviation of the image tokens
        if self.gram_configuration["activated"]:
            standard_deviation_name = tracked_metrics.pop("image_token_standard_deviation")
            tracked_metrics.update({"gram_loss": GRAM_LOSS_DISPLAY_NAME,
                                    "image_token_standard_deviation": standard_deviation_name})
        return tracked_metrics

    def get_loss_weights(self) -> Optional[Dict[str, float]]:
        """
        Gives the weight of every loss of the DINO method in the total loss of the current iteration
        (compute_dino_loss_weights), read again at every training step (run_training_step); every loss of the other
        methods counts once. With the Gram anchoring activated, the Gram loss weighs 0 up to
        'gram_anchoring.start_iteration', then rises to 'gram_anchoring.weight' while the DINO loss of the local
        views goes from 1 to 'gram_anchoring.local_loss_weight' (compute_ramped_weight).

        Returns:
            Optional[Dict[str, float]]: The weight of every loss output of the DINO method, or None for the other
                methods.
        """
        if self.method != "dino":
            return None
        number_local_views = self.dino_configuration["number_local_views"]
        if not self.gram_configuration["activated"]:
            return compute_dino_loss_weights(number_local_views=number_local_views)

        # Weights moving to their values of the Gram anchoring once it has started
        start_iteration = self.gram_configuration["start_iteration"]
        return compute_dino_loss_weights(
            number_local_views=number_local_views,
            local_loss_weight=compute_ramped_weight(
                iteration=self.current_iteration, start_iteration=start_iteration, starting_weight=1.0,
                final_weight=self.gram_configuration["local_loss_weight"]),
            gram_loss_weight=compute_ramped_weight(
                iteration=self.current_iteration, start_iteration=start_iteration, starting_weight=0.0,
                final_weight=self.gram_configuration["weight"]))

    def run_training_step(self, batch: Dict[str, Any], iteration: int,
                          tracker_dictionary: Optional[Dict[str, Any]]) -> torch.Tensor:
        """
        Runs one training step (BaseTrainer.run_training_step), the DINO method first reading the schedules of the
        iteration: the iteration is kept for the teacher temperature of the forward pass, and the weights of its
        losses are read for it.

        Args:
            batch (Dict[str, Any]): The batch yielded by the training loader.
            iteration (int): The training iteration.
            tracker_dictionary (Optional[Dict[str, Any]]): The training trackers of the interval, or None to track
                nothing.

        Returns:
            torch.Tensor: The total training loss of the batch.
        """
        if self.method == "dino":
            self.current_iteration = iteration
            self.loss_weights = self.get_loss_weights()
        return super().run_training_step(batch=batch, iteration=iteration, tracker_dictionary=tracker_dictionary)

    def apply_optimizer_step(self, iteration: int) -> None:
        """
        Applies the gradients of a training step. For the DINO method, the gradients of the backbone and of each head
        are first clipped to GRADIENT_CLIPPING_NORM, each group on its own as in DINOv2, and during the first
        'ProjectionHead.dino.prototype_freeze_iterations' iterations the prototypes of both heads (the weights of
        their prototype layers and their scales) are put back to their starting values after the step, as a learning
        rate of 0 would leave them: the targets of the teacher are not reliable yet, and prototypes following them
        early can collapse.

        Args:
            iteration (int): The training iteration.
        """
        if self.method != "dino":
            super().apply_optimizer_step(iteration=iteration)
            return

        # Gradient norm of the backbone and of each head clipped on its own
        for parameters in self.model.list_gradient_clipping_groups():
            torch.nn.utils.clip_grad_norm_(parameters=parameters, max_norm=GRADIENT_CLIPPING_NORM)

        # Past the first iterations, every layer follows its gradients
        if iteration > self.dino_configuration["prototype_freeze_iterations"]:
            self.frozen_prototype_weights = None
            super().apply_optimizer_step(iteration=iteration)
            return

        # Starting values of the prototypes, copied once and put back after every step of the first iterations
        prototype_parameters = self.model.list_prototype_parameters()
        if self.frozen_prototype_weights is None:
            self.frozen_prototype_weights = [parameter.detach().clone() for parameter in prototype_parameters]
        super().apply_optimizer_step(iteration=iteration)
        with torch.no_grad():
            for parameter, starting_value in zip(prototype_parameters, self.frozen_prototype_weights):
                parameter.copy_(starting_value)

    def get_percent_tracked_metrics(self) -> List[str]:
        """
        Lists the tracked batch metrics of the method of the run written as percentages in the console summary
        ("94.03 %", changes "+0.52 %"): the positive pair accuracy of SimCLR, none for Barlow Twins, whose
        correlations stay with 4 decimals like the losses and the embedding standard deviation.

        Returns:
            List[str]: The tracked keys written as percentages.
        """
        return METHOD_PERCENT_TRACKED_METRICS[self.method]

    def describe_split(self, split_data_folder: Path) -> Tuple[int, str]:
        """
        Counts the images and categories of a split from its labels.json manifest.

        Args:
            split_data_folder (Path): The root folder of the split.

        Returns:
            Tuple[int, str]: The number of images and their description with the number of categories.
        """
        number_samples, number_categories = count_split_samples(split_data_folder=split_data_folder)
        return number_samples, f"{number_samples} images, {number_categories} categories"

    def prepare_batch(self, batch: Dict[str, Any]) -> SelfSupervisedBatch:
        """
        Moves the images and labels of a batch to the device, the images in the precision of the model and the labels
        as int64 class indices.

        Args:
            batch (Dict[str, Any]): The batch dictionary yielded by a self-supervised loader.

        Returns:
            SelfSupervisedBatch: The batch ready for the views and the model.
        """
        return {**batch, "images": batch["images"].to(device=self.device, dtype=self.dtype),
                "labels": batch["labels"].to(device=self.device, dtype=torch.int64)}

    def augment_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Leaves the training batch unchanged: the two random views of every image are drawn in forward_pass, for the
        training and the validation batches alike.

        Args:
            batch (Dict[str, Any]): The training batch.

        Returns:
            Dict[str, Any]: The same batch.
        """
        return batch

    def augment_input_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Draws the two views of the images of a batch shown by the input viewer or drawn as the input samples of a
        training launch, as forward_pass draws them for the training and validation batches
        (DataAugmenter.create_views), and keeps them with the augmentations drawn for them for build_input_windows.
        The DINO method draws its two global views and its local views (draw_dino_views), the first
        MAXIMUM_DISPLAYED_LOCAL_VIEWS local views being kept after the global ones.

        Args:
            batch (Dict[str, Any]): The training or validation batch.

        Returns:
            Dict[str, Any]: The batch with its 'views', the [B, 3, H, W] first and second views, then the
                [B, 3, h, w] kept local views of the DINO method, and their 'view_reports', the augmentation report of
                every image for each view.
        """
        if self.method == "dino":
            global_views, local_views, global_reports, local_reports = self.draw_dino_views(batch=batch)
            number_images = batch["images"].shape[0]
            displayed_local_views = [] if local_views is None else list(local_views.unflatten(
                dim=0, sizes=(-1, number_images))[:MAXIMUM_DISPLAYED_LOCAL_VIEWS])
            return {**batch, "views": list(global_views.unflatten(dim=0, sizes=(-1, number_images))) +
                    displayed_local_views,
                    "view_reports": global_reports + local_reports[:MAXIMUM_DISPLAYED_LOCAL_VIEWS]}
        first_views, second_views, first_reports, second_reports = self.data_augmenter.create_views(
            images=batch["images"], image_windows=batch["image_windows"])
        return {**batch, "views": [first_views, second_views], "view_reports": [first_reports, second_reports]}

    def draw_dino_views(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Optional[torch.Tensor],
                                                               List[List[AugmentationReport]],
                                                               List[List[AugmentationReport]]]:
        """
        Draws the views of the DINO method for the images of a batch, in float32 even within the mixed precision
        autocast: the two global views, random resized crops of MULTI_CROP_GLOBAL_AREA_RANGE of the image at the input
        size, which the teacher and the student see, and the 'ProjectionHead.dino.number_local_views' local views,
        smaller crops at 'local_view_size', which the student alone sees (DataAugmenter.create_local_views).

        Args:
            batch (Dict[str, Any]): The prepared batch.

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor], List[List[AugmentationReport]],
            List[List[AugmentationReport]]]: The [2 * B, 3, H, W] global views, every first view then every second
                view, the [L * B, 3, h, w] local views, every first local view first (None without local views), and
                the augmentation reports of every image for each global view and for each local view.
        """
        first_views, second_views, first_reports, second_reports = self.data_augmenter.create_views(
            images=batch["images"], image_windows=batch["image_windows"],
            crop_area_range=MULTI_CROP_GLOBAL_AREA_RANGE)
        global_views = torch.cat(tensors=[first_views, second_views], dim=0)

        # Local views of every image, none for a run comparing the global views only
        local_views, local_reports = None, []
        if self.dino_configuration["number_local_views"] > 0:
            local_views, local_reports = self.data_augmenter.create_local_views(
                images=batch["images"], image_windows=batch["image_windows"],
                number_views=self.dino_configuration["number_local_views"],
                view_size=self.dino_configuration["local_view_size"])
            local_views = local_views.flatten(start_dim=0, end_dim=1)
        return global_views, local_views, [first_reports, second_reports], local_reports

    def run_dino_forward_pass(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs the forward pass of the DINO method on a training or validation batch: the views are drawn
        (draw_dino_views), positions of the final feature map are hidden in half of the global views
        (draw_token_masks), the teacher, the moving average of the weights kept in evaluation mode, gives its targets
        for the whole global views at the teacher temperature of the iteration, without gradient, and the trained
        model, the student, returns its losses against them (SelfSupervisedModel.compute_dino_losses). With the
        Gram anchoring activated, the patch tokens the Gram loss compares the student with are added
        (compute_gram_patch_tokens), the student being trained on the Gram loss only when it weighs in the total
        loss.

        Args:
            batch (Dict[str, Any]): The prepared batch.

        Returns:
            Dict[str, Any]: The losses of the DINO method and the standard deviation of the image tokens.
        """
        global_views, local_views, _, _ = self.draw_dino_views(batch=batch)

        # Positions of the final feature map hidden from the student
        token_grid_size = self.model.token_grid_size
        token_masks = draw_token_masks(number_views=global_views.shape[0], grid_height=token_grid_size,
                                       grid_width=token_grid_size).to(device=self.device)

        # Targets of the teacher on the whole global views, sharper during the warm-up of its temperature
        teacher_temperature = compute_teacher_temperature(
            iteration=self.current_iteration,
            warmup_iterations=self.dino_configuration["teacher_temperature_warmup_iterations"])
        teacher_targets = self.exponential_moving_average.averaged_model.compute_teacher_targets(
            global_views=global_views, token_masks=token_masks, temperature=teacher_temperature)
        # Patch tokens the patch similarities of the student are compared with, for a run with Gram anchoring
        gram_patch_tokens, train_gram_loss = None, False
        if self.gram_configuration["activated"]:
            gram_patch_tokens = self.compute_gram_patch_tokens(global_views=global_views,
                                                               teacher_patch_tokens=teacher_targets[
                                                                   "patch_tokens"])
            train_gram_loss = self.loss_weights["gram_loss"] > 0.0
        return self.training_model(method_name="compute_dino_losses", global_views=global_views,
                                   local_views=local_views, token_masks=token_masks,
                                   image_targets=teacher_targets["image_targets"],
                                   patch_targets=teacher_targets["patch_targets"],
                                   gram_patch_tokens=gram_patch_tokens, train_gram_loss=train_gram_loss)

    @torch.no_grad()
    def compute_gram_patch_tokens(self, global_views: torch.Tensor,
                                  teacher_patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Gives the patch tokens the Gram loss of a step compares the patch tokens of the student with. Up to
        'gram_anchoring.start_iteration' they are those of the teacher of the step, the Gram loss being then only
        measured; from the next iteration on they are those of the Gram teacher, built at the first of these
        steps (build_gram_teacher), on the whole global views, enlarged by 'teacher_resolution_factor' with its
        final feature map resized back to the grid of the student by a bicubic interpolation, as the DINOv3
        refinement recipe does.

        Args:
            global_views (torch.Tensor): The [2 * N, 3, H, W] global views of the batch.
            teacher_patch_tokens (torch.Tensor): The [2 * N, h * w, C] patch tokens of the teacher of the step on
                the whole global views.

        Returns:
            torch.Tensor: The [2 * N, h * w, C] patch tokens the student is compared with, without gradient.
        """
        if self.current_iteration <= self.gram_configuration["start_iteration"]:
            return teacher_patch_tokens
        if self.gram_teacher is None:
            self.build_gram_teacher()

        # Whole global views at the size of the student, or enlarged for the Gram teacher
        resolution_factor = self.gram_configuration["teacher_resolution_factor"]
        teacher_views = global_views
        if resolution_factor > 1:
            teacher_views = torch_functional.interpolate(input=global_views, scale_factor=float(resolution_factor),
                                                         mode="bilinear", align_corners=False)
        final_feature_map, _ = self.gram_teacher(input_tensor=teacher_views)

        # Final feature map of the enlarged views brought back to the grid of the student
        if resolution_factor > 1:
            final_feature_map = torch_functional.interpolate(
                input=final_feature_map.float(), size=(self.model.token_grid_size, self.model.token_grid_size),
                mode="bicubic", align_corners=False)
        return final_feature_map.flatten(start_dim=2).transpose(dim0=1, dim1=2)

    def build_gram_teacher(self) -> None:
        """
        Builds the Gram teacher of the DINO method at the first training step after
        'gram_anchoring.start_iteration': a frozen copy, in evaluation mode, of the backbone of the teacher as the
        start iteration left it, or of the teacher saved in the checkpoint of 'gram_anchoring.teacher_iteration'
        of the run (read_teacher_backbone_state). A run resumed from a checkpoint of the start iteration builds
        the same Gram teacher, its teacher being restored first, and a step skipped by the training loop around
        the start only delays the build, the teacher not having moved since.

        Raises:
            TrainingStopError: If the teacher moved after the start of the anchoring: the run resumed from a
                later checkpoint holding no Gram teacher (the anchoring was activated, or its start moved back,
                after it was saved), which no later iteration can repair.
        """
        start_iteration = self.gram_configuration["start_iteration"]
        if self.last_stepped_iteration > start_iteration:
            raise TrainingStopError(
                f"The Gram anchoring of this run starts after iteration {start_iteration} "
                f"('ProjectionHead.dino.gram_anchoring.start_iteration'), but the run resumed from its "
                f"checkpoint of iteration {self.last_stepped_iteration}, which holds no Gram teacher. To start "
                f"the anchoring from that checkpoint, set 'start_iteration' to {self.last_stepped_iteration}.")

        # Frozen copy of the backbone of the teacher, with its weights of an earlier checkpoint when one is named
        gram_teacher = copy.deepcopy(self.exponential_moving_average.averaged_model.backbone)
        teacher_iteration = self.gram_configuration["teacher_iteration"]
        if teacher_iteration is not None:
            gram_teacher.load_state_dict(state_dict=self.read_teacher_backbone_state(iteration=teacher_iteration))
        self.gram_teacher = gram_teacher.requires_grad_(requires_grad=False).eval()
        self.gram_teacher_updates = 0
        source_iteration = self.last_stepped_iteration if teacher_iteration is None else teacher_iteration
        print_color(color="green", output=f"Gram Anchoring Starts : The Gram Teacher Is The Teacher Of Iteration "
                                          f"{source_iteration}.")

    def read_teacher_backbone_state(self, iteration: int) -> Dict[str, torch.Tensor]:
        """
        Reads the weights of the backbone of the teacher, the moving average of the weights, saved in a checkpoint
        of the run, for the first Gram teacher of a run naming one ('gram_anchoring.teacher_iteration').

        Args:
            iteration (int): The iteration of the checkpoint.

        Returns:
            Dict[str, torch.Tensor]: The state of the backbone of the saved teacher, on the device of the run.

        Raises:
            TrainingStopError: If the run has no checkpoint of that iteration, or if the checkpoint holds no moving
                average of the weights.
        """
        checkpoint_file = get_checkpoint_file(weights_directory=self.weights_directory, iteration=iteration)
        if not checkpoint_file.is_file():
            raise TrainingStopError(
                f"'ProjectionHead.dino.gram_anchoring.teacher_iteration' ({iteration}) names no checkpoint of this "
                f"run: {checkpoint_file} does not exist. Name an iteration the run saved, or null for the teacher "
                f"of the start iteration.")
        checkpoint = load_checkpoint(weights_directory=self.weights_directory, iteration=iteration,
                                     device=self.device)
        if EXPONENTIAL_MOVING_AVERAGE_STATE_KEY not in checkpoint:
            raise TrainingStopError(f"The checkpoint of iteration {iteration} holds no moving average of the weights, "
                                    f"the teacher of the DINO method: it cannot give the first Gram teacher.")
        averaged_state = checkpoint[EXPONENTIAL_MOVING_AVERAGE_STATE_KEY][AVERAGED_MODEL_STATE_KEY]
        return {parameter_name.removeprefix("backbone."): parameter
                for parameter_name, parameter in averaged_state.items() if parameter_name.startswith("backbone.")}

    def step_optimizer(self, iteration: int) -> None:
        """
        Updates the model parameters and the moving average of the weights (BaseTrainer.step_optimizer), keeps
        the iteration as the last one that moved the teacher, then refreshes the Gram teacher of a DINO run from
        the updated teacher when the iteration calls for it.

        Args:
            iteration (int): The training iteration.
        """
        super().step_optimizer(iteration=iteration)
        self.last_stepped_iteration = iteration
        self.refresh_gram_teacher(iteration=iteration)

    def refresh_gram_teacher(self, iteration: int) -> None:
        """
        Replaces the Gram teacher by the teacher of the moment once a training step is done, every
        'gram_anchoring.update_interval' iterations after the start of the anchoring and at most
        'gram_anchoring.maximum_updates' times (count_gram_teacher_updates), as the DINOv3 refinement recipe
        does. The count only depends on the iteration, so a resumed run refreshes at the same iterations.

        Args:
            iteration (int): The training iteration just done.
        """
        if self.gram_teacher is None:
            return
        due_updates = count_gram_teacher_updates(iteration=iteration,
                                                 start_iteration=self.gram_configuration["start_iteration"],
                                                 update_interval=self.gram_configuration["update_interval"],
                                                 maximum_updates=self.gram_configuration["maximum_updates"])
        if due_updates <= self.gram_teacher_updates:
            return
        self.gram_teacher.load_state_dict(
            state_dict=self.exponential_moving_average.averaged_model.backbone.state_dict())
        self.gram_teacher_updates = due_updates
        print_color(color="green", output=f"Gram Teacher Refreshed From The Teacher Of Iteration {iteration} "
                                          f"(Refresh {due_updates} Of "
                                          f"{self.gram_configuration['maximum_updates']}).")

    def get_extra_checkpoint_state(self) -> Dict[str, Any]:
        """
        Gives the Gram teacher of a DINO run to its checkpoints once the Gram anchoring has started: the weights
        of its backbone and the number of its refreshes, which no other part of the checkpoint can give back.

        Returns:
            Dict[str, Any]: The state of the Gram teacher under GRAM_TEACHER_STATE_KEY, or nothing before the
                anchoring and for the other runs.
        """
        if self.gram_teacher is None:
            return {}
        return {GRAM_TEACHER_STATE_KEY: {"backbone_state": self.gram_teacher.state_dict(),
                                         "number_updates": self.gram_teacher_updates}}

    def load_extra_checkpoint_state(self, checkpoint: Dict[str, Any], iteration: int) -> None:
        """
        Restores the Gram teacher saved in a checkpoint of a DINO run, so that a resumed run keeps anchoring to the
        same teacher, and keeps the iteration of the checkpoint as the last one that moved the teacher. A
        checkpoint without Gram teacher leaves the run without one (build_gram_teacher decides
        at the next training step whether the anchoring can start from it), and the Gram teacher of a checkpoint
        is left out, with a note, when the run no longer activates the anchoring or starts it after that
        checkpoint ('start_iteration' moved later): the Gram teacher is then built again at the new start.

        Args:
            checkpoint (Dict[str, Any]): The loaded checkpoint.
            iteration (int): The iteration of the checkpoint.
        """
        self.gram_teacher, self.gram_teacher_updates, self.last_stepped_iteration = None, 0, iteration
        if GRAM_TEACHER_STATE_KEY not in checkpoint:
            return
        if self.method != "dino" or not self.gram_configuration["activated"]:
            print_color(color="yellow", output=f"The Checkpoint Of Iteration {iteration} Holds A Gram Teacher, "
                                               f"Left Out : The Gram Anchoring Is Not Activated.")
            return
        if iteration <= self.gram_configuration["start_iteration"]:
            print_color(color="yellow", output=f"The Checkpoint Of Iteration {iteration} Holds A Gram Teacher, "
                                               f"Left Out : The Gram Anchoring Now Starts After Iteration "
                                               f"{self.gram_configuration['start_iteration']}.")
            return

        # Frozen copy of the backbone of the teacher, given the saved weights of the Gram teacher
        gram_teacher_state = checkpoint[GRAM_TEACHER_STATE_KEY]
        gram_teacher = copy.deepcopy(self.exponential_moving_average.averaged_model.backbone)
        gram_teacher.load_state_dict(state_dict=gram_teacher_state["backbone_state"])
        self.gram_teacher = gram_teacher.requires_grad_(requires_grad=False).eval()
        self.gram_teacher_updates = int(gram_teacher_state["number_updates"])

    def forward_pass(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Draws the two random views of every image of a training or validation batch with the data augmentation
        (DataAugmenter.create_views, in float32 even within the mixed precision autocast), then runs the model on both
        views so that it returns the loss of the method. The DINO method has its own pass, with its teacher
        (run_dino_forward_pass).

        Args:
            batch (Dict[str, Any]): The prepared batch.

        Returns:
            Dict[str, Any]: The model outputs, with the loss and the batch metrics of the method.
        """
        if self.method == "dino":
            return self.run_dino_forward_pass(batch=batch)
        first_views, second_views, _, _ = self.data_augmenter.create_views(images=batch["images"],
                                                                          image_windows=batch["image_windows"])
        return self.training_model(input_tensor=first_views, second_view_tensor=second_views)

    def predict_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Encodes the test and reference images without views, as in deployment, into their representations only
        (SelfSupervisedModel.represent): the evaluation reads nothing else, so the projection head, up to 99 % of the
        weights of a Barlow Twins model, does not run.

        Args:
            batch (Dict[str, Any]): The prepared test batch.

        Returns:
            Dict[str, Any]: The [B, F] 'representations' of the images.
        """
        return {"representations": self.model.represent(images=batch["images"])}

    def compute_batch_metrics(self, batch: Dict[str, Any], model_outputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Gives the batch metrics of the method returned by the model with its loss (positive pair accuracy, diagonal and
        off-diagonal correlations, embedding or image token standard deviation), without any extra computation.

        Args:
            batch (Dict[str, Any]): The prepared batch.
            model_outputs (Dict[str, Any]): The model outputs.

        Returns:
            Dict[str, torch.Tensor]: The tracked batch metrics of the method.
        """
        return {metric_key: model_outputs[metric_key] for metric_key in self.tracked_metrics_mapping
                if metric_key in model_outputs and not metric_key.endswith(LOSS_KEY_SUFFIX)}

    def create_evaluation_accumulator(self, iteration: int) -> Dict[str, Any]:
        """
        Creates the lists of representations, labels and sample identifiers filled during the evaluation of the test
        split.

        Args:
            iteration (int): The training iteration of the evaluated checkpoint.

        Returns:
            Dict[str, Any]: The empty 'representations', 'labels' and 'sample_identifiers' lists.
        """
        return {"representations": [], "labels": [], "sample_identifiers": []}

    def accumulate_evaluation_batch(self, accumulator: Dict[str, Any], batch: Dict[str, Any],
                                    predictions: Dict[str, Any], sample_indices: List[int]) -> None:
        """
        Keeps the representations, the labels and the identifiers of the kept samples of a test batch on the CPU, the
        k-nearest neighbour evaluation comparing every labelled test image with the reference images once the split is
        encoded.

        Args:
            accumulator (Dict[str, Any]): The 'representations', 'labels' and 'sample_identifiers' lists, extended in
                place.
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The representations of the test images.
            sample_indices (List[int]): The indices of the samples to keep.
        """
        accumulator["representations"].append(predictions["representations"][sample_indices].detach().float().cpu())
        accumulator["labels"].append(batch["labels"][sample_indices].detach().cpu())
        accumulator["sample_identifiers"].append(batch[SAMPLE_IDENTIFIERS_KEY][sample_indices].detach().cpu())

    def compute_nearest_neighbour_results(self, representations: torch.Tensor, labels: torch.Tensor,
                                          evaluation_folder: Path) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """
        Classifies the labelled test images by their nearest neighbours among the reference images, encoded with the
        evaluated weights (encode_reference_images), and scores the classification like a classifier: accuracy,
        balanced accuracy, macro F1, and the precision, recall (with its exact confidence interval over the labelled
        test images of the class) and F1 of every class, saved in class_metrics.csv and shown in the per-class table,
        the per-class recall table and the scalars, the rates of both tables written as percentages ("94.03 %"). Above
        MAXIMUM_DENSE_CONFUSION_CLASSES classes (ImageNet-22k), the metrics come from the non-zero cells of the
        confusion matrix, which is never counted dense.

        Args:
            representations (torch.Tensor): The [N, F] representations of the labelled test images.
            labels (torch.Tensor): The [N] class indices of the labelled test images.
            evaluation_folder (Path): The evaluation folder of the checkpoint.

        Returns:
            Tuple[Dict[str, float], Dict[str, Any]]: The global k-NN metrics keyed by display name, and the per-class
                outputs: the 'tables' (the per-class table, then the per-class recall table), the 'class_scalars' and
                the 'class_metrics_path'.
        """
        # Votes of the reference images, encoded with the weights being evaluated, for every labelled test image
        number_classes = len(self.class_names)
        reference_representations, reference_labels = self.encode_reference_images()
        predicted_labels = compute_nearest_neighbour_predictions(
            query_representations=representations, reference_representations=reference_representations,
            reference_labels=reference_labels, number_neighbours=self.number_neighbours, number_classes=number_classes)
        # Metrics from the confusion matrix, its non-zero cells only above MAXIMUM_DENSE_CONFUSION_CLASSES classes
        confusion_matrix = compute_confusion_matrix(predicted_labels=predicted_labels, labels=labels,
                                                    number_classes=number_classes,
                                                    sparse=number_classes > MAXIMUM_DENSE_CONFUSION_CLASSES)
        class_metrics = compute_metrics_from_confusion_matrix(confusion_matrix=confusion_matrix)
        global_metrics = {"k-NN Accuracy": class_metrics["accuracy"],
                          "k-NN Balanced Accuracy": class_metrics["balanced_accuracy"],
                          "k-NN Macro F1": class_metrics["macro_f1"]}

        # Metrics of every class without thresholds, the exact interval of its recall over its labelled test images, in
        # the file, the tables (worst F1, then worst recall first, their rates written as percentages) and the
        # TensorBoard scalars
        class_metrics["recall_lower"], class_metrics["recall_upper"] = compute_clopper_pearson_intervals(
            true_positives=np.array(class_metrics["true_positives"]), trials=np.array(class_metrics["support"]))
        class_rows = build_class_metrics_rows(class_names=self.class_names, metrics=class_metrics)
        table = build_class_metrics_table(class_rows=class_rows, target_precision=None, support_column="Samples",
                                          title=NEAREST_NEIGHBOUR_TABLE_TITLE,
                                          legend_introduction=f"k-nearest neighbour classification "
                                                              f"({self.number_neighbours} neighbours) of the labelled "
                                                              f"test images by labelled training images. ",
                                          support_description="labelled test image", in_percent=True)
        recall_table = build_recall_interval_table(class_rows=class_rows, support_key="samples",
                                                   support_column="Samples", recall_columns=[("recall", "Recall")],
                                                   interval_description=CLOPPER_PEARSON_DESCRIPTION,
                                                   title=NEAREST_NEIGHBOUR_RECALL_TABLE_TITLE, in_percent=True)
        class_scalars = build_class_metric_scalars(class_names=self.class_names, metrics=class_metrics,
                                                   tag_prefix="k-NN ")
        class_metrics_path = write_class_metrics_file(class_rows=class_rows, evaluation_folder=evaluation_folder)
        return global_metrics, {"tables": [table, recall_table], "class_scalars": class_scalars,
                                "class_metrics_path": class_metrics_path}

    def compute_evaluation_results(self, accumulator: Dict[str, Any], iteration: int) -> EvaluationResults:
        """
        Scores the representations of the test split and organises them for the report: the k-nearest neighbour
        metrics of the labelled test images when there is at least one, the headline metric being then the k-NN
        accuracy, and the effective rank and standard deviation of the representations of every test image, the
        effective rank being the headline metric of a test split without labels. The per-class k-NN metrics are saved
        in class_metrics.csv in the evaluation folder of the checkpoint, '<run>/[Checkpoint_]Evaluation/Iteration_<n>/'.
        The k-NN metrics are rates written as percentages in the report ("94.03 %"), the effective rank and the
        standard deviation keeping 4 decimals.

        Args:
            accumulator (Dict[str, Any]): The representations and labels of the test split.
            iteration (int): The training iteration of the evaluated checkpoint.

        Returns:
            EvaluationResults: The results of the evaluation.
        """
        representations = torch.cat(tensors=accumulator["representations"], dim=0)
        labels = torch.cat(tensors=accumulator["labels"], dim=0)
        evaluation_folder = self.get_evaluation_folder(iteration=iteration)
        evaluation_folder.mkdir(parents=True, exist_ok=True)

        # Collapse metrics of the representations of every test image, labelled or not
        representation_metrics = {"Effective Rank": compute_effective_rank(representations=representations),
                                  "Representation Standard Deviation": float(compute_embedding_standard_deviation(
                                      embeddings=representations))}

        # k-nearest neighbour classification of the labelled test images, first in the report when it is computed
        labelled_mask = labels != IGNORED_LABEL_INDEX
        number_labelled_images = int(labelled_mask.sum())
        metrics, tables, class_scalars, files, percent_metrics = {}, [], {}, {}, []
        headline_metric = "Effective Rank"
        notes = [f"Labelled Test Images : {number_labelled_images} of {len(labels)}"]
        if self.reference_dataloader is not None and number_labelled_images > 0:
            metrics, class_outputs = self.compute_nearest_neighbour_results(
                representations=representations[labelled_mask], labels=labels[labelled_mask],
                evaluation_folder=evaluation_folder)
            tables.extend(class_outputs["tables"])
            class_scalars = class_outputs["class_scalars"]
            files["Class Metrics"] = class_outputs["class_metrics_path"]
            headline_metric = "k-NN Accuracy"
            notes.extend(self.reference_notes)

            # The k-NN metrics are rates, written as percentages, only listed when computed since the report refuses a
            # percent metric missing from the metrics
            percent_metrics = list(metrics)
        else:
            notes.append("k-NN : skipped, no labelled test image")
        metrics.update(representation_metrics)

        return {"evaluated_samples": f"{len(labels)} Test {self.SAMPLE_NAME}", "metrics": metrics, "notes": notes,
                "tables": tables, "scalars": dict(metrics), "class_scalars": class_scalars, "images": {},
                "files": files, "headline_metric": headline_metric, "percent_metrics": percent_metrics}

    def get_test_sample_classes(self) -> Dict[int, List[int]]:
        """
        Lists the class of every test image, so that the fixed test images drawn at every evaluation are spread over
        the classes, the unlabelled images forming their own group.

        Returns:
            Dict[int, List[int]]: The class indices of every test image, keyed by sample identifier.
        """
        return self.test_dataloader.dataset.get_sample_class_indices()

    def get_label_caption(self, label: torch.Tensor) -> str:
        """
        Names the class of an image for the captions of the sample images and the input viewer.

        Args:
            label (torch.Tensor): The class index of the image, IGNORED_LABEL_INDEX without mapped category.

        Returns:
            str: The class name, or 'unlabelled'.
        """
        class_index = int(label)
        return UNLABELLED_CAPTION if class_index == IGNORED_LABEL_INDEX else self.class_names[class_index]

    def build_sample_image(self, batch: Dict[str, Any], predictions: Dict[str, Any], sample_index: int) -> np.ndarray:
        """
        Draws a fixed test image for the sample images of the evaluation: the image next to two random views of it,
        captioned with its class and the cosine similarity of the representations of both views, which a backbone
        invariant to the views brings close to 1. The views are drawn from a seed of the image, in a copy of the random
        state that leaves the one of the training unchanged, so that every evaluation and both the trained and the
        averaged weights compare the same two views. The augmentation draws with Python's random module and the noise
        and the plasma maps with PyTorch, so both generators are seeded and both training states restored. A DINO
        run adds a second row under them, the patch similarities of the image (build_patch_similarity_row).

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The representations of the test images.
            sample_index (int): The index of the image in the batch.

        Returns:
            np.ndarray: The [H, W, 3] uint8 BGR image of the sample.
        """
        image = batch["images"][sample_index:sample_index + 1]
        views_seed = SAMPLE_VIEWS_SEED + int(batch[SAMPLE_IDENTIFIERS_KEY][sample_index])
        with fork_random_state(device=self.device):
            torch.manual_seed(seed=views_seed)
            random.seed(views_seed)
            first_view, second_view, _, _ = self.data_augmenter.create_views(
                images=image, image_windows=batch["image_windows"][sample_index:sample_index + 1])

        # Similarity of the representations of both views, the model being in evaluation mode, without the projection
        # head
        view_representations = self.model.represent(images=torch.cat(tensors=[first_view, second_view],
                                                                     dim=0).to(dtype=self.dtype))
        view_similarity = float(torch_functional.cosine_similarity(x1=view_representations[0:1],
                                                                   x2=view_representations[1:2], dim=1))

        # The image and its two views side by side, captioned with the class and the similarity
        sample_image = np.concatenate([convert_image_to_array(image=image[0]),
                                       convert_image_to_array(image=first_view[0]),
                                       convert_image_to_array(image=second_view[0])], axis=1)
        caption = (f"{self.get_label_caption(label=batch['labels'][sample_index])} | Views Similarity "
                   f"{view_similarity:.3f}")

        # Patch similarities of the whole image under the views, for the dense features of a DINO run
        if self.method == "dino":
            sample_image = np.concatenate([sample_image, self.build_patch_similarity_row(image=image)], axis=0)
            caption += " | Patch Similarities Below"
        return add_caption_bar(image=sample_image, caption=caption)

    def build_patch_similarity_row(self, image: torch.Tensor) -> np.ndarray:
        """
        Draws the patch similarities of a test image for the sample images of a DINO evaluation, a view of the
        dense features of the backbone that needs no label, to compare a run with and a run without Gram
        anchoring: the image is encoded whole by the evaluated weights and, for each position of
        PATCH_SIMILARITY_REFERENCE_SHARES on the diagonal of its final feature map, the cosine similarity of its
        token with the token of every position is drawn over the image (draw_patch_similarity_maps).

        Args:
            image (torch.Tensor): The [1, 3, H, W] test image.

        Returns:
            np.ndarray: The [H, 3 * W, 3] uint8 BGR row of the similarity panels, one per reference position.
        """
        _, patch_tokens = self.model.compute_tokens(images=image.to(dtype=self.dtype))
        patch_similarities = compute_patch_similarities(patch_tokens=patch_tokens)[0]

        # Similarities of every position with each reference position, laid out as the final feature map
        grid_size = self.model.token_grid_size
        reference_positions = [(int(share * grid_size), int(share * grid_size))
                               for share in PATCH_SIMILARITY_REFERENCE_SHARES]
        similarity_maps = torch.stack(tensors=[
            patch_similarities[reference_row * grid_size + reference_column].reshape(grid_size, grid_size)
            for reference_row, reference_column in reference_positions], dim=0)
        return draw_patch_similarity_maps(image=convert_image_to_array(image=image[0]),
                                          similarity_maps=similarity_maps.cpu().numpy(),
                                          reference_positions=reference_positions)

    def show_input_batch(self, training_batch: Dict[str, Any], batch_index: int) -> bool:
        """
        Shows a training batch built by the GroupedBatchSampler in one window before the views of its images: the
        mosaic of its images in the order of the batch, cut into its blocks (build_batch_mosaic), under a header
        describing the batch (describe_input_batch). Nothing is shown for random batches, when 'Data.grouped_batches'
        is off or the training split has no groups.

        Args:
            training_batch (Dict[str, Any]): The training batch as the loader gives it, on the CPU.
            batch_index (int): The position of the batch in the pass of the viewer over the training split.

        Returns:
            bool: True if the user asked to stop viewing.
        """
        # Random batches, without the grouped batch sampler, have no blocks to show
        batch_sampler = self.train_dataloader.batch_sampler
        if not isinstance(batch_sampler, GroupedBatchSampler):
            return False

        # Groups of every image of the batch, read from the dataset by the sample identifiers
        sample_identifiers = training_batch[SAMPLE_IDENTIFIERS_KEY]
        if isinstance(sample_identifiers, torch.Tensor):
            sample_identifiers = sample_identifiers.tolist()
        training_samples = self.train_dataloader.dataset.samples
        image_groups = [training_samples.find_record(identifier=sample_identifier)["groups"]
                        for sample_identifier in sample_identifiers]

        # Mosaic of the blocks of the batch under the header describing it, shown alone in its window
        title, lines, block_captions, image_captions = self.describe_input_batch(
            image_groups=image_groups, batch_sampler=batch_sampler, batch_index=batch_index)
        mosaic = build_batch_mosaic(images=training_batch["images"], block_size=batch_sampler.images_per_block,
                                    block_captions=block_captions, image_captions=image_captions, title=title,
                                    lines=lines)
        return show_viewer_windows(window_images=[mosaic], window_titles=[BATCH_WINDOW_TITLE])

    def describe_input_batch(self, image_groups: List[Dict[str, str]], batch_sampler: GroupedBatchSampler,
                             batch_index: int) -> Tuple[str, List[str], List[str], Optional[List[str]]]:
        """
        Writes the texts of the batch mosaic of the input viewer: its title gives the position of the batch in the
        pass and whether it is grouped or a random batch of the leftover pool, and its lines the batches of a pass and
        the values of the keys of 'Data.grouped_batches' in the batch. A grouped batch captions every block with its
        block value; a random batch counts the images of every value, numbers its chunks of images_per_block images
        and captions every image with its values. The captions list every value found, so that a block mixing values
        would show it.

        Args:
            image_groups (List[Dict[str, str]]): The "groups" of every image of the batch, in its order.
            batch_sampler (GroupedBatchSampler): The sampler of the training split, giving whether the batch is grouped.
            batch_index (int): The position of the batch in the current pass of the sampler.

        Returns:
            Tuple[str, List[str], List[str], Optional[List[str]]]: The title, the lines of the header, the caption of
                every block, and the caption of every image (None for a grouped batch).
        """
        # Block and batch values of every image of the batch, and whether the sampler built it from blocks
        grouped_batches_configuration = self.data_configuration["grouped_batches"]
        block_key, batch_key = grouped_batches_configuration["block_key"], grouped_batches_configuration["batch_key"]
        block_size = batch_sampler.images_per_block
        block_values = [groups[block_key] for groups in image_groups]
        batch_values = None if batch_key is None else [groups[batch_key] for groups in image_groups]
        grouped = batch_sampler.grouped_batch_flags[batch_index]

        # Position and kind of the batch, then the batches of every pass
        title = (f"Training Batch {batch_index + 1} / {len(batch_sampler)} : "
                 f"{'Grouped' if grouped else 'Random (Leftover Pool)'}")
        lines = [f"Pass : {batch_sampler.number_grouped_batches} grouped and {batch_sampler.number_leftover_batches} "
                 f"random batches of {batch_sampler.batch_size} images", ""]
        block_starts = range(0, len(image_groups), block_size)

        # A grouped batch: its batch value, its blocks, and the block value of every block as its caption
        if grouped:
            if batch_values is not None:
                lines.append(f"Batch key '{batch_key}' : {', '.join(sorted(set(batch_values)))}")
            lines.append(f"Block key '{block_key}' : {len(block_starts)} blocks of {block_size} images")
            block_captions = [", ".join(sorted(set(block_values[start:start + block_size]))) for start in block_starts]
            return title, lines, block_captions, None

        # A random batch: the images of every value, most frequent first, and the values of every image
        for key_role, group_key, values in [("Batch", batch_key, batch_values), ("Block", block_key, block_values)]:
            if values is None:
                continue
            value_counts = sorted(Counter(values).items(), key=lambda value_count: (-value_count[1], value_count[0]))
            lines += [f"{key_role} key '{group_key}' : {len(value_counts)} values",
                      "  " + ", ".join(f"{value} x {count}" for value, count in value_counts)]
        block_captions = [f"Images {start + 1} to {min(start + block_size, len(image_groups))}"
                          for start in block_starts]
        image_captions = (block_values if batch_values is None else
                          [f"{batch_value} / {block_value}"
                           for batch_value, block_value in zip(batch_values, block_values)])
        return title, lines, block_captions, image_captions

    def build_input_windows(self, batch: Dict[str, Any], sample_index: int, split_name: str) -> List[ViewerWindow]:
        """
        Draws one image for the input viewer and the input samples of a training launch as the network receives it:
        the two views of a training or validation image drawn by augment_input_batch, side by side, each next to an
        information panel holding the class of the image and the augmentations drawn for the view with their values
        (DataAugmenter.describe_report), or the image itself for a test image, which the evaluation encodes whole. The
        local views kept for a DINO run follow its two global views, at their own size and named as such.

        Args:
            batch (Dict[str, Any]): The batch holding the image, with its 'views' for the training and validation
                splits, on the CPU.
            sample_index (int): The index of the image in the batch.
            split_name (str): "Training", "Validation" or "Test", the title of the window of a test image.

        Returns:
            List[ViewerWindow]: The windows of the two views, or the window of the test image.
        """
        class_line = f"Class : {self.get_label_caption(label=batch['labels'][sample_index])}"

        # A test image is encoded whole, as in deployment (predict_batch)
        if "views" not in batch:
            return [ViewerWindow(image=batch["images"][sample_index], bounding_boxes=None, labels=None,
                                 label_names=None, title=split_name, target_lines=[class_line],
                                 augmentation_lines=["", f"Views : none ({split_name.lower()} image, encoded whole)"],
                                 display_input_size=self.input_image_size)]

        # The class of the image, then the augmentations of each view under their header, the views after the first
        # two being the local views of the DINO method, shown at their size
        return [ViewerWindow(image=views[sample_index], bounding_boxes=None, labels=None, label_names=None,
                             title=self.get_view_title(view_index=view_index), target_lines=[class_line],
                             augmentation_lines=["", "View augmentations"] + self.data_augmenter.describe_report(
                                 report=view_reports[sample_index]),
                             display_input_size=views.shape[-1])
                for view_index, (views, view_reports) in enumerate(zip(batch["views"], batch["view_reports"]))]

    def get_view_title(self, view_index: int) -> str:
        """
        Names a view of an image for its window of the input viewer and of the input samples: 'View 1' and 'View 2'
        for the two views of SimCLR and Barlow Twins, 'Global View 1' and 'Global View 2', then 'Local View 1 Of 8'
        and on for the DINO method, whose later local views are drawn the same way and not shown.

        Args:
            view_index (int): The position of the view among the views kept for the image, from 0.

        Returns:
            str: The title of the window of the view.
        """
        if self.method != "dino":
            return f"View {view_index + 1}"
        if view_index < NUMBER_VIEWS:
            return f"Global View {view_index + 1}"
        return f"Local View {view_index - NUMBER_VIEWS + 1} Of {self.dino_configuration['number_local_views']}"

    def show_input_samples(self, training_batch: Dict[str, Any], validation_batch: Dict[str, Any],
                           sample_index: int) -> bool:
        """
        Displays the two random views of a training image side by side, exactly as the network receives them
        (build_input_windows). The validation images get views drawn the same way, so only the training image is
        shown.

        Args:
            training_batch (Dict[str, Any]): The training batch with its views (augment_input_batch), on the CPU.
            validation_batch (Dict[str, Any]): The validation batch, on the CPU, unused.
            sample_index (int): The index of the displayed image in the training batch.

        Returns:
            bool: True if the user asked to stop viewing.
        """
        return view_input_data(windows=self.build_input_windows(batch=training_batch, sample_index=sample_index,
                                                                split_name="Training"))
