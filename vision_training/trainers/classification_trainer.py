"""
Trainer of the image classification task: the data loaders of the 'labels.json' manifests, the classifier, the
accuracy tracked on every batch, and the evaluation of the checkpoints on the test split (classification metrics,
per-class metrics with the confidence interval of every recall, confusion matrix, class thresholds, ROC and
precision-recall curves with the per-class report, error images and the predictions file), and the knowledge
distillation of a teacher run ('Distillation': the teacher probabilities of the augmented training images, or of the
images without labels only with 'Distillation.unlabelled_images_only', learnt through the distillation loss).
Registered for the classification task and extended by the sequence classification trainer, whose teacher classifies
sequences through the same distillation hooks.
"""

import csv
import json
import cv2
import numpy as np
import torch

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from vision_training.core.contracts import SAMPLE_IDENTIFIERS_KEY, ClassificationBatch, EvaluationResults
from vision_training.data.label_mapping import check_unique_class_names
from vision_training.data.loaders import get_classification_dataloaders
from vision_training.data.split_description import count_split_samples
from vision_training.evaluation.classification.classification_metrics import (MAXIMUM_DENSE_CONFUSION_CLASSES,
                                                                              TOP_K_ACCURACY_CLASSES,
                                                                              compute_confusion_matrix,
                                                                              compute_metrics_from_confusion_matrix,
                                                                              compute_multi_label_metrics,
                                                                              compute_top_k_accuracy,
                                                                              select_top_classes)
from vision_training.evaluation.classification.class_metrics_report import (build_class_metric_scalars,
                                                                             build_class_metrics_rows,
                                                                             build_class_metrics_table,
                                                                             build_class_thresholds_table)
from vision_training.evaluation.classification.confusion_matrix import (save_confusion_matrix_image,
                                                                        save_confusion_matrix_table)
from vision_training.evaluation.classification.score_curves import (compute_class_score_curves,
                                                                     save_score_curve_images)
from vision_training.evaluation.classification.threshold_finder import (build_class_thresholds_file,
                                                                        find_class_thresholds)
from vision_training.evaluation.classification.temperature_explorer import (MAXIMUM_EXPLORER_CLASSES,
                                                                            build_positive_masks, save_class_logits,
                                                                            save_temperature_explorer)
from vision_training.evaluation.evaluation_report import write_class_metrics_file
from vision_training.evaluation.recall_intervals import (CLOPPER_PEARSON_DESCRIPTION, build_recall_interval_table,
                                                         compute_clopper_pearson_intervals)
from vision_training.evaluation.report_formatting import format_percentage
from vision_training.losses.classification_losses import compute_balanced_class_weights
from vision_training.losses.distillation_losses import compute_distillation_loss
from vision_training.models.model_registry import TASK_MODEL_CLASSES
from vision_training.models.task_model import TaskModel
from vision_training.trainers.base_trainer import AVERAGED_WEIGHTS_LABEL, BaseTrainer
from vision_training.utilities.os_utilities import print_color
from vision_training.utilities.visualization import (CORRECT_PREDICTION_COLOUR, WRONG_PREDICTION_COLOUR,
                                                     ViewerWindow, add_caption_bar, convert_image_to_array)

# Probability from which a class is predicted in multi-label mode
MULTI_LABEL_THRESHOLD = 0.5


class ClassificationTrainer(BaseTrainer):
    """
    Trainer of the classification task: the image classifier trained on 'labels.json' manifests (Native loader), with
    its loss and its accuracy tracked on every batch, and every evaluated checkpoint scored on the test split with the
    accuracy, balanced accuracy, top-k accuracy, per-class precision, recall and F1, the confusion matrix and the
    per-class thresholds reaching the target precision.

    The sequence classification trainer extends it, the classes, loss, batch metric and evaluation being the same
    once a sequence is classified as a whole.
    """

    TASK_NAME = "classification"

    # Name of the column of the evaluated samples of every class in the per-class table of the report ("Positives" in
    # multi-label mode, the samples of the classes present)
    CLASS_SUPPORT_COLUMN = "Samples"

    # Confidence interval of the recall of every class, described in the legend of the recall table: exact over the
    # evaluated samples (images, sequences or pairs, independent), the sequence labelling resampling its sequences
    RECALL_INTERVAL_DESCRIPTION = CLOPPER_PEARSON_DESCRIPTION

    def __init__(self, experiment_configuration: Dict[str, Any], model_configuration: Dict[str, Any],
                 configuration_path: str | Path) -> None:
        """
        Reads the classification settings used by the hooks, then prepares the training run through the general
        trainer.

        Args:
            experiment_configuration (Dict[str, Any]): The processed 'ExperimentConfiguration' section.
            model_configuration (Dict[str, Any]): The processed model sections (Data, Backbone, ClassificationHead).
            configuration_path (str | Path): The file path to the original YAML configuration used for this run.
        """
        # One class per sample (softmax) or several (sigmoid), the weighting of the classes in the loss, and the
        # evaluation settings: the k of the top-k accuracy (fixed, the frame selection replacing it with the number of
        # candidate frames of its configuration), the precision targeted by the per-class thresholds, whether the
        # predictions of every test sample are saved, and the error images of the misclassified samples
        self.output_mode = model_configuration["ClassificationHead"]["output_mode"]
        self.class_weighting = model_configuration["ClassificationHead"]["class_weighting"]

        # Decorrelation loss of the hidden features of the head, a setting of the image classifier only: the sequence
        # tasks sharing this trainer have no 'ClassificationHead.decorrelation'
        self.decorrelation_activated = (self.TASK_NAME == "classification" and
                                        model_configuration["ClassificationHead"]["decorrelation"]["activated"])
        self.top_k = self.get_top_k(experiment_configuration=experiment_configuration)
        # Precision, or list of precisions, targeted by the class thresholds, the first one being the main target (of
        # the deployment and of the main fields of 'class_thresholds.json'), the others reported next to it
        target_precision = experiment_configuration["evaluation"]["target_precision"]
        self.target_precisions = list(target_precision) if isinstance(target_precision, list) else [target_precision]
        self.target_precision = self.target_precisions[0]
        self.save_predictions = experiment_configuration["evaluation"]["save_predictions"]
        self.error_dumps_configuration = experiment_configuration["evaluation"]["error_dumps"]
        super().__init__(experiment_configuration=experiment_configuration, model_configuration=model_configuration,
                         configuration_path=configuration_path)

    def get_top_k(self, experiment_configuration: Dict[str, Any]) -> int:
        """
        Gives the k of the top-k accuracy of the classification-like tasks, read before the base trainer prepares the
        run: the fixed TOP_K_ACCURACY_CLASSES, the frame selection replacing it with the number of candidate frames of
        its configuration.

        Args:
            experiment_configuration (Dict[str, Any]): The processed 'ExperimentConfiguration' section.

        Returns:
            int: The number of most probable classes counted by the top-k accuracy.
        """
        return TOP_K_ACCURACY_CLASSES

    def build_dataloaders(self) -> Tuple[Iterable, Optional[Iterable], Iterable]:
        """
        Builds the classification loaders of the three splits, and takes the class names from the categories of the
        training manifest, refusing two classes of one name (check_unique_class_names).

        Returns:
            Tuple[Iterable, Optional[Iterable], Iterable]: The training, validation (None when it is not
                built) and test loaders.
        """
        loaders = get_classification_dataloaders(
            experiment_configuration=self.experiment_configuration, model_configuration=self.model_configuration,
            batch_size=self.batch_size, drop_last_training_batch=self.drops_last_training_batch(),
            build_validation_loader=self.builds_validation_loader)
        training_dataset = loaders[0].dataset
        self.class_names = [training_dataset.class_names[class_index]
                            for class_index in range(training_dataset.number_classes)]

        # The per-class outputs key the classes by name, so two classes may not share one
        check_unique_class_names(class_names=self.class_names,
                                 labels_file=Path(self.experiment_configuration["train_data_folder"]) / "labels.json")
        return loaders

    def drops_last_training_batch(self) -> bool:
        """
        Tells whether the training loader leaves out the last incomplete batch of every epoch, read by the loaders of
        the classification and sequence tasks: when the hidden layers of the classification head are batch
        normalized ('ClassificationHead.fully_connected_normalization' "batch"), since a last batch of a single image
        or sequence gives no batch statistics and fails at every epoch, and when the decorrelation loss of the image
        classifier is on ('ClassificationHead.decorrelation'), whose floor of chance correlations grows as
        D (D - 1) / (N - 1) with fewer images N (about 64 times higher for 5 leftover images than for a batch of 256 at
        256 units), a single leftover image giving no loss and no gradient.

        Returns:
            bool: True when the last incomplete training batch is left out.
        """
        batch_normalized_head = \
            self.model_configuration["ClassificationHead"]["fully_connected_normalization"] == "batch"
        return batch_normalized_head or self.decorrelation_activated

    def list_class_names(self) -> Optional[List[str]]:
        """
        Gives the class names taken from the training manifest by build_dataloaders, for the record of the data of the
        run and the transfer of the classification head to a run adding classes after them or holding them at other
        indices under the same names. Inherited by the sequence
        trainers, whose heads predict the classes of their manifests too.

        Returns:
            Optional[List[str]]: The class names, in class index order.
        """
        return self.class_names

    def compute_class_weights(self, number_classes: int) -> torch.Tensor:
        """
        Gives the class weights of the loss for the current 'ClassificationHead.class_weighting' and training split,
        set in the model when it is built and again when a checkpoint is loaded: with "balanced", the weights of the
        classes inversely to their frequency for one class per sample, or the weights of the positive targets of every
        class (its samples without the class over its samples with it) for several classes per sample; 1 for every
        class with "none".

        Args:
            number_classes (int): The number of classes of the model.

        Returns:
            torch.Tensor: The [K] float32 class weights.
        """
        if self.class_weighting != "balanced":
            return torch.ones(size=(number_classes,), dtype=torch.float32)

        # The multi-label weights balance the samples holding every class against all the others of the split
        training_dataset = self.train_dataloader.dataset
        number_samples = len(training_dataset) if self.output_mode == "multi_label" else None
        return compute_balanced_class_weights(class_counts=training_dataset.get_class_counts(),
                                              number_samples=number_samples)

    def build_model(self) -> TaskModel:
        """
        Builds the model of the task from the model registry, with the class weights of its loss
        (compute_class_weights).

        Returns:
            TaskModel: The untrained model.
        """
        model = TASK_MODEL_CLASSES[self.TASK_NAME](configuration=self.model_configuration, device=self.device,
                                                   dtype=self.dtype)
        model.class_weights.copy_(self.compute_class_weights(number_classes=model.class_weights.numel()))
        return model

    def load_model(self, iteration: int) -> None:
        """
        Loads a checkpoint of the run, then sets the class weights of the current training split again: they are saved
        in the checkpoint with the model, while a resumed run may train on changed data
        ('ExperimentConfiguration.allow_data_change_on_resume'), and a multi-label checkpoint saved before the weights
        of the positive targets holds the former balanced weights of its classes.

        Args:
            iteration (int): The exact iteration number identifying the checkpoint to load.
        """
        super().load_model(iteration=iteration)
        self.model.class_weights.copy_(self.compute_class_weights(number_classes=self.model.class_weights.numel()))

    def print_distillation_settings(self) -> None:
        """
        Prints the distillation settings of a run taught by a teacher run (BaseTrainer.print_distillation_settings),
        followed by the samples the teacher of the classifier classifies in a training batch: every image (every
        sequence for the sequence tasks), or the ones without labels only ('Distillation.unlabelled_images_only').
        Nothing is printed without teacher.
        """
        super().print_distillation_settings()
        if not self.distills:
            return
        sample_names = self.SAMPLE_NAME.lower()
        distilled_samples = (f"{sample_names} without labels only"
                             if self.distillation_configuration["unlabelled_images_only"]
                             else f"every {sample_names.removesuffix('s')}")
        print_color(color="blue", output=f"- {f'Distilled {self.SAMPLE_NAME}':<24}: {distilled_samples}")

    def get_tracked_metrics(self) -> Dict[str, str]:
        """
        Lists the losses and the accuracy tracked on every training and validation batch, with the decorrelation loss
        and the mean absolute correlation of the decorrelated hidden features when 'ClassificationHead.decorrelation'
        is on, and with a teacher run the distillation loss and the agreement of the student with its teacher.

        Returns:
            Dict[str, str]: The display name of every tracked metric.
        """
        tracked_metrics = {"total_loss": "Total Loss", "classification_loss": "Classification Loss"}
        if self.distills:
            tracked_metrics["distillation_loss"] = "Distillation Loss"
        if self.decorrelation_activated:
            tracked_metrics.update({"decorrelation_loss": "Decorrelation Loss",
                                    "hidden_feature_correlation": "Hidden Feature Correlation"})
        tracked_metrics["accuracy"] = "Accuracy"
        if self.distills:
            tracked_metrics["teacher_agreement"] = "Teacher Agreement"
        return tracked_metrics

    def get_loss_weights(self) -> Optional[Dict[str, float]]:
        """
        Gives the weight of every loss of the classifier in the total loss: every loss counts once without teacher;
        with a teacher run, the distillation loss weighs 'Distillation.weight' (a) and the classification loss of the
        labelled images 1 - a, the decorrelation loss keeping its own weight ('ClassificationHead.decorrelation').

        Returns:
            Optional[Dict[str, float]]: The weight of every loss output, or None when every loss counts once.
        """
        if not self.distills:
            return None
        weight = self.distillation_configuration["weight"]
        return {"classification_loss": 1.0 - weight, "distillation_loss": weight, "decorrelation_loss": 1.0}

    def get_percent_tracked_metrics(self) -> List[str]:
        """
        Lists the tracked batch metrics written as percentages in the console summary ("94.03 %", changes "+0.52 %"):
        the accuracy of the training and validation batches and the agreement with the teacher of a distillation, the
        losses and the correlation of the decorrelated hidden features staying with 4 decimals. The sequence trainers
        and the frame selection trainer inherit it.

        Returns:
            List[str]: The tracked keys written as percentages, with the agreement of the student with its teacher in
                a distillation.
        """
        return ["accuracy", "teacher_agreement"] if self.distills else ["accuracy"]

    def describe_split(self, split_data_folder: Path) -> Tuple[int, str]:
        """
        Counts the samples and categories of a classification split from its labels.json manifest.

        Args:
            split_data_folder (Path): The root folder of the split.

        Returns:
            Tuple[int, str]: The number of samples and their description with the number of categories.
        """
        number_samples, number_categories = count_split_samples(split_data_folder=split_data_folder)
        return number_samples, f"{number_samples} images, {number_categories} categories"

    def prepare_batch(self, batch: Dict[str, Any]) -> ClassificationBatch:
        """
        Moves the images and labels of a classification batch to the device, the images in the precision of the model,
        the labels as int64 class indices (or multi-hot vectors in the precision of the model in multi-label mode).

        Args:
            batch (Dict[str, Any]): The batch dictionary yielded by a classification loader.

        Returns:
            ClassificationBatch: The batch ready for the classifier.
        """
        labels_dtype = torch.int64 if self.output_mode == "multi_class" else self.dtype
        return {**batch, "images": batch["images"].to(device=self.device, dtype=self.dtype),
                "labels": batch["labels"].to(device=self.device, dtype=labels_dtype)}

    def merge_unlabelled_batch(self, batch: Dict[str, Any], unlabelled_batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Appends the images without labels of a distillation to a training batch (BaseTrainer.add_unlabelled_images),
        the labels staying those of the labelled images placed first, which the 'labelled_mask' on the device of the
        model tells apart for the classification loss and the accuracy.

        Args:
            batch (Dict[str, Any]): The training batch as the classification loader gives it.
            unlabelled_batch (Dict[str, Any]): The batch of the unlabelled loader.

        Returns:
            Dict[str, Any]: The merged batch, its labels unchanged.
        """
        number_labelled = batch["images"].shape[0]
        number_unlabelled = unlabelled_batch["images"].shape[0]
        labelled_mask = torch.cat(tensors=[torch.ones(size=(number_labelled,), dtype=torch.bool),
                                           torch.zeros(size=(number_unlabelled,), dtype=torch.bool)])
        return {**batch, "images": torch.cat(tensors=[batch["images"], unlabelled_batch["images"]], dim=0),
                "sample_identifiers": torch.cat(tensors=[batch["sample_identifiers"],
                                                         unlabelled_batch["sample_identifiers"]], dim=0),
                "labelled_mask": labelled_mask.to(device=self.device)}

    def select_distilled_images(self, batch: Dict[str, Any]) -> Optional[torch.Tensor]:
        """
        Tells which images of a batch the teacher of a distillation classifies, for the distillation loss and the
        agreement with the teacher of add_distillation_outputs: every image of a training batch, or
        its images without labels only with 'Distillation.unlabelled_images_only' (the labelled ones then learning from
        their labels alone), and every image of a validation batch, which holds none without labels, so that the
        distillation loss and the agreement stay measured on held-out images (without gradient, the validation never
        training the student). The sequence trainers inherit it, their samples being sequences.

        Args:
            batch (Dict[str, Any]): The prepared batch, with the 'labelled_mask' of a training batch holding images
                without labels.

        Returns:
            Optional[torch.Tensor]: The [B] boolean mask of the images without labels, or None for every image.
        """
        if self.distillation_configuration["unlabelled_images_only"] and "labelled_mask" in batch:
            return ~batch["labelled_mask"]
        return None

    def forward_pass(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs the classifier with the labels of the batch, so that it returns its classification loss. With a teacher
        run, the classification loss is computed on the labelled images only, and the teacher classifies every image of
        the training batch, or its images without labels only with 'Distillation.unlabelled_images_only'
        (add_distillation_outputs).

        Args:
            batch (Dict[str, Any]): The prepared batch.

        Returns:
            Dict[str, Any]: The classifier outputs, with its classification loss, and with a teacher its
                'distillation_loss' and the 'teacher_class_logits' and 'distilled_class_logits' of the images the
                teacher classified.
        """
        if self.teacher_model is None:
            return self.training_model(input_tensor=batch["images"], labels=batch["labels"])

        # Student on every image, its classification loss on the labelled ones
        labelled_mask = batch["labelled_mask"] if "labelled_mask" in batch else None
        model_outputs = self.training_model(input_tensor=batch["images"], labels=batch["labels"],
                                            labelled_mask=labelled_mask)
        return self.add_distillation_outputs(batch=batch, model_outputs=model_outputs)

    def predict_teacher_logits(self, batch: Dict[str, Any], distilled_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Classifies with the teacher of a distillation the images of a batch it teaches, augmented as the student sees
        them and resized to its input size. The sequence trainers override it to give the teacher the frames and the
        sequence mask of its sequences.

        Args:
            batch (Dict[str, Any]): The prepared batch.
            distilled_mask (Optional[torch.Tensor]): The [B] boolean mask of the images the teacher classifies, or
                None for every image (select_distilled_images).

        Returns:
            torch.Tensor: The [N, K] class logits of the teacher on those N images.
        """
        distilled_images = batch["images"] if distilled_mask is None else batch["images"][distilled_mask]
        return self.teacher_model(input_tensor=self.resize_teacher_images(images=distilled_images))["class_logits"]

    def select_distilled_logits(self, batch: Dict[str, Any], class_logits: torch.Tensor,
                                distilled_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Keeps, among the class logits of the student on every sample of a batch, those the distillation loss compares
        with the teacher (add_distillation_outputs): the logits of the samples the teacher classifies. The sequence
        labelling trainer overrides it to keep the real frames of these sequences.

        Args:
            batch (Dict[str, Any]): The prepared batch.
            class_logits (torch.Tensor): The [B, K] class logits of the student on every sample of the batch.
            distilled_mask (Optional[torch.Tensor]): The [B] boolean mask of the samples the teacher classifies, or
                None for every sample (select_distilled_images).

        Returns:
            torch.Tensor: The [N, K] class logits of the student on those N samples.
        """
        return class_logits if distilled_mask is None else class_logits[distilled_mask]

    def add_distillation_outputs(self, batch: Dict[str, Any], model_outputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adds the distillation loss of a batch to the outputs of the student, for the classifier of images and, through
        the sequence trainers, of sequences and of their frames: the teacher classifies, without gradient, every
        sample of the batch or its samples without labels only (select_distilled_images, predict_teacher_logits), and
        the loss compares the softened probabilities of the two on those samples (select_distilled_logits). Their
        logits are kept in the outputs for the agreement of the student with its teacher (compute_teacher_agreement).

        Args:
            batch (Dict[str, Any]): The prepared batch.
            model_outputs (Dict[str, Any]): The outputs of the student on every sample of the batch, with its
                'class_logits'.

        Returns:
            Dict[str, Any]: The outputs with the 'distillation_loss', and the [N, K] 'teacher_class_logits' and
                'distilled_class_logits' of the teacher and of the student on the N samples the teacher classified
                (the real frames of the sequences for the sequence labelling).
        """
        # Samples the teacher classifies: every one, or those without labels of a training batch only
        distilled_mask = self.select_distilled_images(batch=batch)
        distilled_class_logits = self.select_distilled_logits(batch=batch, class_logits=model_outputs["class_logits"],
                                                              distilled_mask=distilled_mask)

        # Teacher on those augmented samples, without gradient, then the distillation loss of those samples
        with torch.no_grad():
            teacher_class_logits = self.predict_teacher_logits(batch=batch, distilled_mask=distilled_mask)
        model_outputs["teacher_class_logits"] = teacher_class_logits
        model_outputs["distilled_class_logits"] = distilled_class_logits
        model_outputs["distillation_loss"] = compute_distillation_loss(
            student_logits=distilled_class_logits, teacher_logits=teacher_class_logits,
            temperature=self.distillation_configuration["temperature"], output_mode=self.output_mode)
        return model_outputs

    def compute_teacher_agreement(self, model_outputs: Dict[str, Any]) -> torch.Tensor:
        """
        Measures how often the student of a distillation decides like its teacher on the samples the teacher
        classified (add_distillation_outputs): the share of them whose most probable class is the one of the teacher,
        or in multi-label mode the share of their class decisions equal to those of the teacher, a logit of 0 being a
        probability of 0.5. Tracked on every training and validation batch as 'Teacher Agreement'.

        Args:
            model_outputs (Dict[str, Any]): The outputs of a batch with a teacher, holding the [N, K]
                'distilled_class_logits' of the student and 'teacher_class_logits' of the teacher.

        Returns:
            torch.Tensor: The scalar agreement, within [0, 1].
        """
        student_logits = model_outputs["distilled_class_logits"]
        teacher_logits = model_outputs["teacher_class_logits"]
        if self.output_mode == "multi_class":
            agreements = student_logits.argmax(dim=-1) == teacher_logits.argmax(dim=-1)
        else:
            agreements = (student_logits >= 0.0) == (teacher_logits >= 0.0)
        return agreements.to(dtype=torch.float32).mean()

    def predict_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs the classifier without labels, as in deployment.

        Args:
            batch (Dict[str, Any]): The prepared test batch.

        Returns:
            Dict[str, Any]: The class logits and probabilities.
        """
        return self.model(input_tensor=batch["images"])

    def compute_batch_metrics(self, batch: Dict[str, Any], model_outputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Computes the accuracy of a training or validation batch from the logits of its forward pass, without any extra
        forward pass: the share of samples whose most probable class is right, or in multi-label mode the share of
        class decisions (probability above 0.5) that are right, over the labelled images of a batch holding images
        without labels. With the decorrelation on, it also gives the mean absolute correlation of the decorrelated
        hidden features, returned by the classifier with its loss, and with a teacher run the agreement of the student
        with its teacher on the images the teacher classified (compute_teacher_agreement).

        Args:
            batch (Dict[str, Any]): The prepared batch.
            model_outputs (Dict[str, Any]): The classifier outputs.

        Returns:
            Dict[str, torch.Tensor]: The 'accuracy' of the batch, its 'hidden_feature_correlation' with the
                decorrelation on, and its 'teacher_agreement' with a teacher.
        """
        with torch.no_grad():
            # Predictions of the labelled images, the images without labels of a distillation coming after them
            class_logits = model_outputs["class_logits"]
            class_probabilities = model_outputs["class_probabilities"]
            if "labelled_mask" in batch:
                class_logits = class_logits[batch["labelled_mask"]]
                class_probabilities = class_probabilities[batch["labelled_mask"]]
            if self.output_mode == "multi_class":
                correct_predictions = class_logits.argmax(dim=-1) == batch["labels"]
            else:
                correct_predictions = (class_probabilities >= MULTI_LABEL_THRESHOLD) == (batch["labels"] >= 0.5)
            batch_metrics = {"accuracy": correct_predictions.to(dtype=torch.float32).mean()}

            # Decisions of the student equal to those of its teacher, on the images the teacher classified
            if "teacher_class_logits" in model_outputs:
                batch_metrics["teacher_agreement"] = self.compute_teacher_agreement(model_outputs=model_outputs)

        # Correlation of the decorrelated hidden features, computed by the classifier with the decorrelation loss
        if self.decorrelation_activated:
            batch_metrics["hidden_feature_correlation"] = model_outputs["hidden_feature_correlation"]
        return batch_metrics

    def create_evaluation_accumulator(self, iteration: int) -> Dict[str, Any]:
        """
        Creates the lists of class probabilities, labels, sample identifiers and top-k classes filled during the
        evaluation of the test split, with the folder and the counts of the error images.

        Args:
            iteration (int): The training iteration of the evaluated checkpoint, which names its evaluation folder.

        Returns:
            Dict[str, Any]: The empty 'probabilities', 'labels', 'sample_identifiers', 'top_classes' (multi-class mode
                only) and 'logits' lists (the logits kept for the temperature explorer only), the 'errors_folder' of
                the error images and their empty 'error_counts' per class pair.
        """
        return {"probabilities": [], "labels": [], "sample_identifiers": [], "top_classes": [], "logits": [],
                "errors_folder": self.get_evaluation_folder(iteration=iteration) / "Errors",
                "error_counts": {}}

    def saves_temperature_explorer(self) -> bool:
        """
        Tells whether the evaluation writes 'temperature_explorer.html' and keeps the class logits it is computed
        from: for the image classification with the per-class report, like the ROC and precision-recall curves, so
        that the evaluations of runs of many classes without the per-class report stay light. The sequence tasks
        sharing this trainer have no logit temperature in their export, and never write it.

        Returns:
            bool: True when the temperature explorer is written.
        """
        return self.TASK_NAME == "classification" and self.per_class_report

    def accumulate_evaluation_batch(self, accumulator: Dict[str, Any], batch: Dict[str, Any],
                                    predictions: Dict[str, Any], sample_indices: List[int]) -> None:
        """
        Keeps the class probabilities, the labels and the identifiers of the kept samples of a test batch on the CPU,
        the identifiers naming the samples in the predictions file, in multi-class mode the indices of their top_k
        classes ranked on the logits (select_top_classes, the float32 probabilities tying at 0 far below the top class),
        and the class logits when the temperature explorer is written, and saves the misclassified samples as images
        when the error images are on. The probabilities are kept in float32, the precision the model computes them in:
        float64 would add no digit and double the [N, K] table of the test split (4.4 instead of 8.7 GB for the 50,000
        test images of ImageNet-1k over 21,842 classes), the metrics, thresholds and curves only sorting, comparing and
        counting them.

        Args:
            accumulator (Dict[str, Any]): The 'probabilities', 'labels', 'sample_identifiers', 'top_classes' and
                'logits' lists, extended in place.
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The classifier outputs.
            sample_indices (List[int]): The indices of the samples to keep.
        """
        accumulator["probabilities"].append(predictions["class_probabilities"][sample_indices].detach().cpu().float())
        accumulator["labels"].append(batch["labels"][sample_indices].detach().cpu())
        accumulator["sample_identifiers"].append(batch[SAMPLE_IDENTIFIERS_KEY][sample_indices].detach().cpu())
        # Top-k classes ranked on the logits on the device, only [B, top_k] indices leaving it
        if self.output_mode == "multi_class":
            accumulator["top_classes"].append(select_top_classes(
                class_logits=predictions["class_logits"][sample_indices].detach(), top_k=self.top_k).cpu())
        if self.saves_temperature_explorer():
            accumulator["logits"].append(predictions["class_logits"][sample_indices].detach().cpu().float())

        # Misclassified samples saved as images while their images are still in the batch
        if self.error_dumps_configuration["activated"]:
            self.dump_errors(accumulator=accumulator, batch=batch, predictions=predictions,
                             sample_indices=sample_indices)

    def reserve_error_image(self, accumulator: Dict[str, Any], true_class_index: int,
                            predicted_class_index: int) -> Optional[Path]:
        """
        Counts one more error image for a pair of true and predicted classes, and gives the folder it is written to,
        '<TRUE>-TO-<PREDICTED>', or None when the pair already holds the maximum number of images, so that the image
        is only built when it is saved.

        Args:
            accumulator (Dict[str, Any]): The evaluation accumulator, holding the 'errors_folder' and 'error_counts'.
            true_class_index (int): The index of the true class.
            predicted_class_index (int): The index of the predicted class.

        Returns:
            Optional[Path]: The folder of the class pair, created, or None when the pair is full.
        """
        return self.reserve_error_folder(
            accumulator=accumulator,
            folder_name=f"{self.class_names[true_class_index]}-TO-{self.class_names[predicted_class_index]}")

    def build_input_image(self, batch: Dict[str, Any], sample_index: int) -> np.ndarray:
        """
        Builds the image of a test sample shown by the error images and the sample images of the evaluation: the
        network input of an image, as the model saw it. The sequence trainers override it to lay out the frames of a
        sequence or of a pair on a grid.

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            sample_index (int): The index of the sample in the batch.

        Returns:
            np.ndarray: The [H, W, 3] uint8 BGR image of the sample.
        """
        return convert_image_to_array(image=batch["images"][sample_index])

    def dump_errors(self, accumulator: Dict[str, Any], batch: Dict[str, Any], predictions: Dict[str, Any],
                    sample_indices: List[int]) -> None:
        """
        Saves every misclassified sample of a test batch as an image, to look at the errors of the checkpoint:
        'Errors/<TRUE>-TO-<PREDICTED>/<sample>_<score>.png' in its evaluation folder, the score being the probability
        of the predicted class and the image captioned with both classes. At most 'maximum_per_class_pair' images are
        saved per pair of classes, the first ones met. The sequence labelling trainer overrides it to save the wrong
        frames.

        Args:
            accumulator (Dict[str, Any]): The evaluation accumulator, holding the 'errors_folder' and 'error_counts'.
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The classifier outputs.
            sample_indices (List[int]): The indices of the samples kept for the evaluation.
        """
        probabilities = predictions["class_probabilities"].detach()
        test_dataset = self.test_dataloader.dataset
        for sample_index in sample_indices:
            true_class_index = int(batch["labels"][sample_index])
            predicted_class_index = int(probabilities[sample_index].argmax())
            if true_class_index == predicted_class_index:
                continue

            # The folder of the class pair, unless it is full
            pair_folder = self.reserve_error_image(accumulator=accumulator, true_class_index=true_class_index,
                                                   predicted_class_index=predicted_class_index)
            if pair_folder is None:
                continue

            # The image captioned with both classes, named after the sample and the score of the predicted class
            score = float(probabilities[sample_index, predicted_class_index])
            caption = f"{self.class_names[true_class_index]} -> {self.class_names[predicted_class_index]} {score:.3f}"
            image = add_caption_bar(image=self.build_input_image(batch=batch, sample_index=sample_index),
                                    caption=caption)
            sample_identifier = int(batch[SAMPLE_IDENTIFIERS_KEY][sample_index])
            sample_name = test_dataset.get_sample_name(sample_identifier=sample_identifier)
            cv2.imwrite(filename=str(pair_folder / f"{sample_name}_{score:.3f}.png"), img=image)

    def get_test_sample_classes(self) -> Dict[int, List[int]]:
        """
        Lists the classes of every test sample (image, sequence or pair), so that the fixed test samples drawn at every
        evaluation are spread over the classes.

        Returns:
            Dict[int, List[int]]: The class indices of every test sample, keyed by sample identifier.
        """
        return self.test_dataloader.dataset.get_sample_class_indices()

    def build_sample_image(self, batch: Dict[str, Any], predictions: Dict[str, Any], sample_index: int) -> np.ndarray:
        """
        Draws a fixed test sample for the sample images of the evaluation: its input (the image, or the frame grid of a
        sequence or of a pair) captioned with its true class and its predicted class with its probability, or in
        multi-label mode its true classes and its predicted classes with their probabilities, the caption in green
        when the prediction is right and in red when it is wrong. The sequence labelling trainer overrides it to
        caption every frame.

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The classifier outputs.
            sample_index (int): The index of the sample in the batch.

        Returns:
            np.ndarray: The [H, W, 3] uint8 BGR image of the sample.
        """
        probabilities = predictions["class_probabilities"][sample_index].detach().float().cpu()
        label = batch["labels"][sample_index].detach().cpu()

        # True and predicted classes: the most probable class, or the class decisions at the multi-label threshold
        if self.output_mode == "multi_class":
            predicted_class_index = int(probabilities.argmax())
            correct_prediction = predicted_class_index == int(label)
            prediction_text = (f"{self.class_names[int(label)]} -> {self.class_names[predicted_class_index]} "
                               f"{float(probabilities[predicted_class_index]):.3f}")
        else:
            predicted_decisions = probabilities >= MULTI_LABEL_THRESHOLD
            correct_prediction = bool((predicted_decisions == (label >= 0.5)).all())
            predicted_classes_text = ", ".join(
                f"{self.class_names[class_index]} {float(probabilities[class_index]):.3f}"
                for class_index in torch.nonzero(input=predicted_decisions).flatten().tolist()) or "none"
            prediction_text = f"{self.get_label_caption(label=label)} -> {predicted_classes_text}"

        # Input of the sample captioned with its prediction, in green when right and in red when wrong
        return add_caption_bar(
            image=self.build_input_image(batch=batch, sample_index=sample_index), caption=prediction_text,
            caption_colour=CORRECT_PREDICTION_COLOUR if correct_prediction else WRONG_PREDICTION_COLOUR)

    def describe_evaluated_samples(self, accumulator: Dict[str, Any]) -> str:
        """
        Describes the evaluated test samples in the header of the report. The sequence labelling trainer overrides
        it to count the sequences and their labelled frames.

        Args:
            accumulator (Dict[str, Any]): The accumulated class probabilities and labels of the test split.

        Returns:
            str: The number of evaluated samples, e.g. '400 Test Images'.
        """
        return f"{sum(len(labels) for labels in accumulator['labels'])} Test {self.SAMPLE_NAME}"

    def compute_extra_headline_metrics(self, accumulator: Dict[str, Any]) -> Dict[str, float]:
        """
        Computes the metrics of the task reported after the classification metrics, none for the classification
        task. The sequence labelling trainer overrides it to add the sequence exact match.

        Args:
            accumulator (Dict[str, Any]): The accumulated predictions and labels of the test split.

        Returns:
            Dict[str, float]: The extra metrics, keyed by display name.
        """
        return {}

    def describe_extra_notes(self, accumulator: Dict[str, Any]) -> List[str]:
        """
        Gives the notes of the task printed in the report before the note of the error images, none for the
        classification task. The sequence labelling trainer overrides it to count the sequences and segments of its
        segment metrics.

        Args:
            accumulator (Dict[str, Any]): The accumulated predictions and labels of the test split.

        Returns:
            List[str]: The extra notes.
        """
        return []

    def describe_prediction(self, probabilities: torch.Tensor, label: torch.Tensor) -> Dict[str, Any]:
        """
        Describes the prediction of one evaluated sample (or frame) in the predictions file: its true and predicted
        classes, whether the prediction is right, and the probability of every class.

        Args:
            probabilities (torch.Tensor): The [K] class probabilities of the sample.
            label (torch.Tensor): The class index of the sample, or its multi-hot vector in multi-label mode.

        Returns:
            Dict[str, Any]: The 'true_class', 'predicted_class' and 'correct' columns ('true_classes' and
                'predicted_classes' in multi-label mode, the classes separated by ';'), then one
                'probability_<class name>' column per class.
        """
        # One class per sample, or the class decisions at the multi-label threshold
        if self.output_mode == "multi_class":
            true_class_index, predicted_class_index = int(label), int(probabilities.argmax())
            prediction = {"true_class": self.class_names[true_class_index],
                          "predicted_class": self.class_names[predicted_class_index],
                          "correct": int(true_class_index == predicted_class_index)}
        else:
            true_decisions, predicted_decisions = label >= 0.5, probabilities >= MULTI_LABEL_THRESHOLD
            prediction = {"true_classes": ";".join(self.class_names[class_index] for class_index in
                                                   torch.nonzero(input=true_decisions).flatten().tolist()),
                          "predicted_classes": ";".join(self.class_names[class_index] for class_index in
                                                        torch.nonzero(input=predicted_decisions).flatten().tolist()),
                          "correct": int(bool((true_decisions == predicted_decisions).all()))}

        # Probability of every class with nine significant digits, enough to tell every float32 apart, so that the
        # thresholds computed again from the file are those of 'class_thresholds.json'
        for class_index, class_name in enumerate(self.class_names):
            prediction[f"probability_{class_name}"] = f"{float(probabilities[class_index]):.9g}"
        return prediction

    def build_prediction_rows(self, accumulator: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Builds the rows of the predictions file, one per evaluated test sample: the columns naming the sample, given by
        the test dataset, followed by its prediction. The sequence labelling trainer overrides it to write one row
        per labelled frame.

        Args:
            accumulator (Dict[str, Any]): The class probabilities, labels and sample identifiers of the test split.

        Returns:
            List[Dict[str, Any]]: The rows of the predictions file, in the order of the evaluation.
        """
        probabilities = torch.cat(tensors=accumulator["probabilities"], dim=0)
        labels = torch.cat(tensors=accumulator["labels"], dim=0)
        sample_identifiers = torch.cat(tensors=accumulator["sample_identifiers"], dim=0)
        test_dataset = self.test_dataloader.dataset

        # The name of every sample, then its prediction
        rows = []
        for row_index in range(len(labels)):
            row = dict(test_dataset.describe_sample(sample_identifier=int(sample_identifiers[row_index])))
            row.update(self.describe_prediction(probabilities=probabilities[row_index], label=labels[row_index]))
            rows.append(row)
        return rows

    def write_predictions_file(self, accumulator: Dict[str, Any], evaluation_folder: Path) -> Path:
        """
        Saves the predictions of every evaluated test sample to 'predictions.csv' in the evaluation folder of the
        checkpoint, so that the errors and the class thresholds can be studied again without running the model.

        Args:
            accumulator (Dict[str, Any]): The class probabilities, labels and sample identifiers of the test split.
            evaluation_folder (Path): The evaluation folder of the checkpoint,
                '<run>/[Checkpoint_]Evaluation/Iteration_<n>/'.

        Returns:
            Path: The written predictions file.
        """
        rows = self.build_prediction_rows(accumulator=accumulator)
        predictions_path = evaluation_folder / "predictions.csv"
        with open(file=predictions_path, mode="w", newline="") as predictions_file:
            writer = csv.DictWriter(f=predictions_file, fieldnames=list(rows[0]) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
        return predictions_path

    def compute_recall_intervals(self, accumulator: Dict[str, Any], probabilities: torch.Tensor, labels: torch.Tensor,
                                 metrics: Dict[str, Any]) -> Tuple[List[Optional[float]], List[Optional[float]]]:
        """
        Computes the confidence interval of the recall of every class of the test split, written next to the recall
        in class_metrics.csv and shown in the recall table: exact (Clopper-Pearson) over the evaluated samples, the
        independent images, sequences or pairs whose true positives and true samples of every class are counted in the
        metrics (the positive samples in multi-label mode). The sequence labelling trainer replaces it with a
        Korn-Graubard interval from a bootstrap over the test sequences, its frames being correlated.

        Args:
            accumulator (Dict[str, Any]): The evaluation accumulator of the test split, unused here.
            probabilities (torch.Tensor): The class probabilities of the evaluated samples, unused here.
            labels (torch.Tensor): The labels of the evaluated samples, unused here.
            metrics (Dict[str, Any]): The metrics of the evaluation, with the per-class 'true_positives' and 'support'.

        Returns:
            Tuple[List[Optional[float]], List[Optional[float]]]: The lower and upper bounds of every class, None for a
                class without evaluated samples.
        """
        return compute_clopper_pearson_intervals(true_positives=np.array(metrics["true_positives"]),
                                                 trials=np.array(metrics["support"]))

    def compute_evaluation_results(self, accumulator: Dict[str, Any], iteration: int) -> EvaluationResults:
        """
        Computes the classification metrics of the test split and organises them for the report: the headline metrics
        (with the extra metrics of the task), the error images as a note, the per-class table (shown with the per-class
        report, worst F1 first), the recall table with the confidence interval of the recall of every class (shown with
        the per-class report, worst recall first) and the per-class scalars. The headline metrics are also the
        TensorBoard scalars, except the top-k accuracy, kept in the report only. The threshold of every class reaching
        the target precision, the metrics of every class, the confusion matrix table (multi-class mode) and, when
        asked, the predictions of every sample are saved in the evaluation folder of the checkpoint,
        '<run>/[Checkpoint_]Evaluation/Iteration_<n>/', whatever the per-class report. Only with it, the confusion
        matrix image (multi-class mode) is saved and logged to TensorBoard, and the ROC and precision-recall curve
        images of every class, one against the rest, are saved without being logged to TensorBoard, the curves adding
        the ROC AUC of every class to its metrics (no average precision for the classification). Above
        MAXIMUM_DENSE_CONFUSION_CLASSES classes, the confusion matrix is sparse: the same metrics from its non-zero
        cells, saved as 'confusion_cells.csv', without the image.

        Args:
            accumulator (Dict[str, Any]): The class probabilities and labels of the test split.
            iteration (int): The training iteration of the evaluated checkpoint.

        Returns:
            EvaluationResults: The results of the evaluation.
        """
        probabilities = torch.cat(tensors=accumulator["probabilities"], dim=0)
        labels = torch.cat(tensors=accumulator["labels"], dim=0)
        evaluation_folder = self.get_evaluation_folder(iteration=iteration)
        evaluation_folder.mkdir(parents=True, exist_ok=True)
        number_classes = len(self.class_names)
        files, images = {}, {}

        # Headline metrics: from the confusion matrix for a single class per sample, its non-zero cells only above
        # MAXIMUM_DENSE_CONFUSION_CLASSES classes (3.8 GB dense at 21,842 classes), from the class decisions at 0.5
        # for several classes per sample
        if self.output_mode == "multi_class":
            confusion_matrix = compute_confusion_matrix(predicted_labels=probabilities.argmax(dim=1), labels=labels,
                                                        number_classes=number_classes,
                                                        sparse=number_classes > MAXIMUM_DENSE_CONFUSION_CLASSES)
            metrics = compute_metrics_from_confusion_matrix(confusion_matrix=confusion_matrix)
            top_k_name = f"Top-{self.top_k} Accuracy"
            headline_metrics = {"Accuracy": metrics["accuracy"], "Balanced Accuracy": metrics["balanced_accuracy"],
                                "Macro F1": metrics["macro_f1"],
                                top_k_name: compute_top_k_accuracy(
                                    top_classes=torch.cat(tensors=accumulator["top_classes"], dim=0), labels=labels)}
            # One-hot positives for the class thresholds, set as booleans without the int64 one-hot table, and the
            # confusion matrix saved as a table (its non-zero cells in 'confusion_cells.csv' when sparse)
            positive_masks = build_positive_masks(labels=labels, output_mode=self.output_mode,
                                                  number_classes=number_classes)
            files["Confusion Matrix Table"] = save_confusion_matrix_table(
                confusion_matrix=confusion_matrix, class_names=self.class_names, output_folder=evaluation_folder)
            support_column = self.CLASS_SUPPORT_COLUMN
        else:
            # Several classes per sample: the metrics of the class decisions at the multi-label threshold
            metrics = compute_multi_label_metrics(probabilities=probabilities, labels=labels,
                                                  threshold=MULTI_LABEL_THRESHOLD)
            headline_metrics = {"Subset Accuracy": metrics["subset_accuracy"], "Micro F1": metrics["micro_f1"],
                                "Macro F1": metrics["macro_f1"]}
            top_k_name = None
            positive_masks = labels >= 0.5
            support_column = "Positives"

        # Rates of the class decisions written in the console as badges coloured by their value, before the extra
        # metrics of the task (e.g. the sequence exact match) are added to the headline metrics
        graded_metrics = list(headline_metrics)

        # Threshold of every class reaching every target precision, saved for the deployment of the checkpoint: the
        # logit temperature of 1 of the probabilities they were found on (another temperature being saved from the
        # temperature explorer), the main target precision in 'target_precision' and 'classes', the others in
        # 'additional_targets'
        class_thresholds = [find_class_thresholds(probabilities=probabilities, positive_masks=positive_masks,
                                                  target_precision=target_precision)
                            for target_precision in self.target_precisions]
        thresholds_file = build_class_thresholds_file(class_names=self.class_names,
                                                      target_precisions=self.target_precisions,
                                                      target_thresholds=class_thresholds, logit_temperature=1.0)
        thresholds_path = evaluation_folder / "class_thresholds.json"
        thresholds_path.write_text(data=json.dumps(obj=thresholds_file, indent=4))
        files["Class Thresholds"] = thresholds_path

        # ROC and precision-recall curves of every class with the per-class report, the thresholds being marked on the
        # precision-recall curves
        class_curves = None
        if self.per_class_report:
            class_curves = compute_class_score_curves(probabilities=probabilities, positive_masks=positive_masks,
                                                      class_thresholds=class_thresholds)

        # Extra metrics of the task, e.g. the sequence exact match of the sequence labelling task
        headline_metrics.update(self.compute_extra_headline_metrics(accumulator=accumulator))

        # Confidence interval of the recall of every class, then the metrics of every class, saved whatever the
        # per-class report so that they stay available for many classes
        metrics["recall_lower"], metrics["recall_upper"] = self.compute_recall_intervals(
            accumulator=accumulator, probabilities=probabilities, labels=labels, metrics=metrics)
        class_rows = build_class_metrics_rows(class_names=self.class_names, metrics=metrics,
                                              class_thresholds=class_thresholds,
                                              target_precisions=self.target_precisions, class_curves=class_curves)
        files["Class Metrics"] = write_class_metrics_file(class_rows=class_rows, evaluation_folder=evaluation_folder)

        # Confusion matrix image of the per-class report, saved and logged to TensorBoard, its accuracies and shares
        # written as percentages; none for a sparse matrix: its classes, more than 1,000, would get under 2.4 pixels
        # each in the 2,400 pixels of the largest matrix (a ninth of a pixel at 21,842), and its drawing needs the
        # dense counts and shares in float64
        if self.output_mode == "multi_class" and self.per_class_report and not confusion_matrix.is_sparse:
            matrix_title = (f"Confusion Matrix · Iteration {iteration} · Accuracy "
                            f"{format_percentage(value=metrics['accuracy'])} · Balanced Accuracy "
                            f"{format_percentage(value=metrics['balanced_accuracy'])}")
            files["Confusion Matrix Image"], images["Confusion Matrix"] = save_confusion_matrix_image(
                confusion_matrix=confusion_matrix, class_names=self.class_names, output_folder=evaluation_folder,
                title=matrix_title, in_percent=True)

        # ROC and precision-recall curve images of the per-class report, saved in the evaluation folder and left out
        # of TensorBoard, whose sections they would crowd
        if class_curves is not None:
            curve_files, _ = save_score_curve_images(
                class_curves=class_curves, class_names=self.class_names, output_folder=evaluation_folder,
                title_suffix=f" · Iteration {iteration}", target_precisions=self.target_precisions, in_percent=True)
            files.update(curve_files)

        # Probabilities of the logits divided by every temperature of a grid, to choose the temperature of the export
        # from the score distribution of every class and its thresholds, with the per-class report of the classification
        if self.saves_temperature_explorer():
            weights_description = f" · {AVERAGED_WEIGHTS_LABEL}" if self.evaluating_averaged_weights else ""
            files["Temperature Explorer"] = save_temperature_explorer(
                class_logits=torch.cat(tensors=accumulator["logits"], dim=0), labels=labels,
                class_names=self.class_names, output_mode=self.output_mode, target_precisions=self.target_precisions,
                class_f1_scores=metrics["f1"], output_folder=evaluation_folder,
                title=f"Iteration {iteration}{weights_description}")
            # Logits kept next to the page up to MAXIMUM_EXPLORER_CLASSES classes, so that the serve script shows any
            # temperature and saves its thresholds with the page code of the day, without evaluating again
            if number_classes <= MAXIMUM_EXPLORER_CLASSES:
                files["Class Logits"] = save_class_logits(
                    class_logits=torch.cat(tensors=accumulator["logits"], dim=0), labels=labels,
                    class_names=self.class_names, output_mode=self.output_mode,
                    target_precisions=self.target_precisions, class_f1_scores=metrics["f1"],
                    output_folder=evaluation_folder, title=f"Iteration {iteration}{weights_description}")

        # Predictions of every evaluated sample, when asked
        if self.save_predictions:
            files["Predictions"] = self.write_predictions_file(accumulator=accumulator,
                                                               evaluation_folder=evaluation_folder)

        # Notes of the task, then the number of error images and their folder when some were saved
        notes = self.describe_extra_notes(accumulator=accumulator)
        if self.error_dumps_configuration["activated"]:
            error_counts = accumulator["error_counts"]
            notes.append(f"Error Images : {sum(error_counts.values())} in {len(error_counts)} class pairs, at most "
                         f"{self.error_dumps_configuration['maximum_per_class_pair']} per pair")
            if error_counts:
                files["Error Images"] = accumulator["errors_folder"]

        # Per-class table at the main target precision, the recall intervals and the thresholds of every target
        # precision (when several are given) in tables of their own, so that the per-class table stays within the width
        # of the report, their rates written as percentages
        tables = [build_class_metrics_table(class_rows=class_rows, target_precision=self.target_precision,
                                            support_column=support_column, in_percent=True),
                  build_recall_interval_table(class_rows=class_rows, support_key="samples",
                                              support_column=support_column, recall_columns=[("recall", "Recall")],
                                              interval_description=self.RECALL_INTERVAL_DESCRIPTION, in_percent=True)]
        if len(self.target_precisions) > 1:
            tables.append(build_class_thresholds_table(class_rows=class_rows, target_precisions=self.target_precisions,
                                                       class_curves=class_curves))

        return {"evaluated_samples": self.describe_evaluated_samples(accumulator=accumulator),
                "metrics": headline_metrics, "notes": notes, "tables": tables,
                # Curves of the headline metrics in TensorBoard, without the top-k accuracy of the report
                "scalars": {metric_name: value for metric_name, value in headline_metrics.items()
                            if metric_name != top_k_name},
                "class_scalars": build_class_metric_scalars(class_names=self.class_names, metrics=metrics),
                "images": images, "files": files,
                "headline_metric": "Accuracy" if self.output_mode == "multi_class" else "Subset Accuracy",
                # Every headline metric of the classification-like tasks is a rate, written as a percentage
                "percent_metrics": list(headline_metrics), "graded_metrics": graded_metrics}

    def get_label_caption(self, label: torch.Tensor) -> str:
        """
        Describes the label of one sample with its class names, for the captions of the input viewer.

        Args:
            label (torch.Tensor): The class index, or the multi-hot vector in multi-label mode, of the sample.

        Returns:
            str: The class names of the sample, 'none' for a multi-label sample without class.
        """
        if self.output_mode == "multi_class":
            return self.class_names[int(label)]
        class_indices = torch.nonzero(input=label >= 0.5).flatten().tolist()
        return ", ".join(self.class_names[class_index] for class_index in class_indices) or "none"

    def build_input_windows(self, batch: Dict[str, Any], sample_index: int, split_name: str) -> List[ViewerWindow]:
        """
        Draws one image for the input viewer and the input samples of a training launch: the image as the network
        receives it, next to an information panel holding its class and its augmentations.

        Args:
            batch (Dict[str, Any]): The batch holding the image, augmented for the training split, on the CPU.
            sample_index (int): The index of the image in the batch.
            split_name (str): "Training", "Validation" or "Test", the title of the window.

        Returns:
            List[ViewerWindow]: The window of the image.
        """
        # The class of the image, followed by the augmentations drawn for it
        class_line = f"Class : {self.get_label_caption(label=batch['labels'][sample_index])}"
        augmentation_lines = self.describe_input_augmentations(batch=batch, sample_index=sample_index,
                                                               split_name=split_name)
        return [ViewerWindow(image=batch["images"][sample_index], bounding_boxes=None, labels=None, label_names=None,
                             title=split_name, target_lines=[class_line], augmentation_lines=augmentation_lines,
                             display_input_size=self.input_image_size)]
