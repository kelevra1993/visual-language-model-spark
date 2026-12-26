"""
Trainer of the object detection task: the COCO-format loaders, the two-stage detector with its four losses, the
geometric augmentations moving the bounding boxes, the anchor recall of the training and test objects measured at the
first launch of a run into anchor_recall.csv and anchor_recall.png (and of every split by the
'compute_anchor_coverage' diagnosis mode, its tables coloured, which then exits), and the evaluation of the
checkpoints on the test split with the mean average precision and the mean average recall (all the objects and every
object size) and the average precision of every class, the proposal recall, the score threshold of every class reaching
the target precision, the confusion matrix and the error images of the detections the deployed detector returns, and the
sample images of fixed test images with their true and detected boxes, every detection captioned with its overlap with
the object it is matched to, and, with 'evaluation.save_predictions', every detection of every test image restored to
its original image in predictions.jsonl, so that other metrics can be computed later without running the model. The
'view_training_targets' diagnosis mode shows the anchors, proposals and sampled regions
of interest the losses are computed on for every training image, then exits. With a teacher run ('Distillation'), the
teacher classifies the proposals sampled by the detector, whose softened probabilities it learns, and its detections
become the boxes of the images without labels, the uncertain ones being ignored when a lower score is set; the box
offsets, the feature maps and the objectness of the region proposals of the teacher are distilled too when their
weight is above 0, and the agreement with the teacher and its number of boxes per image are tracked. Registered for
the object detection task in the task registry, and extended by the instance segmentation trainer, whose teacher also
gives the masks of the images without labels and teaches the masks of the positive proposals.
"""

import csv
import json
import math
import cv2
import numpy as np
import torch

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from vision_training.core.contracts import SAMPLE_IDENTIFIERS_KEY, DetectionBatch, EvaluationResults
from vision_training.data.detection.coco_dataset import CocoDetectionDataset
from vision_training.data.augmentations import MINIMUM_BOX_SIDE
from vision_training.data.loaders import get_detection_dataloaders
from vision_training.data.preprocessing import compute_image_window, restore_boxes_to_original_image
from vision_training.evaluation.classification.class_metrics_report import write_target_precision
from vision_training.evaluation.classification.confusion_matrix import (save_confusion_matrix_image,
                                                                        save_confusion_matrix_table)
from vision_training.evaluation.detection.anchor_recall_figure import draw_anchor_recall_figure
from vision_training.evaluation.detection.average_precision_report import (describe_detection_selection,
                                                                          summarise_average_precisions)
from vision_training.evaluation.detection.detection_confusion import (BACKGROUND_CLASS_INDEX,
                                                                      MATCHING_INTERSECTION_OVER_UNION_THRESHOLD,
                                                                      PRECISION_SCORE_THRESHOLDS,
                                                                      add_to_confusion_matrix,
                                                                      build_score_precision_table,
                                                                      compute_class_precision_recall,
                                                                      compute_overlap_matrix,
                                                                      gather_detection_overlaps, group_image_errors,
                                                                      match_image_detections,
                                                                      summarise_confusion_matrix)
from vision_training.evaluation.detection.object_sizes import OBJECT_SIZE_NAMES, compute_box_areas
from vision_training.evaluation.detection.region_recall import (
    accumulate_proposal_recall, compute_best_anchor_overlaps, create_proposal_recall_accumulator,
    describe_proposal_selection, gather_object_boxes, summarise_anchor_recall, summarise_proposal_recall)
from vision_training.evaluation.evaluation_report import write_class_metrics_file
from vision_training.evaluation.report_formatting import (CONFUSION_MATRIX_NOTE_TITLE, build_table_renderables,
                                                         format_report_value, print_report)
from vision_training.losses.distillation_losses import (compute_attention_transfer_loss,
                                                        compute_bounded_regression_loss, compute_distillation_loss,
                                                        compute_objectness_distillation_loss)
from vision_training.models.detection.box_operations import get_intersection_over_union
from vision_training.models.detection.region_proposer import get_objectness_maps
from vision_training.models.detection.two_stage_detector import TwoStageDetector
from vision_training.trainers.coco_split_trainer import CocoSplitTrainer
from vision_training.trainers.metric_tracking import MetricTracker
from vision_training.trainers.speed_benchmark import move_batch
from vision_training.utilities.os_utilities import format_path_link, print_color
from vision_training.utilities.visualization import (TRAINING_TARGET_VIEWER_NAME, PanelTable, ViewerWindow,
                                                     build_detection_sample_grid, build_training_target_grid,
                                                     convert_image_to_array, view_input_data)

# Files of the recalls of the anchors and their figure, in the run folder, and of the proposals, in the evaluation
# folder of every checkpoint
ANCHOR_RECALL_FILE_NAME = "anchor_recall.csv"
ANCHOR_RECALL_FIGURE_NAME = "anchor_recall.png"
PROPOSAL_RECALL_FILE_NAME = "proposal_recall.csv"

# File of the detections of every test image ('evaluation.save_predictions'), one JSON line per image, in the evaluation
# folder of every checkpoint, with the decimals kept for the boxes (in original image pixels) and the scores
PREDICTIONS_FILE_NAME = "predictions.jsonl"
PREDICTION_BOX_DECIMALS = 2
PREDICTION_SCORE_DECIMALS = 6

# Splits whose anchor recall the first launch of a run measures and saves, with the setting giving their folder: the
# objects the anchors are trained on, and those the evaluation scores
ANCHOR_RECALL_SPLITS = {"Training": "train_data_folder", "Test": "test_data_folder"}

# Training target viewer ('view_training_targets'): the sampled negative anchors and regions of interest drawn per image
# (evenly spread over the sampled ones, which number in the hundreds), and the best proposals drawn
DRAWN_NEGATIVE_TARGETS = 20
DRAWN_PROPOSALS = 20


def read_anchor_recall_settings(file_path: Path) -> Optional[Tuple[Dict[str, str], float]]:
    """
    Reads what the anchor_recall.csv of an earlier launch of the run measured, so that a resumed launch keeps the file
    and its figure instead of measuring the same splits again, and measures them again when the split folders or the
    threshold changed.

    Args:
        file_path (Path): The anchor_recall.csv of the run folder.

    Returns:
        Optional[Tuple[Dict[str, str], float]]: The folder of every measured split keyed by split name, and the
            intersection over union threshold, or None without file or for a file written before the splits were
            recorded (no 'split' column).
    """
    if not file_path.exists():
        return None
    with open(file=file_path, newline="", encoding="utf-8") as anchor_recall_file:
        rows = list(csv.DictReader(anchor_recall_file))
    if not rows or "split" not in rows[0]:
        return None
    return ({row["split"]: row["split_folder"] for row in rows}, float(rows[0]["iou_threshold"]))


def describe_anchor_recall(rows: List[Dict[str, Any]], split_name: str) -> str:
    """
    Writes the console line of the anchor recall of one split at the first launch of a run, its table being drawn in
    anchor_recall.png instead: the objects, their recall in all the levels, and that of the smallest size holding
    objects, the objects the anchors miss first.

    Args:
        rows (List[Dict[str, Any]]): The rows of summarise_anchor_recall, all the objects first, then every size.
        split_name (str): The name of the split, e.g. "Training".

    Returns:
        str: The line, e.g. "Anchor Recall Of The 703 879 Training Objects: 64.04 % In All Levels, 8.11 % For The
            Smallest Objects (Extra Small)", without the smallest objects for a split without objects.
    """
    all_objects_row = rows[0]
    line = (f"Anchor Recall Of The {MetricTracker.format_grouped_number(value=all_objects_row['count'])} {split_name} "
            f"Objects: {format_report_value(value=all_objects_row['recall_all_levels'], in_percent=True)} In All "
            f"Levels")

    # Recall of the smallest size holding objects, the sizes being in increasing order after all the objects
    sized_rows = [row for row in rows[1:] if row["count"] > 0]
    if not sized_rows:
        return line
    return (f"{line}, {format_report_value(value=sized_rows[0]['recall_all_levels'], in_percent=True)} For The "
            f"Smallest Objects ({OBJECT_SIZE_NAMES[sized_rows[0]['objects']]})")


def select_evenly_spread(indices: torch.Tensor, count: int) -> torch.Tensor:
    """
    Picks at most a given number of entries evenly spread over a list of indices, for the training target viewer: the
    sampled negative anchors and regions of interest drawn on an image, which number in the hundreds and would hide
    the image. The same entries are picked at every call, the first and the last included.

    Args:
        indices (torch.Tensor): The [N] indices to pick from.
        count (int): The largest number of indices picked.

    Returns:
        torch.Tensor: The [min(N, count)] picked indices, in their order.
    """
    if indices.shape[0] <= count:
        return indices
    return indices[torch.linspace(start=0, end=indices.shape[0] - 1, steps=count).round().long()]


# Distillation losses a teacher run adds to the one of the sampled proposals when their weight is above 0: the output
# key of every loss, with the setting of the 'Distillation' section holding its weight, its display name and its name
# in the experiment information
DETECTION_DISTILLATION_LOSSES = {
    "distillation_box_loss": ("box_weight", "Distillation Box Loss", "box distillation"),
    "distillation_feature_loss": ("feature_weight", "Distillation Feature Loss", "feature distillation"),
    "distillation_proposal_loss": ("proposal_weight", "Distillation Proposal Loss", "region proposal distillation")}


class DetectionTrainer(CocoSplitTrainer):
    """
    Trainer of the object detection task: the two-stage detector trained on COCO-format datasets, with its four
    losses tracked, bounding boxes moved by the geometric augmentations, and every evaluated checkpoint scored with
    the mean average precision on the test split.
    """

    TASK_NAME = "object_detection"

    # Whether the loaders give the binary mask of every object, for the instance segmentation subclass
    LOAD_INSTANCE_MASKS = False

    # Method of the model running its stages, which the distillation runs on the student and on its teacher, and the
    # distillation losses added when their weight is above 0, the instance segmentation subclass adding its masks
    STAGES_METHOD_NAME = "forward_detection_stages"
    OPTIONAL_DISTILLATION_LOSSES = DETECTION_DISTILLATION_LOSSES

    # Whether the task reads 'evaluation.save_predictions' and writes the predictions file of its evaluations: the
    # object detection only, the instance segmentation subclass having no such setting
    WRITES_PREDICTIONS = True

    # Whether the test loader also gives the objects at the original resolution of the images, set by the instance
    # segmentation subclass from 'evaluation.original_resolution' to score its boxes and masks at that resolution
    original_resolution = False

    # Whether the loaders give the masks as one instance index map per image, set by the instance segmentation
    # subclass from 'Data.instance_index_maps'
    instance_index_maps = False

    # Overlap matching the detections to the objects for the class thresholds, the confusion matrix and the error
    # images, the one of the headline metric: the boxes, or the masks for the instance segmentation subclass
    MATCHING_OVERLAP_TYPE = "boxes"

    # The losses of the detection heads depend on the objects of every batch: the wrapper of a distributed training
    # looks for parameters left without gradient at every step, so that a batch leaving one out never stops the training
    FINDS_UNUSED_PARAMETERS = True

    def __init__(self, experiment_configuration: Dict[str, Any], model_configuration: Dict[str, Any],
                 configuration_path: str | Path) -> None:
        """
        Reads the detection evaluation settings (score thresholds, target precision of the class thresholds, error
        images), then prepares the training run through the general trainer.

        Args:
            experiment_configuration (Dict[str, Any]): The processed 'ExperimentConfiguration' section.
            model_configuration (Dict[str, Any]): The processed model sections (Data, Backbone, DetectionLevels,
                RegionProposal, Detector).
            configuration_path (str | Path): The file path to the original YAML configuration used for this run.
        """
        # Score threshold of the detections kept for the mAP, lower than the deployment one so that the
        # precision-recall curves keep their low-confidence end (check_detection_evaluation_configuration refuses it
        # above the deployment one, whose detections the confusion matrix and the images keep among these)
        self.evaluation_score_threshold = experiment_configuration["evaluation"]["score_threshold"]

        # Score threshold of the deployment, keeping the detections of the sample images, the confusion matrix and the
        # error images, so that they show what the deployed detector returns
        self.deployment_score_threshold = model_configuration["Detector"]["inference"]["score_threshold"]

        # Detections and proposals the tables of the report are computed from, written in brackets after their titles
        # so that the reader knows which score, or which proposals, every table starts from
        self.detection_selection = describe_detection_selection(
            score_threshold=self.evaluation_score_threshold,
            maximum_detections=model_configuration["Detector"]["inference"]["maximum_detections"])
        region_proposal_configuration = model_configuration["RegionProposal"]
        self.proposal_selection = describe_proposal_selection(
            pre_nms_proposals=region_proposal_configuration["inference"]["pre_nms_proposals"],
            post_nms_proposals=region_proposal_configuration["inference"]["post_nms_proposals"],
            nms_iou_threshold=region_proposal_configuration["nms_iou_threshold"],
            per_level=region_proposal_configuration["proposal_selection"] == "per_level")

        # Whether the mean average precision, mean average recall and proposal recall tables show the rows of the
        # object sizes and of the levels, the files and the TensorBoard scalars keeping them all
        self.size_report = experiment_configuration["evaluation"]["size_report"]

        # Precision targeted by the score threshold of every class, and the error images of the evaluation
        self.target_precision = experiment_configuration["evaluation"]["target_precision"]
        self.error_dumps_configuration = experiment_configuration["evaluation"]["error_dumps"]

        # Detections of every test image written to predictions.jsonl at every evaluation, for the object detection
        self.save_predictions = (experiment_configuration["evaluation"]["save_predictions"] if self.WRITES_PREDICTIONS
                                 else False)
        super().__init__(experiment_configuration=experiment_configuration, model_configuration=model_configuration,
                         configuration_path=configuration_path)

    def build_dataloaders(self) -> Tuple[Iterable, Optional[Iterable], Iterable]:
        """
        Builds the COCO detection loaders of the three splits, names the classes after the categories of the test
        split for the per-class report, with a colour per class for the sample images, and keeps the file name of
        every test image, which names the sample images. The test loader also gives the objects at the original
        resolution of the images when the evaluation is made at that resolution, and the loaders give one instance
        index map per image instead of its masks with 'Data.instance_index_maps' (instance segmentation only).

        Returns:
            Tuple[Iterable, Optional[Iterable], Iterable]: The training, validation (None when it is not
                built) and test loaders.
        """
        # Class names, class colours and test image names from the test manifest, then the loaders of the three splits
        self.read_test_manifest()
        return get_detection_dataloaders(experiment_configuration=self.experiment_configuration,
                                         model_configuration=self.model_configuration, batch_size=self.batch_size,
                                         load_instance_masks=self.LOAD_INSTANCE_MASKS,
                                         load_instance_index_maps=self.instance_index_maps,
                                         load_original_instances=self.original_resolution,
                                         build_validation_loader=self.builds_validation_loader)

    def analyse_training_data(self) -> Dict[str, Path]:
        """
        Measures at the first launch of a run how well the anchors of the detector fit the objects of the training and
        test splits, before training on them: the share of the objects with an anchor overlapping them by at least the
        foreground threshold of the region proposal network, in every level and in all of them, for all the objects
        and every object size. Saved to anchor_recall.csv and drawn in anchor_recall.png in the run folder, the console
        giving one line per split; a later launch keeps both files when they measured the same split folders at the
        same threshold, and measures again otherwise. The objects are read from the annotations without loading any
        image.

        Returns:
            Dict[str, Path]: The 'Anchor Recall' file and the 'Anchor Recall Figure' written by this launch, sent to
                MLflow, or none when the files of an earlier launch are kept.
        """
        intersection_over_union_threshold = self.model_configuration["RegionProposal"]["foreground_iou_threshold"][
            "min"]
        split_folders = {split_name: str(self.experiment_configuration[folder_setting])
                         for split_name, folder_setting in ANCHOR_RECALL_SPLITS.items()}
        file_path = self.experiment_folder / ANCHOR_RECALL_FILE_NAME
        figure_path = self.experiment_folder / ANCHOR_RECALL_FIGURE_NAME

        # Files of an earlier launch kept when they measured the same split folders at the same threshold, the
        # threshold read back from the 6 decimals of the file
        recorded_settings = read_anchor_recall_settings(file_path=file_path)
        if figure_path.exists() and recorded_settings is not None and recorded_settings[0] == split_folders and (
                math.isclose(recorded_settings[1], intersection_over_union_threshold, abs_tol=1e-6)):
            print_color(color="blue", output=f"Anchor recall measured at the first launch of the run: "
                                             f"{format_path_link(path=figure_path)}")
            return {}

        # Recall of every split at the foreground threshold of the region proposal network, one console line each
        rows, tables = [], []
        for split_name, folder_setting in ANCHOR_RECALL_SPLITS.items():
            data_loader = self.train_dataloader if folder_setting == "train_data_folder" else self.test_dataloader
            anchor_recall = self.measure_anchor_recall(
                dataset=data_loader.dataset, split_name=split_name,
                intersection_over_union_threshold=intersection_over_union_threshold,
                threshold_setting="RegionProposal.foreground_iou_threshold.min", show_progress=False,
                print_table=False)
            rows += [{"split": split_name, "split_folder": split_folders[split_name],
                      "iou_threshold": intersection_over_union_threshold, **row} for row in anchor_recall["rows"]]
            tables.append(anchor_recall["table"])
            print_color(color="blue", output=describe_anchor_recall(rows=anchor_recall["rows"], split_name=split_name))

        # Rows of every split in the file, and their tables drawn one under the other
        write_class_metrics_file(class_rows=rows, evaluation_folder=self.experiment_folder,
                                 file_name=ANCHOR_RECALL_FILE_NAME)
        draw_anchor_recall_figure(tables=tables, output_path=figure_path)
        print_color(color="blue", output=f"Anchor recall of every object size: {format_path_link(path=figure_path)}")
        return {"Anchor Recall": file_path, "Anchor Recall Figure": figure_path}

    def uses_exiting_diagnosis_mode(self) -> bool:
        """
        Tells whether a diagnosis mode ends the program before the training: the input viewer and the speed benchmark
        of every task (BaseTrainer.uses_exiting_diagnosis_mode), the anchor coverage of the splits
        ('diagnosis_modes.compute_anchor_coverage'), which checks the anchor setting without creating the run folder,
        or the training target viewer ('diagnosis_modes.view_training_targets').

        Returns:
            bool: Whether the program exits after the diagnosis.
        """
        return (super().uses_exiting_diagnosis_mode() or self.diagnosis_modes["compute_anchor_coverage"]["activated"]
                or self.diagnosis_modes["view_training_targets"])

    def diagnose_data_splits(self) -> None:
        """
        Prints the anchor coverage of the training, validation and test splits when
        'diagnosis_modes.compute_anchor_coverage' is activated: for every split, the share of its objects with an anchor
        overlapping them by at least the 'iou_threshold' of the mode, in every level and in all of them, for all the
        objects and every object size, its recalls coloured from red to green, so that the anchor setting can be
        checked against every split before a launch. Nothing is written; the trainer exits afterwards.
        """
        anchor_coverage_configuration = self.diagnosis_modes["compute_anchor_coverage"]
        if not anchor_coverage_configuration["activated"]:
            return None

        # One table per split, each read with a progress bar over its images
        for split_name, data_loader in [("Training", self.train_dataloader), ("Validation", self.validation_dataloader),
                                        ("Test", self.test_dataloader)]:
            self.measure_anchor_recall(
                dataset=data_loader.dataset, split_name=split_name,
                intersection_over_union_threshold=anchor_coverage_configuration["iou_threshold"],
                threshold_setting="ExperimentConfiguration.diagnosis_modes.compute_anchor_coverage.iou_threshold",
                show_progress=True, print_table=True)
        return None

    def measure_anchor_recall(self, dataset: CocoDetectionDataset, split_name: str,
                              intersection_over_union_threshold: float, threshold_setting: str,
                              show_progress: bool, print_table: bool) -> Dict[str, Any]:
        """
        Measures the anchor recall of one split, shared by the check of the training and test splits at the first
        launch of a run (analyse_training_data) and the anchor coverage diagnosis mode (diagnose_data_splits), which
        prints its table: the boxes of the objects read from the annotations without loading any image, the best
        anchor of every object in every level found from the anchor grid of the level, then the recall of every level
        and of all of them at the threshold, for every object size relative to the network input.

        Args:
            dataset (CocoDetectionDataset): The dataset of the split.
            split_name (str): The name of the split in the console, e.g. 'Training'.
            intersection_over_union_threshold (float): The minimum overlap for an object to be covered.
            threshold_setting (str): The configuration setting giving the threshold, named in the legend of the table.
            show_progress (bool): Whether a progress bar follows the images of the split.
            print_table (bool): Whether the table is printed in the console, with the layout of the report.

        Returns:
            Dict[str, Any]: The 'rows' and 'table' of the anchor recall (summarise_anchor_recall).
        """
        # Best anchor of every object of the split in every level
        object_boxes = gather_object_boxes(dataset=dataset, progress_description=(
            f"Gathering The {split_name} Objects" if show_progress else None))
        best_anchor_overlaps = compute_best_anchor_overlaps(
            object_boxes=object_boxes, level_anchor_generators=self.model.get_level_anchor_generators())
        anchor_recall = summarise_anchor_recall(
            best_anchor_overlaps=best_anchor_overlaps, object_areas=compute_box_areas(boxes=object_boxes),
            image_side=dataset.image_size, intersection_over_union_threshold=intersection_over_union_threshold,
            split_name=split_name, threshold_setting=threshold_setting)

        # Table printed with the layout of the report, its recalls coloured
        if print_table:
            print_color(color="blue", output=f"Anchor Recall Of The {object_boxes.shape[0]} {split_name} Objects...",
                        add_separators=True)
            print_report(renderables=build_table_renderables(table=anchor_recall["table"]))
        return anchor_recall

    def view_training_targets(self) -> None:
        """
        Shows the training targets of the training images when 'diagnosis_modes.view_training_targets' is on, so that
        the user checks what the losses of the detector are computed on before a training (anchors badly placed on
        the objects, proposals missing them, too few positive regions of interest): every training batch is prepared
        and augmented as by the training step, then run through the model in training mode with its ground truth
        (compute_training_targets), and every image is shown in one window of the input viewer (view_input_data) with
        the anchors, proposals and regions of interest its losses were computed on, and the mask targets of a few
        positive regions for the instance segmentation (build_training_target_windows). The model holds the weights of
        the last checkpoint of the run folder when there is one, read without writing anything, its initial weights
        otherwise, so that the proposals are those of the trained network. Pressing ENTER closes the viewer, after
        which the program exits without training; without a display, the viewer is skipped like the input viewer.
        """
        if not self.diagnosis_modes["view_training_targets"]:
            return None

        # Weights of the last checkpoint of the run, named in the console and in the panel of every window
        checkpoint_iteration = self.load_last_checkpoint_weights()
        weights_description = "initial (no checkpoint in the run folder)" if checkpoint_iteration is None else (
            f"iteration {MetricTracker.format_grouped_number(value=checkpoint_iteration)} of the run")
        print_color(color="red", output="View Of The Training Targets Of The Training Images", add_separators=True)
        print_color(color="green", output=f"Weights : {weights_description}")
        print_color(color="green", output="Press SPACE To Navigate, Press ENTER To Stop Viewing And Exit")

        # Every training batch prepared and augmented as by the training step, its targets computed in training mode
        self.set_training_mode()
        for batch_index, loader_batch in enumerate(self.train_dataloader):
            batch = self.augment_input_batch(batch=self.prepare_batch(batch=loader_batch))
            with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                training_targets = self.compute_training_targets(batch=batch)

            # Batch and targets brought back to the CPU, then one window per image
            batch = move_batch(batch=batch, device=torch.device("cpu"), pin_memory=False)
            training_targets = move_batch(batch=training_targets, device=torch.device("cpu"), pin_memory=False)
            for sample_index in range(batch["images"].shape[0]):
                windows = self.build_training_target_windows(
                    batch=batch, training_targets=training_targets, sample_index=sample_index,
                    batch_index=batch_index, weights_description=weights_description)
                if view_input_data(windows=windows, viewer_name=TRAINING_TARGET_VIEWER_NAME):
                    return None
        return None

    def compute_training_targets(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Runs the detector on a prepared and augmented training batch with its ground truth, as the training step does,
        and gives the targets its losses were computed on, for the training target viewer: the training targets of
        forward_detection_stages. The instance segmentation trainer adds the mask targets of its stages.

        Args:
            batch (Dict[str, Any]): The prepared and augmented training batch.

        Returns:
            Dict[str, torch.Tensor]: The training targets of the batch (see TwoStageDetector.forward_detection_stages).
        """
        return self.model.forward_detection_stages(input_tensor=batch["images"],
                                                   ground_truth_bounding_boxes=batch["bounding_boxes"],
                                                   ground_truth_labels=batch["labels"])["training_targets"]

    def build_training_target_windows(self, batch: Dict[str, Any], training_targets: Dict[str, torch.Tensor],
                                      sample_index: int, batch_index: int,
                                      weights_description: str) -> List[ViewerWindow]:
        """
        Draws the training targets of one training image for the training target viewer: the anchors, proposals and
        sampled regions of interest side by side (build_training_target_grid), the mask targets of the instance
        segmentation under them (build_mask_target_section), next to an information panel counting them per kind and
        per object, the weights the proposals come from, and the augmentations of the image.

        Args:
            batch (Dict[str, Any]): The prepared and augmented training batch, on the CPU.
            training_targets (Dict[str, torch.Tensor]): The training targets of the batch, on the CPU.
            sample_index (int): The index of the image in the batch.
            batch_index (int): The position of the batch in the pass of the viewer over the training split.
            weights_description (str): The weights of the model, e.g. "iteration 5 000 of the run".

        Returns:
            List[ViewerWindow]: The window of the image.
        """
        ground_truth_boxes = batch["bounding_boxes"][sample_index].float()
        ground_truth_labels = batch["labels"][sample_index]
        object_names = [f"#{object_index + 1} {self.class_names[int(label)]}"
                        for object_index, label in enumerate(ground_truth_labels.tolist())]
        anchors = training_targets["anchors"].float()

        # Anchors of the region proposal losses: the sampled positives with the object they regress to, and a few of
        # the sampled negatives
        anchor_labels = training_targets["anchor_labels"][sample_index]
        positive_anchor_mask = training_targets["sampled_positive_anchors"][sample_index]
        negative_anchor_indices = torch.nonzero(
            input=training_targets["sampled_negative_anchors"][sample_index]).flatten()
        drawn_negative_anchors = select_evenly_spread(indices=negative_anchor_indices, count=DRAWN_NEGATIVE_TARGETS)
        positive_anchor_targets = training_targets["anchor_target_boxes"][sample_index][positive_anchor_mask].float()
        anchor_counts = [int((positive_anchor_targets == object_box).all(dim=1).sum()) for object_box in
                         ground_truth_boxes]

        # Proposals of the region proposal filter, the survivors of its suppression only, the best ones drawn, and the
        # best overlap of every object with them
        valid_proposals = training_targets["valid_proposal_mask"][sample_index]
        proposal_boxes = training_targets["proposal_boxes"][sample_index][valid_proposals].float()
        proposal_scores = training_targets["proposal_scores"][sample_index][valid_proposals].float()
        drawn_proposals = torch.argsort(input=proposal_scores, descending=True)[:DRAWN_PROPOSALS]
        best_proposal_overlaps = get_intersection_over_union(boxes_1=ground_truth_boxes,
                                                             boxes_2=proposal_boxes).amax(dim=1) \
            if proposal_boxes.shape[0] > 0 else torch.zeros(size=(ground_truth_boxes.shape[0],))

        # Regions of interest sampled for the detection losses of this image, the ground truth copies apart
        image_rows = training_targets["sampled_proposals"][:, 0].round().long() == sample_index
        region_boxes = training_targets["sampled_proposals"][image_rows, 1:].float()
        positive_regions = training_targets["sampled_labels"][image_rows] > 0
        ground_truth_copies = training_targets["sampled_ground_truth_copies"][image_rows]
        matched_objects = training_targets["sampled_matched_ground_truth_indices"][image_rows]
        negative_region_indices = torch.nonzero(input=~positive_regions).flatten()
        drawn_negative_regions = select_evenly_spread(indices=negative_region_indices, count=DRAWN_NEGATIVE_TARGETS)

        # The three panels, with the mask targets of the instance segmentation under them
        image = convert_image_to_array(image=self.get_input_sample_image(batch=batch, sample_index=sample_index))
        target_image = build_training_target_grid(
            image=image, ground_truth_boxes=ground_truth_boxes.numpy(), ground_truth_captions=object_names,
            positive_anchors=anchors[positive_anchor_mask].numpy(),
            negative_anchors=anchors[drawn_negative_anchors].numpy(),
            proposals=proposal_boxes[drawn_proposals].numpy(),
            positive_regions=region_boxes[positive_regions & ~ground_truth_copies].numpy(),
            ground_truth_copies=region_boxes[ground_truth_copies].numpy(),
            negative_regions=region_boxes[drawn_negative_regions].numpy())
        mask_target_image, mask_target_lines = self.build_mask_target_section(
            batch=batch, training_targets=training_targets, sample_index=sample_index, width=target_image.shape[1])
        if mask_target_image is not None:
            stacked_image = np.zeros(shape=(target_image.shape[0] + mask_target_image.shape[0],
                                            max(target_image.shape[1], mask_target_image.shape[1]), 3), dtype=np.uint8)
            stacked_image[:target_image.shape[0], :target_image.shape[1]] = target_image
            stacked_image[target_image.shape[0]:, :mask_target_image.shape[1]] = mask_target_image
            target_image = stacked_image

        # Counts of every kind of target, then a table of the targets of every object
        number_anchors = int(anchor_labels.shape[0])
        number_regions = int(region_boxes.shape[0])
        number_positive_regions = int(positive_regions.sum())
        region_settings = self.model_configuration["Detector"]
        anchor_settings = self.model_configuration["RegionProposal"]
        format_count = MetricTracker.format_grouped_number
        target_lines = [
            f"Image : {sample_index + 1} of {batch['images'].shape[0]} of training batch {batch_index + 1}",
            f"Weights : {weights_description}", "",
            f"Anchors : {format_count(value=number_anchors)} (green: sampled positives, red: "
            f"{len(drawn_negative_anchors)} of the sampled negatives)",
            f"    Foreground : {format_count(value=int((anchor_labels == 1).sum()))}, "
            f"{format_count(value=int(positive_anchor_mask.sum()))} sampled (at most "
            f"{anchor_settings['number_training_positives']})",
            f"    Background : {format_count(value=int((anchor_labels == 0).sum()))}, "
            f"{format_count(value=len(negative_anchor_indices))} sampled",
            f"    Ignored : {format_count(value=int((anchor_labels == -1).sum()))}",
            f"Proposals : {format_count(value=int(valid_proposals.sum()))} kept by the filter of "
            f"{format_count(value=int(valid_proposals.shape[0]))} slots, the best {len(drawn_proposals)} drawn",
            *([f"    Objectness : {float(proposal_scores.max()):.2f} to {float(proposal_scores.min()):.2f}"]
              if proposal_scores.shape[0] > 0 else []),
            f"Sampled RoIs : {format_count(value=number_regions)}, {format_count(value=number_positive_regions)} "
            f"positive ({100 * number_positive_regions / max(number_regions, 1):.2f} %)",
            f"    Positives : {int((positive_regions & ~ground_truth_copies).sum())} proposals and "
            f"{int(ground_truth_copies.sum())} ground truth copies (dashed), at most "
            f"{region_settings['number_training_positives']} of the {region_settings['total_training_samples']} samples",
            f"    Negatives : {format_count(value=len(negative_region_indices))}, {len(drawn_negative_regions)} drawn"]
        if object_names:
            target_lines += [f"Objects : {len(object_names)}", PanelTable(
                row_titles=("Object", "Positive anchors", "Best proposal IoU", "Positive RoIs"),
                columns=[(object_name, str(anchor_counts[object_index]),
                          f"{float(best_proposal_overlaps[object_index]):.2f}",
                          str(int(((matched_objects == object_index) & positive_regions).sum())))
                         for object_index, object_name in enumerate(object_names)])]
        else:
            target_lines.append("Objects : none")
        augmentation_lines = self.describe_input_augmentations(batch=batch, sample_index=sample_index,
                                                               split_name="Training", label_names=self.class_names)
        return [ViewerWindow(image=torch.from_numpy(target_image).permute(2, 0, 1), bounding_boxes=None, labels=None,
                             label_names=None, title="Training Targets", target_lines=target_lines + mask_target_lines,
                             augmentation_lines=augmentation_lines, display_input_size=max(target_image.shape[:2]))]

    def build_mask_target_section(self, batch: Dict[str, Any], training_targets: Dict[str, torch.Tensor],
                                  sample_index: int, width: int) -> Tuple[Optional[np.ndarray], List[str]]:
        """
        Draws the mask targets of a training image under its training target grid in the training target viewer, with
        their lines of the information panel: none for the object detection, the instance segmentation trainer drawing
        the target and the predicted mask of a few positive regions of interest.

        Args:
            batch (Dict[str, Any]): The prepared and augmented training batch, on the CPU.
            training_targets (Dict[str, torch.Tensor]): The training targets of the batch, on the CPU.
            sample_index (int): The index of the image in the batch.
            width (int): The width of the training target grid in pixels.

        Returns:
            Tuple[Optional[np.ndarray], List[str]]: The image of the mask targets and their panel lines, None and none.
        """
        return None, []

    def build_model(self) -> TwoStageDetector:
        """
        Builds the two-stage detector from the model configuration.

        Returns:
            TwoStageDetector: The untrained detector.
        """
        return TwoStageDetector(configuration=self.model_configuration, device=self.device, dtype=self.dtype)

    def get_tracked_metrics(self) -> Dict[str, str]:
        """
        Lists the total loss and the four losses of the detector, tracked on every training and validation batch. With
        a teacher run, it adds the distillation loss of the sampled proposals, the distillation losses of the boxes,
        of the feature maps and of the region proposals whose weight is above 0 (OPTIONAL_DISTILLATION_LOSSES), the
        agreement of the detector with its teacher on the class of the sampled proposals, and the number of teacher
        boxes per image.

        Returns:
            Dict[str, str]: The display name of every tracked loss and batch metric.
        """
        tracked_metrics = {"total_loss": "Total Loss",
                           "region_proposal_classification_loss": "RPN Classification Loss",
                           "region_proposal_localisation_loss": "RPN Regression Loss",
                           "detection_classification_loss": "Detection Classification Loss",
                           "detection_regression_loss": "Detection Regression Loss"}
        if self.distills:
            tracked_metrics["distillation_loss"] = "Distillation Loss"
            tracked_metrics.update({
                loss_key: display_name
                for loss_key, (weight_key, display_name, _) in self.OPTIONAL_DISTILLATION_LOSSES.items()
                if self.distillation_configuration[weight_key] > 0})
            tracked_metrics["teacher_agreement"] = "Teacher Agreement"
            tracked_metrics["teacher_boxes_per_image"] = "Teacher Boxes Per Image"
        return tracked_metrics

    def get_percent_tracked_metrics(self) -> List[str]:
        """
        Lists the tracked batch metrics written as percentages in the console summary: the agreement of the detector
        with its teacher when a teacher run teaches it, none otherwise, the detector tracking only its losses.

        Returns:
            List[str]: The tracked keys written as percentages.
        """
        return ["teacher_agreement"] if self.distills else []

    def get_loss_weights(self) -> Optional[Dict[str, float]]:
        """
        Gives the weight of every loss of the detector in the total loss, 'Optimization.loss_weights': the four losses
        of the region proposal and detection heads, and the mask loss of the instance segmentation, which inherits it.
        With a teacher run, the distillation loss of the sampled proposals weighs 'Distillation.weight' (a) and the
        detection classification loss its own weight times 1 - a, the other losses keeping theirs, and the
        distillation losses of the boxes, feature maps and region proposals weigh their own setting
        (OPTIONAL_DISTILLATION_LOSSES).

        Returns:
            Optional[Dict[str, float]]: The weight of every loss output of the model.
        """
        loss_weights = dict(self.optimization_configuration["loss_weights"])
        if self.distills:
            weight = self.distillation_configuration["weight"]
            loss_weights["detection_classification_loss"] *= 1.0 - weight
            loss_weights["distillation_loss"] = weight
            loss_weights.update({loss_key: self.distillation_configuration[weight_key]
                                 for loss_key, (weight_key, _, _) in self.OPTIONAL_DISTILLATION_LOSSES.items()})
        return loss_weights

    def load_teacher_model(self) -> None:
        """
        Loads the teacher run of a distillation (BaseTrainer.load_teacher_model), then sets its detection score
        threshold to 'Distillation.pseudo_label_score_threshold', so that the detections it returns in evaluation mode
        are those kept as the boxes of the images without labels, or to the lower
        'Distillation.pseudo_label_ignore_score_threshold' when it is set, so that it also returns the uncertain
        detections that become the ignored boxes of these images (label_unlabelled_images).
        """
        super().load_teacher_model()
        ignore_score = self.distillation_configuration["pseudo_label_ignore_score_threshold"]
        self.teacher_model.detection_score_threshold = (
            self.distillation_configuration["pseudo_label_score_threshold"] if ignore_score is None else ignore_score)

    def print_distillation_settings(self) -> None:
        """
        Prints the distillation settings of the run in its experiment information
        (BaseTrainer.print_distillation_settings), then those of the detection alone: the weights of the distillation
        losses of the boxes, feature maps and region proposals (and of the masks of the instance segmentation) when
        one is above 0, and, with a folder of images without labels, the teacher scores from which a detection
        becomes one of their boxes or an ignored box.
        """
        super().print_distillation_settings()
        if not self.distills:
            return
        distillation_configuration = self.distillation_configuration

        # Weights of the distillation losses added to the one of the sampled proposals
        loss_weights = {console_name: distillation_configuration[weight_key]
                        for weight_key, _, console_name in self.OPTIONAL_DISTILLATION_LOSSES.values()}
        if any(loss_weight > 0 for loss_weight in loss_weights.values()):
            weight_texts = ", ".join(f"{console_name} {loss_weight:g}"
                                     for console_name, loss_weight in loss_weights.items())
            print_color(color="blue", output=f"- {'Other Loss Weights':<24}: {weight_texts}")

        # Teacher scores of the boxes of the images without labels
        if self.unlabelled_dataloader is not None:
            ignore_score = distillation_configuration["pseudo_label_ignore_score_threshold"]
            ignored_scores = "none ignored" if ignore_score is None else f"ignored from {ignore_score:g}"
            print_color(color="blue", output=(
                f"- {'Teacher Box Scores':<24}: boxes from "
                f"{distillation_configuration['pseudo_label_score_threshold']:g}, {ignored_scores}"))

    def prepare_batch(self, batch: Dict[str, Any]) -> DetectionBatch:
        """
        Moves the images, the per-image ground truth boxes and labels and the window of every image of a detection batch
        to the device, in the precision of the model (labels as int64 class indices), with the mask of the labelled
        images of a distillation batch holding images without labels.

        Args:
            batch (Dict[str, Any]): The batch dictionary yielded by a COCO loader.

        Returns:
            DetectionBatch: The batch ready for the detector.
        """
        prepared_batch = {"images": batch["images"].to(device=self.device, dtype=self.dtype),
                          "bounding_boxes": [box_tensor.to(device=self.device, dtype=self.dtype)
                                             for box_tensor in batch["bounding_boxes"]],
                          "labels": [label_tensor.to(device=self.device, dtype=torch.int64)
                                     for label_tensor in batch["labels"]],
                          "sample_identifiers": batch["sample_identifiers"],
                          "image_windows": batch["image_windows"].to(device=self.device, dtype=torch.float32)}

        # Mask of the labelled images of a training batch holding images without labels (merge_unlabelled_batch)
        if "labelled_mask" in batch:
            prepared_batch["labelled_mask"] = batch["labelled_mask"].to(device=self.device)
        return prepared_batch

    def augment_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Randomly augments the training images, moving their boxes with the geometric augmentations and dropping the
        boxes (with their labels) that leave the image.

        Args:
            batch (Dict[str, Any]): The training batch.

        Returns:
            Dict[str, Any]: The batch with its augmented images, boxes and labels, and the 'augmentation_reports' of
                its samples for the input viewer.
        """
        images, bounding_boxes, labels, _, _, _, augmentation_reports = self.data_augmenter.augment_batch(
            images=batch["images"], bounding_boxes=batch["bounding_boxes"], labels=batch["labels"])
        return {**batch, "images": images, "bounding_boxes": bounding_boxes, "labels": labels,
                "augmentation_reports": augmentation_reports}

    def merge_unlabelled_batch(self, batch: Dict[str, Any], unlabelled_batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Appends the images without labels of a distillation to a training batch (BaseTrainer.add_unlabelled_images),
        each with no box yet, the teacher giving them theirs in the forward pass, and with its window in the network
        input, the 'labelled_mask' telling the labelled images placed first apart.

        Args:
            batch (Dict[str, Any]): The training batch as the COCO loader gives it.
            unlabelled_batch (Dict[str, Any]): The batch of the unlabelled loader.

        Returns:
            Dict[str, Any]: The merged batch.
        """
        number_labelled = batch["images"].shape[0]
        number_unlabelled = unlabelled_batch["images"].shape[0]
        labelled_mask = torch.cat(tensors=[torch.ones(size=(number_labelled,), dtype=torch.bool),
                                           torch.zeros(size=(number_unlabelled,), dtype=torch.bool)])
        empty_boxes = [torch.zeros(size=(0, 4), dtype=torch.float32) for _ in range(number_unlabelled)]
        empty_labels = [torch.zeros(size=(0,), dtype=torch.int64) for _ in range(number_unlabelled)]
        return {**batch, "images": torch.cat(tensors=[batch["images"], unlabelled_batch["images"]], dim=0),
                "bounding_boxes": list(batch["bounding_boxes"]) + empty_boxes,
                "labels": list(batch["labels"]) + empty_labels,
                "sample_identifiers": torch.cat(tensors=[batch["sample_identifiers"],
                                                         unlabelled_batch["sample_identifiers"]], dim=0),
                "image_windows": torch.cat(tensors=[batch["image_windows"], unlabelled_batch["image_windows"]], dim=0),
                "labelled_mask": labelled_mask}

    def forward_pass(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs the detector with the ground truth of the batch, so that it samples its training targets and returns its
        four losses, with the windows of the images, to which the detections of the validation are clipped. With a
        teacher run, the teacher labels the images without labels and the two detectors are compared on the sampled
        proposals (forward_distillation_pass).

        Args:
            batch (Dict[str, Any]): The prepared batch.

        Returns:
            Dict[str, Any]: The detector outputs, with its four losses, and its distillation losses with a teacher.
        """
        if self.teacher_model is not None:
            return self.forward_distillation_pass(batch=batch)
        return self.training_model(input_tensor=batch["images"], image_windows=batch["image_windows"],
                                   ground_truth_bounding_boxes=batch["bounding_boxes"],
                                   ground_truth_labels=batch["labels"])

    def forward_distillation_pass(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs a training or validation batch of a distillation: the teacher runs in evaluation mode on the same
        augmented images (resized to its input size), on every image or on those without labels of a training batch
        only ('Distillation.unlabelled_images_only', select_distilled_images); its detections become the boxes of the
        images without labels (label_unlabelled_images); the detector then samples its training targets from the
        ground truth and these boxes, and the distillation losses compare the two detectors on the images the teacher
        saw (compute_distillation_outputs). Both models run the stages of their task (STAGES_METHOD_NAME), those of
        the instance segmentation adding the masks.

        Args:
            batch (Dict[str, Any]): The prepared batch, with the 'labelled_mask' of a training batch holding images
                without labels.

        Returns:
            Dict[str, Any]: The detector outputs, with its four losses, its 'distillation_loss', the distillation
                losses whose weight is above 0, and the logits and box count the teacher metrics are computed from.
        """
        # Ratio of the input size of the teacher to the one of the run, scaling the boxes between the two inputs
        teacher_scale = self.teacher_image_size / self.input_image_size

        # Images the teacher runs on, every image or those without labels only, and the place of every image of the
        # batch among them, -1 for an image the teacher does not see
        distilled_mask = self.select_distilled_images(batch=batch)
        if distilled_mask is None:
            teacher_images, teacher_windows = batch["images"], batch["image_windows"]
            teacher_positions = torch.arange(end=batch["images"].shape[0], device=self.device)
        else:
            teacher_images, teacher_windows = batch["images"][distilled_mask], batch["image_windows"][distilled_mask]
            teacher_positions = (torch.cumsum(input=distilled_mask.to(dtype=torch.int64), dim=0) - 1).masked_fill(
                mask=~distilled_mask, value=-1)

        # Teacher detections and feature maps of these augmented images, without gradient
        with torch.no_grad():
            teacher_stages = getattr(self.teacher_model, self.STAGES_METHOD_NAME)(
                input_tensor=self.resize_teacher_images(images=teacher_images),
                image_windows=teacher_windows * teacher_scale)

        # Ground truth of the labelled images, and the teacher detections of the others, in the input pixels of the run
        ground_truth, teacher_boxes_per_image = self.label_unlabelled_images(
            batch=batch, teacher_outputs=teacher_stages["model_output_dictionary"],
            teacher_positions=teacher_positions, teacher_scale=teacher_scale)

        # Detector trained on these boxes, keeping the proposals it sampled and their class logits, called through
        # the training model so that a distributed training averages the gradients of this method too
        detection_stages = self.training_model(
            method_name=self.STAGES_METHOD_NAME, input_tensor=batch["images"],
            image_windows=batch["image_windows"], **ground_truth)
        model_outputs = detection_stages["model_output_dictionary"]
        model_outputs.update(self.compute_distillation_outputs(
            batch=batch, detection_stages=detection_stages, teacher_stages=teacher_stages,
            distilled_mask=distilled_mask, teacher_positions=teacher_positions, teacher_scale=teacher_scale))
        model_outputs["teacher_boxes_per_image"] = teacher_boxes_per_image
        return model_outputs

    def select_teacher_detections(self, teacher_outputs: Dict[str, torch.Tensor], teacher_scale: float
                                  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sorts the final detections of the teacher of a distillation batch for the images without labels
        (label_unlabelled_images): scaled back to the input pixels of the run, those below MINIMUM_BOX_SIDE pixels
        are left out as the augmentation leaves them out, and those at or above
        'Distillation.pseudo_label_score_threshold' are the confident ones, the boxes of these images (and, for the
        instance segmentation, the detections whose masks become theirs).

        Args:
            teacher_outputs (Dict[str, torch.Tensor]): The final detections of the teacher on the T images it saw,
                in its input pixels, K per image with their padding rows.
            teacher_scale (float): The ratio of the input size of the teacher to the one of the run.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: The [T, K, 4] boxes of the teacher in the input pixels
                of the run, the [T, K] mask of its detections large enough to be kept, and the [T, K] mask of the
                confident ones among them.
        """
        # Detections of the teacher on the images it saw, in the input pixels of the run, the padding rows of the
        # images with fewer detections and the boxes below the minimum side being left out
        teacher_boxes = teacher_outputs["final_detection_boxes"].to(dtype=self.dtype) / teacher_scale
        teacher_scores = teacher_outputs["final_detection_scores"]
        is_detection = (torch.arange(end=teacher_scores.shape[1], device=teacher_scores.device).unsqueeze(dim=0) <
                        teacher_outputs["number_detections"].unsqueeze(dim=1))
        kept_boxes = (is_detection & (teacher_boxes[..., 2] - teacher_boxes[..., 0] >= MINIMUM_BOX_SIDE) &
                      (teacher_boxes[..., 3] - teacher_boxes[..., 1] >= MINIMUM_BOX_SIDE))

        # Confident detections, the boxes of the images without labels, the others being their ignored boxes
        confident_boxes = kept_boxes & (
            teacher_scores >= self.distillation_configuration["pseudo_label_score_threshold"])
        return teacher_boxes, kept_boxes, confident_boxes

    def label_unlabelled_images(self, batch: Dict[str, Any], teacher_outputs: Dict[str, torch.Tensor],
                                teacher_positions: torch.Tensor, teacher_scale: float
                                ) -> Tuple[Dict[str, Optional[List[torch.Tensor]]], torch.Tensor]:
        """
        Gives the boxes and labels the detector trains on in a distillation batch (forward_distillation_pass): the
        ground truth of the labelled images and, for every image without labels, the confident detections of the
        teacher (select_teacher_detections). With 'Distillation.pseudo_label_ignore_score_threshold', the teacher
        also returns its detections from that lower score (load_teacher_model): the teacher is unsure of them, so
        they become ignored boxes, inside which the detector trains no background anchor or proposal
        (ignore_background_targets), instead of being trained as background. The number of teacher boxes per image
        is counted for the tracked metrics.

        Args:
            batch (Dict[str, Any]): The prepared batch, with the 'labelled_mask' of a training batch holding images
                without labels.
            teacher_outputs (Dict[str, torch.Tensor]): The final detections of the teacher on the images it saw, in
                its input pixels.
            teacher_positions (torch.Tensor): The [B] place of every image of the batch among the images the teacher
                saw, -1 for the others.
            teacher_scale (float): The ratio of the input size of the teacher to the one of the run.

        Returns:
            Tuple[Dict[str, Optional[List[torch.Tensor]]], torch.Tensor]: The ground truth arguments of the stages
                of the model: the [G_i, 4] 'ground_truth_bounding_boxes' and [G_i] 'ground_truth_labels' of every
                image and its [I_i, 4] 'ignored_bounding_boxes', None for a batch without images without labels or a
                run without ignore score. Then the scalar mean number of teacher boxes per image: over the images
                without labels of a batch holding some, whose boxes they are, and over every image of the other
                batches, which train on their ground truth alone.
        """
        bounding_boxes = list(batch["bounding_boxes"])
        labels = list(batch["labels"])
        teacher_boxes, kept_boxes, confident_boxes = self.select_teacher_detections(
            teacher_outputs=teacher_outputs, teacher_scale=teacher_scale)
        if "labelled_mask" not in batch:
            return ({"ground_truth_bounding_boxes": bounding_boxes, "ground_truth_labels": labels,
                     "ignored_bounding_boxes": None}, confident_boxes.sum(dim=1).to(dtype=torch.float32).mean())
        ignored_bounding_boxes = None
        if self.distillation_configuration["pseudo_label_ignore_score_threshold"] is not None:
            ignored_bounding_boxes = [image_boxes[:0] for image_boxes in bounding_boxes]

        # Every image without labels takes the detections of its place among the images the teacher saw
        unlabelled_images = torch.where(~batch["labelled_mask"])[0]
        unlabelled_positions = teacher_positions[unlabelled_images]
        for image_index, teacher_index in zip(unlabelled_images.tolist(), unlabelled_positions.tolist()):
            image_confident_boxes = confident_boxes[teacher_index]
            bounding_boxes[image_index] = teacher_boxes[teacher_index, image_confident_boxes]
            labels[image_index] = teacher_outputs["final_detection_labels"][teacher_index, image_confident_boxes].to(
                dtype=torch.int64)
            if ignored_bounding_boxes is not None:
                ignored_bounding_boxes[image_index] = teacher_boxes[
                    teacher_index, kept_boxes[teacher_index] & ~image_confident_boxes]
        teacher_boxes_per_image = confident_boxes[unlabelled_positions].sum(dim=1).to(dtype=torch.float32).mean()
        return ({"ground_truth_bounding_boxes": bounding_boxes, "ground_truth_labels": labels,
                 "ignored_bounding_boxes": ignored_bounding_boxes}, teacher_boxes_per_image)

    def compute_distillation_outputs(self, batch: Dict[str, Any], detection_stages: Dict[str, Any],
                                     teacher_stages: Dict[str, Any], distilled_mask: Optional[torch.Tensor],
                                     teacher_positions: torch.Tensor, teacher_scale: float) -> Dict[str, torch.Tensor]:
        """
        Compares the detector with its teacher on the images the teacher saw, once the detector has sampled its
        proposals (forward_distillation_pass). The teacher predicts the sampled proposals of these images on its own
        feature maps (TwoStageDetector.predict_proposals), and the distillation loss compares the softened class
        probabilities of the two detectors on every one of them, background included. Three more losses are added
        when their weight is above 0: the bounded regression of the foreground proposals of the labelled images,
        whose boxes are ground truth ('Distillation.box_weight', compute_bounded_regression_loss), the attention
        transfer between the feature maps of the two detectors ('feature_weight', compute_attention_transfer_loss)
        and the distillation of the objectness maps of their region proposal networks ('proposal_weight',
        compute_objectness_distillation_loss).

        Args:
            batch (Dict[str, Any]): The prepared batch.
            detection_stages (Dict[str, Any]): The stages of the detector on every image of the batch
                (TwoStageDetector.forward_detection_stages).
            teacher_stages (Dict[str, Any]): The stages of the teacher on the images it saw.
            distilled_mask (Optional[torch.Tensor]): The [B] boolean mask of the images the teacher saw, or None for
                every image (select_distilled_images).
            teacher_positions (torch.Tensor): The [B] place of every image of the batch among the images the teacher
                saw, -1 for the others.
            teacher_scale (float): The ratio of the input size of the teacher to the one of the run.

        Returns:
            Dict[str, torch.Tensor]: The 'distillation_loss', the 'distillation_box_loss',
                'distillation_feature_loss' and 'distillation_proposal_loss' whose weight is above 0, the [N, K]
                'teacher_class_logits' and 'distilled_class_logits' of the two detectors on the N compared proposals
                (compute_teacher_agreement).
        """
        distillation_configuration = self.distillation_configuration
        sampled_detections = detection_stages["aggregated_detections_dictionary"]

        # Sampled proposals of the images the teacher saw, placed among its images and in its input pixels
        sampled_proposals = sampled_detections["sliced_proposals"].detach()
        proposal_images = sampled_proposals[:, 0].to(dtype=torch.int64)
        proposal_positions = teacher_positions[proposal_images]
        distilled_proposals = proposal_positions >= 0
        with torch.no_grad():
            teacher_proposals = torch.cat(tensors=[
                proposal_positions[distilled_proposals].to(dtype=sampled_proposals.dtype).unsqueeze(dim=1),
                sampled_proposals[distilled_proposals, 1:] * teacher_scale], dim=1)
            teacher_class_logits, teacher_box_regressions = self.teacher_model.predict_proposals(
                feature_maps=teacher_stages["backbone_output_tensor_dictionary"], proposals=teacher_proposals)
        distilled_class_logits = sampled_detections["classification_scores"][distilled_proposals]
        distillation_outputs = {
            "teacher_class_logits": teacher_class_logits, "distilled_class_logits": distilled_class_logits,
            "distillation_loss": compute_distillation_loss(
                student_logits=distilled_class_logits, teacher_logits=teacher_class_logits,
                temperature=distillation_configuration["temperature"], output_mode="multi_class")}

        # Box distillation on the foreground proposals of the labelled images, whose boxes are ground truth: the
        # offsets of both detectors for the class of the box, the teacher rows being those of the proposals it saw
        if distillation_configuration["box_weight"] > 0:
            sampled_labels = sampled_detections["sliced_labels"]
            is_foreground = (sampled_labels > 0) & distilled_proposals
            if "labelled_mask" in batch:
                is_foreground = is_foreground & batch["labelled_mask"][proposal_images]
            foreground_rows = torch.where(is_foreground)[0]
            foreground_classes = sampled_labels[foreground_rows]
            teacher_rows = (torch.cumsum(input=distilled_proposals.to(dtype=torch.int64), dim=0) - 1)[foreground_rows]
            distillation_outputs["distillation_box_loss"] = compute_bounded_regression_loss(
                student_offsets=sampled_detections["box_regressions"][foreground_rows, foreground_classes],
                teacher_offsets=teacher_box_regressions[teacher_rows, foreground_classes],
                target_offsets=sampled_detections["sliced_regression_targets"][foreground_rows])

        # Feature distillation between the feature maps of the two detectors on the images the teacher saw
        if distillation_configuration["feature_weight"] > 0:
            distillation_outputs["distillation_feature_loss"] = compute_attention_transfer_loss(
                student_feature_maps=self.select_distilled_maps(
                    level_maps=detection_stages["backbone_output_tensor_dictionary"], distilled_mask=distilled_mask),
                teacher_feature_maps=teacher_stages["backbone_output_tensor_dictionary"])

        # Region proposal distillation between the objectness maps of the two detectors on the same images
        if distillation_configuration["proposal_weight"] > 0:
            distillation_outputs["distillation_proposal_loss"] = compute_objectness_distillation_loss(
                student_objectness_maps=self.select_distilled_maps(
                    level_maps=self.gather_objectness_maps(detection_stages=detection_stages),
                    distilled_mask=distilled_mask),
                teacher_objectness_maps=self.gather_objectness_maps(detection_stages=teacher_stages),
                temperature=distillation_configuration["temperature"])
        return distillation_outputs

    @staticmethod
    def select_distilled_maps(level_maps: Dict[str, torch.Tensor],
                              distilled_mask: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Keeps, in the maps of every level of the detector, those of the images its teacher saw, for the distillation
        losses comparing the maps of the two detectors (compute_distillation_outputs).

        Args:
            level_maps (Dict[str, torch.Tensor]): The [B, ...] maps of every image of the batch, keyed by level.
            distilled_mask (Optional[torch.Tensor]): The [B] boolean mask of the images the teacher saw, or None for
                every image.

        Returns:
            Dict[str, torch.Tensor]: The maps of these images, the same tensors for every image.
        """
        if distilled_mask is None:
            return level_maps
        return {level_name: level_map[distilled_mask] for level_name, level_map in level_maps.items()}

    @staticmethod
    def gather_objectness_maps(detection_stages: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Gives the objectness map of every level of a detector from the outputs of its region proposal heads, for the
        region proposal distillation (compute_distillation_outputs): one logit per position of the feature map of
        the level, the highest of its anchors (get_objectness_maps).

        Args:
            detection_stages (Dict[str, Any]): The stages of the detector or of its teacher
                (TwoStageDetector.forward_detection_stages).

        Returns:
            Dict[str, torch.Tensor]: The [B, H, W] objectness logits of every level, keyed by level.
        """
        feature_maps = detection_stages["backbone_output_tensor_dictionary"]
        return {level_name: get_objectness_maps(proposal_scores=level_outputs["classification_scores"],
                                                feature_map_height=feature_maps[level_name].shape[-2],
                                                feature_map_width=feature_maps[level_name].shape[-1])
                for level_name, level_outputs in detection_stages["region_proposal_output_tensor_dictionary"].items()}

    def compute_batch_metrics(self, batch: Dict[str, Any], model_outputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Gives the batch metrics of a detector taught by a teacher run, tracked with its losses: its agreement with
        the teacher on the class of the sampled proposals the two were compared on, background included
        (BaseTrainer.compute_teacher_agreement), and the number of teacher boxes per image
        (label_unlabelled_images). None without teacher.

        Args:
            batch (Dict[str, Any]): The prepared batch.
            model_outputs (Dict[str, Any]): The outputs of forward_pass.

        Returns:
            Dict[str, torch.Tensor]: The scalar 'teacher_agreement' and 'teacher_boxes_per_image' with a teacher.
        """
        if "teacher_class_logits" not in model_outputs:
            return {}
        return {"teacher_agreement": self.compute_teacher_agreement(model_outputs=model_outputs),
                "teacher_boxes_per_image": model_outputs["teacher_boxes_per_image"]}

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        """
        Lowers the detection score threshold of the model to the evaluation one during the evaluation of the test
        split, so that the precision-recall curves keep their low-confidence end, and restores it afterwards, even
        when the evaluation fails.

        Yields:
            None: Control to the evaluation loop.
        """
        model_score_threshold = self.model.detection_score_threshold
        self.model.detection_score_threshold = self.evaluation_score_threshold
        try:
            yield
        finally:
            self.model.detection_score_threshold = model_score_threshold

    def predict_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs the detector without ground truth, as in deployment: given ground truth, the detector would only classify
        the proposals sampled around it for training, which would inflate the mAP. The detections are clipped to the
        window of their image, as the exported detector clips them.

        Args:
            batch (Dict[str, Any]): The prepared test batch.

        Returns:
            Dict[str, Any]: The detector outputs, with the final detections of every image.
        """
        return self.model(input_tensor=batch["images"], image_windows=batch["image_windows"])

    def build_inference_inputs(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Gives the inputs of the inference detector (and instance segmenter) from a prepared batch for the speed
        benchmark: the float32 BGR images in [0, 255] and the window of every image in the network input, the two
        inputs of the exports (TASK_INPUT_NAMES).

        Args:
            batch (Dict[str, Any]): The prepared batch.

        Returns:
            Dict[str, torch.Tensor]: The 'images' and the [B, 4] float32 'image_windows'.
        """
        return {"images": batch["images"], "image_windows": batch["image_windows"]}

    def create_evaluation_accumulator(self, iteration: int) -> Dict[str, Any]:
        """
        Creates the lists of detections and ground truths filled during the evaluation of the test split, from which
        the confusion matrix of the deployed detector is built once the class thresholds are found, the folder and the
        counts of the error images, and the overlaps of the objects with the proposals for the proposal recall.

        Args:
            iteration (int): The training iteration of the evaluated checkpoint, which names its evaluation folder.

        Returns:
            Dict[str, Any]: The empty 'detections' and 'ground_truths' lists, the 'errors_folder' of the error images
                and their empty 'error_counts' per folder, the empty 'proposal_recall' accumulator of the detection
                levels, and the empty 'predictions' list of the predictions file ('evaluation.save_predictions').
        """
        return {"detections": [], "ground_truths": [], "predictions": [],
                "errors_folder": self.get_evaluation_folder(iteration=iteration) / "Errors", "error_counts": {},
                "proposal_recall": create_proposal_recall_accumulator(levels=list(self.model.get_level_anchors()),
                                                                       image_side=self.input_image_size)}

    def accumulate_evaluation_batch(self, accumulator: Dict[str, Any], batch: Dict[str, Any],
                                    predictions: Dict[str, Any], sample_indices: List[int]) -> None:
        """
        Keeps the valid detections and the ground truth of every kept image of a test batch on the CPU, both expressed
        in network input pixels (in original image pixels for the instance segmentation evaluated at the original
        resolution), adds the overlaps of its objects with the proposals to the proposal recall, keeps its detections
        restored to the original image for the predictions file when 'evaluation.save_predictions' is on, and, when
        the error images are on, matches the detections reaching 'Detector.inference.score_threshold' to the objects
        of the image at an overlap of 0.5 and saves the errors of the image as images, while the image is still in the
        batch. The error images keep that threshold for every class, the class thresholds of the confusion matrix being
        found once the whole split is evaluated (save_error_analysis).

        Args:
            accumulator (Dict[str, Any]): The evaluation accumulator, its lists extended in place.
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The detector outputs, with the filtered proposals of every image.
            sample_indices (List[int]): The indices of the images to keep.
        """
        for image_index in sample_indices:
            detection = self.gather_image_detections(batch=batch, predictions=predictions, image_index=image_index)
            ground_truth = self.gather_image_ground_truth(batch=batch, image_index=image_index)
            accumulator["detections"].append(detection)
            accumulator["ground_truths"].append(ground_truth)

            # Detections of the image restored to the original image, for the predictions file
            if self.save_predictions:
                accumulator["predictions"].append(self.build_image_prediction(batch=batch, predictions=predictions,
                                                                              image_index=image_index))

            # Best overlap of every object with the proposals given to the detection heads, on the device of the model
            accumulate_proposal_recall(proposal_accumulator=accumulator["proposal_recall"],
                                       proposal_boxes=predictions["proposal_boxes"][image_index],
                                       proposal_levels=predictions["proposal_levels"][image_index],
                                       valid_proposal_mask=predictions["valid_proposal_mask"][image_index],
                                       ground_truth_boxes=batch["bounding_boxes"][image_index])

            # Errors of the detections reaching the configured threshold saved as images while the image is still in
            # the batch
            if self.error_dumps_configuration["activated"]:
                kept_detections = detection["scores"] >= self.deployment_score_threshold
                detection_scores = detection["scores"][kept_detections]
                detection_labels = detection["labels"][kept_detections]
                matched_ground_truth_indices = self.match_kept_detections(
                    detection=detection, ground_truth=ground_truth, kept_detections=kept_detections)
                self.dump_errors(accumulator=accumulator, batch=batch, predictions=predictions, image_index=image_index,
                                 matched_ground_truth_indices=matched_ground_truth_indices,
                                 detection_scores=detection_scores, detection_labels=detection_labels,
                                 ground_truth_labels=ground_truth["labels"])

    def match_kept_detections(self, detection: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor],
                              kept_detections: torch.Tensor) -> torch.Tensor:
        """
        Matches the kept detections of one test image to its objects at an overlap of 0.5 (boxes, or masks for the
        instance segmentation), for the confusion matrix and the error images.

        Args:
            detection (Dict[str, torch.Tensor]): The detections of the image (gather_image_detections).
            ground_truth (Dict[str, torch.Tensor]): The objects of the image (gather_image_ground_truth).
            kept_detections (torch.Tensor): The [D] flags of the kept detections.

        Returns:
            torch.Tensor: The object found by every kept detection, -1 for none (match_image_detections).
        """
        overlaps = compute_overlap_matrix(detection=detection, ground_truth=ground_truth,
                                          overlap_type=self.MATCHING_OVERLAP_TYPE)[kept_detections]
        return match_image_detections(overlaps=overlaps, detection_scores=detection["scores"][kept_detections],
                                      detection_labels=detection["labels"][kept_detections],
                                      ground_truth_labels=ground_truth["labels"],
                                      intersection_over_union_threshold=MATCHING_INTERSECTION_OVER_UNION_THRESHOLD)

    def build_deployed_score_thresholds(self, class_score_thresholds: Optional[Dict[int, Optional[Tuple[float, float]]]]
                                        ) -> torch.Tensor:
        """
        Gives the score threshold of every class of the detector deployed after the evaluation, for its confusion
        matrix: the threshold of the class reaching the target precision ('class_thresholds.json', the threshold the
        export builds into the model, deployment/detection_deployment.py), or 'Detector.inference.score_threshold' for
        a class that never reaches it and for every class without target precision ('evaluation.target_precision'
        null).

        Args:
            class_score_thresholds (Optional[Dict[int, Optional[Tuple[float, float]]]]): The threshold and recall of
                every foreground class, or None, None for no class thresholds.

        Returns:
            torch.Tensor: The [K] float32 score threshold of every class, background included (unused).
        """
        score_thresholds = torch.full(size=(len(self.class_names),), fill_value=float(self.deployment_score_threshold))
        for class_index, class_threshold in (class_score_thresholds or {}).items():
            if class_threshold is not None:
                score_thresholds[class_index] = class_threshold[0]
        return score_thresholds

    def build_confusion_matrices(self, accumulator: Dict[str, Any], score_threshold_sets: List[torch.Tensor]
                                 ) -> List[torch.Tensor]:
        """
        Builds one confusion matrix per set of class score thresholds from the detections kept for the evaluation, for
        the detector deployed with its class thresholds (build_deployed_score_thresholds) and for every class at the
        same score (the precision table of the report): every detection whose score reaches the threshold of its class,
        matched to the objects of its image at an overlap of 0.5. The overlaps of an image are computed once for all
        the sets.

        Args:
            accumulator (Dict[str, Any]): The evaluation accumulator, with the 'detections' and 'ground_truths' of every
                test image.
            score_threshold_sets (List[torch.Tensor]): The [K] score threshold of every class of every matrix.

        Returns:
            List[torch.Tensor]: The [K, K] int64 confusion matrix of every set, background included.
        """
        number_classes = len(self.class_names)
        confusion_matrices = [torch.zeros(size=(number_classes, number_classes), dtype=torch.int64)
                              for _ in score_threshold_sets]
        for detection, ground_truth in zip(accumulator["detections"], accumulator["ground_truths"]):
            overlaps = compute_overlap_matrix(detection=detection, ground_truth=ground_truth,
                                              overlap_type=self.MATCHING_OVERLAP_TYPE)

            # Kept detections of the image matched to its objects for every set, the background threshold being unused
            for confusion_matrix, score_thresholds in zip(confusion_matrices, score_threshold_sets):
                kept_detections = detection["scores"] >= score_thresholds[detection["labels"]]
                matched_ground_truth_indices = match_image_detections(
                    overlaps=overlaps[kept_detections], detection_scores=detection["scores"][kept_detections],
                    detection_labels=detection["labels"][kept_detections], ground_truth_labels=ground_truth["labels"],
                    intersection_over_union_threshold=MATCHING_INTERSECTION_OVER_UNION_THRESHOLD)
                add_to_confusion_matrix(confusion_matrix=confusion_matrix,
                                        matched_ground_truth_indices=matched_ground_truth_indices,
                                        detection_labels=detection["labels"][kept_detections],
                                        ground_truth_labels=ground_truth["labels"])
        return confusion_matrices

    def list_precision_scores(self) -> List[float]:
        """
        Lists the scores of the precision table of the report, in increasing order: PRECISION_SCORE_THRESHOLDS and
        'Detector.inference.score_threshold', those under 'evaluation.score_threshold' left out, since the detections
        below it are not kept by the evaluation.

        Returns:
            List[float]: The scores.
        """
        return sorted(score for score in {*PRECISION_SCORE_THRESHOLDS, float(self.deployment_score_threshold)}
                      if score >= self.evaluation_score_threshold)

    def gather_image_detections(self, batch: Dict[str, Any], predictions: Dict[str, Any],
                                image_index: int) -> Dict[str, torch.Tensor]:
        """
        Gives the valid detections of one test image on the CPU, without the padding of the batch, for the mean
        average precision and the matching of the confusion matrix. The instance segmentation trainer adds the mask
        overlaps of the detections with the objects of the image.

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The detector outputs.
            image_index (int): The index of the image in the batch.

        Returns:
            Dict[str, torch.Tensor]: The detection 'boxes' [D, 4], 'scores' [D] and 'labels' [D] of the image.
        """
        number_detections = int(predictions["number_detections"][image_index])
        return {"boxes": predictions["final_detection_boxes"][image_index, :number_detections].cpu(),
                "scores": predictions["final_detection_scores"][image_index, :number_detections].cpu(),
                "labels": predictions["final_detection_labels"][image_index, :number_detections].cpu()}

    def gather_image_ground_truth(self, batch: Dict[str, Any], image_index: int) -> Dict[str, torch.Tensor]:
        """
        Gives the objects of one test image on the CPU, for the mean average precision (by box area for the object
        sizes, relative to the area of the network input) and the matching of the confusion matrix. The instance
        segmentation trainer adds the areas of their masks, which size the objects of the mask average precision.

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            image_index (int): The index of the image in the batch.

        Returns:
            Dict[str, torch.Tensor]: The ground truth 'boxes' [G, 4] and 'labels' [G] of the image, and the
                'image_area' of the network input.
        """
        image_height, image_width = batch["images"][image_index].shape[-2:]
        return {"boxes": batch["bounding_boxes"][image_index].cpu(), "labels": batch["labels"][image_index].cpu(),
                "image_area": float(image_height * image_width)}

    def build_image_prediction(self, batch: Dict[str, Any], predictions: Dict[str, Any],
                               image_index: int) -> Dict[str, Any]:
        """
        Gives the line of one test image in the predictions file of the evaluation ('evaluation.save_predictions'):
        its labels.json entry (identifier, file name, width and height) and every detection the evaluation scores (from
        'evaluation.score_threshold'), its box restored from the network input to the original image by undoing the
        resizing and the padding of the preprocessing (restore_boxes_to_original_image), with its score and class, so
        that the metrics of any score threshold, image group or comparison with other detectors can be computed later
        from the file alone.

        Args:
            batch (Dict[str, Any]): The prepared test batch, with the 'sample_identifiers' and 'image_windows' of its
                images.
            predictions (Dict[str, Any]): The detector outputs.
            image_index (int): The index of the image in the batch.

        Returns:
            Dict[str, Any]: The 'image_id', 'file_name', 'width' and 'height' of the image and its 'detections', each
                with its [x1, y1, x2, y2] 'box' in original image pixels, its 'score', 'class_index' and 'class_name'.

        Raises:
            ValueError: If the labels.json entry has no width or height, or if they are not the size of the image the
                loader read, its window in the network input then differing from the one of the batch (with
                'keep_ratio' only: a stretched image fills the whole input whatever its size).
        """
        sample_identifier = int(batch[SAMPLE_IDENTIFIERS_KEY][image_index])
        image_information = self.test_dataloader.dataset.get_image_information(sample_identifier=sample_identifier)
        if "width" not in image_information or "height" not in image_information:
            raise ValueError(f"The labels.json entry of the test image {image_information['file_name']} has no width "
                             f"or height, which the predictions file needs to restore its detections to the image.")
        image_width, image_height = int(image_information["width"]), int(image_information["height"])

        # The window of the stated size must be the one the loader computed from the image read, so that the boxes are
        # restored with the size of the image they were predicted on
        image_settings = self.model_configuration["Data"]["image_settings"]
        stated_window = compute_image_window(image_height=image_height, image_width=image_width,
                                             image_size=image_settings["size"], keep_ratio=image_settings["keep_ratio"])
        loader_window = batch["image_windows"][image_index].detach().cpu().numpy()
        if not np.allclose(stated_window, loader_window):
            raise ValueError(f"The labels.json size of the test image {image_information['file_name']} "
                             f"({image_width} x {image_height}) is not the size of the image file: its window in the "
                             f"network input would be {stated_window.tolist()}, the loader gave "
                             f"{loader_window.tolist()}.")

        # Valid detections of the image, their boxes brought back to the original image
        number_detections = int(predictions["number_detections"][image_index])
        network_boxes = predictions["final_detection_boxes"][image_index, :number_detections]
        restored_boxes = restore_boxes_to_original_image(
            bounding_boxes=network_boxes.detach().to(dtype=torch.float32).cpu().numpy(), image_width=image_width,
            image_height=image_height, image_size=image_settings["size"], keep_ratio=image_settings["keep_ratio"])
        scores = predictions["final_detection_scores"][image_index, :number_detections].detach().float().cpu().tolist()
        labels = predictions["final_detection_labels"][image_index, :number_detections].detach().cpu().tolist()
        detections = [{"box": [round(float(coordinate), PREDICTION_BOX_DECIMALS) for coordinate in box],
                       "score": round(float(score), PREDICTION_SCORE_DECIMALS), "class_index": int(label),
                       "class_name": self.class_names[int(label)]}
                      for box, score, label in zip(restored_boxes, scores, labels)]
        return {"image_id": sample_identifier, "file_name": image_information["file_name"], "width": image_width,
                "height": image_height, "detections": detections}

    def write_predictions_file(self, accumulator: Dict[str, Any], evaluation_folder: Path) -> Path:
        """
        Saves the detections of every evaluated test image to 'predictions.jsonl' in the evaluation folder of the
        checkpoint, one JSON line per image in the order of the evaluation (build_image_prediction), so that recalls,
        precisions and false detections at any score threshold, or a comparison with other detectors on the same
        images, are computed later without running the model again.

        Args:
            accumulator (Dict[str, Any]): The evaluation accumulator, with the 'predictions' of every test image.
            evaluation_folder (Path): The evaluation folder of the checkpoint,
                '<run>/[Checkpoint_]Evaluation/Iteration_<n>/' ('EMA/' inside it for the averaged weights).

        Returns:
            Path: The written predictions file.
        """
        predictions_path = evaluation_folder / PREDICTIONS_FILE_NAME
        with open(file=predictions_path, mode="w", encoding="utf-8") as predictions_file:
            for image_prediction in accumulator["predictions"]:
                predictions_file.write(json.dumps(obj=image_prediction) + "\n")
        return predictions_path

    def dump_errors(self, accumulator: Dict[str, Any], batch: Dict[str, Any], predictions: Dict[str, Any],
                    image_index: int, matched_ground_truth_indices: torch.Tensor, detection_scores: torch.Tensor,
                    detection_labels: torch.Tensor, ground_truth_labels: torch.Tensor) -> None:
        """
        Saves the errors of a test image as images, to look at the errors of the checkpoint: the image is saved once in
        the folder of every kind of error it holds, 'Errors/FALSE-POSITIVE/<class>', 'Errors/MISSED/<class>' or
        'Errors/<TRUE>-TO-<PREDICTED>' in its evaluation folder, drawn like the sample images with the boxes of these
        errors outlined with red dashes and the errors described in the caption. It is named after the image and, but
        for the missed objects, the highest score of its detections in error. At most 'maximum_per_class_pair' images
        are saved per folder, the first ones met.

        Args:
            accumulator (Dict[str, Any]): The evaluation accumulator, holding the 'errors_folder' and 'error_counts'.
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The detector outputs.
            image_index (int): The index of the image in the batch.
            matched_ground_truth_indices (torch.Tensor): The [D] object found by every detection of the deployed
                detector, -1 for none (match_image_detections).
            detection_scores (torch.Tensor): The [D] scores of the detections of the deployed detector.
            detection_labels (torch.Tensor): The [D] class indices of the detections of the deployed detector.
            ground_truth_labels (torch.Tensor): The [G] class indices of the objects of the image.
        """
        image_errors = group_image_errors(matched_ground_truth_indices=matched_ground_truth_indices,
                                          detection_scores=detection_scores, detection_labels=detection_labels,
                                          ground_truth_labels=ground_truth_labels, class_names=self.class_names)
        image_name = self.get_test_sample_name(sample_identifier=int(batch[SAMPLE_IDENTIFIERS_KEY][image_index]))
        for folder_name, image_error in image_errors.items():
            # The folder of the error, unless it is full
            error_folder = self.reserve_error_folder(accumulator=accumulator, folder_name=folder_name)
            if error_folder is None:
                continue

            # Boxes in error outlined on the image drawn like a sample image, named after the image and its score
            highlighted_ground_truths = np.zeros(shape=(len(ground_truth_labels),), dtype=bool)
            highlighted_ground_truths[image_error["ground_truth_indices"]] = True
            highlighted_detections = np.zeros(shape=(len(detection_labels),), dtype=bool)
            highlighted_detections[image_error["detection_indices"]] = True
            error_image = self.draw_test_image(batch=batch, predictions=predictions, sample_index=image_index,
                                               error_description=image_error["description"],
                                               highlighted_ground_truths=highlighted_ground_truths,
                                               highlighted_detections=highlighted_detections,
                                               matched_ground_truth_indices=matched_ground_truth_indices)
            file_name = image_name if image_error["score"] is None else f"{image_name}_{image_error['score']:.3f}"
            cv2.imwrite(filename=str(error_folder / f"{file_name}.png"), img=error_image)

    def compute_evaluation_results(self, accumulator: Dict[str, Any], iteration: int) -> EvaluationResults:
        """
        Computes the mean average precision of the test split of all the objects (its mAP@0.5 comparing the
        checkpoints) and of every object size, the mean average recall of all the objects and of every size, the average
        precisions of every class, the score threshold of every class reaching the target precision (none when
        'evaluation.target_precision' is null), the precision and recall of the detections kept from a few fixed scores
        and the proposal recall, and organises them for the report: the tables of the mean average precision, of the
        mean average recall, of the precision by score and of the proposal recall, always shown, and the per-class table
        (shown with the per-class report, worst AP@0.5 first), with the same values as TensorBoard scalars (the AP@0.5
        of every class only with the per-class report). The average precisions, thresholds and precision and recall at
        'Detector.inference.score_threshold' of every class are saved to class_metrics.csv, the proposal recall to
        proposal_recall.csv, the thresholds to class_thresholds.json and the confusion matrix to
        confusion_matrix.csv in the evaluation folder of the checkpoint,
        '<run>/[Checkpoint_]Evaluation/Iteration_<n>/', whatever the per-class report (save_error_analysis), with the
        detections of every test image in predictions.jsonl when 'evaluation.save_predictions' is on. The
        report writes the rates as percentages, the headline mAP@0.5 included in the best checkpoint line of the
        evaluation of several checkpoints, while the files and scalars keep them between 0 and 1.

        Args:
            accumulator (Dict[str, Any]): The detections and ground truths of the test split, with the confusion matrix,
                the error images and the proposal recall.
            iteration (int): The training iteration of the evaluated checkpoint.

        Returns:
            EvaluationResults: The results of the evaluation.
        """
        summary = summarise_average_precisions(
            detections=accumulator["detections"], ground_truths=accumulator["ground_truths"],
            number_classes=len(set(self.label_dictionary.values())), class_names=self.class_names,
            target_precision=self.target_precision,
            resolution_name="original image" if self.original_resolution else "network input",
            image_side=None if self.original_resolution else self.input_image_size, selection=self.detection_selection,
            size_report=self.size_report)
        proposal_recall = self.save_proposal_recall(accumulator=accumulator, iteration=iteration)

        # Class thresholds, confusion matrix and error images of the detections of the deployed detector, and the
        # precision and recall of the detections kept from the same score for every class
        error_analysis = self.save_error_analysis(accumulator=accumulator, iteration=iteration,
                                                  class_score_thresholds=summary["class_score_thresholds"])

        # Average precisions, thresholds and precision at 'Detector.inference.score_threshold' of every class, saved
        # whatever the per-class report, and the proposal recall
        evaluation_folder = self.get_evaluation_folder(iteration=iteration)
        class_rows = [{**class_row, **error_analysis["class_columns"][class_row["class_index"]]}
                      for class_row in summary["class_rows"]]
        files = {"Class Metrics": write_class_metrics_file(class_rows=class_rows, evaluation_folder=evaluation_folder),
                 "Proposal Recall": proposal_recall["file"]}

        # Detections of every test image restored to the original image, when asked, before the files of the error
        # analysis
        if self.save_predictions:
            files["Predictions"] = self.write_predictions_file(accumulator=accumulator,
                                                               evaluation_folder=evaluation_folder)
        files.update(error_analysis["files"])

        # Tables always shown first, the per-class table and the per-class recall table last
        tables = [summary["tables"]["precisions"], summary["tables"]["recalls"], error_analysis["table"],
                  proposal_recall["table"], summary["tables"]["classes"], summary["tables"]["class_recalls"]]
        return {"evaluated_samples": f"{len(accumulator['detections'])} Test Images", "metrics": {},
                "notes": error_analysis["notes"], "tables": tables,
                "scalars": {**summary["scalars"], **error_analysis["scalars"], **proposal_recall["scalars"]},
                "class_scalars": summary["class_scalars"], "images": error_analysis["images"], "files": files,
                "headline_metric": "mAP@0.5/area", "percent_metrics": ["mAP@0.5/area"]}

    def save_proposal_recall(self, accumulator: Dict[str, Any], iteration: int) -> Dict[str, Any]:
        """
        Summarises the proposal recall of the test split for the report of an evaluated checkpoint, in the object
        detection and the instance segmentation: its table, always shown, its TensorBoard scalars, and its rows saved
        to proposal_recall.csv in the evaluation folder of the checkpoint,
        '<run>/[Checkpoint_]Evaluation/Iteration_<n>/', which is sent to MLflow.

        Args:
            accumulator (Dict[str, Any]): The evaluation accumulator, with the filled 'proposal_recall'.
            iteration (int): The training iteration of the evaluated checkpoint.

        Returns:
            Dict[str, Any]: The 'table', the 'scalars' and the written 'file'.
        """
        proposal_recall = summarise_proposal_recall(proposal_accumulator=accumulator["proposal_recall"],
                                                    selection=self.proposal_selection, size_report=self.size_report)
        proposal_recall_path = write_class_metrics_file(
            class_rows=proposal_recall["rows"], evaluation_folder=self.get_evaluation_folder(iteration=iteration),
            file_name=PROPOSAL_RECALL_FILE_NAME)
        return {"table": proposal_recall["table"], "scalars": proposal_recall["scalars"], "file": proposal_recall_path}

    def save_error_analysis(self, accumulator: Dict[str, Any], iteration: int,
                            class_score_thresholds: Optional[Dict[int, Optional[Tuple[float, float]]]]
                            ) -> Dict[str, Any]:
        """
        Saves the outputs of the evaluation of a checkpoint telling where the detector fails, in its evaluation folder,
        '<run>/[Checkpoint_]Evaluation/Iteration_<n>/', for compute_evaluation_results: the score threshold of every
        class reaching the target precision in class_thresholds.json (the format of the classification tasks, read by
        the export, deployment/detection_deployment.py; null for every class, and as target precision, without target
        precision), and the confusion matrix of the detections the detector exported with these thresholds returns in
        confusion_matrix.csv, both whatever the per-class report, the confusion matrix image only with it, its shares
        written as percentages, also logged to TensorBoard. The report gets a note counting the outcomes of the
        detections and, when the error images are on, a note counting them with their folder, the error images keeping
        'Detector.inference.score_threshold'. The precision and recall of the detections kept from the same score for
        every class (list_precision_scores), not from the class thresholds fitted on the test split, give the
        precision table of the report and its TensorBoard scalars, and at 'Detector.inference.score_threshold' the
        precision and recall of every class for class_metrics.csv.

        Args:
            accumulator (Dict[str, Any]): The evaluation accumulator, with the confusion matrix and the error images.
            iteration (int): The training iteration of the evaluated checkpoint.
            class_score_thresholds (Optional[Dict[int, Optional[Tuple[float, float]]]]): The threshold and recall of
                every foreground class, or None (evaluate_detections with a target precision), None without target
                precision.

        Returns:
            Dict[str, Any]: The 'files' (Class Thresholds, Confusion Matrix Table, Confusion Matrix Image, Error
                Images), the 'images' (Confusion Matrix), the 'notes' of the report, the precision 'table' and its
                'scalars', and the 'class_columns' of class_metrics.csv of every foreground class index
                ('precision_at_score_threshold', 'recall_at_score_threshold').
        """
        evaluation_folder = self.get_evaluation_folder(iteration=iteration)
        evaluation_folder.mkdir(parents=True, exist_ok=True)
        files, images, notes = {}, {}, []

        # Threshold of every class reaching the target precision, saved for the deployment of the checkpoint, every
        # class at null without target precision so that the export keeps Detector.inference.score_threshold
        class_entries = (class_score_thresholds if class_score_thresholds is not None else
                         {class_index: None for class_index in range(1, len(self.class_names))})
        thresholds_path = evaluation_folder / "class_thresholds.json"
        thresholds_path.write_text(data=json.dumps(obj={
            "target_precision": self.target_precision,
            "classes": {self.class_names[class_index]: None if class_threshold is None else
                        {"threshold": class_threshold[0], "recall": class_threshold[1]}
                        for class_index, class_threshold in class_entries.items()}}, indent=4))
        files["Class Thresholds"] = thresholds_path

        # Confusion matrices of the detector deployed with the class thresholds and of every class at the same score,
        # built in one pass over the test images
        precision_scores = self.list_precision_scores()
        confusion_matrix, *score_matrices = self.build_confusion_matrices(
            accumulator=accumulator, score_threshold_sets=[
                self.build_deployed_score_thresholds(class_score_thresholds=class_score_thresholds)] + [
                torch.full(size=(len(self.class_names),), fill_value=score) for score in precision_scores])
        precision_summary = self.summarise_score_precisions(precision_scores=precision_scores,
                                                            score_matrices=score_matrices)

        # The confusion matrix of the deployed detector, with its background row and column, the image only with the
        # per-class report
        number_class_thresholds = sum(class_threshold is not None for class_threshold in class_entries.values())
        threshold_text = (f"Score >= {self.deployment_score_threshold:.2f}" if number_class_thresholds == 0 else
                          f"Score >= Class Thresholds ({number_class_thresholds} Of {len(class_entries)}), "
                          f"{self.deployment_score_threshold:.2f} Otherwise")
        class_names = [self.class_names[class_index] for class_index in range(len(self.class_names))]
        files["Confusion Matrix Table"] = save_confusion_matrix_table(
            confusion_matrix=confusion_matrix, class_names=class_names, output_folder=evaluation_folder)
        if self.per_class_report:
            files["Confusion Matrix Image"], images["Confusion Matrix"] = save_confusion_matrix_image(
                confusion_matrix=confusion_matrix, class_names=class_names, output_folder=evaluation_folder,
                title=f"Confusion Matrix · Iteration {iteration} · {threshold_text} · "
                      f"IoU >= {MATCHING_INTERSECTION_OVER_UNION_THRESHOLD:g}", background_index=BACKGROUND_CLASS_INDEX,
                in_percent=True)

        # Outcomes of the detections of the deployed detector, one line for the kept detections, one for their
        # matching and one for the counts, under the title of the note
        outcomes = summarise_confusion_matrix(confusion_matrix=confusion_matrix)
        kept_line = self.write_kept_detections_line(number_class_thresholds=number_class_thresholds,
                                                    number_classes=len(class_entries))
        format_count = MetricTracker.format_grouped_number
        notes.append("\n".join([
            CONFUSION_MATRIX_NOTE_TITLE, f"  {kept_line}",
            f"  Matched: IoU >= {MATCHING_INTERSECTION_OVER_UNION_THRESHOLD:g} on the {self.MATCHING_OVERLAP_TYPE}",
            f"  Right {format_count(value=outcomes['right'])} · Wrong Class "
            f"{format_count(value=outcomes['wrong_class'])} · False Positives "
            f"{format_count(value=outcomes['false_positives'])} · Missed {format_count(value=outcomes['missed'])}"]))

        # Number of error images and their folder when some were saved
        if self.error_dumps_configuration["activated"]:
            error_counts = accumulator["error_counts"]
            notes.append(f"Error Images : {sum(error_counts.values())} in {len(error_counts)} folders, at most "
                         f"{self.error_dumps_configuration['maximum_per_class_pair']} per folder, score >= "
                         f"{self.deployment_score_threshold:.2f} for every class")
            if error_counts:
                files["Error Images"] = accumulator["errors_folder"]
        return {"files": files, "images": images, "notes": notes, **precision_summary}

    def write_kept_detections_line(self, number_class_thresholds: int, number_classes: int) -> str:
        """
        Writes the line of the confusion matrix note telling which detections the deployed detector keeps, so that the
        reader knows the score the confusion matrix starts from: the class threshold of the classes reaching the target
        precision and 'Detector.inference.score_threshold', named with its value, for the others, or for every class
        without target precision ('evaluation.target_precision' null) or when no class reaches it.

        Args:
            number_class_thresholds (int): The number of classes with a threshold reaching the target precision.
            number_classes (int): The number of foreground classes.

        Returns:
            str: The line, without indentation.
        """
        configured_threshold = f"{self.deployment_score_threshold:.2f} (Detector.inference.score_threshold)"
        if self.target_precision is None:
            return (f"Kept: score >= {configured_threshold} for every class, no class thresholds "
                    f"(evaluation.target_precision null)")
        written_precision = write_target_precision(target_precision=self.target_precision, in_percent=True)
        if number_class_thresholds == 0:
            return (f"Kept: score >= {configured_threshold} for every class, none reaching the precision "
                    f"{written_precision}")
        return (f"Kept: score >= the class threshold for {number_class_thresholds} of {number_classes} classes "
                f"(precision {written_precision} reached), >= {configured_threshold} for the others")

    def summarise_score_precisions(self, precision_scores: List[float], score_matrices: List[torch.Tensor]
                                   ) -> Dict[str, Any]:
        """
        Summarises the precision and recall of the detections kept from the same score for every class, the measure
        of what the detector returns that does not depend on class thresholds fitted on the test split, for
        save_error_analysis: the precision table of the report (build_score_precision_table), its TensorBoard scalars
        ('Precision@Score/<score>', 'Recall@Score/<score>', 'F1@Score/<score>', a rate without detection or object
        left out), and the precision and recall of every class at 'Detector.inference.score_threshold' for
        class_metrics.csv ('precision_at_score_threshold', 'recall_at_score_threshold'). The instance segmentation,
        matching on the masks, prefixes them like its other mask metrics ('Mask' title, 'Mask ' scalars, 'mask_'
        columns).

        Args:
            precision_scores (List[float]): The scores of the table, in increasing order (list_precision_scores).
            score_matrices (List[torch.Tensor]): The [K, K] confusion matrix of every score.

        Returns:
            Dict[str, Any]: The precision 'table', its 'scalars', and the 'class_columns' of every foreground class
                index.
        """
        score_outcomes = {score: summarise_confusion_matrix(confusion_matrix=score_matrix)
                          for score, score_matrix in zip(precision_scores, score_matrices, strict=True)}
        title_prefix = "Mask" if self.MATCHING_OVERLAP_TYPE == "masks" else ""
        name_prefix, column_prefix = (f"{title_prefix} ", f"{title_prefix.lower()}_") if title_prefix else ("", "")
        table = build_score_precision_table(score_outcomes=score_outcomes,
                                            configured_score_threshold=float(self.deployment_score_threshold),
                                            matching_overlap_type=self.MATCHING_OVERLAP_TYPE, title_prefix=title_prefix)

        # Rates of every score under the names of their metric, so that TensorBoard draws one group per metric
        scalars = {}
        for score, outcomes in score_outcomes.items():
            for metric_name, outcome_key in [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")]:
                if outcomes[outcome_key] is not None:
                    scalars[f"{name_prefix}{metric_name}@Score/{score:.2f}"] = outcomes[outcome_key]

        # Precision and recall of every class from the configured score, which the configuration check keeps at or
        # above 'evaluation.score_threshold', so that it is always in the list
        configured_matrix = score_matrices[precision_scores.index(float(self.deployment_score_threshold))]
        class_columns = {class_index: {f"{column_prefix}precision_at_score_threshold": class_metrics["precision"],
                                       f"{column_prefix}recall_at_score_threshold": class_metrics["recall"]}
                         for class_index, class_metrics in compute_class_precision_recall(
                             confusion_matrix=configured_matrix).items()}
        return {"table": table, "scalars": scalars, "class_columns": class_columns}

    def build_sample_image(self, batch: Dict[str, Any], predictions: Dict[str, Any], sample_index: int) -> np.ndarray:
        """
        Draws a fixed test image for the sample images of the evaluation: its ground truth boxes next to its
        detections whose score reaches the deployment score threshold ('Detector.inference.score_threshold'), the
        evaluation keeping lower scores for the mAP, under a caption counting both (draw_test_image).

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The detector outputs, with the final detections of every image.
            sample_index (int): The index of the image in the batch.

        Returns:
            np.ndarray: The [H, W, 3] uint8 BGR image of the sample.
        """
        return self.draw_test_image(batch=batch, predictions=predictions, sample_index=sample_index,
                                    error_description=None, highlighted_ground_truths=None,
                                    highlighted_detections=None, matched_ground_truth_indices=None)

    def draw_test_image(self, batch: Dict[str, Any], predictions: Dict[str, Any], sample_index: int,
                        error_description: Optional[str], highlighted_ground_truths: Optional[np.ndarray],
                        highlighted_detections: Optional[np.ndarray],
                        matched_ground_truth_indices: Optional[torch.Tensor]) -> np.ndarray:
        """
        Draws a test image for the sample images and the error images of the evaluation: its ground truth boxes next to
        its detections whose score reaches the deployment score threshold ('Detector.inference.score_threshold'), with
        the masks of the instance segmentation painted under them, under a caption counting both. Every detection is
        captioned with its overlap with the object the matching of the confusion matrix gives it (box, and mask for the
        instance segmentation, measured on the drawn image at the network resolution), "no match" for a detection
        that found none: a sample image matches its detections here as the evaluation does (match_image_detections on
        MATCHING_OVERLAP_TYPE at MATCHING_INTERSECTION_OVER_UNION_THRESHOLD), an error image reads the matching of the
        evaluation. An error image outlines the boxes of its errors and describes them first in the caption.

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The detector outputs, with the final detections of every image.
            sample_index (int): The index of the image in the batch.
            error_description (Optional[str]): The errors written first in the caption, None for a sample image.
            highlighted_ground_truths (Optional[np.ndarray]): The [G] flags of the true boxes in error, None for a
                sample image.
            highlighted_detections (Optional[np.ndarray]): The [D] flags of the drawn detections in error (those
                reaching the deployment score threshold), None for a sample image.
            matched_ground_truth_indices (Optional[torch.Tensor]): The [D] object found by every drawn detection, -1
                for none, given by the evaluation for an error image, None for a sample image, matched here.

        Returns:
            np.ndarray: The [H, W, 3] uint8 BGR image.
        """
        image = convert_image_to_array(image=batch["images"][sample_index])

        # Valid detections of the image, kept from the deployment score threshold
        number_detections = int(predictions["number_detections"][sample_index])
        scores = predictions["final_detection_scores"][sample_index, :number_detections].detach().float().cpu().numpy()
        kept_detections = scores >= self.deployment_score_threshold
        predicted_boxes = predictions["final_detection_boxes"][sample_index, :number_detections].detach().float()
        predicted_labels = predictions["final_detection_labels"][sample_index, :number_detections].detach()
        ground_truth_boxes = batch["bounding_boxes"][sample_index].detach().float().cpu().numpy()
        ground_truth_masks, predicted_masks = self.get_sample_masks(batch=batch, predictions=predictions,
                                                                    sample_index=sample_index,
                                                                    kept_detections=kept_detections)

        # Overlaps of the drawn detections with the objects, and the matching of the evaluation, done here for a sample
        # image, giving every detection the overlaps with its object for its caption
        ground_truth_labels = batch["labels"][sample_index].detach().cpu()
        drawn_boxes = predicted_boxes.cpu().numpy()[kept_detections]
        drawn_labels = predicted_labels.cpu().numpy()[kept_detections]
        sample_overlaps = self.compute_sample_overlaps(
            ground_truth_boxes=ground_truth_boxes, predicted_boxes=drawn_boxes, ground_truth_masks=ground_truth_masks,
            predicted_masks=predicted_masks)
        if matched_ground_truth_indices is None:
            matched_ground_truth_indices = match_image_detections(
                overlaps=sample_overlaps[self.MATCHING_OVERLAP_TYPE],
                detection_scores=torch.from_numpy(scores[kept_detections]),
                detection_labels=torch.from_numpy(drawn_labels), ground_truth_labels=ground_truth_labels,
                intersection_over_union_threshold=MATCHING_INTERSECTION_OVER_UNION_THRESHOLD)
        detection_overlaps = gather_detection_overlaps(overlaps=sample_overlaps,
                                                       matched_ground_truth_indices=matched_ground_truth_indices,
                                                       matching_overlap_type=self.MATCHING_OVERLAP_TYPE)

        # Caption counting the boxes, after the errors of an error image
        caption = (f"{len(ground_truth_boxes)} ground truth boxes | {int(kept_detections.sum())} detections with "
                   f"score >= {self.deployment_score_threshold:.2f}")
        if error_description is not None:
            caption = f"{error_description} | {caption}"

        return build_detection_sample_grid(
            image=image, ground_truth_boxes=ground_truth_boxes, ground_truth_labels=ground_truth_labels.numpy(),
            predicted_boxes=drawn_boxes, predicted_labels=drawn_labels, predicted_scores=scores[kept_detections],
            class_names=self.class_names, class_colours=self.class_colours, caption=caption,
            ground_truth_masks=ground_truth_masks, predicted_masks=predicted_masks,
            highlighted_ground_truths=highlighted_ground_truths, highlighted_detections=highlighted_detections,
            detection_overlaps={overlap_type: overlaps.numpy()
                                for overlap_type, overlaps in detection_overlaps.items()},
            matched_detections=(matched_ground_truth_indices >= 0).numpy())

    def compute_sample_overlaps(self, ground_truth_boxes: np.ndarray, predicted_boxes: np.ndarray,
                                ground_truth_masks: Optional[np.ndarray],
                                predicted_masks: Optional[np.ndarray]) -> Dict[str, torch.Tensor]:
        """
        Gives the overlaps of the drawn detections of a sample or error image with its objects, written in the captions
        of the detections and matching them on a sample image: the intersection over union of their boxes, the instance
        segmentation trainer adding that of their masks.

        Args:
            ground_truth_boxes (np.ndarray): The [G, 4] boxes of the objects in network input pixels.
            predicted_boxes (np.ndarray): The [D, 4] boxes of the drawn detections.
            ground_truth_masks (Optional[np.ndarray]): The [G, H, W] binary masks of the objects, None for the object
                detection.
            predicted_masks (Optional[np.ndarray]): The [D, H, W] binary masks of the drawn detections, None for the
                object detection.

        Returns:
            Dict[str, torch.Tensor]: The [D, G] float64 overlaps keyed by overlap type, "boxes" here.
        """
        return {"boxes": get_intersection_over_union(boxes_1=torch.from_numpy(predicted_boxes).to(dtype=torch.float64),
                                                     boxes_2=torch.from_numpy(ground_truth_boxes).to(
                                                         dtype=torch.float64))}

    def get_sample_masks(self, batch: Dict[str, Any], predictions: Dict[str, Any], sample_index: int,
                         kept_detections: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Gives the masks painted on a sample image under its boxes: none for the object detection, the instance
        segmentation trainer returning the masks of the true objects and of the kept detections.

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The model outputs, with the final detections of every image.
            sample_index (int): The index of the image in the batch.
            kept_detections (np.ndarray): The [K] flags of the valid detections drawn on the image.

        Returns:
            Tuple[Optional[np.ndarray], Optional[np.ndarray]]: The ground truth and predicted masks, None and None.
        """
        return None, None

    def build_input_windows(self, batch: Dict[str, Any], sample_index: int, split_name: str) -> List[ViewerWindow]:
        """
        Draws one image for the input viewer and the input samples of a training launch: the image as the network
        receives it with its ground truth boxes captioned with their class names, next to an information panel holding
        its number of objects, a table of its classes (Class row) over their numbers of objects (Count row), its
        augmentations and the objects they removed.

        Args:
            batch (Dict[str, Any]): The batch holding the image, augmented for the training split, on the CPU.
            sample_index (int): The index of the image in the batch.
            split_name (str): "Training", "Validation" or "Test", the title of the window.

        Returns:
            List[ViewerWindow]: The window of the image.
        """
        # The class names of the test manifest, so that the boxes, the table and the removed objects read "square"
        # instead of the category identifier of the label dictionary
        label_names = self.class_names

        # The objects of the image: their number, then a table of their classes in class order over their counts
        class_counts = Counter(batch["labels"][sample_index].tolist())
        if class_counts:
            object_lines = [f"Objects : {sum(class_counts.values())}",
                            PanelTable(row_titles=("Class", "Count"),
                                       columns=[(label_names[class_index], str(class_counts[class_index]))
                                                for class_index in sorted(class_counts)])]
        else:
            object_lines = ["Objects : none"]
        # Then the augmentations of the image and the objects they removed
        augmentation_lines = self.describe_input_augmentations(batch=batch, sample_index=sample_index,
                                                               split_name=split_name, label_names=label_names)
        return [ViewerWindow(image=self.get_input_sample_image(batch=batch, sample_index=sample_index),
                             bounding_boxes=batch["bounding_boxes"][sample_index], labels=batch["labels"][sample_index],
                             label_names=label_names, title=split_name, target_lines=object_lines,
                             augmentation_lines=augmentation_lines, display_input_size=self.input_image_size)]

    def get_input_sample_image(self, batch: Dict[str, Any], sample_index: int) -> torch.Tensor:
        """
        Gives the image of a batch shown by the input viewer and the input samples of a training launch, under its
        boxes: the image itself for the object detection, the instance segmentation trainer painting the masks of its
        objects on it.

        Args:
            batch (Dict[str, Any]): The training, validation or test batch, on the CPU.
            sample_index (int): The index of the image in the batch.

        Returns:
            torch.Tensor: The [3, H, W] image in [0, 255].
        """
        return batch["images"][sample_index]
