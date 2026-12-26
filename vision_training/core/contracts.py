"""
Shared dictionary contracts of the training framework: the keys of the batches produced by the data loaders, of the
model outputs and of the evaluation results. The trainers, models and loaders of every task follow them, so that the
general trainer can sum the losses, evaluate every test sample once and report the evaluations without knowing the
task.

Batch dictionary, produced by the loaders and moved to the device by the 'prepare_batch' hook of the trainer:
- "images": float BGR pixels in [0, 255], [B, C, H, W] for the image tasks, [B, T, C, H, W] for the sequence tasks,
  [B, 2T, C, H, W] for the sequence comparison task (the before member then the after member of every pair).
- "labels": the targets of the task (one [N_i] tensor per image for detection, [B] for classification, ...).
- "bounding_boxes": one [N_i, 4] tensor of [x1, y1, x2, y2] boxes per image, object detection, instance
  segmentation and keypoint detection only.
- "keypoints": one [N_i, K, 3] float tensor per image of the (x, y, visibility) keypoints of its objects in image
  pixels (visibility 0 unlabelled, 1 occluded, 2 visible), padded to the most keypoints of a class, in the order of
  its boxes, keypoint detection only.
- "instance_masks": one [N_i, H, W] uint8 tensor of binary masks per image, in the order of its boxes, instance
  segmentation only.
- "instance_index_maps": [B, H, W] uint8 instance index maps given by the loaders instead of "instance_masks" with
  'Data.instance_index_maps', k on the pixels of the k-th object of the image (in the order of its boxes) and 0
  elsewhere; the 'prepare_batch' hook of the instance segmentation expands them into "instance_masks" on the device.
- "original_instance_masks" and "original_bounding_boxes": one [N_i, H0, W0] uint8 tensor of binary masks and one
  [N_i, 4] tensor of boxes per image at its original resolution, in the order of its boxes, test split of the instance
  segmentation evaluated at the original resolution only.
- "masks": [B, H, W] int64 class index of every pixel, semantic segmentation only (padding and unlabelled pixels at
  IGNORED_LABEL_INDEX).
- "sequence_mask": [B, T] booleans, True for the real frames of padded sequences, sequence tasks only ([B, 2T] for the
  pairs, the real frames coming first within each member).
- "sample_identifiers": [B] identifiers of the samples, used to evaluate every test sample exactly once.

Model output dictionary:
- every key ending in "_loss" is a scalar loss, all of them being summed by the trainer into the total loss;
- the other keys are the predictions of the task, documented by its model.
"""
import numpy as np
import torch

from pathlib import Path
from typing import Any, Dict, List, NotRequired, Optional, TypedDict

# Key suffix of the losses returned by the models, all summed into the total loss by the trainer
LOSS_KEY_SUFFIX = "_loss"

# Batch key of the sample identifiers, used to evaluate every test sample exactly once
SAMPLE_IDENTIFIERS_KEY = "sample_identifiers"

# Label of the frames without class in the sequence labelling batches (padding frames, frames of unmapped
# categories) and of the pixels without class in the segmentation masks (padding, unlabelled pixels), ignored by the
# losses and metrics of these tasks
IGNORED_LABEL_INDEX = -100


class SequenceGrouping(TypedDict):
    """
    Grouping of the frames of a batch of images into sequences, given by the frame encoder of the sequence models to
    the sequence normalization layers of the backbone, which compute their statistics over the frames of each
    sequence. Either 'frames_per_sequence' is set (consecutive groups of the same number of frames, the frames of a
    [B, T] batch flattened in order, the path without masks of the deployment), or 'frame_sequence_indices' and
    'number_sequences' are (the group of every frame, for groups of any size, the path with masks of the training).
    """
    frames_per_sequence: Optional[int]
    frame_sequence_indices: Optional[torch.Tensor]
    number_sequences: Optional[int]


class EvaluationTable(TypedDict):
    """
    Table of the report of an evaluated checkpoint, rendered by evaluation/report_formatting.py in the console and in
    the Results.txt file of the run: its title, its column names (a line break makes a two-line header) and its rows of
    raw cells (text, integers, floats with 4 decimals, None written "—"), the per-class rows stored in class index
    order. The rows are shown by ascending value of the sort column, the worst classes first (None last, ties in
    stored order), or in stored order without one. A per-class table is only shown with the per-class report, and its
    legend is written below it. The percent columns hold rates between 0 and 1 written as percentages ("94.03 %"),
    their cells staying raw so that the sort is unchanged; the columns of counts, ranks, thresholds or errors are left
    out of them and keep their values. The graded columns, among the percent columns, colour their rates in the console
    from red (0) to green (1), for the tables read at a glance such as the anchor recall. The section breaks are the
    indices of the rows (in stored order, for a table without sort column) before which an empty line separates the
    groups of rows, e.g. all the objects, the object sizes and the detection levels of the recall tables, and the column
    spacing is the number of padding spaces between two columns besides the one of the column separator, 2 when it is
    not given. The highlighted rows (indices in stored order, e.g. all the objects of the size tables) are drawn in
    bold in the console, their cells outside the graded columns in HIGHLIGHTED_ROW_STYLE, so that the eye finds them
    first.
    """
    title: str
    columns: List[str]
    rows: List[List[Any]]
    sort_column: Optional[str]
    per_class: bool
    legend: str
    percent_columns: List[str]
    graded_columns: NotRequired[List[str]]
    section_breaks: NotRequired[List[int]]
    column_spacing: NotRequired[int]
    highlighted_rows: NotRequired[List[int]]


class EvaluationResults(TypedDict):
    """
    Results of the evaluation of a checkpoint on the test split, computed by the task and reported by the general
    trainer (evaluation/evaluation_report.py): the evaluated samples name the block of the report, the global metrics,
    notes and tables are printed and appended to the Results.txt file of the run, the scalars are written to the Test
    TensorBoard writer (and gathered in the evaluation summary of the checkpoints), and the files are extra outputs
    saved by the task (class metrics, confusion matrix, predictions...). The class scalars (one per class and metric)
    and the images (e.g. the confusion matrix) are per-class outputs, only reported with the per-class report, like
    the per-class tables. The sample images (the fixed test samples drawn with their targets and predictions by the
    build_sample_image hook of the task) are added by the general trainer, not by the task, and written to
    TensorBoard at every evaluation, whatever the per-class report. Every image is an [H, W, 3] uint8 RGB array. The
    headline metric is the name of the scalar comparing the checkpoints of a run, the higher the better. The percent
    metrics are the global metrics that are rates written as percentages in the report and in the best checkpoint line
    ("94.03 %"), with the headline metric when it is a rate outside the global metrics (the mAP of the detection
    tasks, the OKS mAP of the keypoint detection), the metrics and scalars themselves staying between 0 and 1; the
    other global metrics (ranks, effective rank, standard deviations, pixel errors) keep 4 decimals. The graded
    metrics, optional, are the key rates of the task (the accuracy, balanced accuracy, macro F1 and top-k accuracy of
    the classification), written in the console as badges on the red to green colour of their rate, the other metrics
    of the grid then left plain, so that they are found and judged at a glance.
    """
    evaluated_samples: str
    metrics: Dict[str, float]
    notes: List[str]
    tables: List[EvaluationTable]
    scalars: Dict[str, float]
    class_scalars: Dict[str, float]
    images: Dict[str, np.ndarray]
    sample_images: Dict[str, np.ndarray]
    files: Dict[str, Path]
    headline_metric: str
    percent_metrics: List[str]
    graded_metrics: NotRequired[List[str]]


class ClassificationBatch(TypedDict):
    """
    Batch of the classification task, on the device and in the precision of the model: one int64 class index per
    image ([B]), or one float multi-hot vector per image ([B, K]) in multi-label mode. A training batch of a
    distillation with images without labels holds them after the labelled ones, its labels being those of the
    labelled images only, told apart by the [B] boolean 'labelled_mask'.
    """
    images: torch.Tensor
    labels: torch.Tensor
    sample_identifiers: torch.Tensor
    labelled_mask: NotRequired[torch.Tensor]


class SelfSupervisedBatch(TypedDict):
    """
    Batch of the self-supervised task, on the device and in the precision of the model: [B, 3, H, W] images, from
    which the trainer draws the random views of every image, and one int64 class index per image ([B]), used by
    the k-nearest neighbour evaluation only, IGNORED_LABEL_INDEX for the unlabelled images, with the [B, 4] float32
    window [left, top, right, bottom] of every image in the input, kept on the CPU, inside which the views crop.
    """
    images: torch.Tensor
    labels: torch.Tensor
    sample_identifiers: torch.Tensor
    image_windows: torch.Tensor


class SequenceBatch(TypedDict):
    """
    Batch of the sequence tasks, on the device and in the precision of the model: [B, T, C, H, W] frames padded with
    black frames, the [B, T] sequence mask (True for the real frames, which come first), and one int64 class index
    per sequence ([B], many to one) or per frame ([B, T] with -100 on the frames without class, many to many). For the
    sequence comparison task, the frames and the mask hold the before member followed by the after member of every
    pair ([B, 2T, C, H, W] and [B, 2T], the real frames first within each member), with one class index per pair. A
    training batch of a distillation with sequences without labels holds them after the labelled ones, its labels
    being those of the labelled sequences only, told apart by the [B] boolean 'labelled_mask'.
    """
    images: torch.Tensor
    sequence_mask: torch.Tensor
    labels: torch.Tensor
    sample_identifiers: torch.Tensor
    labelled_mask: NotRequired[torch.Tensor]


class SegmentationBatch(TypedDict):
    """
    Batch of the semantic segmentation task, on the device and in the precision of the model: [B, 3, H, W] images and
    the [B, H, W] int64 class index of every pixel, IGNORED_LABEL_INDEX on the padding and the unlabelled pixels. A
    training batch of a distillation with images without labels holds them after the labelled ones, every pixel of
    their masks ignored, told apart by the [B] boolean 'labelled_mask'.
    """
    images: torch.Tensor
    masks: torch.Tensor
    sample_identifiers: torch.Tensor
    labelled_mask: NotRequired[torch.Tensor]


class DetectionBatch(TypedDict):
    """
    Batch of the object detection task, on the device and in the precision of the model, with the [B, 4] window of
    every image in the network input ('image_windows', data/preprocessing.py:compute_image_window), to which the
    detector clips its detections in evaluation mode. A training batch of a distillation with images without labels
    holds them after the labelled ones, without boxes until the teacher gives them theirs, told apart by the [B]
    boolean 'labelled_mask'.
    """
    images: torch.Tensor
    bounding_boxes: List[torch.Tensor]
    labels: List[torch.Tensor]
    sample_identifiers: torch.Tensor
    image_windows: torch.Tensor
    labelled_mask: NotRequired[torch.Tensor]


class InstanceSegmentationBatch(DetectionBatch):
    """
    Batch of the instance segmentation task, on the device: the detection batch with the binary mask of every object,
    one [N_i, H, W] uint8 tensor per image in the order of its boxes and labels, and, for the test split evaluated at
    the original resolution only, the masks ([N_i, H0, W0] uint8) and boxes ([N_i, 4]) of the same objects at the
    original resolution of every image.
    """
    instance_masks: List[torch.Tensor]
    original_instance_masks: NotRequired[List[torch.Tensor]]
    original_bounding_boxes: NotRequired[List[torch.Tensor]]


class KeypointBatch(DetectionBatch):
    """
    Batch of the keypoint detection task, on the device: the detection batch of the whole images with the keypoints of
    every object, one [N_i, K, 3] float tensor of (x, y, visibility) per image in the order of its boxes and labels, in
    continuous image pixels (the first pixel centre at 0.5), padded to the most keypoints of a class. With
    'KeypointHead.ignore_unlabelled_objects', the training and validation batches hold the [B, H, W] uint8
    'ignored_regions', 1 on the pixels of the objects left out for having no labelled keypoint, which the heatmap loss
    leaves out. The test batches hold, on the CPU and one tensor per image, the [U, 4] 'ignored_bounding_boxes', [U]
    'ignored_labels' and [U] 'ignored_crowds' of the same objects, which the evaluation ignores. A training batch also
    holds the DataAugmenter 'augmentation_reports' of its images, for the input viewer.
    """
    keypoints: List[torch.Tensor]
    ignored_regions: NotRequired[torch.Tensor]
    ignored_bounding_boxes: NotRequired[List[torch.Tensor]]
    ignored_labels: NotRequired[List[torch.Tensor]]
    ignored_crowds: NotRequired[List[torch.Tensor]]
    augmentation_reports: NotRequired[List[Dict[str, Any]]]
