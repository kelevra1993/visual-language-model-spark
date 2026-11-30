"""
Tests of vision_training/evaluation/detection/detection_confusion.py on hand-built images: the matching of the
detections to the objects (the right class first), the confusion matrix with its background row and column and
the summary of the outcomes, the precision and recall overall, per class and in the table by score, and the overlap
of every detection with its object written in the captions of the sample and error images.
"""

import math
import torch

from vision_training.evaluation.detection.detection_confusion import (add_to_confusion_matrix,
                                                                      build_score_precision_table,
                                                                      compute_class_precision_recall,
                                                                      compute_precision_recall,
                                                                      gather_detection_overlaps,
                                                                      match_image_detections,
                                                                      summarise_confusion_matrix)


def test_right_class_is_matched_before_a_closer_wrong_class() -> None:
    """
    Verifies that an object found by a detection of its class counts as found even when a more confident detection of
    another class overlaps it more: the detection of the right class takes it in the first pass, and the other
    detection, left without object, is a false positive.
    """
    overlaps = torch.tensor(data=[[0.9], [0.6]], dtype=torch.float64)
    matched = match_image_detections(overlaps=overlaps, detection_scores=torch.tensor(data=[0.9, 0.5]),
                                     detection_labels=torch.tensor(data=[2, 1]),
                                     ground_truth_labels=torch.tensor(data=[1]), intersection_over_union_threshold=0.5)
    assert matched.tolist() == [-1, 0]


def test_confusion_matrix_counts_every_detection_and_object_once() -> None:
    """
    Verifies the cells of the confusion matrix of an image with a right detection, a confusion, a false positive and a
    missed object: the right detection on the diagonal, the confusion in the row of its object, the false positive in
    the background row, the missed object in the background column, the background cell empty, and the summary of
    these outcomes.
    """
    confusion_matrix = torch.zeros(size=(4, 4), dtype=torch.int64)
    add_to_confusion_matrix(
        confusion_matrix=confusion_matrix, matched_ground_truth_indices=torch.tensor(data=[0, 1, -1]),
        detection_labels=torch.tensor(data=[1, 3, 2]), ground_truth_labels=torch.tensor(data=[1, 2, 3]))
    assert confusion_matrix.tolist() == [[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]]
    # Three kept detections (right, confusion, false positive) and three objects (right, confusion, missed)
    assert summarise_confusion_matrix(confusion_matrix=confusion_matrix) == {
        "right": 1, "wrong_class": 1, "false_positives": 1, "missed": 1, "detections": 3, "objects": 3,
        "precision": 1 / 3, "recall": 1 / 3, "f1": 1 / 3}

    # An image without detection adds its objects to the background column
    add_to_confusion_matrix(
        confusion_matrix=confusion_matrix, matched_ground_truth_indices=torch.zeros(size=(0,), dtype=torch.int64),
        detection_labels=torch.zeros(size=(0,), dtype=torch.int64), ground_truth_labels=torch.tensor(data=[2, 2]))
    assert int(confusion_matrix[2, 0]) == 2 and int(confusion_matrix.sum()) == 6


def test_every_detection_reads_the_overlaps_of_its_object() -> None:
    """
    Verifies the overlaps written in the caption of every detection: a matched detection reads the box and mask
    overlaps of its own object, even when it overlaps another object more by box, a detection left without object
    reads those of the object it overlaps the most by the matching overlap (the masks here), and every detection of
    an image without object gets NaN.
    """
    overlaps = {"boxes": torch.tensor(data=[[0.6, 0.7], [0.2, 0.55], [0.1, 0.3]], dtype=torch.float64),
                "masks": torch.tensor(data=[[0.8, 0.1], [0.4, 0.2], [0.05, 0.35]], dtype=torch.float64)}
    detection_overlaps = gather_detection_overlaps(overlaps=overlaps,
                                                   matched_ground_truth_indices=torch.tensor(data=[0, -1, -1]),
                                                   matching_overlap_type="masks")
    assert detection_overlaps["boxes"].tolist() == [0.6, 0.2, 0.3]
    assert detection_overlaps["masks"].tolist() == [0.8, 0.4, 0.35]

    # An image without object, and an image without detection
    empty_overlaps = gather_detection_overlaps(overlaps={"boxes": torch.zeros(size=(2, 0), dtype=torch.float64)},
                                               matched_ground_truth_indices=torch.tensor(data=[-1, -1]),
                                               matching_overlap_type="boxes")
    assert all(math.isnan(overlap) for overlap in empty_overlaps["boxes"].tolist())
    assert gather_detection_overlaps(overlaps={"boxes": torch.zeros(size=(0, 3), dtype=torch.float64)},
                                     matched_ground_truth_indices=torch.zeros(size=(0,), dtype=torch.int64),
                                     matching_overlap_type="boxes")["boxes"].shape == (0,)


def test_precision_and_recall_are_undefined_without_detection_or_object() -> None:
    """
    Verifies the precision, recall and F1 of kept detections from their counts: the usual ratios, an F1 of 0 when
    nothing is right, and None for the precision without detection and for the recall without object, the F1 then
    being None too.
    """
    assert compute_precision_recall(right=3, detections=4, objects=6) == {"precision": 0.75, "recall": 0.5,
                                                                         "f1": 0.6}
    assert compute_precision_recall(right=0, detections=2, objects=2) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert compute_precision_recall(right=0, detections=0, objects=2) == {"precision": None, "recall": 0.0,
                                                                         "f1": None}
    assert compute_precision_recall(right=0, detections=2, objects=0) == {"precision": 0.0, "recall": None,
                                                                         "f1": None}


def test_class_precision_reads_the_column_and_class_recall_the_row() -> None:
    """
    Verifies the precision and recall of every class from a confusion matrix: the precision divides the diagonal cell
    by the detections predicted with the class (its column, false positives and confusions included), the recall by
    the objects of the class (its row, missed objects and confusions included), and a class without detection has no
    precision.
    """
    # Class 1: 2 right, 1 false positive, 1 object of class 2 taken for class 1; class 2: 1 object missed, none found
    confusion_matrix = torch.tensor(data=[[0, 1, 0], [0, 2, 0], [1, 1, 0]], dtype=torch.int64)
    assert compute_class_precision_recall(confusion_matrix=confusion_matrix) == {
        1: {"precision": 0.5, "recall": 1.0}, 2: {"precision": None, "recall": 0.0}}


def test_score_precision_table_marks_and_highlights_the_configured_score() -> None:
    """
    Verifies the precision and recall table of the report: one row per score in the given order, the configured
    score marked with '*' and highlighted, the counts then the rates (written as graded percentages), the title
    prefixed for the masks and the legend naming 'Detector.inference.score_threshold' with its value.
    """
    low_matrix = torch.tensor(data=[[0, 2, 0], [1, 3, 0], [0, 1, 1]], dtype=torch.int64)
    high_matrix = torch.tensor(data=[[0, 0, 0], [3, 1, 0], [1, 0, 1]], dtype=torch.int64)
    score_outcomes = {0.3: summarise_confusion_matrix(confusion_matrix=low_matrix),
                      0.5: summarise_confusion_matrix(confusion_matrix=high_matrix)}
    table = build_score_precision_table(score_outcomes=score_outcomes, configured_score_threshold=0.5,
                                        matching_overlap_type="masks", title_prefix="Mask")
    assert table["title"] == "Mask Precision And Recall By Score"
    assert [row[0] for row in table["rows"]] == ["0.30", "0.50 *"] and table["highlighted_rows"] == [1]

    # Score 0.30: 4 right, 1 confusion and 2 false positives over 7 detections, 1 missed over 6 objects
    assert table["rows"][0][:6] == ["0.30", 7, 4, 1, 2, 1]
    assert table["rows"][0][6:8] == [4 / 7, 4 / 6]
    assert table["percent_columns"] == table["graded_columns"] == ["Precision", "Recall", "F1"]
    assert "Detector.inference.score_threshold (0.50)" in table["legend"] and "on the masks" in table["legend"]

    # The object detection keeps the title without prefix
    assert build_score_precision_table(score_outcomes=score_outcomes, configured_score_threshold=0.3,
                                       matching_overlap_type="boxes", title_prefix="")["title"] == \
        "Precision And Recall By Score"
