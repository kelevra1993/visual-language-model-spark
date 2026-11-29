"""
Mean average precision of the object detection, instance segmentation and keypoint detection tasks: matching of the
detections to the ground truths by their boxes, their masks or their object keypoint similarity, precision-recall
curves and average precision (the area under the curve) over the overlap thresholds, for all the objects and for the
five object sizes relative to the image (object_sizes.py), the recall of all the detections at the same thresholds
(mean average recall), and the score threshold of every class reaching a target precision at an overlap of 0.5. The
thresholds 0.5 to 0.95 are those of COCO, but the matching is the PASCAL VOC rule (match_detections_to_ground_truth),
kept on purpose, so the mAP@[0.5:0.95] values are not those of pycocotools. As in pycocotools, the
detections found on the objects the evaluation ignores (the keypoint objects without labelled keypoint) are neither
true nor false positives. Used by the detection, instance segmentation and keypoint trainers to evaluate a checkpoint
on the test split, whose report is built by average_precision_report.py.
"""

import torch

from typing import Any, Dict, List, Optional, Set, Tuple

from vision_training.evaluation.classification.threshold_finder import find_score_threshold
from vision_training.evaluation.detection.object_sizes import (OBJECT_SIZE_SIDE_SHARES, compute_box_areas,
                                                              compute_side_shares, is_in_object_size)
from vision_training.models.detection.box_operations import get_intersection_over_union

# Method computing the average precision from a precision-recall curve, the area under the curve, which keys the results
# of evaluate_detections and ends the names of the mAP scalars ('mAP@0.5/area'), as in the runs evaluated before
AVERAGE_PRECISION_METHOD = "area"

# Intersection over union thresholds of the mAP@[0.5:0.95], those of COCO from 0.50 to 0.95 in steps of 0.05, at which
# the detections are matched with the PASCAL VOC rule (match_detections_to_ground_truth)
INTERSECTION_OVER_UNION_THRESHOLDS = [round(0.5 + 0.05 * index, 2) for index in range(10)]

# Overlaps comparing a detection with a ground truth: their boxes, their masks (instance segmentation), or the object
# keypoint similarity of their keypoints (keypoint detection), the last two computed beforehand by the trainer
OVERLAP_TYPES = ["boxes", "masks", "keypoints"]

# Intersection over union threshold of the score threshold of every class, the one of the headline mAP@0.5
CLASS_THRESHOLD_INTERSECTION_OVER_UNION = 0.5

# Metrics summarised over the thresholds: the key of their mean and of their class values in the results of
# compute_mean_average_precision, and their name in the summary (mAP and class_AP, mAR and class_AR)
SUMMARISED_METRICS = [("mean_average_precision", "class_average_precisions", "AP"),
                      ("mean_recall", "class_recalls", "AR")]


def pair_detections_with_ground_truths(detection_image_indices: torch.Tensor,
                                       ground_truths_per_image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Lists every pair of a detection and a ground truth of the same image, for all the images at once, so that
    gather_class_detections compares the detections with the ground truths of their image without a loop over the
    images: detection by detection, and within a detection in the order of the ground truths of its image, which is
    the order of the overlap matrix of every image read row by row, one image after the other.

    Args:
        detection_image_indices (torch.Tensor): The [N] image index of every detection of all the images, the
            detections of an image one after the other and the images in order.
        ground_truths_per_image (torch.Tensor): The [I] number of ground truths of every image.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The [P] index of the detection and the [P] index of the ground truth (among
            the ground truths of all the images, one image after the other) of every pair.
    """
    ground_truth_starts = torch.cumsum(input=ground_truths_per_image, dim=0) - ground_truths_per_image
    pairs_per_detection = ground_truths_per_image[detection_image_indices]
    pair_detection_indices = torch.repeat_interleave(input=torch.arange(end=len(detection_image_indices)),
                                                     repeats=pairs_per_detection)

    # Rank of every pair among the pairs of its detection, which is the index of its ground truth within the image
    pair_starts = torch.cumsum(input=pairs_per_detection, dim=0) - pairs_per_detection
    pair_offsets = torch.arange(end=len(pair_detection_indices)) - pair_starts[pair_detection_indices]
    pair_ground_truth_indices = ground_truth_starts[detection_image_indices[pair_detection_indices]] + pair_offsets
    return pair_detection_indices, pair_ground_truth_indices


def find_best_ground_truth(pair_detection_indices: torch.Tensor, pair_ground_truth_indices: torch.Tensor,
                           pair_overlaps: torch.Tensor, number_detections: int,
                           number_ground_truths: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Finds, for every detection, the ground truth of its own class and image that overlaps it the most, from the
    overlaps of the pairs of a detection and a ground truth of the same class and image (box or mask intersection over
    union, or object keypoint similarity), for all the images at once. This best match does not depend on the threshold
    nor on which ground truths are already matched, so gather_class_detections computes it once and the matching reuses
    it at every threshold. On a tie, the first ground truth of the image wins.

    Args:
        pair_detection_indices (torch.Tensor): The [P] detection of every pair.
        pair_ground_truth_indices (torch.Tensor): The [P] ground truth of every pair, among those of all the images.
        pair_overlaps (torch.Tensor): The [P] float64 overlap of every pair.
        number_detections (int): The number of detections of all the images.
        number_ground_truths (int): The number of ground truths of all the images.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: For every detection, the float64 overlap with its best ground truth (0 when
            its image has none of its class) and the index of that ground truth among those of all the images (-1 when
            its image has none of its class).
    """
    best_overlaps = torch.full(size=(number_detections,), fill_value=-torch.inf, dtype=torch.float64).scatter_reduce(
        dim=0, index=pair_detection_indices, src=pair_overlaps, reduce="amax")

    # The first ground truth reaching the best overlap of its detection, the ground truths keeping the order of the
    # images, a detection without pair keeping the index past the last ground truth
    is_best_pair = pair_overlaps == best_overlaps[pair_detection_indices]
    best_ground_truth_indices = torch.full(size=(number_detections,), fill_value=number_ground_truths,
                                           dtype=torch.int64).scatter_reduce(
        dim=0, index=pair_detection_indices[is_best_pair], src=pair_ground_truth_indices[is_best_pair], reduce="amin")

    # Detections without ground truth of their class in their image get an overlap of 0 and no index
    has_best_ground_truth = best_ground_truth_indices < number_ground_truths
    best_overlaps = torch.where(has_best_ground_truth, best_overlaps, torch.zeros_like(input=best_overlaps))
    best_ground_truth_indices = torch.where(has_best_ground_truth, best_ground_truth_indices,
                                            torch.full_like(input=best_ground_truth_indices, fill_value=-1))
    return best_overlaps, best_ground_truth_indices


def rank_ground_truths_within_class(ground_truth_image_indices: torch.Tensor,
                                    ground_truth_labels: torch.Tensor) -> torch.Tensor:
    """
    Gives the rank of every ground truth among the ground truths of its class in its image, in the order of the image,
    the index under which match_detections_to_ground_truth and the object sizes know the best ground truth of a
    detection (gather_class_detections).

    Args:
        ground_truth_image_indices (torch.Tensor): The [M] image index of every ground truth of all the images.
        ground_truth_labels (torch.Tensor): The [M] class index of every ground truth.

    Returns:
        torch.Tensor: The [M] int64 rank of every ground truth within its class and image, from 0.
    """
    if len(ground_truth_labels) == 0:
        return torch.zeros(size=(0,), dtype=torch.int64)

    # Ground truths grouped by image and class, in their order within a group (stable sort)
    group_keys = ground_truth_image_indices * (int(ground_truth_labels.max()) + 1) + ground_truth_labels
    order = torch.argsort(input=group_keys, stable=True)
    sorted_keys = group_keys[order]

    # Rank within a group: the distance to the first ground truth of the group
    positions = torch.arange(end=len(order))
    starts_group = torch.cat(tensors=[torch.tensor(data=[True]), sorted_keys[1:] != sorted_keys[:-1]])
    group_starts = torch.cummax(input=torch.where(starts_group, positions, torch.zeros_like(input=positions)),
                                dim=0).values
    ranks = torch.empty_like(input=order)
    ranks[order] = positions - group_starts
    return ranks


def find_free_ignored_object(candidates: List[Tuple[float, int]], image_crowds: List[bool],
                             taken_ignored_objects: Set[Tuple[int, int]], image_index: int,
                             intersection_over_union_threshold: float) -> int:
    """
    Finds the ignored object that takes a detection which found no free ground truth, for
    match_detections_to_ground_truth: as in pycocotools, the most overlapping ignored object of its image and class
    reaching the threshold that is a crowd, which takes any number of detections, or that no more confident detection
    took yet, the last one in the order of the ground truths on a tie. The next ignored object is tried when the most
    overlapping one is taken, since the overlaps of the objects without labelled keypoint often tie at 1 on the crowded
    images.

    Args:
        candidates (List[Tuple[float, int]]): The overlap and index of every ignored object the detection overlaps, by
            decreasing overlap then decreasing index (gather_class_detections).
        image_crowds (List[bool]): Whether every ignored object of the class in the image of the detection is a crowd,
            in the order of these objects.
        taken_ignored_objects (Set[Tuple[int, int]]): The image and index of the ignored objects already taken.
        image_index (int): The image of the detection.
        intersection_over_union_threshold (float): The minimum overlap for a detection to find its object.

    Returns:
        int: The index of the ignored object within the ignored objects of the class in the image, -1 when none takes
            the detection.
    """
    for overlap, ignored_index in candidates:
        if overlap < intersection_over_union_threshold:
            break
        if image_crowds[ignored_index] or (image_index, ignored_index) not in taken_ignored_objects:
            return ignored_index
    return -1


def match_detections_to_ground_truth(detection_image_indices: torch.Tensor, best_intersection_over_union: torch.Tensor,
                                     best_ground_truth_indices: torch.Tensor,
                                     ignored_candidates: Dict[int, List[Tuple[float, int]]],
                                     ignored_crowds: List[List[bool]],
                                     intersection_over_union_threshold: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Marks every detection of a class as a true positive, a false positive or an ignored detection, going through the
    detections from the most to the least confident. A detection is a true positive when its best ground truth
    overlaps it by at least the threshold and was not already taken by a more confident detection, otherwise it is a
    false positive (PASCAL VOC rule: a detection whose best ground truth is already matched is a false positive, even
    if another one overlaps it). The COCO evaluation (pycocotools) instead gives such a detection the best ground truth
    not taken yet that still reaches the threshold; this VOC rule is kept on purpose at every threshold, the COCO
    thresholds of mAP@[0.5:0.95] included. As in pycocotools, a detection that is not a true positive is ignored,
    neither true nor false positive, when an ignored object (a keypoint object without labelled keypoint) reaching the
    threshold takes it (find_free_ignored_object). The true positives are found without a loop over the detections:
    the most confident detection reaching every ground truth is the first of the detections sharing that best ground
    truth, the detections being sorted; only the detections overlapping an ignored object are visited one by one.

    Args:
        detection_image_indices (torch.Tensor): The [D] image index of every detection, sorted by decreasing score.
        best_intersection_over_union (torch.Tensor): The [D] overlap with the best ground truth, from
            find_best_ground_truth.
        best_ground_truth_indices (torch.Tensor): The [D] index of the best ground truth within its image, -1 if none.
        ignored_candidates (Dict[int, List[Tuple[float, int]]]): For the position of every detection overlapping an
            ignored object, the overlap and index of these objects by decreasing overlap (gather_class_detections).
        ignored_crowds (Dict[int, List[bool]]): For every image holding ignored objects of the class, whether each of
            them is a crowd.
        intersection_over_union_threshold (float): The minimum overlap for a detection to find its object.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The [D] boolean true positive flags and ignored flags, in the same order as
            the detections.
    """
    number_detections = len(detection_image_indices)
    true_positive_flags = torch.zeros(size=(number_detections,), dtype=torch.bool)
    ignored_flags = torch.zeros(size=(number_detections,), dtype=torch.bool)

    # The detections reaching their best ground truth, keyed by that ground truth (its image and its index, -1 being
    # shifted to 0), the first of every key in the score order taking it
    candidate_flags = best_intersection_over_union >= intersection_over_union_threshold
    candidate_positions = torch.nonzero(input=candidate_flags).flatten()
    if len(candidate_positions) > 0:
        indices_per_image = int(best_ground_truth_indices.max()) + 2
        candidate_keys = (detection_image_indices[candidate_positions] * indices_per_image +
                          best_ground_truth_indices[candidate_positions] + 1)
        _, key_indices = torch.unique(input=candidate_keys, return_inverse=True)
        first_positions = torch.full(size=(int(key_indices.max()) + 1,), fill_value=number_detections,
                                     dtype=torch.int64).scatter_reduce(dim=0, index=key_indices,
                                                                       src=candidate_positions, reduce="amin")
        true_positive_flags[first_positions] = True

    # A detection finding no free ground truth is ignored when a crowd or a free ignored object takes it, the most
    # confident detection first
    taken_ignored_objects = set()
    for detection_index in sorted(ignored_candidates):
        if bool(true_positive_flags[detection_index]):
            continue
        image_index = int(detection_image_indices[detection_index])
        ignored_index = find_free_ignored_object(
            candidates=ignored_candidates[detection_index], image_crowds=ignored_crowds[image_index],
            taken_ignored_objects=taken_ignored_objects, image_index=image_index,
            intersection_over_union_threshold=intersection_over_union_threshold)
        if ignored_index >= 0:
            ignored_flags[detection_index] = True
            taken_ignored_objects.add((image_index, ignored_index))

    return true_positive_flags, ignored_flags


def compute_precision_recall(true_positive_flags: torch.Tensor, number_ground_truth: int) -> Tuple[
        torch.Tensor, torch.Tensor]:
    """
    Builds the precision-recall curve of a class from its true positive flags: every detection, taken in decreasing
    score order, is one point of the curve, the precision and recall obtained if the score threshold was its score.

    Args:
        true_positive_flags (torch.Tensor): The [D] boolean true positive flags, sorted by decreasing score.
        number_ground_truth (int): The number of ground truth boxes of the class, strictly positive.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The [D] float64 precisions and recalls.
    """
    cumulative_true_positives = torch.cumsum(input=true_positive_flags.to(dtype=torch.float64), dim=0)
    cumulative_false_positives = torch.cumsum(input=(~true_positive_flags).to(dtype=torch.float64), dim=0)

    precisions = cumulative_true_positives / (cumulative_true_positives + cumulative_false_positives)
    recalls = cumulative_true_positives / number_ground_truth
    return precisions, recalls


def compute_average_precision(precisions: torch.Tensor, recalls: torch.Tensor) -> float:
    """
    Summarises the precision-recall curve of a class into its average precision, the area under the curve made
    monotonic (PASCAL VOC 2010 and later), the curve coming from the PASCAL VOC matching.

    Args:
        precisions (torch.Tensor): The [D] precisions, from compute_precision_recall.
        recalls (torch.Tensor): The [D] non-decreasing recalls, from compute_precision_recall.

    Returns:
        float: The average precision, within [0, 1], 0 when there is no detection.
    """
    if len(precisions) == 0:
        return 0.0

    # Add the boundary points of the curve, at recall 0 and recall 1, both with precision 0
    extended_recalls = torch.cat(tensors=[torch.tensor([0.0], dtype=torch.float64), recalls,
                                          torch.tensor([1.0], dtype=torch.float64)])
    extended_precisions = torch.cat(tensors=[torch.tensor([0.0], dtype=torch.float64), precisions,
                                             torch.tensor([0.0], dtype=torch.float64)])

    # Remove the zigzag of the curve, every precision becomes the maximum precision on its right
    extended_precisions = torch.flip(input=torch.cummax(input=torch.flip(input=extended_precisions, dims=[0]),
                                                        dim=0).values, dims=[0])

    # Sum the rectangles found where the recall changes, of width the recall step and height the precision
    change_indices = torch.nonzero(input=extended_recalls[1:] != extended_recalls[:-1]).flatten()
    return float(torch.sum((extended_recalls[change_indices + 1] - extended_recalls[change_indices]) *
                           extended_precisions[change_indices + 1]))


def measure_object_areas(detections: List[Dict[str, torch.Tensor]], ground_truths: List[Dict[str, torch.Tensor]],
                         overlap_type: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gives the areas sizing every detection and every ground truth of all the images, for the average precision by
    object size (gather_class_detections): the mask areas computed beforehand by the instance segmentation trainer for
    the masks, the box areas otherwise.

    Args:
        detections (List[Dict[str, torch.Tensor]]): The detections of every image (see gather_class_detections).
        ground_truths (List[Dict[str, torch.Tensor]]): The ground truths of every image (see gather_class_detections).
        overlap_type (str): "boxes", "masks" or "keypoints".

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The [N] float64 areas of the detections and the [M] float64 areas of the
            ground truths, one image after the other, in squared pixels.
    """
    if overlap_type == "masks":
        return (torch.cat(tensors=[detection["mask_areas"] for detection in detections]).to(dtype=torch.float64),
                torch.cat(tensors=[ground_truth["mask_areas"] for ground_truth in ground_truths]).to(
                    dtype=torch.float64))
    return (compute_box_areas(boxes=torch.cat(tensors=[detection["boxes"] for detection in detections]).to(
                dtype=torch.float64)),
            compute_box_areas(boxes=torch.cat(tensors=[ground_truth["boxes"] for ground_truth in ground_truths]).to(
                dtype=torch.float64)))


def measure_pair_overlaps(detections: List[Dict[str, torch.Tensor]], ground_truths: List[Dict[str, torch.Tensor]],
                          overlap_type: str, pair_detection_indices: torch.Tensor,
                          pair_ground_truth_indices: torch.Tensor, kept_pairs: torch.Tensor) -> torch.Tensor:
    """
    Gives the overlaps of the kept pairs of a detection and a ground truth of the same image (those of the same class,
    gather_class_detections): the box intersection over union of the pair (object detection, and the box AP of the
    instance segmentation), or the mask overlap or object keypoint similarity the instance segmentation or keypoint
    trainer computed beforehand for every detection and ground truth of an image, read from its matrix.

    Args:
        detections (List[Dict[str, torch.Tensor]]): The detections of every image (see gather_class_detections).
        ground_truths (List[Dict[str, torch.Tensor]]): The ground truths of every image (see gather_class_detections).
        overlap_type (str): "boxes", "masks" or "keypoints".
        pair_detection_indices (torch.Tensor): The [P] detection of every pair (pair_detections_with_ground_truths).
        pair_ground_truth_indices (torch.Tensor): The [P] ground truth of every pair.
        kept_pairs (torch.Tensor): The [P] booleans of the pairs to measure.

    Returns:
        torch.Tensor: The [K] float64 overlaps of the kept pairs, in their order.

    Raises:
        ValueError: If the overlap matrix of an image does not have a row per detection and a column per ground truth.
    """
    if overlap_type == "boxes":
        detection_boxes = torch.cat(tensors=[detection["boxes"] for detection in detections]).to(dtype=torch.float64)
        ground_truth_boxes = torch.cat(tensors=[ground_truth["boxes"] for ground_truth in ground_truths]).to(
            dtype=torch.float64)
        return get_intersection_over_union(
            boxes_1=detection_boxes[pair_detection_indices[kept_pairs]].unsqueeze(dim=1),
            boxes_2=ground_truth_boxes[pair_ground_truth_indices[kept_pairs]].unsqueeze(dim=1)).flatten()

    # The matrices of the images read row by row, one image after the other, follow the order of the pairs
    matrix_name = "mask_overlaps" if overlap_type == "masks" else "keypoint_overlaps"
    for image_index, (detection, ground_truth) in enumerate(zip(detections, ground_truths, strict=True)):
        expected_shape = (len(detection["labels"]), len(ground_truth["labels"]))
        if tuple(detection[matrix_name].shape) != expected_shape:
            raise ValueError(f"Expected the '{matrix_name}' of image {image_index} to have the shape {expected_shape} "
                             f"(detections, ground truths), got {tuple(detection[matrix_name].shape)}.")
    return torch.cat(tensors=[detection[matrix_name].reshape(-1) for detection in detections]).to(
        dtype=torch.float64)[kept_pairs]


def gather_ignored_candidates(detection: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor],
                              image_index: int, class_positions: torch.Tensor,
                              ignored_candidates: Dict[int, Dict[int, List[Tuple[float, int]]]],
                              ignored_crowds: Dict[int, Dict[int, List[bool]]]) -> None:
    """
    Adds the objects of one image the evaluation ignores (the keypoint objects without labelled keypoint) to the
    gathered detections of their class, for match_detections_to_ground_truth: the crowd flags of the ignored objects of
    every class in the image, and, for every detection of the class overlapping some of them, their overlap and index
    within the ignored objects of the class in the image, by decreasing overlap then decreasing index, under the
    position of the detection in the score order of its class.

    Args:
        detection (Dict[str, torch.Tensor]): The detection 'labels' [D] and 'ignored_overlaps' [D, U] of the image.
        ground_truth (Dict[str, torch.Tensor]): The 'ignored_labels' [U] and 'ignored_crowds' [U] of the image.
        image_index (int): The index of the image.
        class_positions (torch.Tensor): The [D] position of every detection of the image in the score order of its
            class, -1 for a detection out of the foreground classes.
        ignored_candidates (Dict[int, Dict[int, List[Tuple[float, int]]]]): The candidates of every foreground class,
            filled in place.
        ignored_crowds (Dict[int, Dict[int, List[bool]]]): The crowd flags of every foreground class by image, filled
            in place.
    """
    for class_label in torch.unique(input=ground_truth["ignored_labels"]).tolist():
        # Ignored objects of a class out of the foreground classes are never matched
        if class_label not in ignored_candidates:
            continue
        ignored_mask = ground_truth["ignored_labels"] == class_label
        ignored_crowds[class_label][image_index] = ground_truth["ignored_crowds"][ignored_mask].tolist()

        # Ignored objects of the class overlapped by every detection of the class, by decreasing overlap
        class_mask = detection["labels"] == class_label
        class_overlaps = detection["ignored_overlaps"][class_mask][:, ignored_mask].to(dtype=torch.float64)
        for position, overlaps in zip(class_positions[class_mask].tolist(), class_overlaps.tolist(), strict=True):
            candidates = sorted([(overlap, ignored_index) for ignored_index, overlap in enumerate(overlaps)
                                 if overlap > 0], reverse=True)
            if candidates:
                ignored_candidates[class_label][position] = candidates


def gather_class_detections(detections: List[Dict[str, torch.Tensor]], ground_truths: List[Dict[str, torch.Tensor]],
                            number_classes: int, overlap_type: str = "boxes") -> Dict[int, Dict[str, Any]]:
    """
    Gathers the detections of every foreground class over all images, sorted by decreasing score, with their best
    matching ground truth, and counts the ground truths of every class: everything the average precision of a class
    needs, independently of the intersection over union threshold. All the classes and images are gathered at once,
    from the pairs of a detection and a ground truth of the same class and image (pair_detections_with_ground_truths,
    find_best_ground_truth), without a loop over the classes or the images, which took 10 to 15 minutes on the 20,000
    test images of Open Images and its 601 classes. The detections and ground truths are compared by their boxes (object detection, and
    the box AP of the instance segmentation), by their masks (mask AP of the instance segmentation) or by the object
    keypoint similarity of their keypoints (keypoint detection), the last two overlaps being computed beforehand by the
    trainer (measure_pair_overlaps). The sizes of the detections, of their best ground truth and of every ground truth
    (mask areas for the masks, box areas otherwise, as side shares of their image, compute_side_shares) are kept for
    the average precision by object size. Within a class, the detections of equal score keep the order of the images
    and of the detections of an image, and the ground truths that order too. The ground truths may also list objects
    the evaluation ignores (the keypoint objects without labelled keypoint), with which the detections have their own
    overlaps: the ignored objects every detection overlaps are kept by decreasing overlap, for
    match_detections_to_ground_truth, and these objects are not counted (gather_ignored_candidates). Detections and
    ground truths of a class out of 1 to number_classes - 1 are left out.

    Args:
        detections (List[Dict[str, torch.Tensor]]): For every image, its detection 'boxes' [N, 4], 'scores' [N] and
            'labels' [N], for the masks the 'mask_overlaps' [N, M], the mask intersection over union of every
            detection with every ground truth of the image, and the 'mask_areas' [N] of the detection masks, for the
            keypoints the 'keypoint_overlaps' [N, M], the object keypoint similarity of every detection with every
            ground truth of the image, and with ignored objects the 'ignored_overlaps' [N, U] with every one of them.
        ground_truths (List[Dict[str, torch.Tensor]]): For every image, its ground truth 'boxes' [M, 4] and
            'labels' [M], the 'image_area' of the image the boxes are in (network input or original image), for the
            masks the 'mask_areas' [M] of the ground truth masks, and the 'ignored_labels' [U] and 'ignored_crowds'
            [U] of its ignored objects when the task has them (keypoint detection).
        number_classes (int): The number of classes, background (index 0) included.
        overlap_type (str): "boxes", "masks" or "keypoints". Defaults to "boxes".

    Returns:
        Dict[int, Dict[str, Any]]: For every foreground class index, the sorted 'scores', 'image_indices',
            'best_intersection_over_union', 'best_ground_truth_indices' (within the ground truths of the class in the
            image, -1 without any), 'detection_side_shares' and 'best_ground_truth_side_shares' (-1 without ground
            truth in the image) of its detections, the 'ignored_candidates' (for the position in the score order of
            every detection overlapping an ignored object, the overlap and index of these objects by decreasing
            overlap), the 'ignored_crowds' of the ignored objects of the class in every image holding some, the
            'ground_truth_side_shares' and the 'number_ground_truth' of the class.

    Raises:
        ValueError: If the overlap type is not one of OVERLAP_TYPES.
    """
    if overlap_type not in OVERLAP_TYPES:
        raise ValueError(f"Unknown overlap type {overlap_type!r}, expected one of {OVERLAP_TYPES}.")

    # Detections and ground truths of all the images one after the other, with the image of every one of them
    detection_labels = torch.cat(tensors=[detection["labels"] for detection in detections]).to(dtype=torch.int64)
    ground_truth_labels = torch.cat(tensors=[ground_truth["labels"] for ground_truth in ground_truths]).to(
        dtype=torch.int64)
    image_indices = torch.arange(end=len(detections))
    detection_image_indices = torch.repeat_interleave(input=image_indices, repeats=torch.tensor(
        data=[len(detection["labels"]) for detection in detections], dtype=torch.int64))
    ground_truths_per_image = torch.tensor(data=[len(ground_truth["labels"]) for ground_truth in ground_truths],
                                           dtype=torch.int64)
    ground_truth_image_indices = torch.repeat_interleave(input=image_indices, repeats=ground_truths_per_image)

    # Best ground truth of its class and image of every detection, from the pairs of the same class and image
    pair_detection_indices, pair_ground_truth_indices = pair_detections_with_ground_truths(
        detection_image_indices=detection_image_indices, ground_truths_per_image=ground_truths_per_image)
    same_class_pairs = detection_labels[pair_detection_indices] == ground_truth_labels[pair_ground_truth_indices]
    pair_overlaps = measure_pair_overlaps(detections=detections, ground_truths=ground_truths, overlap_type=overlap_type,
                                          pair_detection_indices=pair_detection_indices,
                                          pair_ground_truth_indices=pair_ground_truth_indices,
                                          kept_pairs=same_class_pairs)
    best_overlaps, best_ground_truth_indices = find_best_ground_truth(
        pair_detection_indices=pair_detection_indices[same_class_pairs],
        pair_ground_truth_indices=pair_ground_truth_indices[same_class_pairs], pair_overlaps=pair_overlaps,
        number_detections=len(detection_labels), number_ground_truths=len(ground_truth_labels))
    has_best_ground_truth = best_ground_truth_indices >= 0
    ground_truth_class_ranks = rank_ground_truths_within_class(ground_truth_image_indices=ground_truth_image_indices,
                                                               ground_truth_labels=ground_truth_labels)

    # Sizes as the side of the object over the side of its image, the best ground truth of a detection without ground
    # truth of its class in its image having -1
    image_areas = torch.tensor(data=[float(ground_truth["image_area"]) for ground_truth in ground_truths],
                               dtype=torch.float64)
    detection_areas, ground_truth_areas = measure_object_areas(detections=detections, ground_truths=ground_truths,
                                                               overlap_type=overlap_type)
    ground_truth_side_shares = compute_side_shares(areas=ground_truth_areas,
                                                   image_areas=image_areas[ground_truth_image_indices])
    best_ground_truth_side_shares = torch.full_like(input=best_overlaps, fill_value=-1.0)
    best_ground_truth_side_shares[has_best_ground_truth] = ground_truth_side_shares[
        best_ground_truth_indices[has_best_ground_truth]]
    detection_values = {
        "scores": torch.cat(tensors=[detection["scores"] for detection in detections]).to(dtype=torch.float64),
        "image_indices": detection_image_indices, "best_intersection_over_union": best_overlaps,
        "best_ground_truth_indices": torch.where(has_best_ground_truth, ground_truth_class_ranks[
            best_ground_truth_indices.clamp(min=0)], torch.full_like(input=best_ground_truth_indices, fill_value=-1)),
        "detection_side_shares": compute_side_shares(areas=detection_areas,
                                                     image_areas=image_areas[detection_image_indices]),
        "best_ground_truth_side_shares": best_ground_truth_side_shares}

    # Detections grouped by class, by decreasing score within a class (a stable sort by score then by class, which
    # keeps the order of the images on equal scores), the classes out of the foreground ones left out
    score_order = torch.argsort(input=detection_values["scores"], descending=True, stable=True)
    order = score_order[torch.argsort(input=detection_labels[score_order], stable=True)]
    order = order[(detection_labels[order] >= 1) & (detection_labels[order] < number_classes)]
    class_counts = torch.bincount(input=detection_labels[order], minlength=number_classes)
    class_columns = {column_name: values[order].split(split_size=class_counts[1:].tolist())
                     for column_name, values in detection_values.items()}

    # Ground truths grouped by class, in the order of the images
    ground_truth_order = torch.argsort(input=ground_truth_labels, stable=True)
    ground_truth_order = ground_truth_order[(ground_truth_labels[ground_truth_order] >= 1) &
                                            (ground_truth_labels[ground_truth_order] < number_classes)]
    ground_truth_counts = torch.bincount(input=ground_truth_labels[ground_truth_order], minlength=number_classes)
    class_ground_truth_side_shares = ground_truth_side_shares[ground_truth_order].split(
        split_size=ground_truth_counts[1:].tolist())

    # Ignored objects of the images holding some, keyed by the position of the detections in the score order of their
    # class
    ignored_candidates = {class_label: {} for class_label in range(1, number_classes)}
    ignored_crowds = {class_label: {} for class_label in range(1, number_classes)}
    images_with_ignored_objects = [image_index for image_index, ground_truth in enumerate(ground_truths)
                                   if "ignored_labels" in ground_truth and len(ground_truth["ignored_labels"]) > 0]
    if images_with_ignored_objects:
        class_positions = torch.full(size=(len(detection_labels),), fill_value=-1, dtype=torch.int64)
        class_starts = torch.cumsum(input=class_counts, dim=0) - class_counts
        class_positions[order] = torch.arange(end=len(order)) - class_starts[detection_labels[order]]
        image_starts = torch.searchsorted(sorted_sequence=detection_image_indices,
                                          input=torch.arange(end=len(detections) + 1)).tolist()
        for image_index in images_with_ignored_objects:
            gather_ignored_candidates(detection=detections[image_index], ground_truth=ground_truths[image_index],
                                      image_index=image_index,
                                      class_positions=class_positions[image_starts[image_index]:
                                                                      image_starts[image_index + 1]],
                                      ignored_candidates=ignored_candidates, ignored_crowds=ignored_crowds)

    return {class_label: {**{column_name: class_values[class_label - 1]
                             for column_name, class_values in class_columns.items()},
                          "ignored_candidates": ignored_candidates[class_label],
                          "ignored_crowds": ignored_crowds[class_label],
                          "ground_truth_side_shares": class_ground_truth_side_shares[class_label - 1],
                          "number_ground_truth": int(ground_truth_counts[class_label])}
            for class_label in range(1, number_classes)}


def match_class_detections(class_detections: Dict[int, Dict[str, Any]],
                           intersection_over_union_threshold: float) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    Marks the detections of every class as true positives, false positives or ignored detections at one intersection
    over union threshold, once for all the objects, the object sizes and the score thresholds,
    since the matching depends on the threshold only.

    Args:
        class_detections (Dict[int, Dict[str, Any]]): For every class index, its gathered detections, from
            gather_class_detections.
        intersection_over_union_threshold (float): The minimum overlap for a detection to find its object.

    Returns:
        Dict[int, Dict[str, torch.Tensor]]: The [D] boolean 'true_positives' and 'ignored' flags of the detections of
            every class, in decreasing score order, the detections of neither being the false positives.
    """
    class_matches = {}
    for class_label, gathered in class_detections.items():
        true_positive_flags, ignored_flags = match_detections_to_ground_truth(
            detection_image_indices=gathered["image_indices"],
            best_intersection_over_union=gathered["best_intersection_over_union"],
            best_ground_truth_indices=gathered["best_ground_truth_indices"],
            ignored_candidates=gathered["ignored_candidates"], ignored_crowds=gathered["ignored_crowds"],
            intersection_over_union_threshold=intersection_over_union_threshold)
        class_matches[class_label] = {"true_positives": true_positive_flags, "ignored": ignored_flags}
    return class_matches


def select_object_size_detections(gathered: Dict[str, Any], true_positive_flags: torch.Tensor,
                                  ignored_flags: torch.Tensor, intersection_over_union_threshold: float,
                                  object_size: str) -> Tuple[torch.Tensor, int]:
    """
    Keeps the detections of a class that count for the average precision of one object size, with the size rule of
    COCO on the PASCAL VOC matching: the ground truths of the other sizes are ignored, and so are the detections
    matched to them (their best ground truth overlapping them by at least the threshold) and the unmatched detections
    whose own size is another one. A detection whose best ground truth of the size was already taken stays a false
    positive, as without sizes. The detections ignored on an ignored object count in no size.

    Args:
        gathered (Dict[str, Any]): The gathered detections of the class, from gather_class_detections.
        true_positive_flags (torch.Tensor): The [D] true positive flags of the detections at the threshold.
        ignored_flags (torch.Tensor): The [D] ignored flags of the detections at the threshold.
        intersection_over_union_threshold (float): The minimum overlap for a detection to find its object.
        object_size (str): One of OBJECT_SIZE_SIDE_SHARES, e.g. "1_16_to_1_8".

    Returns:
        Tuple[torch.Tensor, int]: The true positive flags of the kept detections, in decreasing score order, and the
            number of ground truths of the class of that size.
    """
    # A detection reaching the threshold with its best ground truth counts when that ground truth is of the size, any
    # other one when its own size is that size, an ignored one never
    matched = gathered["best_intersection_over_union"] >= intersection_over_union_threshold
    kept_detections = torch.where(matched, is_in_object_size(side_shares=gathered["best_ground_truth_side_shares"],
                                                             object_size=object_size),
                                  is_in_object_size(side_shares=gathered["detection_side_shares"],
                                                    object_size=object_size))
    kept_detections = kept_detections & ~ignored_flags
    number_ground_truth = int(is_in_object_size(side_shares=gathered["ground_truth_side_shares"],
                                                object_size=object_size).sum())
    return true_positive_flags[kept_detections], number_ground_truth


def compute_mean_average_precision(class_detections: Dict[int, Dict[str, Any]],
                                   class_matches: Dict[int, Dict[str, torch.Tensor]],
                                   intersection_over_union_threshold: float,
                                   object_size: Optional[str] = None) -> Dict[str, Any]:
    """
    Computes the average precision of every class at one intersection over union threshold and their mean, the mAP,
    for all the objects or for the objects of one size, with the recall of all the detections of every class and their
    mean, the mAR (the objects found by any detection kept for the evaluation, whatever its score). Classes without any
    ground truth box (of the size) are left out of the means, since their recall is undefined. The detections ignored
    on an ignored object are left out of the curves.

    Args:
        class_detections (Dict[int, Dict[str, Any]]): For every class index, its gathered detections, from
            gather_class_detections.
        class_matches (Dict[int, Dict[str, torch.Tensor]]): The true positive and ignored flags of the detections of
            every class at the threshold, from match_class_detections.
        intersection_over_union_threshold (float): The minimum overlap for a detection to find its object.
        object_size (Optional[str]): One of OBJECT_SIZE_SIDE_SHARES for the objects of one size, None for all of them.
            Defaults to None.

    Returns:
        Dict[str, Any]: The 'mean_average_precision' and 'mean_recall' (0 when no class has ground truth), the
            'class_average_precisions' and 'class_recalls' of every class with ground truth, with the
            'class_ground_truths' counted.
    """
    class_average_precisions, class_recalls, class_ground_truths = {}, {}, {}
    for class_label, gathered in class_detections.items():
        # Detections and ground truths of the class, of one size or all of them, without the ignored detections
        true_positive_flags, ignored_flags = class_matches[class_label]["true_positives"], \
            class_matches[class_label]["ignored"]
        number_ground_truth = gathered["number_ground_truth"]
        if object_size is not None:
            true_positive_flags, number_ground_truth = select_object_size_detections(
                gathered=gathered, true_positive_flags=true_positive_flags, ignored_flags=ignored_flags,
                intersection_over_union_threshold=intersection_over_union_threshold, object_size=object_size)
        else:
            true_positive_flags = true_positive_flags[~ignored_flags]
        class_ground_truths[class_label] = number_ground_truth
        if number_ground_truth == 0:
            continue

        # Precision-recall curve of the class, summarised by the area under it, and the recall of all its detections
        precisions, recalls = compute_precision_recall(true_positive_flags=true_positive_flags,
                                                       number_ground_truth=number_ground_truth)
        class_average_precisions[class_label] = compute_average_precision(precisions=precisions, recalls=recalls)
        class_recalls[class_label] = float(true_positive_flags.sum()) / number_ground_truth

    mean_average_precision = (sum(class_average_precisions.values()) / len(class_average_precisions)
                              if class_average_precisions else 0.0)
    mean_recall = sum(class_recalls.values()) / len(class_recalls) if class_recalls else 0.0
    return {"mean_average_precision": mean_average_precision, "class_average_precisions": class_average_precisions,
            "mean_recall": mean_recall, "class_recalls": class_recalls, "class_ground_truths": class_ground_truths}


def find_class_score_thresholds(class_detections: Dict[int, Dict[str, Any]],
                                class_matches: Dict[int, Dict[str, torch.Tensor]],
                                target_precision: float) -> Dict[int, Optional[Tuple[float, float]]]:
    """
    Finds, for every class, the detection score from which its detections reach a target precision, saved by the
    detection trainers in class_thresholds.json so that a deployment can keep the detections class by class instead of
    with the single 'Detector.inference.score_threshold'. A detection of the class is right when it finds an object of
    the class at an intersection over union of 0.5, the matching of the AP@0.5 (the most confident detection takes the
    object), and the recall counts every object of the class, including those found by no detection. Only the
    detections kept for the evaluation ('evaluation.score_threshold') can give a threshold, the detections ignored on
    an ignored object being left out.

    Args:
        class_detections (Dict[int, Dict[str, Any]]): For every class index, its gathered detections, from
            gather_class_detections.
        class_matches (Dict[int, Dict[str, torch.Tensor]]): The true positive and ignored flags of the detections of
            every class at an intersection over union of 0.5, from match_class_detections.
        target_precision (float): The precision the threshold must reach, e.g. 0.99.

    Returns:
        Dict[int, Optional[Tuple[float, float]]]: For every class index, its threshold and the recall it keeps, or None
            if no threshold reaches the target precision (or the class has no ground truth or no detection).
    """
    class_thresholds = {}
    for class_label, gathered in class_detections.items():
        counted_detections = ~class_matches[class_label]["ignored"]
        class_thresholds[class_label] = find_score_threshold(
            scores=gathered["scores"][counted_detections],
            positives=class_matches[class_label]["true_positives"][counted_detections],
            number_positives=gathered["number_ground_truth"], target_precision=target_precision)
    return class_thresholds


def summarise_thresholds(threshold_results: Dict[float, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Summarises the average precisions and the recalls of all the detections at the ten intersection over union
    thresholds, for all the objects or for the objects of one size: the mAP and the mAR at 0.5, at 0.75, at 0.95 and
    their mean over the ten thresholds of COCO (with the PASCAL VOC matching), and the same four values for every class
    with ground truth (the same classes have ground truth at every threshold).

    Args:
        threshold_results (Dict[float, Dict[str, Any]]): The results of compute_mean_average_precision at every
            threshold of INTERSECTION_OVER_UNION_THRESHOLDS.

    Returns:
        Dict[str, Any]: The 'mAP@0.5', 'mAP@0.75', 'mAP@0.95', 'mAP@[0.5:0.95]', 'class_AP@0.5', 'class_AP@0.75',
            'class_AP@0.95', 'class_AP@[0.5:0.95]', the same eight recalls ('mAR@0.5' to 'class_AR@[0.5:0.95]') and
            the 'class_ground_truths' of every class.
    """
    summary = {}
    for mean_key, class_key, metric_name in SUMMARISED_METRICS:
        # Mean over the classes at 0.5, 0.75, 0.95 and averaged over the thresholds, then the same values of every class
        class_labels = list(threshold_results[0.5][class_key])
        summary.update({
            f"m{metric_name}@0.5": threshold_results[0.5][mean_key],
            f"m{metric_name}@0.75": threshold_results[0.75][mean_key],
            f"m{metric_name}@0.95": threshold_results[0.95][mean_key],
            f"m{metric_name}@[0.5:0.95]": sum(result[mean_key] for result in threshold_results.values())
            / len(threshold_results),
            f"class_{metric_name}@0.5": threshold_results[0.5][class_key],
            f"class_{metric_name}@0.75": threshold_results[0.75][class_key],
            f"class_{metric_name}@0.95": threshold_results[0.95][class_key],
            f"class_{metric_name}@[0.5:0.95]": {class_label: sum(
                result[class_key][class_label] for result in threshold_results.values()) / len(threshold_results)
                for class_label in class_labels}})
    summary["class_ground_truths"] = threshold_results[0.5]["class_ground_truths"]
    return summary


def evaluate_detections(detections: List[Dict[str, torch.Tensor]], ground_truths: List[Dict[str, torch.Tensor]],
                        number_classes: int, overlap_type: str = "boxes",
                        target_precision: Optional[float] = None) -> Dict[str, Dict[Any, Any]]:
    """
    Evaluates the detections of a whole test split, as reported by the Trainer at every evaluated checkpoint: with
    the area under the precision-recall curves, the mAP at an intersection over union of 0.5 (PASCAL VOC), at 0.75, at
    0.95, and averaged over the thresholds 0.5 to 0.95 (those of COCO, every threshold matched with the PASCAL VOC rule of
    match_detections_to_ground_truth), plus the average precision of every class at the same thresholds and the
    number of ground truth boxes of every class, for the per-class report, and the same values for the objects of
    every size relative to the image (object_sizes.py, see select_object_size_detections), each with the recall of
    all the detections at the same thresholds, the mean average recall. The detections are
    compared with the ground truths by their boxes, by their masks for the mask AP of the instance segmentation, or by
    the object keypoint similarity of their keypoints for the keypoint detection, in place of the intersection over
    union. With a precision, the score threshold of every class reaching it is added (find_class_score_thresholds),
    from the same gathered detections. The detections found on the objects the evaluation ignores (the keypoint
    objects without labelled keypoint) are left out of every curve, size and threshold, as in pycocotools.

    Args:
        detections (List[Dict[str, torch.Tensor]]): For every image, its detection 'boxes' [N, 4], 'scores' [N] and
            'labels' [N], without padding, for the masks the 'mask_overlaps' [N, M] with the ground truths and the
            'mask_areas' [N], and for the keypoints the 'keypoint_overlaps' [N, M] with the ground truths and the
            'ignored_overlaps' [N, U] with the ignored objects.
        ground_truths (List[Dict[str, torch.Tensor]]): For every image, its ground truth 'boxes' [M, 4] and
            'labels' [M], in the same coordinates as the detections, the 'image_area' of the image in these
            coordinates, which measures the object sizes, for the masks the 'mask_areas' [M], and for the keypoints
            the 'ignored_labels' [U] and 'ignored_crowds' [U] of the ignored objects.
        number_classes (int): The number of classes, background (index 0) included.
        overlap_type (str): "boxes", "masks" or "keypoints". Defaults to "boxes".
        target_precision (Optional[float]): The precision of the score threshold of every class, None to skip the
            thresholds. Defaults to None.

    Returns:
        Dict[str, Dict[Any, Any]]: Under AVERAGE_PRECISION_METHOD ('area'), the 'mAP@0.5', 'mAP@0.75', 'mAP@0.95' and
            'mAP@[0.5:0.95]', the average precision of every class with ground truth at 0.5, at 0.75, at 0.95 and averaged over 0.5 to 0.95
            ('class_AP@0.5', 'class_AP@0.75', 'class_AP@0.95', 'class_AP@[0.5:0.95]'), the same values for the recall
            ('mAR@0.5' to 'class_AR@[0.5:0.95]'), the 'class_ground_truths' boxes of every foreground class, and the
            same values for every object size under 'sizes' (their mAPs and mARs None when no object has the size);
            with a target precision, the 'class_score_thresholds' of every foreground class.
    """
    # Gather the detections and best matches of every foreground class once, for all thresholds and sizes
    class_detections = gather_class_detections(detections=detections, ground_truths=ground_truths,
                                               number_classes=number_classes, overlap_type=overlap_type)

    # Match the detections once per threshold, for all the objects, every size and the score thresholds
    threshold_matches = {threshold: match_class_detections(class_detections=class_detections,
                                                           intersection_over_union_threshold=threshold)
                         for threshold in INTERSECTION_OVER_UNION_THRESHOLDS}

    # All the objects, then the objects of every size, a size without object giving no mAP and no mAR
    method_results = summarise_thresholds(threshold_results={threshold: compute_mean_average_precision(
        class_detections=class_detections, class_matches=threshold_matches[threshold],
        intersection_over_union_threshold=threshold) for threshold in INTERSECTION_OVER_UNION_THRESHOLDS})
    method_results["sizes"] = {}
    for object_size in OBJECT_SIZE_SIDE_SHARES:
        size_results = summarise_thresholds(threshold_results={threshold: compute_mean_average_precision(
            class_detections=class_detections, class_matches=threshold_matches[threshold],
            intersection_over_union_threshold=threshold, object_size=object_size)
            for threshold in INTERSECTION_OVER_UNION_THRESHOLDS})
        if not size_results["class_AP@0.5"]:
            size_results.update({f"m{metric_name}@{threshold_name}": None for _, _, metric_name in
                                 SUMMARISED_METRICS for threshold_name in ["0.5", "0.75", "0.95", "[0.5:0.95]"]})
        method_results["sizes"][object_size] = size_results
    results = {AVERAGE_PRECISION_METHOD: method_results}

    # Score threshold of every class reaching the target precision, for the deployment
    if target_precision is not None:
        results["class_score_thresholds"] = find_class_score_thresholds(
            class_detections=class_detections, class_matches=threshold_matches[
                CLASS_THRESHOLD_INTERSECTION_OVER_UNION], target_precision=target_precision)
    return results
