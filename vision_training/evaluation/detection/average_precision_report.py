"""
Tables and per-class rows of the evaluation reports of the object detection, instance segmentation and keypoint
detection tasks: the mean average precisions and the mean average recalls of all the objects and of the five object
sizes relative to the image (object_sizes.py), always shown, and the average precisions of every class (at an
intersection over union of 0.5, 0.75, 0.95 and 0.5 to 0.95, with its ground truth boxes, those of every object size,
the recall of all its detections at 0.5 and 0.75 with its exact confidence interval, and the score threshold reaching
the target precision with the recall it keeps), as the rows of class_metrics.csv and as the per-class table and
per-class recall table of the report. Every average precision is the area under the precision-recall curve
(mean_average_precision.py). The tables write the average precisions, recalls and interval bounds as percentages
("94.03 %") and the target precision as "99 %", the object counts and score thresholds keeping their values, and
class_metrics.csv and the scalars stay between 0 and 1. summarise_average_precisions evaluates the detections of the
test split and gathers all of them with their TensorBoard scalars. The instance segmentation reports the box and the
mask average precisions and recalls with the same builders, told apart by a title prefix and a column prefix, and the
keypoint detection its average precisions on the object keypoint similarity. Used by the detection, instance
segmentation and keypoint trainers.
"""

import numpy as np
import torch

from typing import Any, Dict, List, Optional, Tuple

from vision_training.core.contracts import EvaluationTable
from vision_training.evaluation.classification.class_metrics_report import write_target_precision
from vision_training.evaluation.detection.mean_average_precision import AVERAGE_PRECISION_METHOD, evaluate_detections
from vision_training.evaluation.detection.object_sizes import (ALL_OBJECTS_GROUP, ALL_OBJECTS_NAME, OBJECT_SIZE_NAMES,
                                                              SIZE_TABLE_COLUMN_SPACING, build_object_size_cells,
                                                              build_object_size_columns, describe_object_size_side)
from vision_training.evaluation.recall_intervals import (CLOPPER_PEARSON_DESCRIPTION, RECALL_TABLE_TITLE,
                                                         build_recall_interval_table,
                                                         compute_clopper_pearson_intervals)

# Name of the per-class table of the report and of its sort column, the worst classes being shown first
CLASS_TABLE_TITLE = "Per Class Average Precision"
CLASS_TABLE_SORT_COLUMN = "AP@0.5"

# Recalls of every class written to class_metrics.csv with their exact interval over its ground truths: the column of
# the recall of all the detections at an overlap, the per-class result it is read from, and its name in the table
CLASS_RECALL_COLUMNS = [("recall_50", "class_AR@0.5", "Recall\n@0.5"), ("recall_75", "class_AR@0.75", "Recall\n@0.75")]


def add_title_prefix(title: str, title_prefix: str, selection: Optional[str] = None) -> str:
    """
    Puts the prefix of the evaluated outputs ("Box", "Mask") before a table title, so that the box and mask tables of
    the instance segmentation report are told apart while the object detection titles stay unchanged, and the
    detections the table is computed from in brackets after it (describe_detection_selection), so that the reader of
    an object detection or instance segmentation report knows which score they start from.

    Args:
        title (str): The title of the table.
        title_prefix (str): The prefix, empty for none.
        selection (Optional[str]): The detections of the table, written in brackets after the title, None for none
            (the keypoint detection). Defaults to None.

    Returns:
        str: The prefixed title, with its selection.
    """
    prefixed_title = f"{title_prefix} {title}" if title_prefix else title
    return prefixed_title if selection is None else f"{prefixed_title} [{selection}]"


def describe_detection_selection(score_threshold: float, maximum_detections: int) -> str:
    """
    Describes the detections the average precision and recall tables of the object detection and instance
    segmentation reports are computed from, written in brackets after their titles: those of at least the score of
    the evaluation ('evaluation.score_threshold', lower than the deployed 'Detector.inference.score_threshold'), at
    most 'Detector.inference.maximum_detections' per image.

    Args:
        score_threshold (float): The lowest score of the evaluated detections.
        maximum_detections (int): The most detections kept per image.

    Returns:
        str: The description, e.g. "Score ≥ 0.05, At Most 100 Detections Per Image".
    """
    return f"Score ≥ {score_threshold:g}, At Most {maximum_detections} Detections Per Image"


def build_size_group_table(results: Dict[str, Dict[Any, Any]], metric_names: List[str], title: str, legend: str,
                           image_side: Optional[float], size_report: bool = True) -> EvaluationTable:
    """
    Builds a table of the mean average precisions or recalls of an evaluated checkpoint for all the objects then for
    every object size, an empty line apart, shown whatever the per-class report: every row describes its objects (size
    name, sides in pixels at a network input and as a share of the image side) with their count and their metrics at
    an intersection over union of 0.5, 0.75, 0.95 and averaged over 0.5 to 0.95, written as percentages, a size without
    object having none. Without the size report ('evaluation.size_report'), the table keeps the row of all the objects
    only, without the columns of the sides.

    Args:
        results (Dict[str, Dict[Any, Any]]): The results of evaluate_detections.
        metric_names (List[str]): The metrics of the columns, the mAP or the mAR at the four thresholds.
        title (str): The title of the table, with its prefix.
        legend (str): The legend of the table.
        image_side (Optional[float]): The side of the network input in pixels, which adds the sides of every size in
            pixels, None for the evaluation at the original resolution, whose images have their own sizes.
        size_report (bool): Whether the rows of the object sizes and the columns of their sides are shown. Defaults
            to True.

    Returns:
        EvaluationTable: The table, all the objects in its first row and, with the size report, the five sizes after
            a section break.
    """
    method_results = results[AVERAGE_PRECISION_METHOD]
    group_results = [(ALL_OBJECTS_GROUP, method_results)]
    if size_report:
        group_results += [(object_size, method_results["sizes"][object_size]) for object_size in OBJECT_SIZE_NAMES]

    # The objects of every group described by their size and sides, or by their name alone without the size report
    description_columns = build_object_size_columns(image_side=image_side) if size_report else ["Objects"]
    rows = [(build_object_size_cells(object_size=group, image_side=image_side) if size_report else
             [ALL_OBJECTS_NAME]) + [sum(group_result["class_ground_truths"].values())] +
            [group_result[metric_name] for metric_name in metric_names] for group, group_result in group_results]

    # The metrics written as percentages, the objects of every group as a count
    columns = description_columns + ["Count"] + metric_names
    # The metrics coloured from red to green, and the row of all the objects highlighted, read first
    return {"title": title, "columns": columns, "rows": rows, "sort_column": None, "per_class": False,
            "percent_columns": list(metric_names), "graded_columns": list(metric_names), "legend": legend,
            "section_breaks": [1] if size_report else [], "highlighted_rows": [0],
            "column_spacing": SIZE_TABLE_COLUMN_SPACING}


def build_mean_average_precision_table(results: Dict[str, Dict[Any, Any]], title_prefix: str = "",
                                       legend: Optional[str] = None, area_name: str = "box",
                                       resolution_name: str = "network input", image_side: Optional[float] = None,
                                       selection: Optional[str] = None, size_report: bool = True) -> EvaluationTable:
    """
    Builds the table of the mean average precisions of an evaluated checkpoint, shown whatever the per-class report:
    the mAP of all the objects, whose mAP@0.5 compares the checkpoints, then that of every object size, telling whether
    the detector misses the objects of one size, at an intersection over union of 0.5 (PASCAL VOC), 0.75, 0.95 and
    averaged over 0.5 to 0.95 (the thresholds of COCO, with the PASCAL VOC matching of mean_average_precision.py).

    Args:
        results (Dict[str, Dict[Any, Any]]): The results of evaluate_detections.
        title_prefix (str): The prefix of the title ("Box", "Mask"), empty for the object detection. Defaults to "".
        legend (Optional[str]): A first legend line naming the outputs of the table (the masks or boxes of the
            instance segmentation), None for none (the object detection). Defaults to None.
        area_name (str): The area measuring the objects, "box", or "mask" for the mask average precisions. Defaults
            to "box".
        resolution_name (str): The resolution of the pixels measuring the objects, "network input", or "original
            image" for the instance segmentation evaluated at the original resolution. Defaults to "network input".
        image_side (Optional[float]): The side of the network input in pixels, which adds the sides of every size in
            pixels, None for the evaluation at the original resolution. Defaults to None.
        selection (Optional[str]): The evaluated detections, in brackets after the title, None for none. Defaults to
            None.
        size_report (bool): Whether the rows of the object sizes, the columns of their sides and their legend lines
            are shown. Defaults to True.

    Returns:
        EvaluationTable: The table of the mean average precisions.
    """
    # One short sentence per legend line, so that the legend reads line by line under the table, the lines of the
    # sizes only with their rows
    legend_lines = [] if legend is None else [legend]
    if size_report:
        legend_lines += [describe_object_size_side(area_name=area_name, resolution_name=resolution_name,
                                                   image_side=image_side),
                         "A size row ignores the other sizes and the detections finding them.",
                         "— : no object of the size."]
    return build_size_group_table(
        results=results, metric_names=["mAP@0.5", "mAP@0.75", "mAP@0.95", "mAP@[0.5:0.95]"],
        title=add_title_prefix(title="Mean Average Precision", title_prefix=title_prefix, selection=selection),
        image_side=image_side, legend="\n".join(legend_lines), size_report=size_report)


def build_average_recall_table(results: Dict[str, Dict[Any, Any]], title_prefix: str = "", area_name: str = "box",
                               resolution_name: str = "network input", image_side: Optional[float] = None,
                               selection: Optional[str] = None, size_report: bool = True) -> EvaluationTable:
    """
    Builds the table of the mean average recalls of an evaluated checkpoint, shown whatever the per-class report,
    telling how many objects the detector finds at all, with every detection kept for the evaluation: the recall of
    all the detections of all the objects then of every object size at an intersection over union of 0.5, 0.75, 0.95 and
    averaged over 0.5 to 0.95, averaged over the classes.

    Args:
        results (Dict[str, Dict[Any, Any]]): The results of evaluate_detections.
        title_prefix (str): The prefix of the title ("Box", "Mask"), empty for the object detection. Defaults to "".
        area_name (str): The area measuring the objects, "box", or "mask" for the mask recalls. Defaults to "box".
        resolution_name (str): The resolution of the pixels measuring the objects, "network input", or "original
            image" for the instance segmentation evaluated at the original resolution. Defaults to "network input".
        image_side (Optional[float]): The side of the network input in pixels, which adds the sides of every size in
            pixels, None for the evaluation at the original resolution. Defaults to None.
        selection (Optional[str]): The evaluated detections, in brackets after the title, None for none. Defaults to
            None.
        size_report (bool): Whether the rows of the object sizes, the columns of their sides and their legend lines
            are shown. Defaults to True.

    Returns:
        EvaluationTable: The table of the mean average recalls.
    """
    # The lines describing the sizes only with their rows
    legend_lines = ["Objects found by any detection kept for the evaluation, averaged over the classes."]
    if size_report:
        legend_lines += [describe_object_size_side(area_name=area_name, resolution_name=resolution_name,
                                                   image_side=image_side), "— : no object of the size."]
    return build_size_group_table(
        results=results, metric_names=["mAR@0.5", "mAR@0.75", "mAR@0.95", "mAR@[0.5:0.95]"],
        title=add_title_prefix(title="Mean Average Recall", title_prefix=title_prefix, selection=selection),
        image_side=image_side, legend="\n".join(legend_lines), size_report=size_report)


def build_class_average_precision_rows(results: Dict[str, Dict[Any, Any]], class_names: Dict[int, str],
                                       column_prefix: str = "") -> List[Dict[str, Any]]:
    """
    Gathers the average precisions of every foreground class of an evaluated checkpoint, in class index order, for the per-class metrics file and the per-class table: its ground truth boxes and its average
    precision at 0.5, 0.75, 0.95 and averaged over 0.5 to 0.95 (None for a class without ground truth, which has no
    recall), its average precision at 0.5 and averaged over 0.5 to 0.95 for the objects of every size (None without
    object of the size), the recall of all its detections at an overlap of 0.5 and 0.75 with the bounds of its exact
    (Clopper-Pearson) interval over its ground truths (None without ground truth), then, for results evaluated with a
    target precision, the score threshold reaching it and the recall it keeps (None when no threshold reaches it). The
    threshold columns are not prefixed: the instance segmentation computes them on the masks only.

    Args:
        results (Dict[str, Dict[Any, Any]]): The results of evaluate_detections, with the 'class_score_thresholds'
            when they were evaluated with a target precision.
        class_names (Dict[int, str]): The name of every class index.
        column_prefix (str): The prefix of the average precision and recall columns ("mask_" for the mask average
            precisions and recalls), empty for the object detection. Defaults to "".

    Returns:
        List[Dict[str, Any]]: One row per foreground class, keyed by the columns of class_metrics.csv: 'class_index',
            'class', 'ground_truths', the prefixed 'average_precision_50', 'average_precision_75',
            'average_precision_95' and 'average_precision_50_95', the prefixed 'average_precision_50_<size>' and
            'average_precision_50_95_<size>' of every object size, the prefixed 'recall_50', 'recall_50_lower',
            'recall_50_upper', 'recall_75', 'recall_75_lower' and 'recall_75_upper', and with the thresholds
            'threshold_at_target_precision' and 'recall_at_target_precision'.
    """
    area_results = results[AVERAGE_PRECISION_METHOD]
    class_rows = []
    for class_index in sorted(area_results["class_ground_truths"]):
        class_rows.append({"class_index": class_index, "class": class_names[class_index],
                           "ground_truths": area_results["class_ground_truths"][class_index]})

        # Average precisions of the class, undefined without ground truth, then those of every object size, undefined
        # without object of the size
        column_sources = [("average_precision_50", "class_AP@0.5", area_results),
                          ("average_precision_75", "class_AP@0.75", area_results),
                          ("average_precision_95", "class_AP@0.95", area_results),
                          ("average_precision_50_95", "class_AP@[0.5:0.95]", area_results)]
        for object_size in OBJECT_SIZE_NAMES:
            size_results = area_results["sizes"][object_size]
            column_sources += [(f"average_precision_50_{object_size}", "class_AP@0.5", size_results),
                               (f"average_precision_50_95_{object_size}", "class_AP@[0.5:0.95]", size_results)]
        for column_name, result_key, source_results in column_sources:
            class_average_precisions = source_results[result_key]
            class_rows[-1][f"{column_prefix}{column_name}"] = (class_average_precisions[class_index]
                                                               if class_index in class_average_precisions else None)

        # Recall of all the detections at every overlap of CLASS_RECALL_COLUMNS with its exact interval over the
        # ground truths of the class, the recall being their matched share (so its true positives are recovered by
        # rounding), None without ground truth
        number_ground_truths = area_results["class_ground_truths"][class_index]
        for column_name, result_key, _ in CLASS_RECALL_COLUMNS:
            class_recall = area_results[result_key][class_index] if class_index in area_results[result_key] else None
            recall_lower, recall_upper = None, None
            if class_recall is not None:
                (recall_lower,), (recall_upper,) = compute_clopper_pearson_intervals(
                    true_positives=np.array([round(class_recall * number_ground_truths)]),
                    trials=np.array([number_ground_truths]))
            class_rows[-1].update({f"{column_prefix}{column_name}": class_recall,
                                   f"{column_prefix}{column_name}_lower": recall_lower,
                                   f"{column_prefix}{column_name}_upper": recall_upper})

        # Score threshold of the class reaching the target precision, with the recall it keeps
        if "class_score_thresholds" in results:
            class_threshold: Optional[Tuple[float, float]] = results["class_score_thresholds"][class_index]
            class_rows[-1]["threshold_at_target_precision"] = None if class_threshold is None else class_threshold[0]
            class_rows[-1]["recall_at_target_precision"] = None if class_threshold is None else class_threshold[1]
    return class_rows


def build_class_average_precision_table(class_rows: List[Dict[str, Any]], title_prefix: str = "",
                                        column_prefix: str = "", target_precision: Optional[float] = None,
                                        selection: Optional[str] = None) -> EvaluationTable:
    """
    Builds the per-class table of the report of an evaluated checkpoint, shown with the per-class report and sorted by
    ascending AP@0.5 so that the worst classes come first: the ground truth boxes of every class and its average
    precisions, a class without ground truth being listed last, and with a target precision the
    score threshold reaching it with the recall it keeps. The average precisions and the recall are written as
    percentages and the target precision as "99 %", the ground truths and the score threshold keeping their values.

    Args:
        class_rows (List[Dict[str, Any]]): The average precisions of every class (build_class_average_precision_rows).
        title_prefix (str): The prefix of the title ("Box", "Mask"), empty for the object detection. Defaults to "".
        column_prefix (str): The prefix of the average precision columns of the rows to show. Defaults to "".
        target_precision (Optional[float]): The precision targeted by the thresholds of the rows, None for a table
            without thresholds (the box table of the instance segmentation). Defaults to None.
        selection (Optional[str]): The evaluated detections, in brackets after the title, None for none. Defaults to
            None.

    Returns:
        EvaluationTable: The per-class table.
    """
    columns = ["Class", "Ground\nTruths", CLASS_TABLE_SORT_COLUMN, "AP@0.75", "AP@0.95", "AP@[0.5:0.95]"]
    rows = [[class_row["class"], class_row["ground_truths"], class_row[f"{column_prefix}average_precision_50"],
             class_row[f"{column_prefix}average_precision_75"], class_row[f"{column_prefix}average_precision_95"],
             class_row[f"{column_prefix}average_precision_50_95"]] for class_row in class_rows]
    legend = "Worst AP@0.5 first, ties in class order.\n— : no ground truth box of the class."
    # The average precisions written as percentages, the ground truths as a count
    percent_columns = columns[2:]

    # Threshold of every class reaching the target precision, a score kept as it is, with the recall it keeps, written
    # as a percentage
    if target_precision is not None:
        written_precision = write_target_precision(target_precision=target_precision, in_percent=True)
        columns += [f"Threshold\n@ P{written_precision}", f"Recall\n@ P{written_precision}"]
        percent_columns.append(columns[-1])
        for row, class_row in zip(rows, class_rows, strict=True):
            row += [class_row["threshold_at_target_precision"], class_row["recall_at_target_precision"]]
        legend = (f"Worst AP@0.5 first, ties in class order.\n— : no ground truth box of the class, or the precision "
                  f"{written_precision} is never reached.")
    return {"title": add_title_prefix(title=CLASS_TABLE_TITLE, title_prefix=title_prefix, selection=selection),
            "columns": columns,
            "rows": rows, "sort_column": CLASS_TABLE_SORT_COLUMN, "per_class": True,
            "percent_columns": percent_columns, "graded_columns": list(percent_columns), "legend": legend}


def summarise_average_precisions(detections: List[Dict[str, torch.Tensor]],
                                 ground_truths: List[Dict[str, torch.Tensor]], number_classes: int,
                                 class_names: Dict[int, str], overlap_type: str = "boxes", title_prefix: str = "",
                                 name_prefix: str = "", column_prefix: str = "", legend: Optional[str] = None,
                                 target_precision: Optional[float] = None, resolution_name: str = "network input",
                                 image_side: Optional[float] = None, selection: Optional[str] = None,
                                 size_report: bool = True) -> Dict[str, Any]:
    """
    Computes the average precisions of the test split with one overlap (the boxes, the masks of the instance
    segmentation or the object keypoint similarity of the keypoint detection) and organises them for the report: the
    tables of the mean average precision and of the mean average recall (all the objects then every object size) and
    the per-class table, the rows of class_metrics.csv, the mean average precisions of all the objects and of every
    object size and the mean average recalls of all the objects and of every size as TensorBoard scalars, to follow them over the training,
    and the AP@0.5 of every class for the per-class report. The objects are sized by their mask area for the masks and
    by their box area otherwise, at the resolution of the evaluated objects. With a target precision, the score
    threshold of every class reaching it joins the class rows and the per-class table. The tables write the rates as
    percentages ("94.03 %"), the rows and scalars keeping them between 0 and 1. The object detection uses no
    prefix, the instance segmentation prefixes the titles of both its box and mask tables and the names of its mask
    scalars and columns, and the keypoint detection those of its keypoint similarity tables, scalars and columns.

    Args:
        detections (List[Dict[str, torch.Tensor]]): The detections of every evaluated image (evaluate_detections).
        ground_truths (List[Dict[str, torch.Tensor]]): The ground truths of every evaluated image.
        number_classes (int): The number of classes, background (index 0) included.
        class_names (Dict[int, str]): The name of every class index.
        overlap_type (str): "boxes", "masks" or "keypoints". Defaults to "boxes".
        title_prefix (str): The prefix of the table titles ("Box", "Mask", "OKS"). Defaults to "".
        name_prefix (str): The prefix of the scalar names ("Mask ", "OKS "). Defaults to "".
        column_prefix (str): The prefix of the average precision columns of the class rows ("mask_", "oks_").
            Defaults to "".
        legend (Optional[str]): The first line of the legend of the mean average precision table, None for none (the
            object detection). Defaults to None.
        target_precision (Optional[float]): The precision of the class thresholds, None for no thresholds (the box
            average precisions of the instance segmentation, the keypoint detection). Defaults to None.
        resolution_name (str): The resolution of the pixels measuring the objects, "network input", or "original
            image" for the instance segmentation evaluated at the original resolution. Defaults to "network input".
        image_side (Optional[float]): The side of the network input in pixels, which adds the sides of every object
            size in pixels to the size tables, None for the evaluation at the original resolution. Defaults to None.
        selection (Optional[str]): The evaluated detections (describe_detection_selection), written in brackets after
            the titles of the four tables, None for none (the keypoint detection). Defaults to None.
        size_report (bool): Whether the mean average precision and recall tables show the rows of the object sizes
            ('evaluation.size_report'), the class rows and the scalars keeping them all. Defaults to True.

    Returns:
        Dict[str, Any]: The 'class_rows', the 'tables' ('precisions', 'recalls', 'classes' and the per-class recall
            table 'class_recalls'), the 'scalars', the 'class_scalars' and the 'class_score_thresholds' of every
            foreground class (None without target precision).
    """
    results = evaluate_detections(detections=detections, ground_truths=ground_truths, number_classes=number_classes,
                                  overlap_type=overlap_type, target_precision=target_precision)
    method_results = results[AVERAGE_PRECISION_METHOD]
    class_rows = build_class_average_precision_rows(results=results, class_names=class_names,
                                                    column_prefix=column_prefix)

    # The mean average precisions under the names of the runs evaluated before ('mAP@0.5/area'), and the AP@0.5 of
    # every class for the per-class report
    scalars = {f"{name_prefix}{metric_name}/{AVERAGE_PRECISION_METHOD}": method_results[metric_name]
               for metric_name in ["mAP@0.5", "mAP@0.75", "mAP@0.95", "mAP@[0.5:0.95]"]}
    class_scalars = {f"{name_prefix}AP@0.5/{class_names[class_index]}": average_precision
                     for class_index, average_precision in method_results["class_AP@0.5"].items()}

    # The mean average precisions of every object size, a size without objects having none
    for object_size in OBJECT_SIZE_NAMES:
        for metric_name in ["mAP@0.5", "mAP@[0.5:0.95]"]:
            size_mean_average_precision = method_results["sizes"][object_size][metric_name]
            if size_mean_average_precision is not None:
                scalars[f"{name_prefix}{metric_name} By Size/{object_size}"] = size_mean_average_precision

    # The mean average recalls of all the objects and of every object size
    for group_name, group_results in [(ALL_OBJECTS_GROUP, method_results), *method_results["sizes"].items()]:
        for metric_name in ["mAR@0.5", "mAR@0.75", "mAR@0.95", "mAR@[0.5:0.95]"]:
            if group_results[metric_name] is not None:
                scalars[f"{name_prefix}{metric_name}/{group_name}"] = group_results[metric_name]

    # Objects measured by their mask area, or their box area for the boxes and the keypoints
    area_name = "mask" if overlap_type == "masks" else "box"
    tables = {"precisions": build_mean_average_precision_table(results=results, title_prefix=title_prefix,
                                                               legend=legend, area_name=area_name,
                                                               resolution_name=resolution_name, image_side=image_side,
                                                               selection=selection, size_report=size_report),
              "recalls": build_average_recall_table(results=results, title_prefix=title_prefix, area_name=area_name,
                                                    resolution_name=resolution_name, image_side=image_side,
                                                    selection=selection, size_report=size_report),
              "classes": build_class_average_precision_table(class_rows=class_rows, title_prefix=title_prefix,
                                                             column_prefix=column_prefix,
                                                             target_precision=target_precision, selection=selection),
              "class_recalls": build_recall_interval_table(
                  class_rows=class_rows, support_key="ground_truths", support_column="Ground Truths",
                  recall_columns=[(f"{column_prefix}{column_name}", table_name)
                                  for column_name, _, table_name in CLASS_RECALL_COLUMNS],
                  interval_description=CLOPPER_PEARSON_DESCRIPTION,
                  title=add_title_prefix(title=RECALL_TABLE_TITLE, title_prefix=title_prefix, selection=selection),
                  legend_introduction="Share of the ground truths matched by a detection kept for the evaluation at "
                                      "an overlap of 0.5 or 0.75.", in_percent=True)}
    return {"class_rows": class_rows, "tables": tables, "scalars": scalars, "class_scalars": class_scalars,
            "class_score_thresholds": results["class_score_thresholds"] if target_precision is not None else None}
