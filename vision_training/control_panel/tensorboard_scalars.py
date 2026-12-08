"""
Reading of the TensorBoard scalars of the runs for the control panel: the curves of the run pages and of the
comparisons (Tensorboard/Train, Validation, Test, Test_EMA of a run folder) and the headline test metric of the runs
list. One event accumulator is kept per folder and reloaded at every request, TensorBoard reading only the events
written since the last load, so that a page following a running training gets its new points without reading its
whole history again; the scalars of a long training are kept as a uniform sample of TRAINING_POINTS_PER_CURVE points,
its last point included.
"""

import math
import threading

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from vision_training.evaluation.evaluation_curves import (EVALUATION_SUMMARY_FILE_NAME, ITERATION_COLUMN,
                                                          read_evaluation_summary)

# Points kept per curve by TensorBoard (uniform reservoir sample, the last point always kept), and the accumulators
# kept in memory, the least recently read ones dropped first
TRAINING_POINTS_PER_CURVE = 2000
MAXIMUM_ACCUMULATORS = 24

# Size of the test events read for the runs list at most, a larger one read only on the page of its run
MAXIMUM_LIST_EVENTS_BYTES = 8 * 1024 ** 2

# Folders of the scalars of a run, in the order the pages show them
SCALAR_FOLDER_NAMES = ["Train", "Validation", "Test", "Test_EMA"]

# Headline test metric of every task, the first one found in the test curves of a run (the frame selection naming its
# metric after its decoding, matched by its end)
HEADLINE_METRICS = {"classification": ["Accuracy", "Subset Accuracy"],
                    "sequence_classification": ["Accuracy", "Subset Accuracy"],
                    "sequence_labelling": ["Accuracy", "Subset Accuracy"],
                    "sequence_comparison": ["Accuracy", "Subset Accuracy"],
                    "object_detection": ["mAP@0.5/area"],
                    "instance_segmentation": ["Mask mAP@0.5/area", "mAP@0.5/area"],
                    "keypoint_detection": ["OKS mAP@0.5/area"],
                    "semantic_segmentation": ["Mean IoU"],
                    "frame_selection": ["Selection Accuracy"],
                    "self_supervised": ["k-NN Accuracy", "Effective Rank"]}

# Lock and cache of the accumulators, keyed by folder
ACCUMULATOR_LOCK = threading.Lock()
ACCUMULATORS: "OrderedDict[str, EventAccumulator]" = OrderedDict()


def load_scalar_folder(scalar_folder: Path) -> Optional[EventAccumulator]:
    """
    Gives the accumulator of a scalar folder, created at its first read and reloaded with the events written since,
    None when the folder does not exist (a run before its first evaluation has no Test folder).

    Args:
        scalar_folder (Path): A Tensorboard/<Train|Validation|Test|Test_EMA> folder.

    Returns:
        Optional[EventAccumulator]: The reloaded accumulator.
    """
    if not scalar_folder.is_dir() or not any(scalar_folder.glob("events.out.tfevents.*")):
        return None
    key = str(scalar_folder)
    with ACCUMULATOR_LOCK:
        accumulator = ACCUMULATORS.pop(key, None)
        if accumulator is None:
            accumulator = EventAccumulator(path=key, size_guidance={"scalars": TRAINING_POINTS_PER_CURVE,
                                                                    "images": 0, "histograms": 0, "tensors": 0})
        ACCUMULATORS[key] = accumulator
        while len(ACCUMULATORS) > MAXIMUM_ACCUMULATORS:
            ACCUMULATORS.popitem(last=False)
    accumulator.Reload()
    return accumulator


def read_scalar_tags(run_folder: Path) -> Dict[str, List[str]]:
    """
    Lists the scalar curves of every scalar folder of a run, so that the run page offers them grouped by folder.

    Args:
        run_folder (Path): The run folder.

    Returns:
        Dict[str, List[str]]: The curve names of every scalar folder holding events.
    """
    tags = {}
    for folder_name in SCALAR_FOLDER_NAMES:
        accumulator = load_scalar_folder(scalar_folder=run_folder / "Tensorboard" / folder_name)
        if accumulator is not None:
            tags[folder_name] = accumulator.Tags()["scalars"]
    return tags


def read_scalar_curve(run_folder: Path, folder_name: str, tag: str) -> Dict[str, List[float]]:
    """
    Reads one curve of a run: its iterations, values and wall times (from which the page derives the speed), the
    non-finite values left out since JSON cannot hold them.

    Args:
        run_folder (Path): The run folder.
        folder_name (str): The scalar folder, one of SCALAR_FOLDER_NAMES.
        tag (str): The curve name.

    Returns:
        Dict[str, List[float]]: 'steps', 'values' and 'wall_times', empty when the run has no such curve.
    """
    accumulator = load_scalar_folder(scalar_folder=run_folder / "Tensorboard" / folder_name)
    if accumulator is None or tag not in accumulator.Tags()["scalars"]:
        return {"steps": [], "values": [], "wall_times": []}

    # A curve written again after a restart keeps its last value at every iteration
    events_by_step = {event.step: event for event in accumulator.Scalars(tag=tag) if math.isfinite(event.value)}
    steps = sorted(events_by_step)
    return {"steps": steps, "values": [events_by_step[step].value for step in steps],
            "wall_times": [events_by_step[step].wall_time for step in steps]}


def find_headline_metric(task: str, tags: List[str]) -> Optional[str]:
    """
    Picks the headline test metric of a run among its test curves, the one the trainer marks as best at every
    evaluation.

    Args:
        task (str): The task of the run.
        tags (List[str]): The test curves of the run.

    Returns:
        Optional[str]: The headline curve, None when the run has none of them.
    """
    for candidate in HEADLINE_METRICS.get(task, []):
        if candidate in tags:
            return candidate
        matching_tags = [tag for tag in tags if tag.endswith(candidate) and "/" not in tag]
        if matching_tags:
            return matching_tags[0]
    return None


def read_headline_summary(run_folder: Path, task: str) -> Dict[str, Any]:
    """
    Reads the headline test metric of a run at its last and best evaluations, for the runs list: from the evaluation
    summary the training writes (Evaluation/evaluation_summary.csv, one row per evaluated checkpoint), or else from its
    test curves when their events are small enough to be read for a list (a run evaluated on thousands of classes
    writes tens of megabytes of per-class test curves, read only on its own page).

    Args:
        run_folder (Path): The run folder.
        task (str): The task of the run.

    Returns:
        Dict[str, Any]: 'metric' (None without test curve), 'last_value', 'last_iteration', 'best_value',
            'best_iteration' and 'evaluation_count'.
    """
    summary = {"metric": None, "last_value": None, "last_iteration": None, "best_value": None, "best_iteration": None,
               "evaluation_count": 0}

    # Evaluation summary of the training: the metric column at every evaluated iteration
    steps, values, metric = [], [], None
    summary_path = run_folder / "Evaluation" / EVALUATION_SUMMARY_FILE_NAME
    if summary_path.is_file():
        column_names, rows = read_evaluation_summary(summary_path=summary_path)
        metric = find_headline_metric(task=task, tags=column_names)
        if metric is not None:
            for row in rows:
                try:
                    value, step = float(row[metric]), int(float(row[ITERATION_COLUMN]))
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    steps.append(step)
                    values.append(value)

    # Test curves otherwise, when their events are small
    test_folder = run_folder / "Tensorboard" / "Test"
    if not steps and test_folder.is_dir():
        events_bytes = sum(path.stat().st_size for path in test_folder.glob("events.out.tfevents.*"))
        accumulator = load_scalar_folder(scalar_folder=test_folder) if events_bytes <= MAXIMUM_LIST_EVENTS_BYTES \
            else None
        metric = find_headline_metric(task=task, tags=accumulator.Tags()["scalars"]) if accumulator else None
        if metric is not None:
            curve = read_scalar_curve(run_folder=run_folder, folder_name="Test", tag=metric)
            steps, values = curve["steps"], curve["values"]
    if not steps:
        return summary
    best_index = max(range(len(values)), key=lambda index: values[index])
    return {"metric": metric, "last_value": values[-1], "last_iteration": steps[-1], "best_value": values[best_index],
            "best_iteration": steps[best_index], "evaluation_count": len(steps)}
