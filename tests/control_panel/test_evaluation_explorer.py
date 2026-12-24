"""
Tests of the evaluation explorer of the control panel (vision_training/control_panel/evaluation_explorer.py): on a small
run whose evaluated iteration holds a confusion matrix, a predictions file and class thresholds, the explorer answers
the heatmap and the most frequent confusions, the gallery selects the samples of a confusion cell, an outcome and a
confidence range with the images of the evaluated split, and the threshold curve counts the true positives, false
positives and false negatives of a class as the probabilities give them. On an evaluated detection iteration, the
detection explorer (vision_training/control_panel/detection_explorer.py) matches the detections with the objects of the
split at the chosen score as the average precision at 0.5 does.
"""

import csv
import json
import sys

import pytest

from pathlib import Path
from typing import Any, Callable, Dict, Tuple

from vision_training.control_panel.detection_explorer import route_detections
from vision_training.control_panel.evaluation_explorer import (route_class_threshold_curve, route_explorer,
                                                               route_predictions)
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest

# Context of the panel and query naming the example run and its iteration, given by the fixture
ExampleRun = Tuple[PanelContext, Dict[str, str]]

# Three classes, eight samples: name, true class, probabilities of cat, dog and bird
CLASS_NAMES = ["cat", "dog", "bird"]
SAMPLES = [("image_0.png", "cat", [0.9, 0.05, 0.05]), ("image_1.png", "cat", [0.4, 0.55, 0.05]),
           ("image_2.png", "cat", [0.65, 0.3, 0.05]), ("image_3.png", "dog", [0.1, 0.8, 0.1]),
           ("image_4.png", "dog", [0.7, 0.2, 0.1]), ("image_5.png", "dog", [0.05, 0.9, 0.05]),
           ("image_6.png", "bird", [0.1, 0.1, 0.8]), ("image_7.png", "bird", [0.2, 0.45, 0.35])]


def write_example_run(root: Path) -> Tuple[Path, str]:
    """
    Writes a run folder with one evaluated iteration as a classification trainer leaves it: its configuration naming the
    test split, and in 'Evaluation/Iteration_100' the confusion matrix, the predictions and the class thresholds.

    Args:
        root (Path): The experiments folder.

    Returns:
        Tuple[Path, str]: The run folder and the iteration folder relative to it.
    """
    run_folder = root / "CLS_example"
    iteration_folder = run_folder / "Evaluation" / "Iteration_100"
    iteration_folder.mkdir(parents=True)
    split_folder = root / "data_split"
    (run_folder / "training_configuration.yaml").write_text(
        f"ExperimentConfiguration:\n  task: classification\n  test_data_folder: {split_folder}\n")

    # Predictions: the predicted class is the most probable one
    matrix = [[0] * len(CLASS_NAMES) for _ in CLASS_NAMES]
    with open(file=iteration_folder / "predictions.csv", mode="w", newline="") as predictions_file:
        writer = csv.writer(predictions_file)
        writer.writerow(["sample", "true_class", "predicted_class", "correct"] +
                        [f"probability_{name}" for name in CLASS_NAMES])
        for name, true_class, probabilities in SAMPLES:
            predicted_class = CLASS_NAMES[probabilities.index(max(probabilities))]
            matrix[CLASS_NAMES.index(true_class)][CLASS_NAMES.index(predicted_class)] += 1
            writer.writerow([name, true_class, predicted_class, int(true_class == predicted_class)] + probabilities)
    with open(file=iteration_folder / "confusion_matrix.csv", mode="w", newline="") as table_file:
        writer = csv.writer(table_file)
        writer.writerow(["true \\ predicted"] + CLASS_NAMES)
        for class_name, row in zip(CLASS_NAMES, matrix):
            writer.writerow([class_name] + row)
    (iteration_folder / "class_thresholds.json").write_text(json.dumps(
        {"target_precision": 0.99, "classes": {"cat": {"threshold": 0.85, "recall": 0.33}, "dog": None, "bird": None}}))
    return run_folder, "Evaluation/Iteration_100"


def ask(route: Callable[[PanelRequest], Dict[str, Any]], context: PanelContext,
        query: Dict[str, str]) -> Dict[str, Any]:
    """
    Calls a GET route of the explorer as the server would.

    Args:
        route (Callable[[PanelRequest], Dict[str, Any]]): The route function.
        context (PanelContext): The context of the panel.
        query (Dict[str, str]): The query parameters.

    Returns:
        Dict[str, Any]: The answer of the route.
    """
    return route(request=PanelRequest(path="/api/evaluation", query=query, body={}, context=context))


@pytest.fixture
def example(tmp_path: Path) -> Tuple[PanelContext, Dict[str, str]]:
    """
    Builds the example run and a panel context whose experiments folder holds it.

    Args:
        tmp_path (Path): The experiments folder and the state folder of the panel.

    Returns:
        Tuple[PanelContext, Dict[str, str]]: The context and the query naming the run and the iteration.
    """
    run_folder, folder = write_example_run(root=tmp_path)
    context = PanelContext(repository_root=tmp_path, python_executable=Path(sys.executable),
                           experiments_roots=[tmp_path], readable_roots=[tmp_path], state_folder=tmp_path / "state",
                           host="127.0.0.1", port=0)
    return context, {"run": str(run_folder), "folder": folder}


def test_explorer_answers_the_heatmap_the_confusions_and_the_thresholds(example: ExampleRun) -> None:
    """
    The explorer answers the whole matrix of a few classes with the samples of every true class, the confusions from
    the most frequent, the predictions file and the saved class thresholds.

    Args:
        example (ExampleRun): The context and query of the example run.
    """
    context, query = example
    answer = ask(route=route_explorer, context=context, query=query)
    assert answer["confusion"]["class_names"] == CLASS_NAMES
    assert answer["confusion"]["matrix"] == [[2, 1, 0], [1, 2, 0], [0, 1, 1]]
    assert answer["confusion"]["true_counts"] == [3, 3, 2]
    assert answer["confusion"]["confused_pairs"][0]["count"] == 1
    assert {(pair["true_class"], pair["predicted_class"]) for pair in answer["confusion"]["confused_pairs"]} == {
        ("cat", "dog"), ("dog", "cat"), ("bird", "dog")}
    assert answer["predictions"] == {"count": 8, "class_names": CLASS_NAMES, "multi_label": False, "scores": True,
                                     "images": True}
    assert answer["class_thresholds"] == {"cat": 0.85} and answer["predictions_supported"]


def test_predictions_select_a_cell_an_outcome_and_a_confidence_range(example: ExampleRun) -> None:
    """
    A confusion cell selects its samples with their images in the 'data' folder of the split, the wrong predictions
    are sorted from the most confident, and the confidence range keeps the histogram of the other filters.

    Args:
        example (ExampleRun): The context and query of the example run.
    """
    context, query = example
    cell = ask(route=route_predictions, context=context, query={**query, "true_class": "dog", "predicted_class": "cat"})
    assert cell["matched"] == 1 and cell["rows"][0]["name"] == "image_4.png"
    assert cell["rows"][0]["image"] == str(Path(cell["test_data_folder"]) / "data" / "image_4.png")
    assert cell["rows"][0]["confidence"] == pytest.approx(0.7)
    assert cell["rows"][0]["true_probability"] == pytest.approx(0.2)

    # Wrong predictions, the most confident first, then those of a confidence from 0.5 to 0.6 only
    wrong = ask(route=route_predictions, context=context, query={**query, "outcome": "wrong"})
    assert [row["name"] for row in wrong["rows"]] == ["image_4.png", "image_1.png", "image_7.png"]
    ranged = ask(route=route_predictions, context=context, query={
        **query, "outcome": "wrong", "minimum_confidence": "0.5", "maximum_confidence": "0.6"})
    assert [row["name"] for row in ranged["rows"]] == ["image_1.png"]
    assert sum(bin_counts["wrong"] for bin_counts in ranged["histogram"]) == 3
    assert ranged["histogram"][4]["wrong"] == 1 and ranged["histogram"][7]["wrong"] == 1


def test_threshold_curve_and_score_filter_count_one_class_against_the_rest(example: ExampleRun) -> None:
    """
    At a threshold of 0.6 of the cat score, two cats are found (0.9, 0.65), one is missed (0.4) and one dog is given
    the class (0.7); the gallery selects those same samples.

    Args:
        example (ExampleRun): The context and query of the example run.
    """
    context, query = example
    curve = ask(route=route_class_threshold_curve, context=context, query={**query, "class": "cat"})
    index = curve["thresholds"].index(0.6)
    assert curve["positives"] == 3
    counts = (curve["true_positives"][index], curve["false_positives"][index], curve["false_negatives"][index])
    assert counts == (2, 1, 1)
    assert curve["true_positives"][0] == 3 and curve["false_positives"][0] == 5
    false_positives = ask(route=route_predictions, context=context, query={
        **query, "score_class": "cat", "score_threshold": "0.6", "score_outcome": "false_positives"})
    assert [row["name"] for row in false_positives["rows"]] == ["image_4.png"]
    missed = ask(route=route_predictions, context=context, query={
        **query, "score_class": "cat", "score_threshold": "0.6", "score_outcome": "false_negatives"})
    assert [row["name"] for row in missed["rows"]] == ["image_1.png"]
    with pytest.raises(PanelError, match="Unknown class"):
        ask(route=route_class_threshold_curve, context=context, query={**query, "class": "horse"})


# Detection example: three images of 100 x 100 pixels, their objects as COCO boxes [x, y, width, height] with their
# category and crowd flag, and their detections as [x1, y1, x2, y2] with their class and score
DETECTION_OBJECTS = {1: [([10, 10, 30, 30], 1, 0), ([60, 60, 30, 30], 1, 0), ([0, 50, 40, 50], 1, 1)],
                     2: [([0, 0, 50, 50], 2, 0)], 3: []}
DETECTIONS = {1: [([11, 11, 40, 40], "cat", 0.9), ([70, 0, 95, 20], "cat", 0.8), ([0, 52, 40, 100], "cat", 0.7),
                  ([60, 60, 90, 89], "cat", 0.3)],
              2: [([0, 0, 50, 50], "dog", 0.95)], 3: []}


def write_detection_iteration(run_folder: Path) -> str:
    """
    Writes an evaluated detection iteration as the detection trainer leaves it with 'evaluation.save_predictions'
    (predictions.jsonl) and the 'labels.json' of its test split: in image 1, a cat found at 0.9, a false cat at 0.8,
    a cat on a crowd object at 0.7 and a cat found at 0.3 only; in image 2, a dog found; image 3 empty.

    Args:
        run_folder (Path): The example run, whose configuration names the test split.

    Returns:
        str: The iteration folder relative to the run.
    """
    iteration_folder = run_folder / "Evaluation" / "Iteration_200"
    iteration_folder.mkdir(parents=True)
    split_folder = run_folder.parent / "data_split"
    split_folder.mkdir(exist_ok=True)
    annotations = []
    for image_id, objects in DETECTION_OBJECTS.items():
        for box, category, crowd in objects:
            annotations.append({"id": len(annotations), "image_id": image_id, "category_id": category, "bbox": box,
                                "iscrowd": crowd})
    (split_folder / "labels.json").write_text(json.dumps({
        "images": [{"id": image_id, "file_name": f"parcel/image_{image_id}.jpg", "width": 100, "height": 100}
                   for image_id in DETECTION_OBJECTS],
        "annotations": annotations, "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]}))
    with open(file=iteration_folder / "predictions.jsonl", mode="w") as predictions_file:
        for image_id, detections in DETECTIONS.items():
            predictions_file.write(json.dumps({"image_id": image_id, "file_name": f"parcel/image_{image_id}.jpg",
                                               "width": 100, "height": 100, "detections": [
                                                   {"box": box, "score": score, "class_name": class_name}
                                                   for box, class_name, score in detections]}) + "\n")
    return "Evaluation/Iteration_200"


def test_detections_match_the_objects_at_the_chosen_score(example: ExampleRun) -> None:
    """
    At a score of 0.5, image 1 has one cat missed and one false detection (the one on the crowd object counting as
    neither), image 2 none; at 0.2 the last cat is found; the images of errors come first and a class keeps its images.

    Args:
        example (ExampleRun): The context and query of the example run.
    """
    context, query = example
    query = {**query, "folder": write_detection_iteration(run_folder=Path(query["run"]))}
    assert ask(route=route_explorer, context=context, query=query)["detections"]
    every_image = ask(route=route_detections, context=context, query=query)
    assert every_image["counts"] == {"objects": 3, "found": 2, "missed": 1, "false_detections": 1}
    first = every_image["rows"][0]
    assert first["image"] == str(Path(every_image["test_data_folder"]) / "data" / "parcel" / "image_1.jpg")
    assert [detection["status"] for detection in first["detections"]] == ["found", "false", "crowd"]
    assert [object_entry["status"] for object_entry in first["objects"]] == ["found", "missed", "crowd"]
    assert first["objects"][0]["box"] == [10, 10, 40, 40]

    # Images of errors, a lower score, one class
    errors = ask(route=route_detections, context=context, query={**query, "show": "errors", "sort": "errors"})
    assert [row["file_name"] for row in errors["rows"]] == ["parcel/image_1.jpg"]
    low_score = ask(route=route_detections, context=context, query={**query, "minimum_score": "0.2"})
    assert low_score["counts"] == {"objects": 3, "found": 3, "missed": 0, "false_detections": 1}
    dogs = ask(route=route_detections, context=context, query={**query, "class": "dog", "show": "right"})
    assert [row["file_name"] for row in dogs["rows"]] == ["parcel/image_2.jpg"] and dogs["counts"]["found"] == 1
    with pytest.raises(PanelError, match="Unknown class"):
        ask(route=route_detections, context=context, query={**query, "class": "horse"})
