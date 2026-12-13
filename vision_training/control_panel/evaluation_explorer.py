"""
Evaluation explorer of the control panel: the files an evaluated iteration of a classification-like run leaves in its
folder ('confusion_matrix.csv' or 'confusion_cells.csv', written at every evaluation, and 'predictions.csv', written
with 'evaluation.save_predictions' or evaluate_checkpoint.py --save_predictions) read for the Evaluations tab of the run
page: the confusion matrix drawn as a clickable heatmap, the predictions filtered by outcome, class and confidence and
shown with their images (found in the 'data' folder of the evaluated split), and the precision, recall and F1 of one
class at every threshold of its score. The predictions of a file are parsed once and kept in memory while the file is
unchanged, the few last files only.
"""

import csv
import json
import re
import threading

import numpy as np
import yaml

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vision_training.configuration_processing.environment_paths import expand_configuration_paths
from vision_training.control_panel.panel_server import PanelError, PanelRequest
from vision_training.control_panel.run_details import check_run_subfolder
from vision_training.control_panel.run_discovery import RUN_CONFIGURATION_FILE_NAME, check_run_folder

# Files of an evaluated iteration read by the explorer
DENSE_CONFUSION_FILE_NAME = "confusion_matrix.csv"
SPARSE_CONFUSION_FILE_NAME = "confusion_cells.csv"
PREDICTIONS_FILE_NAME = "predictions.csv"
CLASS_THRESHOLDS_FILE_NAME = "class_thresholds.json"
DATA_RECORD_FILE_NAME = "data.json"

# Classes of a confusion matrix sent whole for the heatmap, the larger ones sent as their most frequent confusions
MAXIMUM_HEATMAP_CLASSES = 60
MOST_CONFUSED_PAIRS = 100

# Predictions file explored at most (a file of 21,842 probability columns per row would take minutes to parse), and
# the probability values kept in memory for the class scores (80 MB of float32)
MAXIMUM_PREDICTIONS_BYTES = 300 * 1024 ** 2
MAXIMUM_PROBABILITY_VALUES = 20_000_000

# Predictions files kept parsed in memory, the least recently used dropped first
PREDICTIONS_CACHE_SIZE = 4
PREDICTIONS_CACHE: "OrderedDict[Tuple[str, float], Dict[str, Any]]" = OrderedDict()
PREDICTIONS_CACHE_LOCK = threading.Lock()

# Columns naming the evaluated sample in a predictions file, by task: the image of the classifier, the frame of the
# sequence labelling, the first frame of a classified sequence, the pair of the comparison
IDENTITY_COLUMNS = ["sample", "sequence", "frame", "first_frame", "last_frame", "pair"]

# Detections of an evaluated detection iteration, read by the detection explorer (detection_explorer.py)
DETECTION_PREDICTIONS_FILE_NAME = "predictions.jsonl"

# Tasks writing a predictions file with 'evaluation.save_predictions' (the frame selection writes its selections, the
# detection its detections as JSON lines)
PREDICTIONS_FILE_TASKS = ["classification", "sequence_classification", "sequence_labelling", "sequence_comparison"]

# Thresholds of the class score curve: every hundredth from 0 to 1
THRESHOLD_STEPS = 101

# Recorded test split in a data.json: its data folder, the first key of the split
RECORDED_TEST_FOLDER_PATTERN = re.compile(pattern=rb'"test"\s*:\s*\{\s*"data_folder"\s*:\s*"((?:[^"\\]|\\.)*)"')


def read_recorded_test_folder(data_record_path: Path) -> Optional[Path]:
    """
    Reads the test split recorded in the data.json of an evaluation folder (evaluate_checkpoint.py on another split
    writes its own), by chunks, so that the record of a split of millions of images is never parsed whole for one key.

    Args:
        data_record_path (Path): The data.json of the evaluation folder.

    Returns:
        Optional[Path]: The folder of the test split, None when the record holds none.
    """
    with open(file=data_record_path, mode="rb") as record_file:
        text = b""
        while True:
            chunk = record_file.read(1024 ** 2)
            text = text[-4096:] + chunk
            match = RECORDED_TEST_FOLDER_PATTERN.search(string=text)
            if match is not None:
                return Path(json.loads(b'"' + match.group(1) + b'"'))
            if not chunk:
                return None


def find_test_data_folder(run_folder: Path, iteration_folder: Path) -> Optional[Path]:
    """
    Finds the split an evaluated iteration was computed on, whose 'data' folder holds the images of its predictions: the
    split recorded by the evaluation folder (another split given to evaluate_checkpoint.py), else the test split of the
    run configuration.

    Args:
        run_folder (Path): The run folder.
        iteration_folder (Path): The evaluated iteration, '<run>/<evaluation folder>/Iteration_<n>[/EMA]'.

    Returns:
        Optional[Path]: The folder of the split, None when neither file names one.
    """
    evaluation_folder = run_folder / iteration_folder.relative_to(run_folder).parts[0]
    data_record_path = evaluation_folder / DATA_RECORD_FILE_NAME
    if data_record_path.is_file():
        recorded_folder = read_recorded_test_folder(data_record_path=data_record_path)
        if recorded_folder is not None:
            return recorded_folder
    test_data_folder = read_experiment_configuration(run_folder=run_folder).get("test_data_folder")
    return Path(test_data_folder) if test_data_folder else None


def read_experiment_configuration(run_folder: Path) -> Dict[str, Any]:
    """
    Reads the 'ExperimentConfiguration' section of the saved configuration of a run, for its task and its test split,
    the placeholders of its folders replaced by the values of '.env' when it gives them (kept as written otherwise).

    Args:
        run_folder (Path): The run folder.

    Returns:
        Dict[str, Any]: The section, empty when the run has no saved configuration.
    """
    configuration_path = run_folder / RUN_CONFIGURATION_FILE_NAME
    if not configuration_path.is_file():
        return {}
    configuration = yaml.safe_load(configuration_path.read_text()) or {}
    expand_configuration_paths(configuration=configuration, strict=False)
    return configuration.get("ExperimentConfiguration") or {}


def read_confusion_matrix(iteration_folder: Path) -> Optional[Dict[str, Any]]:
    """
    Reads the confusion matrix of an evaluated iteration: whole when it has at most MAXIMUM_HEATMAP_CLASSES classes, for
    the heatmap, and always as its MOST_CONFUSED_PAIRS most frequent confusions, for the larger matrices (and the
    sparse table of the classifications above the dense limit of the trainer), those between two classes listed apart
    for a detection matrix.

    Args:
        iteration_folder (Path): The evaluated iteration.

    Returns:
        Optional[Dict[str, Any]]: 'class_names', 'matrix' (rows true classes, None above the heatmap limit),
            'true_counts' (samples of every true class), 'confused_pairs' (true class, predicted class, count, share of
            the true class), 'background' (a detection matrix with a background class) and 'class_confused_pairs' (the
            confusions between two classes of a detection matrix, None without background); None without a table.
    """
    dense_path = iteration_folder / DENSE_CONFUSION_FILE_NAME
    sparse_path = iteration_folder / SPARSE_CONFUSION_FILE_NAME
    cells: Dict[Tuple[str, str], int] = {}
    matrix = None
    if dense_path.is_file():
        with open(file=dense_path, newline="") as table_file:
            rows = list(csv.reader(table_file))
        class_names = rows[0][1:]
        matrix = [[int(float(value)) for value in row[1:]] for row in rows[1:]]
        for true_index, row in enumerate(matrix):
            for predicted_index, count in enumerate(row):
                if count:
                    cells[(class_names[true_index], class_names[predicted_index])] = count
    elif sparse_path.is_file():
        with open(file=sparse_path, newline="") as table_file:
            for row in csv.DictReader(table_file):
                cells[(row["true_class"], row["predicted_class"])] = int(row["count"])
        class_names = sorted({name for pair in cells for name in pair})
    else:
        return None

    # Samples of every true class, then the most frequent confusions with their share of the true class
    true_counts: Dict[str, int] = {}
    for (true_name, _), count in cells.items():
        true_counts[true_name] = true_counts.get(true_name, 0) + count
    confusions = sorted(((true_name, predicted_name, count) for (true_name, predicted_name), count in cells.items()
                         if true_name != predicted_name), key=lambda cell: -cell[2])
    confused_pairs = [{"true_class": true_name, "predicted_class": predicted_name, "count": count,
                       "share": count / true_counts[true_name]} for true_name, predicted_name, count in confusions]

    # A detection matrix also lists the confusions between classes alone, the missed objects (predicted background)
    # and the false detections (true background) outnumbering them
    background = "background" in class_names
    class_pairs = [pair for pair in confused_pairs if "background" not in (pair["true_class"], pair["predicted_class"])]
    return {"class_names": class_names, "matrix": matrix if len(class_names) <= MAXIMUM_HEATMAP_CLASSES else None,
            "true_counts": [true_counts.get(name, 0) for name in class_names],
            "confused_pairs": confused_pairs[:MOST_CONFUSED_PAIRS], "background": background,
            "class_confused_pairs": class_pairs[:MOST_CONFUSED_PAIRS] if background else None}


def read_class_indices(text: str, multi_label: bool, class_indices: Dict[str, int]) -> List[int]:
    """
    Reads the classes of a cell of a predictions file as class indices: one class name, or the names separated by ';'
    of a multi-label run (none for a sample without class).

    Args:
        text (str): The cell.
        multi_label (bool): Whether the file is of a multi-label run.
        class_indices (Dict[str, int]): The index of every class name.

    Returns:
        List[int]: The class indices.
    """
    names = text.split(";") if multi_label else [text]
    return [class_indices[name] for name in names if name]


def parse_predictions_file(predictions_path: Path) -> Dict[str, Any]:
    """
    Parses a predictions file into arrays: the name and image of every evaluated sample, its true and predicted classes
    (one each, or the sets of a multi-label run), whether it is right, the probability of its predicted class (its
    confidence) and of its true class, and the probability of every class when they fit in MAXIMUM_PROBABILITY_VALUES.

    Args:
        predictions_path (Path): The predictions file.

    Returns:
        Dict[str, Any]: 'class_names', 'multi_label', 'identity_columns', 'names', 'images' (paths relative to the
            'data' folder of the split, or pair names), 'image_kind' ('relative' or 'pair'), 'true_classes' and
            'predicted_classes' (lists of class index lists), 'correct' (bool array), 'confidence',
            'true_probability' (float32 arrays) and 'probabilities' ([N, K] float32, or None).

    Raises:
        PanelError: If the file is above MAXIMUM_PREDICTIONS_BYTES or has none of the expected columns.
    """
    if predictions_path.stat().st_size > MAXIMUM_PREDICTIONS_BYTES:
        raise PanelError(message=f"{predictions_path.name} holds {predictions_path.stat().st_size / 1024 ** 2:.0f} MB: "
                                 f"above {MAXIMUM_PREDICTIONS_BYTES // 1024 ** 2} MB, it is not explored in the panel.")
    with open(file=predictions_path, newline="") as predictions_file:
        reader = csv.reader(predictions_file)
        header = next(reader)
        probability_columns = [index for index, column in enumerate(header) if column.startswith("probability_")]
        multi_label = "true_classes" in header
        true_column = header.index("true_classes" if multi_label else "true_class") if (
            "true_classes" in header or "true_class" in header) else None
        if true_column is None or not probability_columns:
            raise PanelError(message=f"{predictions_path.name} has no true class or probability columns.")
        predicted_column = header.index("predicted_classes" if multi_label else "predicted_class")
        correct_column = header.index("correct")
        class_names = [header[index][len("probability_"):] for index in probability_columns]
        class_indices = {name: index for index, name in enumerate(class_names)}
        identity_columns = [column for column in IDENTITY_COLUMNS if column in header]
        identity_indices = [header.index(column) for column in identity_columns]
        rows = list(reader)

    # Image of every sample: the image of the classifier, the frame, the first frame of a sequence, or a pair name
    # resolved later through the labels of the split
    image_column = next((column for column in ["sample", "frame", "first_frame"] if column in header), None)
    image_kind = "relative" if image_column else ("pair" if "pair" in header else None)
    image_index = header.index(image_column or "pair") if image_kind else None

    # Classes of every sample, as lists of indices (one each in multi-class mode)
    true_classes = [read_class_indices(text=row[true_column], multi_label=multi_label, class_indices=class_indices)
                    for row in rows]
    predicted_classes = [read_class_indices(text=row[predicted_column], multi_label=multi_label,
                                            class_indices=class_indices) for row in rows]

    # Probabilities as one array when they fit, the confidence and the probability of the true class from them
    number_values = len(rows) * len(probability_columns)
    first_probability, last_probability = probability_columns[0], probability_columns[-1] + 1
    probabilities = None
    if number_values <= MAXIMUM_PROBABILITY_VALUES:
        probabilities = np.array([row[first_probability:last_probability] for row in rows], dtype=np.float32).reshape(
            len(rows), len(probability_columns))
        confidence = probabilities.max(axis=1) if len(rows) else np.zeros(shape=0, dtype=np.float32)
        true_probability = np.array([max((probabilities[row_index, class_index] for class_index in classes),
                                         default=0.0) for row_index, classes in enumerate(true_classes)],
                                    dtype=np.float32)
    else:
        confidence = np.array([max(float(value) for value in row[first_probability:last_probability]) for row in rows],
                              dtype=np.float32)
        true_probability = np.array([max((float(row[first_probability + class_index]) for class_index in classes),
                                         default=0.0) for row, classes in zip(rows, true_classes)], dtype=np.float32)
    return {"class_names": class_names, "multi_label": multi_label, "identity_columns": identity_columns,
            "names": [" · ".join(row[index] for index in identity_indices) for row in rows],
            "images": [row[image_index] for row in rows] if image_index is not None else [None] * len(rows),
            "image_kind": image_kind, "true_classes": true_classes, "predicted_classes": predicted_classes,
            "correct": np.array([row[correct_column] == "1" for row in rows], dtype=bool), "confidence": confidence,
            "true_probability": true_probability, "probabilities": probabilities}


def load_predictions(predictions_path: Path) -> Dict[str, Any]:
    """
    Gives the parsed predictions of a file (parse_predictions_file), parsed once while the file is unchanged, the
    PREDICTIONS_CACHE_SIZE last files kept.

    Args:
        predictions_path (Path): The predictions file.

    Returns:
        Dict[str, Any]: The parsed predictions.
    """
    key = (str(predictions_path), predictions_path.stat().st_mtime)
    with PREDICTIONS_CACHE_LOCK:
        if key in PREDICTIONS_CACHE:
            PREDICTIONS_CACHE.move_to_end(key)
            return PREDICTIONS_CACHE[key]
    predictions = parse_predictions_file(predictions_path=predictions_path)
    with PREDICTIONS_CACHE_LOCK:
        PREDICTIONS_CACHE[key] = predictions
        while len(PREDICTIONS_CACHE) > PREDICTIONS_CACHE_SIZE:
            PREDICTIONS_CACHE.popitem(last=False)
    return predictions


def resolve_pair_images(test_data_folder: Path, pair_names: List[str]) -> Dict[str, str]:
    """
    Finds the first frame of the before member of the pairs of a comparison split, the image shown for a pair.

    Args:
        test_data_folder (Path): The split, holding its 'labels.json'.
        pair_names (List[str]): The names of the pairs shown.

    Returns:
        Dict[str, str]: The first frame of every named pair found, relative to the 'data' folder of the split.
    """
    labels_path = test_data_folder / "labels.json"
    if not labels_path.is_file():
        return {}
    wanted = set(pair_names)
    labels = json.loads(labels_path.read_text())
    return {pair["name"]: pair["before"][0] for pair in labels.get("pairs", []) if pair["name"] in wanted and
            pair.get("before")}


def read_iteration_folders(request: PanelRequest) -> Tuple[Path, Path]:
    """
    Reads and checks the run and the evaluated iteration a request names, shared by the explorer routes.

    Args:
        request (PanelRequest): The request, with the 'run' folder and the 'folder' of the iteration, relative to the
            run folder.

    Returns:
        Tuple[Path, Path]: The run folder and the iteration folder.
    """
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=request.context)
    iteration_folder = check_run_subfolder(run_folder=run_folder, relative_path=request.require_query(name="folder"))
    return run_folder, iteration_folder


def route_explorer(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers what the explorer can show of an evaluated iteration: its confusion matrix (read_confusion_matrix), whether
    it has a predictions file, its classes and count, and the class thresholds saved by the evaluation.

    Args:
        request (PanelRequest): The request, with the 'run' and the iteration 'folder'.

    Returns:
        Dict[str, Any]: 'confusion' (or None), 'predictions' (None without file, else 'count', 'class_names',
            'multi_label', 'scores' whether the class scores are kept, 'images' whether the samples have images,
            'error' when the file cannot be explored), 'predictions_supported' (whether the task of the run writes a
            predictions file), 'detections' (whether the iteration holds the detections of an object detection
            run), 'class_thresholds' (class name to threshold, or None) and 'target_precision'.
    """
    run_folder, iteration_folder = read_iteration_folders(request=request)
    predictions_path = iteration_folder / PREDICTIONS_FILE_NAME
    predictions_answer = None
    if predictions_path.is_file():
        try:
            predictions = load_predictions(predictions_path=predictions_path)
            predictions_answer = {"count": len(predictions["names"]), "class_names": predictions["class_names"],
                                  "multi_label": predictions["multi_label"],
                                  "scores": predictions["probabilities"] is not None,
                                  "images": predictions["image_kind"] is not None}
        except PanelError as error:
            predictions_answer = {"error": str(error)}

    # Thresholds saved by the evaluation for its target precision, the classes never reaching it left out
    thresholds_path = iteration_folder / CLASS_THRESHOLDS_FILE_NAME
    thresholds = json.loads(thresholds_path.read_text()) if thresholds_path.is_file() else {}
    class_thresholds = {name: entry["threshold"] for name, entry in (thresholds.get("classes") or {}).items()
                        if entry} if thresholds else None
    task = read_experiment_configuration(run_folder=run_folder).get("task")
    return {"confusion": read_confusion_matrix(iteration_folder=iteration_folder), "predictions": predictions_answer,
            "predictions_supported": task in PREDICTIONS_FILE_TASKS,
            "detections": (iteration_folder / DETECTION_PREDICTIONS_FILE_NAME).is_file(),
            "class_thresholds": class_thresholds,
            "target_precision": thresholds.get("target_precision")}


def select_predictions(predictions: Dict[str, Any], query: Dict[str, str]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Selects the predictions a gallery asks for: by outcome, true class, predicted class and, for the threshold tab,
    the true positives, false positives or false negatives of one class at a threshold of its score; the confidence
    range applied last, so that the histogram of the confidence counts the samples of the other filters.

    Args:
        predictions (Dict[str, Any]): The parsed predictions.
        query (Dict[str, str]): The query: 'outcome' ('all', 'correct', 'wrong'), 'true_class', 'predicted_class',
            'score_class' with 'score_threshold' and 'score_outcome' ('true_positives', 'false_positives',
            'false_negatives'), 'minimum_confidence' and 'maximum_confidence'.

    Returns:
        Tuple[np.ndarray, np.ndarray]: The mask of the samples matching every filter but the confidence range, and
            the mask matching them all.

    Raises:
        PanelError: If a class is unknown, an outcome is unknown, or the class scores were not kept.
    """
    class_indices = {name: index for index, name in enumerate(predictions["class_names"])}
    number_samples = len(predictions["names"])
    mask = np.ones(shape=number_samples, dtype=bool)

    # Outcome of the prediction
    outcome = query.get("outcome") or "all"
    if outcome not in ["all", "correct", "wrong"]:
        raise PanelError(message=f"Unknown outcome '{outcome}', expected all, correct or wrong.")
    if outcome != "all":
        mask &= predictions["correct"] if outcome == "correct" else ~predictions["correct"]

    # True and predicted classes, a sample of several classes matching when one of them is the asked class
    for parameter, classes_key in [("true_class", "true_classes"), ("predicted_class", "predicted_classes")]:
        class_name = query.get(parameter)
        if not class_name:
            continue
        if class_name not in class_indices:
            raise PanelError(message=f"Unknown class '{class_name}'.")
        class_index = class_indices[class_name]
        mask &= np.array([class_index in classes for classes in predictions[classes_key]], dtype=bool)

    # Outcome of one class at a threshold of its score, one class against the rest
    score_class = query.get("score_class")
    if score_class:
        if predictions["probabilities"] is None:
            raise PanelError(message="The class scores of this predictions file are too many to be kept in memory.")
        if score_class not in class_indices:
            raise PanelError(message=f"Unknown class '{score_class}'.")
        class_index = class_indices[score_class]
        positive = np.array([class_index in classes for classes in predictions["true_classes"]], dtype=bool)
        selected = predictions["probabilities"][:, class_index] >= float(query.get("score_threshold", "0.5"))
        score_outcome = query.get("score_outcome", "false_positives")
        score_masks = {"true_positives": selected & positive, "false_positives": selected & ~positive,
                       "false_negatives": ~selected & positive}
        if score_outcome not in score_masks:
            raise PanelError(message=f"Unknown score outcome '{score_outcome}', expected one of "
                                     f"{', '.join(score_masks)}.")
        mask &= score_masks[score_outcome]

    # Confidence range, applied last
    confidence = predictions["confidence"]
    ranged_mask = mask & (confidence >= float(query.get("minimum_confidence") or 0)) & (
        confidence <= float(query.get("maximum_confidence") or 1))
    return mask, ranged_mask


def route_predictions(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers one page of the predictions of an evaluated iteration matching the filters of the gallery
    (select_predictions), sorted, with the image of every sample, and the histogram of the confidence of the samples
    matching the filters other than the confidence range, split into right and wrong predictions.

    Args:
        request (PanelRequest): The request, with the 'run', the iteration 'folder', the filters of
            select_predictions, 'sort' ('confidence_descending', 'confidence_ascending', 'true_probability_ascending',
            'name'), 'offset' and 'limit'.

    Returns:
        Dict[str, Any]: 'total' (samples of the file), 'matched' (samples matching every filter), 'rows' (name,
            image path or None, true and predicted class names, correct, confidence, true_probability), and
            'histogram' (ten bins of confidence with their 'correct' and 'wrong' counts).

    Raises:
        PanelError: If the iteration has no predictions file or the sort is unknown.
    """
    run_folder, iteration_folder = read_iteration_folders(request=request)
    predictions_path = iteration_folder / PREDICTIONS_FILE_NAME
    if not predictions_path.is_file():
        raise PanelError(message=f"No {PREDICTIONS_FILE_NAME} in {iteration_folder.relative_to(run_folder)}: evaluate "
                                 f"the checkpoint with --save_predictions True.")
    predictions = load_predictions(predictions_path=predictions_path)
    mask, ranged_mask = select_predictions(predictions=predictions, query=request.query)

    # Histogram of the confidence of the samples of the other filters, right and wrong
    bins = np.minimum((predictions["confidence"] * 10).astype(np.int64), 9)
    histogram = [{"minimum": index / 10, "maximum": (index + 1) / 10,
                  "correct": int(np.sum(mask & predictions["correct"] & (bins == index))),
                  "wrong": int(np.sum(mask & ~predictions["correct"] & (bins == index)))} for index in range(10)]

    # Order of the matching samples, then the asked page
    indices = np.flatnonzero(ranged_mask)
    sort = request.query.get("sort") or "confidence_descending"
    sort_keys = {"confidence_descending": -predictions["confidence"][indices],
                 "confidence_ascending": predictions["confidence"][indices],
                 "true_probability_ascending": predictions["true_probability"][indices]}
    if sort == "name":
        indices = indices[np.argsort(np.array([predictions["names"][index] for index in indices], dtype=object),
                                     kind="stable")]
    elif sort in sort_keys:
        indices = indices[np.argsort(sort_keys[sort], kind="stable")]
    else:
        raise PanelError(message=f"Unknown sort '{sort}', expected {', '.join(list(sort_keys) + ['name'])}.")
    offset, limit = int(request.query.get("offset") or 0), min(int(request.query.get("limit") or 60), 500)
    page_indices = indices[offset:offset + limit].tolist()

    # Images of the page, in the 'data' folder of the evaluated split
    test_data_folder = find_test_data_folder(run_folder=run_folder, iteration_folder=iteration_folder)
    images: Dict[int, Optional[str]] = {index: None for index in page_indices}
    if test_data_folder is not None and predictions["image_kind"] == "relative":
        images = {index: str(test_data_folder / "data" / predictions["images"][index]) for index in page_indices}
    elif test_data_folder is not None and predictions["image_kind"] == "pair":
        pair_frames = resolve_pair_images(test_data_folder=test_data_folder,
                                          pair_names=[predictions["images"][index] for index in page_indices])
        images = {index: str(test_data_folder / "data" / pair_frames[predictions["images"][index]])
                  if predictions["images"][index] in pair_frames else None for index in page_indices}
    class_names = predictions["class_names"]
    rows = [{"name": predictions["names"][index], "image": images[index],
             "true": [class_names[class_index] for class_index in predictions["true_classes"][index]],
             "predicted": [class_names[class_index] for class_index in predictions["predicted_classes"][index]],
             "correct": bool(predictions["correct"][index]), "confidence": float(predictions["confidence"][index]),
             "true_probability": float(predictions["true_probability"][index])} for index in page_indices]
    return {"total": len(predictions["names"]), "matched": int(indices.size), "rows": rows, "histogram": histogram,
            "test_data_folder": str(test_data_folder) if test_data_folder else None}


def route_class_threshold_curve(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the true positives, false positives and false negatives of one class at every hundredth of its score, one
    class against the rest, for the threshold slider: a sample is given the class when its probability reaches the
    threshold.

    Args:
        request (PanelRequest): The request, with the 'run', the iteration 'folder' and the 'class'.

    Returns:
        Dict[str, Any]: 'thresholds', 'true_positives', 'false_positives', 'false_negatives' (lists of THRESHOLD_STEPS
            values) and 'positives' (samples of the class).

    Raises:
        PanelError: If the iteration has no predictions file, the class is unknown or the scores were not kept.
    """
    _, iteration_folder = read_iteration_folders(request=request)
    predictions_path = iteration_folder / PREDICTIONS_FILE_NAME
    if not predictions_path.is_file():
        raise PanelError(message=f"No {PREDICTIONS_FILE_NAME} in this evaluation.")
    predictions = load_predictions(predictions_path=predictions_path)
    class_name = request.require_query(name="class")
    if class_name not in predictions["class_names"]:
        raise PanelError(message=f"Unknown class '{class_name}'.")
    if predictions["probabilities"] is None:
        raise PanelError(message="The class scores of this predictions file are too many to be kept in memory.")
    class_index = predictions["class_names"].index(class_name)
    scores = predictions["probabilities"][:, class_index]
    positive = np.array([class_index in classes for classes in predictions["true_classes"]], dtype=bool)

    # Counts at every threshold from the sorted scores of the positive and negative samples
    thresholds = np.linspace(start=0.0, stop=1.0, num=THRESHOLD_STEPS)
    positive_scores, negative_scores = np.sort(scores[positive]), np.sort(scores[~positive])
    true_positives = positive_scores.size - np.searchsorted(positive_scores, thresholds, side="left")
    false_positives = negative_scores.size - np.searchsorted(negative_scores, thresholds, side="left")
    return {"thresholds": thresholds.round(decimals=2).tolist(), "true_positives": true_positives.tolist(),
            "false_positives": false_positives.tolist(),
            "false_negatives": (positive_scores.size - true_positives).tolist(), "positives": int(positive_scores.size)}


ROUTES = {("GET", "/api/evaluation/explorer"): route_explorer,
          ("GET", "/api/evaluation/predictions"): route_predictions,
          ("GET", "/api/evaluation/class_threshold_curve"): route_class_threshold_curve}
