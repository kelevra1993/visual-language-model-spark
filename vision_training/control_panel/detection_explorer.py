"""
Detection explorer of the control panel: the 'predictions.jsonl' an evaluated iteration of an object detection run
holds (every detection of every test image restored to its original image, written with 'evaluation.save_predictions'
by DetectionTrainer.write_predictions_file) read with the objects of the 'labels.json' of the evaluated split, for the
Detections view of the evaluation explorer of the run page: every image with its true and detected boxes drawn in the
browser, each object found or missed and each detection right or false at a chosen score (an overlap of at least 0.5
with an object of its class), the images filtered by class and by their errors and sorted by them. The two files are
parsed once and kept in memory while they are unchanged, the few last pairs only.
"""

import json
import threading

import numpy as np

from collections import OrderedDict
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vision_training.control_panel.evaluation_explorer import (DETECTION_PREDICTIONS_FILE_NAME, find_test_data_folder,
                                                               read_iteration_folders)
from vision_training.control_panel.panel_server import PanelError, PanelRequest

# Files read at most, the predictions and the labels of the split each (a file of millions of boxes would take minutes)
MAXIMUM_DETECTION_FILE_BYTES = 400 * 1024 ** 2

# Overlap from which a detection finds an object of its class, the threshold of the average precision at 0.5
MATCHING_OVERLAP = 0.5

# Images answered per page at most
MAXIMUM_PAGE_IMAGES = 120

# Parsed files and the matches of the last score and class, the least recently used dropped first
DETECTIONS_CACHE_SIZE = 2
DETECTIONS_CACHE: "OrderedDict[Tuple[str, float, str, float], Dict[str, Any]]" = OrderedDict()
MATCHES_CACHE: "OrderedDict[Tuple[Any, ...], List[Dict[str, Any]]]" = OrderedDict()
DETECTIONS_CACHE_LOCK = threading.Lock()


def check_explored_file_size(path: Path) -> None:
    """
    Refuses a file above MAXIMUM_DETECTION_FILE_BYTES before the explorer parses it, so that one request never holds
    the panel for minutes.

    Args:
        path (Path): The predictions or labels file.

    Raises:
        PanelError: If the file is larger.
    """
    size = path.stat().st_size
    if size > MAXIMUM_DETECTION_FILE_BYTES:
        raise PanelError(message=f"{path} holds {size / 1024 ** 2:.0f} MB, above the "
                                 f"{MAXIMUM_DETECTION_FILE_BYTES / 1024 ** 2:.0f} MB the explorer reads.")


def parse_detection_files(predictions_path: Path, labels_path: Optional[Path]) -> Dict[str, Any]:
    """
    Parses the detections of an evaluated iteration and the objects of the split it was evaluated on into arrays per
    image, the boxes of both as [x1, y1, x2, y2] in the pixels of the original image.

    Args:
        predictions_path (Path): The 'predictions.jsonl' of the iteration.
        labels_path (Optional[Path]): The 'labels.json' of the evaluated split, None when it is not found (the images
            then show their detections alone).

    Returns:
        Dict[str, Any]: 'class_names' (the categories of the labels, then the other detected classes), 'has_truth' and
            'images', every image with its 'file_name', 'width', 'height', its detections ('boxes', 'scores',
            'classes') and its objects ('truth_boxes', 'truth_classes', 'truth_crowd'), in the order of the file.
    """
    # Objects of every image of the split, the COCO [x, y, width, height] boxes turned into corners
    class_indices: Dict[str, int] = {}
    truth_by_image: Dict[int, List[Tuple[List[float], int, bool]]] = {}
    if labels_path is not None:
        check_explored_file_size(path=labels_path)
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        category_names = {category["id"]: category["name"] for category in labels.get("categories", [])}
        for name in category_names.values():
            class_indices.setdefault(name, len(class_indices))
        for annotation in labels.get("annotations", []):
            x, y, width, height = annotation["bbox"]
            truth_by_image.setdefault(annotation["image_id"], []).append((
                [x, y, x + width, y + height], class_indices[category_names[annotation["category_id"]]],
                bool(annotation.get("iscrowd", 0))))

    # Detections of every evaluated image, in the order of the evaluation
    check_explored_file_size(path=predictions_path)
    images = []
    with open(file=predictions_path, mode="r", encoding="utf-8") as predictions_file:
        for line in predictions_file:
            if not line.strip():
                continue
            image_prediction = json.loads(line)
            detections = image_prediction["detections"]
            for detection in detections:
                class_indices.setdefault(detection["class_name"], len(class_indices))
            objects = truth_by_image.get(image_prediction["image_id"], [])
            images.append({
                "file_name": image_prediction["file_name"], "width": image_prediction["width"],
                "height": image_prediction["height"],
                "boxes": np.array([detection["box"] for detection in detections], dtype=np.float32).reshape(-1, 4),
                "scores": np.array([detection["score"] for detection in detections], dtype=np.float32),
                "classes": np.array([class_indices[detection["class_name"]] for detection in detections],
                                    dtype=np.int32),
                "truth_boxes": np.array([box for box, _, _ in objects], dtype=np.float32).reshape(-1, 4),
                "truth_classes": np.array([class_index for _, class_index, _ in objects], dtype=np.int32),
                "truth_crowd": np.array([crowd for _, _, crowd in objects], dtype=bool)})
    return {"class_names": list(class_indices), "has_truth": labels_path is not None, "images": images}


def load_detection_files(predictions_path: Path, labels_path: Optional[Path]) -> Dict[str, Any]:
    """
    Gives the parsed detections and objects of an iteration (parse_detection_files), parsed once while both files are
    unchanged, the DETECTIONS_CACHE_SIZE last pairs kept.

    Args:
        predictions_path (Path): The 'predictions.jsonl' of the iteration.
        labels_path (Optional[Path]): The 'labels.json' of the evaluated split, or None.

    Returns:
        Dict[str, Any]: The parsed files, with their cache 'key'.
    """
    key = (str(predictions_path), predictions_path.stat().st_mtime, str(labels_path),
           labels_path.stat().st_mtime if labels_path is not None else 0.0)
    with DETECTIONS_CACHE_LOCK:
        if key in DETECTIONS_CACHE:
            DETECTIONS_CACHE.move_to_end(key)
            return DETECTIONS_CACHE[key]
    parsed = parse_detection_files(predictions_path=predictions_path, labels_path=labels_path)
    parsed["key"] = key
    with DETECTIONS_CACHE_LOCK:
        DETECTIONS_CACHE[key] = parsed
        while len(DETECTIONS_CACHE) > DETECTIONS_CACHE_SIZE:
            DETECTIONS_CACHE.popitem(last=False)
    return parsed


def compute_box_overlaps(first_boxes: np.ndarray, second_boxes: np.ndarray) -> np.ndarray:
    """
    Computes the intersection over union of every pair of two sets of [x1, y1, x2, y2] boxes, for the matching of the
    detections of an image with its objects.

    Args:
        first_boxes (np.ndarray): The [N, 4] first boxes.
        second_boxes (np.ndarray): The [M, 4] second boxes.

    Returns:
        np.ndarray: The [N, M] overlaps, 0 for an empty union.
    """
    top_left = np.maximum(first_boxes[:, None, :2], second_boxes[None, :, :2])
    bottom_right = np.minimum(first_boxes[:, None, 2:], second_boxes[None, :, 2:])
    intersections = np.prod(np.clip(bottom_right - top_left, a_min=0, a_max=None), axis=2)
    first_areas = np.prod(first_boxes[:, 2:] - first_boxes[:, :2], axis=1)
    second_areas = np.prod(second_boxes[:, 2:] - second_boxes[:, :2], axis=1)
    unions = first_areas[:, None] + second_areas[None, :] - intersections
    return np.divide(intersections, unions, out=np.zeros_like(intersections), where=unions > 0)


def match_image_detections(image: Dict[str, Any], minimum_score: float, class_index: Optional[int]) -> Dict[str, Any]:
    """
    Matches the detections of an image kept at a score with its objects, as the average precision at an overlap of 0.5
    does: every class apart, the detections from the highest score each take the free object of the largest overlap
    from MATCHING_OVERLAP; a detection on a crowd object is neither right nor false, a crowd object never missed.

    Args:
        image (Dict[str, Any]): The parsed image (parse_detection_files).
        minimum_score (float): The score from which a detection is kept.
        class_index (Optional[int]): The only class kept, None for every class.

    Returns:
        Dict[str, Any]: The kept 'detection_indices' and their 'detection_status' ('found', 'false' or 'crowd'), the
            kept 'truth_indices' and their 'truth_status' ('found', 'missed' or 'crowd'), and the counts 'objects',
            'found', 'missed' and 'false_detections'.
    """
    detection_indices = np.flatnonzero((image["scores"] >= minimum_score) &
                                       ((image["classes"] == class_index) if class_index is not None else True))
    truth_indices = np.flatnonzero((image["truth_classes"] == class_index) if class_index is not None
                                   else np.ones(len(image["truth_classes"]), dtype=bool))
    detection_status = {int(index): "false" for index in detection_indices}
    truth_status = {int(index): "crowd" if image["truth_crowd"][index] else "missed" for index in truth_indices}

    # Every class apart, the detections from the highest score
    for current_class in np.unique(image["classes"][detection_indices]):
        class_detections = detection_indices[image["classes"][detection_indices] == current_class]
        class_detections = class_detections[np.argsort(-image["scores"][class_detections], kind="stable")]
        class_objects = truth_indices[image["truth_classes"][truth_indices] == current_class]
        if not class_objects.size:
            continue
        overlaps = compute_box_overlaps(first_boxes=image["boxes"][class_detections],
                                        second_boxes=image["truth_boxes"][class_objects])
        crowd = image["truth_crowd"][class_objects]
        free = ~crowd
        for row, detection_index in enumerate(class_detections):
            # The free object of the largest overlap, else a crowd object covering the detection
            candidate_overlaps = np.where(free, overlaps[row], -1.0)
            best = int(np.argmax(candidate_overlaps))
            if candidate_overlaps[best] >= MATCHING_OVERLAP:
                free[best] = False
                detection_status[int(detection_index)] = "found"
                truth_status[int(class_objects[best])] = "found"
            elif crowd.any() and overlaps[row][crowd].max() >= MATCHING_OVERLAP:
                detection_status[int(detection_index)] = "crowd"
    statuses = list(truth_status.values())
    return {"detection_indices": detection_indices, "detection_status": detection_status,
            "truth_indices": truth_indices, "truth_status": truth_status,
            "objects": len(statuses) - statuses.count("crowd"), "found": statuses.count("found"),
            "missed": statuses.count("missed"), "false_detections": list(detection_status.values()).count("false")}


def match_all_images(parsed: Dict[str, Any], minimum_score: float, class_index: Optional[int]) -> List[Dict[str, Any]]:
    """
    Matches every image of an iteration at a score and a class (match_image_detections), the matches of the last
    choices kept so that paging and sorting never match again.

    Args:
        parsed (Dict[str, Any]): The parsed files (load_detection_files).
        minimum_score (float): The score from which a detection is kept.
        class_index (Optional[int]): The only class kept, None for every class.

    Returns:
        List[Dict[str, Any]]: The matches of every image, in the order of the file.
    """
    key = (parsed["key"], minimum_score, class_index)
    with DETECTIONS_CACHE_LOCK:
        if key in MATCHES_CACHE:
            MATCHES_CACHE.move_to_end(key)
            return MATCHES_CACHE[key]
    matches = [match_image_detections(image=image, minimum_score=minimum_score, class_index=class_index)
               for image in parsed["images"]]
    with DETECTIONS_CACHE_LOCK:
        MATCHES_CACHE[key] = matches
        while len(MATCHES_CACHE) > DETECTIONS_CACHE_SIZE:
            MATCHES_CACHE.popitem(last=False)
    return matches


def build_image_row(image: Dict[str, Any], match: Dict[str, Any], class_names: List[str],
                    test_data_folder: Optional[Path]) -> Dict[str, Any]:
    """
    Builds the answer of one image of the gallery: its file, its size, and its kept detections and objects with their
    status, which the page draws over the image.

    Args:
        image (Dict[str, Any]): The parsed image.
        match (Dict[str, Any]): Its matches (match_image_detections).
        class_names (List[str]): The class names of the parsed files.
        test_data_folder (Optional[Path]): The evaluated split, whose 'data' folder holds the image.

    Returns:
        Dict[str, Any]: 'file_name', 'image' (its path, or None), 'width', 'height', 'detections' and 'objects' (each
            with its 'box', 'class_name' and 'status', the detections with their 'score'), 'missed' and
            'false_detections'.
    """
    detections = [{"box": [round(float(value), 1) for value in image["boxes"][index]],
                   "score": round(float(image["scores"][index]), 4), "class_name": class_names[image["classes"][index]],
                   "status": match["detection_status"][int(index)]} for index in match["detection_indices"]]
    objects = [{"box": [round(float(value), 1) for value in image["truth_boxes"][index]],
                "class_name": class_names[image["truth_classes"][index]], "status": match["truth_status"][int(index)]}
               for index in match["truth_indices"]]
    return {"file_name": image["file_name"],
            "image": str(test_data_folder / "data" / image["file_name"]) if test_data_folder is not None else None,
            "width": image["width"], "height": image["height"], "detections": detections, "objects": objects,
            "missed": match["missed"], "false_detections": match["false_detections"]}


def route_detections(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers one page of the images of an evaluated detection iteration with their detections and objects: the
    detections kept from a minimum score, one class or all, the images filtered by their errors and sorted.

    Args:
        request (PanelRequest): The request, with the 'run' and the iteration 'folder', and optionally 'class',
            'minimum_score' (0.5), 'show' ('all', 'errors', 'missed', 'false_detections' or 'right'), 'sort'
            ('evaluation', 'errors', 'missed', 'false_detections' or 'name'), 'offset' and 'limit' (60).

    Returns:
        Dict[str, Any]: 'class_names', 'has_truth', 'test_data_folder', 'total' and 'matched' images, 'counts'
            ('objects', 'found', 'missed', 'false_detections' of the matched images) and the 'rows' of the page.
    """
    run_folder, iteration_folder = read_iteration_folders(request=request)
    predictions_path = iteration_folder / DETECTION_PREDICTIONS_FILE_NAME
    if not predictions_path.is_file():
        raise PanelError(message=f"No {DETECTION_PREDICTIONS_FILE_NAME} in {iteration_folder}: evaluate the checkpoint "
                                 f"with --save_predictions True to keep its detections.", status=HTTPStatus.NOT_FOUND)

    # Objects of the evaluated split, the detections drawn alone when its labels.json is gone
    test_data_folder = find_test_data_folder(run_folder=run_folder, iteration_folder=iteration_folder)
    labels_path = test_data_folder / "labels.json" if test_data_folder is not None else None
    if labels_path is not None and not labels_path.is_file():
        labels_path = None
    parsed = load_detection_files(predictions_path=predictions_path, labels_path=labels_path)

    # Choices of the page
    class_name = request.query.get("class", "")
    if class_name and class_name not in parsed["class_names"]:
        raise PanelError(message=f"Unknown class {class_name}: the classes are {', '.join(parsed['class_names'])}.")
    class_index = parsed["class_names"].index(class_name) if class_name else None
    minimum_score = float(request.query.get("minimum_score", "0.5"))
    show, sort = request.query.get("show", "all"), request.query.get("sort", "evaluation")
    offset = max(0, int(request.query.get("offset", "0")))
    limit = min(MAXIMUM_PAGE_IMAGES, max(1, int(request.query.get("limit", "60"))))
    matches = match_all_images(parsed=parsed, minimum_score=minimum_score, class_index=class_index)

    # Images of the class (one of its objects or detections), then of the chosen errors
    shown_tests = {"all": lambda match: True, "errors": lambda match: match["missed"] + match["false_detections"] > 0,
                   "missed": lambda match: match["missed"] > 0,
                   "false_detections": lambda match: match["false_detections"] > 0,
                   "right": lambda match: match["missed"] + match["false_detections"] == 0}
    if show not in shown_tests:
        raise PanelError(message=f"Unknown image filter {show}: choose among {', '.join(shown_tests)}.")
    indices = [index for index, match in enumerate(matches) if shown_tests[show](match) and (
        class_index is None or match["truth_indices"].size or match["detection_indices"].size)]

    # Order of the images: the file, the most errors first or the name
    sort_keys = {"evaluation": None, "errors": lambda index: -(matches[index]["missed"] +
                                                               matches[index]["false_detections"]),
                 "missed": lambda index: -matches[index]["missed"],
                 "false_detections": lambda index: -matches[index]["false_detections"],
                 "name": lambda index: parsed["images"][index]["file_name"]}
    if sort not in sort_keys:
        raise PanelError(message=f"Unknown order {sort}: choose among {', '.join(sort_keys)}.")
    if sort_keys[sort] is not None:
        indices.sort(key=sort_keys[sort])
    counts = {name: sum(matches[index][name] for index in indices) for name in ["objects", "found", "missed",
                                                                                   "false_detections"]}
    rows = [build_image_row(image=parsed["images"][index], match=matches[index], class_names=parsed["class_names"],
                            test_data_folder=test_data_folder) for index in indices[offset:offset + limit]]
    return {"class_names": parsed["class_names"], "has_truth": parsed["has_truth"],
            "test_data_folder": str(test_data_folder) if test_data_folder is not None else None,
            "total": len(parsed["images"]), "matched": len(indices), "counts": counts, "rows": rows}


# Routes of the detection explorer, registered by the panel server
ROUTES = {("GET", "/api/evaluation/detections"): route_detections}
