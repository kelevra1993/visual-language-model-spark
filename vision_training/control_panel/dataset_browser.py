"""
Datasets page of the control panel (static/pages/datasets.js). It lists the split folders of the machine named by the
launch files of the repository (the train_data_folder, validation_data_folder and test_data_folder of
vision_training/configurations and tutorials/run_configurations), by the runs of the experiments folders and by the
path picker of the page, grouped by dataset and task. For one split it gives the statistics of its 'labels.json', read
with the readers of the data loaders (manifest_cache.read_manifest, data_record.count_manifest_classes, the COCO mask
decoding and the object sizes of the detection evaluation), computed in a thread of the panel or, for a large manifest,
in a separate process whose memory goes back to the system when it ends, and cached in the state folder keyed by the
size and modification time of the manifest. It draws a gallery of samples with the drawing functions of the trainers
and evaluations (utilities/visualization.py) on images resized as the loaders resize them, and shows the label mapping
of a configuration as a table of categories and class indexes. The ImageNet folders of the machine
(EXCLUDED_DATASET_FOLDERS) are never listed, read or computed on.
"""

import functools
import hashlib
import json
import multiprocessing
import os
import pickle
import random
import threading
import time
import traceback

from collections import Counter, OrderedDict
from http import HTTPStatus
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml

from PIL import Image, UnidentifiedImageError

from vision_training.configuration_processing.configuration_values import ConfigurationError
from vision_training.configuration_processing import environment_paths
from vision_training.configuration_processing.environment_paths import expand_configuration_paths
from vision_training.control_panel.configuration_files import list_launch_files
from vision_training.control_panel.job_manager import get_job_manager
from vision_training.control_panel.panel_server import (FileResponse, PanelContext, PanelError, PanelRequest,
                                                        check_readable_path)
from vision_training.control_panel.run_discovery import RUN_CONFIGURATION_FILE_NAME, list_runs
from vision_training.control_panel.system_status import read_memory_status
from vision_training.data.data_record import DATA_RECORD_SPLITS, count_manifest_classes, list_manifest_images
from vision_training.data.detection.coco_masks import (build_instance_mask, compute_segmentation_bounding_box,
                                                       decode_compressed_counts)
from vision_training.data.label_mapping import TASKS_WITH_BACKGROUND_CLASS, build_label_dictionary, get_class_names
from vision_training.data.manifest_cache import read_manifest
from vision_training.data.preprocessing import preprocess_boxes, preprocess_image, read_image
from vision_training.data.segmentation.segmentation_dataset import IGNORED_MASK_VALUE, build_class_lookup_table
from vision_training.data.sequence.sequence_dataset import read_sequence_frames
from vision_training.data.sequence.sequence_pair_dataset import PAIR_MEMBERS
from vision_training.data.serialized_records import SerializedRecords
from vision_training.evaluation.detection.object_sizes import (OBJECT_SIZE_NAMES, OBJECT_SIZE_SIDE_SHARES,
                                                               compute_box_areas, compute_side_shares,
                                                               describe_object_size_side_shares, is_in_object_size)
from vision_training.utilities.os_utilities import release_freed_heap_memory
from vision_training.utilities.visualization import (add_bounding_boxes, add_caption_bar, build_class_colours,
                                                     build_frame_grid, convert_image_to_array, draw_keypoint_objects,
                                                     draw_legend_bar, overlay_instance_masks,
                                                     overlay_segmentation_mask)

# Dataset folders of this machine never listed, read or computed on (the ImageNet downloads, too large to browse and
# left untouched by the user's rule), with everything under them
EXCLUDED_DATASET_FOLDERS = [Path.home() / "Data" / "classifier_data" / folder_name
                            for folder_name in ["imagenet-1k", "imagenet-22k", "imagenet-merged"]]

# Folder of the state folder holding the statistics, the gallery records, the drawings and the picked splits
CACHE_FOLDER_NAME = "dataset_browser"
PICKED_SPLITS_FILE_NAME = "picked_splits.json"
MAXIMUM_PICKED_SPLITS = 40

# Manifest sizes in bytes: up to the first, the statistics are computed in a thread of the panel; above it, in a
# separate process; above the second, only once the page confirms, with the memory it will take
IN_PROCESS_MANIFEST_BYTES = 64 * 1024 * 1024
CONFIRMATION_MANIFEST_BYTES = 512 * 1024 * 1024

# Memory a parsed manifest takes, as a multiple of its file (11 GB at the peak for the 3.79 GB manifest of the instance
# segmentation benchmark dataset, manifest_cache.py), and the memory of the Python process computing the statistics
MANIFEST_MEMORY_FACTOR = 3.0
STATISTICS_PROCESS_GIGABYTES = 1.0
BYTES_PER_GIGABYTE = 1024 ** 3

# Samples measured: the image files whose size is read, the images whose objects are measured (box sizes and aspect
# ratios), the images whose masks are measured (instance masks decoded, segmentation masks read), all of them when the
# split holds fewer, and the seed of their draw
IMAGE_FILE_SAMPLE_SIZE = 100
OBJECT_SAMPLE_IMAGES = 20000
MASK_SAMPLE_IMAGES = 2000
SEGMENTATION_MASK_SAMPLE_SIZE = 100
SAMPLE_SEED = 0

# Gallery records: every record of a manifest up to FULL_GALLERY_MANIFEST_BYTES, otherwise the first records, enough
# records of every category and random ones, at most GALLERY_MAXIMUM_RECORDS
FULL_GALLERY_MANIFEST_BYTES = 64 * 1024 * 1024
GALLERY_FIRST_RECORDS = 200
GALLERY_RECORDS_PER_CATEGORY = 24
GALLERY_RANDOM_RECORDS = 2000
GALLERY_MAXIMUM_RECORDS = 20000
GALLERY_CACHE_ENTRIES = 4
MAXIMUM_PAGE_SIZE = 120

# Drawings: the square side of a thumbnail and the bounds of the side of an enlarged image (the original side within
# them), the side of a sequence frame in both, the frames drawn at most and per row, the JPEG quality, the drawings
# kept in the cache, and the version of the drawing code, part of the file names so that a change redraws them
THUMBNAIL_SIDE = 320
LARGE_SIDE_BOUNDS = (512, 1024)
FRAME_SIDES = {"small": 112, "large": 224}
MAXIMUM_DRAWN_FRAMES = 48
FRAMES_PER_ROW = {"small": 12, "large": 6}
JPEG_QUALITY = 90
MAXIMUM_CACHED_DRAWINGS = 4000
DRAWING_VERSION = 2

# Version of the statistics written, cached statistics of another version being computed again after a change of
# their content
STATISTICS_VERSION = 2

# Bins of the histograms: the box aspect ratio (height over width, as the anchor aspect ratios of the configurations)
# and the shares of an area, in tenths
ASPECT_RATIO_EDGES = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, float("inf")]
ASPECT_RATIO_LABELS = ["< 0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", ">= 4"]
SHARE_EDGES = [index / 10.0 for index in range(11)]
SHARE_LABELS = [f"{index * 10}-{(index + 1) * 10} %" for index in range(10)]
MAXIMUM_INTEGER_BARS = 30
MAXIMUM_IMAGE_SIZE_ROWS = 12

# Units of the class counts (count_manifest_classes) shown first, in this order
CLASS_UNIT_ORDER = ["annotations", "images", "sequences", "frames", "pairs"]

# Statistics being computed, keyed by the cache key of their split, and the parsed gallery records kept in memory
COMPUTATIONS_LOCK = threading.Lock()
RUNNING_COMPUTATIONS: Dict[str, Dict[str, Any]] = {}
GALLERY_LOCK = threading.Lock()
GALLERY_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

# Data settings of the configuration files, keyed by path, with the modification times of the file and of .env they
# were read at
CONFIGURATION_SETTINGS_CACHE: Dict[str, Tuple[Tuple[float, Optional[float]], Dict[str, Any]]] = {}


def is_excluded_path(path: Path) -> bool:
    """
    Tells whether a path lies in one of the ImageNet folders of the machine (EXCLUDED_DATASET_FOLDERS), from its text
    only, so that the check itself never touches them: every route and the list of the splits call it before anything
    reads the path.

    Args:
        path (Path): The path, absolute or starting with '~'.

    Returns:
        bool: True for an excluded folder or anything under it.
    """
    absolute_path = Path(os.path.abspath(path.expanduser()))
    return any(absolute_path == excluded_folder or excluded_folder in absolute_path.parents
               for excluded_folder in EXCLUDED_DATASET_FOLDERS)


def check_dataset_path(path_text: str, context: PanelContext) -> Path:
    """
    Checks a split folder, a mapping file or a configuration file a page names before it is read: an absolute path,
    outside the excluded ImageNet folders (by its text, then once resolved, a link leading there being refused too)
    and within the folders the panel may read.

    Args:
        path_text (str): The path, absolute or starting with '~'.
        context (PanelContext): The context of the panel.

    Returns:
        Path: The absolute path, links kept as written, so that a split keeps the name the configurations give it.

    Raises:
        PanelError: If the path is relative, excluded (403) or outside the readable folders (403).
    """
    path = Path(path_text.strip()).expanduser()
    if not path.is_absolute():
        raise PanelError(message=f"Expected an absolute path, got {path_text}.")
    excluded_message = (f"The path {path_text} is in one of the ImageNet folders of the machine, which the datasets "
                        f"page leaves out ({', '.join(str(folder) for folder in EXCLUDED_DATASET_FOLDERS)}).")
    if is_excluded_path(path=path):
        raise PanelError(message=excluded_message, status=HTTPStatus.FORBIDDEN)
    resolved_path = check_readable_path(path=path, context=context)
    if is_excluded_path(path=resolved_path):
        raise PanelError(message=excluded_message, status=HTTPStatus.FORBIDDEN)
    return Path(os.path.abspath(path))


def check_split_folder(path_text: str, context: PanelContext) -> Tuple[Path, Path]:
    """
    Checks a split folder a page asks the statistics or the gallery of: an allowed folder (check_dataset_path) holding
    a 'labels.json', whose resolved data folder is not excluded either.

    Args:
        path_text (str): The split folder.
        context (PanelContext): The context of the panel.

    Returns:
        Tuple[Path, Path]: The split folder and its 'labels.json'.

    Raises:
        PanelError: If the folder is refused or holds no 'labels.json' (404).
    """
    split_folder = check_dataset_path(path_text=path_text, context=context)
    labels_path = split_folder / "labels.json"
    if not labels_path.is_file():
        raise PanelError(message=f"No labels.json in {split_folder}: a split folder holds 'data/' and 'labels.json'.",
                         status=HTTPStatus.NOT_FOUND)
    if is_excluded_path(path=labels_path.resolve()) or is_excluded_path(path=(split_folder / "data").resolve()):
        raise PanelError(message=f"The split {split_folder} links to one of the excluded ImageNet folders.",
                         status=HTTPStatus.FORBIDDEN)
    return split_folder, labels_path


def get_cache_folder(context: PanelContext) -> Path:
    """
    Gives the folder of the state folder holding the statistics, gallery records and drawings of the splits, created
    when missing.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        Path: The cache folder.
    """
    cache_folder = context.state_folder / CACHE_FOLDER_NAME
    (cache_folder / "drawings").mkdir(parents=True, exist_ok=True)
    return cache_folder


def build_cache_key(labels_path: Path) -> str:
    """
    Names the cache files of a split after its resolved 'labels.json', so that two names of one split (a link) share
    their statistics.

    Args:
        labels_path (Path): The 'labels.json' of the split.

    Returns:
        str: The first 20 characters of the SHA-1 of the resolved path.
    """
    return hashlib.sha1(string=str(labels_path.resolve()).encode(encoding="utf-8")).hexdigest()[:20]


def build_cache_paths(cache_folder: Path, cache_key: str) -> Dict[str, Path]:
    """
    Gives the cache files of a split: its statistics, its gallery records, the progress of the computation running
    and the failure of the last one.

    Args:
        cache_folder (Path): The cache folder (get_cache_folder).
        cache_key (str): The key of the split (build_cache_key).

    Returns:
        Dict[str, Path]: 'statistics', 'gallery', 'progress' and 'failure'.
    """
    return {"statistics": cache_folder / f"{cache_key}_statistics.json",
            "gallery": cache_folder / f"{cache_key}_gallery.pickle",
            "progress": cache_folder / f"{cache_key}_progress.json",
            "failure": cache_folder / f"{cache_key}_failure.json"}


def write_file_atomically(path: Path, content: bytes) -> None:
    """
    Writes a cache file through a partial file renamed at the end, so that a reader never sees half of it and an
    interrupted computation leaves the previous file.

    Args:
        path (Path): The file.
        content (bytes): Its content.
    """
    partial_path = path.with_name(f"{path.name}.partial")
    partial_path.write_bytes(data=content)
    os.replace(src=partial_path, dst=path)


def write_progress(progress_path: Path, phase: str, fraction: Optional[float]) -> None:
    """
    Records the step a statistics computation is at, read by the page every second whether the computation runs in a
    thread of the panel or in its own process.

    Args:
        progress_path (Path): The progress file of the split.
        phase (str): The step, e.g. "Reading labels.json".
        fraction (Optional[float]): The share of the step done, None when unknown (the parse of the manifest).
    """
    write_file_atomically(path=progress_path, content=json.dumps(obj={"phase": phase, "fraction": fraction,
                                                                      "time": time.time()}).encode(encoding="utf-8"))


def read_manifest_identity(labels_path: Path) -> Dict[str, Any]:
    """
    Reads what identifies the content of a manifest for its cache: its size and modification time, a rewritten
    manifest being computed again.

    Args:
        labels_path (Path): The 'labels.json' of the split.

    Returns:
        Dict[str, Any]: 'labels_size' (bytes), 'labels_modified' (Unix time) and 'labels_modified_nanoseconds'.
    """
    labels_status = labels_path.stat()
    return {"labels_size": labels_status.st_size, "labels_modified": labels_status.st_mtime,
            "labels_modified_nanoseconds": labels_status.st_mtime_ns}


def read_cached_statistics(cache_paths: Dict[str, Path], labels_path: Path) -> Optional[Dict[str, Any]]:
    """
    Reads the cached statistics of a split when they were computed on the current manifest (same size and
    modification time) by the current code (STATISTICS_VERSION), None otherwise.

    Args:
        cache_paths (Dict[str, Path]): The cache files of the split (build_cache_paths).
        labels_path (Path): The 'labels.json' of the split.

    Returns:
        Optional[Dict[str, Any]]: The statistics, or None when missing or out of date.
    """
    if not cache_paths["statistics"].is_file():
        return None
    statistics = json.loads(cache_paths["statistics"].read_text())
    identity = read_manifest_identity(labels_path=labels_path)
    if "version" not in statistics or (statistics["labels_size"], statistics["labels_modified_nanoseconds"],
                                       statistics["version"]) != (identity["labels_size"],
                                                                  identity["labels_modified_nanoseconds"],
                                                                  STATISTICS_VERSION):
        return None
    return statistics


def read_data_settings(configuration_path: Path) -> Dict[str, Any]:
    """
    Reads the data settings of a launch file or of the configuration of a run: its task, its three split folders and
    its label mapping, their '${NAME}' placeholders replaced by the values of '.env', kept until the file or '.env'
    changes, so that the list of the datasets reads each file once.

    Args:
        configuration_path (Path): The configuration file.

    Returns:
        Dict[str, Any]: 'task', 'splits' (the folder of every split name of DATA_RECORD_SPLITS, None when not set) and
            'label_mapping' ('mode' and 'mapping_file_path').

    Raises:
        KeyError: If the file lacks one of these settings.
        yaml.YAMLError: If the file is not valid YAML.
        ConfigurationError: If a placeholder cannot be replaced (no '.env', a variable missing from it).
    """
    environment_file_path = environment_paths.ENVIRONMENT_FILE_PATH
    modification_time = (configuration_path.stat().st_mtime,
                         environment_file_path.stat().st_mtime if environment_file_path.is_file() else None)
    cached_settings = CONFIGURATION_SETTINGS_CACHE.get(str(configuration_path))
    if cached_settings is not None and cached_settings[0] == modification_time:
        return cached_settings[1]

    # Settings read with their keys, a missing one naming itself in the error, once the placeholders are replaced
    configuration = yaml.safe_load(configuration_path.read_text(errors="replace"))
    expand_configuration_paths(configuration=configuration, strict=True)
    experiment_configuration = configuration["ExperimentConfiguration"]
    label_mapping = configuration["Data"]["label_mapping"]
    settings = {"task": experiment_configuration["task"],
                "splits": {split_name: experiment_configuration[folder_key]
                           for split_name, folder_key in DATA_RECORD_SPLITS.items()},
                "label_mapping": {"mode": label_mapping["mode"],
                                  "mapping_file_path": label_mapping["mapping_file_path"]}}
    CONFIGURATION_SETTINGS_CACHE[str(configuration_path)] = (modification_time, settings)
    return settings


def read_picked_splits(context: PanelContext) -> List[str]:
    """
    Reads the split folders opened from the path picker of the page, listed with the splits of the configurations.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        List[str]: The split folders, most recent first.
    """
    picked_path = get_cache_folder(context=context) / PICKED_SPLITS_FILE_NAME
    return json.loads(picked_path.read_text()) if picked_path.is_file() else []


def collect_split_references(context: PanelContext, refresh: bool) -> Dict[str, Any]:
    """
    Gathers the split folders named by the launch files of the repository and by the runs of the experiments folders,
    each with the files naming it (kind, path, split name, task and label mapping), the splits in the excluded ImageNet
    folders being only counted and the files that cannot be read listed with their error.

    Args:
        context (PanelContext): The context of the panel.
        refresh (bool): Search the experiments folders for runs again.

    Returns:
        Dict[str, Any]: 'references' (the referencing files of every split folder), 'excluded_references' (the count of
            references to the excluded folders) and 'unreadable' (path and error of every file that cannot be read).
    """
    sources = [("configuration", Path(launch_file["path"]), launch_file["name"])
               for launch_file in list_launch_files(repository_root=context.repository_root)]
    sources += [("run", Path(run["run_folder"]) / RUN_CONFIGURATION_FILE_NAME, run["run_name"])
                for run in list_runs(context=context, refresh=refresh)]
    references: Dict[str, List[Dict[str, Any]]] = {}
    excluded_references, unreadable = 0, []
    for kind, configuration_path, name in sources:
        # Data settings of the file, a file that cannot be read being listed instead
        try:
            settings = read_data_settings(configuration_path=configuration_path)
        except (OSError, KeyError, TypeError, yaml.YAMLError, ConfigurationError) as error:
            unreadable.append({"kind": kind, "path": str(configuration_path),
                               "error": f"{type(error).__name__}: {error}"})
            continue

        # Every split it names, the excluded ones only counted, the mapping file left out when excluded
        mapping_file_path = settings["label_mapping"]["mapping_file_path"]
        if mapping_file_path and is_excluded_path(path=Path(mapping_file_path)):
            mapping_file_path = None
        for split_name, folder in settings["splits"].items():
            if not folder:
                continue
            split_folder = Path(os.path.abspath(Path(folder).expanduser()))
            if is_excluded_path(path=split_folder):
                excluded_references += 1
                continue
            references.setdefault(str(split_folder), []).append({
                "kind": kind, "path": str(configuration_path), "name": name, "split_name": split_name,
                "task": settings["task"], "label_mapping_mode": settings["label_mapping"]["mode"],
                "mapping_file_path": mapping_file_path})
    return {"references": references, "excluded_references": excluded_references, "unreadable": unreadable}


def describe_split(split_folder: Path, references: List[Dict[str, Any]], cache_folder: Path) -> Dict[str, Any]:
    """
    Describes one split for the list of the datasets: whether its 'labels.json' exists, its size and date, and the
    number of samples of its cached statistics when they are up to date.

    Args:
        split_folder (Path): The split folder.
        references (List[Dict[str, Any]]): The files naming it.
        cache_folder (Path): The cache folder of the panel.

    Returns:
        Dict[str, Any]: 'split_folder', 'split_name' (the folder name), 'exists', 'labels_size', 'labels_modified',
            'has_data_folder', 'samples' (None without statistics), 'tasks' and 'references'.
    """
    labels_path = split_folder / "labels.json"
    description = {"split_folder": str(split_folder), "split_name": split_folder.name, "exists": labels_path.is_file(),
                   "labels_size": None, "labels_modified": None, "has_data_folder": (split_folder / "data").is_dir(),
                   "samples": None, "sample_unit": None, "references": references,
                   "tasks": sorted({reference["task"] for reference in references})}
    if description["exists"]:
        description.update({key: value for key, value in read_manifest_identity(labels_path=labels_path).items()
                            if key in ["labels_size", "labels_modified"]})
        statistics = read_cached_statistics(cache_paths=build_cache_paths(
            cache_folder=cache_folder, cache_key=build_cache_key(labels_path=labels_path)), labels_path=labels_path)
        if statistics is not None:
            description["samples"] = statistics["counts"][0]["value"]
            description["sample_unit"] = statistics["counts"][0]["label"]
            if not description["tasks"]:
                description["tasks"] = [statistics["inferred_task"]]
    return description


def route_list_datasets(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the datasets of the machine for the datasets page: every split folder named by the launch files, the runs
    and the path picker, grouped by dataset folder (the parent of the splits) with the tasks naming them, the splits in
    the excluded ImageNet folders being left out and counted.

    Args:
        request (PanelRequest): The request, with 'refresh=1' to search the experiments folders for runs again.

    Returns:
        Dict[str, Any]: 'datasets' (dataset folder, tasks, label mapping files, splits, and the launch files and runs
            naming them), 'excluded_folders', 'excluded_references', 'unreadable' and 'picked_splits'.
    """
    context = request.context
    cache_folder = get_cache_folder(context=context)
    collected = collect_split_references(context=context, refresh=request.query.get("refresh") == "1")
    references = collected["references"]

    # Splits opened from the path picker, kept when still allowed
    picked_splits = [split_text for split_text in read_picked_splits(context=context)
                     if not is_excluded_path(path=Path(split_text))]
    for split_text in picked_splits:
        references.setdefault(split_text, [])

    # One entry per dataset folder, its splits in the order train, validation, test, then by name
    datasets: Dict[str, Dict[str, Any]] = {}
    split_order = {split_name: order for order, split_name in enumerate(DATA_RECORD_SPLITS)}
    for split_text, split_references in sorted(references.items()):
        split_folder = Path(split_text)
        split = describe_split(split_folder=split_folder, references=split_references, cache_folder=cache_folder)
        split["picked"] = split_text in picked_splits
        dataset = datasets.setdefault(str(split_folder.parent), {"dataset_folder": str(split_folder.parent),
                                                                "name": split_folder.parent.name, "tasks": set(),
                                                                "mapping_files": set(), "splits": [],
                                                                "configurations": set(), "runs": set()})
        dataset["splits"].append(split)
        dataset["tasks"].update(split["tasks"])
        dataset["mapping_files"].update(reference["mapping_file_path"] for reference in split_references
                                        if reference["mapping_file_path"])
        dataset["configurations"].update(reference["path"] for reference in split_references
                                         if reference["kind"] == "configuration")
        dataset["runs"].update(reference["path"] for reference in split_references if reference["kind"] == "run")
    for dataset in datasets.values():
        dataset["splits"].sort(key=lambda split: (split_order.get(split["split_name"], len(split_order)),
                                                  split["split_name"]))
        dataset["tasks"] = sorted(dataset["tasks"]) or ["unknown"]
        dataset["mapping_files"] = sorted(dataset["mapping_files"])
        dataset["configuration_count"], dataset["run_count"] = len(dataset["configurations"]), len(dataset["runs"])
        dataset["configurations"], dataset["runs"] = sorted(dataset["configurations"]), sorted(dataset["runs"])
        dataset["exists"] = any(split["exists"] for split in dataset["splits"])
    return {"datasets": sorted(datasets.values(), key=lambda dataset: dataset["dataset_folder"]),
            "excluded_folders": [str(folder) for folder in EXCLUDED_DATASET_FOLDERS],
            "excluded_references": collected["excluded_references"], "unreadable": collected["unreadable"],
            "picked_splits": picked_splits}


def route_picked_splits(request: PanelRequest) -> Dict[str, Any]:
    """
    Adds a split folder opened from the path picker to the list of the datasets ('add'), or takes it out ('remove').

    Args:
        request (PanelRequest): The POST request, with 'action' and 'split'.

    Returns:
        Dict[str, Any]: 'picked_splits', most recent first.

    Raises:
        PanelError: If the split is refused (check_split_folder) or the action unknown.
    """
    action = request.require_body(name="action")
    split_text = str(request.require_body(name="split"))
    picked_splits = read_picked_splits(context=request.context)
    if action == "add":
        split_folder, _ = check_split_folder(path_text=split_text, context=request.context)
        picked_splits = [str(split_folder)] + [picked for picked in picked_splits if picked != str(split_folder)]
    elif action == "remove":
        picked_splits = [picked for picked in picked_splits if picked != split_text]
    else:
        raise PanelError(message=f"Unknown action '{action}', expected add or remove.")
    picked_path = get_cache_folder(context=request.context) / PICKED_SPLITS_FILE_NAME
    write_file_atomically(path=picked_path, content=json.dumps(obj=picked_splits[:MAXIMUM_PICKED_SPLITS],
                                                               indent=1).encode(encoding="utf-8"))
    return {"picked_splits": picked_splits[:MAXIMUM_PICKED_SPLITS]}


def detect_manifest_format(labels: Dict[str, Any]) -> str:
    """
    Gives the format of a manifest by its list of samples, the formats of data_record.list_manifest_images: the COCO
    'images' of the detection tasks, the 'samples' of the classification, segmentation and self-supervised tasks, the
    'sequences' of the sequence tasks and the 'pairs' of the sequence comparison.

    Args:
        labels (Dict[str, Any]): The parsed manifest.

    Returns:
        str: "images", "samples", "sequences" or "pairs".

    Raises:
        ValueError: If the manifest has none of these lists.
    """
    for manifest_format in ["images", "samples", "sequences", "pairs"]:
        if manifest_format in labels:
            return manifest_format
    raise ValueError(f"The labels file has none of the 'images', 'samples', 'sequences' or 'pairs' lists of the "
                     f"framework, its keys are {sorted(labels)}.")


def infer_manifest_task(labels: Dict[str, Any], manifest_format: str) -> str:
    """
    Guesses the task a manifest is written for from the keys of its samples, shown when no configuration names the
    split: keypoints or segmentations of the COCO objects, masks or several categories of the samples, per-frame
    categories of the sequences (frame selection when a category is named 'unselected').

    Args:
        labels (Dict[str, Any]): The parsed manifest.
        manifest_format (str): Its format (detect_manifest_format).

    Returns:
        str: A task name of the repository, or "multi_label_classification" and "self_supervised" for samples with
            several categories or none.
    """
    if manifest_format == "images":
        if any("keypoints" in annotation for annotation in labels["annotations"]):
            return "keypoint_detection"
        if any("segmentation" in annotation for annotation in labels["annotations"]):
            return "instance_segmentation"
        return "object_detection"
    if manifest_format == "samples":
        if any("mask_file_name" in sample for sample in labels["samples"]):
            return "semantic_segmentation"
        if any("category_ids" in sample for sample in labels["samples"]):
            return "multi_label_classification"
        if any("category_id" in sample for sample in labels["samples"]):
            return "classification"
        return "self_supervised"
    if manifest_format == "sequences":
        if any("frame_category_ids" in sequence for sequence in labels["sequences"]):
            category_names = {category["name"] for category in labels["categories"]}
            return "frame_selection" if "unselected" in category_names else "sequence_labelling"
        return "sequence_classification"
    return "sequence_comparison"


def draw_sample_indices(number_items: int, sample_size: int, seed: int) -> List[int]:
    """
    Draws the indices of the items measured on a sample (image files, objects, masks), every item when there are fewer,
    in increasing order so that the files are read in the order of the manifest.

    Args:
        number_items (int): The number of items.
        sample_size (int): The number of items measured at most.
        seed (int): The seed of the draw.

    Returns:
        List[int]: The sorted indices.
    """
    if number_items <= sample_size:
        return list(range(number_items))
    return sorted(random.Random(seed).sample(population=range(number_items), k=sample_size))


def format_count(count: int) -> str:
    """
    Writes a count with its digits grouped by three, as the consoles of the repository write them ("6 656 000"), for
    the texts of the statistics.

    Args:
        count (int): The count.

    Returns:
        str: The grouped digits.
    """
    return f"{count:,}".replace(",", " ")


def describe_measured_share(measured: int, total: int, unit: str) -> str:
    """
    Writes how many items a statistic was measured on, shown under every histogram so that a sampled statistic says
    so.

    Args:
        measured (int): The items measured.
        total (int): The items of the split.
        unit (str): Their name in the plural, e.g. "images".

    Returns:
        str: "all 5 000 images" or "a random sample of 2 000 of 512 000 images".
    """
    if measured >= total:
        return f"all {format_count(count=total)} {unit}"
    return f"a random sample of {format_count(count=measured)} of {format_count(count=total)} {unit}"


def build_integer_bars(values: List[int]) -> List[Dict[str, Any]]:
    """
    Counts integer values (objects per image, frames per sequence, keypoints per object) into the bars of a histogram:
    one bar per value from the smallest to the largest when they fit in MAXIMUM_INTEGER_BARS, otherwise ranges of
    equal width.

    Args:
        values (List[int]): The values.

    Returns:
        List[Dict[str, Any]]: The 'label' and 'value' (count) of every bar, empty without values.
    """
    if not values:
        return []
    value_counts = Counter(values)
    smallest_value, largest_value = min(value_counts), max(value_counts)

    # One bar per value when they fit
    if largest_value - smallest_value + 1 <= MAXIMUM_INTEGER_BARS:
        return [{"label": str(value), "value": value_counts[value]}
                for value in range(smallest_value, largest_value + 1)]

    # Ranges of equal width otherwise, the last one ending at the largest value
    range_width = -(-(largest_value - smallest_value + 1) // MAXIMUM_INTEGER_BARS)
    bars = []
    for range_start in range(smallest_value, largest_value + 1, range_width):
        range_end = min(range_start + range_width - 1, largest_value)
        bars.append({"label": f"{range_start}-{range_end}",
                     "value": sum(value_counts[value] for value in range(range_start, range_end + 1)
                                  if value in value_counts)})
    return bars


def build_binned_bars(values: np.ndarray, edges: List[float], labels: List[str]) -> List[Dict[str, Any]]:
    """
    Counts continuous values (aspect ratios, area shares) into fixed bins, the lower edge of a bin included, the values
    beyond the last edge counted in the last bin.

    Args:
        values (np.ndarray): The values.
        edges (List[float]): The edges of the bins, one more than the labels.
        labels (List[str]): The label of every bin.

    Returns:
        List[Dict[str, Any]]: The 'label' and 'value' (count) of every bin.
    """
    bin_indices = np.clip(np.digitize(x=values, bins=np.asarray(edges[1:-1])), a_min=0, a_max=len(labels) - 1)
    bin_counts = np.bincount(bin_indices, minlength=len(labels)) if len(values) else np.zeros(len(labels), dtype=int)
    return [{"label": label, "value": int(count)} for label, count in zip(labels, bin_counts.tolist(), strict=True)]


def build_size_rows(sizes: Counter, total: int) -> List[List[Any]]:
    """
    Lists the most frequent image sizes for the 'Image sizes' table, the other sizes summed in a last row.

    Args:
        sizes (Counter): The count of every (width, height).
        total (int): The number of images measured.

    Returns:
        List[List[Any]]: The rows 'width x height', count and share of the images.
    """
    rows = [[f"{width} x {height}", count, count / total] for (width, height), count in
            sizes.most_common(MAXIMUM_IMAGE_SIZE_ROWS)]
    other_count = total - sum(row[1] for row in rows)
    if other_count > 0:
        rows.append([f"{len(sizes) - len(rows)} other sizes", other_count, other_count / total])
    return rows


def measure_image_files(data_folder: Path, image_files: List[str], expected_sizes: Optional[List[Tuple[int, int]]],
                        unit: str) -> Dict[str, Any]:
    """
    Reads the size of a random sample of the image files of a split from their headers (without decoding them), for
    the 'Image sizes' table of the manifests that do not give the sizes, and checks that the files exist and, for the
    COCO manifests, that their size is the one the manifest gives.

    Args:
        data_folder (Path): The 'data' folder of the split.
        image_files (List[str]): The image files of the sample, relative to the data folder.
        expected_sizes (Optional[List[Tuple[int, int]]]): The (width, height) the manifest gives every file, None when
            it gives none.
        unit (str): The name of the files in the plural, "images" or "frames".

    Returns:
        Dict[str, Any]: 'sizes' (Counter of (width, height)), 'missing', 'unreadable' and 'size_mismatches' (counts),
            and 'examples' (up to 5 files missing, unreadable or of another size).
    """
    sizes, missing, unreadable, size_mismatches, examples = Counter(), 0, 0, 0, []
    for file_index, image_file in enumerate(image_files):
        image_path = data_folder / image_file
        try:
            with Image.open(fp=image_path) as image:
                width, height = image.size
        except FileNotFoundError:
            missing += 1
            examples.append(f"missing: {image_file}")
            continue
        except (UnidentifiedImageError, OSError) as error:
            unreadable += 1
            examples.append(f"unreadable: {image_file} ({type(error).__name__})")
            continue
        sizes[(width, height)] += 1
        if expected_sizes is not None and expected_sizes[file_index] != (width, height):
            size_mismatches += 1
            examples.append(f"{image_file} is {width} x {height}, the manifest gives "
                            f"{expected_sizes[file_index][0]} x {expected_sizes[file_index][1]}")
    return {"sizes": sizes, "missing": missing, "unreadable": unreadable, "size_mismatches": size_mismatches,
            "examples": examples[:5], "unit": unit}


def compute_mask_area(segmentation: Any) -> float:
    """
    Gives the area in pixels of the mask of a COCO object for the mask coverage histograms: the object runs of a run
    length encoding (the odd positions of its counts, decoded by decode_compressed_counts when compressed) or the area
    of its polygon parts (shoelace formula, parts summed).

    Args:
        segmentation (Any): The 'segmentation' of the annotation, a list of polygon parts or a run length encoding.

    Returns:
        float: The area in squared pixels of the original image.
    """
    # Run length encoding: the runs alternate background and object pixels, the object runs at the odd positions
    if isinstance(segmentation, dict):
        counts = segmentation["counts"]
        if isinstance(counts, str):
            counts = decode_compressed_counts(compressed_counts=counts)
        return float(np.asarray(a=counts, dtype=np.int64)[1::2].sum())

    # Polygon parts: the area enclosed by every part of at least three vertices
    area = 0.0
    for polygon in segmentation:
        if len(polygon) < 6 or len(polygon) % 2 != 0:
            continue
        vertices = np.asarray(a=polygon, dtype=np.float64).reshape(-1, 2)
        area += 0.5 * abs(float(np.dot(vertices[:, 0], np.roll(vertices[:, 1], -1)) -
                                np.dot(vertices[:, 1], np.roll(vertices[:, 0], -1))))
    return area


def read_annotation_box(annotation: Dict[str, Any]) -> Optional[List[float]]:
    """
    Gives the [x1, y1, x2, y2] box of a COCO object in pixels of its original image, from its 'bbox' or, without one
    (instance segmentation), from its 'segmentation' (compute_segmentation_bounding_box), as the COCO dataset reads it.

    Args:
        annotation (Dict[str, Any]): The annotation.

    Returns:
        Optional[List[float]]: The box, None for an object with neither.
    """
    if "bbox" in annotation:
        x_minimum, y_minimum, width, height = annotation["bbox"]
        return [x_minimum, y_minimum, x_minimum + width, y_minimum + height]
    if "segmentation" in annotation and annotation["segmentation"]:
        return compute_segmentation_bounding_box(segmentation=annotation["segmentation"])
    return None


def summarize_coco_manifest(labels: Dict[str, Any], split_folder: Path, inferred_task: str,
                            report_progress: Callable[[str, Optional[float]], None]) -> Dict[str, Any]:
    """
    Measures a COCO manifest of the object detection, instance segmentation and keypoint detection: the objects per
    image (every image), the object sizes on the side of the box as a share of the side of the image (the five sizes
    of the detection evaluation, object_sizes.py) and the box aspect ratios on a sample of images, the mask areas on a
    smaller sample, the labelled, hidden and unlabelled keypoints of every category, the image sizes given by the
    manifest, and a sample of the image files read to check them.

    Args:
        labels (Dict[str, Any]): The parsed manifest.
        split_folder (Path): The split folder.
        inferred_task (str): The task guessed from the manifest (infer_manifest_task).
        report_progress (Callable[[str, Optional[float]], None]): Records the step of the computation.

    Returns:
        Dict[str, Any]: 'counts', 'histograms', 'tables', 'checks', 'file_check', and the gallery inputs
            'record_categories' (the categories of every image) and 'annotations_by_image'.
    """
    images, annotations = labels["images"], labels["annotations"]
    category_identifiers = {category["id"] for category in labels["categories"]}

    # Objects of every image, in the order of the manifest
    report_progress(phase="Grouping the objects by image", fraction=0.0)
    annotations_by_image: Dict[Any, List[Dict[str, Any]]] = {}
    for annotation_index, annotation in enumerate(annotations):
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)
        if annotation_index % 500000 == 0:
            report_progress(phase="Grouping the objects by image",
                            fraction=annotation_index / max(len(annotations), 1))
    objects_per_image = [len(annotations_by_image.get(image["id"], [])) for image in images]
    duplicated_identifiers = len(images) - len({image["id"] for image in images})
    unknown_category_objects = sum(annotation["category_id"] not in category_identifiers for annotation in annotations)
    orphan_objects = len(annotations) - sum(objects_per_image)

    # Boxes of the objects of a sample of images, measured on their original image
    report_progress(phase="Measuring the boxes", fraction=0.0)
    measured_images = draw_sample_indices(number_items=len(images), sample_size=OBJECT_SAMPLE_IMAGES, seed=SAMPLE_SEED)
    boxes, image_areas, missing_boxes, images_without_size = [], [], 0, 0
    for measured_count, image_index in enumerate(measured_images):
        image = images[image_index]
        if "width" not in image or "height" not in image:
            images_without_size += 1
            continue
        for annotation in annotations_by_image.get(image["id"], []):
            box = read_annotation_box(annotation=annotation)
            if box is None:
                missing_boxes += 1
                continue
            boxes.append(box)
            image_areas.append(float(image["width"] * image["height"]))
        if measured_count % 5000 == 0:
            report_progress(phase="Measuring the boxes", fraction=measured_count / max(len(measured_images), 1))
    box_tensor = torch.tensor(data=boxes, dtype=torch.float64).reshape(-1, 4)
    box_areas = compute_box_areas(boxes=box_tensor)
    side_shares = compute_side_shares(areas=box_areas, image_areas=torch.tensor(data=image_areas,
                                                                                dtype=torch.float64)) \
        if len(boxes) else torch.zeros(size=(0,), dtype=torch.float64)
    box_widths = (box_tensor[:, 2] - box_tensor[:, 0]).numpy()
    box_heights = (box_tensor[:, 3] - box_tensor[:, 1]).numpy()
    zero_area_boxes = int((box_areas <= 0).sum())
    positive_boxes = (box_widths > 0) & (box_heights > 0)
    measured_text = describe_measured_share(measured=len(measured_images), total=len(images), unit="images")

    # Histograms of the objects per image and of the box sizes and aspect ratios
    histograms = [
        {"title": "Objects per image", "unit": "images", "bars": build_integer_bars(values=objects_per_image),
         "measured": describe_measured_share(measured=len(images), total=len(images), unit="images")},
        {"title": "Object size: box side as a share of the image side", "unit": "objects",
         "bars": [{"label": f"{OBJECT_SIZE_NAMES[object_size]} ({describe_object_size_side_shares(object_size)})",
                   "value": int(is_in_object_size(side_shares=side_shares, object_size=object_size).sum())}
                  for object_size in OBJECT_SIZE_SIDE_SHARES],
         "measured": f"the {format_count(count=len(boxes))} objects of {measured_text}",
         "note": "The sizes of the detection evaluation: the square root of the box area over the square root of the "
                 "image area, each size doubling the side of the previous one."},
        {"title": "Box aspect ratio (height / width)", "unit": "objects",
         "bars": build_binned_bars(values=box_heights[positive_boxes] / box_widths[positive_boxes],
                                   edges=ASPECT_RATIO_EDGES, labels=ASPECT_RATIO_LABELS),
         "measured": f"the {format_count(count=int(positive_boxes.sum()))} boxes with an area of "
                     f"{measured_text}",
         "note": "Height over width, as the anchor aspect ratios of the configurations."}]

    # Mask areas of the objects of a smaller sample, against their box and against their image
    if inferred_task == "instance_segmentation":
        report_progress(phase="Measuring the masks", fraction=0.0)
        mask_images = draw_sample_indices(number_items=len(images), sample_size=MASK_SAMPLE_IMAGES,
                                          seed=SAMPLE_SEED + 1)
        box_shares, image_coverages = [], []
        for measured_count, image_index in enumerate(mask_images):
            image = images[image_index]
            if "width" not in image or "height" not in image:
                continue
            image_mask_area = 0.0
            for annotation in annotations_by_image.get(image["id"], []):
                if "segmentation" not in annotation or not annotation["segmentation"]:
                    continue
                mask_area = compute_mask_area(segmentation=annotation["segmentation"])
                box = read_annotation_box(annotation=annotation)
                box_area = (box[2] - box[0]) * (box[3] - box[1])
                if box_area > 0:
                    box_shares.append(mask_area / box_area)
                image_mask_area += mask_area
            image_coverages.append(image_mask_area / float(image["width"] * image["height"]))
            if measured_count % 500 == 0:
                report_progress(phase="Measuring the masks", fraction=measured_count / max(len(mask_images), 1))
        mask_text = describe_measured_share(measured=len(mask_images), total=len(images), unit="images")
        histograms += [
            {"title": "Mask area as a share of its box", "unit": "objects",
             "bars": build_binned_bars(values=np.asarray(box_shares), edges=SHARE_EDGES, labels=SHARE_LABELS),
             "measured": f"the {format_count(count=len(box_shares))} objects of {mask_text}"},
            {"title": "Image covered by the masks (mask areas summed over the image area)", "unit": "images",
             "bars": build_binned_bars(values=np.asarray(image_coverages), edges=SHARE_EDGES, labels=SHARE_LABELS),
             "measured": mask_text, "note": "Overlapping masks count twice; 100 % and above fall in the last bar."}]

    # Keypoints of every category: visible, hidden and unlabelled, and the labelled keypoints of every object
    tables = []
    checks = []
    if inferred_task == "keypoint_detection":
        report_progress(phase="Counting the keypoints", fraction=None)
        keypoint_names = {category["id"]: category["keypoints"] for category in labels["categories"]
                          if "keypoints" in category and category["keypoints"]}
        category_names = {category["id"]: category["name"] for category in labels["categories"]}
        visibility_counts: Dict[Any, np.ndarray] = {category_identifier: np.zeros(shape=(len(names), 3), dtype=np.int64)
                                                    for category_identifier, names in keypoint_names.items()}
        labelled_per_object, mismatched_objects = [], 0
        for annotation in annotations:
            if "keypoints" not in annotation or annotation["category_id"] not in keypoint_names:
                continue
            visibilities = np.asarray(a=annotation["keypoints"], dtype=np.float64).reshape(-1, 3)[:, 2].astype(int)
            if len(visibilities) != len(keypoint_names[annotation["category_id"]]):
                mismatched_objects += 1
                continue
            visibility_counts[annotation["category_id"]][np.arange(len(visibilities)),
                                                         np.clip(visibilities, a_min=0, a_max=2)] += 1
            labelled_per_object.append(int((visibilities > 0).sum()))
        histograms.append({"title": "Labelled keypoints per object", "unit": "objects",
                           "bars": build_integer_bars(values=labelled_per_object),
                           "measured": describe_measured_share(measured=len(labelled_per_object),
                                                               total=len(labelled_per_object),
                                                               unit="objects of the categories with keypoints"),
                           "note": "Objects without labelled keypoint are left out of the keypoint training."})
        tables.append({"title": "Keypoints of every category", "columns": ["Category", "Keypoint", "Visible (v = 2)",
                                                                            "Hidden (v = 1)", "Unlabelled (v = 0)"],
                       "rows": [[category_names[category_identifier], keypoint_name, int(counts[2]), int(counts[1]),
                                 int(counts[0])]
                                for category_identifier, category_counts in visibility_counts.items()
                                for keypoint_name, counts in zip(keypoint_names[category_identifier],
                                                                 category_counts, strict=True)],
                       "note": "Counted on every object."})
        checks.append({"label": "Objects whose keypoint count differs from their category", "value": mismatched_objects,
                       "warning": mismatched_objects > 0})

    # Image sizes given by the manifest, then a sample of the image files read to check them
    report_progress(phase="Reading a sample of the image files", fraction=None)
    sized_images = [image for image in images if "width" in image and "height" in image]
    tables.append({"title": "Image sizes (from the manifest)", "columns": ["Width x height", "Images", "Share"],
                   "rows": build_size_rows(sizes=Counter((image["width"], image["height"]) for image in sized_images),
                                           total=max(len(sized_images), 1)),
                   "share_columns": [2], "note": f"{format_count(count=len(sized_images))} images give their size."})
    file_sample = draw_sample_indices(number_items=len(images), sample_size=IMAGE_FILE_SAMPLE_SIZE,
                                      seed=SAMPLE_SEED + 2)
    file_check = measure_image_files(data_folder=split_folder / "data",
                                     image_files=[images[image_index]["file_name"] for image_index in file_sample],
                                     expected_sizes=[(images[image_index]["width"], images[image_index]["height"])
                                                     if "width" in images[image_index] else None
                                                     for image_index in file_sample], unit="images")

    # Checks of the manifest
    checks += [{"label": "Images without objects", "value": objects_per_image.count(0), "warning": False},
               {"label": "Objects of a category the manifest does not list", "value": unknown_category_objects,
                "warning": unknown_category_objects > 0},
               {"label": "Objects of an image the manifest does not list", "value": orphan_objects,
                "warning": orphan_objects > 0},
               {"label": "Images sharing their identifier with another", "value": duplicated_identifiers,
                "warning": duplicated_identifiers > 0},
               {"label": "Images without width or height", "value": len(images) - len(sized_images),
                "warning": len(images) > len(sized_images)},
               {"label": "Measured objects without box nor segmentation", "value": missing_boxes,
                "warning": missing_boxes > 0},
               {"label": "Measured boxes without area", "value": zero_area_boxes, "warning": zero_area_boxes > 0}]
    counts = [{"label": "Images", "value": len(images)}, {"label": "Objects", "value": len(annotations)},
              {"label": "Categories", "value": len(labels["categories"])},
              {"label": "Objects per image", "value": round(len(annotations) / max(len(images), 1), 2)}]
    return {"counts": counts, "histograms": histograms, "tables": tables, "checks": checks, "file_check": file_check,
            "record_categories": [sorted({annotation["category_id"]
                                          for annotation in annotations_by_image.get(image["id"], [])})
                                  for image in images],
            "annotations_by_image": annotations_by_image}


def summarize_sample_manifest(labels: Dict[str, Any], split_folder: Path, inferred_task: str,
                              report_progress: Callable[[str, Optional[float]], None]) -> Dict[str, Any]:
    """
    Measures a manifest of samples of the classification, multi-label classification, semantic segmentation and
    self-supervised tasks: the labelled samples, the classes per image of the multi-label manifests, the groups of the
    grouped batches, the pixels of every category in a sample of the segmentation masks, and the image sizes of a
    sample of the image files.

    Args:
        labels (Dict[str, Any]): The parsed manifest.
        split_folder (Path): The split folder.
        inferred_task (str): The task guessed from the manifest (infer_manifest_task).
        report_progress (Callable[[str, Optional[float]], None]): Records the step of the computation.

    Returns:
        Dict[str, Any]: 'counts', 'histograms', 'tables', 'checks', 'file_check', 'record_categories' and
            'annotations_by_image' (None).
    """
    samples = labels["samples"]
    record_categories = [sample["category_ids"] if "category_ids" in sample else
                         [sample["category_id"]] if "category_id" in sample else [] for sample in samples]
    labelled_samples = sum(len(categories) > 0 for categories in record_categories)
    histograms, tables, checks = [], [], []

    # Classes of every image of the multi-label and segmentation manifests
    if inferred_task in ["multi_label_classification", "semantic_segmentation"]:
        histograms.append({"title": "Categories per image", "unit": "images",
                           "bars": build_integer_bars(values=[len(categories) for categories in record_categories]),
                           "measured": describe_measured_share(measured=len(samples), total=len(samples),
                                                               unit="images")})

    # Groups of the samples read by the grouped batches (same camera, site or device type)
    group_values: Dict[str, set] = {}
    group_samples: Counter = Counter()
    for sample in samples:
        if "groups" in sample:
            for group_key, group_value in sample["groups"].items():
                group_values.setdefault(group_key, set()).add(str(group_value))
                group_samples[group_key] += 1
    if group_values:
        tables.append({"title": "Groups of the samples (Data.grouped_batches)",
                       "columns": ["Group", "Distinct values", "Samples with it"],
                       "rows": [[group_key, len(values), group_samples[group_key]]
                                for group_key, values in sorted(group_values.items())]})

    # Pixels of every category over a sample of the segmentation masks, and the share of every mask covered
    if inferred_task == "semantic_segmentation":
        report_progress(phase="Reading a sample of the masks", fraction=0.0)
        mask_sample = draw_sample_indices(number_items=len(samples), sample_size=SEGMENTATION_MASK_SAMPLE_SIZE,
                                          seed=SAMPLE_SEED + 1)
        value_counts = np.zeros(shape=(IGNORED_MASK_VALUE + 1,), dtype=np.int64)
        mask_coverages, unreadable_masks = [], 0
        for measured_count, sample_index in enumerate(mask_sample):
            mask = cv2.imread(filename=str(split_folder / "masks" / samples[sample_index]["mask_file_name"]),
                              flags=cv2.IMREAD_UNCHANGED)
            if mask is None or mask.ndim != 2 or mask.dtype != np.uint8:
                unreadable_masks += 1
                continue
            mask_counts = np.bincount(mask.ravel(), minlength=IGNORED_MASK_VALUE + 1)
            value_counts += mask_counts
            labelled_pixels = mask.size - mask_counts[IGNORED_MASK_VALUE]
            mask_coverages.append(float(mask_counts[1:IGNORED_MASK_VALUE].sum()) / max(labelled_pixels, 1))
            report_progress(phase="Reading a sample of the masks",
                            fraction=measured_count / max(len(mask_sample), 1))
        category_names = {category["id"]: category["name"] for category in labels["categories"]}
        total_pixels = max(int(value_counts.sum()), 1)
        mask_text = describe_measured_share(measured=len(mask_sample), total=len(samples), unit="masks")
        histograms += [
            {"title": "Pixels of every mask value", "unit": "pixels", "percent": True,
             "bars": [{"label": "background (0)", "value": int(value_counts[0]) / total_pixels}] +
                     [{"label": f"{category_names[value] if value in category_names else 'unlisted'} ({value})",
                       "value": int(value_counts[value]) / total_pixels}
                      for value in range(1, IGNORED_MASK_VALUE) if value_counts[value] > 0] +
                     [{"label": f"unlabelled ({IGNORED_MASK_VALUE})",
                       "value": int(value_counts[IGNORED_MASK_VALUE]) / total_pixels}],
             "measured": mask_text, "note": "Share of all the pixels of the masks read."},
            {"title": "Labelled pixels of a mask covered by a category", "unit": "masks",
             "bars": build_binned_bars(values=np.asarray(mask_coverages), edges=SHARE_EDGES, labels=SHARE_LABELS),
             "measured": mask_text}]
        checks.append({"label": "Masks of the sample that cannot be read as single-channel uint8 images",
                       "value": unreadable_masks, "warning": unreadable_masks > 0})

    # Image sizes and existence of a sample of the image files
    report_progress(phase="Reading a sample of the image files", fraction=None)
    file_sample = draw_sample_indices(number_items=len(samples), sample_size=IMAGE_FILE_SAMPLE_SIZE,
                                      seed=SAMPLE_SEED + 2)
    file_check = measure_image_files(data_folder=split_folder / "data",
                                     image_files=[samples[sample_index]["file_name"] for sample_index in file_sample],
                                     expected_sizes=None, unit="images")
    checks.append({"label": "Samples without category", "value": len(samples) - labelled_samples,
                   "warning": inferred_task not in ["self_supervised", "semantic_segmentation"] and
                   labelled_samples < len(samples)})
    counts = [{"label": "Images", "value": len(samples)}, {"label": "Labelled images", "value": labelled_samples},
              {"label": "Categories", "value": len(labels["categories"])}]
    return {"counts": counts, "histograms": histograms, "tables": tables, "checks": checks, "file_check": file_check,
            "record_categories": [sorted(set(categories)) for categories in record_categories],
            "annotations_by_image": None}


def summarize_sequence_manifest(labels: Dict[str, Any], split_folder: Path, inferred_task: str,
                                report_progress: Callable[[str, Optional[float]], None]) -> Dict[str, Any]:
    """
    Measures a manifest of sequences of the sequence classification, sequence labelling and frame selection: the frames
    per sequence, the sequences whose per-frame categories do not match their frames (which stops a launch), and the
    frame sizes of a sample of the frame files.

    Args:
        labels (Dict[str, Any]): The parsed manifest.
        split_folder (Path): The split folder.
        inferred_task (str): The task guessed from the manifest (infer_manifest_task).
        report_progress (Callable[[str, Optional[float]], None]): Records the step of the computation.

    Returns:
        Dict[str, Any]: 'counts', 'histograms', 'tables', 'checks', 'file_check', 'record_categories' and
            'annotations_by_image' (None).
    """
    sequences = labels["sequences"]
    lengths = [len(sequence["frames"]) for sequence in sequences]
    mismatched_sequences = sum("frame_category_ids" in sequence and
                               len(sequence["frame_category_ids"]) != len(sequence["frames"]) for sequence in sequences)
    histograms = [{"title": "Frames per sequence", "unit": "sequences", "bars": build_integer_bars(values=lengths),
                   "measured": describe_measured_share(measured=len(sequences), total=len(sequences),
                                                       unit="sequences"),
                   "note": "A sequence longer than Data.sequence_settings.maximum_sequence_length is left out."}]
    if inferred_task in ["sequence_labelling", "frame_selection"]:
        segment_counts = [1 + sum(first != second for first, second in zip(sequence["frame_category_ids"],
                                                                           sequence["frame_category_ids"][1:]))
                          for sequence in sequences if sequence["frame_category_ids"]]
        histograms.append({"title": "Segments per sequence (runs of frames of one category)", "unit": "sequences",
                           "bars": build_integer_bars(values=segment_counts),
                           "measured": describe_measured_share(measured=len(segment_counts), total=len(sequences),
                                                               unit="sequences")})

    # Sizes and existence of a sample of the frame files
    report_progress(phase="Reading a sample of the frame files", fraction=None)
    frame_files = list_manifest_images(labels=labels)
    file_sample = draw_sample_indices(number_items=len(frame_files), sample_size=IMAGE_FILE_SAMPLE_SIZE,
                                      seed=SAMPLE_SEED + 2)
    file_check = measure_image_files(data_folder=split_folder / "data",
                                     image_files=[frame_files[frame_index] for frame_index in file_sample],
                                     expected_sizes=None, unit="frames")
    checks = [{"label": "Sequences without frames", "value": lengths.count(0), "warning": 0 in lengths},
              {"label": "Sequences whose frame categories do not match their frames", "value": mismatched_sequences,
               "warning": mismatched_sequences > 0}]
    counts = [{"label": "Sequences", "value": len(sequences)}, {"label": "Frames", "value": len(frame_files)},
              {"label": "Categories", "value": len(labels["categories"])},
              {"label": "Frames per sequence", "value": round(len(frame_files) / max(len(sequences), 1), 2)}]
    return {"counts": counts, "histograms": histograms, "tables": [], "checks": checks, "file_check": file_check,
            "record_categories": [sorted(set(sequence["frame_category_ids"])) if "frame_category_ids" in sequence
                                  else [sequence["category_id"]] if "category_id" in sequence else []
                                  for sequence in sequences],
            "annotations_by_image": None}


def summarize_pair_manifest(labels: Dict[str, Any], split_folder: Path, inferred_task: str,
                            report_progress: Callable[[str, Optional[float]], None]) -> Dict[str, Any]:
    """
    Measures a manifest of sequence pairs of the sequence comparison: the frames of the before and after members, the
    pairs with an empty member, and the frame sizes of a sample of the frame files.

    Args:
        labels (Dict[str, Any]): The parsed manifest.
        split_folder (Path): The split folder.
        inferred_task (str): The task guessed from the manifest, "sequence_comparison".
        report_progress (Callable[[str, Optional[float]], None]): Records the step of the computation.

    Returns:
        Dict[str, Any]: 'counts', 'histograms', 'tables', 'checks', 'file_check', 'record_categories' and
            'annotations_by_image' (None).
    """
    pairs = labels["pairs"]
    histograms = [{"title": f"Frames of the {member_name} member", "unit": "pairs",
                   "bars": build_integer_bars(values=[len(pair[member_name]) for pair in pairs]),
                   "measured": describe_measured_share(measured=len(pairs), total=len(pairs), unit="pairs")}
                  for member_name in PAIR_MEMBERS]

    # Sizes and existence of a sample of the frame files
    report_progress(phase="Reading a sample of the frame files", fraction=None)
    frame_files = list_manifest_images(labels=labels)
    file_sample = draw_sample_indices(number_items=len(frame_files), sample_size=IMAGE_FILE_SAMPLE_SIZE,
                                      seed=SAMPLE_SEED + 2)
    file_check = measure_image_files(data_folder=split_folder / "data",
                                     image_files=[frame_files[frame_index] for frame_index in file_sample],
                                     expected_sizes=None, unit="frames")
    empty_members = sum(min(len(pair[member_name]) for member_name in PAIR_MEMBERS) == 0 for pair in pairs)
    checks = [{"label": "Pairs with a member without frames", "value": empty_members, "warning": empty_members > 0}]
    counts = [{"label": "Pairs", "value": len(pairs)}, {"label": "Frames", "value": len(frame_files)},
              {"label": "Categories", "value": len(labels["categories"])}]
    return {"counts": counts, "histograms": histograms, "tables": [], "checks": checks, "file_check": file_check,
            "record_categories": [[pair["category_id"]] if "category_id" in pair else [] for pair in pairs],
            "annotations_by_image": None}


# Measurement of every manifest format
FORMAT_SUMMARIZERS = {"images": summarize_coco_manifest, "samples": summarize_sample_manifest,
                      "sequences": summarize_sequence_manifest, "pairs": summarize_pair_manifest}


def build_gallery_record(labels: Dict[str, Any], manifest_format: str, position: int,
                         annotations_by_image: Optional[Dict[Any, List[Dict[str, Any]]]]) -> Dict[str, Any]:
    """
    Gives the record of one sample kept for the gallery, the unit the gallery draws: a COCO image with its objects (as
    the COCO dataset packs its image records), a sample, a sequence or a pair of the manifest.

    Args:
        labels (Dict[str, Any]): The parsed manifest.
        manifest_format (str): Its format (detect_manifest_format).
        position (int): The position of the sample in the list of the manifest.
        annotations_by_image (Optional[Dict[Any, List[Dict[str, Any]]]]): The objects of every image identifier of a
            COCO manifest, None for the other formats.

    Returns:
        Dict[str, Any]: The record, {'image', 'annotations'} for a COCO image.
    """
    if manifest_format == "images":
        image = labels["images"][position]
        return {"image": image, "annotations": annotations_by_image[image["id"]]
                if image["id"] in annotations_by_image else []}
    return labels[manifest_format][position]


def select_gallery_positions(record_categories: List[List[Any]], keep_all: bool) -> List[int]:
    """
    Chooses the records of a split kept for the gallery: every record of a small manifest, otherwise the first records,
    up to GALLERY_RECORDS_PER_CATEGORY records holding every category (so that the gallery filtered by a rare class
    still shows some) and GALLERY_RANDOM_RECORDS random ones, at most GALLERY_MAXIMUM_RECORDS, in the order of the
    manifest.

    Args:
        record_categories (List[List[Any]]): The categories of every record, in the order of the manifest.
        keep_all (bool): Keep every record.

    Returns:
        List[int]: The kept positions in the manifest, sorted.
    """
    number_records = len(record_categories)
    if keep_all or number_records <= GALLERY_FIRST_RECORDS:
        return list(range(number_records))

    # The first records, their categories counted
    kept_positions = set(range(GALLERY_FIRST_RECORDS))
    category_counts: Counter = Counter(category for position in kept_positions
                                       for category in record_categories[position])

    # Records in a random order: kept while they bring a category seen too little, or to complete the random ones
    random_kept = 0
    for position in random.Random(SAMPLE_SEED).sample(population=range(number_records), k=number_records):
        if len(kept_positions) >= GALLERY_MAXIMUM_RECORDS:
            break
        if position in kept_positions:
            continue
        brings_category = any(category_counts[category] < GALLERY_RECORDS_PER_CATEGORY
                              for category in record_categories[position])
        if brings_category or random_kept < GALLERY_RANDOM_RECORDS:
            kept_positions.add(position)
            category_counts.update(record_categories[position])
            random_kept += 0 if brings_category else 1
    return sorted(kept_positions)


def compute_split_statistics(split_folder: str, cache_folder: str, cache_key: str) -> None:
    """
    Computes the statistics and the gallery records of a split and writes them into the cache of the panel, run in a
    thread of the panel for a small manifest or as the target of a separate process for a large one (its memory going
    back to the system when it ends). The manifest is parsed with read_manifest of the data loaders, the class counts
    are those of the record of the data of a run (count_manifest_classes, every category counted as itself), and every
    format is measured by its summarizer (FORMAT_SUMMARIZERS). The progress is written for the page, and a failure is
    written with its traceback and printed in the console of the panel.

    Args:
        split_folder (str): The split folder, holding 'labels.json' and 'data/'.
        cache_folder (str): The cache folder of the panel.
        cache_key (str): The key of the split (build_cache_key).
    """
    cache_paths = build_cache_paths(cache_folder=Path(cache_folder), cache_key=cache_key)
    labels_path = Path(split_folder) / "labels.json"
    started = time.time()
    try:
        # Manifest parsed, its identity read before so that a manifest rewritten meanwhile is computed again
        identity = read_manifest_identity(labels_path=labels_path)
        write_progress(progress_path=cache_paths["progress"], phase="Reading labels.json", fraction=None)
        labels = read_manifest(labels_path=labels_path)
        manifest_format = detect_manifest_format(labels=labels)
        inferred_task = infer_manifest_task(labels=labels, manifest_format=manifest_format)

        # Count of every unit of every category, as the record of the data of a run counts its classes
        write_progress(progress_path=cache_paths["progress"], phase="Counting the categories", fraction=None)
        category_identifiers = {category["id"]: category["id"] for category in labels["categories"]}
        class_counts = count_manifest_classes(labels=labels, category_classes=category_identifiers)
        class_units = sorted(class_counts, key=lambda unit: CLASS_UNIT_ORDER.index(unit)
                             if unit in CLASS_UNIT_ORDER else len(CLASS_UNIT_ORDER))

        # Measures of the format
        summary = FORMAT_SUMMARIZERS[manifest_format](
            labels=labels, split_folder=Path(split_folder), inferred_task=inferred_task,
            report_progress=functools.partial(write_progress, progress_path=cache_paths["progress"]))
        file_check = summary["file_check"]
        file_sizes = file_check["sizes"]
        measured_files = sum(file_sizes.values())
        tables = summary["tables"]
        if manifest_format != "images":
            tables.append({"title": f"{file_check['unit'][:-1].capitalize()} sizes (read from the files)",
                           "columns": ["Width x height", file_check["unit"].capitalize(), "Share"],
                           "rows": build_size_rows(sizes=file_sizes, total=max(measured_files, 1)),
                           "share_columns": [2],
                           "note": f"Read from {measured_files} {file_check['unit']} drawn at random."})
        checks = summary["checks"] + [
            {"label": f"Missing {file_check['unit']} among {IMAGE_FILE_SAMPLE_SIZE} drawn at random",
             "value": file_check["missing"], "warning": file_check["missing"] > 0},
            {"label": f"Unreadable {file_check['unit']} among {IMAGE_FILE_SAMPLE_SIZE} drawn at random",
             "value": file_check["unreadable"], "warning": file_check["unreadable"] > 0}]
        if manifest_format == "images":
            checks.append({"label": f"Images of another size than the manifest gives, among "
                                    f"{IMAGE_FILE_SAMPLE_SIZE} drawn at random",
                           "value": file_check["size_mismatches"], "warning": file_check["size_mismatches"] > 0})

        # Gallery records: the records kept, packed as the datasets pack theirs, with their categories
        write_progress(progress_path=cache_paths["progress"], phase="Choosing the gallery samples", fraction=None)
        record_categories = summary["record_categories"]
        keep_all = identity["labels_size"] <= FULL_GALLERY_MANIFEST_BYTES
        gallery_positions = select_gallery_positions(record_categories=record_categories, keep_all=keep_all)
        gallery_records = SerializedRecords(records=(build_gallery_record(
            labels=labels, manifest_format=manifest_format, position=position,
            annotations_by_image=summary["annotations_by_image"]) for position in gallery_positions))
        unit = summary["counts"][0]["label"].lower()
        selection = (f"all {format_count(count=len(record_categories))} {unit}"
                     if len(gallery_positions) == len(record_categories) else
                     f"{format_count(count=len(gallery_positions))} of {format_count(count=len(record_categories))} "
                     f"{unit}: the first "
                     f"{GALLERY_FIRST_RECORDS}, up to {GALLERY_RECORDS_PER_CATEGORY} holding every category and "
                     f"random ones")
        gallery = {"format": manifest_format, "inferred_task": inferred_task, "categories": labels["categories"],
                   "positions": gallery_positions,
                   "record_categories": [record_categories[position] for position in gallery_positions],
                   "records": gallery_records, "total": len(record_categories), "selection": selection}

        # Statistics written last, their presence telling the page that the gallery is ready too
        statistics = {"version": STATISTICS_VERSION, "split_folder": split_folder, "labels_path": str(labels_path),
                      **identity,
                      "format": manifest_format, "inferred_task": inferred_task,
                      "description": labels["info"]["description"] if "info" in labels and isinstance(
                          labels["info"], dict) and "description" in labels["info"] else None,
                      "computed": time.time(), "computation_seconds": round(time.time() - started, 1),
                      "counts": summary["counts"],
                      "categories": [{key: category[key] for key in ["id", "name", "keypoints", "skeleton"]
                                      if key in category} for category in labels["categories"]],
                      "class_units": class_units,
                      "class_counts": {class_unit: {str(category_identifier): count for category_identifier, count
                                                    in class_counts[class_unit].items()}
                                       for class_unit in class_units},
                      "histograms": summary["histograms"], "tables": tables, "checks": checks,
                      "file_examples": file_check["examples"],
                      "gallery": {"records": len(gallery_positions), "total": len(record_categories),
                                  "selection": selection}}
        write_file_atomically(path=cache_paths["gallery"], content=pickle.dumps(obj=gallery,
                                                                                protocol=pickle.HIGHEST_PROTOCOL))
        write_file_atomically(path=cache_paths["statistics"], content=json.dumps(obj=statistics).encode(
            encoding="utf-8"))
        cache_paths["failure"].unlink(missing_ok=True)
    except Exception as error:
        # The failure kept for the page with its traceback, and printed in the console of the panel
        error_text = "".join(traceback.format_exception(error))
        print(f"The statistics of {split_folder} failed:\n{error_text}", flush=True)
        write_file_atomically(path=cache_paths["failure"], content=json.dumps(obj={
            "error": f"{type(error).__name__}: {error}", "traceback": error_text, "time": time.time(),
            **read_manifest_identity(labels_path=labels_path)}).encode(encoding="utf-8"))
    finally:
        cache_paths["progress"].unlink(missing_ok=True)


def run_statistics_in_thread(split_folder: str, cache_folder: str, cache_key: str) -> None:
    """
    Computes the statistics of a small manifest in a thread of the panel, then gives the memory of the parsed manifest
    back to the system.

    Args:
        split_folder (str): The split folder.
        cache_folder (str): The cache folder of the panel.
        cache_key (str): The key of the split.
    """
    try:
        compute_split_statistics(split_folder=split_folder, cache_folder=cache_folder, cache_key=cache_key)
    finally:
        with COMPUTATIONS_LOCK:
            RUNNING_COMPUTATIONS.pop(cache_key, None)
        release_freed_heap_memory()


def run_statistics_in_process(split_folder: str, cache_folder: str, cache_key: str) -> None:
    """
    Computes the statistics of a large manifest in a separate Python process started fresh (spawn), waited for by a
    thread of the panel, so that the memory of the parse goes back to the system when it ends; a process killed without
    writing its failure (out of memory) is recorded as failed with its exit code.

    Args:
        split_folder (str): The split folder.
        cache_folder (str): The cache folder of the panel.
        cache_key (str): The key of the split.
    """
    cache_paths = build_cache_paths(cache_folder=Path(cache_folder), cache_key=cache_key)
    try:
        process = multiprocessing.get_context(method="spawn").Process(
            target=compute_split_statistics, kwargs={"split_folder": split_folder, "cache_folder": cache_folder,
                                                     "cache_key": cache_key}, daemon=True)
        process.start()
        with COMPUTATIONS_LOCK:
            RUNNING_COMPUTATIONS[cache_key]["process_identifier"] = process.pid
        process.join()

        # A process ended by a signal writes nothing: its exit code is recorded instead
        if process.exitcode != 0 and not cache_paths["failure"].is_file():
            write_file_atomically(path=cache_paths["failure"], content=json.dumps(obj={
                "error": f"The statistics process ended with the exit code {process.exitcode} (a negative code is the "
                         f"signal that stopped it, -9 when the system ran out of memory).", "traceback": None,
                "time": time.time(), **read_manifest_identity(labels_path=Path(split_folder) / "labels.json")
            }).encode(encoding="utf-8"))
    finally:
        cache_paths["progress"].unlink(missing_ok=True)
        with COMPUTATIONS_LOCK:
            RUNNING_COMPUTATIONS.pop(cache_key, None)


def estimate_statistics_gigabytes(labels_size: int) -> float:
    """
    Estimates the memory the statistics of a manifest take while computed: the parsed manifest (MANIFEST_MEMORY_FACTOR
    times its file) and the process computing them.

    Args:
        labels_size (int): The size of 'labels.json' in bytes.

    Returns:
        float: The memory in gigabytes.
    """
    return MANIFEST_MEMORY_FACTOR * labels_size / BYTES_PER_GIGABYTE + STATISTICS_PROCESS_GIGABYTES


def start_statistics_computation(context: PanelContext, split_folder: Path, labels_path: Path, cache_key: str) -> None:
    """
    Starts the statistics of a split: in a thread of the panel for a manifest up to IN_PROCESS_MANIFEST_BYTES, in a
    separate process above, refused when the estimated memory would leave less available memory than the margin of
    the training queue, so that the trainings running never lose their memory to the page.

    Args:
        context (PanelContext): The context of the panel.
        split_folder (Path): The split folder.
        labels_path (Path): Its 'labels.json'.
        cache_key (str): Its cache key.

    Raises:
        PanelError: If another large manifest is being computed, or the memory is short (409).
    """
    labels_size = labels_path.stat().st_size
    cache_folder = get_cache_folder(context=context)
    in_thread = labels_size <= IN_PROCESS_MANIFEST_BYTES
    with COMPUTATIONS_LOCK:
        if cache_key in RUNNING_COMPUTATIONS:
            return

        # A large manifest computed alone, and only with the memory to spare
        if not in_thread:
            running_processes = [computation["split_folder"] for computation in RUNNING_COMPUTATIONS.values()
                                 if not computation["in_thread"]]
            if running_processes:
                raise PanelError(message=f"The statistics of {running_processes[0]} are being computed; a large "
                                         f"manifest is computed alone. Try again when they are ready.",
                                 status=HTTPStatus.CONFLICT)
            margin_gigabytes = float(get_job_manager(context=context).read_settings()[
                "minimum_available_memory_gigabytes"])
            available_gigabytes = read_memory_status()["available_gigabytes"]
            needed_gigabytes = estimate_statistics_gigabytes(labels_size=labels_size)
            if available_gigabytes - needed_gigabytes < margin_gigabytes:
                raise PanelError(message=f"The statistics of this manifest take about {needed_gigabytes:.1f} GB, "
                                         f"which would leave {available_gigabytes - needed_gigabytes:.1f} GB of the "
                                         f"{available_gigabytes:.1f} GB available, under the margin of "
                                         f"{margin_gigabytes:.0f} GB kept for the trainings.",
                                 status=HTTPStatus.CONFLICT)

        # The previous statistics and failure forgotten, the progress started, the computation launched
        cache_paths = build_cache_paths(cache_folder=cache_folder, cache_key=cache_key)
        cache_paths["statistics"].unlink(missing_ok=True)
        cache_paths["failure"].unlink(missing_ok=True)
        write_progress(progress_path=cache_paths["progress"], phase="Starting", fraction=None)
        RUNNING_COMPUTATIONS[cache_key] = {"split_folder": str(split_folder), "started": time.time(),
                                           "in_thread": in_thread, "process_identifier": None}
        worker = threading.Thread(target=run_statistics_in_thread if in_thread else run_statistics_in_process,
                                  kwargs={"split_folder": str(split_folder), "cache_folder": str(cache_folder),
                                          "cache_key": cache_key}, daemon=True)
        worker.start()


def route_split_statistics(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the statistics of a split and where their computation is: 'ready' with the statistics, 'computing' with
    its step, 'failed' with the error, 'needs_confirmation' for a manifest above CONFIRMATION_MANIFEST_BYTES (with the
    memory it would take), or 'not_computed'. With 'start=1', a missing computation starts (a large one only with
    'confirmed=1'); with 'recompute=1' too, the cached statistics are computed again.

    Args:
        request (PanelRequest): The request, with 'split' and the optional 'start', 'confirmed' and 'recompute'.

    Returns:
        Dict[str, Any]: 'status', 'split_folder', 'dataset_folder', the manifest identity, 'in_thread' (computed by
            the panel rather than a separate process), 'estimated_gigabytes', and 'statistics', 'progress' or 'error'.
    """
    context = request.context
    split_folder, labels_path = check_split_folder(path_text=request.require_query(name="split"), context=context)
    cache_key = build_cache_key(labels_path=labels_path)
    cache_paths = build_cache_paths(cache_folder=get_cache_folder(context=context), cache_key=cache_key)
    identity = read_manifest_identity(labels_path=labels_path)
    answer = {"split_folder": str(split_folder), "dataset_folder": str(split_folder.parent),
              "labels_path": str(labels_path), **identity, "in_thread": identity["labels_size"]
              <= IN_PROCESS_MANIFEST_BYTES, "estimated_gigabytes": round(estimate_statistics_gigabytes(
                  labels_size=identity["labels_size"]), 1)}
    with COMPUTATIONS_LOCK:
        running = cache_key in RUNNING_COMPUTATIONS
    start = request.query.get("start") == "1"
    recompute = start and request.query.get("recompute") == "1"

    # Statistics up to date unless computed again, then a computation in progress, then the last failure
    statistics = None if running or recompute else read_cached_statistics(cache_paths=cache_paths,
                                                                          labels_path=labels_path)
    if statistics is not None:
        return {**answer, "status": "ready", "statistics": statistics}
    if not running and cache_paths["failure"].is_file() and not start:
        failure = json.loads(cache_paths["failure"].read_text())
        if failure["labels_modified_nanoseconds"] == identity["labels_modified_nanoseconds"]:
            return {**answer, "status": "failed", "error": failure["error"], "traceback": failure["traceback"]}

    # A computation started when asked, a large manifest only once confirmed
    if not running and start:
        if identity["labels_size"] > CONFIRMATION_MANIFEST_BYTES and request.query.get("confirmed") != "1":
            return {**answer, "status": "needs_confirmation",
                    "available_gigabytes": round(read_memory_status()["available_gigabytes"], 1)}
        start_statistics_computation(context=context, split_folder=split_folder, labels_path=labels_path,
                                     cache_key=cache_key)
        running = True
    if running:
        # The progress file, removed by the computation when it ends, may go between two reads
        try:
            progress = json.loads(cache_paths["progress"].read_text())
        except FileNotFoundError:
            progress = None
        with COMPUTATIONS_LOCK:
            computation = RUNNING_COMPUTATIONS.get(cache_key)
        return {**answer, "status": "computing", "progress": progress,
                "started": computation["started"] if computation else None}
    return {**answer, "status": "not_computed",
            "needs_confirmation": identity["labels_size"] > CONFIRMATION_MANIFEST_BYTES}


def route_split_description(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers what the page shows above the statistics of a split: whether it exists, its folders, the other splits of
    its dataset, the launch files and runs naming it and the label mapping files they use.

    Args:
        request (PanelRequest): The request, with 'split'.

    Returns:
        Dict[str, Any]: 'split_folder', 'dataset_folder', 'exists', 'has_data_folder', 'has_masks_folder',
            'labels_size', 'labels_modified', 'references', 'tasks', 'mapping_files' and 'sibling_splits'.
    """
    context = request.context
    split_folder = check_dataset_path(path_text=request.require_query(name="split"), context=context)
    references = collect_split_references(context=context, refresh=False)["references"]
    split_references = references.get(str(split_folder), [])
    description = describe_split(split_folder=split_folder, references=split_references,
                                 cache_folder=get_cache_folder(context=context))

    # Mapping files of the configurations naming the split, then the one of its dataset folder
    mapping_files = list(dict.fromkeys(reference["mapping_file_path"] for reference in split_references
                                       if reference["mapping_file_path"]))
    dataset_mapping = split_folder.parent / "label_mapping.json"
    if dataset_mapping.is_file() and str(dataset_mapping) not in mapping_files:
        mapping_files.append(str(dataset_mapping))

    # Other splits of the dataset: the folders next to it holding a manifest, and those named by configurations
    sibling_splits = set(folder for folder in references if Path(folder).parent == split_folder.parent)
    if split_folder.parent.is_dir() and not is_excluded_path(path=split_folder.parent):
        sibling_splits.update(str(entry) for entry in split_folder.parent.iterdir()
                              if entry.is_dir() and (entry / "labels.json").is_file())
    sibling_splits.discard(str(split_folder))
    return {**description, "dataset_folder": str(split_folder.parent),
            "has_masks_folder": (split_folder / "masks").is_dir(), "mapping_files": mapping_files,
            "sibling_splits": sorted(sibling_splits)}


def load_gallery(context: PanelContext, split_text: str) -> Tuple[Path, Dict[str, Any]]:
    """
    Gives the gallery records of a split written by its statistics, kept in memory for the next pages of the gallery
    (the GALLERY_CACHE_ENTRIES most recently used splits) until its manifest changes.

    Args:
        context (PanelContext): The context of the panel.
        split_text (str): The split folder.

    Returns:
        Tuple[Path, Dict[str, Any]]: The split folder and its gallery ('format', 'categories', 'positions',
            'record_categories', 'records', 'total', 'selection', 'cache_key' and 'file_modified', the time the gallery
            file was written, which names its drawings).

    Raises:
        PanelError: If the statistics of the split are not computed on its current manifest (409).
    """
    split_folder, labels_path = check_split_folder(path_text=split_text, context=context)
    cache_key = build_cache_key(labels_path=labels_path)
    cache_paths = build_cache_paths(cache_folder=get_cache_folder(context=context), cache_key=cache_key)
    if read_cached_statistics(cache_paths=cache_paths, labels_path=labels_path) is None:
        raise PanelError(message="The statistics of the split are not computed yet: the gallery is built with them.",
                         status=HTTPStatus.CONFLICT)
    modification_time = cache_paths["gallery"].stat().st_mtime_ns
    with GALLERY_LOCK:
        cached_gallery = GALLERY_CACHE.get(cache_key)
        if cached_gallery is not None and cached_gallery["file_modified"] == modification_time:
            GALLERY_CACHE.move_to_end(key=cache_key)
            return split_folder, cached_gallery["gallery"]
    with open(file=cache_paths["gallery"], mode="rb") as gallery_file:
        gallery = pickle.load(file=gallery_file)
    gallery["cache_key"], gallery["file_modified"] = cache_key, modification_time
    with GALLERY_LOCK:
        GALLERY_CACHE[cache_key] = {"file_modified": modification_time, "gallery": gallery}
        while len(GALLERY_CACHE) > GALLERY_CACHE_ENTRIES:
            GALLERY_CACHE.popitem(last=False)
    return split_folder, gallery


def name_category(category_identifier: Any, category_names: Dict[Any, str]) -> str:
    """
    Names a category of a gallery record for its caption, a category the manifest does not list being named by its
    identifier.

    Args:
        category_identifier (Any): The category identifier.
        category_names (Dict[Any, str]): The name of every listed category.

    Returns:
        str: The name.
    """
    return category_names[category_identifier] if category_identifier in category_names else \
        f"unlisted {category_identifier}"


def describe_gallery_record(record: Dict[str, Any], manifest_format: str,
                            category_names: Dict[Any, str]) -> Dict[str, Any]:
    """
    Describes one gallery record for the caption of its thumbnail: its file or sequence name, the names of its
    categories and its number of objects or frames.

    Args:
        record (Dict[str, Any]): The record (an image with its annotations, a sample, a sequence or a pair).
        manifest_format (str): The format of the manifest.
        category_names (Dict[Any, str]): The name of every category identifier.

    Returns:
        Dict[str, Any]: 'name', 'categories' (names, in order of appearance) and 'detail'.
    """
    # COCO image: its objects; sample: its category or categories; sequence: its class or the classes of its frames
    if manifest_format == "images":
        identifiers = [annotation["category_id"] for annotation in record["annotations"]]
        detail = f"{len(identifiers)} object{'s' if len(identifiers) != 1 else ''}"
        name = record["image"]["file_name"]
    elif manifest_format == "samples":
        identifiers = record["category_ids"] if "category_ids" in record else \
            [record["category_id"]] if "category_id" in record else []
        detail, name = "mask" if "mask_file_name" in record else "", record["file_name"]
    elif manifest_format == "sequences":
        identifiers = record["frame_category_ids"] if "frame_category_ids" in record else \
            [record["category_id"]] if "category_id" in record else []
        detail = f"{len(record['frames'])} frames"
        name = record["name"] if "name" in record else f"sequence {record['id']}"
    else:
        identifiers = [record["category_id"]] if "category_id" in record else []
        detail = " + ".join(f"{len(record[member_name])}" for member_name in PAIR_MEMBERS) + " frames"
        name = record["name"] if "name" in record else f"pair {record['id']}"
    names = [name_category(category_identifier=identifier, category_names=category_names) for identifier in identifiers]
    return {"name": name, "categories": list(dict.fromkeys(names)), "detail": detail}


def route_list_samples(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers one page of the gallery of a split: the records kept for the gallery, filtered by a category, in the
    order of the manifest ('first') or shuffled with a seed ('random'), each with its caption.

    Args:
        request (PanelRequest): The request, with 'split' and the optional 'category' (identifier, as text), 'order'
            ('first' or 'random'), 'seed', 'page' (from 0) and 'page_size'.

    Returns:
        Dict[str, Any]: 'format', 'inferred_task', 'total' (records of the split), 'gallery_records', 'selection',
            'filtered_count', 'page', 'page_size' and 'samples' (gallery position, manifest index, name, categories and
            detail).

    Raises:
        PanelError: If the order or a number is wrong.
    """
    split_folder, gallery = load_gallery(context=request.context, split_text=request.require_query(name="split"))
    order = request.query.get("order", "first")
    if order not in ["first", "random"]:
        raise PanelError(message=f"Unknown order '{order}', expected first or random.")
    try:
        page = max(0, int(request.query.get("page", "0")))
        page_size = min(MAXIMUM_PAGE_SIZE, max(1, int(request.query.get("page_size", "24"))))
        seed = int(request.query.get("seed", "0"))
    except ValueError as error:
        raise PanelError(message=f"Expected whole numbers for page, page_size and seed: {error}.") from error

    # Records holding the category, in the order asked
    category_text = request.query.get("category", "")
    category_names = {category["id"]: category["name"] for category in gallery["categories"]}
    shown_positions = [gallery_position for gallery_position, categories in enumerate(gallery["record_categories"])
                       if not category_text or category_text in [str(category) for category in categories]]
    if order == "random":
        shown_positions = random.Random(seed).sample(population=shown_positions, k=len(shown_positions))

    # Captions of the records of the page
    samples = []
    for gallery_position in shown_positions[page * page_size:(page + 1) * page_size]:
        record = gallery["records"][gallery_position]
        samples.append({"position": gallery_position, "index": gallery["positions"][gallery_position],
                        **describe_gallery_record(record=record, manifest_format=gallery["format"],
                                                  category_names=category_names)})
    return {"split_folder": str(split_folder), "format": gallery["format"], "inferred_task": gallery["inferred_task"],
            "total": gallery["total"], "gallery_records": len(gallery["positions"]), "selection": gallery["selection"],
            "filtered_count": len(shown_positions), "page": page, "page_size": page_size, "samples": samples,
            "drawing_version": f"{gallery['file_modified']}_{DRAWING_VERSION}"}


def build_category_colours(categories: List[Dict[str, Any]]) -> Tuple[Dict[Any, int], np.ndarray]:
    """
    Gives every category of a manifest a colour of the class colours of the segmentation and detection drawings
    (build_class_colours), by its rank among the categories, so that categories of large identifiers keep a small
    colour table and the same category keeps its colour on every sample of the split.

    Args:
        categories (List[Dict[str, Any]]): The categories of the manifest.

    Returns:
        Tuple[Dict[Any, int], np.ndarray]: The colour index of every category identifier (from 1, 0 being the
            background) and the [K + 1, 3] uint8 BGR colours.
    """
    colour_indices = {category["id"]: rank + 1 for rank, category in enumerate(categories)}
    return colour_indices, build_class_colours(number_classes=len(categories) + 1)


def colour_tuple(class_colours: np.ndarray, colour_index: int) -> Tuple[int, int, int]:
    """
    Turns a colour of the class colours into the integer BGR tuple the OpenCV drawings take.

    Args:
        class_colours (np.ndarray): The [K, 3] uint8 colours.
        colour_index (int): The colour index.

    Returns:
        Tuple[int, int, int]: The BGR colour.
    """
    return tuple(int(component) for component in class_colours[colour_index])


def choose_image_side(image: np.ndarray, size_name: str) -> int:
    """
    Gives the side of the square drawing of an image: THUMBNAIL_SIDE for the gallery, the longest side of the image
    within LARGE_SIDE_BOUNDS for the enlarged view.

    Args:
        image (np.ndarray): The image.
        size_name (str): "small" or "large".

    Returns:
        int: The side in pixels.
    """
    if size_name == "small":
        return THUMBNAIL_SIDE
    return int(min(max(max(image.shape[:2]), LARGE_SIDE_BOUNDS[0]), LARGE_SIDE_BOUNDS[1]))


def draw_coco_record(record: Dict[str, Any], data_folder: Path, categories: List[Dict[str, Any]], size_name: str,
                     inferred_task: str) -> np.ndarray:
    """
    Draws one image of a COCO manifest with its objects, the image resized and letterboxed as the loaders do
    (preprocess_image, the boxes, polygons and keypoints moved by preprocess_boxes, the masks built by
    build_instance_mask): the instance masks painted in the colour of their category (overlay_instance_masks), the
    boxes (add_bounding_boxes) and the keypoints with their skeleton (draw_keypoint_objects), the class names written
    on the enlarged drawing only.

    Args:
        record (Dict[str, Any]): The 'image' entry and its 'annotations'.
        data_folder (Path): The 'data' folder of the split.
        categories (List[Dict[str, Any]]): The categories of the manifest.
        size_name (str): "small" (thumbnail) or "large".
        inferred_task (str): The task of the manifest, the keypoint boxes being drawn thin and without names.

    Returns:
        np.ndarray: The [S, S, 3] uint8 BGR drawing.
    """
    image = read_image(image_path=data_folder / record["image"]["file_name"])
    image_height, image_width = image.shape[:2]
    image_side = choose_image_side(image=image, size_name=size_name)
    drawing = np.ascontiguousarray(preprocess_image(image=image, image_size=image_side, keep_ratio=True))
    colour_indices, class_colours = build_category_colours(categories=categories)
    category_names = {category["id"]: category["name"] for category in categories}
    annotations = [annotation for annotation in record["annotations"] if annotation["category_id"] in colour_indices]
    with_names = size_name == "large"

    # Instance masks in the colour of their category, with their contour
    segmented = [annotation for annotation in annotations
                 if "segmentation" in annotation and annotation["segmentation"]]
    if segmented:
        instance_masks = np.stack([build_instance_mask(segmentation=annotation["segmentation"], image_width=image_width,
                                                       image_height=image_height, image_size=image_side,
                                                       keep_ratio=True) for annotation in segmented])
        drawing = overlay_instance_masks(image=drawing, instance_masks=instance_masks,
                                         labels=np.array([colour_indices[annotation["category_id"]]
                                                          for annotation in segmented]), class_colours=class_colours)

    # Keypoints with the skeleton of their category, the COCO skeleton numbering the keypoints from 1
    keypoint_definitions = {colour_indices[category["id"]]: {
        "keypoints": category["keypoints"], "skeleton": [[first - 1, second - 1] for first, second in
                                                         (category["skeleton"] if "skeleton" in category else [])]}
        for category in categories if "keypoints" in category and category["keypoints"]}
    keypointed = [annotation for annotation in annotations if "keypoints" in annotation and
                  colour_indices[annotation["category_id"]] in keypoint_definitions]
    if keypointed:
        maximum_keypoints = max(len(definition["keypoints"]) for definition in keypoint_definitions.values())
        keypoints = np.zeros(shape=(len(keypointed), maximum_keypoints, 2), dtype=np.float32)
        visibilities = np.zeros(shape=(len(keypointed), maximum_keypoints), dtype=np.int64)
        for object_index, annotation in enumerate(keypointed):
            triplets = np.asarray(a=annotation["keypoints"], dtype=np.float32).reshape(-1, 3)
            number_keypoints = min(len(triplets), len(keypoint_definitions[colour_indices[annotation["category_id"]]][
                "keypoints"]))
            moved_keypoints = preprocess_boxes(bounding_boxes=[triplets[:number_keypoints, :2].reshape(-1).tolist()],
                                               image_width=image_width, image_height=image_height,
                                               image_size=image_side, keep_ratio=True)[0]
            keypoints[object_index, :number_keypoints] = np.asarray(a=moved_keypoints).reshape(-1, 2)
            visibilities[object_index, :number_keypoints] = triplets[:number_keypoints, 2]
        drawing = draw_keypoint_objects(image=drawing, keypoints=keypoints, visibilities=visibilities,
                                        labels=np.array([colour_indices[annotation["category_id"]]
                                                         for annotation in keypointed]),
                                        keypoint_categories=keypoint_definitions, class_colours=class_colours,
                                        captions=[category_names[annotation["category_id"]]
                                                  for annotation in keypointed] if with_names else None)

    # Boxes in the colour of their category, named on the enlarged drawing, thin for the masks and the keypoints
    thin_boxes = inferred_task in ["keypoint_detection", "instance_segmentation"]
    for annotation in annotations:
        box = read_annotation_box(annotation=annotation)
        if box is None:
            continue
        moved_box = preprocess_boxes(bounding_boxes=[box], image_width=image_width, image_height=image_height,
                                     image_size=image_side, keep_ratio=True)[0]
        add_bounding_boxes(bounding_boxes=np.asarray(a=moved_box), image=drawing, input_image_size=image_side,
                           color=colour_tuple(class_colours=class_colours,
                                              colour_index=colour_indices[annotation["category_id"]]),
                           captions=[category_names[annotation["category_id"]]]
                           if with_names and inferred_task != "keypoint_detection" else None,
                           thickness=1 if thin_boxes else 2)
    return drawing


def draw_sample_record(record: Dict[str, Any], split_folder: Path, categories: List[Dict[str, Any]],
                       size_name: str) -> np.ndarray:
    """
    Draws one sample of a classification, segmentation or self-supervised manifest, resized and letterboxed as the
    loaders do: the class mask of a segmentation sample painted over its image (overlay_segmentation_mask, the mask
    values turned into colours by build_class_lookup_table, the unlabelled pixels grayed) and the names of the
    categories of the sample in a caption bar (add_caption_bar).

    Args:
        record (Dict[str, Any]): The sample.
        split_folder (Path): The split folder, holding 'data/' and 'masks/'.
        categories (List[Dict[str, Any]]): The categories of the manifest.
        size_name (str): "small" (thumbnail) or "large".

    Returns:
        np.ndarray: The [S (+ 24), S, 3] uint8 BGR drawing.

    Raises:
        ValueError: If the mask cannot be read as a single-channel uint8 image.
    """
    image = read_image(image_path=split_folder / "data" / record["file_name"])
    image_side = choose_image_side(image=image, size_name=size_name)
    drawing = np.ascontiguousarray(preprocess_image(image=image, image_size=image_side, keep_ratio=True))
    colour_indices, class_colours = build_category_colours(categories=categories)
    category_names = {category["id"]: category["name"] for category in categories}

    # Class mask resized like the image, its values turned into colour indices, 255 staying unlabelled
    if "mask_file_name" in record:
        mask_path = split_folder / "masks" / record["mask_file_name"]
        mask = cv2.imread(filename=str(mask_path), flags=cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 2 or mask.dtype != np.uint8:
            raise ValueError(f"The mask must be a single-channel uint8 image: {mask_path}")
        resized_mask = preprocess_image(image=mask, image_size=image_side, keep_ratio=True,
                                        interpolation=cv2.INTER_NEAREST_EXACT, padding_value=0)
        lookup_table = build_class_lookup_table(label_mode="multi_class", label_dictionary=colour_indices)
        drawing = overlay_segmentation_mask(image=drawing, class_map=lookup_table[resized_mask],
                                            class_colours=class_colours)
        return drawing

    # Categories of a classification sample written above it
    identifiers = record["category_ids"] if "category_ids" in record else \
        [record["category_id"]] if "category_id" in record else []
    caption = ", ".join(category_names[identifier] if identifier in category_names else f"unlisted {identifier}"
                        for identifier in identifiers) or "no category"
    return add_caption_bar(image=drawing, caption=caption)


def draw_frame_strip(frame_files: List[str], data_folder: Path, frame_captions: Optional[List[str]],
                     size_name: str) -> np.ndarray:
    """
    Draws the frames of a sequence or of a pair member as a numbered grid of FRAMES_PER_ROW frames per row, read and
    resized as the sequence loaders read them (read_sequence_frames) and laid out by the frame grid of the input
    viewer of the sequence trainers (build_frame_grid), at most MAXIMUM_DRAWN_FRAMES frames.

    Args:
        frame_files (List[str]): The frames, relative to the data folder.
        data_folder (Path): The 'data' folder of the split.
        frame_captions (Optional[List[str]]): The category written on every frame, None for none.
        size_name (str): "small" or "large", the side of every frame (FRAME_SIDES).

    Returns:
        np.ndarray: The [H, W, 3] uint8 BGR grid, a gray band for a member without frames.
    """
    drawn_files = frame_files[:MAXIMUM_DRAWN_FRAMES]
    frame_side = FRAME_SIDES[size_name]
    if not drawn_files:
        return np.full(shape=(frame_side // 2, frame_side, 3), fill_value=128, dtype=np.uint8)
    frames, sequence_mask = read_sequence_frames(data_directory=str(data_folder), frame_files=drawn_files,
                                                 number_frames=len(drawn_files), image_size=frame_side,
                                                 keep_ratio=True)
    grid = build_frame_grid(frames=frames, sequence_mask=sequence_mask,
                            frame_captions=frame_captions[:len(drawn_files)] if frame_captions is not None else None,
                            number_columns=min(len(drawn_files), FRAMES_PER_ROW[size_name]))
    return convert_image_to_array(image=grid)


def stack_drawings(drawings: List[np.ndarray]) -> np.ndarray:
    """
    Stacks drawings of different widths one above the other (the before and after members of a pair), the narrower
    ones padded with gray on their right.

    Args:
        drawings (List[np.ndarray]): The [H, W, 3] uint8 drawings.

    Returns:
        np.ndarray: The stacked drawing.
    """
    width = max(drawing.shape[1] for drawing in drawings)
    padded_drawings = []
    for drawing in drawings:
        padded_drawing = np.full(shape=(drawing.shape[0], width, 3), fill_value=128, dtype=np.uint8)
        padded_drawing[:, :drawing.shape[1]] = drawing
        padded_drawings.append(padded_drawing)
    return np.concatenate(padded_drawings, axis=0)


def draw_sequence_record(record: Dict[str, Any], data_folder: Path, categories: List[Dict[str, Any]],
                         manifest_format: str, size_name: str) -> np.ndarray:
    """
    Draws one sequence as its frame strip, every frame named with its category for the sequence labelling and frame
    selection, the class of the sequence written in a caption bar; or one pair as its before and after strips one
    above the other, each with its caption bar, the class of the pair above them.

    Args:
        record (Dict[str, Any]): The sequence or the pair.
        data_folder (Path): The 'data' folder of the split.
        categories (List[Dict[str, Any]]): The categories of the manifest.
        manifest_format (str): "sequences" or "pairs".
        size_name (str): "small" or "large".

    Returns:
        np.ndarray: The [H, W, 3] uint8 BGR drawing.
    """
    category_names = {category["id"]: category["name"] for category in categories}
    record_name = record["name"] if "name" in record else str(record["id"])
    class_text = category_names[record["category_id"]] if "category_id" in record and \
        record["category_id"] in category_names else None

    # Pair: the before member above the after member, each named with its number of frames
    if manifest_format == "pairs":
        member_drawings = [add_caption_bar(image=draw_frame_strip(frame_files=record[member_name],
                                                                  data_folder=data_folder, frame_captions=None,
                                                                  size_name=size_name),
                                           caption=f"{member_name.capitalize()}: {len(record[member_name])} frames")
                           for member_name in PAIR_MEMBERS]
        return add_caption_bar(image=stack_drawings(drawings=member_drawings),
                               caption=f"{record_name}: {class_text or 'no category'}")

    # Sequence: every frame named with its category when the manifest gives one per frame
    frame_captions = [category_names[identifier] if identifier in category_names else str(identifier)
                      for identifier in record["frame_category_ids"]] if "frame_category_ids" in record else None
    shown_frames = min(len(record["frames"]), MAXIMUM_DRAWN_FRAMES)
    frames_text = f"{len(record['frames'])} frames" + (f", first {shown_frames} drawn"
                                                       if shown_frames < len(record["frames"]) else "")
    return add_caption_bar(image=draw_frame_strip(frame_files=record["frames"], data_folder=data_folder,
                                                  frame_captions=frame_captions, size_name=size_name),
                           caption=f"{record_name}: {class_text + ', ' if class_text else ''}{frames_text}")


def add_category_legend(drawing: np.ndarray, record_categories: List[Any],
                        categories: List[Dict[str, Any]]) -> np.ndarray:
    """
    Adds below an enlarged drawing of a COCO image or a segmentation sample the legend of the categories it holds, in
    the colours of the drawing (draw_legend_bar).

    Args:
        drawing (np.ndarray): The [H, W, 3] uint8 drawing.
        record_categories (List[Any]): The category identifiers of the record.
        categories (List[Dict[str, Any]]): The categories of the manifest.

    Returns:
        np.ndarray: The drawing with its legend bar.
    """
    colour_indices, class_colours = build_category_colours(categories=categories)
    category_names = {category["id"]: category["name"] for category in categories}
    legend_entries = [(category_names[identifier], colour_tuple(class_colours=class_colours,
                                                                colour_index=colour_indices[identifier]))
                      for identifier in record_categories if identifier in colour_indices]
    if not legend_entries:
        return drawing
    return np.concatenate([drawing, draw_legend_bar(width=drawing.shape[1], legend_entries=legend_entries)], axis=0)


def prune_drawing_cache(drawing_folder: Path) -> None:
    """
    Keeps the drawings of the cache under MAXIMUM_CACHED_DRAWINGS files, the oldest quarter removed once it is
    reached.

    Args:
        drawing_folder (Path): The folder of the drawings.
    """
    drawing_paths = list(drawing_folder.glob("*.jpg"))
    if len(drawing_paths) <= MAXIMUM_CACHED_DRAWINGS:
        return
    drawing_paths.sort(key=lambda drawing_path: drawing_path.stat().st_mtime)
    for drawing_path in drawing_paths[:len(drawing_paths) // 4]:
        drawing_path.unlink(missing_ok=True)


def route_sample_image(request: PanelRequest) -> FileResponse:
    """
    Answers the drawing of one gallery record of a split as a JPEG, drawn once and kept in the cache of the panel
    until the gallery records (written again with the statistics) or the drawing code change: a thumbnail ('small')
    or the enlarged view with the names and the legend ('large').

    Args:
        request (PanelRequest): The request, with 'split', 'position' (in the gallery) and 'size'.

    Returns:
        FileResponse: The JPEG drawing.

    Raises:
        PanelError: If the position or size is wrong (400), or the image cannot be read (404).
    """
    split_folder, gallery = load_gallery(context=request.context, split_text=request.require_query(name="split"))
    size_name = request.query.get("size", "small")
    if size_name not in FRAME_SIDES:
        raise PanelError(message=f"Unknown size '{size_name}', expected small or large.")
    try:
        gallery_position = int(request.require_query(name="position"))
    except ValueError as error:
        raise PanelError(message=f"Expected a whole number for the position: {error}.") from error
    if not 0 <= gallery_position < len(gallery["positions"]):
        raise PanelError(message=f"The position {gallery_position} is outside the {len(gallery['positions'])} gallery "
                                 f"records.")

    # Drawing of the cache when it exists for these gallery records and this drawing code
    drawing_folder = get_cache_folder(context=request.context) / "drawings"
    drawing_path = drawing_folder / (f"{gallery['cache_key']}_{gallery['file_modified']}_"
                                     f"{DRAWING_VERSION}_{gallery_position}_{size_name}.jpg")
    if drawing_path.is_file():
        return FileResponse(path=drawing_path, content_type="image/jpeg")

    # Record drawn by its format, the enlarged COCO and segmentation drawings with the legend of their categories
    record = gallery["records"][gallery_position]
    try:
        if gallery["format"] == "images":
            drawing = draw_coco_record(record=record, data_folder=split_folder / "data",
                                       categories=gallery["categories"], size_name=size_name,
                                       inferred_task=gallery["inferred_task"])
        elif gallery["format"] == "samples":
            drawing = draw_sample_record(record=record, split_folder=split_folder, categories=gallery["categories"],
                                         size_name=size_name)
        else:
            drawing = draw_sequence_record(record=record, data_folder=split_folder / "data",
                                           categories=gallery["categories"], manifest_format=gallery["format"],
                                           size_name=size_name)
    except ValueError as error:
        raise PanelError(message=str(error), status=HTTPStatus.NOT_FOUND) from error
    if size_name == "large" and (gallery["format"] == "images" or "mask_file_name" in record):
        drawing = add_category_legend(drawing=drawing, record_categories=gallery["record_categories"][gallery_position],
                                      categories=gallery["categories"])

    # Drawing written to the cache, the oldest drawings removed beyond the limit
    if not cv2.imwrite(filename=str(drawing_path), img=drawing, params=[cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise OSError(f"The drawing {drawing_path} could not be written.")
    prune_drawing_cache(drawing_folder=drawing_folder)
    return FileResponse(path=drawing_path, content_type="image/jpeg")


def read_split_categories(context: PanelContext, split_texts: List[str]) -> Tuple[List[Dict[str, Any]],
                                                                                 Dict[str, Any], Optional[str], str]:
    """
    Gives the categories of a split for the label mapping table, with their counts and the task guessed from the
    manifest, from the first of the candidate splits (the split of the page, or the train, validation and test splits
    of a configuration) with cached statistics, or else from the first manifest small enough to be parsed by the panel
    (IN_PROCESS_MANIFEST_BYTES); none when every candidate is large and not computed. Candidates refused or missing
    are passed over, the answer saying which split gave the categories.

    Args:
        context (PanelContext): The context of the panel.
        split_texts (List[str]): The candidate split folders, in order of preference.

    Returns:
        Tuple[List[Dict[str, Any]], Dict[str, Any], Optional[str], str]: The categories, the counts of every unit by
            category identifier (as text, empty without statistics), the guessed task (None when unknown) and where
            they come from.
    """
    # Candidates that can be read, with their cached statistics when up to date
    candidates = []
    for split_text in split_texts:
        try:
            split_folder, labels_path = check_split_folder(path_text=split_text, context=context)
        except PanelError:
            continue
        cache_paths = build_cache_paths(cache_folder=get_cache_folder(context=context),
                                        cache_key=build_cache_key(labels_path=labels_path))
        candidates.append((split_folder, labels_path, read_cached_statistics(cache_paths=cache_paths,
                                                                             labels_path=labels_path)))

    # Statistics first, then a manifest small enough to be parsed here
    for split_folder, labels_path, statistics in candidates:
        if statistics is not None:
            return statistics["categories"], statistics["class_counts"], statistics["inferred_task"], \
                f"the statistics of {split_folder}"
    for split_folder, labels_path, _ in candidates:
        if labels_path.stat().st_size <= IN_PROCESS_MANIFEST_BYTES:
            labels = read_manifest(labels_path=labels_path)
            return labels["categories"], {}, infer_manifest_task(
                labels=labels, manifest_format=detect_manifest_format(labels=labels)), f"the manifest of {split_folder}"
    return [], {}, None, ("nothing: compute the statistics of one of " +
                          ", ".join(str(split_folder) for split_folder, _, _ in candidates) +
                          " to name the categories") if candidates else "nothing: no split of it can be read"


def route_label_mapping(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the label mapping of a configuration ('configuration') or of a mapping file ('mapping_file'), as the
    trainer builds it (build_label_dictionary, get_class_names): every category of the split with its class index and
    class name, or left out, the classes with their categories and counts, and the keys of the file naming no category
    of the split. The categories come from 'split', or from the splits of the configuration (read_split_categories).

    Args:
        request (PanelRequest): The request, with 'configuration' or 'mapping_file', and the optional 'split' and
            'task' (guessed from the manifest when not given).

    Returns:
        Dict[str, Any]: 'mode', 'mapping_file', 'task', 'split_folder', 'categories_source', 'rows' (category id, name,
            counts, class index and class name), 'classes' and 'unknown_keys'.

    Raises:
        PanelError: If neither a configuration nor a mapping file is given, or a file is refused or missing.
    """
    context = request.context
    task = request.query.get("task") or None
    split_text = request.query.get("split") or None

    # Mode, mapping file, task and split of the configuration, or the mapping file alone in multi-class mode
    if request.query.get("configuration"):
        configuration_path = check_dataset_path(path_text=request.query["configuration"], context=context)
        try:
            settings = read_data_settings(configuration_path=configuration_path)
        except (OSError, KeyError, TypeError, yaml.YAMLError, ConfigurationError) as error:
            raise PanelError(message=f"The configuration {configuration_path} cannot be read: "
                                     f"{type(error).__name__}: {error}.") from error
        mode, mapping_file = settings["label_mapping"]["mode"], settings["label_mapping"]["mapping_file_path"]
        task = task or settings["task"]
        split_texts = [split_text] if split_text else [settings["splits"][split_name] for split_name in
                                                       DATA_RECORD_SPLITS if settings["splits"][split_name]]
    elif request.query.get("mapping_file"):
        mode, mapping_file = "multi_class", request.query["mapping_file"]
        split_texts = [split_text] if split_text else []
    else:
        raise PanelError(message="Give a 'configuration' or a 'mapping_file'.")

    # Categories of the split, with their counts and the task guessed from the manifest
    if split_text:
        check_split_folder(path_text=split_text, context=context)
    categories, class_counts, inferred_task, categories_source = ([], {}, None, "no split") if not split_texts else \
        read_split_categories(context=context, split_texts=split_texts)
    task = task or inferred_task

    # Label dictionary as the configuration loader builds it, the mapping file checked first
    if mode == "multi_class":
        if not mapping_file:
            raise PanelError(message="The configuration gives no mapping_file_path.")
        mapping_file = str(check_dataset_path(path_text=mapping_file, context=context))
        if not Path(mapping_file).is_file():
            raise PanelError(message=f"No mapping file {mapping_file}.", status=HTTPStatus.NOT_FOUND)
    label_dictionary = build_label_dictionary(label_mapping_configuration={"mode": mode,
                                                                           "mapping_file_path": mapping_file},
                                              task=task or "")
    if label_dictionary is None:
        raise PanelError(message=f"The label mapping mode '{mode}' is not supported for the task {task}.")
    class_names = get_class_names(categories=categories, label_dictionary=label_dictionary)
    has_background = task in TASKS_WITH_BACKGROUND_CLASS

    # One row per category: its class, or left out (not in the mapping, or mapped to the background)
    rows = []
    for category in categories:
        if mode == "binary":
            class_index = label_dictionary["foreground"]
        else:
            class_index = label_dictionary[category["id"]] if category["id"] in label_dictionary else None
        left_out = class_index is None or (has_background and class_index == 0)
        rows.append({"category_id": category["id"], "category_name": category["name"],
                     "counts": {unit: unit_counts[str(category["id"])] if str(category["id"]) in unit_counts else 0
                                for unit, unit_counts in class_counts.items()},
                     "class_index": class_index, "class_name": None if left_out else class_names[class_index],
                     "left_out": left_out,
                     "reason": "not in the mapping" if class_index is None else
                     "mapped to the background" if left_out else None})

    # Classes with their categories, and the keys of the file naming no category of the split
    category_identifiers = {category["id"] for category in categories}
    classes = [{"class_index": class_index, "class_name": class_name,
                "categories": [row["category_name"] for row in rows if row["class_index"] == class_index
                               and not row["left_out"]],
                "counts": {unit: sum(row["counts"][unit] for row in rows if row["class_index"] == class_index
                                     and not row["left_out"]) for unit in class_counts}}
               for class_index, class_name in class_names.items()]
    unknown_keys = [str(key) for key in label_dictionary if key not in category_identifiers and
                    key not in ["background", "foreground"]] if categories else []
    return {"mode": mode, "mapping_file": mapping_file, "task": task, "has_background": has_background,
            "split_folder": split_text, "categories_source": categories_source, "rows": rows, "classes": classes,
            "unknown_keys": unknown_keys, "units": list(class_counts)}


ROUTES = {("GET", "/api/datasets/list"): route_list_datasets,
          ("POST", "/api/datasets/picked"): route_picked_splits,
          ("GET", "/api/datasets/split"): route_split_description,
          ("GET", "/api/datasets/statistics"): route_split_statistics,
          ("GET", "/api/datasets/samples"): route_list_samples,
          ("GET", "/api/datasets/sample_image"): route_sample_image,
          ("GET", "/api/datasets/label_mapping"): route_label_mapping}
