"""
Run pages of the control panel: everything the folder of one run holds, read for its page and for the comparison of
runs: its summary and progress (iterations done and configured, speed from the wall times of its training losses, time
left), its configuration and the configurations archived at its resumptions, its data record (classes and image
counts), its checkpoints, its evaluations (the folders of the training and of evaluate_checkpoint.py, their tables,
reports and figures, and the evaluation summary of every checkpoint), its exports, its curves (tensorboard_scalars.py),
its images grouped by folder (input samples, evaluation samples, error images, figures) with the progression of one
evaluation sample over the checkpoints, and the notes and star the user gives it from the panel, kept in
'<state folder>/run_notes.json'.
"""

import csv
import json
import os
import re
import threading
import time

from pathlib import Path
from typing import Any, Dict, List, Optional

from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest
from vision_training.control_panel.run_discovery import (RUN_CONFIGURATION_FILE_NAME, check_run_folder,
                                                         get_experiments_roots, list_runs, summarize_run)
from vision_training.control_panel.tensorboard_scalars import (SCALAR_FOLDER_NAMES, read_scalar_curve,
                                                               read_scalar_tags)
from vision_training.evaluation.evaluation_curves import EVALUATION_SUMMARY_FILE_NAME, read_evaluation_summary
from vision_training.trainers.checkpointing import get_checkpoint_file, get_checkpoint_iterations

# Image files shown by the run pages, and the folders of a run never searched for images
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
SKIPPED_IMAGE_FOLDERS = {"Weights", "Tensorboard", "Exports", "mlruns", "mlartifacts", "data", "masks"}

# Images listed per group at most in one answer, the page asking for the next ones
DEFAULT_IMAGE_PAGE_SIZE = 60

# Training loss curve whose wall times give the speed of a run, and the last points over which the speed is measured
SPEED_CURVE = "Total Loss"

# Seconds after the start of a training process within which the trainer saves the configuration of its run (the data
# read first), for a launch file edited since the start
TRAINING_RUN_START_SECONDS = 1800.0
SPEED_POINTS = 50

# Evaluation folders of a run (the training, evaluate_checkpoint.py and its variants on another split or NMS)
EVALUATION_FOLDER_PATTERN = re.compile(pattern=r"^(Evaluation|Checkpoint_Evaluation.*)$")

# Rows of a CSV table sent at most, and the notes file of the state folder
MAXIMUM_TABLE_ROWS = 2000
NOTES_FILE_NAME = "run_notes.json"
NOTES_LOCK = threading.Lock()


def read_csv_table(path: Path) -> Dict[str, Any]:
    """
    Reads a CSV table of a run (class metrics, evaluation summary, anchor recall) for a table of the page.

    Args:
        path (Path): The CSV file.

    Returns:
        Dict[str, Any]: 'columns', 'rows' (lists of texts, at most MAXIMUM_TABLE_ROWS) and 'row_count'.
    """
    with open(path, newline="") as csv_file:
        rows = list(csv.reader(csv_file))
    if not rows:
        return {"columns": [], "rows": [], "row_count": 0}
    return {"columns": rows[0], "rows": rows[1:MAXIMUM_TABLE_ROWS + 1], "row_count": len(rows) - 1}


def measure_training_progress(run_folder: Path, number_iterations: Optional[float]) -> Dict[str, Any]:
    """
    Measures the progress of a run from the wall times of its training loss: the last iteration logged, the speed in
    iterations per second over the last SPEED_POINTS points (evaluations and pauses left out), and the time left to
    the configured iterations at that speed, evaluations not counted (none for an unbounded run, configured with a huge
    number of iterations).

    Args:
        run_folder (Path): The run folder.
        number_iterations (Optional[float]): The configured iterations of the run.

    Returns:
        Dict[str, Any]: 'last_iteration', 'last_time', 'iterations_per_second', 'seconds_left' and 'fraction_done',
            None when unknown.
    """
    curve = read_scalar_curve(run_folder=run_folder, folder_name="Train", tag=SPEED_CURVE)
    progress = {"last_iteration": None, "last_time": None, "iterations_per_second": None, "seconds_left": None,
                "fraction_done": None}
    if not curve["steps"]:
        return progress
    progress["last_iteration"], progress["last_time"] = curve["steps"][-1], curve["wall_times"][-1]

    # Speed over the last points, the intervals far longer than the usual one left out (an evaluation, a pause
    # between two launches), so that the speed is the one of the training steps
    steps, wall_times = curve["steps"][-SPEED_POINTS:], curve["wall_times"][-SPEED_POINTS:]
    if len(steps) >= 2:
        intervals = [(later_step - earlier_step, later_time - earlier_time) for earlier_step, later_step, earlier_time,
                     later_time in zip(steps[:-1], steps[1:], wall_times[:-1], wall_times[1:])]
        median_seconds = sorted(seconds for _, seconds in intervals)[len(intervals) // 2]
        kept_intervals = [(step_count, seconds) for step_count, seconds in intervals
                          if 0 < seconds <= 5 * max(median_seconds, 1e-3)]
        kept_seconds = sum(seconds for _, seconds in kept_intervals)
        if kept_seconds > 0:
            progress["iterations_per_second"] = sum(step_count for step_count, _ in kept_intervals) / kept_seconds
    if number_iterations is not None and number_iterations < 1e9:
        progress["fraction_done"] = min(1.0, steps[-1] / number_iterations)
        if progress["iterations_per_second"]:
            progress["seconds_left"] = max(0.0, number_iterations - steps[-1]) / progress["iterations_per_second"]
    return progress


def find_training_run(training: Dict[str, Any], active_runs: List[Dict[str, Any]],
                      matched_folders: List[str]) -> Optional[Dict[str, Any]]:
    """
    Finds the run a training process writes, which the process does not name: the trainer copies the launch file into
    the run folder at every start, so the run whose saved configuration holds the same text as the launch file of the
    process, else (a launch file edited since) the active run whose configuration was saved closest after the start of
    the process, within TRAINING_RUN_START_SECONDS.

    Args:
        training (Dict[str, Any]): A training process (system_status.find_training_processes), with its
            'configuration_path' and 'started' time.
        active_runs (List[Dict[str, Any]]): The summaries of the active runs (run_discovery.list_runs).
        matched_folders (List[str]): The run folders already given to another training, left out.

    Returns:
        Optional[Dict[str, Any]]: The summary of the run, None when no run matches.
    """
    candidates = [run for run in active_runs if run["run_folder"] not in matched_folders]
    launch_path = Path(training["configuration_path"]) if training["configuration_path"] else None
    if launch_path is not None and launch_path.is_file():
        launch_text = launch_path.read_bytes()
        for run in candidates:
            saved_path = Path(run["run_folder"]) / RUN_CONFIGURATION_FILE_NAME
            if saved_path.is_file() and saved_path.read_bytes() == launch_text:
                return run

    # Configuration saved closest after the start of the process
    if training["started"] is None:
        return None
    saved_after_start = []
    for run in candidates:
        saved_time = (Path(run["run_folder"]) / RUN_CONFIGURATION_FILE_NAME).stat().st_mtime
        if -60 <= saved_time - training["started"] <= TRAINING_RUN_START_SECONDS:
            saved_after_start.append((saved_time - training["started"], run))
    return min(saved_after_start, key=lambda pair: abs(pair[0]))[1] if saved_after_start else None


def attach_training_progress(trainings: List[Dict[str, Any]], context: PanelContext) -> None:
    """
    Adds to every training process its run and progress (find_training_run, measure_training_progress), for the time
    left shown on the dashboard and the jobs page.

    Args:
        trainings (List[Dict[str, Any]]): The training processes, given a 'run_folder' and a 'progress' (None when no
            run matches).
        context (PanelContext): The context of the panel, whose experiments folders hold the runs.
    """
    if not trainings:
        return
    active_runs = [run for run in list_runs(context=context, refresh=False) if run["active"]]
    matched_folders: List[str] = []
    for training in trainings:
        run = find_training_run(training=training, active_runs=active_runs, matched_folders=matched_folders)
        training["run_folder"], training["progress"] = None, None
        if run is not None:
            matched_folders.append(run["run_folder"])
            training["run_folder"] = run["run_folder"]
            training["progress"] = measure_training_progress(run_folder=Path(run["run_folder"]),
                                                             number_iterations=run["number_iterations"])


def list_evaluation_folders(run_folder: Path) -> List[Dict[str, Any]]:
    """
    Lists the evaluations of a run: every evaluation folder (the training's, evaluate_checkpoint.py's and its variants),
    its evaluated iterations with their averaged weights evaluation, and its evaluation summary.

    Args:
        run_folder (Path): The run folder.

    Returns:
        List[Dict[str, Any]]: 'name', 'path', 'iterations' (each 'iteration', 'path', 'has_averaged_weights') and
            'summary_path' (None without summary).
    """
    evaluations = []
    for folder in sorted(run_folder.iterdir()):
        if not folder.is_dir() or EVALUATION_FOLDER_PATTERN.match(string=folder.name) is None:
            continue
        iterations = []
        for iteration_folder in folder.glob("Iteration_*"):
            iteration_text = iteration_folder.name.removeprefix("Iteration_")
            if iteration_text.isdigit():
                iterations.append({"iteration": int(iteration_text), "path": str(iteration_folder),
                                   "has_averaged_weights": (iteration_folder / "EMA").is_dir()})
        summary_path = folder / EVALUATION_SUMMARY_FILE_NAME
        evaluations.append({"name": folder.name, "path": str(folder),
                            "iterations": sorted(iterations, key=lambda item: item["iteration"]),
                            "summary_path": str(summary_path) if summary_path.is_file() else None})
    # The evaluations of the training first, then those of evaluate_checkpoint.py
    return sorted(evaluations, key=lambda evaluation: (evaluation["name"] != "Evaluation", evaluation["name"]))


def list_checkpoints(run_folder: Path) -> List[Dict[str, Any]]:
    """
    Lists the checkpoints of a run with their file size and date.

    Args:
        run_folder (Path): The run folder.

    Returns:
        List[Dict[str, Any]]: 'iteration', 'path', 'megabytes' and 'modified', the last checkpoint last.
    """
    weights_folder = run_folder / "Weights"
    if not weights_folder.is_dir():
        return []
    checkpoints = []
    for iteration in get_checkpoint_iterations(weights_directory=weights_folder):
        checkpoint_path = get_checkpoint_file(weights_directory=weights_folder, iteration=iteration)
        if checkpoint_path.is_file():
            checkpoint_status = checkpoint_path.stat()
            checkpoints.append({"iteration": iteration, "path": str(checkpoint_path),
                                "megabytes": checkpoint_status.st_size / 1024 ** 2,
                                "modified": checkpoint_status.st_mtime})
    return checkpoints


def list_run_files(run_folder: Path) -> Dict[str, Any]:
    """
    Lists the files at the top of a run folder worth opening from its page: its reports, its archived configurations
    (written at the resumptions and conversions) and its exports.

    Args:
        run_folder (Path): The run folder.

    Returns:
        Dict[str, Any]: 'reports' (text and figure files at the top), 'archived_configurations' and 'exports'
            (folders of Exports/ and Export_Parity/).
    """
    reports, archived_configurations = [], []
    for path in sorted(run_folder.iterdir()):
        if path.is_file() and path.name.startswith("training_configuration_") and path.suffix == ".yaml":
            archived_configurations.append({"name": path.name, "path": str(path), "modified": path.stat().st_mtime})
        elif path.is_file() and path.suffix in [".txt", ".csv", ".json", ".png", ".md", ".log"]:
            reports.append({"name": path.name, "path": str(path), "size": path.stat().st_size})
    exports = []
    for exports_folder_name in ["Exports", "Export_Parity"]:
        exports_folder = run_folder / exports_folder_name
        if exports_folder.is_dir():
            exports += [{"name": f"{exports_folder_name}/{folder.name}", "path": str(folder),
                         "modified": folder.stat().st_mtime} for folder in sorted(exports_folder.iterdir())
                        if folder.is_dir()]
    return {"reports": reports, "archived_configurations": archived_configurations, "exports": exports}


def read_data_record(run_folder: Path) -> Optional[Dict[str, Any]]:
    """
    Reads the data record of a run (data.json: its classes with their category identifiers and image counts, and its
    splits) for the overview of the run page, the lists of the images of every split left out: tens of megabytes for a
    sequence run, which the page does not show.

    Args:
        run_folder (Path): The run folder.

    Returns:
        Optional[Dict[str, Any]]: The record, every split without its 'images' list, None when the run has none.
    """
    data_record_path = run_folder / "data.json"
    if not data_record_path.is_file():
        return None
    data_record = json.loads(data_record_path.read_text())
    if isinstance(data_record.get("splits"), dict):
        data_record["splits"] = {split_name: {key: value for key, value in split.items() if key != "images"}
                                 for split_name, split in data_record["splits"].items()}
    return data_record


def find_image_groups(run_folder: Path) -> List[Dict[str, Any]]:
    """
    Groups the images of a run by the folder holding them (input samples, the samples, figures and error images of
    every evaluation), so that the images page shows one gallery per group.

    Args:
        run_folder (Path): The run folder.

    Returns:
        List[Dict[str, Any]]: 'group' (the folder relative to the run, '.' for the run folder itself), 'count' and
            'first_image', sorted by group.
    """
    groups: Dict[str, Dict[str, Any]] = {}
    for current_folder, folder_names, file_names in os.walk(top=run_folder):
        folder_names[:] = [name for name in folder_names if name not in SKIPPED_IMAGE_FOLDERS]
        image_names = sorted(name for name in file_names if Path(name).suffix.lower() in IMAGE_EXTENSIONS)
        if image_names:
            group = str(Path(current_folder).relative_to(run_folder))
            groups[group] = {"group": group, "count": len(image_names),
                             "first_image": str(Path(current_folder) / image_names[0])}
    return [groups[group] for group in sorted(groups, key=natural_sort_key)]


def natural_sort_key(text: str) -> List[Any]:
    """
    Sorts texts holding numbers by the value of the numbers ('Iteration_500' before 'Iteration_1000').

    Args:
        text (str): The text.

    Returns:
        List[Any]: Its parts, the numbers as integers.
    """
    return [int(part) if part.isdigit() else part.lower() for part in re.split(pattern=r"(\d+)", string=text)]


def check_run_subfolder(run_folder: Path, relative_path: str) -> Path:
    """
    Resolves a folder a page names relative to a run folder, refusing one outside it.

    Args:
        run_folder (Path): The run folder.
        relative_path (str): The folder, relative to the run folder.

    Returns:
        Path: The folder.

    Raises:
        PanelError: If it leaves the run folder or does not exist.
    """
    folder = (run_folder / relative_path).resolve()
    if folder != run_folder.resolve() and run_folder.resolve() not in folder.parents:
        raise PanelError(message=f"The folder {relative_path} is outside the run folder.")
    if not folder.is_dir():
        raise PanelError(message=f"No folder {relative_path} in the run folder.")
    return folder


def read_notes(context: PanelContext) -> Dict[str, Dict[str, Any]]:
    """
    Reads the notes and stars of the runs, keyed by run folder.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        Dict[str, Dict[str, Any]]: 'note', 'starred' and 'tags' of every run given some.
    """
    notes_path = context.state_folder / NOTES_FILE_NAME
    return json.loads(notes_path.read_text()) if notes_path.is_file() else {}


def route_run_overview(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the page of a run: its summary, progress, data record, checkpoints, evaluations, files and note.

    Args:
        request (PanelRequest): The request, with the 'run' folder.

    Returns:
        Dict[str, Any]: 'summary', 'progress', 'data_record', 'label_dictionary', 'checkpoints', 'evaluations',
            'files', 'notes' and the 'configuration_path'.
    """
    context = request.context
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=context)
    experiments_root = next((root for root in get_experiments_roots(context=context)
                             if root.resolve() in run_folder.resolve().parents), run_folder.parent)
    summary = summarize_run(run_folder=run_folder, experiments_root=experiments_root)
    label_dictionary_path = run_folder / "label_dictionary.json"
    return {"summary": summary,
            "progress": measure_training_progress(run_folder=run_folder,
                                                  number_iterations=summary["number_iterations"]),
            "data_record": read_data_record(run_folder=run_folder),
            "label_dictionary": json.loads(label_dictionary_path.read_text()) if label_dictionary_path.is_file()
            else None,
            "checkpoints": list_checkpoints(run_folder=run_folder),
            "evaluations": list_evaluation_folders(run_folder=run_folder),
            "files": list_run_files(run_folder=run_folder),
            "notes": read_notes(context=context).get(str(run_folder), {}),
            "configuration_path": str(run_folder / RUN_CONFIGURATION_FILE_NAME)}


def route_run_scalars(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the curves of a run, grouped by scalar folder.

    Args:
        request (PanelRequest): The request, with the 'run' folder.

    Returns:
        Dict[str, Any]: 'tags' of every scalar folder.
    """
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=request.context)
    return {"tags": read_scalar_tags(run_folder=run_folder)}


def route_curves(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers several curves of one or several runs at once (the charts of a run page, the comparison of runs).

    Args:
        request (PanelRequest): The request, with 'curves' in the body, each a 'run', a 'folder' (one of
            SCALAR_FOLDER_NAMES) and a 'tag'.

    Returns:
        Dict[str, Any]: 'curves', each the request item with its 'steps', 'values' and 'wall_times'.

    Raises:
        PanelError: If a folder is not a scalar folder.
    """
    curves = []
    for item in request.require_body(name="curves"):
        if item["folder"] not in SCALAR_FOLDER_NAMES:
            raise PanelError(message=f"Unknown scalar folder {item['folder']}, expected one of {SCALAR_FOLDER_NAMES}.")
        run_folder = check_run_folder(path_text=item["run"], context=request.context)
        curves.append({**item, **read_scalar_curve(run_folder=run_folder, folder_name=item["folder"],
                                                   tag=item["tag"])})
    return {"curves": curves}


def route_image_groups(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the image groups of a run.

    Args:
        request (PanelRequest): The request, with the 'run' folder.

    Returns:
        Dict[str, Any]: 'groups' (find_image_groups).
    """
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=request.context)
    return {"groups": find_image_groups(run_folder=run_folder)}


def route_image_group(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers a page of the images of one group of a run.

    Args:
        request (PanelRequest): The request, with the 'run' folder, the 'group' and optional 'offset' and 'limit'.

    Returns:
        Dict[str, Any]: 'images' (absolute paths), 'count', 'offset'.
    """
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=request.context)
    folder = check_run_subfolder(run_folder=run_folder, relative_path=request.require_query(name="group"))
    offset = int(request.query.get("offset", "0"))
    limit = int(request.query.get("limit", str(DEFAULT_IMAGE_PAGE_SIZE)))
    image_paths = sorted((path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS),
                         key=lambda path: natural_sort_key(text=path.name))
    return {"images": [str(path) for path in image_paths[offset:offset + limit]], "count": len(image_paths),
            "offset": offset}


def route_sample_progression(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the progression of the evaluation samples of a run over its checkpoints: the sample images of every
    evaluated iteration of an evaluation folder (the same test samples drawn once and shown at every evaluation), so
    that the page shows one sample at every iteration side by side.

    Args:
        request (PanelRequest): The request, with the 'run' folder, the 'evaluation' folder name (default
            'Evaluation') and 'weights' ('trained' or 'ema').

    Returns:
        Dict[str, Any]: 'iterations' (sorted), 'sample_names' (those of the last iteration) and 'images' (the path
            of every sample at every iteration, keyed by sample name then iteration).
    """
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=request.context)
    evaluation_folder = check_run_subfolder(run_folder=run_folder,
                                            relative_path=request.query.get("evaluation", "Evaluation"))
    use_averaged_weights = request.query.get("weights", "trained") == "ema"
    images: Dict[str, Dict[int, str]] = {}
    iterations = []
    for iteration_folder in evaluation_folder.glob("Iteration_*"):
        iteration_text = iteration_folder.name.removeprefix("Iteration_")
        samples_folder = (iteration_folder / "EMA" / "Samples") if use_averaged_weights \
            else (iteration_folder / "Samples")
        if not iteration_text.isdigit() or not samples_folder.is_dir():
            continue
        iterations.append(int(iteration_text))
        for image_path in samples_folder.iterdir():
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                images.setdefault(image_path.name, {})[int(iteration_text)] = str(image_path)
    iterations.sort()
    sample_names = sorted((name for name in images if iterations and iterations[-1] in images[name]),
                          key=natural_sort_key)
    return {"iterations": iterations, "sample_names": sample_names, "images": images}


def route_evaluation_iteration(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the content of one evaluated iteration (or its EMA folder): its tables, its report texts, its records and
    its figures and image folders, for the evaluation tab of the run page.

    Args:
        request (PanelRequest): The request, with the 'run' folder and the 'folder' of the iteration, relative to the
            run folder (e.g. 'Evaluation/Iteration_2000' or 'Evaluation/Iteration_2000/EMA').

    Returns:
        Dict[str, Any]: 'tables' (name, path and CSV content), 'texts' (name and path), 'figures' (paths),
            'image_folders' (relative to the run, with their image count).
    """
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=request.context)
    folder = check_run_subfolder(run_folder=run_folder, relative_path=request.require_query(name="folder"))
    tables, texts, figures, image_folders = [], [], [], []
    for path in sorted(folder.iterdir(), key=lambda item: natural_sort_key(text=item.name)):
        if path.is_dir():
            image_count = sum(1 for _ in path.rglob("*") if _.suffix.lower() in IMAGE_EXTENSIONS)
            if image_count:
                image_folders.append({"folder": str(path.relative_to(run_folder)), "count": image_count})
        elif path.suffix == ".csv" and path.stat().st_size < 20 * 1024 ** 2:
            tables.append({"name": path.name, "path": str(path), **read_csv_table(path=path)})
        elif path.suffix in [".txt", ".json", ".jsonl", ".md", ".html"]:
            texts.append({"name": path.name, "path": str(path), "size": path.stat().st_size})
        elif path.suffix.lower() in IMAGE_EXTENSIONS:
            figures.append(str(path))
    return {"tables": tables, "texts": texts, "figures": figures, "image_folders": image_folders}


def route_evaluation_summary(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the evaluation summary of an evaluation folder of a run: one row per evaluated checkpoint, its metrics for
    the trained weights and, prefixed 'ema_', for the averaged weights.

    Args:
        request (PanelRequest): The request, with the 'run' folder and the 'evaluation' folder name.

    Returns:
        Dict[str, Any]: 'columns' and 'rows' (dictionaries of texts).
    """
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=request.context)
    evaluation_folder = check_run_subfolder(run_folder=run_folder,
                                            relative_path=request.require_query(name="evaluation"))
    summary_path = evaluation_folder / EVALUATION_SUMMARY_FILE_NAME
    if not summary_path.is_file():
        return {"columns": [], "rows": []}
    column_names, rows = read_evaluation_summary(summary_path=summary_path)
    return {"columns": column_names, "rows": rows}


def route_run_notes(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the notes and stars of every run, or saves the 'note', 'starred' and 'tags' of one run (a POST).

    Args:
        request (PanelRequest): The request, a POST with the 'run' folder and the values to save.

    Returns:
        Dict[str, Any]: 'notes' of every run.
    """
    context = request.context
    with NOTES_LOCK:
        notes = read_notes(context=context)
        if request.body:
            run_folder = check_run_folder(path_text=request.require_body(name="run"), context=context)
            run_notes = notes.get(str(run_folder), {})
            for name in ["note", "starred", "tags"]:
                if name in request.body:
                    run_notes[name] = request.body[name]
            run_notes["updated"] = time.time()
            notes[str(run_folder)] = run_notes
            (context.state_folder / NOTES_FILE_NAME).write_text(json.dumps(obj=notes, indent=2))
    return {"notes": notes}


def measure_run_parts(run_folder: Path) -> Dict[str, float]:
    """
    Measures the disk space of a run split by its top folders (checkpoints, evaluations, TensorBoard, exports), for
    the size of the run page and the storage table of the machine page (machine_resources.py); a file removed while
    the run is walked is left out.

    Args:
        run_folder (Path): The run folder.

    Returns:
        Dict[str, float]: The bytes of every top folder, the files of the run folder itself under '(run folder files)'.
    """
    parts: Dict[str, float] = {}
    for current_folder, _, file_names in os.walk(top=run_folder):
        relative_parts = Path(current_folder).relative_to(run_folder).parts
        part_name = relative_parts[0] if relative_parts else "(run folder files)"
        for file_name in file_names:
            try:
                parts[part_name] = parts.get(part_name, 0.0) + os.path.getsize(Path(current_folder) / file_name)
            except OSError:
                continue
    return parts


def route_run_size(request: PanelRequest) -> Dict[str, Any]:
    """
    Measures the disk space of a run, split by its top folders (measure_run_parts), so that the user sees what to
    clean; measured on demand since a run of many checkpoints takes a while to walk.

    Args:
        request (PanelRequest): The request, with the 'run' folder.

    Returns:
        Dict[str, Any]: 'total_megabytes' and 'parts' (name and megabytes), the largest first.
    """
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=request.context)
    parts = measure_run_parts(run_folder=run_folder)
    return {"total_megabytes": sum(parts.values()) / 1024 ** 2,
            "parts": [{"name": name, "megabytes": size / 1024 ** 2}
                      for name, size in sorted(parts.items(), key=lambda item: item[1], reverse=True)]}


ROUTES = {("GET", "/api/run/overview"): route_run_overview,
          ("GET", "/api/run/scalars"): route_run_scalars,
          ("POST", "/api/run/curves"): route_curves,
          ("GET", "/api/run/image_groups"): route_image_groups,
          ("GET", "/api/run/image_group"): route_image_group,
          ("GET", "/api/run/sample_progression"): route_sample_progression,
          ("GET", "/api/run/evaluation_iteration"): route_evaluation_iteration,
          ("GET", "/api/run/evaluation_summary"): route_evaluation_summary,
          ("GET", "/api/run/notes"): route_run_notes,
          ("POST", "/api/run/notes"): route_run_notes,
          ("GET", "/api/run/size"): route_run_size}
