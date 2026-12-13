"""
Runs of the machine for the control panel: the experiments folders searched (those given at launch, the folders of the
repository root and of the EXPERIMENTS_ROOT of '.env' whose name holds 'experiments', the experiment folders named by
the launch files of the repository, and the folders added from the runs page, kept in
'<state folder>/experiments_roots.json'), the run folders found in them (a folder holding a
'training_configuration.yaml', up to RUN_SEARCH_DEPTH folders deep) and the summary of every run shown by the runs list:
task, last checkpoint, configured iterations, last activity, headline test metric and whether it is tracked in MLflow.
The run pages (run_details.py) and the inference, export and evaluation forms start from this list.
"""

import json
import os
import re
import threading
import time

from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from vision_training.configuration_processing.configuration_changes import flatten_settings
from vision_training.configuration_processing.environment_paths import load_repository_environment, replace_placeholders
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest
from vision_training.control_panel.tensorboard_scalars import read_headline_summary
from vision_training.trainers.checkpointing import get_checkpoint_iterations

# Configuration file of a run folder, and the folders never searched for runs (the contents of a run, the tracking
# stores, the backups of the configuration converter)
RUN_CONFIGURATION_FILE_NAME = "training_configuration.yaml"
SKIPPED_FOLDER_NAMES = {"Weights", "Tensorboard", "Evaluation", "Exports", "Export_Parity", "mlruns", "mlartifacts",
                        ".git", "__pycache__", "data", "masks", "previous_configurations", "Input_Samples",
                        ".venv", "node_modules"}

# Folders deep a run is looked for below an experiments folder (runs grouped in subfolders, the launches of a
# hyperparameter experiment in run_<n> folders)
RUN_SEARCH_DEPTH = 4

# Seconds the runs list is kept before the folders are searched again, unless a refresh is asked
RUNS_CACHE_SECONDS = 30.0

# Seconds since the last event of a run below which the run counts as active (a training writes its losses every
# information_dump iterations)
ACTIVE_RUN_SECONDS = 180.0

# File of the experiments folders added from the runs page, in the state folder
EXTRA_ROOTS_FILE_NAME = "experiments_roots.json"

# Launch files of the repository whose experiment folders are searched, and the pattern reading that folder
LAUNCH_FILE_FOLDERS = ["vision_training/configurations", "tutorials/run_configurations"]
EXPERIMENT_FOLDER_PATTERN = re.compile(pattern=r"^\s+experiment_folder:\s*\"?([^\"#\n]+?)\"?\s*(#.*)?$",
                                       flags=re.MULTILINE)

# Lock and cache of the run summaries (keyed by run folder, with the modification time of its configuration and of its
# newest events) and of the runs list
RUNS_LOCK = threading.Lock()
SUMMARY_CACHE: Dict[str, Dict[str, Any]] = {}
RUNS_LIST_CACHE: Dict[str, Any] = {"time": 0.0, "runs": []}

# Flattened settings of every run for the setting columns of the runs table, with the modification time of its
# configuration
SETTINGS_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def find_default_experiments_roots(repository_root: Path) -> List[Path]:
    """
    Lists the experiments folders searched when none is given: the folders of the repository root and of the
    EXPERIMENTS_ROOT of '.env' whose name holds 'experiments' (as the temperature explorer serves them) and the
    experiment folders named by the launch files of the repository, their '${NAME}' placeholders replaced by the values
    of '.env', so that the runs of every configuration of the machine are found without being listed by hand. A launch
    file whose placeholder '.env' does not give (no '.env', or a variable it lacks) adds no folder.

    Args:
        repository_root (Path): The repository.

    Returns:
        List[Path]: The existing folders, without duplicates, sorted.

    Raises:
        ConfigurationError: If '.env' holds a malformed line.
    """
    environment = load_repository_environment()
    searched_folders = [repository_root]
    if environment is not None and "EXPERIMENTS_ROOT" in environment and environment["EXPERIMENTS_ROOT"] and \
            Path(environment["EXPERIMENTS_ROOT"]).is_dir():
        searched_folders.append(Path(environment["EXPERIMENTS_ROOT"]))
    roots = {folder for searched_folder in searched_folders for folder in searched_folder.iterdir()
             if folder.is_dir() and "experiments" in folder.name}

    # Experiment folder of every launch file, once its placeholders are replaced
    for launch_folder_name in LAUNCH_FILE_FOLDERS:
        for configuration_path in (repository_root / launch_folder_name).rglob("*.yaml"):
            if "previous_configurations" in configuration_path.parts:
                continue
            match = EXPERIMENT_FOLDER_PATTERN.search(string=configuration_path.read_text(errors="replace"))
            if match is None:
                continue
            experiment_folder, missing_names, invalid_placeholders = replace_placeholders(
                value=match.group(1).strip(), environment=environment)
            if not missing_names and not invalid_placeholders and "${" not in experiment_folder:
                roots.add(Path(experiment_folder).expanduser())
    return sorted(root for root in roots if root.is_dir())


def read_extra_roots(context: PanelContext) -> List[Path]:
    """
    Reads the experiments folders added from the runs page.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        List[Path]: The added folders.
    """
    roots_path = context.state_folder / EXTRA_ROOTS_FILE_NAME
    return [Path(root) for root in json.loads(roots_path.read_text())] if roots_path.is_file() else []


def get_experiments_roots(context: PanelContext) -> List[Path]:
    """
    Gives every experiments folder searched for runs: those of the launch of the panel and those added from the runs
    page.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        List[Path]: The existing folders, without duplicates.
    """
    roots = list(dict.fromkeys(context.experiments_roots + read_extra_roots(context=context)))
    return [root for root in roots if root.is_dir()]


def find_run_folders(experiments_root: Path) -> List[Path]:
    """
    Finds the run folders of an experiments folder, without searching inside a run folder (its evaluations hold no
    runs) nor in the skipped folders.

    Args:
        experiments_root (Path): The experiments folder.

    Returns:
        List[Path]: The run folders, sorted.
    """
    run_folders = []
    folders_to_search = [(experiments_root, 0)]
    while folders_to_search:
        folder, depth = folders_to_search.pop()
        if (folder / RUN_CONFIGURATION_FILE_NAME).is_file():
            run_folders.append(folder)
            continue
        if depth >= RUN_SEARCH_DEPTH:
            continue
        try:
            subfolders = [entry for entry in os.scandir(folder) if entry.is_dir(follow_symlinks=True)]
        except OSError:
            continue
        for subfolder in subfolders:
            if subfolder.name not in SKIPPED_FOLDER_NAMES and not subfolder.name.startswith("Checkpoint_Evaluation"):
                folders_to_search.append((Path(subfolder.path), depth + 1))
    return sorted(run_folders)


def find_last_activity(run_folder: Path) -> Optional[float]:
    """
    Gives the time of the last event written by the training of a run (its losses, validation or evaluation), or of
    its configuration when it has none yet.

    Args:
        run_folder (Path): The run folder.

    Returns:
        Optional[float]: The Unix time of the newest event file, or of the configuration file.
    """
    modification_times = []
    for event_path in (run_folder / "Tensorboard").glob("*/events.out.tfevents.*"):
        try:
            modification_times.append(event_path.stat().st_mtime)
        except OSError:
            continue
    if not modification_times:
        return (run_folder / RUN_CONFIGURATION_FILE_NAME).stat().st_mtime
    return max(modification_times)


def summarize_run(run_folder: Path, experiments_root: Path) -> Dict[str, Any]:
    """
    Summarizes a run for the runs list, the summary kept until its configuration or events change: its task and code,
    the group of folders it sits in below its experiments folder, its checkpoints, its configured iterations, its last
    activity and headline test metric, and its MLflow run.

    Args:
        run_folder (Path): The run folder.
        experiments_root (Path): The experiments folder it was found in.

    Returns:
        Dict[str, Any]: The summary.
    """
    configuration_path = run_folder / RUN_CONFIGURATION_FILE_NAME
    last_activity = find_last_activity(run_folder=run_folder)
    cache_key = (configuration_path.stat().st_mtime, last_activity)
    cached_summary = SUMMARY_CACHE.get(str(run_folder))
    if cached_summary is not None and cached_summary["cache_key"] == cache_key:
        return {**cached_summary["summary"], "active": time.time() - last_activity < ACTIVE_RUN_SECONDS}

    # Settings of the run read from its configuration, a configuration that cannot be read leaving them unknown
    try:
        configuration = yaml.safe_load(configuration_path.read_text()) or {}
    except yaml.YAMLError:
        configuration = {}
    experiment_configuration = configuration.get("ExperimentConfiguration", {}) if isinstance(configuration, dict) \
        else {}
    task = experiment_configuration.get("task", "unknown")
    number_iterations = experiment_configuration.get("number_iterations")
    try:
        number_iterations = float(number_iterations) if number_iterations is not None else None
    except (TypeError, ValueError):
        number_iterations = None

    # Checkpoints, MLflow run and creation date
    checkpoint_iterations = get_checkpoint_iterations(weights_directory=run_folder / "Weights") \
        if (run_folder / "Weights").is_dir() else []
    mlflow_record_path = run_folder / "mlflow_run.json"
    mlflow_record = json.loads(mlflow_record_path.read_text()) if mlflow_record_path.is_file() else None
    data_record_path = run_folder / "data.json"
    created = datetime.fromtimestamp(configuration_path.stat().st_mtime).isoformat(timespec="seconds")
    if data_record_path.is_file():
        match = re.search(pattern=r'"created":\s*"([^"]+)"', string=data_record_path.read_text()[:200])
        created = match.group(1) if match else created
    group = str(run_folder.parent.relative_to(experiments_root)) if run_folder.parent != experiments_root else ""
    summary = {"run_folder": str(run_folder), "run_name": run_folder.name, "experiments_root": str(experiments_root),
               "group": group, "task": task, "task_code": run_folder.name.split("_")[0], "created": created,
               "last_activity": last_activity, "checkpoint_count": len(checkpoint_iterations),
               "last_checkpoint": checkpoint_iterations[-1] if checkpoint_iterations else None,
               "number_iterations": number_iterations,
               "headline": read_headline_summary(run_folder=run_folder, task=task),
               "mlflow": mlflow_record}
    SUMMARY_CACHE[str(run_folder)] = {"cache_key": cache_key, "summary": summary}
    return {**summary, "active": time.time() - last_activity < ACTIVE_RUN_SECONDS}


def list_runs(context: PanelContext, refresh: bool) -> List[Dict[str, Any]]:
    """
    Lists the runs of every experiments folder with their summary, the list kept RUNS_CACHE_SECONDS unless a refresh is
    asked, the most recently active run first.

    Args:
        context (PanelContext): The context of the panel.
        refresh (bool): Search the folders again even when the list is recent.

    Returns:
        List[Dict[str, Any]]: The run summaries.
    """
    with RUNS_LOCK:
        if not refresh and time.time() - RUNS_LIST_CACHE["time"] < RUNS_CACHE_SECONDS:
            return RUNS_LIST_CACHE["runs"]
        runs, seen_folders = [], set()
        for experiments_root in get_experiments_roots(context=context):
            for run_folder in find_run_folders(experiments_root=experiments_root):
                resolved_folder = run_folder.resolve()
                if resolved_folder in seen_folders:
                    continue
                seen_folders.add(resolved_folder)
                try:
                    runs.append(summarize_run(run_folder=run_folder, experiments_root=experiments_root))
                except (OSError, ValueError) as error:
                    print(f"The run {run_folder} cannot be summarized: {error}", flush=True)
        runs.sort(key=lambda run: run["last_activity"] or 0.0, reverse=True)
        RUNS_LIST_CACHE.update({"time": time.time(), "runs": runs})
        return runs


def check_run_folder(path_text: str, context: PanelContext) -> Path:
    """
    Checks that a folder a page names is a run folder of the experiments folders of the panel, so that the run routes
    never read or launch on another folder.

    Args:
        path_text (str): The run folder, absolute.
        context (PanelContext): The context of the panel.

    Returns:
        Path: The run folder.

    Raises:
        PanelError: If the folder holds no training_configuration.yaml (404) or is outside the experiments folders.
    """
    run_folder = Path(path_text)
    if not (run_folder / RUN_CONFIGURATION_FILE_NAME).is_file():
        raise PanelError(message=f"No run folder {path_text} (no {RUN_CONFIGURATION_FILE_NAME}).",
                         status=HTTPStatus.NOT_FOUND)
    resolved_folder = run_folder.resolve()
    roots = get_experiments_roots(context=context) + context.readable_roots
    if not any(root.resolve() in resolved_folder.parents for root in roots):
        raise PanelError(message=f"The run folder {path_text} is outside the experiments folders of the panel.",
                         status=HTTPStatus.FORBIDDEN)
    return run_folder


def route_list_runs(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the runs of every experiments folder with their summary.

    Args:
        request (PanelRequest): The request, with 'refresh=1' to search the folders again.

    Returns:
        Dict[str, Any]: 'runs' and the 'experiments_roots' searched.
    """
    runs = list_runs(context=request.context, refresh=request.query.get("refresh") == "1")
    return {"runs": runs, "experiments_roots": [str(root) for root in get_experiments_roots(context=request.context)]}


def route_experiments_roots(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the experiments folders searched, or, for a POST, adds ('add') or removes ('remove') a folder of those
    added from the runs page.

    Args:
        request (PanelRequest): The request, a POST with 'action' and 'folder'.

    Returns:
        Dict[str, Any]: 'launch_roots' (given at launch or found), 'extra_roots' (added from the page).

    Raises:
        PanelError: If the folder to add does not exist or the action is unknown.
    """
    context = request.context
    extra_roots = read_extra_roots(context=context)
    if request.body:
        folder = Path(request.require_body(name="folder")).expanduser()
        action = request.require_body(name="action")
        if action == "add":
            if not folder.is_dir():
                raise PanelError(message=f"No folder {folder}.")
            extra_roots = list(dict.fromkeys(extra_roots + [folder]))
        elif action == "remove":
            extra_roots = [root for root in extra_roots if root != folder]
        else:
            raise PanelError(message=f"Unknown action '{action}', expected add or remove.")
        (context.state_folder / EXTRA_ROOTS_FILE_NAME).write_text(json.dumps([str(root) for root in extra_roots]))
        RUNS_LIST_CACHE["time"] = 0.0
    return {"launch_roots": [str(root) for root in context.experiments_roots],
            "extra_roots": [str(root) for root in extra_roots]}


def read_run_settings(run_folder: Path) -> Dict[str, Any]:
    """
    Reads the settings of a run from its saved configuration as dotted keys ('Data.image_settings.size'), for the
    setting columns of the runs table, kept while the file is unchanged.

    Args:
        run_folder (Path): The run folder.

    Returns:
        Dict[str, Any]: The value of every setting, empty when the configuration cannot be read.
    """
    configuration_path = run_folder / RUN_CONFIGURATION_FILE_NAME
    modification_time = configuration_path.stat().st_mtime
    cached_settings = SETTINGS_CACHE.get(str(run_folder))
    if cached_settings is not None and cached_settings[0] == modification_time:
        return cached_settings[1]
    try:
        configuration = yaml.safe_load(configuration_path.read_text()) or {}
    except yaml.YAMLError:
        configuration = {}
    settings = flatten_settings(configuration=configuration) if isinstance(configuration, dict) else {}
    SETTINGS_CACHE[str(run_folder)] = (modification_time, settings)
    return settings


def route_runs_settings(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the settings the runs table can show as columns: every setting key of the runs with the number of runs
    holding it and whether its value differs between them, and the values of the chosen keys for every run.

    Args:
        request (PanelRequest): The request, with the chosen 'keys' separated by commas (none for the list alone).

    Returns:
        Dict[str, Any]: 'keys' (each with its 'key', 'runs' count and 'varying' flag, the varying ones first) and
            'values' (run folder to the values of the chosen keys, a key the run lacks left out).
    """
    chosen_keys = [key for key in request.query.get("keys", "").split(",") if key]
    settings_by_run = {}
    for run in list_runs(context=request.context, refresh=False):
        try:
            settings_by_run[run["run_folder"]] = read_run_settings(run_folder=Path(run["run_folder"]))
        except OSError as error:
            print(f"The settings of the run {run['run_folder']} cannot be read: {error}", flush=True)

    # Every key with its run count and whether its values differ, compared as JSON text (lists, None)
    values_by_key: Dict[str, Set[str]] = {}
    counts_by_key: Dict[str, int] = {}
    for settings in settings_by_run.values():
        for key, value in settings.items():
            values_by_key.setdefault(key, set()).add(json.dumps(value, sort_keys=True, default=str))
            counts_by_key[key] = counts_by_key.get(key, 0) + 1
    keys = [{"key": key, "runs": counts_by_key[key], "varying": len(values_by_key[key]) > 1 or
             counts_by_key[key] < len(settings_by_run)} for key in values_by_key]
    keys.sort(key=lambda entry: (not entry["varying"], entry["key"]))
    values = {run_folder: {key: settings[key] for key in chosen_keys if key in settings}
              for run_folder, settings in settings_by_run.items()}
    return {"keys": keys, "values": values}


ROUTES = {("GET", "/api/runs/list"): route_list_runs,
          ("GET", "/api/runs/settings"): route_runs_settings,
          ("GET", "/api/runs/roots"): route_experiments_roots,
          ("POST", "/api/runs/roots"): route_experiments_roots}
