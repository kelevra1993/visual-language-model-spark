"""
Hyperparameter sweeps of the control panel: from one launch file, one configuration per combination of the values given
to some of its settings (every combination of a grid, or the values taken together, one per launch), written into a
sweep folder with a 'sweep.json' record and checked as a training would load them, so that the sweep page lists the run
of every file, queues them all (job_manager.py runs them a few at a time) and shows the test score each run reached.
Settings that give no run name token (the learning rate multipliers, the augmentation, the batch size) would send two
launches to the same run folder: the sweep then gives every file its own 'run_name_suffix'.
"""

import itertools
import json
import re
import shutil

from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List

import yaml

from vision_training.control_panel.configuration_files import (check_configuration_path, describe_launch,
                                                               replace_setting_values)
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest
from vision_training.control_panel.run_discovery import RUN_CONFIGURATION_FILE_NAME, summarize_run

# Setting of the last run name section, given to every file when two combinations would train the same run folder
RUN_NAME_SUFFIX_KEY = "ExperimentConfiguration.run_name_suffix"

# Most files a sweep writes, and the folder of the previews in the state folder
MAXIMUM_COMBINATIONS = 64
PREVIEW_FOLDER_NAME = "sweep_previews"

# Record of a sweep folder
SWEEP_RECORD_NAME = "sweep.json"

# Characters a sweep name keeps, those of a run name suffix
SWEEP_NAME_PATTERN = re.compile(pattern=r"^[A-Za-z0-9.\-]+$")


def build_combinations(settings: Dict[str, List[str]], mode: str) -> List[Dict[str, str]]:
    """
    Lists the combinations of a sweep: every combination of the values ('grid') or the values taken together, the
    first of every setting in the first launch ('paired', every setting then given as many values).

    Args:
        settings (Dict[str, List[str]]): The values of every swept setting, as YAML texts, keyed by dotted key.
        mode (str): 'grid' or 'paired'.

    Returns:
        List[Dict[str, str]]: The value of every swept setting in every launch.

    Raises:
        PanelError: If no setting is swept, a setting has no value, the paired settings have different numbers of
            values, the mode is unknown, or the sweep has more than MAXIMUM_COMBINATIONS launches.
    """
    if not settings or any(not values for values in settings.values()):
        raise PanelError(message="Give at least one setting with at least one value.")
    keys = list(settings)
    if mode == "grid":
        combinations = [dict(zip(keys, values)) for values in itertools.product(*settings.values())]
    elif mode == "paired":
        lengths = {len(values) for values in settings.values()}
        if len(lengths) != 1:
            raise PanelError(message=f"Paired settings need as many values each, got {sorted(lengths)}.")
        combinations = [dict(zip(keys, values)) for values in zip(*settings.values())]
    else:
        raise PanelError(message=f"Unknown sweep mode '{mode}', expected grid or paired.")
    if len(combinations) > MAXIMUM_COMBINATIONS:
        raise PanelError(message=f"The sweep has {len(combinations)} launches, more than {MAXIMUM_COMBINATIONS}.")
    return combinations


def write_sweep_files(base_text: str, combinations: List[Dict[str, str]], output_folder: Path,
                      sweep_name: str) -> List[Dict[str, Any]]:
    """
    Writes one configuration per combination into a folder and checks each as a training would load it; when two of
    them train the same run folder (settings without run name token), every file gets the run name suffix
    '<sweep name>-<number>' and is checked again.

    Args:
        base_text (str): The text of the base launch file.
        combinations (List[Dict[str, str]]): The values of every launch (build_combinations).
        output_folder (Path): The folder of the files, created if missing.
        sweep_name (str): The name of the sweep, the start of the file names and of the suffixes.

    Returns:
        List[Dict[str, Any]]: 'path', 'values', and the launch description (describe_launch) of every file.
    """
    output_folder.mkdir(parents=True, exist_ok=True)
    launches = []
    for launch_number, values in enumerate(combinations, start=1):
        path = output_folder / f"{sweep_name}_{launch_number:02d}.yaml"
        path.write_text(replace_setting_values(text=base_text, changes=values))
        launches.append({"path": str(path), "values": values})

    # Every launch checked, then given a suffix of its own when two of them share a run folder
    for launch in launches:
        launch["launch"] = describe_launch(configuration_path=Path(launch["path"]))
    run_folders = [launch["launch"].get("run_folder") for launch in launches if launch["launch"]["valid"]]
    if len(set(run_folders)) < len(run_folders):
        for launch_number, launch in enumerate(launches, start=1):
            changes = {**launch["values"], RUN_NAME_SUFFIX_KEY: json.dumps(f"{sweep_name}-{launch_number:02d}")}
            Path(launch["path"]).write_text(replace_setting_values(text=base_text, changes=changes))
            launch["launch"] = describe_launch(configuration_path=Path(launch["path"]))
    return launches


def check_sweep_request(request: PanelRequest) -> Dict[str, Any]:
    """
    Reads the sweep of a request: its base file, name, settings and mode, every swept setting checked to be a value of
    the base file and every value to be valid YAML.

    Args:
        request (PanelRequest): The request, with 'base_path', 'sweep_name', 'settings' and 'mode' in the body.

    Returns:
        Dict[str, Any]: 'base_path', 'base_text', 'sweep_name', 'combinations'.

    Raises:
        PanelError: If the name is not one of letters, digits, '-' and '.', or a value is not valid YAML.
    """
    base_path = check_configuration_path(path_text=request.require_body(name="base_path"), context=request.context)
    sweep_name = request.require_body(name="sweep_name")
    if not isinstance(sweep_name, str) or not SWEEP_NAME_PATTERN.match(string=sweep_name):
        raise PanelError(message=f"The sweep name must be letters, digits, '-' and '.', got {sweep_name!r}.")
    settings: Dict[str, List[str]] = {}
    for key, values in request.require_body(name="settings").items():
        settings[key] = [str(value).strip() for value in values if str(value).strip()]
        for value in settings[key]:
            try:
                yaml.safe_load(value)
            except yaml.YAMLError as error:
                raise PanelError(message=f"The value {value!r} of {key} is not valid YAML: {error}.") from error
    return {"base_path": base_path, "base_text": base_path.read_text(), "sweep_name": sweep_name,
            "combinations": build_combinations(settings=settings, mode=request.body.get("mode", "grid"))}


def route_preview_sweep(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the launches a sweep would write without writing them in the sweep folder: the files are written to a
    preview folder of the state folder, checked, then deleted.

    Args:
        request (PanelRequest): The request (check_sweep_request).

    Returns:
        Dict[str, Any]: 'launches', each with its 'values' and launch description.
    """
    sweep = check_sweep_request(request=request)
    preview_folder = request.context.state_folder / PREVIEW_FOLDER_NAME / f"{datetime.now():%Y%m%d-%H%M%S-%f}"
    try:
        launches = write_sweep_files(base_text=sweep["base_text"], combinations=sweep["combinations"],
                                     output_folder=preview_folder, sweep_name=sweep["sweep_name"])
    finally:
        shutil.rmtree(path=preview_folder, ignore_errors=True)
    return {"launches": [{"values": launch["values"], "launch": launch["launch"]} for launch in launches]}


def route_create_sweep(request: PanelRequest) -> Dict[str, Any]:
    """
    Writes the files of a sweep into its folder ('<base file folder>/sweeps/<sweep name>' unless 'output_folder' is
    given), refused when the folder already holds files, with the record 'sweep.json' of its base, settings and
    launches.

    Args:
        request (PanelRequest): The request (check_sweep_request), with an optional 'output_folder'.

    Returns:
        Dict[str, Any]: 'output_folder' and 'launches'.

    Raises:
        PanelError: If the sweep folder already holds files.
    """
    sweep = check_sweep_request(request=request)
    output_folder = Path(request.body.get("output_folder") or
                         sweep["base_path"].parent / "sweeps" / sweep["sweep_name"]).expanduser()
    check_configuration_path(path_text=str(output_folder / "probe.yaml"), context=request.context, must_exist=False)
    if output_folder.exists() and any(output_folder.iterdir()):
        raise PanelError(message=f"The folder {output_folder} already holds files; choose another sweep name.",
                         status=HTTPStatus.CONFLICT)
    launches = write_sweep_files(base_text=sweep["base_text"], combinations=sweep["combinations"],
                                 output_folder=output_folder, sweep_name=sweep["sweep_name"])
    record = {"created": datetime.now().isoformat(timespec="seconds"), "base_path": str(sweep["base_path"]),
              "sweep_name": sweep["sweep_name"], "mode": request.body.get("mode", "grid"),
              "launches": [{"path": launch["path"], "values": launch["values"],
                            "run_folder": launch["launch"].get("run_folder")} for launch in launches]}
    (output_folder / SWEEP_RECORD_NAME).write_text(json.dumps(obj=record, indent=2))
    return {"output_folder": str(output_folder), "launches": launches}


def find_sweeps(context: PanelContext) -> List[Dict[str, Any]]:
    """
    Lists the sweeps written from the panel in the launch folders of the repository, from their records.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        List[Dict[str, Any]]: The record of every sweep with its 'folder', the newest first.
    """
    sweeps = []
    for record_path in (context.repository_root / "vision_training" / "configurations").rglob(SWEEP_RECORD_NAME):
        sweeps.append({**json.loads(record_path.read_text()), "folder": str(record_path.parent)})
    return sorted(sweeps, key=lambda sweep: sweep["created"], reverse=True)


def route_list_sweeps(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the sweeps written from the panel.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'sweeps'.
    """
    return {"sweeps": find_sweeps(context=request.context)}


def route_sweep_results(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the results of a sweep written from the panel: the run of every launch with its headline test score (best
    and last), its progress and whether it trains, a launch whose run was never started left without summary.

    Args:
        request (PanelRequest): The request, with the sweep 'folder'.

    Returns:
        Dict[str, Any]: 'results', one per launch with its 'path', 'values', 'run_folder' and run 'summary' (None when
            the run folder holds no saved configuration yet).

    Raises:
        PanelError: If the folder is not one of a sweep written from the panel (404).
    """
    folder = request.require_query(name="folder")
    sweep = next((sweep for sweep in find_sweeps(context=request.context) if sweep["folder"] == folder), None)
    if sweep is None:
        raise PanelError(message=f"No sweep written from the panel in {folder}.", status=HTTPStatus.NOT_FOUND)
    results = []
    for launch in sweep["launches"]:
        run_folder = Path(launch["run_folder"]) if launch.get("run_folder") else None
        summary = summarize_run(run_folder=run_folder, experiments_root=run_folder.parent) \
            if run_folder is not None and (run_folder / RUN_CONFIGURATION_FILE_NAME).is_file() else None
        results.append({"path": launch["path"], "values": launch["values"], "run_folder": launch.get("run_folder"),
                        "summary": summary})
    return {"results": results}


ROUTES = {("POST", "/api/sweeps/preview"): route_preview_sweep,
          ("GET", "/api/sweeps/results"): route_sweep_results,
          ("POST", "/api/sweeps/create"): route_create_sweep,
          ("GET", "/api/sweeps/list"): route_list_sweeps}
