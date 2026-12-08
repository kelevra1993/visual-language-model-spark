"""
Export Sizes page of the control panel: the size of every file the models of some configurations would be turned into
(PyTorch weights, TorchScript, ONNX, TensorRT engines, training checkpoint) estimated before any of them is trained,
by scripts/deployment/estimate_export_sizes.py run as a job (job_manager.py), so that launch files, or variants of one
launch file (other image sizes, backbones, heads, written as the sweeps write their files, configuration_sweeps.py),
are compared side by side. Every estimate keeps its request and its results in '<state folder>/export_size_estimates/',
listed by the page.
"""

import json
import secrets

from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List

from vision_training.control_panel.configuration_files import check_configuration_path, replace_setting_values
from vision_training.control_panel.configuration_sweeps import build_combinations
from vision_training.control_panel.job_manager import get_job_manager
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest

# Folder of the estimates in the state folder, and the files of every estimate
ESTIMATES_FOLDER_NAME = "export_size_estimates"
REQUEST_FILE_NAME = "request.json"
RESULTS_FILE_NAME = "estimates.json"

# Script estimating the sizes, its CPU threads, and the priority it runs at next to the trainings
ESTIMATE_MODULE = "scripts.deployment.estimate_export_sizes"
ESTIMATE_THREADS = 4
ESTIMATE_NICENESS = "10"

# Most configurations of one estimate
MAXIMUM_CONFIGURATIONS = 24


def get_estimates_folder(context: PanelContext) -> Path:
    """
    Gives the folder of the estimates in the state folder, created at its first use.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        Path: The folder.
    """
    estimates_folder = context.state_folder / ESTIMATES_FOLDER_NAME
    estimates_folder.mkdir(parents=True, exist_ok=True)
    return estimates_folder


def write_variant_files(base_path: Path, settings: Dict[str, List[str]], mode: str,
                        variants_folder: Path) -> List[Dict[str, Any]]:
    """
    Writes one variant of a launch file per combination of the values of some of its settings, as a sweep writes its
    files, so that the estimate compares the sizes the settings give (the image size, the widths of the backbone).

    Args:
        base_path (Path): The launch file varied.
        settings (Dict[str, List[str]]): The values of every varied setting, as YAML texts, keyed by dotted key.
        mode (str): 'grid' (every combination) or 'paired' (the values taken together).
        variants_folder (Path): The folder of the variant files.

    Returns:
        List[Dict[str, Any]]: 'path' and 'label' (the values of the variant) of every variant.
    """
    base_text = base_path.read_text()
    variants_folder.mkdir(parents=True, exist_ok=True)
    variants = []
    for variant_number, values in enumerate(build_combinations(settings=settings, mode=mode), start=1):
        variant_path = variants_folder / f"variant_{variant_number:02d}.yaml"
        variant_path.write_text(replace_setting_values(text=base_text, changes=values))
        label = f"{base_path.stem}: " + ", ".join(f"{key.split('.')[-1]} {value}" for key, value in values.items())
        variants.append({"path": str(variant_path), "label": label})
    return variants


def route_start_estimate(request: PanelRequest) -> Dict[str, Any]:
    """
    Starts the estimate of the export sizes of some configurations, and of the variants of one launch file when
    settings are given, as a job writing its results into the folder of the estimate.

    Args:
        request (PanelRequest): The request, with 'paths' (configuration files, possibly empty) and optional
            'variant_base_path', 'settings' and 'mode' in the body.

    Returns:
        Dict[str, Any]: 'identifier' of the estimate and its 'job'.

    Raises:
        PanelError: If no configuration is given, or more than MAXIMUM_CONFIGURATIONS.
    """
    configurations = [{"path": str(check_configuration_path(path_text=path_text, context=request.context)),
                       "label": Path(path_text).stem} for path_text in request.require_body(name="paths")]
    identifier = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(nbytes=2)}"
    estimate_folder = get_estimates_folder(context=request.context) / identifier

    # Variants of one launch file, written into the folder of the estimate
    settings = request.body.get("settings") or {}
    if settings:
        base_path = check_configuration_path(path_text=request.require_body(name="variant_base_path"),
                                             context=request.context)
        configurations += write_variant_files(base_path=base_path, settings=settings,
                                              mode=request.body.get("mode", "grid"),
                                              variants_folder=estimate_folder / "variants")
    if not configurations:
        raise PanelError(message="Give at least one configuration file, or a launch file with varied settings.")
    if len(configurations) > MAXIMUM_CONFIGURATIONS:
        raise PanelError(message=f"{len(configurations)} configurations, more than {MAXIMUM_CONFIGURATIONS}.")

    # The script run at a lower priority than the trainings, its records written after every configuration
    estimate_folder.mkdir(parents=True, exist_ok=True)
    command = ["nice", "-n", ESTIMATE_NICENESS, str(request.context.python_executable), "-m", ESTIMATE_MODULE,
               "--configuration_paths"] + [configuration["path"] for configuration in configurations] + \
              ["--output_json", str(estimate_folder / RESULTS_FILE_NAME), "--threads", str(ESTIMATE_THREADS)]
    job = get_job_manager(context=request.context).launch_job(
        kind="estimate", title=f"Export sizes of {len(configurations)} configurations", command=command,
        related={"estimate_identifier": identifier})
    (estimate_folder / REQUEST_FILE_NAME).write_text(json.dumps(obj={
        "identifier": identifier, "created": datetime.now().isoformat(timespec="seconds"),
        "configurations": configurations, "settings": settings, "job_identifier": job["job_identifier"]}, indent=2))
    return {"identifier": identifier, "job": job}


def read_estimate(context: PanelContext, identifier: str) -> Dict[str, Any]:
    """
    Reads an estimate: its request, the records written so far by the script and the status of its job.

    Args:
        context (PanelContext): The context of the panel.
        identifier (str): The estimate.

    Returns:
        Dict[str, Any]: The request with 'records', 'complete' and 'job_status' ('removed' when its job was removed).

    Raises:
        PanelError: If no estimate has this identifier (404).
    """
    estimate_folder = get_estimates_folder(context=context) / identifier
    if "/" in identifier or not (estimate_folder / REQUEST_FILE_NAME).is_file():
        raise PanelError(message=f"No export size estimate {identifier}.", status=HTTPStatus.NOT_FOUND)
    estimate = json.loads((estimate_folder / REQUEST_FILE_NAME).read_text())
    results_path = estimate_folder / RESULTS_FILE_NAME
    results = json.loads(results_path.read_text()) if results_path.is_file() else {"complete": False, "records": []}
    job_manager = get_job_manager(context=context)
    try:
        job_status = job_manager.describe_job(job_folder=job_manager.get_job_folder(
            job_identifier=estimate["job_identifier"]))["status"]
    except PanelError:
        job_status = "removed"
    return {**estimate, "records": results["records"], "complete": results["complete"], "job_status": job_status}


def route_estimate(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers one estimate, followed by the page until it is complete or its job ended.

    Args:
        request (PanelRequest): The request, with the 'identifier' query parameter.

    Returns:
        Dict[str, Any]: The estimate (read_estimate).
    """
    return read_estimate(context=request.context, identifier=request.require_query(name="identifier"))


def route_list_estimates(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the estimates made before, the newest first, with their configurations.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'estimates', each with its 'identifier', 'created', 'configurations' and 'job_identifier'.
    """
    estimates = [json.loads(request_path.read_text()) for request_path in
                 get_estimates_folder(context=request.context).glob(f"*/{REQUEST_FILE_NAME}")]
    return {"estimates": sorted(estimates, key=lambda estimate: estimate["created"], reverse=True)}


ROUTES = {("POST", "/api/export_sizes/estimate"): route_start_estimate,
          ("GET", "/api/export_sizes/estimate"): route_estimate,
          ("GET", "/api/export_sizes/list"): route_list_estimates}
