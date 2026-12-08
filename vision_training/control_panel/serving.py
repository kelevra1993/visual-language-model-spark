"""
Serving routes of the control panel, behind its Serving page: the Triton server of
vision_training/deployment/triton/docker-compose.yml (its container read with docker, its health, the models of its
repository with their configuration, metadata and inference statistics read with tritonclient over gRPC, its logs, and
its start, stop and restart run as jobs of job_manager.py after a confirmation of the page), the model repositories
written by deployment/export_model.py (the served_models folder the compose file mounts, and the '<run>/Exports/'
repositories of the temperature explorer) with their files and the run each model came from when an export recorded
it, the exports and parity reports of every run, a test request sending an image to a served model with the inputs of
deployment_utilities.py, and the results of the serving benchmark of scripts/deployment (results.csv and
test_metrics.csv). The page launches the exports, the throughput measurement and the half precision trial through the
forms of the scripts page.
"""

import base64
import binascii
import json
import re
import secrets
import shutil
import subprocess
import time
import numpy as np
import tritonclient.grpc as triton_client

from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List, Optional
from tritonclient.utils import InferenceServerException

from vision_training.configuration_processing.configuration_loader import load_experiment_configuration
from vision_training.control_panel.job_manager import get_job_manager
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest, check_readable_path
from vision_training.control_panel.run_details import list_checkpoints, read_csv_table
from vision_training.control_panel.run_discovery import (RUN_CONFIGURATION_FILE_NAME, check_run_folder, list_runs,
                                                         summarize_run)
from vision_training.deployment.deployment_utilities import (check_served_input_names, load_inference_inputs,
                                                             run_triton_inference)
from vision_training.deployment.detection_deployment import DEPLOYED_THRESHOLDS_FILE_NAME
from vision_training.deployment.explorer_export import (EXPORT_LOG_FILE_NAME, EXPORT_RECORD_FILE_NAME,
                                                        EXPORTS_FOLDER_NAME, PARTIAL_EXPORT_SUFFIX)
from vision_training.deployment.export_model import DEFAULT_REPOSITORY, STAGING_FOLDER_PREFIX
from vision_training.deployment.export_parity import PARITY_FOLDER_NAME, SUMMARY_JSON_NAME
from vision_training.deployment.export_specifications import TASK_MODEL_NAMES
from vision_training.deployment.input_contract import PREPROCESSING_FILE_NAME
from vision_training.deployment.run_inference import DEFAULT_IMAGE_FOLDER, DEFAULT_INFERENCE_SETTINGS

# Docker compose file of the deployed Triton server, next to the model repository it mounts (the default repository
# of export_model.py)
COMPOSE_FILE = DEFAULT_REPOSITORY.parent / "docker-compose.yml"

# Ports Triton listens on inside its container, published on the machine by the compose file
TRITON_CONTAINER_PORTS = {"http": 8000, "grpc": 8001, "metrics": 8002}

# Commands of the compose file run as jobs by the start, stop and restart buttons (restart reloads the models, the
# server loading its repository only when it starts), with their titles
CONTROL_ARGUMENTS = {"start": ["up", "--detach"], "stop": ["stop"], "restart": ["restart"]}
CONTROL_TITLES = {"start": "Start the Triton server", "stop": "Stop the Triton server",
                  "restart": "Restart the Triton server"}

# Folder of the half precision trials of a run, written by scripts/deployment/check_half_precision_parity.py
# (HALF_PRECISION_PARITY_FOLDER_NAME there, not imported: the package never imports the scripts folder)
HALF_PRECISION_PARITY_FOLDER_NAME = "Half_Precision_Parity"

# Copies of the serving benchmark results committed with its plan (serving_benchmark_plan.md: the sweep, then the test
# metrics measured again after the NMS fix of the detectors), each named '<prefix>_results.csv' and
# '<prefix>_test_metrics.csv', and the file names the two benchmark drivers write into their benchmark folder
COMMITTED_BENCHMARK_FOLDER = Path("documentation") / "architecture_benchmarking"
COMMITTED_BENCHMARK_PREFIX = "serving_benchmark"
BENCHMARK_RESULTS_FILE_NAME = "results.csv"
BENCHMARK_METRICS_FILE_NAME = "test_metrics.csv"
BENCHMARK_MODULES = ["scripts.deployment.benchmark_serving_formats", "scripts.deployment.evaluate_served_formats"]

# Waits of the docker commands and of the gRPC health and statistics requests, so that a stopped server or a busy
# docker daemon answers the page quickly
DOCKER_TIMEOUT_SECONDS = 20.0
SERVER_TIMEOUT_SECONDS = 3.0

# Parts of the details of a served model shown by the model dialog of the page
MODEL_DETAIL_PARTS = ["ready", "configuration", "metadata", "statistics"]

# Lines of the container log sent by default and at most
DEFAULT_LOG_LINES = 300
MAXIMUM_LOG_LINES = 5000

# Requests of a test sent at most (one per image of a folder), and the values of every output shown
MAXIMUM_TEST_REQUESTS = 8
FIRST_VALUES_SHOWN = 12

# Folder of the state folder receiving the images uploaded for a test request, removed once they are read
TEST_REQUESTS_FOLDER_NAME = "serving_test_requests"

# Addresses of the Triton servers the panel queries: this machine only
SERVER_ADDRESS_PATTERN = re.compile(pattern=r"^(localhost|127\.0\.0\.1):\d{1,5}$")

# Settings of a config.pbtxt shown in the model list
CONFIGURATION_SETTING_PATTERNS = {"platform": re.compile(pattern=r'^platform:\s*"([^"]+)"', flags=re.MULTILINE),
                                  "backend": re.compile(pattern=r'^backend:\s*"([^"]+)"', flags=re.MULTILINE),
                                  "max_batch_size": re.compile(pattern=r"^max_batch_size:\s*(\d+)",
                                                               flags=re.MULTILINE)}

# The compose settings read once per change of the compose file
COMPOSE_CACHE: Dict[str, Any] = {"modified": None, "settings": None}


def run_docker_command(arguments: List[str], merge_error_output: bool) -> subprocess.CompletedProcess:
    """
    Runs a docker command for the serving routes (the compose configuration, the state and logs of a container), so
    that a missing docker or a daemon that does not answer is told to the page with the command.

    Args:
        arguments (List[str]): The arguments after 'docker'.
        merge_error_output (bool): Whether the error output is written into the output, in order (the container log,
            whose lines Triton writes to both).

    Returns:
        subprocess.CompletedProcess: The finished command, its output as text.

    Raises:
        PanelError: If the docker command is not found, or does not answer within DOCKER_TIMEOUT_SECONDS.
    """
    if shutil.which(cmd="docker") is None:
        raise PanelError(message="The docker command is not found on this machine: the Triton server runs in Docker.",
                         status=HTTPStatus.SERVICE_UNAVAILABLE)
    try:
        return subprocess.run(args=["docker"] + arguments, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT if merge_error_output else subprocess.PIPE, text=True,
                              timeout=DOCKER_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired as error:
        raise PanelError(message=f"'docker {' '.join(arguments)}' did not answer within {DOCKER_TIMEOUT_SECONDS:g} "
                                 f"seconds.", status=HTTPStatus.GATEWAY_TIMEOUT) from error


def read_compose_settings() -> Dict[str, Any]:
    """
    Reads the deployed server from its compose file as docker compose resolves it (container name, image, published
    ports, model repository mounted and command), so that the status, the logs and the buttons of the page follow the
    compose file rather than a copy of its values. The settings are read again only when the file changes.

    Returns:
        Dict[str, Any]: 'compose_file', 'project', 'service', 'container_name', 'image', the 'http_port',
            'grpc_port' and 'metrics_port' published on the machine, the 'repository' folder mounted as the model
            repository and the 'command' of the container.

    Raises:
        PanelError: If docker compose cannot read the file, or the file does not hold one Triton service mounting
            its model repository.
    """
    modified = COMPOSE_FILE.stat().st_mtime
    if COMPOSE_CACHE["modified"] == modified:
        return COMPOSE_CACHE["settings"]
    completed = run_docker_command(arguments=["compose", "--file", str(COMPOSE_FILE), "config", "--format", "json"],
                                   merge_error_output=False)
    if completed.returncode != 0:
        raise PanelError(message=f"docker compose cannot read {COMPOSE_FILE}: {completed.stderr.strip()}")
    configuration = json.loads(completed.stdout)
    if len(configuration["services"]) != 1:
        raise PanelError(message=f"Expected one service in {COMPOSE_FILE}, got {list(configuration['services'])}.")
    service_name, service = next(iter(configuration["services"].items()))

    # Ports published on the machine, keyed by the port Triton listens on in the container
    published_ports = {int(port["target"]): int(port["published"]) for port in service["ports"]}
    missing_ports = [name for name, port in TRITON_CONTAINER_PORTS.items() if port not in published_ports]
    if missing_ports:
        raise PanelError(message=f"The compose file {COMPOSE_FILE} publishes no port for the {missing_ports} "
                                 f"endpoints of Triton ({TRITON_CONTAINER_PORTS}).")

    # Model repository: the folder mounted where the command of the container reads it
    repository_targets = [argument.split("=", maxsplit=1)[1] for argument in service["command"]
                          if argument.startswith("--model-repository=")]
    repository_sources = [volume["source"] for volume in service["volumes"] if volume["target"] in repository_targets]
    if len(repository_sources) != 1:
        raise PanelError(message=f"Expected one folder mounted as the model repository {repository_targets} in "
                                 f"{COMPOSE_FILE}, got {repository_sources}.")
    settings = {"compose_file": str(COMPOSE_FILE), "project": configuration["name"], "service": service_name,
                "container_name": service["container_name"], "image": service["image"],
                "http_port": published_ports[TRITON_CONTAINER_PORTS["http"]],
                "grpc_port": published_ports[TRITON_CONTAINER_PORTS["grpc"]],
                "metrics_port": published_ports[TRITON_CONTAINER_PORTS["metrics"]],
                "repository": repository_sources[0], "command": service["command"]}
    COMPOSE_CACHE.update({"modified": modified, "settings": settings})
    return settings


def inspect_container(container_name: str) -> Optional[Dict[str, Any]]:
    """
    Reads the state of a container (running or not, since when, its exit code), None when no container has this name
    (the compose server never started, or removed).

    Args:
        container_name (str): The container name.

    Returns:
        Optional[Dict[str, Any]]: 'name', 'status' ('running', 'exited', 'created'...), 'running', 'started_at',
            'finished_at', 'exit_code', 'error' and 'image'.

    Raises:
        PanelError: If docker answers with another error than a missing container.
    """
    completed = run_docker_command(arguments=["inspect", "--type", "container", container_name],
                                   merge_error_output=False)
    if completed.returncode != 0:
        if "no such" in completed.stderr.lower():
            return None
        raise PanelError(message=f"docker inspect {container_name} failed: {completed.stderr.strip()}")
    container = json.loads(completed.stdout)[0]
    state = container["State"]
    return {"name": container_name, "status": state["Status"], "running": state["Running"],
            "started_at": state["StartedAt"], "finished_at": state["FinishedAt"], "exit_code": state["ExitCode"],
            "error": state["Error"], "image": container["Config"]["Image"]}


def list_triton_containers(image: str) -> List[Dict[str, Any]]:
    """
    Lists every container of the Triton image, running or stopped: the deployed server, and the temporary servers of
    an export check (export-tensorrt-check-triton-<process>, export-parity-triton-<process>) or of the serving
    benchmark, so that the page tells why the GPU is busy and shows their logs.

    Args:
        image (str): The Triton image of the compose file.

    Returns:
        List[Dict[str, Any]]: 'name', 'state', 'status', 'ports' and 'created' of every container.

    Raises:
        PanelError: If docker cannot list the containers.
    """
    completed = run_docker_command(arguments=["ps", "--all", "--filter", f"ancestor={image}", "--format",
                                              "{{json .}}"], merge_error_output=False)
    if completed.returncode != 0:
        raise PanelError(message=f"docker ps failed: {completed.stderr.strip()}")
    containers = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        container = json.loads(line)
        containers.append({"name": container["Names"], "state": container["State"], "status": container["Status"],
                           "ports": container["Ports"], "created": container["CreatedAt"]})
    return containers


def check_server_address(address: str) -> str:
    """
    Checks the gRPC address of a Triton server a page asks to query, so that the panel only queries the servers of
    this machine (the deployed one, or a temporary one on other ports).

    Args:
        address (str): The address, '<host>:<port>'.

    Returns:
        str: The address.

    Raises:
        PanelError: If the address is not 'localhost:<port>' or '127.0.0.1:<port>'.
    """
    if SERVER_ADDRESS_PATTERN.fullmatch(string=address) is None:
        raise PanelError(message=f"Expected a gRPC address of this machine, 'localhost:<port>' or "
                                 f"'127.0.0.1:<port>', got {address!r}.")
    return address


def get_default_server_address() -> str:
    """
    Gives the gRPC address of the deployed server: the port the compose file publishes, or the address of
    run_inference.py when docker cannot read the compose file.

    Returns:
        str: The address, e.g. 'localhost:8001'.
    """
    try:
        return f"localhost:{read_compose_settings()['grpc_port']}"
    except PanelError:
        return DEFAULT_INFERENCE_SETTINGS["url"]


def read_count(statistic: Dict[str, Any], key: str) -> int:
    """
    Reads a count of the JSON answer of Triton, written as text (64-bit integers) and left out when it is zero (the
    protocol buffer JSON omits default values).

    Args:
        statistic (Dict[str, Any]): A part of the answer, e.g. the 'success' statistic of a model.
        key (str): The count, e.g. 'count' or 'ns'.

    Returns:
        int: The count, 0 when the answer leaves it out.
    """
    return int(statistic[key]) if key in statistic else 0


def summarize_duration_statistic(statistic: Dict[str, Any]) -> Dict[str, Any]:
    """
    Turns a duration statistic of Triton (a count and its total nanoseconds) into its count and its average time per
    request in milliseconds, for the statistics tables of the page.

    Args:
        statistic (Dict[str, Any]): The statistic, {'count': '12', 'ns': '3456789'} (keys left out when zero).

    Returns:
        Dict[str, Any]: 'count' and 'average_milliseconds' (None without any request).
    """
    count = read_count(statistic=statistic, key="count")
    total_nanoseconds = read_count(statistic=statistic, key="ns")
    return {"count": count, "average_milliseconds": total_nanoseconds / count / 1e6 if count else None}


def summarize_model_statistics(model_statistics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Summarizes the inference statistics of one model version answered by Triton: the requests answered and failed,
    the batches run, the time of the last request and the average time of every step of a request, with the same
    times per batch size, so that the page shows how the model is used and where its requests spend their time.

    Args:
        model_statistics (Dict[str, Any]): One entry of the 'model_stats' of the statistics answer.

    Returns:
        Dict[str, Any]: 'name', 'version', 'inference_count', 'execution_count', 'last_inference' (Unix time in
            seconds, None before any request), 'steps' (summarize_duration_statistic of 'success', 'fail', 'queue',
            'compute_input', 'compute_infer' and 'compute_output') and 'batches' ('batch_size' and the compute
            steps).
    """
    # The protocol buffer JSON leaves out the parts holding only zeros (a model never queried), read as empty
    inference_statistics = model_statistics.get("inference_stats", {})
    last_inference_milliseconds = read_count(statistic=model_statistics, key="last_inference")
    steps = {step: summarize_duration_statistic(statistic=inference_statistics.get(step, {}))
             for step in ["success", "fail", "queue", "compute_input", "compute_infer", "compute_output"]}
    batches = [{"batch_size": read_count(statistic=batch, key="batch_size"),
                **{step: summarize_duration_statistic(statistic=batch.get(step, {}))
                   for step in ["compute_input", "compute_infer", "compute_output"]}}
               for batch in model_statistics.get("batch_stats", [])]
    return {"name": model_statistics["name"], "version": model_statistics.get("version", ""),
            "inference_count": read_count(statistic=model_statistics, key="inference_count"),
            "execution_count": read_count(statistic=model_statistics, key="execution_count"),
            "last_inference": last_inference_milliseconds / 1000 if last_inference_milliseconds else None,
            "steps": steps, "batches": sorted(batches, key=lambda batch: batch["batch_size"])}


def read_server_status(address: str) -> Dict[str, Any]:
    """
    Asks a Triton server over gRPC whether it is live and ready, its version, the models of its repository with their
    state and the inference statistics of the loaded ones, so that the page tells a stopped server from a server
    whose model failed to load. A server that does not answer is described as such rather than raising.

    Args:
        address (str): The gRPC address of the server.

    Returns:
        Dict[str, Any]: 'address', 'reachable', and when reachable 'live', 'ready', 'version', 'extensions' and
            'models' (name, version, state, reason and the statistics of every version loaded), else 'error'.
    """
    client = triton_client.InferenceServerClient(url=address)
    try:
        live = client.is_server_live(client_timeout=SERVER_TIMEOUT_SECONDS)
        ready = client.is_server_ready(client_timeout=SERVER_TIMEOUT_SECONDS)
        metadata = client.get_server_metadata(as_json=True, client_timeout=SERVER_TIMEOUT_SECONDS)
        index = client.get_model_repository_index(as_json=True, client_timeout=SERVER_TIMEOUT_SECONDS)
        statistics = client.get_inference_statistics(as_json=True, client_timeout=SERVER_TIMEOUT_SECONDS)
    except InferenceServerException as error:
        return {"address": address, "reachable": False, "error": error.message()}
    finally:
        client.close()

    # Statistics of every loaded model version, joined to the models of the repository index (the protocol buffer
    # JSON leaves out an empty version, state or reason)
    statistics_by_model = {(model_statistics["name"], model_statistics.get("version", "")):
                           summarize_model_statistics(model_statistics=model_statistics)
                           for model_statistics in statistics.get("model_stats", [])}
    models = [{"name": model["name"], "version": model.get("version", ""), "state": model.get("state", "UNKNOWN"),
               "reason": model.get("reason", ""), "task": find_model_task(model_name=model["name"]),
               "statistics": statistics_by_model.get((model["name"], model.get("version", "")))}
              for model in index.get("models", [])]
    return {"address": address, "reachable": True, "live": live, "ready": ready, "version": metadata["version"],
            "extensions": metadata.get("extensions", []), "models": models}


def find_model_task(model_name: str) -> Optional[str]:
    """
    Finds the task of a served model from its name, '<model name of the task>_<format>' (TASK_MODEL_NAMES), so that
    the page proposes the runs of that task for a test request.

    Args:
        model_name (str): The Triton model name, e.g. 'image_classifier_onnx' or 'frame_selector_onnx_ensemble'.

    Returns:
        Optional[str]: The task, None for a model of no task of the repository.
    """
    for task, task_model_name in TASK_MODEL_NAMES.items():
        if model_name.startswith(f"{task_model_name}_"):
            return task
    return None


def route_serving_status(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the state of the deployed Triton server: its compose settings, its container, the other Triton
    containers of the machine, whether the image is on the machine, the commands of the start, stop and restart
    buttons, and the answer of the server itself (health, version, models and statistics). A docker that cannot be
    reached is reported in 'docker_error' while the server is still asked over gRPC.

    Args:
        request (PanelRequest): The request, with an optional gRPC 'address' (the deployed server by default).

    Returns:
        Dict[str, Any]: 'compose', 'container', 'triton_containers', 'image_present', 'repository_exists',
            'commands', 'docker_error' and 'server' (read_server_status).
    """
    compose_settings, container, triton_containers, image_present, docker_error = None, None, [], None, None
    try:
        compose_settings = read_compose_settings()
        container = inspect_container(container_name=compose_settings["container_name"])
        triton_containers = list_triton_containers(image=compose_settings["image"])
        image_present = run_docker_command(arguments=["image", "inspect", compose_settings["image"]],
                                           merge_error_output=False).returncode == 0
    except PanelError as error:
        docker_error = error.message
    address = check_server_address(address=request.query.get("address") or get_default_server_address())
    return {"compose": compose_settings, "container": container, "triton_containers": triton_containers,
            "image_present": image_present, "docker_error": docker_error,
            "repository_exists": Path(compose_settings["repository"]).is_dir() if compose_settings else None,
            "commands": {action: ["docker", "compose", "--file", str(COMPOSE_FILE)] + arguments
                         for action, arguments in CONTROL_ARGUMENTS.items()},
            "server": read_server_status(address=address)}


def ask_model_part(client: triton_client.InferenceServerClient, part: str, model_name: str, version: str) -> Any:
    """
    Asks a Triton server one part of the details of a served model for the model dialog of the page: whether it is
    ready, its configuration, its metadata (inputs and outputs with their shapes) or the statistics of its versions.

    Args:
        client (triton_client.InferenceServerClient): The gRPC client of the server.
        part (str): One of MODEL_DETAIL_PARTS.
        model_name (str): The Triton model name.
        version (str): The model version, '' for the version the server chooses (or every version, for the
            statistics).

    Returns:
        Any: True or False for 'ready', the configuration or metadata as JSON, or the summarize_model_statistics of
            every version.

    Raises:
        InferenceServerException: If the server refuses the request (an unknown model, no metadata for a model that
            failed to load).
        ValueError: If the part is unknown.
    """
    if part == "ready":
        return client.is_model_ready(model_name=model_name, model_version=version,
                                     client_timeout=SERVER_TIMEOUT_SECONDS)
    if part == "configuration":
        return client.get_model_config(model_name=model_name, model_version=version, as_json=True,
                                       client_timeout=SERVER_TIMEOUT_SECONDS)["config"]
    if part == "metadata":
        return client.get_model_metadata(model_name=model_name, model_version=version, as_json=True,
                                         client_timeout=SERVER_TIMEOUT_SECONDS)
    if part == "statistics":
        statistics = client.get_inference_statistics(model_name=model_name, model_version=version, as_json=True,
                                                     client_timeout=SERVER_TIMEOUT_SECONDS)
        return [summarize_model_statistics(model_statistics=model_statistics)
                for model_statistics in statistics.get("model_stats", [])]
    raise ValueError(f"Unknown part {part!r} of a served model, expected one of {MODEL_DETAIL_PARTS}.")


def route_served_model(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the details of one model of a Triton server: its configuration and metadata (inputs and outputs with
    their shapes) and the statistics of its versions, every part that Triton refuses (a model that failed to load has
    no metadata) given with its error instead.

    Args:
        request (PanelRequest): The request, with the 'model' name, an optional 'version' and gRPC 'address'.

    Returns:
        Dict[str, Any]: 'model', 'ready', 'configuration', 'metadata', 'statistics' (summarize_model_statistics of
            every version) and 'errors' (the error of every part Triton refused).
    """
    model_name = request.require_query(name="model")
    version = request.query.get("version", "")
    address = check_server_address(address=request.query.get("address") or get_default_server_address())
    client = triton_client.InferenceServerClient(url=address)
    answer: Dict[str, Any] = {"model": model_name, "address": address, "errors": {}}
    try:
        # Each part is asked on its own, so that a model without metadata still shows its configuration
        for part in MODEL_DETAIL_PARTS:
            try:
                answer[part] = ask_model_part(client=client, part=part, model_name=model_name, version=version)
            except InferenceServerException as error:
                answer[part] = None
                answer["errors"][part] = error.message()
    finally:
        client.close()
    return answer


def route_container_logs(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the last lines of the log of a Triton container (the deployed server or a temporary one of an export
    check or a benchmark), so that a model that fails to load or a server that stops is explained on the page.

    Args:
        request (PanelRequest): The request, with the 'container' name and an optional number of 'lines'.

    Returns:
        Dict[str, Any]: 'container', 'lines' and 'text'.

    Raises:
        PanelError: If the container is not a container of the Triton image, or docker cannot read its log.
    """
    container_name = request.require_query(name="container")
    line_text = request.query.get("lines", str(DEFAULT_LOG_LINES))
    if not line_text.isdigit():
        raise PanelError(message=f"Expected a number of log lines, got {line_text!r}.")
    line_count = min(max(int(line_text), 1), MAXIMUM_LOG_LINES)
    compose_settings = read_compose_settings()
    allowed_names = [container["name"] for container in list_triton_containers(image=compose_settings["image"])]
    if container_name not in allowed_names:
        raise PanelError(message=f"The container {container_name} is not a container of the Triton image "
                                 f"{compose_settings['image']} ({', '.join(allowed_names) or 'none on the machine'}).",
                         status=HTTPStatus.NOT_FOUND)
    completed = run_docker_command(arguments=["logs", "--tail", str(line_count), container_name],
                                   merge_error_output=True)
    if completed.returncode != 0:
        raise PanelError(message=f"docker logs {container_name} failed: {completed.stdout.strip()}")
    return {"container": container_name, "lines": line_count, "text": completed.stdout}


def route_control_server(request: PanelRequest) -> Dict[str, Any]:
    """
    Starts, stops or restarts the deployed Triton server with its compose file, as a job of the panel whose console
    shows the docker compose output. The page asks a confirmation first, which the body must carry. A start is
    refused while the model repository the compose file mounts does not exist, docker creating a missing mounted
    folder owned by root, which the next export could not write.

    Args:
        request (PanelRequest): The request, with the 'action' ('start', 'stop' or 'restart') and 'confirmed' in the
            body.

    Returns:
        Dict[str, Any]: The job description.

    Raises:
        PanelError: If the action is unknown, not confirmed, or the model repository is missing for a start.
    """
    action = request.require_body(name="action")
    if action not in CONTROL_ARGUMENTS:
        raise PanelError(message=f"Unknown action {action!r}, expected one of {list(CONTROL_ARGUMENTS)}.")
    if request.body.get("confirmed") is not True:
        raise PanelError(message=f"The action '{action}' of the Triton server needs the confirmation of the page.")
    compose_settings = read_compose_settings()
    if action in ["start", "restart"] and not Path(compose_settings["repository"]).is_dir():
        raise PanelError(message=f"No model repository at {compose_settings['repository']}: export a run with "
                                 f"export_model.py first (docker would create the folder owned by root).")
    command = ["docker", "compose", "--file", str(COMPOSE_FILE)] + CONTROL_ARGUMENTS[action]
    return get_job_manager(context=request.context).launch_job(
        kind="serving", title=CONTROL_TITLES[action], command=command,
        related={"compose_file": str(COMPOSE_FILE), "action": action, "container": compose_settings["container_name"]})


def read_json_file(path: Path) -> Optional[Dict[str, Any]]:
    """
    Reads a JSON record of an export (export record, parity summary, preprocessing, thresholds), None when the
    export did not write it.

    Args:
        path (Path): The file.

    Returns:
        Optional[Dict[str, Any]]: Its content.
    """
    return json.loads(path.read_text()) if path.is_file() else None


def measure_folder_size(folder: Path) -> int:
    """
    Adds up the sizes of the files of a folder and its subfolders (an exported model, an export repository).

    Args:
        folder (Path): The folder.

    Returns:
        int: The size in bytes.
    """
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


def find_model_provenance(version_folder: Path, export_record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Finds the run, iteration and weights a served model was exported from, when the export recorded them: the parity
    summary copied next to the model by an export with test_split_parity, or the export record of a repository of
    '<run>/Exports/' (the temperature explorer), or else the class thresholds file a detector was exported with.

    Args:
        version_folder (Path): The version folder of the model, '<model>/<version>/'.
        export_record (Optional[Dict[str, Any]]): The export record of the repository, None outside '<run>/Exports/'.

    Returns:
        Optional[Dict[str, Any]]: 'source' (the file read), 'run', 'iteration', 'weights' and 'date' (None when the
            source does not say), None when no export recorded it.
    """
    parity_summary = read_json_file(path=version_folder / SUMMARY_JSON_NAME)
    if parity_summary is not None:
        return {"source": str(version_folder / SUMMARY_JSON_NAME), "run": parity_summary["run"],
                "iteration": parity_summary["iteration"], "weights": parity_summary["weights"],
                "date": parity_summary["created_at"]}
    if export_record is not None:
        return {"source": EXPORT_RECORD_FILE_NAME, "run": export_record["run_folder"],
                "iteration": export_record["iteration"],
                "weights": "EMA weights" if export_record["use_averaged_weights"] else "trained weights",
                "date": export_record["exported_at"]}
    thresholds_record = read_json_file(path=version_folder / DEPLOYED_THRESHOLDS_FILE_NAME)
    if thresholds_record is not None and thresholds_record["class_thresholds_file"] is not None:
        return {"source": str(version_folder / DEPLOYED_THRESHOLDS_FILE_NAME), "run": None, "iteration": None,
                "weights": None, "date": None, "class_thresholds_file": thresholds_record["class_thresholds_file"]}
    return None


def describe_model_repository(repository: Path) -> Dict[str, Any]:
    """
    Describes a Triton model repository written by export_model.py: every model folder with its configuration
    settings, its task and its versions, each with its files and sizes, its input contract and the run it came from
    when recorded, and the staging folders of an export running or stopped halfway next to it.

    Args:
        repository (Path): The model repository.

    Returns:
        Dict[str, Any]: 'path', 'exists', 'export_record' (of a '<run>/Exports/' repository), 'models',
            'staging_folders' and 'size'.
    """
    if not repository.is_dir():
        return {"path": str(repository), "exists": False, "export_record": None, "models": [], "staging_folders": [],
                "size": 0}
    export_record = read_json_file(path=repository / EXPORT_RECORD_FILE_NAME)
    models = []
    for model_folder in sorted(repository.iterdir()):
        configuration_path = model_folder / "config.pbtxt"
        if not model_folder.is_dir() or not configuration_path.is_file():
            continue
        configuration_text = configuration_path.read_text()
        settings = {name: match.group(1) for name, pattern in CONFIGURATION_SETTING_PATTERNS.items()
                    if (match := pattern.search(string=configuration_text)) is not None}

        # Every version folder with its files, its input contract and where it came from
        versions = []
        version_folders = [folder for folder in model_folder.iterdir() if folder.is_dir() and folder.name.isdigit()]
        for version_folder in sorted(version_folders, key=lambda folder: int(folder.name)):
            files = [{"name": path.name, "path": str(path), "size": path.stat().st_size,
                      "modified": path.stat().st_mtime} for path in sorted(version_folder.iterdir()) if path.is_file()]
            versions.append({"version": int(version_folder.name), "path": str(version_folder), "files": files,
                             "size": sum(file["size"] for file in files),
                             "modified": max((file["modified"] for file in files), default=None),
                             "preprocessing": read_json_file(path=version_folder / PREPROCESSING_FILE_NAME),
                             "provenance": find_model_provenance(version_folder=version_folder,
                                                                 export_record=export_record)})
        models.append({"name": model_folder.name, "path": str(model_folder),
                       "task": find_model_task(model_name=model_folder.name),
                       "configuration_path": str(configuration_path), "configuration_text": configuration_text,
                       "settings": settings, "versions": versions,
                       "size": sum(version["size"] for version in versions)})
    staging_folders = [str(folder) for folder in sorted(repository.parent.iterdir())
                       if folder.is_dir() and folder.name.startswith(STAGING_FOLDER_PREFIX)]
    return {"path": str(repository), "exists": True, "export_record": export_record, "models": models,
            "staging_folders": staging_folders, "size": sum(model["size"] for model in models)}


def list_known_repositories(context: PanelContext) -> List[Dict[str, Any]]:
    """
    Lists the model repositories the page proposes: the one the compose file serves (the default of
    export_model.py) and the finished '<run>/Exports/' repositories of every run of the experiments folders.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        List[Dict[str, Any]]: 'path' and 'title' of every repository, the served one first.
    """
    repositories = [{"path": str(DEFAULT_REPOSITORY),
                     "title": "Served by docker-compose.yml (export_model.py default)"}]
    for run in list_runs(context=context, refresh=False):
        exports_folder = Path(run["run_folder"]) / EXPORTS_FOLDER_NAME
        if not exports_folder.is_dir():
            continue
        for export_folder in sorted(exports_folder.iterdir()):
            if export_folder.is_dir() and not export_folder.name.endswith(PARTIAL_EXPORT_SUFFIX) and \
                    not export_folder.name.startswith(STAGING_FOLDER_PREFIX):
                repositories.append({"path": str(export_folder),
                                     "title": f"{run['run_name']} / {EXPORTS_FOLDER_NAME}/{export_folder.name}"})
    return repositories


def route_model_repository(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers a model repository with its models (describe_model_repository) and the repositories the page proposes.

    Args:
        request (PanelRequest): The request, with an optional 'path' (the repository the compose file serves by
            default).

    Returns:
        Dict[str, Any]: The description of the repository, 'served' (True for the repository of the compose file)
            and 'known_repositories'.
    """
    repository = check_readable_path(path=Path(request.query.get("path") or str(DEFAULT_REPOSITORY)),
                                     context=request.context)
    return {**describe_model_repository(repository=repository), "served": repository == DEFAULT_REPOSITORY.resolve(),
            "known_repositories": list_known_repositories(context=request.context)}


def describe_run_exports(run_folder: Path) -> Dict[str, Any]:
    """
    Describes the exports of a run: the Triton repositories of '<run>/Exports/' (the exports of the temperature
    explorer, with their record, models, size and console log, an unfinished one ending with '.partial'), and the
    reports of '<run>/Export_Parity/' (test split parity of export_model.py) and '<run>/Half_Precision_Parity/'
    (check_half_precision_parity.py) with their Markdown summaries.

    Args:
        run_folder (Path): The run folder.

    Returns:
        Dict[str, Any]: 'exports' and 'reports', each newest first.
    """
    exports = []
    exports_folder = run_folder / EXPORTS_FOLDER_NAME
    if exports_folder.is_dir():
        for export_folder in exports_folder.iterdir():
            if not export_folder.is_dir() or export_folder.name.startswith(STAGING_FOLDER_PREFIX):
                continue
            log_path = export_folder / EXPORT_LOG_FILE_NAME
            exports.append({"name": export_folder.name, "path": str(export_folder),
                            "partial": export_folder.name.endswith(PARTIAL_EXPORT_SUFFIX),
                            "record": read_json_file(path=export_folder / EXPORT_RECORD_FILE_NAME),
                            "models": sorted(folder.name for folder in export_folder.iterdir()
                                             if (folder / "config.pbtxt").is_file()),
                            "log_path": str(log_path) if log_path.is_file() else None,
                            "size": measure_folder_size(folder=export_folder),
                            "modified": export_folder.stat().st_mtime})

    # Parity reports of the exports and of the half precision trials, their summaries read by the page when opened
    reports = []
    for folder_name, kind in [(PARITY_FOLDER_NAME, "Export parity"),
                              (HALF_PRECISION_PARITY_FOLDER_NAME, "Half precision parity")]:
        reports_folder = run_folder / folder_name
        if not reports_folder.is_dir():
            continue
        for report_folder in reports_folder.iterdir():
            if not report_folder.is_dir():
                continue
            reports.append({"kind": kind, "name": report_folder.name, "path": str(report_folder),
                            "markdown_files": [str(path) for path in sorted(report_folder.glob(pattern="*.md"))],
                            "files": [{"name": path.name, "path": str(path), "size": path.stat().st_size}
                                      for path in sorted(report_folder.iterdir()) if path.is_file()],
                            "modified": report_folder.stat().st_mtime})
    return {"exports": sorted(exports, key=lambda export: export["modified"], reverse=True),
            "reports": sorted(reports, key=lambda report: report["modified"], reverse=True)}


def route_run_exports(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the exports of one run (with its checkpoints, for the export forms of the page), or of every run of the
    experiments folders holding an export or a parity report.

    Args:
        request (PanelRequest): The request, with an optional 'run' folder.

    Returns:
        Dict[str, Any]: 'runs' (the run summary with its 'exports', 'reports' and, for one run, 'checkpoints') and
            'focused' (True for one run).
    """
    run_text = request.query.get("run")
    listed_runs = list_runs(context=request.context, refresh=False)
    if run_text:
        run_folder = check_run_folder(path_text=run_text, context=request.context)

        # The summary of the runs list when the run is listed (its experiments folder known), else one of its own
        listed_summary = next((run for run in listed_runs if Path(run["run_folder"]).resolve() == run_folder.resolve()),
                              None)
        summary = listed_summary or summarize_run(run_folder=run_folder, experiments_root=run_folder.parent)
        return {"focused": True, "runs": [{**summary, **describe_run_exports(run_folder=run_folder),
                                           "checkpoints": list_checkpoints(run_folder=run_folder)}]}
    runs = []
    for run in listed_runs:
        run_folder = Path(run["run_folder"])
        if any((run_folder / folder_name).is_dir()
               for folder_name in [EXPORTS_FOLDER_NAME, PARITY_FOLDER_NAME, HALF_PRECISION_PARITY_FOLDER_NAME]):
            runs.append({**run, **describe_run_exports(run_folder=run_folder)})
    return {"focused": False, "runs": runs}


def convert_to_json_values(values: List[Any]) -> List[Any]:
    """
    Writes the values of an output for the JSON answer, the infinite and missing numbers as text, which JSON cannot
    hold, and the bytes of a BYTES output as text.

    Args:
        values (List[Any]): The values, from numpy's tolist.

    Returns:
        List[Any]: The values JSON holds.
    """
    converted_values = []
    for value in values:
        if isinstance(value, float) and not np.isfinite(value):
            converted_values.append(str(value))
        elif isinstance(value, bytes):
            converted_values.append(value.decode(errors="replace"))
        else:
            converted_values.append(value)
    return converted_values


def summarize_output(name: str, output: np.ndarray) -> Dict[str, Any]:
    """
    Describes one output of a served model for the page: its type, its shape, its first values and, for numbers, its
    smallest, largest and mean value, so that a test request shows what a client receives without sending the whole
    tensor (the masks of an instance segmenter or the probabilities of a segmenter are large).

    Args:
        name (str): The served output name.
        output (np.ndarray): The output of the request.

    Returns:
        Dict[str, Any]: 'name', 'datatype', 'shape', 'size', 'first_values' and 'minimum', 'maximum' and 'mean'
            (None for an output of no number).
    """
    flat_values = output.reshape(-1)
    is_numeric = output.size > 0 and (np.issubdtype(output.dtype, np.number) or output.dtype == np.bool_)
    statistics = convert_to_json_values(values=[float(flat_values.min()), float(flat_values.max()),
                                                float(flat_values.astype(np.float64).mean())]) \
        if is_numeric else [None, None, None]
    return {"name": name, "datatype": str(output.dtype), "shape": list(output.shape), "size": int(output.size),
            "first_values": convert_to_json_values(values=flat_values[:FIRST_VALUES_SHOWN].tolist()),
            "minimum": statistics[0], "maximum": statistics[1], "mean": statistics[2]}


def prepare_test_images(context: PanelContext, body: Dict[str, Any]) -> Dict[str, Any]:
    """
    Gives the folder of the images of a test request, as load_inference_inputs reads them: an uploaded image written
    to a folder of its own in the state folder, an image file of the machine copied into one, or a folder of the
    machine as it is (one request per image, or one sequence for the sequence tasks).

    Args:
        context (PanelContext): The context of the panel.
        body (Dict[str, Any]): The body of the request, with 'image_base64' and 'image_name' for an upload, or
            'image_path' (a file or a folder).

    Returns:
        Dict[str, Any]: 'image_folder', 'temporary' (True when the folder is removed after the request) and 'source'
            (the uploaded name or the path given, for the messages).

    Raises:
        PanelError: If neither an upload nor a path is given, or the upload is not base64.
    """
    if body.get("image_base64"):
        image_name = Path(str(body.get("image_name") or "uploaded_image.png")).name
        try:
            image_bytes = base64.b64decode(s=body["image_base64"], validate=True)
        except binascii.Error as error:
            raise PanelError(message=f"The uploaded image is not base64: {error}.") from error
        image_folder = context.state_folder / TEST_REQUESTS_FOLDER_NAME / \
            f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(nbytes=3)}"
        image_folder.mkdir(parents=True)
        (image_folder / image_name).write_bytes(image_bytes)
        return {"image_folder": image_folder, "temporary": True, "source": f"the uploaded file {image_name}"}
    if not body.get("image_path"):
        raise PanelError(message="A test request needs an uploaded image ('image_base64') or an 'image_path'.")
    image_path = check_readable_path(path=Path(body["image_path"]).expanduser(), context=context)
    if image_path.is_dir():
        return {"image_folder": image_path, "temporary": False, "source": str(image_path)}
    if not image_path.is_file():
        raise PanelError(message=f"No image or folder {image_path}.", status=HTTPStatus.NOT_FOUND)
    image_folder = context.state_folder / TEST_REQUESTS_FOLDER_NAME / \
        f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(nbytes=3)}"
    image_folder.mkdir(parents=True)
    shutil.copyfile(src=image_path, dst=image_folder / image_path.name)
    return {"image_folder": image_folder, "temporary": True, "source": str(image_path)}


def read_run_task(run_folder: Path) -> str:
    """
    Reads the task of a run from its configuration, as load_inference_inputs reads it, so that a test request names a
    run of another task than the served model before any image is read. A configuration the loader refuses (an old
    run needing the configuration converter) stops the loader with its problems printed in the console of the panel,
    told to the page here.

    Args:
        run_folder (Path): The run folder.

    Returns:
        str: The task of the run.

    Raises:
        PanelError: If the configuration of the run cannot be loaded.
    """
    try:
        experiment_configuration, _ = load_experiment_configuration(
            configuration_path=run_folder / RUN_CONFIGURATION_FILE_NAME)
    except SystemExit as error:
        raise PanelError(message=f"The configuration of the run {run_folder.name} cannot be loaded (its problems are "
                                 f"printed in the console of the panel); convert it before trying its model.") \
            from error
    return experiment_configuration["task"]


def route_test_request(request: PanelRequest) -> Dict[str, Any]:
    """
    Sends images to a model served by Triton as run_inference.py does, so that a deployed model is tried from the
    page: the images preprocessed with the settings of the run the model was exported from (load_inference_inputs:
    resize, padding, the window of the image for the detectors, the folder as one sequence for the sequence tasks),
    the served inputs checked (check_served_input_names), then one request per image (at most MAXIMUM_TEST_REQUESTS)
    sent over gRPC (run_triton_inference) for every output of the model, timed. A server that does not answer, or a
    model that is not loaded, is answered as such instead of an error.

    Args:
        request (PanelRequest): The request, with the 'model' name, the 'run' folder, the images ('image_base64' and
            'image_name', or 'image_path') and an optional gRPC 'address' in the body.

    Returns:
        Dict[str, Any]: 'reachable' and 'model_ready' (False with a 'message' when the request cannot be sent), and
            when sent: 'model', 'address', 'run', 'image_folder' (None for an upload or a single file),
            'request_count' (of the folder), 'requests' (the shape of every input, the 'milliseconds' of the request
            and summarize_output of every output), the 'preprocessing_milliseconds' and the 'platform' of the model.

    Raises:
        PanelError: If the run, the images or the served inputs do not fit the model, or Triton refuses a request.
    """
    model_name = request.require_body(name="model")
    run_folder = check_run_folder(path_text=request.require_body(name="run"), context=request.context)
    address = check_server_address(address=request.body.get("address") or get_default_server_address())
    client = triton_client.InferenceServerClient(url=address)
    try:
        # A stopped server or a model not loaded is said plainly, before the images are read
        try:
            server_live = client.is_server_live(client_timeout=SERVER_TIMEOUT_SECONDS)
        except InferenceServerException as error:
            return {"reachable": False, "model_ready": False,
                    "message": f"Triton does not answer at {address} ({error.message()}): start it on the Server tab."}
        if not server_live:
            return {"reachable": True, "model_ready": False, "message": f"The Triton server at {address} is not "
                                                                        f"live yet."}
        try:
            model_ready = client.is_model_ready(model_name=model_name, client_timeout=SERVER_TIMEOUT_SECONDS)
        except InferenceServerException as error:
            return {"reachable": True, "model_ready": False,
                    "message": f"The server at {address} does not know the model {model_name}: {error.message()}"}
        if not model_ready:
            return {"reachable": True, "model_ready": False,
                    "message": f"The model {model_name} is not loaded by the server at {address}: see its state and "
                               f"reason on the Server tab."}

        # The run must be of the task of the model, its settings giving the preprocessing of the images
        run_task = read_run_task(run_folder=run_folder)
        model_task = find_model_task(model_name=model_name)
        if model_task is not None and model_task != run_task:
            raise PanelError(message=f"The model {model_name} serves the {model_task} task, the run {run_folder.name} "
                                     f"is a {run_task} run: choose the run the model was exported from.")

        # Images preprocessed with the settings of the run, the uploaded or copied ones removed once read
        preprocessing_start = time.perf_counter()
        images = prepare_test_images(context=request.context, body=request.body)
        try:
            inputs = load_inference_inputs(image_folder=images["image_folder"], experiment_folder=run_folder)
        except FileNotFoundError as error:
            raise PanelError(message=f"No image in {images['source']}: the inference helpers read the image "
                                     f"extensions of get_image_paths (vision_training/utilities/os_utilities.py).") \
                from error
        except ValueError as error:
            raise PanelError(message=f"The images cannot be prepared for the run {run_folder.name}: {error}") from error
        except SystemExit as error:
            raise PanelError(message=f"The configuration of the run {run_folder.name} cannot be loaded (its problems "
                                     f"are printed in the console of the panel).") from error
        finally:
            if images["temporary"]:
                shutil.rmtree(path=images["image_folder"])
        preprocessing_milliseconds = (time.perf_counter() - preprocessing_start) * 1000

        # The served model must take the inputs of the run, and every output of its metadata is asked
        try:
            check_served_input_names(client=client, model_name=model_name, input_names=list(inputs[0]))
        except ValueError as error:
            raise PanelError(message=str(error)) from error
        metadata = client.get_model_metadata(model_name=model_name, as_json=True,
                                             client_timeout=SERVER_TIMEOUT_SECONDS)
        output_names = [output["name"] for output in metadata["outputs"]]

        # One timed request per image (or one for the sequence), the first one building a TensorRT engine
        results = []
        for request_inputs in inputs[:MAXIMUM_TEST_REQUESTS]:
            request_start = time.perf_counter()
            try:
                outputs = run_triton_inference(inputs=request_inputs, client=client, model_name=model_name,
                                               output_names=output_names, shared_memory_handle=None, region_name=None)
            except InferenceServerException as error:
                input_shapes = {name: list(batch.shape) for name, batch in request_inputs.items()}
                raise PanelError(message=f"Triton refused the request of the inputs {input_shapes}: "
                                         f"{error.message()} Choose the run the model was exported from.") from error
            results.append({"inputs": {name: list(batch.shape) for name, batch in request_inputs.items()},
                            "milliseconds": (time.perf_counter() - request_start) * 1000,
                            "outputs": [summarize_output(name=name, output=output)
                                        for name, output in zip(output_names, outputs)]})
    finally:
        client.close()
    return {"reachable": True, "model_ready": True, "model": model_name, "address": address,
            "run": str(run_folder), "image_folder": str(images["image_folder"]) if not images["temporary"] else None,
            "request_count": len(inputs), "requests": results, "preprocessing_milliseconds": preprocessing_milliseconds,
            "platform": metadata.get("platform", "")}


def find_benchmark_sources(context: PanelContext) -> List[Dict[str, Any]]:
    """
    Lists the serving benchmark results the page proposes: the copies committed with the benchmark plan (every
    '<prefix>_results.csv' and '<prefix>_test_metrics.csv' pair of COMMITTED_BENCHMARK_FOLDER, either file alone
    when the other is missing), and the benchmark folders of the benchmark jobs launched from the panel
    ('--benchmark_folder' of their command).

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        List[Dict[str, Any]]: 'title' and either 'folder', or 'results_file' and 'metrics_file' (None when missing),
            of every source.
    """
    committed_folder = context.repository_root / COMMITTED_BENCHMARK_FOLDER
    committed_files: Dict[str, Dict[str, Optional[str]]] = {}
    for path in sorted(committed_folder.glob(pattern=f"{COMMITTED_BENCHMARK_PREFIX}*.csv")):
        for suffix, key in [(f"_{BENCHMARK_RESULTS_FILE_NAME}", "results_file"),
                            (f"_{BENCHMARK_METRICS_FILE_NAME}", "metrics_file")]:
            if path.name.endswith(suffix):
                files = committed_files.setdefault(path.name[:-len(suffix)], {"results_file": None,
                                                                              "metrics_file": None})
                files[key] = str(path)
    # The copies holding the measurements first, the page opening the first source
    sources = [{"title": f"Committed {prefix} ({COMMITTED_BENCHMARK_FOLDER})", **files}
               for prefix, files in sorted(committed_files.items(), key=lambda item: item[1]["results_file"] is None)]
    folders = []
    for job in get_job_manager(context=context).list_jobs(kind=None):
        command = job["command"]
        if not any(module in command for module in BENCHMARK_MODULES):
            continue
        for index, argument in enumerate(command):
            if argument == "--benchmark_folder" and index + 1 < len(command):
                folders.append(command[index + 1])
            elif argument.startswith("--benchmark_folder="):
                folders.append(argument.split("=", maxsplit=1)[1])
    for folder in dict.fromkeys(folders):
        sources.append({"title": f"Benchmark folder {folder}", "folder": str(Path(folder).expanduser())})
    return sources


def route_benchmark_sources(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the serving benchmark results the page proposes (find_benchmark_sources).

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'sources'.
    """
    return {"sources": find_benchmark_sources(context=request.context)}


def route_benchmark_results(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the tables of a serving benchmark: results.csv of benchmark_serving_formats.py (one measurement per
    line) and test_metrics.csv of evaluate_served_formats.py (one scalar per line), from a benchmark folder or from
    the files themselves (the committed copy names them otherwise).

    Args:
        request (PanelRequest): The request, with a 'folder', or a 'results_file' and a 'metrics_file' (one of them
            may be left out).

    Returns:
        Dict[str, Any]: 'results' and 'test_metrics' (path, columns, rows and row count of read_csv_table, None for a
            file that is missing or not asked).

    Raises:
        PanelError: If no file is asked, or neither file exists.
    """
    if request.query.get("folder"):
        folder = check_readable_path(path=Path(request.query["folder"]).expanduser(), context=request.context)
        results_path, metrics_path = folder / BENCHMARK_RESULTS_FILE_NAME, folder / BENCHMARK_METRICS_FILE_NAME
    else:
        if not request.query.get("results_file") and not request.query.get("metrics_file"):
            raise PanelError(message="Expected a benchmark 'folder', or a 'results_file' or 'metrics_file'.")
        results_path, metrics_path = [check_readable_path(path=Path(request.query[key]), context=request.context)
                                      if request.query.get(key) else None
                                      for key in ["results_file", "metrics_file"]]
    tables = {}
    for name, path in [("results", results_path), ("test_metrics", metrics_path)]:
        tables[name] = {"path": str(path), **read_csv_table(path=path)} if path is not None and path.is_file() \
            else None
    if tables["results"] is None and tables["test_metrics"] is None:
        raise PanelError(message=f"No serving benchmark results at {results_path} nor {metrics_path}.",
                         status=HTTPStatus.NOT_FOUND)
    return tables


def route_serving_defaults(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the defaults of the serving page: the gRPC address of the deployed server, the image folder of
    run_inference.py, the repository the compose file serves and the files of the compose file.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'address', 'image_folder', 'repository', 'compose_file' and 'maximum_test_requests'.
    """
    return {"address": get_default_server_address(), "image_folder": str(DEFAULT_IMAGE_FOLDER),
            "repository": str(DEFAULT_REPOSITORY), "compose_file": str(COMPOSE_FILE),
            "maximum_test_requests": MAXIMUM_TEST_REQUESTS}


ROUTES = {("GET", "/api/serving/defaults"): route_serving_defaults,
          ("GET", "/api/serving/status"): route_serving_status,
          ("GET", "/api/serving/model"): route_served_model,
          ("GET", "/api/serving/logs"): route_container_logs,
          ("POST", "/api/serving/control"): route_control_server,
          ("GET", "/api/serving/repository"): route_model_repository,
          ("GET", "/api/serving/exports"): route_run_exports,
          ("POST", "/api/serving/test_request"): route_test_request,
          ("GET", "/api/serving/benchmark_sources"): route_benchmark_sources,
          ("GET", "/api/serving/benchmark"): route_benchmark_results}
