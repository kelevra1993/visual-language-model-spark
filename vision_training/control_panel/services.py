"""
Viewers the control panel starts next to itself: TensorBoard on a run, on several runs compared or on an experiments
folder, the MLflow interface on the tracking store of a run, and the temperature explorer of the classifiers. Each runs
as a job of kind 'service' (job_manager.py) on a free local port, so that it outlives the panel and is stopped from the
services page; the viewers already listening on their usual ports (started from a terminal) are listed too. From
another computer, the SSH tunnel command of the page forwards the panel and every running viewer.
"""

import json
import socket

from pathlib import Path
from typing import Any, Dict, List, Optional

from vision_training.control_panel.job_manager import get_job_manager
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest
from vision_training.control_panel.run_discovery import check_run_folder, get_experiments_roots, list_runs
from vision_training.control_panel.system_status import read_process_command

# First port tried by every viewer, the next ones tried while it is taken
SERVICE_PORTS = {"tensorboard": 6006, "mlflow": 5000, "temperature_explorer": 8091}

# Titles of the viewers on the services page
SERVICE_TITLES = {"tensorboard": "TensorBoard", "mlflow": "MLflow", "temperature_explorer": "Temperature explorer"}

# Ports tried after the first one before giving up
PORT_ATTEMPTS = 50


def is_port_listening(port: int) -> bool:
    """
    Tells whether a local port accepts connections (a viewer listening on it).

    Args:
        port (int): The port.

    Returns:
        bool: True when a connection to 127.0.0.1:<port> succeeds.
    """
    with socket.socket(family=socket.AF_INET, type=socket.SOCK_STREAM) as connection:
        connection.settimeout(0.3)
        return connection.connect_ex(("127.0.0.1", port)) == 0


def find_free_port(first_port: int, taken_ports: List[int]) -> int:
    """
    Finds the first local port from first_port that no process listens on and no starting viewer was given.

    Args:
        first_port (int): The usual port of the viewer.
        taken_ports (List[int]): The ports of the viewers of the panel, starting or running.

    Returns:
        int: The free port.

    Raises:
        PanelError: If PORT_ATTEMPTS ports in a row are taken.
    """
    for port in range(first_port, first_port + PORT_ATTEMPTS):
        if port not in taken_ports and not is_port_listening(port=port):
            return port
    raise PanelError(message=f"No free port from {first_port} to {first_port + PORT_ATTEMPTS - 1}.")


def find_listening_processes(port: int) -> List[str]:
    """
    Names the program listening on a local port from the sockets of /proc, to tell a viewer started from a terminal
    apart from another program.

    Args:
        port (int): The port.

    Returns:
        List[str]: The command lines of the processes holding a listening socket on the port (those this user can
            read).
    """
    inodes = set()
    for table_path in [Path("/proc/net/tcp"), Path("/proc/net/tcp6")]:
        if not table_path.is_file():
            continue
        for line in table_path.read_text().splitlines()[1:]:
            fields = line.split()
            local_port = int(fields[1].rsplit(":", maxsplit=1)[1], 16)
            if local_port == port and fields[3] == "0A":
                inodes.add(fields[9])
    commands = []
    for process_folder in Path("/proc").iterdir():
        if not process_folder.name.isdigit():
            continue
        try:
            descriptors = list((process_folder / "fd").iterdir())
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                target = descriptor.readlink()
            except OSError:
                continue
            if str(target).startswith("socket:[") and str(target)[8:-1] in inodes:
                command = read_process_command(process_identifier=int(process_folder.name))
                if command:
                    commands.append(" ".join(command))
                break
    return commands


def build_service_command(context: PanelContext, service: str, options: Dict[str, Any], port: int) -> Dict[str, Any]:
    """
    Writes the command of a viewer from the options of the services page.

    Args:
        context (PanelContext): The context of the panel.
        service (str): 'tensorboard', 'mlflow' or 'temperature_explorer'.
        options (Dict[str, Any]): For TensorBoard, 'folders' (run or experiments folders, several compared side by
            side); for MLflow, the 'tracking_uri' of the store; for the temperature explorer, optional
            'experiments_roots'.
        port (int): The port of the viewer.

    Returns:
        Dict[str, Any]: 'command' and 'description' (what the viewer shows).

    Raises:
        PanelError: If the options are missing or wrong.
    """
    binary_folder = context.python_executable.parent
    if service == "tensorboard":
        folders = [Path(folder) for folder in options.get("folders", [])]
        if not folders or not all(folder.is_dir() for folder in folders):
            raise PanelError(message=f"TensorBoard needs existing folders, got {options.get('folders')}.")

        # One folder is the log folder itself; several are named by their folder name, compared side by side
        if len(folders) == 1:
            logdir_arguments = ["--logdir", str(folders[0])]
        else:
            logdir_arguments = ["--logdir_spec", ",".join(f"{index}_{folder.name[:40]}:{folder}"
                                                          for index, folder in enumerate(folders))]
        return {"command": [str(binary_folder / "tensorboard")] + logdir_arguments +
                           ["--host", "127.0.0.1", "--port", str(port)],
                "description": ", ".join(str(folder) for folder in folders)}
    if service == "mlflow":
        tracking_uri = options.get("tracking_uri")
        if not tracking_uri:
            raise PanelError(message="MLflow needs the tracking_uri of a store.")
        return {"command": [str(binary_folder / "mlflow"), "ui", "--backend-store-uri", tracking_uri,
                            "--host", "127.0.0.1", "--port", str(port)], "description": tracking_uri}
    if service == "temperature_explorer":
        roots = options.get("experiments_roots") or [str(root) for root in get_experiments_roots(context=context)]
        root_names = [Path(root).name for root in roots]
        if len(set(root_names)) != len(root_names):
            raise PanelError(message="The temperature explorer needs experiments folders of distinct names; choose "
                                     "them in the options.")
        return {"command": [str(context.python_executable), "-m", "scripts.evaluation.serve_temperature_explorer",
                            "--experiments_roots"] + roots + ["--port", str(port)], "description": ", ".join(roots)}
    raise PanelError(message=f"Unknown service {service}, expected one of {list(SERVICE_PORTS)}.")


def list_services(context: PanelContext) -> Dict[str, Any]:
    """
    Lists the viewers started by the panel (running or starting, with their port and whether it answers) and the
    viewers listening on the usual ports outside the panel.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        Dict[str, Any]: 'panel_services' (job descriptions with 'service', 'port', 'description' and 'listening') and
            'external_services' ('service', 'port' and 'commands').
    """
    panel_services = []
    panel_ports = []
    for job in get_job_manager(context=context).list_jobs(kind="service"):
        if job["status"] not in ["running", "starting"]:
            continue
        port = job["related"]["port"]
        panel_ports.append(port)
        panel_services.append({**job, "service": job["related"]["service"], "port": port,
                               "description": job["related"]["description"],
                               "listening": is_port_listening(port=port)})
    external_services = []
    for service, first_port in SERVICE_PORTS.items():
        for port in range(first_port, first_port + 5):
            if port in panel_ports or not is_port_listening(port=port):
                continue
            external_services.append({"service": service, "port": port,
                                      "commands": find_listening_processes(port=port)})
    return {"panel_services": panel_services, "external_services": external_services}


def find_tracking_stores(context: PanelContext) -> List[Dict[str, Any]]:
    """
    Lists the MLflow tracking stores of the runs (the tracking URI of every 'mlflow_run.json') and the 'mlflow.db'
    files at the top of the experiments folders, each with the number of runs tracked in it.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        List[Dict[str, Any]]: 'tracking_uri' and 'run_count', the most used first.
    """
    stores: Dict[str, int] = {}
    for run in list_runs(context=context, refresh=False):
        if run["mlflow"] and run["mlflow"].get("tracking_uri"):
            stores[run["mlflow"]["tracking_uri"]] = stores.get(run["mlflow"]["tracking_uri"], 0) + 1
    for experiments_root in get_experiments_roots(context=context):
        database_path = experiments_root / "mlflow.db"
        if database_path.is_file():
            stores.setdefault(f"sqlite:///{database_path}", 0)
    return [{"tracking_uri": uri, "run_count": count}
            for uri, count in sorted(stores.items(), key=lambda item: item[1], reverse=True)]


def route_list_services(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the running viewers, the MLflow stores and the tunnel command forwarding the panel and every viewer.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: The lists of list_services, 'tracking_stores', 'titles' and 'tunnel_ports'.
    """
    services = list_services(context=request.context)
    ports = [request.context.port] + [service["port"] for service in services["panel_services"]] + \
        [service["port"] for service in services["external_services"]]
    return {**services, "tracking_stores": find_tracking_stores(context=request.context), "titles": SERVICE_TITLES,
            "tunnel_ports": list(dict.fromkeys(ports))}


def route_start_service(request: PanelRequest) -> Dict[str, Any]:
    """
    Starts a viewer on a free port as a job, or answers the one already running with the same options, so that a
    second click opens the same viewer.

    Args:
        request (PanelRequest): The request, with 'service' and 'options' in the body.

    Returns:
        Dict[str, Any]: The job description with its 'port' and 'reused' when it was already running.
    """
    context = request.context
    service = request.require_body(name="service")
    options = request.body.get("options", {})
    if service == "tensorboard" and "runs" in options:
        options = {"folders": [str(check_run_folder(path_text=run, context=context)) for run in options["runs"]]}
    running = list_services(context=context)["panel_services"]
    for running_service in running:
        if running_service["service"] == service and running_service["related"].get("options") == options:
            return {**running_service, "reused": True}
    port = find_free_port(first_port=SERVICE_PORTS.get(service, 6006),
                          taken_ports=[running_service["port"] for running_service in running])
    service_command = build_service_command(context=context, service=service, options=options, port=port)
    job = get_job_manager(context=context).launch_job(
        kind="service", title=f"{SERVICE_TITLES[service]} on port {port}", command=service_command["command"],
        related={"service": service, "port": port, "options": options,
                 "description": service_command["description"]})
    return {**job, "port": port, "reused": False}


def route_service_status(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers whether the port of a viewer answers yet, polled by the page before it opens the viewer.

    Args:
        request (PanelRequest): The request, with the 'port'.

    Returns:
        Dict[str, Any]: 'port' and 'listening'.
    """
    port = int(request.require_query(name="port"))
    return {"port": port, "listening": is_port_listening(port=port)}


def read_run_tracking(run_folder: Path) -> Optional[Dict[str, Any]]:
    """
    Reads the MLflow record of a run (its tracking URI, experiment and run identifiers), None when it is not tracked.

    Args:
        run_folder (Path): The run folder.

    Returns:
        Optional[Dict[str, Any]]: The record.
    """
    record_path = run_folder / "mlflow_run.json"
    return json.loads(record_path.read_text()) if record_path.is_file() else None


def route_open_run_tracking(request: PanelRequest) -> Dict[str, Any]:
    """
    Starts (or reuses) the MLflow viewer of the store of a run and answers the address of the run in it.

    Args:
        request (PanelRequest): The request, with the 'run' folder in the body.

    Returns:
        Dict[str, Any]: The service job with 'port' and the 'path' of the run page in the viewer.

    Raises:
        PanelError: If the run is not tracked in MLflow.
    """
    run_folder = check_run_folder(path_text=request.require_body(name="run"), context=request.context)
    record = read_run_tracking(run_folder=run_folder)
    if record is None:
        raise PanelError(message=f"The run {run_folder.name} is not tracked in MLflow (no mlflow_run.json).")
    request.body.clear()
    request.body.update({"service": "mlflow", "options": {"tracking_uri": record["tracking_uri"]}})
    service = route_start_service(request=request)
    return {**service, "path": f"/#/experiments/{record['experiment_id']}/runs/{record['run_id']}"}


ROUTES = {("GET", "/api/services/list"): route_list_services,
          ("POST", "/api/services/start"): route_start_service,
          ("GET", "/api/services/status"): route_service_status,
          ("POST", "/api/services/open_run_tracking"): route_open_run_tracking}
