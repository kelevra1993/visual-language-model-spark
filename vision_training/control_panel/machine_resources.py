"""
Machine page of the control panel: where the memory of the machine goes and what holds its disks. The memory is split
as the kernel counts it (/proc/meminfo: the memory the processes hold, the page cache, the shared memory, the swap),
then by application: every process grouped with the processes it forked under the same command (the loader workers of
a training) or its multiprocessing helpers, named after what it is (a training and its launch file, a job or viewer of
the panel, a container such as Triton, a Python module, a program), with its resident and proportional memory (the
shared pages of the forked workers counted once) and the GPU memory it holds. The containers are measured by Docker,
and the disk space of every run of the experiments folders is split by part (checkpoints, TensorBoard, evaluations,
exports) in a background thread, so that the page shows what to clean. The training queue of job_manager.py compares
the same available memory with its margin before launching a training.
"""

import json
import os
import pwd
import re
import shutil
import subprocess
import threading
import time

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vision_training.control_panel.job_manager import get_job_manager
from vision_training.control_panel.panel_server import PanelContext, PanelRequest
from vision_training.control_panel.run_details import measure_run_parts
from vision_training.control_panel.run_discovery import list_runs
from vision_training.control_panel.system_status import BYTES_PER_GIGABYTE, TRAINING_MODULE, read_memory_status

# Groups of processes answered, the largest first, and those whose proportional memory is read (smaps_rollup takes a
# few milliseconds per process)
MAXIMUM_GROUPS = 60
PROPORTIONAL_MEMORY_GROUPS = 25

# Programs of the viewers the panel starts (services.py), named as viewers
VIEWER_PROGRAMS = {"tensorboard": "TensorBoard", "mlflow": "MLflow",
                   "serve_temperature_explorer": "Temperature explorer"}

# Identifier of a Docker container in the control group of a process
CONTAINER_PATTERN = re.compile(pattern=r"docker[-/]([0-9a-f]{12,64})")

# Parts of a run folder grouped for the storage table, the evaluation folders of evaluate_checkpoint.py included
STORAGE_CATEGORIES = [("Weights", "Checkpoints"), ("Tensorboard", "TensorBoard"), ("Evaluation", "Evaluations"),
                      ("Checkpoint_Evaluation", "Evaluations"), ("Exports", "Exports"), ("Export_Parity", "Exports"),
                      ("Half_Precision_Parity", "Exports")]

# Seconds the storage measure is kept before a refresh measures the runs again
STORAGE_CACHE_SECONDS = 600.0

# Bytes in a megabyte, the unit of the GPU memory of nvidia-smi
BYTES_PER_MEGABYTE = 1024 ** 2


def read_process_status(process_identifier: int) -> Optional[Dict[str, Any]]:
    """
    Reads what the memory table shows of a process from /proc: its program name, parent, owner, resident memory,
    threads and command line.

    Args:
        process_identifier (int): The process.

    Returns:
        Optional[Dict[str, Any]]: 'process_identifier', 'name', 'parent_identifier', 'user_identifier',
            'resident_bytes', 'threads' and 'command', None when the process ended.
    """
    try:
        status_lines = Path(f"/proc/{process_identifier}/status").read_text().splitlines()
        command_bytes = Path(f"/proc/{process_identifier}/cmdline").read_bytes()
    except OSError:
        return None
    fields = dict(line.split(":", maxsplit=1) for line in status_lines if ":" in line)
    resident_text = fields.get("VmRSS", "0 kB").split()
    return {"process_identifier": process_identifier, "name": fields["Name"].strip(),
            "parent_identifier": int(fields["PPid"]), "user_identifier": int(fields["Uid"].split()[0]),
            "resident_bytes": int(resident_text[0]) * 1024 if resident_text else 0,
            "threads": int(fields.get("Threads", "1")),
            "command": [part.decode(errors="replace") for part in command_bytes.split(b"\0") if part]}


def read_proportional_bytes(process_identifier: int) -> Optional[int]:
    """
    Reads the proportional memory of a process (its private pages and its share of the pages it shares with other
    processes, such as the copy-on-write pages of forked loader workers), so that a group of forked processes is not
    counted several times.

    Args:
        process_identifier (int): The process.

    Returns:
        Optional[int]: The proportional memory in bytes, None when it cannot be read (a process of another user).
    """
    try:
        for line in Path(f"/proc/{process_identifier}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def read_container_identifier(process_identifier: int) -> Optional[str]:
    """
    Reads the Docker container a process runs in from its control group.

    Args:
        process_identifier (int): The process.

    Returns:
        Optional[str]: The first 12 characters of the container identifier, None outside a container.
    """
    try:
        match = CONTAINER_PATTERN.search(string=Path(f"/proc/{process_identifier}/cgroup").read_text())
    except OSError:
        return None
    return match.group(1)[:12] if match else None


def read_container_names() -> Dict[str, str]:
    """
    Reads the names of the running Docker containers, an empty mapping without Docker or without access to it.

    Returns:
        Dict[str, str]: The name of every container keyed by the first 12 characters of its identifier.
    """
    if shutil.which("docker") is None:
        return {}
    try:
        completed = subprocess.run(args=["docker", "ps", "--format", "{{.ID}} {{.Names}}"], capture_output=True,
                                   text=True, timeout=10)
    except subprocess.SubprocessError:
        return {}
    if completed.returncode != 0:
        return {}
    return {line.split()[0][:12]: line.split()[1] for line in completed.stdout.splitlines() if len(line.split()) == 2}


def read_gpu_process_memory() -> Dict[int, Optional[float]]:
    """
    Reads the GPU memory every process holds from nvidia-smi, an empty mapping on a machine without it.

    Returns:
        Dict[int, Optional[float]]: The GPU memory in bytes of every process using the GPU, None when not reported.
    """
    if shutil.which("nvidia-smi") is None:
        return {}
    completed = subprocess.run(args=["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    if completed.returncode != 0:
        return {}
    gpu_memory: Dict[int, Optional[float]] = {}
    for line in completed.stdout.strip().splitlines():
        process_text, memory_text = [part.strip() for part in line.split(",")]
        try:
            gpu_memory[int(process_text)] = float(memory_text) * BYTES_PER_MEGABYTE
        except ValueError:
            gpu_memory[int(process_text)] = None
    return gpu_memory


def find_group_root(process: Dict[str, Any], processes: Dict[int, Dict[str, Any]]) -> int:
    """
    Finds the process a process is counted with: going up its parents while the parent runs the same command (a
    forked loader worker) or while the process is a multiprocessing helper (a spawned worker, the resource tracker).

    Args:
        process (Dict[str, Any]): The process (read_process_status).
        processes (Dict[int, Dict[str, Any]]): Every process, keyed by identifier.

    Returns:
        int: The identifier of the top process of its group.
    """
    current = process
    while True:
        parent = processes.get(current["parent_identifier"])
        if parent is None:
            return current["process_identifier"]
        is_helper = any("multiprocessing" in argument for argument in current["command"])
        if parent["command"] != current["command"] and not is_helper:
            return current["process_identifier"]
        current = parent


def find_python_module(command: List[str]) -> Optional[str]:
    """
    Reads the module of a 'python -m <module>' command, or the script of a 'python <script>' command.

    Args:
        command (List[str]): The command line.

    Returns:
        Optional[str]: The module or the script file name, None for another program.
    """
    if not command or "python" not in Path(command[0]).name:
        return None
    if "-m" in command and command.index("-m") + 1 < len(command):
        return command[command.index("-m") + 1]
    scripts = [argument for argument in command[1:] if argument.endswith(".py")]
    return Path(scripts[0]).name if scripts else None


def describe_group(root: Dict[str, Any], container_identifier: Optional[str], container_names: Dict[str, str],
                   job_titles: Dict[int, str]) -> Tuple[str, str]:
    """
    Names a group of processes for the memory table: a training with its launch file, the panel itself, a job or a
    viewer of the panel, a container, a Python module or a program.

    Args:
        root (Dict[str, Any]): The top process of the group.
        container_identifier (Optional[str]): The container of the group, None outside a container.
        container_names (Dict[str, str]): The names of the containers (read_container_names).
        job_titles (Dict[int, str]): The titles of the running jobs of the panel, keyed by the process of their command.

    Returns:
        Tuple[str, str]: The kind ('training', 'panel', 'job', 'viewer', 'container', 'python', 'program') and the
            label.
    """
    command = root["command"]
    module = find_python_module(command=command)
    if module == TRAINING_MODULE:
        configuration = next((argument.split("=", maxsplit=1)[1] for argument in command
                              if argument.startswith("--configuration_path=")), None)
        if configuration is None and "--configuration_path" in command[:-1]:
            configuration = command[command.index("--configuration_path") + 1]
        return "training", f"Training {Path(configuration).name if configuration else ''}".strip()
    if root["process_identifier"] == os.getpid():
        return "panel", "Control panel (this server)"
    if root["process_identifier"] in job_titles:
        return "job", job_titles[root["process_identifier"]]
    for program, title in VIEWER_PROGRAMS.items():
        if any(program in Path(argument).name for argument in command[:3]):
            return "viewer", title
    if container_identifier is not None:
        return "container", f"Container {container_names.get(container_identifier, container_identifier)}"
    if module is not None:
        return "python", module
    return "program", root["name"]


def list_memory_groups(context: PanelContext) -> List[Dict[str, Any]]:
    """
    Lists the processes of the machine grouped by application with their memory, the largest first: the resident
    memory of every group (the shared pages of its forked processes counted in each), its proportional memory for the
    largest groups (each page counted once), and the GPU memory its processes hold.

    Args:
        context (PanelContext): The context of the panel, whose running jobs name their groups.

    Returns:
        List[Dict[str, Any]]: Every group: 'kind', 'label', 'user', 'process_identifier' (top process),
            'process_count', 'threads', 'resident_gigabytes', 'proportional_gigabytes' (None when not read),
            'gpu_gigabytes' (None without GPU use), 'command' and 'started'.
    """
    processes = {}
    for process_folder in Path("/proc").iterdir():
        if process_folder.name.isdigit():
            status = read_process_status(process_identifier=int(process_folder.name))
            if status is not None:
                processes[status["process_identifier"]] = status

    # Processes grouped under their top process, kernel threads (no command line) left out
    groups: Dict[int, List[Dict[str, Any]]] = {}
    for process in processes.values():
        if process["command"]:
            groups.setdefault(find_group_root(process=process, processes=processes), []).append(process)
    gpu_memory = read_gpu_process_memory()
    container_names = read_container_names()
    job_titles = {job["command_process_identifier"]: job["title"]
                  for job in get_job_manager(context=context).list_jobs() if job["status"] == "running"}
    user_names: Dict[int, str] = {}
    descriptions = []
    for root_identifier, members in groups.items():
        root = processes[root_identifier]
        if root["user_identifier"] not in user_names:
            try:
                user_names[root["user_identifier"]] = pwd.getpwuid(root["user_identifier"]).pw_name
            except KeyError:
                user_names[root["user_identifier"]] = str(root["user_identifier"])
        container_identifier = read_container_identifier(process_identifier=root_identifier)
        kind, label = describe_group(root=root, container_identifier=container_identifier,
                                     container_names=container_names, job_titles=job_titles)
        gpu_values = [gpu_memory[member["process_identifier"]] for member in members
                      if member["process_identifier"] in gpu_memory]
        descriptions.append({"kind": kind, "label": label, "user": user_names[root["user_identifier"]],
                             "process_identifier": root_identifier, "process_count": len(members),
                             "threads": sum(member["threads"] for member in members),
                             "resident_gigabytes": sum(member["resident_bytes"] for member in members) /
                             BYTES_PER_GIGABYTE, "proportional_gigabytes": None,
                             "gpu_gigabytes": sum(value or 0.0 for value in gpu_values) / BYTES_PER_GIGABYTE
                             if gpu_values else None,
                             "command": " ".join(root["command"])[:400], "members": members})
    descriptions.sort(key=lambda description: description["resident_gigabytes"], reverse=True)
    descriptions = descriptions[:MAXIMUM_GROUPS]

    # Proportional memory of the largest groups, a group of another user keeping its resident memory alone
    for description in descriptions[:PROPORTIONAL_MEMORY_GROUPS]:
        proportional_values = [read_proportional_bytes(process_identifier=member["process_identifier"])
                               for member in description["members"]]
        if all(value is not None for value in proportional_values):
            description["proportional_gigabytes"] = sum(proportional_values) / BYTES_PER_GIGABYTE
    for description in descriptions:
        description["started"] = os.stat(f"/proc/{description['process_identifier']}").st_mtime \
            if Path(f"/proc/{description['process_identifier']}").exists() else None
        del description["members"]
    return descriptions


def route_machine_memory(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers where the memory of the machine goes: the meminfo split, the GPU memory of the processes (on a machine whose
    GPU shares the memory of the processor, such as the DGX Spark, it is taken from the same memory without being
    counted as process memory by the kernel), the groups of processes with their memory, and the margin of the training
    queue.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'memory' (read_memory_status), 'gpu_process_gigabytes' (None without nvidia-smi or when it
            reports no memory), 'groups' (list_memory_groups) and 'margin_gigabytes'.
    """
    settings = get_job_manager(context=request.context).read_settings()
    groups = list_memory_groups(context=request.context)
    gpu_values = [group["gpu_gigabytes"] for group in groups if group["gpu_gigabytes"] is not None]
    return {"memory": read_memory_status(), "gpu_process_gigabytes": sum(gpu_values) if gpu_values else None,
            "groups": groups, "margin_gigabytes": settings["minimum_available_memory_gigabytes"]}


def route_machine_containers(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the running Docker containers with their memory and processor use (docker stats), or why they cannot be
    read.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'available' and 'containers' (name, image identifier, memory use and limit, memory and
            processor percentages, network and disk input and output), or 'error'.
    """
    if shutil.which("docker") is None:
        return {"available": False, "error": "Docker is not installed on this machine.", "containers": []}
    try:
        completed = subprocess.run(args=["docker", "stats", "--no-stream", "--format", "{{json .}}"],
                                   capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return {"available": False, "error": "docker stats did not answer within 30 seconds.", "containers": []}
    if completed.returncode != 0:
        return {"available": False, "error": completed.stderr.strip() or f"exit code {completed.returncode}",
                "containers": []}
    containers = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    return {"available": True, "containers": [{"name": container["Name"], "identifier": container["ID"],
                                               "memory_usage": container["MemUsage"],
                                               "memory_percent": container["MemPerc"],
                                               "processor_percent": container["CPUPerc"],
                                               "network": container["NetIO"], "disk": container["BlockIO"],
                                               "processes": container["PIDs"]} for container in containers]}


def categorize_run_parts(parts: Dict[str, float]) -> Dict[str, float]:
    """
    Groups the parts of a run folder (measure_run_parts) into the categories of the storage table.

    Args:
        parts (Dict[str, float]): The bytes of every top entry of the run folder.

    Returns:
        Dict[str, float]: The bytes of every category ('Checkpoints', 'TensorBoard', 'Evaluations', 'Exports', 'Other').
    """
    categories: Dict[str, float] = {}
    for part_name, part_bytes in parts.items():
        category = next((category for prefix, category in STORAGE_CATEGORIES if part_name.startswith(prefix)),
                        "Other")
        categories[category] = categories.get(category, 0.0) + part_bytes
    return categories


class StorageMeasure:
    """
    Measures the disk space of every run of the experiments folders in a background thread, started by the storage
    tab of the machine page and kept STORAGE_CACHE_SECONDS, since walking every run takes from seconds to minutes.
    """

    def __init__(self, context: PanelContext) -> None:
        """
        Prepares an empty measure.

        Args:
            context (PanelContext): The context of the panel, whose runs are measured.
        """
        self.context = context
        self.lock = threading.Lock()
        self.state: Dict[str, Any] = {"measuring": False, "measured": None, "runs": [], "progress": 0, "total": 0}

    def start(self, refresh: bool) -> None:
        """
        Starts a measure unless one runs, or unless the last one is recent and no refresh is asked.

        Args:
            refresh (bool): Measure again even when the last measure is recent.
        """
        with self.lock:
            if self.state["measuring"]:
                return
            if not refresh and self.state["measured"] is not None and \
                    time.time() - self.state["measured"] < STORAGE_CACHE_SECONDS:
                return
            self.state.update({"measuring": True, "progress": 0})
        threading.Thread(target=self.measure, name="storage-measure", daemon=True).start()

    def measure(self) -> None:
        """
        Measures every run, the state updated after each so that the page shows the progress.
        """
        runs = list_runs(context=self.context, refresh=False)
        self.state["total"] = len(runs)
        measured_runs = []
        try:
            for run_index, run in enumerate(runs, start=1):
                parts = measure_run_parts(run_folder=Path(run["run_folder"]))
                categories = categorize_run_parts(parts=parts)
                measured_runs.append({"run_folder": run["run_folder"], "run_name": run["run_name"],
                                      "experiments_root": run["experiments_root"], "task_code": run["task_code"],
                                      "active": run["active"], "total_bytes": sum(parts.values()),
                                      "categories": categories, "checkpoint_count": run["checkpoint_count"]})
                self.state["progress"] = run_index
        finally:
            with self.lock:
                self.state.update({"measuring": False, "measured": time.time(),
                                   "runs": sorted(measured_runs, key=lambda run: run["total_bytes"], reverse=True)})


def get_storage_measure(context: PanelContext) -> StorageMeasure:
    """
    Gives the storage measure of the panel, created at its first use.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        StorageMeasure: The measure.
    """
    with context.lock:
        if "storage_measure" not in context.managers:
            context.managers["storage_measure"] = StorageMeasure(context=context)
        return context.managers["storage_measure"]


def route_machine_storage(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the disk space of the runs, starting their measure when none is recent (or when 'refresh' is given).

    Args:
        request (PanelRequest): The request, with an optional 'refresh' query parameter.

    Returns:
        Dict[str, Any]: 'measuring', 'measured' (Unix time of the last measure), 'progress', 'total' and 'runs' (the
            largest first, with their 'total_bytes' and 'categories').
    """
    measure = get_storage_measure(context=request.context)
    measure.start(refresh=request.query.get("refresh") == "1")
    return dict(measure.state)


ROUTES = {("GET", "/api/machine/memory"): route_machine_memory,
          ("GET", "/api/machine/containers"): route_machine_containers,
          ("GET", "/api/machine/storage"): route_machine_storage}
