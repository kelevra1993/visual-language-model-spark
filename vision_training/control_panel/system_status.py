"""
State of the machine for the control panel: memory, GPU, disks, load and the trainings running on it (launched by the
panel or from a terminal, found by their 'vision_training.main' command line), sampled every few seconds into a short
history drawn by the dashboard. The training queue of job_manager.py reads the free memory and the running trainings
before launching the next queued training, the trainings of this machine slowing down two to three times when its free
memory stays low.
"""

import os
import shutil
import subprocess
import threading
import time

from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from vision_training.control_panel.panel_server import PanelContext, PanelRequest
from vision_training.control_panel.run_details import attach_training_progress

# Interval of the samples of the history, and the number kept (one hour)
SAMPLING_INTERVAL_SECONDS = 5.0
HISTORY_LENGTH = 720

# Module of the trainings, found in the command line of their processes
TRAINING_MODULE = "vision_training.main"

# Bytes in a gigabyte, the unit of the memory and disk figures of the pages
BYTES_PER_GIGABYTE = 1024 ** 3


def read_memory_status() -> Dict[str, float]:
    """
    Reads the memory of the machine from /proc/meminfo: the total and available memory (the available memory being the
    one the queue compares with its margin before launching a training) and how the kernel splits it, for the machine
    page: the memory of the processes (anonymous), the page cache, the shared memory, the reclaimable kernel caches, the
    free memory and the swap.

    Returns:
        Dict[str, float]: 'total_gigabytes', 'available_gigabytes', 'used_gigabytes', 'free_gigabytes',
            'anonymous_gigabytes', 'page_cache_gigabytes', 'shared_gigabytes', 'reclaimable_kernel_gigabytes',
            'swap_total_gigabytes' and 'swap_used_gigabytes'.
    """
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", maxsplit=1)
        values[name] = int(value.split()[0]) * 1024 / BYTES_PER_GIGABYTE
    return {"total_gigabytes": values["MemTotal"], "available_gigabytes": values["MemAvailable"],
            "used_gigabytes": values["MemTotal"] - values["MemAvailable"], "free_gigabytes": values["MemFree"],
            "anonymous_gigabytes": values["AnonPages"], "page_cache_gigabytes": values["Cached"] + values["Buffers"],
            "shared_gigabytes": values["Shmem"], "reclaimable_kernel_gigabytes": values["SReclaimable"],
            "swap_total_gigabytes": values["SwapTotal"],
            "swap_used_gigabytes": values["SwapTotal"] - values["SwapFree"]}


def parse_gpu_value(text: str) -> Optional[float]:
    """
    Reads one value of the nvidia-smi query, None for the values a GPU does not report ('[N/A]' for the memory of the
    unified memory GPUs).

    Args:
        text (str): The value as nvidia-smi prints it.

    Returns:
        Optional[float]: The number, or None.
    """
    try:
        return float(text.strip())
    except ValueError:
        return None


def read_gpu_status() -> List[Dict[str, Any]]:
    """
    Reads the utilization, memory, temperature and power of every GPU with nvidia-smi, an empty list on a machine
    without it.

    Returns:
        List[Dict[str, Any]]: One description per GPU: 'index', 'name', 'utilization_percent', 'memory_used_megabytes',
            'memory_total_megabytes', 'temperature_celsius' and 'power_watts', None when not reported.
    """
    if shutil.which("nvidia-smi") is None:
        return []
    query = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    completed = subprocess.run(args=["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
    if completed.returncode != 0:
        return []
    gpus = []
    for line in completed.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        gpus.append({"index": int(parts[0]), "name": parts[1], "utilization_percent": parse_gpu_value(text=parts[2]),
                     "memory_used_megabytes": parse_gpu_value(text=parts[3]),
                     "memory_total_megabytes": parse_gpu_value(text=parts[4]),
                     "temperature_celsius": parse_gpu_value(text=parts[5]),
                     "power_watts": parse_gpu_value(text=parts[6])})
    return gpus


def read_disk_status(folders: List[Path]) -> List[Dict[str, Any]]:
    """
    Reads the free space of the disks holding the given folders (the experiments folders and the home folder), one
    line per disk, so that a training is not launched on a nearly full disk.

    Args:
        folders (List[Path]): The folders whose disks are described.

    Returns:
        List[Dict[str, Any]]: 'folder', 'total_gigabytes' and 'free_gigabytes' of every disk, once per device.
    """
    disks, seen_devices = [], set()
    for folder in folders:
        if not folder.exists():
            continue
        device = os.stat(folder).st_dev
        if device in seen_devices:
            continue
        seen_devices.add(device)
        usage = shutil.disk_usage(path=folder)
        disks.append({"folder": str(folder), "total_gigabytes": usage.total / BYTES_PER_GIGABYTE,
                      "free_gigabytes": usage.free / BYTES_PER_GIGABYTE})
    return disks


def read_process_command(process_identifier: int) -> Optional[List[str]]:
    """
    Reads the command line of a process, None when it ended or cannot be read.

    Args:
        process_identifier (int): The process.

    Returns:
        Optional[List[str]]: Its arguments, the program first.
    """
    try:
        command_bytes = Path(f"/proc/{process_identifier}/cmdline").read_bytes()
    except OSError:
        return None
    return [part.decode(errors="replace") for part in command_bytes.split(b"\0") if part]


def read_parent_identifier(process_identifier: int) -> Optional[int]:
    """
    Reads the parent of a process from /proc/<pid>/stat, whose second field (the program name in parentheses) may hold
    spaces.

    Args:
        process_identifier (int): The process.

    Returns:
        Optional[int]: The parent process, None when the process ended.
    """
    try:
        status_text = Path(f"/proc/{process_identifier}/stat").read_text()
    except OSError:
        return None
    return int(status_text.rsplit(")", maxsplit=1)[1].split()[1])


def read_resident_gigabytes(process_identifier: int) -> Optional[float]:
    """
    Reads the resident memory of a process from /proc/<pid>/status.

    Args:
        process_identifier (int): The process.

    Returns:
        Optional[float]: Its resident memory in gigabytes, None when it ended.
    """
    try:
        for line in Path(f"/proc/{process_identifier}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024 / BYTES_PER_GIGABYTE
    except OSError:
        return None
    return None


def read_process_start_time(process_identifier: int) -> Optional[float]:
    """
    Reads when a process started, as a Unix time, from the modification time of its /proc folder.

    Args:
        process_identifier (int): The process.

    Returns:
        Optional[float]: The start time, None when the process ended.
    """
    try:
        return os.stat(f"/proc/{process_identifier}").st_mtime
    except OSError:
        return None


def find_processes(module_name: str) -> List[Dict[str, Any]]:
    """
    Finds the processes running a Python module of the repository (the trainings, the tools), keeping the top process
    of each launch: the loader workers forked by a training share its command line and are counted as its workers.

    Args:
        module_name (str): The module, as given to 'python -m', e.g. 'vision_training.main'.

    Returns:
        List[Dict[str, Any]]: One description per launch: 'process_identifier', 'command', 'working_folder',
            'started' (Unix time), 'resident_gigabytes' of the top process and 'worker_count'.
    """
    matching_commands = {}
    for process_folder in Path("/proc").iterdir():
        if not process_folder.name.isdigit():
            continue
        command = read_process_command(process_identifier=int(process_folder.name))
        if command and "-m" in command and module_name in command:
            matching_commands[int(process_folder.name)] = command

    # Top processes, whose parent is not a process of the same module
    processes = []
    for process_identifier, command in matching_commands.items():
        parent_identifier = read_parent_identifier(process_identifier=process_identifier)
        if parent_identifier in matching_commands:
            continue
        try:
            working_folder = os.readlink(f"/proc/{process_identifier}/cwd")
        except OSError:
            working_folder = None
        worker_count = sum(1 for other_identifier in matching_commands
                           if read_parent_identifier(process_identifier=other_identifier) == process_identifier)
        processes.append({"process_identifier": process_identifier, "command": command,
                          "working_folder": working_folder,
                          "started": read_process_start_time(process_identifier=process_identifier),
                          "resident_gigabytes": read_resident_gigabytes(process_identifier=process_identifier),
                          "worker_count": worker_count})
    return sorted(processes, key=lambda process: process["started"] or 0.0)


def find_training_processes() -> List[Dict[str, Any]]:
    """
    Finds the trainings running on the machine, with the configuration file each was launched with (absolute, the
    relative ones read from the working folder of the training).

    Returns:
        List[Dict[str, Any]]: The descriptions of find_processes with the 'configuration_path' of every training,
            None when its command line gives none.
    """
    trainings = find_processes(module_name=TRAINING_MODULE)
    for training in trainings:
        configuration_path = None
        for argument_index, argument in enumerate(training["command"]):
            if argument.startswith("--configuration_path="):
                configuration_path = argument.split("=", maxsplit=1)[1]
            elif argument == "--configuration_path" and argument_index + 1 < len(training["command"]):
                configuration_path = training["command"][argument_index + 1]
        if configuration_path is not None and not Path(configuration_path).is_absolute() and \
                training["working_folder"] is not None:
            configuration_path = str(Path(training["working_folder"]) / configuration_path)
        training["configuration_path"] = configuration_path
    return trainings


def read_load_status() -> Dict[str, float]:
    """
    Reads the load averages of the machine and its processor count.

    Returns:
        Dict[str, float]: 'load_one_minute', 'load_five_minutes' and 'processor_count'.
    """
    load_one_minute, load_five_minutes, _ = os.getloadavg()
    return {"load_one_minute": load_one_minute, "load_five_minutes": load_five_minutes,
            "processor_count": float(os.cpu_count() or 1)}


class SystemMonitor:
    """
    Samples the GPU utilization, power and temperature, the available memory, the page cache, the swap used and the
    load every SAMPLING_INTERVAL_SECONDS in a background thread, keeping the last hour for the curves of the dashboard
    and of the machine page.
    """

    def __init__(self) -> None:
        """
        Starts the sampling thread.
        """
        self.history: Deque[Dict[str, Any]] = deque(maxlen=HISTORY_LENGTH)
        self.thread = threading.Thread(target=self.sample_forever, name="system-monitor", daemon=True)
        self.thread.start()

    def sample_forever(self) -> None:
        """
        Adds a sample to the history every SAMPLING_INTERVAL_SECONDS until the server stops, a failed reading leaving
        a gap rather than stopping the sampling.
        """
        while True:
            try:
                gpus = read_gpu_status()
                memory = read_memory_status()
                self.history.append({"time": time.time(),
                                     "gpu_utilization_percent": gpus[0]["utilization_percent"] if gpus else None,
                                     "gpu_power_watts": gpus[0]["power_watts"] if gpus else None,
                                     "gpu_temperature_celsius": gpus[0]["temperature_celsius"] if gpus else None,
                                     "available_memory_gigabytes": memory["available_gigabytes"],
                                     "page_cache_gigabytes": memory["page_cache_gigabytes"],
                                     "swap_used_gigabytes": memory["swap_used_gigabytes"],
                                     "load_one_minute": os.getloadavg()[0]})
            except (OSError, subprocess.SubprocessError) as error:
                print(f"System sample failed: {error}", flush=True)
            time.sleep(SAMPLING_INTERVAL_SECONDS)


def get_system_monitor(context: PanelContext) -> SystemMonitor:
    """
    Gives the system monitor of the panel, started at the first request needing it.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        SystemMonitor: The monitor.
    """
    with context.lock:
        if "system_monitor" not in context.managers:
            context.managers["system_monitor"] = SystemMonitor()
        return context.managers["system_monitor"]


def route_system_status(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the state of the machine shown by the dashboard: memory, GPU, disks of the experiments folders and of the
    home folder, load, and the trainings running with the time left of each.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'memory', 'gpus', 'disks', 'load', 'trainings' (with their run and progress,
            run_details.attach_training_progress) and the 'hostname'.
    """
    get_system_monitor(context=request.context)
    folders = request.context.experiments_roots + [Path.home()]
    trainings = find_training_processes()
    attach_training_progress(trainings=trainings, context=request.context)
    return {"memory": read_memory_status(), "gpus": read_gpu_status(), "disks": read_disk_status(folders=folders),
            "load": read_load_status(), "trainings": trainings, "hostname": os.uname().nodename}


def route_system_history(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the samples of the last hour (GPU utilization, power and temperature, available memory, page cache, swap,
    load).

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'samples', oldest first, and the 'interval_seconds'.
    """
    monitor = get_system_monitor(context=request.context)
    return {"samples": list(monitor.history), "interval_seconds": SAMPLING_INTERVAL_SECONDS}


ROUTES = {("GET", "/api/system/status"): route_system_status,
          ("GET", "/api/system/history"): route_system_history}
