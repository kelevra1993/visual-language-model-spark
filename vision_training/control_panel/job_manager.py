"""
Jobs of the control panel: every training, evaluation, export, dataset creation or tool the pages launch runs detached
from the panel through job_runner.py, in a folder of '<state folder>/jobs/' holding its description, console, process
identifiers and return code, so that the jobs keep running and stay listed when the panel is stopped or restarted. A
job is stopped with a keyboard interrupt sent to its command (what 'kill -INT' or Ctrl+C does, a training then saving
its checkpoint before exiting), or terminated when forced. The training queue launches the queued trainings one after
the other, at most 'maximum_parallel_trainings' at once (the trainings started from a terminal counted, see
system_status.py) and only while the machine keeps 'minimum_available_memory_gigabytes' free, its settings kept in
'<state folder>/settings.json'.
"""

import json
import os
import secrets
import signal
import subprocess
import threading
import time

from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List, Optional

from vision_training.control_panel.job_runner import (CONSOLE_FILE_NAME, EXIT_FILE_NAME, JOB_FILE_NAME,
                                                      PROCESS_FILE_NAME, write_json_file)
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest
from vision_training.control_panel.run_details import attach_training_progress
from vision_training.control_panel.system_status import find_training_processes, read_memory_status

# Module of the runner of every job, and the files of the queue and of the settings in the state folder
RUNNER_MODULE = "vision_training.control_panel.job_runner"
QUEUE_FILE_NAME = "training_queue.json"
SETTINGS_FILE_NAME = "settings.json"

# File written when the panel asks a job to stop, so that its end is shown as stopped rather than failed
STOP_FILE_NAME = "stop_requested.json"

# Settings of the queue: two trainings at once at most (a third one gains nothing on this machine) and a memory margin
# below which the trainings slow down two to three times
DEFAULT_SETTINGS = {"maximum_parallel_trainings": 2, "minimum_available_memory_gigabytes": 25.0, "queue_paused": False}

# Interval of the checks of the queue, and the bytes of the end of a console sent when no offset is given
QUEUE_CHECK_INTERVAL_SECONDS = 10.0
DEFAULT_LOG_TAIL_BYTES = 256 * 1024

# Modules a page may launch as a job: those of the repository
LAUNCHABLE_MODULE_PREFIXES = ("vision_training.", "scripts.")


def is_process_alive(process_identifier: int) -> bool:
    """
    Tells whether a process still runs (a zombie, ended but not yet collected, counting as ended).

    Args:
        process_identifier (int): The process.

    Returns:
        bool: True while it runs.
    """
    try:
        status_text = Path(f"/proc/{process_identifier}/stat").read_text()
    except OSError:
        return False
    return status_text.rsplit(")", maxsplit=1)[1].split()[0] != "Z"


def read_json_record(path: Path) -> Optional[Dict[str, Any]]:
    """
    Reads a record of a job folder, None when it is not written yet.

    Args:
        path (Path): The record file.

    Returns:
        Optional[Dict[str, Any]]: Its content.
    """
    if not path.is_file():
        return None
    return json.loads(path.read_text())


class JobManager:
    """
    Launches, lists and stops the jobs of the panel, and runs the training queue in a background thread.
    """

    def __init__(self, context: PanelContext) -> None:
        """
        Prepares the jobs folder of the state folder and starts the queue thread.

        Args:
            context (PanelContext): The context of the panel.
        """
        self.context = context
        self.jobs_folder = context.state_folder / "jobs"
        self.jobs_folder.mkdir(parents=True, exist_ok=True)
        self.queue_lock = threading.Lock()
        self.queue_thread = threading.Thread(target=self.run_queue_forever, name="training-queue", daemon=True)
        self.queue_thread.start()

    def read_settings(self) -> Dict[str, Any]:
        """
        Reads the settings of the queue, the defaults for those never saved.

        Returns:
            Dict[str, Any]: The settings.
        """
        settings_path = self.context.state_folder / SETTINGS_FILE_NAME
        saved_settings = json.loads(settings_path.read_text()) if settings_path.is_file() else {}
        return {**DEFAULT_SETTINGS, **saved_settings}

    def write_settings(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """
        Saves settings of the queue, refusing unknown names and values of the wrong type.

        Args:
            settings (Dict[str, Any]): The settings to change.

        Returns:
            Dict[str, Any]: Every setting after the change.

        Raises:
            PanelError: If a setting is unknown or of the wrong type.
        """
        current_settings = self.read_settings()
        for name, value in settings.items():
            if name not in DEFAULT_SETTINGS:
                raise PanelError(message=f"Unknown setting '{name}', expected one of {list(DEFAULT_SETTINGS)}.")
            expected_type = type(DEFAULT_SETTINGS[name])
            if expected_type is float and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if not isinstance(value, expected_type):
                raise PanelError(message=f"The setting '{name}' must be a {expected_type.__name__}, got {value!r}.")
            current_settings[name] = value
        write_json_file(path=self.context.state_folder / SETTINGS_FILE_NAME, content=current_settings)
        return current_settings

    def launch_job(self, kind: str, title: str, command: List[str], related: Dict[str, Any],
                   environment: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Starts a command as a job: its folder written, then the runner started detached in a session of its own, so
        that it outlives the panel and its interrupt never reaches the panel.

        Args:
            kind (str): The kind of job ('training', 'evaluation', 'export', 'tool', 'service'...).
            title (str): The title shown by the pages.
            command (List[str]): The command, the program first.
            related (Dict[str, Any]): What the job works on (configuration file, run folder), shown and linked by
                the pages.
            environment (Optional[Dict[str, str]]): Variables added to the environment of the command.

        Returns:
            Dict[str, Any]: The description of the job (describe_job).
        """
        job_identifier = f"{datetime.now():%Y%m%d-%H%M%S}-{kind}-{secrets.token_hex(nbytes=2)}"
        job_folder = self.jobs_folder / job_identifier
        job_folder.mkdir(parents=True)
        write_json_file(path=job_folder / JOB_FILE_NAME,
                        content={"job_identifier": job_identifier, "kind": kind, "title": title, "command": command,
                                 "working_folder": str(self.context.repository_root), "environment": environment or {},
                                 "related": related, "created": datetime.now().isoformat(timespec="seconds")})
        runner_command = [str(self.context.python_executable), "-m", RUNNER_MODULE, "--job_folder", str(job_folder)]
        with open(job_folder / "runner.log", "ab") as runner_log:
            subprocess.Popen(args=runner_command, cwd=self.context.repository_root, stdout=runner_log,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)

        # The runner writes the process identifiers within a moment, waited for so that the job is listed as running
        for _ in range(50):
            if (job_folder / PROCESS_FILE_NAME).is_file() or (job_folder / EXIT_FILE_NAME).is_file():
                break
            time.sleep(0.1)
        return self.describe_job(job_folder=job_folder)

    def describe_job(self, job_folder: Path) -> Dict[str, Any]:
        """
        Describes a job from the files of its folder: its description, its status ('starting', 'running', 'finished',
        'failed', 'stopped' or 'lost' when its runner died without writing the end, e.g. at a reboot), its return
        code, its start and end times and the size of its console.

        Args:
            job_folder (Path): The job folder.

        Returns:
            Dict[str, Any]: The job description with 'status', 'return_code', 'started', 'ended', 'console_bytes' and
                the 'command_process_identifier'.
        """
        job = json.loads((job_folder / JOB_FILE_NAME).read_text())
        process = read_json_record(path=job_folder / PROCESS_FILE_NAME)
        exit_record = read_json_record(path=job_folder / EXIT_FILE_NAME)
        stop_requested = (job_folder / STOP_FILE_NAME).is_file()

        # Status from the end record, else from the runner process
        if exit_record is not None:
            if stop_requested:
                status = "stopped"
            else:
                status = "finished" if exit_record["return_code"] == 0 else "failed"
        elif process is None:
            created = datetime.fromisoformat(job["created"])
            status = "starting" if (datetime.now() - created).total_seconds() < 30 else "lost"
        else:
            status = "running" if is_process_alive(process_identifier=process["runner_process_identifier"]) \
                else "lost"
        console_path = job_folder / CONSOLE_FILE_NAME
        return {**job, "status": status, "stop_requested": stop_requested,
                "return_code": exit_record["return_code"] if exit_record else None,
                "started": process["started"] if process else None,
                "ended": exit_record["ended"] if exit_record else None,
                "command_process_identifier": process["command_process_identifier"] if process else None,
                "console_bytes": console_path.stat().st_size if console_path.is_file() else 0,
                "job_folder": str(job_folder)}

    def get_job_folder(self, job_identifier: str) -> Path:
        """
        Finds the folder of a job, refusing an identifier that is not one of a job folder.

        Args:
            job_identifier (str): The job.

        Returns:
            Path: Its folder.

        Raises:
            PanelError: If no job has this identifier (404).
        """
        job_folder = self.jobs_folder / job_identifier
        if "/" in job_identifier or not (job_folder / JOB_FILE_NAME).is_file():
            raise PanelError(message=f"No job {job_identifier}.", status=HTTPStatus.NOT_FOUND)
        return job_folder

    def list_jobs(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Lists the jobs, the newest first, of one kind or of every kind.

        Args:
            kind (Optional[str]): The kind kept, None for every kind.

        Returns:
            List[Dict[str, Any]]: The job descriptions.
        """
        jobs = []
        for job_folder in sorted(self.jobs_folder.iterdir(), reverse=True):
            if not (job_folder / JOB_FILE_NAME).is_file():
                continue
            job = self.describe_job(job_folder=job_folder)
            if kind is None or job["kind"] == kind:
                jobs.append(job)
        return jobs

    def read_console(self, job_identifier: str, offset: Optional[int],
                     maximum_bytes: int = DEFAULT_LOG_TAIL_BYTES) -> Dict[str, Any]:
        """
        Reads the console of a job from an offset, or its end when no offset is given, so that a page follows a running
        job by asking for what was added since its last read.

        Args:
            job_identifier (str): The job.
            offset (Optional[int]): The first byte read, None for the last maximum_bytes.
            maximum_bytes (int): The most bytes read at once.

        Returns:
            Dict[str, Any]: 'text', 'offset' (of the text), 'next_offset' and 'size' of the console.
        """
        console_path = self.get_job_folder(job_identifier=job_identifier) / CONSOLE_FILE_NAME
        size = console_path.stat().st_size if console_path.is_file() else 0
        start = max(0, size - maximum_bytes) if offset is None else min(max(0, offset), size)
        text = ""
        if size > start:
            with open(console_path, "rb") as console_file:
                console_file.seek(start)
                content = console_file.read(maximum_bytes)
            text = content.decode(errors="replace")
            size = max(size, start + len(content))
            return {"text": text, "offset": start, "next_offset": start + len(content), "size": size}
        return {"text": text, "offset": start, "next_offset": start, "size": size}

    def stop_job(self, job_identifier: str, force: bool) -> Dict[str, Any]:
        """
        Stops a running job: a keyboard interrupt sent to its command, a training then saving its checkpoint before
        exiting, or with force a termination of the runner, passed on to the command.

        Args:
            job_identifier (str): The job.
            force (bool): Terminate instead of interrupting.

        Returns:
            Dict[str, Any]: The job description after the signal.

        Raises:
            PanelError: If the job does not run.
        """
        job_folder = self.get_job_folder(job_identifier=job_identifier)
        job = self.describe_job(job_folder=job_folder)
        if job["status"] != "running":
            raise PanelError(message=f"The job {job_identifier} is {job['status']}, not running.")
        process = read_json_record(path=job_folder / PROCESS_FILE_NAME)
        write_json_file(path=job_folder / STOP_FILE_NAME, content={"requested": datetime.now().isoformat(),
                                                                   "force": force})
        if force:
            os.kill(process["runner_process_identifier"], signal.SIGTERM)
        else:
            os.kill(process["command_process_identifier"], signal.SIGINT)
        return self.describe_job(job_folder=job_folder)

    def remove_job(self, job_identifier: str) -> None:
        """
        Deletes the folder of an ended job (its description and console), the outputs of the job being left untouched.

        Args:
            job_identifier (str): The job.

        Raises:
            PanelError: If the job still runs.
        """
        job_folder = self.get_job_folder(job_identifier=job_identifier)
        job = self.describe_job(job_folder=job_folder)
        if job["status"] in ["running", "starting"]:
            raise PanelError(message=f"The job {job_identifier} still runs; stop it first.")
        for file_path in sorted(job_folder.rglob("*"), reverse=True):
            if file_path.is_dir():
                file_path.rmdir()
            else:
                file_path.unlink()
        job_folder.rmdir()

    def read_queue(self) -> List[Dict[str, Any]]:
        """
        Reads the queued trainings, the next one first.

        Returns:
            List[Dict[str, Any]]: One entry per queued training: 'queue_identifier', 'configuration_path', 'title',
                'related' and 'queued'.
        """
        queue_path = self.context.state_folder / QUEUE_FILE_NAME
        return json.loads(queue_path.read_text()) if queue_path.is_file() else []

    def write_queue(self, queue: List[Dict[str, Any]]) -> None:
        """
        Saves the queued trainings.

        Args:
            queue (List[Dict[str, Any]]): The entries, the next one first.
        """
        write_json_file(path=self.context.state_folder / QUEUE_FILE_NAME, content=queue)

    def add_to_queue(self, configuration_path: Path, title: str, related: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adds a training to the end of the queue.

        Args:
            configuration_path (Path): The configuration file of the training.
            title (str): The title of the training.
            related (Dict[str, Any]): What the training works on (its run folder).

        Returns:
            Dict[str, Any]: The queue entry.
        """
        with self.queue_lock:
            queue = self.read_queue()
            entry = {"queue_identifier": secrets.token_hex(nbytes=4), "configuration_path": str(configuration_path),
                     "title": title, "related": related, "queued": datetime.now().isoformat(timespec="seconds")}
            self.write_queue(queue=queue + [entry])
        return entry

    def change_queue(self, queue_identifier: str, action: str) -> List[Dict[str, Any]]:
        """
        Removes a queued training or moves it up or down.

        Args:
            queue_identifier (str): The queue entry.
            action (str): 'remove', 'up' or 'down'.

        Returns:
            List[Dict[str, Any]]: The queue after the change.

        Raises:
            PanelError: If the entry or the action is unknown.
        """
        with self.queue_lock:
            queue = self.read_queue()
            positions = [index for index, entry in enumerate(queue) if entry["queue_identifier"] == queue_identifier]
            if not positions:
                raise PanelError(message=f"No queued training {queue_identifier}.", status=HTTPStatus.NOT_FOUND)
            position = positions[0]
            if action == "remove":
                queue.pop(position)
            elif action in ["up", "down"]:
                other_position = position - 1 if action == "up" else position + 1
                if 0 <= other_position < len(queue):
                    queue[position], queue[other_position] = queue[other_position], queue[position]
            else:
                raise PanelError(message=f"Unknown queue action '{action}', expected remove, up or down.")
            self.write_queue(queue=queue)
            return queue

    def launch_training(self, configuration_path: Path, title: str, related: Dict[str, Any]) -> Dict[str, Any]:
        """
        Launches a training of the repository from a configuration file as a job, as
        'python -m vision_training.main --configuration_path=<file>' would from the repository root.

        Args:
            configuration_path (Path): The configuration file.
            title (str): The title of the job.
            related (Dict[str, Any]): What the training works on (its run folder).

        Returns:
            Dict[str, Any]: The job description.
        """
        command = [str(self.context.python_executable), "-m", "vision_training.main",
                   f"--configuration_path={configuration_path}"]
        return self.launch_job(kind="training", title=title, command=command,
                               related={**related, "configuration_path": str(configuration_path)})

    def describe_queue_state(self) -> Dict[str, Any]:
        """
        Describes whether the queue may launch its next training now and why not otherwise, read by the training page.

        Returns:
            Dict[str, Any]: 'running_trainings', 'available_gigabytes', 'settings', 'can_launch' and 'reason'.
        """
        settings = self.read_settings()
        running_trainings = len(find_training_processes())
        available_gigabytes = read_memory_status()["available_gigabytes"]
        reason = None
        if settings["queue_paused"]:
            reason = "The queue is paused."
        elif running_trainings >= settings["maximum_parallel_trainings"]:
            reason = (f"{running_trainings} trainings run, the most the queue launches at once being "
                      f"{settings['maximum_parallel_trainings']}.")
        elif available_gigabytes < settings["minimum_available_memory_gigabytes"]:
            reason = (f"Only {available_gigabytes:.1f} GB of memory available, below the margin of "
                      f"{settings['minimum_available_memory_gigabytes']:g} GB.")
        return {"running_trainings": running_trainings, "available_gigabytes": available_gigabytes,
                "settings": settings, "can_launch": reason is None, "reason": reason}

    def run_queue_forever(self) -> None:
        """
        Launches the next queued training whenever the queue state allows it, checking every
        QUEUE_CHECK_INTERVAL_SECONDS, and waits a minute after a launch so that the new training loads its data and
        reaches its memory before the next check counts it.
        """
        while True:
            time.sleep(QUEUE_CHECK_INTERVAL_SECONDS)
            try:
                with self.queue_lock:
                    queue = self.read_queue()
                    if not queue or not self.describe_queue_state()["can_launch"]:
                        continue
                    entry = queue.pop(0)
                    self.write_queue(queue=queue)
                self.launch_training(configuration_path=Path(entry["configuration_path"]), title=entry["title"],
                                     related=entry["related"])
                time.sleep(60.0)
            except (OSError, ValueError) as error:
                print(f"The training queue failed to launch: {error}", flush=True)


def get_job_manager(context: PanelContext) -> JobManager:
    """
    Gives the job manager of the panel, created with its queue thread at the first request needing it.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        JobManager: The job manager.
    """
    with context.lock:
        if "job_manager" not in context.managers:
            context.managers["job_manager"] = JobManager(context=context)
        return context.managers["job_manager"]


def route_list_jobs(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the jobs of the panel, of the kind of the query or of every kind, a running training job with the
    'training_progress' of its run (run_details.attach_training_progress) for the time left of the jobs table.

    Args:
        request (PanelRequest): The request, with an optional 'kind'.

    Returns:
        Dict[str, Any]: 'jobs', the newest first.
    """
    jobs = get_job_manager(context=request.context).list_jobs(kind=request.query.get("kind") or None)
    running_trainings = [job for job in jobs if job["kind"] == "training" and job["status"] == "running"]
    if running_trainings:
        trainings = find_training_processes()
        attach_training_progress(trainings=trainings, context=request.context)
        trainings_by_process = {training["process_identifier"]: training for training in trainings}
        for job in running_trainings:
            training = trainings_by_process.get(job["command_process_identifier"])
            job["training_progress"] = training["progress"] if training is not None else None
    return {"jobs": jobs}


def route_job(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the description of one job.

    Args:
        request (PanelRequest): The request, with the 'job' identifier.

    Returns:
        Dict[str, Any]: The job description.
    """
    manager = get_job_manager(context=request.context)
    return manager.describe_job(job_folder=manager.get_job_folder(job_identifier=request.require_query(name="job")))


def route_job_console(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the console of a job from the 'offset' of the query, or its end without one.

    Args:
        request (PanelRequest): The request, with the 'job' identifier and an optional 'offset'.

    Returns:
        Dict[str, Any]: The text read and the offsets (JobManager.read_console).
    """
    offset_text = request.query.get("offset", "")
    return get_job_manager(context=request.context).read_console(
        job_identifier=request.require_query(name="job"), offset=int(offset_text) if offset_text else None)


def route_stop_job(request: PanelRequest) -> Dict[str, Any]:
    """
    Stops a job: an interrupt, or a termination with 'force'.

    Args:
        request (PanelRequest): The request, with the 'job' identifier and an optional 'force' in the body.

    Returns:
        Dict[str, Any]: The job description.
    """
    return get_job_manager(context=request.context).stop_job(job_identifier=request.require_body(name="job"),
                                                             force=bool(request.body.get("force", False)))


def route_remove_job(request: PanelRequest) -> Dict[str, Any]:
    """
    Deletes the folder of an ended job.

    Args:
        request (PanelRequest): The request, with the 'job' identifier in the body.

    Returns:
        Dict[str, Any]: 'removed', the identifier.
    """
    job_identifier = request.require_body(name="job")
    get_job_manager(context=request.context).remove_job(job_identifier=job_identifier)
    return {"removed": job_identifier}


def route_launch_module(request: PanelRequest) -> Dict[str, Any]:
    """
    Launches a module of the repository with arguments as a job (a script of the tools page, an evaluation, an
    export), as 'python -m <module> <arguments>' would from the repository root.

    Args:
        request (PanelRequest): The request, with 'module', 'arguments' (a list of texts), and optional 'kind',
            'title' and 'related' in the body.

    Returns:
        Dict[str, Any]: The job description.

    Raises:
        PanelError: If the module is not one of the repository or the arguments are not texts.
    """
    module = request.require_body(name="module")
    arguments = request.require_body(name="arguments")
    if not isinstance(module, str) or not module.startswith(LAUNCHABLE_MODULE_PREFIXES):
        raise PanelError(message=f"Only the modules of the repository can be launched "
                                 f"({', '.join(LAUNCHABLE_MODULE_PREFIXES)}), got {module!r}.")
    if not isinstance(arguments, list) or not all(isinstance(argument, str) for argument in arguments):
        raise PanelError(message="The arguments must be a list of texts.")
    command = [str(request.context.python_executable), "-m", module] + arguments
    return get_job_manager(context=request.context).launch_job(
        kind=request.body.get("kind", "tool"), title=request.body.get("title", module), command=command,
        related=request.body.get("related", {}))


def route_queue(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the queued trainings and whether the next one may be launched now.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'queue' and 'state' (JobManager.describe_queue_state).
    """
    manager = get_job_manager(context=request.context)
    return {"queue": manager.read_queue(), "state": manager.describe_queue_state()}


def route_change_queue(request: PanelRequest) -> Dict[str, Any]:
    """
    Removes a queued training or moves it.

    Args:
        request (PanelRequest): The request, with 'queue_identifier' and 'action' in the body.

    Returns:
        Dict[str, Any]: 'queue' after the change.
    """
    return {"queue": get_job_manager(context=request.context).change_queue(
        queue_identifier=request.require_body(name="queue_identifier"), action=request.require_body(name="action"))}


def route_settings(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the settings of the queue, or saves those of the body of a POST.

    Args:
        request (PanelRequest): The request, a POST holding the settings to change.

    Returns:
        Dict[str, Any]: Every setting.
    """
    manager = get_job_manager(context=request.context)
    if request.body:
        return manager.write_settings(settings=request.body)
    return manager.read_settings()


def route_stop_process(request: PanelRequest) -> Dict[str, Any]:
    """
    Interrupts a training started outside the panel (from a terminal), found by find_training_processes, as Ctrl+C
    would: the training saves its checkpoint before exiting. Only a running training of the repository can be
    interrupted this way.

    Args:
        request (PanelRequest): The request, with the 'process_identifier' in the body.

    Returns:
        Dict[str, Any]: 'interrupted', the process identifier.

    Raises:
        PanelError: If the process is not a running training.
    """
    process_identifier = int(request.require_body(name="process_identifier"))
    training_identifiers = [training["process_identifier"] for training in find_training_processes()]
    if process_identifier not in training_identifiers:
        raise PanelError(message=f"The process {process_identifier} is not a running training of the repository.")
    os.kill(process_identifier, signal.SIGINT)
    return {"interrupted": process_identifier}


ROUTES = {("GET", "/api/jobs/list"): route_list_jobs,
          ("GET", "/api/jobs/job"): route_job,
          ("GET", "/api/jobs/console"): route_job_console,
          ("POST", "/api/jobs/stop"): route_stop_job,
          ("POST", "/api/jobs/remove"): route_remove_job,
          ("POST", "/api/jobs/launch_module"): route_launch_module,
          ("GET", "/api/jobs/queue"): route_queue,
          ("POST", "/api/jobs/queue/change"): route_change_queue,
          ("GET", "/api/jobs/settings"): route_settings,
          ("POST", "/api/jobs/settings"): route_settings,
          ("POST", "/api/jobs/stop_process"): route_stop_process}
