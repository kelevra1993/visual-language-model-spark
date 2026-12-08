"""
Inference sessions of the control panel, behind the inference page: a session is a worker process
(inference_worker.py) holding one trained run, checkpoint and weights on the GPU, started from the page, which then
sends it images (uploaded from the browser, picked from a folder of the machine, or sampled from the test split of the
run) and shows the predictions it draws, redrawn at another score threshold for the detection tasks. The manager
starts the workers with the Python of the repository, talks to them in JSON lines over their standard input and
output (one request at a time per session, a crashed or stuck worker answered with the end of its log), lists them
with their state, stops them on request, after IDLE_TIMEOUT_SECONDS without request and when the panel ends (a worker
also ends by itself when the panel dies, its standard input closing). The images of a session (uploads and drawings)
sit in '<state folder>/inference_sessions/<session>/', deleted with the session, and the logs of the workers in
'<state folder>/inference_sessions/logs/'.
"""

import atexit
import base64
import binascii
import json
import os
import re
import select
import shutil
import subprocess
import threading
import time
import traceback

from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from vision_training.control_panel.job_manager import get_job_manager, is_process_alive
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest, check_readable_path
from vision_training.control_panel.run_details import list_checkpoints
from vision_training.control_panel.run_discovery import RUN_CONFIGURATION_FILE_NAME, check_run_folder
from vision_training.control_panel.system_status import read_memory_status, read_resident_gigabytes

# Folder of the sessions in the state folder, and the folder of the logs of their workers inside it
SESSIONS_FOLDER_NAME = "inference_sessions"
LOGS_FOLDER_NAME = "logs"

# Logs of ended workers kept, the oldest deleted when the manager starts
KEPT_LOG_COUNT = 30

# Seconds without request after which a session is stopped, and between two checks of the sessions
IDLE_TIMEOUT_SECONDS = 15 * 60
MONITOR_INTERVAL_SECONDS = 20

# Seconds a worker may take to load its model, and to answer one request, before it counts as stuck and is stopped
LOAD_TIMEOUT_SECONDS = 600
REQUEST_TIMEOUT_SECONDS = 900

# Seconds a stopped worker gets to end after its standard input closes, then after SIGTERM
STOP_GRACE_SECONDS = 5

# Sessions alive at once at most, each holding a model and a CUDA context next to the trainings of the machine
MAXIMUM_LIVE_SESSIONS = 3

# Ended sessions kept in the list of the page, with their reason or error
KEPT_ENDED_SESSIONS = 10

# Characters of the end of the log of a worker shown when it ends unexpectedly
LOG_TAIL_CHARACTERS = 4000

# Bytes read from the output of a worker at once
READ_CHUNK_BYTES = 1024 * 1024

# Characters kept in the file names of the uploaded images, the others replaced by '_'
UPLOAD_NAME_PATTERN = re.compile(pattern=r"[^A-Za-z0-9._-]")

# States of a session: starting its worker and loading the model, ready for requests, answering one, ended
LIVE_STATES = ["loading", "ready", "busy"]


class InferenceSession:
    """
    One inference session: its run, checkpoint and weights, its worker process and the state the page shows, with
    the lock that keeps its requests one at a time.
    """

    def __init__(self, session_identifier: str, run_folder: Path, iteration: Optional[int],
                 use_averaged_weights: bool, folder: Path, log_path: Path) -> None:
        """
        Creates the record of a session before its worker starts.

        Args:
            session_identifier (str): The identifier of the session.
            run_folder (Path): The run folder.
            iteration (Optional[int]): The asked checkpoint iteration, None for the last one.
            use_averaged_weights (bool): Whether the moving average of the weights is loaded.
            folder (Path): The folder of the images of the session.
            log_path (Path): The log of its worker.
        """
        self.session_identifier = session_identifier
        self.run_folder = run_folder
        self.iteration = iteration
        self.use_averaged_weights = use_averaged_weights
        self.folder = folder
        self.log_path = log_path
        self.process: Optional[subprocess.Popen] = None
        self.status = "loading"
        self.model: Optional[Dict[str, Any]] = None
        self.error: Optional[Dict[str, str]] = None
        self.stop_reason: Optional[str] = None
        self.started_time = time.time()
        self.last_used_time = time.time()
        self.ended_time: Optional[float] = None
        self.request_lock = threading.Lock()
        self.read_buffer = b""
        self.request_counter = 0
        self.result_counter = 0

    def describe(self) -> Dict[str, Any]:
        """
        Describes the session for the page: its run and checkpoint, its state, its idle time left, its process and
        memory, its model once loaded and its error or stop reason.

        Returns:
            Dict[str, Any]: The description, JSON-able.
        """
        process_identifier = self.process.pid if self.process is not None else None
        idle_seconds = time.time() - self.last_used_time
        return {"session_identifier": self.session_identifier, "run_folder": str(self.run_folder),
                "run_name": self.run_folder.name, "requested_iteration": self.iteration,
                "iteration": self.model["iteration"] if self.model else self.iteration,
                "task": self.model["task"] if self.model else None,
                "use_averaged_weights": self.use_averaged_weights, "status": self.status,
                "started": self.started_time, "last_used": self.last_used_time, "ended": self.ended_time,
                "idle_seconds_left": max(0.0, IDLE_TIMEOUT_SECONDS - idle_seconds)
                if self.status in LIVE_STATES else None,
                "process_identifier": process_identifier,
                "resident_gigabytes": read_resident_gigabytes(process_identifier=process_identifier)
                if process_identifier is not None and self.status in LIVE_STATES else None,
                "log_path": str(self.log_path), "model": self.model, "error": self.error,
                "stop_reason": self.stop_reason}


class InferenceSessionManager:
    """
    Sessions of the panel: their start, the requests sent to their workers, their list and their stop, by hand, when
    idle, or when the panel ends.
    """

    def __init__(self, context: PanelContext) -> None:
        """
        Prepares the folders of the sessions (removing those of the workers of an earlier panel that no longer run and
        the oldest logs), then starts the thread stopping the idle sessions and registers the stop of every session
        at the end of the panel.

        Args:
            context (PanelContext): The context of the panel.
        """
        self.context = context
        self.sessions: Dict[str, InferenceSession] = {}
        self.lock = threading.Lock()
        self.sessions_folder = context.state_folder / SESSIONS_FOLDER_NAME
        self.logs_folder = self.sessions_folder / LOGS_FOLDER_NAME
        self.logs_folder.mkdir(parents=True, exist_ok=True)
        self.remove_leftovers()
        threading.Thread(target=self.monitor_forever, name="inference_session_monitor", daemon=True).start()
        atexit.register(self.stop_all_sessions)

    def remove_leftovers(self) -> None:
        """
        Deletes the folders of the sessions of an earlier panel whose worker no longer runs (its process identifier
        recorded in 'worker.json'), and the oldest logs beyond KEPT_LOG_COUNT.
        """
        for session_folder in self.sessions_folder.iterdir():
            if not session_folder.is_dir() or session_folder == self.logs_folder:
                continue
            record_path = session_folder / "worker.json"
            if record_path.is_file():
                process_identifier = json.loads(s=record_path.read_text())["process_identifier"]
                if is_process_alive(process_identifier=process_identifier):
                    continue
            shutil.rmtree(path=session_folder)
        log_paths = sorted(self.logs_folder.glob("*.log"), key=lambda path: path.stat().st_mtime)
        for log_path in log_paths[:-KEPT_LOG_COUNT]:
            log_path.unlink()

    def start_session(self, run_folder: Path, iteration: Optional[int], use_averaged_weights: bool) -> Dict[str, Any]:
        """
        Starts a worker loading a run, or answers the live session already holding the same run, iteration and
        weights. The model loads in the background, the page polling the list until the session is ready.

        Args:
            run_folder (Path): The run folder, checked by the route.
            iteration (Optional[int]): The checkpoint iteration, None for the last one.
            use_averaged_weights (bool): Whether the moving average of the weights is loaded.

        Returns:
            Dict[str, Any]: The session description with 'reused'.

        Raises:
            PanelError: If MAXIMUM_LIVE_SESSIONS sessions are alive, or the available memory is below the margin of the
                trainings.
        """
        with self.lock:
            # A live session of the same run, checkpoint and weights is reused
            live_sessions = [session for session in self.sessions.values() if session.status in LIVE_STATES]
            for session in live_sessions:
                if session.run_folder == run_folder and session.iteration == iteration and \
                        session.use_averaged_weights == use_averaged_weights:
                    session.last_used_time = time.time()
                    return {**session.describe(), "reused": True}
            if len(live_sessions) >= MAXIMUM_LIVE_SESSIONS:
                raise PanelError(message=f"{len(live_sessions)} inference sessions are running, the most at once: stop "
                                         f"one before starting another.", status=HTTPStatus.CONFLICT)

            # The margin of available memory the training queue keeps for the trainings
            memory_margin = get_job_manager(context=self.context).read_settings()[
                "minimum_available_memory_gigabytes"]
            available_gigabytes = read_memory_status()["available_gigabytes"]
            if available_gigabytes < memory_margin:
                raise PanelError(message=f"Only {available_gigabytes:.1f} GB of memory available, below the margin of "
                                         f"{memory_margin:.0f} GB kept for the trainings (setting of the training "
                                         f"queue): no session started.", status=HTTPStatus.CONFLICT)

            # Folder, log and worker of the session, its model loaded by the worker
            session_identifier = f"{datetime.now():%Y%m%d_%H%M%S}_{os.urandom(2).hex()}"
            session = InferenceSession(session_identifier=session_identifier, run_folder=run_folder,
                                       iteration=iteration, use_averaged_weights=use_averaged_weights,
                                       folder=self.sessions_folder / session_identifier,
                                       log_path=self.logs_folder / f"{session_identifier}.log")
            session.folder.mkdir(parents=True)
            command = [str(self.context.python_executable), "-m", "vision_training.control_panel.inference_worker",
                       "--run_folder", str(run_folder)]
            if iteration is not None:
                command += ["--iteration", str(iteration)]
            if use_averaged_weights:
                command.append("--use_averaged_weights")
            with open(session.log_path, "w") as log_file:
                log_file.write(f"{' '.join(command)}\n")
                log_file.flush()
                session.process = subprocess.Popen(args=command, cwd=self.context.repository_root,
                                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log_file,
                                                   env={**os.environ, "PYTHONUNBUFFERED": "1"})
            (session.folder / "worker.json").write_text(json.dumps({"process_identifier": session.process.pid}))
            self.sessions[session_identifier] = session
            self.forget_old_sessions()
        threading.Thread(target=self.wait_until_ready, args=(session,), name=f"inference_load_{session_identifier}",
                         daemon=True).start()
        return {**session.describe(), "reused": False}

    def forget_old_sessions(self) -> None:
        """
        Keeps the KEPT_ENDED_SESSIONS most recently ended sessions in the list of the page, forgetting the older ones
        (their folders are already deleted, their logs kept). Called with the lock held.
        """
        ended_sessions = sorted((session for session in self.sessions.values() if session.status not in LIVE_STATES),
                                key=lambda session: session.ended_time or 0.0)
        for session in ended_sessions[:-KEPT_ENDED_SESSIONS]:
            del self.sessions[session.session_identifier]

    def read_log_tail(self, session: InferenceSession) -> str:
        """
        Reads the end of the log of a worker, shown when the worker ends without an answer.

        Args:
            session (InferenceSession): The session.

        Returns:
            str: The last LOG_TAIL_CHARACTERS characters of its log.
        """
        return session.log_path.read_text(errors="replace")[-LOG_TAIL_CHARACTERS:]

    def read_worker_message(self, session: InferenceSession, timeout_seconds: float) -> Dict[str, Any]:
        """
        Reads the next JSON line written by the worker of a session, waiting at most timeout_seconds.

        Args:
            session (InferenceSession): The session.
            timeout_seconds (float): The longest wait.

        Returns:
            Dict[str, Any]: The message.

        Raises:
            PanelError: If the worker ends (its output closes) or does not answer in time (504), with the end of its
                log, or writes a line that is not JSON.
        """
        deadline = time.time() + timeout_seconds
        output_descriptor = session.process.stdout.fileno()
        while b"\n" not in session.read_buffer:
            remaining_seconds = deadline - time.time()
            if remaining_seconds <= 0:
                raise PanelError(message=f"The worker of the session did not answer in {timeout_seconds:.0f} seconds.",
                                 status=HTTPStatus.GATEWAY_TIMEOUT)
            readable, _, _ = select.select([output_descriptor], [], [], remaining_seconds)
            if not readable:
                continue
            chunk = os.read(output_descriptor, READ_CHUNK_BYTES)
            if not chunk:
                session.process.wait(timeout=STOP_GRACE_SECONDS)
                raise PanelError(message=f"The worker of the session ended (exit code {session.process.returncode}). "
                                         f"End of its log:\n{self.read_log_tail(session=session)}",
                                 status=HTTPStatus.INTERNAL_SERVER_ERROR)
            session.read_buffer += chunk
        line, session.read_buffer = session.read_buffer.split(b"\n", maxsplit=1)
        try:
            return json.loads(line)
        except json.JSONDecodeError as error:
            raise PanelError(message=f"The worker of the session wrote a line that is not JSON ({error}): "
                                     f"{line[:200]!r}", status=HTTPStatus.INTERNAL_SERVER_ERROR) from error

    def wait_until_ready(self, session: InferenceSession) -> None:
        """
        Waits in the background for the first message of a starting worker: its model description ('ready'), or the
        error of its loading ('failed'), or its end, the session then becoming ready or failed.

        Args:
            session (InferenceSession): The starting session.
        """
        try:
            message = self.read_worker_message(session=session, timeout_seconds=LOAD_TIMEOUT_SECONDS)
        except PanelError as error:
            message = {"event": "failed", "message": error.message, "traceback": ""}
        with self.lock:
            if session.status != "loading":
                return
            if message["event"] == "ready":
                session.model = message["model"]
                session.status = "ready"
                session.last_used_time = time.time()
                return
        session.error = {"message": message["message"], "traceback": message["traceback"]}
        self.stop_session(session=session, reason="the model could not be loaded", status="failed")

    def get_session(self, session_identifier: str) -> InferenceSession:
        """
        Finds a session of the panel.

        Args:
            session_identifier (str): The identifier of the session.

        Returns:
            InferenceSession: The session.

        Raises:
            PanelError: If no session has this identifier (404).
        """
        with self.lock:
            if session_identifier not in self.sessions:
                raise PanelError(message=f"No inference session {session_identifier}.", status=HTTPStatus.NOT_FOUND)
            return self.sessions[session_identifier]

    def send_request(self, session: InferenceSession, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sends one request to the worker of a ready session and waits for its answer, the requests of a session going
        one at a time; a worker ending or stuck stops the session with its log.

        Args:
            session (InferenceSession): The session.
            request (Dict[str, Any]): The request, its 'command' and parameters.

        Returns:
            Dict[str, Any]: The answer of the worker.

        Raises:
            PanelError: If the session is not ready, if the worker ends or does not answer in time, or if the request
                fails in the worker (its message, with its traceback in the log).
        """
        if not session.request_lock.acquire(timeout=REQUEST_TIMEOUT_SECONDS):
            raise PanelError(message="The session is still answering another request.",
                             status=HTTPStatus.GATEWAY_TIMEOUT)
        try:
            with self.lock:
                if session.status != "ready":
                    raise PanelError(message=f"The session is {session.status}, not ready.",
                                     status=HTTPStatus.CONFLICT)
                session.status = "busy"
                session.request_counter += 1
                request_identifier = session.request_counter

            # Request written as one JSON line, the answer read back with the same identifier
            try:
                session.process.stdin.write((json.dumps(obj={**request, "request_identifier": request_identifier})
                                             + "\n").encode(encoding="utf-8"))
                session.process.stdin.flush()
                message = self.read_worker_message(session=session, timeout_seconds=REQUEST_TIMEOUT_SECONDS)
            except (OSError, ValueError, PanelError) as error:
                reason = error.message if isinstance(error, PanelError) else f"its pipes closed ({error})"
                session.error = {"message": reason, "traceback": ""}
                self.stop_session(session=session, reason="its worker ended or stopped answering", status="failed")
                raise PanelError(message=f"The inference session failed: {reason}",
                                 status=HTTPStatus.INTERNAL_SERVER_ERROR)
            if message["request_identifier"] != request_identifier:
                raise PanelError(message=f"The worker answered request {message['request_identifier']} instead of "
                                         f"{request_identifier}.", status=HTTPStatus.INTERNAL_SERVER_ERROR)
            if message["status"] != "ok":
                raise PanelError(message=message["message"], status=HTTPStatus.UNPROCESSABLE_ENTITY)
            return message["answer"]
        finally:
            with self.lock:
                if session.status == "busy":
                    session.status = "ready"
                session.last_used_time = time.time()
            session.request_lock.release()

    def stop_session(self, session: InferenceSession, reason: str, status: str) -> None:
        """
        Stops the worker of a session: its standard input closed so that it ends by itself and frees the GPU, then
        SIGTERM and SIGKILL if it does not, and deletes the images of the session, its log kept.

        Args:
            session (InferenceSession): The session.
            reason (str): Why it stops, shown on the page.
            status (str): 'stopped', or 'failed' for a worker that could not load or ended unexpectedly.
        """
        with self.lock:
            if session.status not in LIVE_STATES:
                return
            session.status = status
            session.stop_reason = reason
            session.ended_time = time.time()

        # Worker ended gently, then by signals
        process = session.process
        if process is not None and process.poll() is None:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=STOP_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=STOP_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=STOP_GRACE_SECONDS)
        shutil.rmtree(path=session.folder, ignore_errors=True)
        with open(session.log_path, "a") as log_file:
            log_file.write(f"Session {status}: {reason}.\n")

    def stop_all_sessions(self) -> None:
        """
        Stops every live session, when the panel ends, so that no worker keeps a model on the GPU.
        """
        for session in list(self.sessions.values()):
            if session.status in LIVE_STATES:
                self.stop_session(session=session, reason="the panel stopped", status="stopped")

    def monitor_forever(self) -> None:
        """
        Checks the live sessions every MONITOR_INTERVAL_SECONDS: a ready session without request for
        IDLE_TIMEOUT_SECONDS is stopped, and a session whose worker ended by itself is marked failed with the end of its
        log. Runs in a background thread of the panel.
        """
        while True:
            time.sleep(MONITOR_INTERVAL_SECONDS)
            for session in list(self.sessions.values()):
                try:
                    if session.status == "ready" and time.time() - session.last_used_time > IDLE_TIMEOUT_SECONDS:
                        self.stop_session(session=session, reason=f"no request for "
                                                                  f"{IDLE_TIMEOUT_SECONDS / 60:g} minutes",
                                          status="stopped")
                    elif session.status == "ready" and session.process.poll() is not None:
                        session.error = {"message": f"The worker ended (exit code {session.process.returncode}). End "
                                                    f"of its log:\n{self.read_log_tail(session=session)}",
                                         "traceback": ""}
                        self.stop_session(session=session, reason="its worker ended", status="failed")
                except Exception as error:
                    print(f"The inference session {session.session_identifier} cannot be checked:\n"
                          f"{''.join(traceback.format_exception(error))}", flush=True)

    def list_sessions(self) -> List[Dict[str, Any]]:
        """
        Lists the sessions for the page, the live ones first, the newest first.

        Returns:
            List[Dict[str, Any]]: The session descriptions.
        """
        with self.lock:
            sessions = list(self.sessions.values())
        sessions.sort(key=lambda session: (session.status not in LIVE_STATES, -session.started_time))
        return [session.describe() for session in sessions]


def get_inference_manager(context: PanelContext) -> InferenceSessionManager:
    """
    Gives the inference session manager of the panel, created with its monitor thread at the first request needing it.

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        InferenceSessionManager: The manager.
    """
    with context.lock:
        if "inference_sessions" not in context.managers:
            context.managers["inference_sessions"] = InferenceSessionManager(context=context)
        return context.managers["inference_sessions"]


def write_uploaded_images(uploads: List[Dict[str, Any]], upload_folder: Path) -> List[Dict[str, str]]:
    """
    Writes the images sent by the page (base64, with or without their 'data:' prefix) into the folder of the result,
    in the order of their names, so that the worker reads them like any image of the machine.

    Args:
        uploads (List[Dict[str, Any]]): The 'name' and base64 'data' of every image.
        upload_folder (Path): The folder of the uploads of the result.

    Returns:
        List[Dict[str, str]]: The 'path' and 'name' of every written image, in the order of the names.

    Raises:
        PanelError: If no image is sent or an image is not base64.
    """
    if not uploads:
        raise PanelError(message="No image was sent.")
    upload_folder.mkdir(parents=True, exist_ok=True)
    written_files = []
    for upload_index, upload in enumerate(sorted(uploads, key=lambda entry: str(entry["name"]))):
        data_text = str(upload["data"])
        if data_text.startswith("data:"):
            data_text = data_text.split(",", maxsplit=1)[1]
        try:
            image_bytes = base64.b64decode(s=data_text, validate=True)
        except binascii.Error as error:
            raise PanelError(message=f"The image {upload['name']} is not base64: {error}.") from error
        file_name = f"{upload_index:03d}_{UPLOAD_NAME_PATTERN.sub(repl='_', string=Path(str(upload['name'])).name)}"
        (upload_folder / file_name).write_bytes(image_bytes)
        written_files.append({"path": str(upload_folder / file_name), "name": str(upload["name"])})
    return written_files


def read_drawing_settings(body: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reads the drawing settings of a prediction or redraw request: the score threshold of the detection tasks and
    whether the class thresholds of the evaluation replace it.

    Args:
        body (Dict[str, Any]): The JSON body, with an optional 'drawing'.

    Returns:
        Dict[str, Any]: 'score_threshold' (float, or None to use the configured one) and 'use_class_thresholds'.

    Raises:
        PanelError: If the score threshold is outside [0, 1].
    """
    drawing = body.get("drawing") or {}
    score_threshold = drawing.get("score_threshold")
    if score_threshold is not None and not 0.0 <= float(score_threshold) <= 1.0:
        raise PanelError(message=f"The score threshold must be within [0, 1], got {score_threshold}.")
    return {"score_threshold": None if score_threshold is None else float(score_threshold),
            "use_class_thresholds": bool(drawing.get("use_class_thresholds", False))}


def fill_default_threshold(session: InferenceSession, drawing: Dict[str, Any]) -> Dict[str, Any]:
    """
    Gives the score threshold of a session's model to drawing settings without one, the configured score threshold
    of the run ('Detector.inference.score_threshold', 'KeypointHead.inference.object_score_threshold'), so that a
    first prediction draws what the deployed model returns.

    Args:
        session (InferenceSession): The ready session.
        drawing (Dict[str, Any]): The drawing settings (read_drawing_settings).

    Returns:
        Dict[str, Any]: The settings with their 'score_threshold' (0 for the tasks without one).
    """
    if drawing["score_threshold"] is not None:
        return drawing
    configured = session.model["score_threshold"]["configured"] if "score_threshold" in session.model else 0.0
    return {**drawing, "score_threshold": configured}


def route_list_sessions(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the inference sessions of the panel with their state, and the idle timeout.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'sessions', 'idle_timeout_seconds' and 'maximum_live_sessions'.
    """
    return {"sessions": get_inference_manager(context=request.context).list_sessions(),
            "idle_timeout_seconds": IDLE_TIMEOUT_SECONDS, "maximum_live_sessions": MAXIMUM_LIVE_SESSIONS}


def route_run_options(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers what the inference page offers for a run before a session starts: its task, its checkpoints, whether it
    keeps a moving average of its weights and whether its data record names a test split.

    Args:
        request (PanelRequest): The request, with the 'run' folder.

    Returns:
        Dict[str, Any]: 'run_folder', 'run_name', 'task', 'checkpoints' (iteration, path, megabytes, modified),
            'averaged_weights' and 'has_data_record'.
    """
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=request.context)
    configuration = yaml.safe_load((run_folder / RUN_CONFIGURATION_FILE_NAME).read_text())
    return {"run_folder": str(run_folder), "run_name": run_folder.name,
            "task": configuration["ExperimentConfiguration"]["task"],
            "checkpoints": list_checkpoints(run_folder=run_folder),
            "averaged_weights": bool(configuration["Optimization"]["exponential_moving_average"]["activated"]),
            "has_data_record": (run_folder / "data.json").is_file()}


def route_start_session(request: PanelRequest) -> Dict[str, Any]:
    """
    Starts an inference session on a run, checkpoint and weights (or answers the live one already holding them).

    Args:
        request (PanelRequest): The request, with 'run', optional 'iteration' (null for the last checkpoint) and
            'use_averaged_weights' in the body.

    Returns:
        Dict[str, Any]: The session description with 'reused'.
    """
    run_folder = check_run_folder(path_text=request.require_body(name="run"), context=request.context)
    iteration = request.body.get("iteration")
    return get_inference_manager(context=request.context).start_session(
        run_folder=run_folder, iteration=None if iteration in [None, ""] else int(iteration),
        use_averaged_weights=bool(request.body.get("use_averaged_weights", False)))


def route_stop_session(request: PanelRequest) -> Dict[str, Any]:
    """
    Stops an inference session from the page.

    Args:
        request (PanelRequest): The request, with the 'session' identifier in the body.

    Returns:
        Dict[str, Any]: The session description after its stop.
    """
    manager = get_inference_manager(context=request.context)
    session = manager.get_session(session_identifier=request.require_body(name="session"))
    manager.stop_session(session=session, reason="stopped from the page", status="stopped")
    return session.describe()


def route_predict(request: PanelRequest) -> Dict[str, Any]:
    """
    Runs the model of a session on images: those sent by the page (written into the folder of the result), those
    of a folder of the machine, or samples of the test split of the run, and answers the drawn predictions.

    Args:
        request (PanelRequest): The request, with 'session', 'source' ('kind' 'upload' with its 'files' (name and
            base64 data), 'folder' with its 'folder', 'maximum_count' and 'search_subfolders', or 'test_split' with
            its 'count' and 'seed') and optional 'drawing' in the body.

    Returns:
        Dict[str, Any]: The result of the worker: 'result_identifier', 'items' (drawn image, milliseconds and
            prediction of every image or sequence), 'mean_model_milliseconds' and, for the self-supervised task,
            'similarity'.

    Raises:
        PanelError: If the source is unknown, or its folder is outside the readable folders.
    """
    manager = get_inference_manager(context=request.context)
    session = manager.get_session(session_identifier=request.require_body(name="session"))
    if session.model is None:
        raise PanelError(message=f"The session is {session.status}, its model is not loaded.",
                         status=HTTPStatus.CONFLICT)
    source = request.require_body(name="source")
    with manager.lock:
        session.result_counter += 1
        result_identifier = f"result_{session.result_counter:04d}"
    result_folder = session.folder / "results" / result_identifier

    # Source of the images: the uploads written to the result folder, a readable folder, or the test split
    if source["kind"] == "upload":
        worker_source = {"kind": "files", "files": write_uploaded_images(uploads=source["files"],
                                                                         upload_folder=result_folder / "uploads")}
    elif source["kind"] == "folder":
        folder = check_readable_path(path=Path(str(source["folder"])).expanduser(), context=request.context)
        if not folder.is_dir():
            raise PanelError(message=f"No folder {folder}.", status=HTTPStatus.NOT_FOUND)
        worker_source = {"kind": "folder", "folder": str(folder), "maximum_count": int(source["maximum_count"]),
                         "search_subfolders": bool(source.get("search_subfolders", False))}
    elif source["kind"] == "test_split":
        worker_source = {"kind": "test_split", "count": int(source["count"]), "seed": int(source["seed"])}
    else:
        raise PanelError(message=f"Unknown source kind {source['kind']!r}, expected upload, folder or test_split.")
    drawing = fill_default_threshold(session=session, drawing=read_drawing_settings(body=request.body))
    return manager.send_request(session=session, request={
        "command": "predict", "result_identifier": result_identifier, "result_folder": str(result_folder),
        "source": worker_source, "drawing": drawing})


def route_redraw(request: PanelRequest) -> Dict[str, Any]:
    """
    Draws a result of a detection, instance segmentation or keypoint session again at another score threshold, or at
    the class thresholds of the evaluation, without running the model again.

    Args:
        request (PanelRequest): The request, with 'session', 'result' and 'drawing' in the body.

    Returns:
        Dict[str, Any]: The result with its new drawn images.
    """
    manager = get_inference_manager(context=request.context)
    session = manager.get_session(session_identifier=request.require_body(name="session"))
    drawing = fill_default_threshold(session=session, drawing=read_drawing_settings(body=request.body))
    return manager.send_request(session=session, request={
        "command": "redraw", "result_identifier": str(request.require_body(name="result")), "drawing": drawing})


ROUTES = {("GET", "/api/inference/sessions"): route_list_sessions,
          ("GET", "/api/inference/run_options"): route_run_options,
          ("POST", "/api/inference/start"): route_start_session,
          ("POST", "/api/inference/stop"): route_stop_session,
          ("POST", "/api/inference/predict"): route_predict,
          ("POST", "/api/inference/redraw"): route_redraw}
