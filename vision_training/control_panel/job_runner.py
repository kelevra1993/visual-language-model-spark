"""
Runner of one job of the control panel (job_manager.py): started detached by the panel, it runs the command of the job
folder with the console written to 'console.log', records the process identifier of the command ('process.json') and,
once the command ends, its return code ('exit.json'), so that the panel knows how every job ended even when the panel
itself was stopped or restarted meanwhile. A keyboard interrupt sent to the process group (the stop of the panel sends
it to the command alone, as 'kill -INT' would) leaves the runner waiting for the command to save and exit.
"""

import argparse
import functools
import json
import os
import signal
import subprocess
import sys

from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import List, Optional

# Files of a job folder: the job description written by the panel, the console, the process identifiers, the end
JOB_FILE_NAME = "job.json"
CONSOLE_FILE_NAME = "console.log"
PROCESS_FILE_NAME = "process.json"
EXIT_FILE_NAME = "exit.json"


def ignore_interrupt(signal_number: int, frame: Optional[FrameType]) -> None:
    """
    Handles a keyboard interrupt reaching the runner (sent to the whole process group) by doing nothing, so that the
    runner keeps waiting for the command, which receives the interrupt too and saves before exiting. A handler function
    rather than SIG_IGN, since an ignored signal would stay ignored in the command started afterwards.

    Args:
        signal_number (int): The signal received.
        frame (Optional[FrameType]): The frame interrupted.
    """


def terminate_command(process: subprocess.Popen, signal_number: int, frame: Optional[FrameType]) -> None:
    """
    Passes a termination asked of the runner (the forced stop of the panel) on to the command it runs.

    Args:
        process (subprocess.Popen): The command.
        signal_number (int): The signal received.
        frame (Optional[FrameType]): The frame interrupted.
    """
    process.terminate()


def write_json_file(path: Path, content: dict) -> None:
    """
    Writes a small record of the job atomically (a temporary file renamed), so that the panel never reads half a file.

    Args:
        path (Path): The record file.
        content (dict): Its content.
    """
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(obj=content, indent=2))
    os.replace(temporary_path, path)


def run_job(job_folder: Path) -> int:
    """
    Runs the command of a job folder until it ends, its console appended to 'console.log', the identifiers of the runner
    and of the command written to 'process.json' as soon as it starts and its return code to 'exit.json' at its end.

    Args:
        job_folder (Path): The job folder written by the panel, holding 'job.json'.

    Returns:
        int: The return code of the command.
    """
    job = json.loads((job_folder / JOB_FILE_NAME).read_text())
    command: List[str] = job["command"]
    environment = {**os.environ, **job["environment"], "PYTHONUNBUFFERED": "1"}

    # The interrupts sent to the process group are left to the command, the runner waiting for its end
    signal.signal(signal.SIGINT, ignore_interrupt)
    with open(job_folder / CONSOLE_FILE_NAME, "ab") as console_file:
        console_file.write(f"$ {' '.join(command)}\n".encode())
        console_file.flush()
        process = subprocess.Popen(args=command, cwd=job["working_folder"], env=environment, stdout=console_file,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        write_json_file(path=job_folder / PROCESS_FILE_NAME,
                        content={"runner_process_identifier": os.getpid(), "command_process_identifier": process.pid,
                                 "started": datetime.now().isoformat(timespec="seconds")})

        # A termination asked of the runner is passed on to the command
        signal.signal(signal.SIGTERM, functools.partial(terminate_command, process))
        return_code = process.wait()
    write_json_file(path=job_folder / EXIT_FILE_NAME,
                    content={"return_code": return_code, "ended": datetime.now().isoformat(timespec="seconds")})
    return return_code


if __name__ == "__main__":
    # The job folder given by the panel, the return code of the command being that of the runner
    parser = argparse.ArgumentParser(description="Runs one job of the control panel (started by the panel).")
    parser.add_argument("--job_folder", type=Path, required=True, help="Job folder holding job.json (required).")
    sys.exit(run_job(job_folder=parser.parse_args().job_folder))
