"""
Tests of the jobs of the control panel (vision_training/control_panel/job_manager.py and job_runner.py): a command is
started detached with its console written to its job folder, followed to its end, stopped by an interrupt (the way a
training saves its checkpoint before exiting) or by force, removed once ended, and the training queue is reordered
without launching anything while it is paused.
"""

import sys
import time

import pytest

from pathlib import Path

from vision_training.control_panel.job_manager import JobManager
from vision_training.control_panel.panel_server import PanelContext, PanelError

REPOSITORY_ROOT = Path(__file__).parents[2]

# Command waiting for an interrupt, which it reports before ending normally, as a training saving its checkpoint does;
# its messages are joined at run time so that the command line echoed at the top of the console does not hold them
INTERRUPTIBLE_COMMAND = ("import time\nprint('command ' + 'started', flush=True)\ntry:\n    time.sleep(60)\n"
                         "except KeyboardInterrupt:\n    print('interrupt ' + 'handled', flush=True)\n")


@pytest.fixture
def job_manager(tmp_path: Path) -> JobManager:
    """
    Gives a job manager whose state folder is a temporary folder, its queue paused before its thread first checks it,
    so that no test can launch a training.

    Args:
        tmp_path (Path): The state folder.

    Returns:
        JobManager: The job manager.
    """
    context = PanelContext(repository_root=REPOSITORY_ROOT, python_executable=Path(sys.executable),
                           experiments_roots=[], readable_roots=[tmp_path], state_folder=tmp_path, host="127.0.0.1",
                           port=0)
    manager = JobManager(context=context)
    manager.write_settings(settings={"queue_paused": True})
    return manager


def wait_for_status(manager: JobManager, job_identifier: str, statuses: list, timeout_seconds: float = 30.0) -> dict:
    """
    Waits until a job reaches one of some statuses.

    Args:
        manager (JobManager): The job manager.
        job_identifier (str): The job.
        statuses (list): The statuses waited for.
        timeout_seconds (float): The longest wait.

    Returns:
        dict: The job description.
    """
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        job = manager.describe_job(job_folder=manager.get_job_folder(job_identifier=job_identifier))
        if job["status"] in statuses:
            return job
        time.sleep(0.2)
    raise AssertionError(f"The job {job_identifier} did not reach {statuses}, last status {job['status']}.")


def test_job_runs_to_its_end_with_its_console(job_manager: JobManager) -> None:
    """
    A job that ends with return code 0 is finished, its console holds the command and its output, and it can be
    removed once ended.

    Args:
        job_manager (JobManager): The job manager.
    """
    job = job_manager.launch_job(kind="tool", title="hello", command=[sys.executable, "-c", "print('hello panel')"],
                                 related={})
    job = wait_for_status(manager=job_manager, job_identifier=job["job_identifier"], statuses=["finished", "failed"])
    assert job["status"] == "finished" and job["return_code"] == 0
    console = job_manager.read_console(job_identifier=job["job_identifier"], offset=0)
    assert "hello panel" in console["text"] and console["next_offset"] == console["size"]
    assert [listed["job_identifier"] for listed in job_manager.list_jobs(kind="tool")] == [job["job_identifier"]]
    job_manager.remove_job(job_identifier=job["job_identifier"])
    assert job_manager.list_jobs() == []


def test_failing_job_is_failed(job_manager: JobManager) -> None:
    """
    A job whose command ends with another return code is failed, with that code.

    Args:
        job_manager (JobManager): The job manager.
    """
    job = job_manager.launch_job(kind="tool", title="fail", command=[sys.executable, "-c", "raise SystemExit(3)"],
                                 related={})
    job = wait_for_status(manager=job_manager, job_identifier=job["job_identifier"], statuses=["finished", "failed"])
    assert job["status"] == "failed" and job["return_code"] == 3


@pytest.mark.parametrize(argnames="force", argvalues=[False, True])
def test_stop_interrupts_or_terminates_the_command(job_manager: JobManager, force: bool) -> None:
    """
    A stop sends an interrupt to the command, which ends on its own (its console showing it handled the interrupt);
    a forced stop terminates the runner, which passes the termination on. Both jobs are then stopped, and a running
    job cannot be removed.

    Args:
        job_manager (JobManager): The job manager.
        force (bool): Terminate instead of interrupting.
    """
    job = job_manager.launch_job(kind="tool", title="wait", command=[sys.executable, "-c", INTERRUPTIBLE_COMMAND],
                                 related={})
    deadline = time.time() + 30.0
    while "command started" not in job_manager.read_console(job_identifier=job["job_identifier"], offset=0)["text"]:
        assert time.time() < deadline, "The command never started."
        time.sleep(0.2)
    with pytest.raises(PanelError):
        job_manager.remove_job(job_identifier=job["job_identifier"])
    job_manager.stop_job(job_identifier=job["job_identifier"], force=force)
    job = wait_for_status(manager=job_manager, job_identifier=job["job_identifier"], statuses=["stopped"])
    console = job_manager.read_console(job_identifier=job["job_identifier"], offset=0)["text"]
    assert ("interrupt handled" in console) is not force
    with pytest.raises(PanelError):
        job_manager.stop_job(job_identifier=job["job_identifier"], force=False)


def test_queue_is_reordered_and_settings_are_checked(job_manager: JobManager, tmp_path: Path) -> None:
    """
    Queued trainings move up and down and are removed, unknown queue actions and settings of the wrong type are
    refused, and a paused queue says why it does not launch.

    Args:
        job_manager (JobManager): The job manager, its queue paused.
        tmp_path (Path): Folder of the queued files, never launched.
    """
    first = job_manager.add_to_queue(configuration_path=tmp_path / "first.yaml", title="first", related={})
    second = job_manager.add_to_queue(configuration_path=tmp_path / "second.yaml", title="second", related={})
    queue = job_manager.change_queue(queue_identifier=second["queue_identifier"], action="up")
    assert [entry["title"] for entry in queue] == ["second", "first"]
    queue = job_manager.change_queue(queue_identifier=first["queue_identifier"], action="remove")
    assert [entry["title"] for entry in queue] == ["second"]
    with pytest.raises(PanelError):
        job_manager.change_queue(queue_identifier=second["queue_identifier"], action="sideways")
    with pytest.raises(PanelError):
        job_manager.write_settings(settings={"maximum_parallel_trainings": "two"})
    with pytest.raises(PanelError):
        job_manager.write_settings(settings={"unknown_setting": 1})
    state = job_manager.describe_queue_state()
    assert state["can_launch"] is False and state["reason"] == "The queue is paused."
