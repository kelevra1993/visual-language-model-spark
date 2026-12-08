"""
Tests of the machine page of the control panel (vision_training/control_panel/machine_resources.py): the processes are
grouped with the loader workers they forked and their multiprocessing helpers, each group is named after what it runs
(a training and its launch file, a viewer, a container, a Python module, a program), the parts of a run folder are
gathered into the categories of the disk space table, and the memory route reads the processes of this machine.
"""

import os
import sys

from pathlib import Path
from typing import Optional, Tuple

from vision_training.control_panel.machine_resources import (categorize_run_parts, describe_group, find_group_root,
                                                             route_machine_memory)
from vision_training.control_panel.panel_server import PanelContext, PanelRequest

REPOSITORY_ROOT = Path(__file__).parents[2]

# Command of a training as launched from a terminal
TRAINING_COMMAND = ["/repository/.venv/bin/python", "-m", "vision_training.main",
                    "--configuration_path=/repository/configuration_small_model.yaml"]


def build_process(process_identifier: int, parent_identifier: int, command: list, name: str = "python") -> dict:
    """
    Builds the description of a process as read_process_status gives it.

    Args:
        process_identifier (int): The process.
        parent_identifier (int): Its parent.
        command (list): Its command line.
        name (str): Its program name.

    Returns:
        dict: The description.
    """
    return {"process_identifier": process_identifier, "name": name, "parent_identifier": parent_identifier,
            "user_identifier": 1000, "resident_bytes": 1024 ** 3, "threads": 4, "command": command}


def test_find_group_root_joins_forked_workers_and_helpers() -> None:
    """
    A forked loader worker (same command as its parent) and a spawned multiprocessing helper are counted with the
    training; a program the training started with another command is a group of its own, and so is the shell above.
    """
    spawned_command = ["/repository/.venv/bin/python", "-c", "from multiprocessing.spawn import spawn_main"]
    processes = {1: build_process(process_identifier=1, parent_identifier=0, command=["bash"], name="bash"),
                 10: build_process(process_identifier=10, parent_identifier=1, command=TRAINING_COMMAND),
                 11: build_process(process_identifier=11, parent_identifier=10, command=TRAINING_COMMAND),
                 12: build_process(process_identifier=12, parent_identifier=10, command=spawned_command),
                 13: build_process(process_identifier=13, parent_identifier=10, command=["nvidia-smi"])}
    roots = {identifier: find_group_root(process=process, processes=processes)
             for identifier, process in processes.items()}
    assert roots == {1: 1, 10: 10, 11: 10, 12: 10, 13: 13}


def describe(command: list, container: Optional[str] = None, name: str = "python") -> Tuple[str, str]:
    """
    Names a group whose top process runs a command, with the container 'abc123def456' named 'triton'.

    Args:
        command (list): The command of the top process.
        container (Optional[str]): The container of the process, None outside a container.
        name (str): The program name of the process.

    Returns:
        Tuple[str, str]: The kind and label of describe_group.
    """
    return describe_group(root=build_process(process_identifier=99999999, parent_identifier=1, command=command,
                                             name=name),
                          container_identifier=container, container_names={"abc123def456": "triton"}, job_titles={})


def test_describe_group_names_trainings_viewers_containers_modules_and_programs() -> None:
    """
    A training is named after its launch file, a viewer after its program, a process in a container after the name
    of the container, a Python module after the module, any other process after its program.
    """
    assert describe(command=TRAINING_COMMAND) == ("training", "Training configuration_small_model.yaml")
    assert describe(command=["/repository/.venv/bin/tensorboard", "--logdir", "/runs"]) == ("viewer", "TensorBoard")
    assert describe(command=["tritonserver", "--model-repository=/models"], container="abc123def456",
                    name="tritonserver") == ("container", "Container triton")
    assert describe(command=["/usr/bin/python3", "-m", "http.server"]) == ("python", "http.server")
    assert describe(command=["/usr/bin/gnome-shell"], name="gnome-shell") == ("program", "gnome-shell")


def test_describe_group_names_the_panel_and_its_jobs() -> None:
    """
    The process of the panel is named as the panel, and a running job of the panel by its title.
    """
    panel_root = build_process(process_identifier=os.getpid(), parent_identifier=1, command=[sys.executable, "-m",
                                                                                            "pytest"])
    assert describe_group(root=panel_root, container_identifier=None, container_names={},
                          job_titles={})[0] == "panel"
    job_root = build_process(process_identifier=4242, parent_identifier=1, command=[sys.executable, "-m",
                                                                                  "scripts.evaluation.tool"])
    assert describe_group(root=job_root, container_identifier=None, container_names={},
                          job_titles={4242: "Evaluate run"}) == ("job", "Evaluate run")


def test_categorize_run_parts() -> None:
    """
    Checkpoints, TensorBoard events, the evaluations of the training and of evaluate_checkpoint.py, the exports and
    their parity checks, and the other files fall into their categories.
    """
    parts = {"Weights": 100.0, "Tensorboard": 10.0, "Evaluation": 5.0, "Checkpoint_Evaluation_split_a": 3.0,
             "Exports": 7.0, "Export_Parity": 1.0, "(run folder files)": 2.0, "Input_Samples": 4.0}
    assert categorize_run_parts(parts=parts) == {"Checkpoints": 100.0, "TensorBoard": 10.0, "Evaluations": 8.0,
                                                 "Exports": 8.0, "Other": 6.0}


def test_route_machine_memory_reads_this_machine(tmp_path: Path) -> None:
    """
    The memory route answers the memory of the machine and its groups of processes, the largest first, each with at
    least one process, with the margin of the training queue.

    Args:
        tmp_path (Path): The state folder of the panel.
    """
    context = PanelContext(repository_root=REPOSITORY_ROOT, python_executable=Path(sys.executable),
                           experiments_roots=[], readable_roots=[tmp_path], state_folder=tmp_path, host="127.0.0.1",
                           port=0)
    answer = route_machine_memory(request=PanelRequest(path="/api/machine/memory", query={}, body={},
                                                       context=context))
    assert 0 < answer["memory"]["available_gigabytes"] <= answer["memory"]["total_gigabytes"]
    resident_values = [group["resident_gigabytes"] for group in answer["groups"]]
    assert resident_values == sorted(resident_values, reverse=True)
    assert answer["groups"] and all(group["process_count"] >= 1 for group in answer["groups"])
    assert answer["margin_gigabytes"] == 25.0
