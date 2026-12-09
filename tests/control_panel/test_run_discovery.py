"""
Tests of the runs of the control panel (vision_training/control_panel/run_discovery.py and run_details.py) on a
temporary experiments folder: the run folders are found below their groups without searching inside a run, each is
summarized with its task, iterations and headline test metric read from its evaluation summary, and the speed and time
left of a run are measured from its training loss with the evaluation pauses left out, a training process is matched
to the run it writes, and the settings of the runs are listed for the setting columns of the runs table.
"""

import csv
import os
import sys
import time

import pytest
import yaml

from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from vision_training.control_panel.panel_server import PanelContext, PanelRequest
from vision_training.control_panel.run_details import SPEED_CURVE, find_training_run, measure_training_progress
from vision_training.control_panel.run_discovery import (RUN_CONFIGURATION_FILE_NAME, RUNS_LIST_CACHE, find_run_folders,
                                                         route_runs_settings, summarize_run)
from vision_training.evaluation.evaluation_curves import EVALUATION_SUMMARY_FILE_NAME, ITERATION_COLUMN

# Iterations configured for the run, logged every LOG_INTERVAL iterations taking SECONDS_PER_LOG seconds, with one
# evaluation pause of PAUSE_SECONDS after iteration PAUSE_AFTER
NUMBER_ITERATIONS = 1000
LOG_INTERVAL = 100
SECONDS_PER_LOG = 10.0
PAUSE_SECONDS = 300.0
PAUSE_AFTER = 500
LAST_ITERATION = 900


def write_run_folder(run_folder: Path) -> None:
    """
    Writes a classification run folder: its configuration, its training loss logged up to LAST_ITERATION with one
    evaluation pause, and an evaluation summary with two evaluations.

    Args:
        run_folder (Path): The run folder.
    """
    run_folder.mkdir(parents=True)
    (run_folder / RUN_CONFIGURATION_FILE_NAME).write_text(yaml.safe_dump(data={"ExperimentConfiguration": {
        "task": "classification", "number_iterations": NUMBER_ITERATIONS}}))

    # Training loss with its wall times, the evaluation pause added after PAUSE_AFTER
    writer = SummaryWriter(log_dir=str(run_folder / "Tensorboard" / "Train"))
    wall_time = time.time() - 3600.0
    for iteration in range(0, LAST_ITERATION + 1, LOG_INTERVAL):
        writer.add_scalar(tag=SPEED_CURVE, scalar_value=1.0 / (iteration + 1), global_step=iteration,
                          walltime=wall_time)
        wall_time += SECONDS_PER_LOG + (PAUSE_SECONDS if iteration == PAUSE_AFTER else 0.0)
    writer.close()

    # Evaluation summary of two evaluations, the best one first
    (run_folder / "Evaluation").mkdir()
    with open(run_folder / "Evaluation" / EVALUATION_SUMMARY_FILE_NAME, "w", newline="") as summary_file:
        summary_writer = csv.writer(summary_file)
        summary_writer.writerows([[ITERATION_COLUMN, "Accuracy"], [500, 0.8], [900, 0.75]])


def test_find_run_folders_skips_the_contents_of_runs(tmp_path: Path) -> None:
    """
    Runs grouped in subfolders are found, a run folder inside a run (an evaluation copy) and the skipped folders are
    not searched.

    Args:
        tmp_path (Path): The experiments folder.
    """
    write_run_folder(run_folder=tmp_path / "group" / "CLS_first")
    write_run_folder(run_folder=tmp_path / "CLS_second")
    write_run_folder(run_folder=tmp_path / "CLS_second" / "Evaluation" / "CLS_inner")
    write_run_folder(run_folder=tmp_path / "mlruns" / "CLS_tracking")
    assert find_run_folders(experiments_root=tmp_path) == [tmp_path / "CLS_second", tmp_path / "group" / "CLS_first"]


def test_summarize_run_reads_task_iterations_and_headline(tmp_path: Path) -> None:
    """
    The summary of a run gives its group, task, configured iterations and its headline accuracy at its last and best
    evaluations.

    Args:
        tmp_path (Path): The experiments folder.
    """
    run_folder = tmp_path / "group" / "CLS_first"
    write_run_folder(run_folder=run_folder)
    summary = summarize_run(run_folder=run_folder, experiments_root=tmp_path)
    assert (summary["group"], summary["task"], summary["task_code"]) == ("group", "classification", "CLS")
    assert summary["number_iterations"] == NUMBER_ITERATIONS and summary["checkpoint_count"] == 0
    assert summary["headline"] == {"metric": "Accuracy", "last_value": 0.75, "last_iteration": 900,
                                   "best_value": 0.8, "best_iteration": 500, "evaluation_count": 2}


def test_measure_training_progress_leaves_out_the_evaluation_pause(tmp_path: Path) -> None:
    """
    The speed is that of the training steps (LOG_INTERVAL iterations per SECONDS_PER_LOG seconds), the evaluation
    pause left out, and the time left is the remaining iterations at that speed.

    Args:
        tmp_path (Path): The experiments folder.
    """
    run_folder = tmp_path / "CLS_run"
    write_run_folder(run_folder=run_folder)
    progress = measure_training_progress(run_folder=run_folder, number_iterations=float(NUMBER_ITERATIONS))
    speed = LOG_INTERVAL / SECONDS_PER_LOG
    assert progress["last_iteration"] == LAST_ITERATION
    assert progress["iterations_per_second"] == pytest.approx(speed)
    assert progress["seconds_left"] == pytest.approx((NUMBER_ITERATIONS - LAST_ITERATION) / speed)
    assert progress["fraction_done"] == pytest.approx(LAST_ITERATION / NUMBER_ITERATIONS)


def test_find_training_run_matches_the_launch_file_then_the_start_time(tmp_path: Path) -> None:
    """
    A training process is given the run whose saved configuration is its launch file, another run active at the same
    time left aside; once the launch file is edited, the run whose configuration was saved just after its start.

    Args:
        tmp_path (Path): The experiments folder.
    """
    first_run, second_run = tmp_path / "CLS_first", tmp_path / "CLS_second"
    write_run_folder(run_folder=first_run)
    write_run_folder(run_folder=second_run)
    (first_run / RUN_CONFIGURATION_FILE_NAME).write_text("ExperimentConfiguration:\n  task: classification\n")
    launch_path = tmp_path / "launch.yaml"
    launch_path.write_text((second_run / RUN_CONFIGURATION_FILE_NAME).read_text())
    active_runs = [summarize_run(run_folder=run_folder, experiments_root=tmp_path) for run_folder in
                   [first_run, second_run]]
    training = {"configuration_path": str(launch_path), "started": time.time() - 3600.0}
    assert find_training_run(training=training, active_runs=active_runs,
                             matched_folders=[])["run_folder"] == str(second_run)

    # Launch file edited since the start: the configuration saved within the start window, the other one too old
    launch_path.write_text("edited")
    training["started"] = time.time() - 30.0
    os.utime(path=first_run / RUN_CONFIGURATION_FILE_NAME, times=(time.time() - 7200.0, time.time() - 7200.0))
    assert find_training_run(training=training, active_runs=active_runs,
                             matched_folders=[])["run_folder"] == str(second_run)
    assert find_training_run(training=training, active_runs=active_runs, matched_folders=[str(second_run)]) is None


def test_runs_settings_list_the_keys_and_give_the_chosen_values(tmp_path: Path) -> None:
    """
    The settings of the runs table list every key of the saved configurations, the one differing between two runs
    first, and give the values of the chosen keys for every run.

    Args:
        tmp_path (Path): The experiments folder and the state folder of the panel.
    """
    first_run, second_run = tmp_path / "CLS_first", tmp_path / "CLS_second"
    write_run_folder(run_folder=first_run)
    write_run_folder(run_folder=second_run)
    (second_run / RUN_CONFIGURATION_FILE_NAME).write_text(yaml.safe_dump(data={"ExperimentConfiguration": {
        "task": "classification", "number_iterations": 2 * NUMBER_ITERATIONS}}))
    context = PanelContext(repository_root=tmp_path, python_executable=Path(sys.executable),
                           experiments_roots=[tmp_path], readable_roots=[tmp_path], state_folder=tmp_path / "state",
                           host="127.0.0.1", port=0)
    (tmp_path / "state").mkdir()
    RUNS_LIST_CACHE["time"] = 0.0
    answer = route_runs_settings(request=PanelRequest(path="/api/runs/settings", body={}, context=context,
                                                      query={"keys": "ExperimentConfiguration.number_iterations"}))
    assert answer["keys"] == [{"key": "ExperimentConfiguration.number_iterations", "runs": 2, "varying": True},
                              {"key": "ExperimentConfiguration.task", "runs": 2, "varying": False}]
    assert answer["values"] == {str(first_run): {"ExperimentConfiguration.number_iterations": NUMBER_ITERATIONS},
                                str(second_run): {"ExperimentConfiguration.number_iterations": 2 * NUMBER_ITERATIONS}}
