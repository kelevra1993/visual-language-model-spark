"""
Tests of the hyperparameter sweeps of the control panel (vision_training/control_panel/configuration_sweeps.py): the
combinations of a grid or of paired values, the refusals, and the files written from a launch file of the repository,
each checked as a training would load it and given a run name suffix of its own when the swept settings give no run
name token, and the results of a sweep read from the runs of its launches.
"""

import json
import sys

import pytest
import yaml

from pathlib import Path

from vision_training.control_panel.configuration_sweeps import (MAXIMUM_COMBINATIONS, SWEEP_RECORD_NAME,
                                                                build_combinations, route_sweep_results,
                                                                write_sweep_files)
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest
from vision_training.control_panel.run_discovery import RUN_CONFIGURATION_FILE_NAME
from vision_training.evaluation.evaluation_curves import EVALUATION_SUMMARY_FILE_NAME, ITERATION_COLUMN

CLASSIFICATION_CONFIGURATION_PATH = (Path(__file__).parents[2] / "vision_training" / "configurations" /
                                     "classification" / "configuration_synthetic_shapes.yaml")


def test_build_combinations_grid_and_paired() -> None:
    """
    A grid gives every combination, the last setting changing fastest; paired values give one launch per position.
    """
    settings = {"A.x": ["1", "2"], "A.y": ["3", "4"]}
    assert build_combinations(settings=settings, mode="grid") == [
        {"A.x": "1", "A.y": "3"}, {"A.x": "1", "A.y": "4"}, {"A.x": "2", "A.y": "3"}, {"A.x": "2", "A.y": "4"}]
    assert build_combinations(settings=settings, mode="paired") == [{"A.x": "1", "A.y": "3"}, {"A.x": "2", "A.y": "4"}]


@pytest.mark.parametrize(argnames="settings, mode", argvalues=[
    ({}, "grid"), ({"A.x": []}, "grid"), ({"A.x": ["1", "2"], "A.y": ["3"]}, "paired"), ({"A.x": ["1"]}, "random"),
    ({"A.x": [str(value) for value in range(MAXIMUM_COMBINATIONS + 1)]}, "grid")])
def test_build_combinations_refusals(settings: dict, mode: str) -> None:
    """
    No setting, a setting without value, paired settings of different lengths, an unknown mode and a sweep of more
    than MAXIMUM_COMBINATIONS launches are refused.

    Args:
        settings (dict): The swept settings.
        mode (str): The mode.
    """
    with pytest.raises(PanelError):
        build_combinations(settings=settings, mode=mode)


def test_write_sweep_files_gives_a_run_name_suffix_when_runs_would_collide(tmp_path: Path,
                                                                           synthetic_data_root: Path) -> None:
    """
    Learning rates give no run name token: the files of the sweep get the suffixes '<sweep>-01' and '<sweep>-02', so
    that both launches train runs of their own, and each holds its learning rate.

    Args:
        tmp_path (Path): Folder of the sweep files.
        synthetic_data_root (Path): The label mapping files of the synthetic datasets, read by the
            synthetic configurations.
    """
    combinations = build_combinations(settings={"ExperimentConfiguration.learning_rate": ["1e-3", "3e-4"]},
                                      mode="grid")
    launches = write_sweep_files(base_text=CLASSIFICATION_CONFIGURATION_PATH.read_text(), combinations=combinations,
                                 output_folder=tmp_path / "sweep", sweep_name="test-sweep")
    assert [launch["launch"]["valid"] for launch in launches] == [True, True]
    assert len({launch["launch"]["run_folder"] for launch in launches}) == 2
    for launch_number, launch in enumerate(launches, start=1):
        configuration = yaml.safe_load(Path(launch["path"]).read_text())["ExperimentConfiguration"]
        assert configuration["run_name_suffix"] == f"test-sweep-{launch_number:02d}"
        assert configuration["learning_rate"] == pytest.approx(float(launch["values"][
            "ExperimentConfiguration.learning_rate"]))
        assert launch["launch"]["run_name"].endswith(f"test-sweep-{launch_number:02d}")
    assert sorted(path.name for path in (tmp_path / "sweep").iterdir()) == ["test-sweep_01.yaml", "test-sweep_02.yaml"]


def test_sweep_results_give_the_score_of_every_started_run(tmp_path: Path) -> None:
    """
    The results of a sweep give the run of a started launch with its best test score, read from its evaluation
    summary, and no summary for a launch whose run never started; a folder holding no sweep is refused.

    Args:
        tmp_path (Path): The repository root of the panel, holding the sweep, and the experiments folder.
    """
    started_run, waiting_run = tmp_path / "runs" / "CLS_started", tmp_path / "runs" / "CLS_waiting"
    (started_run / "Evaluation").mkdir(parents=True)
    (started_run / RUN_CONFIGURATION_FILE_NAME).write_text(yaml.safe_dump(data={"ExperimentConfiguration": {
        "task": "classification", "number_iterations": 100}}))
    (started_run / "Evaluation" / EVALUATION_SUMMARY_FILE_NAME).write_text(
        f"{ITERATION_COLUMN},Accuracy\n50,0.6\n100,0.7\n")
    sweep_folder = tmp_path / "vision_training" / "configurations" / "sweeps" / "rates"
    sweep_folder.mkdir(parents=True)
    (sweep_folder / SWEEP_RECORD_NAME).write_text(json.dumps({
        "created": "2026-12-09T10:00:00", "base_path": "base.yaml", "sweep_name": "rates", "mode": "grid",
        "launches": [{"path": "a.yaml", "values": {"ExperimentConfiguration.learning_rate": "0.001"},
                      "run_folder": str(started_run)},
                     {"path": "b.yaml", "values": {"ExperimentConfiguration.learning_rate": "0.01"},
                      "run_folder": str(waiting_run)}]}))
    context = PanelContext(repository_root=tmp_path, python_executable=Path(sys.executable),
                           experiments_roots=[tmp_path / "runs"], readable_roots=[tmp_path],
                           state_folder=tmp_path / "state", host="127.0.0.1", port=0)
    answer = route_sweep_results(request=PanelRequest(path="/api/sweeps/results", query={"folder": str(sweep_folder)},
                                                      body={}, context=context))
    started, waiting = answer["results"]
    assert started["summary"]["headline"]["best_value"] == pytest.approx(0.7)
    assert started["values"] == {"ExperimentConfiguration.learning_rate": "0.001"} and waiting["summary"] is None
    with pytest.raises(PanelError, match="No sweep"):
        route_sweep_results(request=PanelRequest(path="/api/sweeps/results", query={"folder": str(tmp_path)}, body={},
                                                 context=context))
