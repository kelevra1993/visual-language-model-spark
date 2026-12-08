"""
Tests of the hyperparameter sweeps of the control panel (vision_training/control_panel/configuration_sweeps.py): the
combinations of a grid or of paired values, the refusals, and the files written from a launch file of the repository,
each checked as a training would load it and given a run name suffix of its own when the swept settings give no run
name token.
"""

import pytest
import yaml

from pathlib import Path

from vision_training.control_panel.configuration_sweeps import (MAXIMUM_COMBINATIONS, build_combinations,
                                                                write_sweep_files)
from vision_training.control_panel.panel_server import PanelError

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


def test_write_sweep_files_gives_a_run_name_suffix_when_runs_would_collide(tmp_path: Path) -> None:
    """
    Learning rates give no run name token: the files of the sweep get the suffixes '<sweep>-01' and '<sweep>-02', so
    that both launches train runs of their own, and each holds its learning rate.

    Args:
        tmp_path (Path): Folder of the sweep files.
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
