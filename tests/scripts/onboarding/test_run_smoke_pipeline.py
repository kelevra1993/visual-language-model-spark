"""
Tests of the onboarding smoke run (scripts/onboarding/run_smoke_pipeline.py) that need no training: its output folder
taken under the EXPERIMENTS_ROOT of '.env' when none is given and refused without one, and the configuration it writes
from the tracked synthetic classification configuration, loaded as a training loads it with its folders in the output
folder and its short training.
"""

import json
import pytest

from pathlib import Path

from scripts.onboarding.run_smoke_pipeline import (DEFAULT_OUTPUT_SUBFOLDER, SMOKE_TRAINING_SETTINGS,
                                                   parse_smoke_arguments, write_smoke_configuration)
from vision_training.configuration_processing import environment_paths
from vision_training.configuration_processing.configuration_loader import prepare_experiment_configuration


def test_output_folder_defaults_to_the_experiments_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Without --output_folder the smoke run goes to EXPERIMENTS_ROOT/onboarding_smoke of '.env', a given folder is kept,
    and a repository without '.env' stops the script with its usage.
    """
    environment_file_path = tmp_path / ".env"
    environment_file_path.write_text(data=f"EXPERIMENTS_ROOT={tmp_path / 'runs'}\n", encoding="utf-8")
    monkeypatch.setattr(target=environment_paths, name="ENVIRONMENT_FILE_PATH", value=environment_file_path)

    assert parse_smoke_arguments(arguments=[]).output_folder == tmp_path / "runs" / DEFAULT_OUTPUT_SUBFOLDER
    parsed_arguments = parse_smoke_arguments(arguments=["--output_folder", str(tmp_path / "smoke"),
                                                        "--skip_tensorrt_check"])
    assert (parsed_arguments.output_folder, parsed_arguments.skip_tensorrt_check) == (tmp_path / "smoke", True)
    environment_file_path.unlink()
    with pytest.raises(expected_exception=SystemExit) as exit_information:
        parse_smoke_arguments(arguments=[])
    assert exit_information.value.code == 2


def test_smoke_configuration_loads_with_its_folders_and_short_training(tmp_path: Path) -> None:
    """
    The written configuration loads as a training loads it, its folders in the output folder (no placeholder left),
    its single checkpoint at the last of its few iterations, its images small and its tracking off.
    """
    dataset_folder = tmp_path / "dataset"
    dataset_folder.mkdir()
    (dataset_folder / "label_mapping.json").write_text(data=json.dumps(obj={"1": 0, "2": 1}), encoding="utf-8")
    configuration_path = tmp_path / "smoke_configuration.yaml"

    write_smoke_configuration(dataset_folder=dataset_folder, experiment_folder=tmp_path / "experiments",
                              configuration_path=configuration_path)
    experiment_configuration, model_configuration = prepare_experiment_configuration(
        configuration_path=configuration_path)

    assert "${" not in configuration_path.read_text(encoding="utf-8")
    assert experiment_configuration["experiment_folder"] == tmp_path / "experiments"
    assert experiment_configuration["test_data_folder"] == dataset_folder / "test"
    assert experiment_configuration["number_iterations"] == SMOKE_TRAINING_SETTINGS["number_iterations"]
    assert experiment_configuration["weight_saving_iterations"] == SMOKE_TRAINING_SETTINGS["number_iterations"]
    assert experiment_configuration["tracking"]["activated"] is False
    assert model_configuration["Data"]["image_settings"]["size"] == SMOKE_TRAINING_SETTINGS["image_size"]
