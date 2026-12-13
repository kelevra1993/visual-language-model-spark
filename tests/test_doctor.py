"""
Tests of the preflight check of a machine (vision_training/doctor.py): the rows of the '.env' file (missing, malformed,
a variable unset or relative, both roots set with their free space), the synthetic datasets found under DATA_ROOT or
given with the command generating them, the pretrained models up to date, outdated or not downloaded, and the exit code
of the command, 1 when a row fails.
"""

import json
import pytest

from pathlib import Path
from typing import Dict, List

from vision_training import doctor
from vision_training.configuration_processing import environment_paths
from vision_training.data.synthetic.create_synthetic_dataset import TASK_DEFAULT_SUBFOLDERS
from vision_training.doctor import (FAILURE_STATUS, PASS_STATUS, WARNING_STATUS, build_row, check_environment_file,
                                    check_pretrained_models, check_synthetic_datasets, main)
from vision_training.models.pretrained_models import PUBLICATION_RECORD_NAME


def find_row(rows: List[Dict[str, str]], check: str) -> Dict[str, str]:
    """
    Finds the row of one check in the rows of the doctor.

    Args:
        rows (List[Dict[str, str]]): The rows.
        check (str): The name of the check.

    Returns:
        Dict[str, str]: The row.
    """
    return next(row for row in rows if row["check"] == check)


def test_environment_file_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A missing '.env' fails with the command copying its template, a malformed one fails with its problems, an unset
    or relative variable fails, and two absolute roots pass with their free space, a data root not created yet only
    warning.
    """
    monkeypatch.setattr(target=environment_paths, name="ENVIRONMENT_FILE_PATH", value=tmp_path / ".env")
    missing_rows = check_environment_file(environment=None, environment_problems=[])
    assert missing_rows[0]["status"] == FAILURE_STATUS and "run 'cp .env.example .env'" in missing_rows[0]["detail"]
    malformed_rows = check_environment_file(environment=None, environment_problems=[".env line 1: expected NAME=value"])
    assert malformed_rows[0]["status"] == FAILURE_STATUS and "line 1" in malformed_rows[0]["detail"]

    # An unset experiments root and a relative data root
    rows = check_environment_file(environment={"DATA_ROOT": "data"}, environment_problems=[])
    assert find_row(rows=rows, check="DATA_ROOT")["status"] == FAILURE_STATUS
    assert find_row(rows=rows, check="EXPERIMENTS_ROOT")["status"] == FAILURE_STATUS

    # Two absolute roots, the data root not created yet
    (tmp_path / "experiments").mkdir()
    rows = check_environment_file(environment={"DATA_ROOT": str(tmp_path / "data"),
                                               "EXPERIMENTS_ROOT": str(tmp_path / "experiments")},
                                  environment_problems=[])
    assert find_row(rows=rows, check=".env")["status"] == PASS_STATUS
    assert find_row(rows=rows, check="DATA_ROOT")["status"] == WARNING_STATUS
    assert find_row(rows=rows, check="EXPERIMENTS_ROOT")["status"] == PASS_STATUS
    assert "gigabytes" in find_row(rows=rows, check="Free space of EXPERIMENTS_ROOT")["detail"]


def test_synthetic_dataset_rows(tmp_path: Path) -> None:
    """
    A synthetic dataset holding its label mapping and training labels passes, every other one warns with the command
    generating it, and no row is given without a data root.
    """
    dataset_folder = tmp_path / TASK_DEFAULT_SUBFOLDERS["keypoint_detection"]
    (dataset_folder / "train").mkdir(parents=True)
    (dataset_folder / "label_mapping.json").write_text(data="{}")
    (dataset_folder / "train" / "labels.json").write_text(data="{}")

    rows = check_synthetic_datasets(environment={"DATA_ROOT": str(tmp_path)})

    assert len(rows) == len(TASK_DEFAULT_SUBFOLDERS)
    assert find_row(rows=rows, check="keypoint_detection")["status"] == PASS_STATUS
    classification_row = find_row(rows=rows, check="classification")
    assert classification_row["status"] == WARNING_STATUS
    assert "create_synthetic_dataset --task=classification --quick" in classification_row["detail"]
    assert check_synthetic_datasets(environment=None) == []


def test_pretrained_model_rows(tmp_path: Path) -> None:
    """
    A published model not downloaded passes, its first training downloading it, while a downloaded copy whose record
    is another version warns with the download command.
    """
    entry = {"task": "classification", "run_name": "run", "source_experiment_folder": "${EXPERIMENTS_ROOT}/run",
             "iteration": 10, "weights": "averaged", "published": "2026-12-13", "files": {}}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(data=json.dumps(obj={"drive_folder": None, "drive_folder_url": None,
                                                  "models": {"absent-model": entry, "outdated-model": entry}}))
    (tmp_path / "outdated-model").mkdir()
    (tmp_path / "outdated-model" / PUBLICATION_RECORD_NAME).write_text(data=json.dumps(obj={**entry, "iteration": 5}))

    rows = check_pretrained_models(models_folder=tmp_path, manifest_path=manifest_path)

    assert find_row(rows=rows, check="absent-model")["status"] == PASS_STATUS
    assert find_row(rows=rows, check="outdated-model")["status"] == WARNING_STATUS


@pytest.mark.parametrize(argnames="status, expected_exit_code",
                         argvalues=[(PASS_STATUS, 0), (WARNING_STATUS, 0), (FAILURE_STATUS, 1)])
def test_exit_code_follows_the_failures(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, status: str,
                                        expected_exit_code: int) -> None:
    """
    The command exits with 1 only when a row fails, a warning leaving the trainings possible, and prints every row.
    """
    monkeypatch.setattr(target=doctor, name="run_doctor_checks", value=lambda check_configurations: [
        build_row(section="Section", check="checked", status=status, detail="the detail")])

    assert main(arguments=[]) == expected_exit_code
    assert "the detail" in capsys.readouterr().out
