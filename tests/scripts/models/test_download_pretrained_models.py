"""
Tests of scripts/models/download_pretrained_models.py, the download of the published pretrained models by their users,
the shared Google Drive folder being a local folder served over HTTP: every published model is downloaded by default and
left alone once up to date, the listing gives the state of every model on the machine, a misspelled name is refused with
the closest published name before any download, a model that cannot be downloaded fails the call without stopping the
others, and a manifest without models says so.
"""

import shutil
import pytest

from pathlib import Path

from scripts.models.download_pretrained_models import download_pretrained_models, parse_download_arguments
from vision_training.models.pretrained_models import get_model_storage_path, write_manifest
from tests.fixtures.pretrained_model_fixtures import (FIRST_RUN_ITERATION, LOCAL_DRIVE_FOLDER, list_models_folder,
                                                      move_models_folder, publish_to_local_drive, serve_folder,
                                                      write_classifier_run)

# Names of the published models of the tests
SMALL_MODEL_NAME = "shapes-classification-small"
LARGE_MODEL_NAME = "shapes-classification-large"


def test_every_published_model_is_downloaded_and_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that every published model is downloaded by default, that a second call downloads nothing, that a
    misspelled name is refused with the closest published name, and that the listing gives the state of every model.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    write_classifier_run(run_folder=tmp_path / "run")
    model_entries = {model_name: publish_to_local_drive(run_folder=tmp_path / "run", model_name=model_name,
                                                        iteration=FIRST_RUN_ITERATION,
                                                        served_folder=tmp_path / "served")
                     for model_name in [SMALL_MODEL_NAME, LARGE_MODEL_NAME]}
    with serve_folder(folder=tmp_path / "served") as storage_url:
        models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                           storage_url=storage_url)
        write_manifest(manifest={"drive_folder": LOCAL_DRIVE_FOLDER, "drive_folder_url": None,
                                 "models": model_entries}, manifest_path=models_folder / "manifest.json")

        # The listing before any download, then the download of one model
        assert download_pretrained_models(model_names=None, list_only=True, models_folder=models_folder) == 0
        assert capsys.readouterr().out.count("Missing") == 2
        assert download_pretrained_models(model_names=[SMALL_MODEL_NAME], list_only=False,
                                          models_folder=models_folder) == 0
        assert list_models_folder(models_folder=models_folder) == ["manifest.json", SMALL_MODEL_NAME]

        # Every model by default, the downloaded one left alone
        capsys.readouterr()
        assert download_pretrained_models(model_names=None, list_only=False, models_folder=models_folder) == 0
        printed_output = capsys.readouterr().out
        assert f"{SMALL_MODEL_NAME} Already Up To Date" in printed_output
        assert f"{LARGE_MODEL_NAME} Downloaded" in printed_output
        assert download_pretrained_models(model_names=None, list_only=True, models_folder=models_folder) == 0
        assert capsys.readouterr().out.count("Up To Date") == 2

        # A misspelled name refused before any download
        assert download_pretrained_models(model_names=["shapes-clasification-small"], list_only=False,
                                          models_folder=models_folder) == 1
        assert f"did you mean {SMALL_MODEL_NAME}" in capsys.readouterr().out


def test_failed_download_fails_the_call_without_stopping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that a model whose files are missing from the Drive folder (Drive answering its sign-in page) fails the
    call after its retries while the next model is still downloaded, no staging folder being left.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    write_classifier_run(run_folder=tmp_path / "run")
    model_entries = {model_name: publish_to_local_drive(run_folder=tmp_path / "run", model_name=model_name,
                                                        iteration=FIRST_RUN_ITERATION,
                                                        served_folder=tmp_path / "served")
                     for model_name in [SMALL_MODEL_NAME, LARGE_MODEL_NAME]}
    shutil.rmtree(path=tmp_path / "served" / get_model_storage_path(task="classification", model_name=LARGE_MODEL_NAME,
                                                                    iteration=FIRST_RUN_ITERATION))
    with serve_folder(folder=tmp_path / "served") as storage_url:
        models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                           storage_url=storage_url)
        write_manifest(manifest={"drive_folder": LOCAL_DRIVE_FOLDER, "drive_folder_url": None,
                                 "models": model_entries}, manifest_path=models_folder / "manifest.json")
        assert download_pretrained_models(model_names=None, list_only=False, models_folder=models_folder) == 1

    assert f"{LARGE_MODEL_NAME} could not be downloaded: Google Drive answered a web page" in \
        capsys.readouterr().out
    assert list_models_folder(models_folder=models_folder) == ["manifest.json", SMALL_MODEL_NAME]


def test_manifest_without_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that a manifest without published models says so, a name asked for failing the call.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                       storage_url="http://127.0.0.1:9", drive_folder=None)
    assert download_pretrained_models(model_names=None, list_only=False, models_folder=models_folder) == 0
    assert "No pretrained model is published yet" in capsys.readouterr().out
    assert download_pretrained_models(model_names=[SMALL_MODEL_NAME], list_only=False,
                                      models_folder=models_folder) == 1


def test_command_line_reads_the_models_and_the_listing() -> None:
    """
    Verifies that the command line downloads every model without arguments, the names given otherwise, and lists them
    with --list.
    """
    assert parse_download_arguments(arguments=[]).models is None
    assert parse_download_arguments(arguments=["--models", SMALL_MODEL_NAME, LARGE_MODEL_NAME]).models == \
        [SMALL_MODEL_NAME, LARGE_MODEL_NAME]
    assert parse_download_arguments(arguments=["--list"]).list
