"""
Tests of scripts/models/publish_pretrained_model.py, the publication of the pretrained models by the owner of the
bucket, gcloud being replaced by a copy into a local folder served over HTTP: a run and a name are uploaded, downloaded
back, installed and recorded in the manifest and the README, a model already published from the last checkpoint of its
run is left alone and the script launched without arguments publishes again every model whose run holds a newer
checkpoint. Without a bucket the models are installed on this machine only, a dry run builds nothing that stays, and
the free storage guard and a refused confirmation upload nothing. The command line requires a run and a name
together, and refuses a name that is not lowercase words joined by dashes before anything is built.
"""

import io
import json
import sys
import pytest

from pathlib import Path
from typing import List

from scripts.models import publish_pretrained_model
from scripts.models.publish_pretrained_model import (FREE_TIER_STORAGE_BYTES, parse_publication_arguments,
                                                     publish_pretrained_models)
from vision_training.models.pretrained_models import (PUBLICATION_RECORD_NAME, ensure_pretrained_model,
                                                      get_model_storage_path, read_manifest)
from vision_training.trainers.checkpointing import get_checkpoint_path
from tests.fixtures.pretrained_model_fixtures import (FIRST_RUN_ITERATION, LOCAL_BUCKET_NAME, copy_bucket_object,
                                                      list_models_folder, move_models_folder, save_later_checkpoint,
                                                      serve_folder, write_classifier_run)

# Name of the published model of the tests
MODEL_NAME = "shapes-classification-small"


class FakeGcloud:
    """
    Stands for the gcloud commands of the publication: the size of the bucket ('storage du'), the account
    ('config get-value account') and the uploads ('storage cp --no-clobber'), copied into the served folder and
    recorded.
    """

    def __init__(self, served_folder: Path, stored_bytes: int) -> None:
        """
        Prepares the fake commands.

        Args:
            served_folder (Path): The served folder holding the local bucket.
            stored_bytes (int): The bytes the bucket is said to hold.
        """
        self.served_folder = served_folder
        self.stored_bytes = stored_bytes
        self.uploaded_objects: List[str] = []

    def __call__(self, arguments: List[str]) -> str:
        """
        Answers one gcloud command as gcloud prints it.

        Args:
            arguments (List[str]): The arguments of gcloud.

        Returns:
            str: The standard output of the command.

        Raises:
            ValueError: If the command is not one of the publication.
        """
        if arguments[:3] == ["storage", "du", "--summarize"]:
            return f"{self.stored_bytes}  {arguments[3]}\n"
        if arguments == ["config", "get-value", "account"]:
            return "owner@example.com\n"
        if arguments[:3] == ["storage", "cp", "--no-clobber"]:
            copy_bucket_object(source_path=Path(arguments[3]), served_folder=self.served_folder,
                               object_url=arguments[4])
            self.uploaded_objects.append(arguments[4])
            return ""
        raise ValueError(f"Unexpected gcloud command: {arguments}")


def test_publication_uploads_records_and_publishes_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the publication of a run under a name: its files uploaded under '<name>/iteration_<n>/', the model
    downloaded back and installed with its record, the manifest and the README naming it; a second call is a no-op,
    and after a newer checkpoint the call without arguments publishes it again, both versions staying in the bucket.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder and replacing gcloud.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    _, classifier, _ = write_classifier_run(run_folder=tmp_path / "run")
    fake_gcloud = FakeGcloud(served_folder=tmp_path / "served", stored_bytes=0)
    monkeypatch.setattr(target=publish_pretrained_model, name="run_gcloud", value=fake_gcloud)
    with serve_folder(folder=tmp_path / "served") as storage_url:
        models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                           storage_url=storage_url)
        assert publish_pretrained_models(experiment_folder=tmp_path / "run", model_name=MODEL_NAME, dry_run=False,
                                         assume_yes=True, models_folder=models_folder) == 0

        # The upload, the manifest entry, the installed copy and the README
        manifest = read_manifest(manifest_path=models_folder / "manifest.json")
        model_entry = manifest["models"][MODEL_NAME]
        assert (model_entry["iteration"], model_entry["weights"], model_entry["task"]) == \
            (FIRST_RUN_ITERATION, "averaged", "classification")
        assert model_entry["source_experiment_folder"] == str(tmp_path / "run")
        storage_path = get_model_storage_path(model_name=MODEL_NAME, iteration=FIRST_RUN_ITERATION)
        assert sorted(fake_gcloud.uploaded_objects) == sorted(f"gs://{LOCAL_BUCKET_NAME}/{storage_path}/{path}"
                                                              for path in model_entry["files"])
        assert json.loads(s=(models_folder / MODEL_NAME / PUBLICATION_RECORD_NAME).read_text()) == model_entry
        assert f"| {MODEL_NAME} | classification | run | 3 | averaged |" in \
            (models_folder / "README.md").read_text()
        assert list_models_folder(models_folder=models_folder) == ["README.md", "manifest.json", MODEL_NAME]

        # Nothing newer to publish, then a newer checkpoint published again without arguments
        assert publish_pretrained_models(experiment_folder=tmp_path / "run", model_name=MODEL_NAME, dry_run=False,
                                         assume_yes=True, models_folder=models_folder) == 0
        assert "Already Published From The Last Checkpoint" in capsys.readouterr().out
        save_later_checkpoint(run_folder=tmp_path / "run", model=classifier, iteration=FIRST_RUN_ITERATION + 2)
        assert publish_pretrained_models(experiment_folder=None, model_name=None, dry_run=False, assume_yes=True,
                                         models_folder=models_folder) == 0

    manifest = read_manifest(manifest_path=models_folder / "manifest.json")
    assert manifest["models"][MODEL_NAME]["iteration"] == FIRST_RUN_ITERATION + 2
    assert get_checkpoint_path(experiment_folder=models_folder / MODEL_NAME, iteration=None).name == \
        f"model_{FIRST_RUN_ITERATION + 2:06}.pt"
    assert sorted(path.name for path in (tmp_path / "served" / LOCAL_BUCKET_NAME / MODEL_NAME).iterdir()) == \
        [f"iteration_{FIRST_RUN_ITERATION}", f"iteration_{FIRST_RUN_ITERATION + 2}"]


def test_publication_without_bucket_installs_on_this_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that without a bucket in the manifest nothing is uploaded: the model is installed on this machine only,
    without publication record, so that the launches use it as it is, the manifest staying empty; and that a dry run
    leaves nothing.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder and replacing gcloud.
    """
    write_classifier_run(run_folder=tmp_path / "run")
    fake_gcloud = FakeGcloud(served_folder=tmp_path / "served", stored_bytes=0)
    monkeypatch.setattr(target=publish_pretrained_model, name="run_gcloud", value=fake_gcloud)
    models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                       storage_url="http://127.0.0.1:9", bucket=None)

    assert publish_pretrained_models(experiment_folder=tmp_path / "run", model_name=MODEL_NAME, dry_run=True,
                                     assume_yes=True, models_folder=models_folder) == 0
    assert list_models_folder(models_folder=models_folder) == ["manifest.json"]

    assert publish_pretrained_models(experiment_folder=tmp_path / "run", model_name=MODEL_NAME, dry_run=False,
                                     assume_yes=True, models_folder=models_folder) == 0
    assert fake_gcloud.uploaded_objects == []
    assert read_manifest(manifest_path=models_folder / "manifest.json")["models"] == {}
    assert list_models_folder(models_folder=models_folder) == ["manifest.json", MODEL_NAME]
    assert not (models_folder / MODEL_NAME / PUBLICATION_RECORD_NAME).exists()
    assert not ensure_pretrained_model(model_folder=models_folder / MODEL_NAME, manifest={
        "bucket": None, "models": {}}, models_folder=models_folder)


@pytest.mark.parametrize(argnames=["stored_bytes", "answer", "expected_exit_code"], argvalues=[
    (FREE_TIER_STORAGE_BYTES - 1000, "y", 1), (0, "n", 0), (0, "", 0)])
def test_guard_and_refused_confirmation_upload_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       stored_bytes: int, answer: str,
                                                       expected_exit_code: int) -> None:
    """
    Verifies that a publication taking the bucket beyond the free storage is refused, and that a confirmation answered
    no or left empty uploads nothing, the manifest staying empty and no staging folder being left.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder, replacing gcloud and the answer.
        stored_bytes (int): The bytes the bucket is said to hold.
        answer (str): The answer to the confirmation.
        expected_exit_code (int): The exit code of the publication.
    """
    write_classifier_run(run_folder=tmp_path / "run")
    fake_gcloud = FakeGcloud(served_folder=tmp_path / "served", stored_bytes=stored_bytes)
    monkeypatch.setattr(target=publish_pretrained_model, name="run_gcloud", value=fake_gcloud)
    monkeypatch.setattr(target=sys, name="stdin", value=io.StringIO(initial_value=f"{answer}\n"))
    models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                       storage_url="http://127.0.0.1:9")

    assert publish_pretrained_models(experiment_folder=tmp_path / "run", model_name=MODEL_NAME, dry_run=False,
                                     assume_yes=False, models_folder=models_folder) == expected_exit_code
    assert fake_gcloud.uploaded_objects == []
    assert read_manifest(manifest_path=models_folder / "manifest.json")["models"] == {}
    assert list_models_folder(models_folder=models_folder) == ["manifest.json"]


@pytest.mark.parametrize(argnames="model_name", argvalues=["Shapes-Small", "shapes_small", "-shapes", "shapes--small"])
def test_invalid_names_are_refused_before_building(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   model_name: str) -> None:
    """
    Verifies that a name that is not lowercase words of letters and digits joined by single dashes is refused before
    anything is built.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder.
        model_name (str): The refused name.
    """
    write_classifier_run(run_folder=tmp_path / "run")
    models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                       storage_url="http://127.0.0.1:9")
    with pytest.raises(expected_exception=ValueError, match="is not a model name"):
        publish_pretrained_models(experiment_folder=tmp_path / "run", model_name=model_name, dry_run=False,
                                  assume_yes=True, models_folder=models_folder)
    assert list_models_folder(models_folder=models_folder) == ["manifest.json"]


def test_command_line_requires_a_run_and_a_name_together(capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the command line takes a run and a name together, or neither, and expands a '~' left by the shell.

    Args:
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    for arguments in [["--name", MODEL_NAME], ["--experiment_folder", "/data/run"]]:
        with pytest.raises(expected_exception=SystemExit):
            parse_publication_arguments(arguments=arguments)
        assert "are given together" in capsys.readouterr().err

    parsed_arguments = parse_publication_arguments(arguments=["--experiment_folder=~/run", "--name", MODEL_NAME,
                                                              "--dry_run"])
    assert parsed_arguments.experiment_folder == Path.home() / "run" and parsed_arguments.dry_run
    assert parse_publication_arguments(arguments=[]).experiment_folder is None
