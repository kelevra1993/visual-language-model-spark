"""
Tests of scripts/models/publish_pretrained_model.py, the publication of the pretrained models by the owner of the shared
Google Drive folder, rclone being replaced by a copy into a local folder served over HTTP: a run and a name are uploaded
under '<task>/<name>/iteration_<n>/', the folder shared, the model downloaded back by its Drive file identifiers,
installed and recorded in the manifest and the README, a model already published from the last checkpoint of its run is
left alone and the script launched without arguments publishes again every model whose run holds a newer checkpoint, the
manifest recording the run folder under a root of .env when it lies in one. Without a Drive folder the models are
installed on this machine only, a dry run builds nothing that stays, and the free space guard and a refused confirmation
upload nothing. The command line requires a run and a name together, and refuses a name that is not lowercase words
joined by dashes before anything is built.
"""

import io
import json
import sys
import pytest

from pathlib import Path
from typing import List

from scripts.models import publish_pretrained_model
from scripts.models.publish_pretrained_model import (parse_publication_arguments, publish_pretrained_models,
                                                     record_source_folder, resolve_source_folder)
from vision_training.configuration_processing import environment_paths
from vision_training.models.pretrained_models import (DRIVE_FILE_IDENTIFIER_KEY, PUBLICATION_RECORD_NAME,
                                                      ensure_pretrained_model, get_model_storage_path, read_manifest)
from vision_training.trainers.checkpointing import get_checkpoint_path
from tests.fixtures.pretrained_model_fixtures import (FIRST_RUN_ITERATION, LOCAL_DRIVE_FOLDER, copy_drive_file,
                                                      list_models_folder, map_drive_path, move_models_folder,
                                                      save_later_checkpoint, serve_folder, write_classifier_run)

# Name of the published model of the tests
MODEL_NAME = "shapes-classification-small"

# Public link the stand-in of rclone gives the shared folder
LOCAL_FOLDER_URL = "https://drive.google.com/open?id=local-folder"


class FakeRclone:
    """
    Stands for the rclone commands of the publication: the free space of the Drive ('about'), the creation and sharing
    of the folder ('mkdir', 'link'), the uploads ('copyto --checksum'), copied into the served folder and
    recorded, and the listing of a version folder ('lsjson'), the Drive file identifier of a file being its path in the
    served folder.
    """

    def __init__(self, served_folder: Path, free_bytes: int) -> None:
        """
        Prepares the fake commands.

        Args:
            served_folder (Path): The served folder standing for the shared Drive folder.
            free_bytes (int): The free bytes the Drive is said to have.
        """
        self.served_folder = served_folder
        self.free_bytes = free_bytes
        self.uploaded_paths: List[str] = []
        self.shared_folders: List[str] = []

    def __call__(self, arguments: List[str]) -> str:
        """
        Answers one rclone command as rclone prints it.

        Args:
            arguments (List[str]): The arguments of rclone.

        Returns:
            str: The standard output of the command.

        Raises:
            ValueError: If the command is not one of the publication.
        """
        if arguments[0] == "about" and arguments[2:] == ["--json"]:
            return json.dumps(obj={"total": 10 * self.free_bytes, "used": 0, "free": self.free_bytes})
        if arguments[0] == "mkdir":
            map_drive_path(remote_path=arguments[1], served_folder=self.served_folder).mkdir(parents=True,
                                                                                            exist_ok=True)
            return ""
        if arguments[0] == "link":
            self.shared_folders.append(arguments[1])
            return f"{LOCAL_FOLDER_URL}\n"
        if arguments[0] == "copyto" and arguments[3:] == ["--checksum"]:
            copy_drive_file(source_path=Path(arguments[1]), served_folder=self.served_folder, remote_path=arguments[2])
            self.uploaded_paths.append(arguments[2])
            return ""
        if arguments[0] == "lsjson" and arguments[2:] == ["--recursive", "--files-only"]:
            version_folder = map_drive_path(remote_path=arguments[1], served_folder=self.served_folder)
            return json.dumps(obj=[{"Path": file_path.relative_to(version_folder).as_posix(),
                                    "ID": file_path.relative_to(self.served_folder).as_posix()}
                                   for file_path in sorted(version_folder.rglob(pattern="*")) if file_path.is_file()])
        raise ValueError(f"Unexpected rclone command: {arguments}")


def replace_rclone(monkeypatch: pytest.MonkeyPatch, served_folder: Path, free_bytes: int) -> FakeRclone:
    """
    Replaces rclone by its stand-in and removes the wait of the first sharing, for every publication test.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest fixture replacing the functions of the script.
        served_folder (Path): The served folder standing for the shared Drive folder.
        free_bytes (int): The free bytes the Drive is said to have.

    Returns:
        FakeRclone: The stand-in, recording the uploads and the sharings.
    """
    fake_rclone = FakeRclone(served_folder=served_folder, free_bytes=free_bytes)
    monkeypatch.setattr(target=publish_pretrained_model, name="run_rclone", value=fake_rclone)
    monkeypatch.setattr(target=publish_pretrained_model, name="SHARING_PROPAGATION_SECONDS", value=0.0)
    return fake_rclone


def test_publication_uploads_records_and_publishes_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the publication of a run under a name: the folder shared, its files uploaded under
    '<task>/<name>/iteration_<n>/' (a leftover of a failed upload replaced), the model downloaded back by its Drive
    file identifiers and installed with its record, the manifest and the README naming it and the link of the folder;
    a second call is a no-op, and after a newer checkpoint the call without arguments publishes it again, both versions
    staying in the folder.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder and replacing rclone.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    _, classifier, _ = write_classifier_run(run_folder=tmp_path / "run")
    fake_rclone = replace_rclone(monkeypatch=monkeypatch, served_folder=tmp_path / "served", free_bytes=10 ** 12)

    # A leftover of an upload that failed earlier, replaced by the publication
    leftover_path = tmp_path / "served" / get_model_storage_path(task="classification", model_name=MODEL_NAME,
                                                                 iteration=FIRST_RUN_ITERATION) / "data.json"
    leftover_path.parent.mkdir(parents=True)
    leftover_path.write_text(data="{}")
    with serve_folder(folder=tmp_path / "served") as storage_url:
        models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                           storage_url=storage_url)
        assert publish_pretrained_models(experiment_folder=tmp_path / "run", model_name=MODEL_NAME, dry_run=False,
                                         assume_yes=True, models_folder=models_folder) == 0

        # The sharing, the upload, the manifest entry with its file identifiers, the installed copy and the README
        manifest = read_manifest(manifest_path=models_folder / "manifest.json")
        model_entry = manifest["models"][MODEL_NAME]
        assert (manifest["drive_folder"], manifest["drive_folder_url"]) == (LOCAL_DRIVE_FOLDER, LOCAL_FOLDER_URL)
        assert fake_rclone.shared_folders == [LOCAL_DRIVE_FOLDER]
        assert (model_entry["iteration"], model_entry["weights"], model_entry["task"]) == \
            (FIRST_RUN_ITERATION, "averaged", "classification")
        assert model_entry["source_experiment_folder"] == str(tmp_path / "run")
        storage_path = get_model_storage_path(task="classification", model_name=MODEL_NAME,
                                              iteration=FIRST_RUN_ITERATION)
        assert sorted(fake_rclone.uploaded_paths) == sorted(f"{LOCAL_DRIVE_FOLDER}/{storage_path}/{path}"
                                                            for path in model_entry["files"])
        assert {path: file_description[DRIVE_FILE_IDENTIFIER_KEY] for path, file_description in
                model_entry["files"].items()} == {path: f"{storage_path}/{path}" for path in model_entry["files"]}
        assert json.loads(s=(models_folder / MODEL_NAME / PUBLICATION_RECORD_NAME).read_text()) == model_entry
        models_readme = (models_folder / "README.md").read_text()
        assert f"| {MODEL_NAME} | classification | run | 3 | averaged |" in models_readme
        assert f"[shared Google Drive folder]({LOCAL_FOLDER_URL})" in models_readme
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
    assert sorted(path.name for path in (tmp_path / "served" / "classification" / MODEL_NAME).iterdir()) == \
        [f"iteration_{FIRST_RUN_ITERATION}", f"iteration_{FIRST_RUN_ITERATION + 2}"]


def test_publication_without_drive_folder_installs_on_this_machine(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that without a Drive folder in the manifest nothing is uploaded: the model is installed on this machine
    only, without publication record, so that the launches use it as it is, the manifest staying empty; and that a
    dry run leaves nothing.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder and replacing rclone.
    """
    write_classifier_run(run_folder=tmp_path / "run")
    fake_rclone = replace_rclone(monkeypatch=monkeypatch, served_folder=tmp_path / "served", free_bytes=10 ** 12)
    models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                       storage_url="http://127.0.0.1:9", drive_folder=None)

    assert publish_pretrained_models(experiment_folder=tmp_path / "run", model_name=MODEL_NAME, dry_run=True,
                                     assume_yes=True, models_folder=models_folder) == 0
    assert list_models_folder(models_folder=models_folder) == ["manifest.json"]

    assert publish_pretrained_models(experiment_folder=tmp_path / "run", model_name=MODEL_NAME, dry_run=False,
                                     assume_yes=True, models_folder=models_folder) == 0
    assert fake_rclone.uploaded_paths == [] and fake_rclone.shared_folders == []
    assert read_manifest(manifest_path=models_folder / "manifest.json")["models"] == {}
    assert list_models_folder(models_folder=models_folder) == ["manifest.json", MODEL_NAME]
    assert not (models_folder / MODEL_NAME / PUBLICATION_RECORD_NAME).exists()
    assert not ensure_pretrained_model(model_folder=models_folder / MODEL_NAME, manifest={
        "drive_folder": None, "drive_folder_url": None, "models": {}}, models_folder=models_folder)


@pytest.mark.parametrize(argnames=["free_bytes", "answer", "expected_exit_code"], argvalues=[
    (1000, "y", 1), (10 ** 12, "n", 0), (10 ** 12, "", 0)])
def test_guard_and_refused_confirmation_upload_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       free_bytes: int, answer: str, expected_exit_code: int) -> None:
    """
    Verifies that a publication larger than the free space of the Drive is refused, and that a confirmation answered
    no or left empty uploads and shares nothing, the manifest staying empty and no staging folder being left.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder, replacing rclone and the answer.
        free_bytes (int): The free bytes the Drive is said to have.
        answer (str): The answer to the confirmation.
        expected_exit_code (int): The exit code of the publication.
    """
    write_classifier_run(run_folder=tmp_path / "run")
    fake_rclone = replace_rclone(monkeypatch=monkeypatch, served_folder=tmp_path / "served", free_bytes=free_bytes)
    monkeypatch.setattr(target=sys, name="stdin", value=io.StringIO(initial_value=f"{answer}\n"))
    models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                       storage_url="http://127.0.0.1:9")

    assert publish_pretrained_models(experiment_folder=tmp_path / "run", model_name=MODEL_NAME, dry_run=False,
                                     assume_yes=False, models_folder=models_folder) == expected_exit_code
    assert fake_rclone.uploaded_paths == [] and fake_rclone.shared_folders == []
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


def test_source_folder_is_recorded_under_the_roots_of_the_environment_file(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that the manifest records the run folder of a model under the EXPERIMENTS_ROOT of .env, else under its
    DATA_ROOT, else as the absolute folder, so that the tracked manifest holds no machine path, and that the recorded
    folder is found again on a machine whose .env gives its root, and not on one without .env.

    Args:
        tmp_path (Path): The pytest temporary directory, holding the .env and the roots of the test.
        monkeypatch (pytest.MonkeyPatch): Points the script at the .env of the test.
    """
    environment_file_path = tmp_path / ".env"
    environment_file_path.write_text(data=f"EXPERIMENTS_ROOT={tmp_path / 'runs'}\nDATA_ROOT={tmp_path / 'data'}\n",
                                     encoding="utf-8")
    monkeypatch.setattr(target=environment_paths, name="ENVIRONMENT_FILE_PATH", value=environment_file_path)

    # Under each root, then outside both
    experiments_run = tmp_path / "runs" / "imagenet_experiments" / "large" / "CLS_run"
    assert record_source_folder(experiment_folder=experiments_run) == \
        "${EXPERIMENTS_ROOT}/imagenet_experiments/large/CLS_run"
    assert record_source_folder(experiment_folder=tmp_path / "data" / "tutorial_runs" / "run") == \
        "${DATA_ROOT}/tutorial_runs/run"
    assert record_source_folder(experiment_folder=tmp_path / "elsewhere" / "run") == str(tmp_path / "elsewhere" / "run")

    # Found again with the .env, not without it
    assert resolve_source_folder(recorded_folder="${EXPERIMENTS_ROOT}/imagenet_experiments/large/CLS_run") == \
        experiments_run
    assert resolve_source_folder(recorded_folder=str(tmp_path / "elsewhere" / "run")) == tmp_path / "elsewhere" / "run"
    environment_file_path.unlink()
    assert resolve_source_folder(recorded_folder="${EXPERIMENTS_ROOT}/imagenet_experiments/large/CLS_run") is None
