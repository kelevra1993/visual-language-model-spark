"""
Tests of vision_training/models/pretrained_models.py, the pretrained models shared with the users of the repository:
a published model keeps the last checkpoint of its run trimmed to its averaged weights (its trained weights without
average), refuses NaN weights and initialises another run as any run does; the paths 'pretrained_models/<name>' are
taken from the repository root by the configuration loader; a missing or older model is downloaded from the shared
Google Drive folder (here a local folder served over HTTP) and checked, once for two launches at the same time, a
failed download keeping the previous copy, a file that is not shared (Drive answering its sign-in page) being told as
such, an entry without Drive file identifier and an unknown name being refused (the latter with the closest published
names), and the runs outside the models folder being left to the transfer.
"""

import concurrent.futures
import json
import pytest
import torch

from pathlib import Path

from vision_training.configuration_processing.configuration_loader import prepare_experiment_configuration
from vision_training.models import pretrained_models
from vision_training.models.detection.two_stage_detector import TwoStageDetector
from vision_training.models.model_transfer import load_pretrained_component
from vision_training.models.pretrained_models import (CHECKPOINT_REGISTRY_NAME, PUBLICATION_RECORD_NAME,
                                                      PUBLISHED_WEIGHTS_KEY, build_published_checkpoint,
                                                      build_published_folder, compute_file_sha256,
                                                      ensure_pretrained_model, ensure_pretrained_models,
                                                      is_model_up_to_date, read_manifest, resolve_pretrained_path,
                                                      write_manifest)
from vision_training.trainers.checkpointing import (EXPONENTIAL_MOVING_AVERAGE_STATE_KEY, GRAM_TEACHER_STATE_KEY,
                                                    get_checkpoint_path)
from tests.fixtures.configuration_fixtures import get_detection_model_configuration
from tests.fixtures.pretrained_model_fixtures import (FIRST_RUN_ITERATION, LOCAL_DRIVE_FOLDER, list_models_folder,
                                                      move_models_folder, publish_to_local_drive,
                                                      save_later_checkpoint, serve_folder, write_classifier_run)
from tests.models.test_model_transfer import point_to_source_run
from tests.test_check_configuration import DETECTION_CONFIGURATION_PATH, write_configuration

# Name of the published model of the tests, and a typo of it
MODEL_NAME = "shapes-classification-small"
MISSPELLED_MODEL_NAME = "shapes-clasification-small"


@pytest.mark.parametrize(argnames="averaged", argvalues=[True, False])
def test_published_folder_keeps_the_chosen_weights_only(tmp_path: Path, averaged: bool) -> None:
    """
    Verifies that a published model keeps the files the transfer reads and one checkpoint, named by its registry,
    holding the averaged weights of a run that kept a moving average and the trained weights otherwise, without the
    optimizer state, the second copy of the weights and the Gram teacher a DINO run saves for its resumes, its record
    of the data without the image lists of its splits, its files described by their size and SHA-256.

    Args:
        tmp_path (Path): The pytest temporary directory.
        averaged (bool): Whether the checkpoint holds a moving average of the weights.
    """
    _, classifier, averaged_classifier = write_classifier_run(run_folder=tmp_path / "run")
    data_record = json.loads(s=(tmp_path / "run" / "data.json").read_text())
    data_record["splits"] = {"train": {"data_folder": "/data/train", "labels_sha256": "0" * 64, "number_images": 2,
                                       "images": ["first.png", "second.png"]}}
    (tmp_path / "run" / "data.json").write_text(data=json.dumps(obj=data_record))
    if not averaged:
        save_later_checkpoint(run_folder=tmp_path / "run", model=classifier, iteration=FIRST_RUN_ITERATION + 1)
        checkpoint_path = get_checkpoint_path(experiment_folder=tmp_path / "run", iteration=FIRST_RUN_ITERATION + 1)
        checkpoint = torch.load(f=checkpoint_path, weights_only=True)
        checkpoint.pop(EXPONENTIAL_MOVING_AVERAGE_STATE_KEY)

        # State only a resumed training reads, as a DINO run saves its Gram teacher
        checkpoint[GRAM_TEACHER_STATE_KEY] = {"backbone_state": {"weight": torch.ones(size=(2,))},
                                              "number_updates": 1}
        torch.save(obj=checkpoint, f=checkpoint_path)
    iteration = FIRST_RUN_ITERATION if averaged else FIRST_RUN_ITERATION + 1

    published_folder = build_published_folder(experiment_folder=tmp_path / "run", iteration=iteration,
                                              output_folder=tmp_path / "published")

    # The checkpoint found as the transfer finds the last one, holding the chosen weights only
    assert published_folder["iteration"] == iteration and published_folder["task"] == "classification"
    assert published_folder["weights"] == ("averaged" if averaged else "trained")
    published_checkpoint_path = get_checkpoint_path(experiment_folder=tmp_path / "published", iteration=None)
    published_checkpoint = torch.load(f=published_checkpoint_path, weights_only=True)
    assert "optimizer_state" not in published_checkpoint
    assert EXPONENTIAL_MOVING_AVERAGE_STATE_KEY not in published_checkpoint
    assert GRAM_TEACHER_STATE_KEY not in published_checkpoint
    assert published_checkpoint[PUBLISHED_WEIGHTS_KEY] == published_folder["weights"]
    expected_state = (averaged_classifier if averaged else classifier).state_dict()
    assert set(published_checkpoint["model_state"]) == set(expected_state)
    for tensor_name, tensor_value in expected_state.items():
        assert torch.equal(input=published_checkpoint["model_state"][tensor_name], other=tensor_value)

    # The record of the data without the image lists, every other entry kept
    published_record = json.loads(s=(tmp_path / "published" / "data.json").read_text())
    assert published_record["classes"] == data_record["classes"]
    assert published_record["splits"] == {"train": {"data_folder": "/data/train", "labels_sha256": "0" * 64,
                                                    "number_images": 2}}

    # The files of the folder, described for the manifest
    expected_files = {"data.json", "training_configuration.yaml", f"Weights/{CHECKPOINT_REGISTRY_NAME}",
                      published_checkpoint_path.relative_to(tmp_path / "published").as_posix()}
    assert set(published_folder["files"]) == expected_files
    for relative_path, file_description in published_folder["files"].items():
        file_path = tmp_path / "published" / relative_path
        assert file_description == {"bytes": file_path.stat().st_size,
                                    "sha256": compute_file_sha256(file_path=file_path)}


def test_non_finite_weights_are_not_published() -> None:
    """
    Verifies that a checkpoint whose chosen weights hold NaN values is refused, naming the tensor.
    """
    checkpoint = {"iteration": 7, "task": "classification", "optimizer_state": {},
                  "model_state": {"layer.weight": torch.tensor(data=[1.0, float("nan")])}}
    with pytest.raises(expected_exception=ValueError, match="trained weights of iteration 7 hold NaN or infinite "
                                                            "values \\(in layer.weight\\)"):
        build_published_checkpoint(checkpoint=checkpoint)


def test_published_model_initialises_a_detector_backbone(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the backbone of a published classifier initialises the backbone of a detector exactly as its run
    would, with the averaged weights it holds although the detector keeps no moving average, and says so.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    _, _, averaged_classifier = write_classifier_run(run_folder=tmp_path / "run")
    build_published_folder(experiment_folder=tmp_path / "run", iteration=FIRST_RUN_ITERATION,
                           output_folder=tmp_path / "published")
    detection_configuration, device, dtype = get_detection_model_configuration()
    assert not detection_configuration["Optimization"]["exponential_moving_average"]["activated"]
    detector = TwoStageDetector(configuration=detection_configuration, device=device, dtype=dtype)

    load_pretrained_component(component=detector.backbone, section_name="Backbone", device=device,
                              model_configuration=point_to_source_run(configuration=detection_configuration,
                                                                      section_name="Backbone",
                                                                      source_folder=tmp_path / "published"))

    for tensor_name, tensor_value in averaged_classifier.backbone.state_dict().items():
        assert torch.equal(input=detector.backbone.state_dict()[tensor_name], other=tensor_value)
    assert "Initialised From The Averaged Weights Of" in capsys.readouterr().out


@pytest.mark.parametrize(argnames=["experiment_folder", "expected_relative_path"], argvalues=[
    ("pretrained_models/shapes-classification-small", "pretrained_models/shapes-classification-small"),
    ("./pretrained_models/shapes-classification-small", "pretrained_models/shapes-classification-small"),
    ("experiments/run", None),
    ("/data/runs/pretrained_models/run", None)])
def test_published_paths_are_taken_from_the_repository_root(experiment_folder: str,
                                                            expected_relative_path: str | None) -> None:
    """
    Verifies that a relative path starting with 'pretrained_models/' is taken from the repository root, every other
    path being kept as written.

    Args:
        experiment_folder (str): The 'pretrained.experiment_folder' setting.
        expected_relative_path (str | None): The path expected relative to the repository root, None for an unchanged
            setting.
    """
    resolved_path = resolve_pretrained_path(experiment_folder=experiment_folder)
    if expected_relative_path is None:
        assert resolved_path == experiment_folder
    else:
        assert resolved_path == str(pretrained_models.REPOSITORY_ROOT / expected_relative_path)


def test_configuration_loader_resolves_published_paths(tmp_path: Path) -> None:
    """
    Verifies that the configuration loader turns a 'pretrained_models/<name>' source run into its folder in the
    repository root, whatever the folder of the configuration file, and keeps the other source runs.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_configuration(
        source_path=DETECTION_CONFIGURATION_PATH, output_path=tmp_path / "configuration.yaml",
        settings={"Backbone.pretrained.experiment_folder": f"pretrained_models/{MODEL_NAME}",
                  "Detector.pretrained.experiment_folder": str(tmp_path / "detection_run")})

    _, model_configuration = prepare_experiment_configuration(configuration_path=configuration_path)

    assert model_configuration["Backbone"]["pretrained"]["experiment_folder"] == \
        str(pretrained_models.REPOSITORY_ROOT / "pretrained_models" / MODEL_NAME)
    assert model_configuration["Detector"]["pretrained"]["experiment_folder"] == str(tmp_path / "detection_run")


def test_missing_model_is_downloaded_and_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that a published model missing on the machine is downloaded into its folder with the manifest entry it
    comes from, every file equal to the published one, and is not downloaded again once up to date.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder.
    """
    write_classifier_run(run_folder=tmp_path / "run")
    model_entry = publish_to_local_drive(run_folder=tmp_path / "run", model_name=MODEL_NAME,
                                         iteration=FIRST_RUN_ITERATION, served_folder=tmp_path / "served")
    with serve_folder(folder=tmp_path / "served") as storage_url:
        models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                           storage_url=storage_url)
        manifest = {**read_manifest(manifest_path=models_folder / "manifest.json"),
                    "models": {MODEL_NAME: model_entry}}
        write_manifest(manifest=manifest, manifest_path=models_folder / "manifest.json")

        downloaded_names = ensure_pretrained_models(experiment_folders=[
            resolve_pretrained_path(experiment_folder=f"pretrained_models/{MODEL_NAME}"), None])
        assert downloaded_names == [MODEL_NAME]
        assert ensure_pretrained_models(experiment_folders=[str(models_folder / MODEL_NAME)]) == []

    # The downloaded files are the published ones, with the record of the manifest entry
    model_folder = models_folder / MODEL_NAME
    for relative_path, file_description in model_entry["files"].items():
        assert compute_file_sha256(file_path=model_folder / relative_path) == file_description["sha256"]
    assert json.loads(s=(model_folder / PUBLICATION_RECORD_NAME).read_text()) == model_entry
    assert list_models_folder(models_folder=models_folder) == ["manifest.json", MODEL_NAME]


def test_newer_publication_replaces_the_downloaded_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that a model published again, the manifest naming a newer iteration after a 'git pull', replaces the
    downloaded copy at the next launch, without leaving the staging or previous folders.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder.
    """
    _, classifier, _ = write_classifier_run(run_folder=tmp_path / "run")
    first_entry = publish_to_local_drive(run_folder=tmp_path / "run", model_name=MODEL_NAME,
                                         iteration=FIRST_RUN_ITERATION, served_folder=tmp_path / "served")
    save_later_checkpoint(run_folder=tmp_path / "run", model=classifier, iteration=FIRST_RUN_ITERATION + 2)
    second_entry = publish_to_local_drive(run_folder=tmp_path / "run", model_name=MODEL_NAME,
                                          iteration=FIRST_RUN_ITERATION + 2, served_folder=tmp_path / "served")
    with serve_folder(folder=tmp_path / "served") as storage_url:
        models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                           storage_url=storage_url)
        for model_entry in [first_entry, second_entry]:
            manifest = {"drive_folder": LOCAL_DRIVE_FOLDER, "drive_folder_url": None,
                        "models": {MODEL_NAME: model_entry}}
            assert ensure_pretrained_model(model_folder=models_folder / MODEL_NAME, manifest=manifest,
                                           models_folder=models_folder)

    # Only the newer checkpoint, found as the last one
    model_folder = models_folder / MODEL_NAME
    assert json.loads(s=(model_folder / PUBLICATION_RECORD_NAME).read_text()) == second_entry
    assert get_checkpoint_path(experiment_folder=model_folder, iteration=None).name == \
        f"model_{FIRST_RUN_ITERATION + 2:06}.pt"
    assert not (model_folder / "Weights" / f"Iteration_{FIRST_RUN_ITERATION}").exists()
    assert list_models_folder(models_folder=models_folder) == ["manifest.json", MODEL_NAME]


def test_corrupted_download_keeps_the_previous_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that a download whose file differs from the manifest fails after its retries, removes its staging folder
    and keeps the previous copy of the model.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder.
    """
    _, classifier, _ = write_classifier_run(run_folder=tmp_path / "run")
    first_entry = publish_to_local_drive(run_folder=tmp_path / "run", model_name=MODEL_NAME,
                                         iteration=FIRST_RUN_ITERATION, served_folder=tmp_path / "served")
    save_later_checkpoint(run_folder=tmp_path / "run", model=classifier, iteration=FIRST_RUN_ITERATION + 2)
    second_entry = publish_to_local_drive(run_folder=tmp_path / "run", model_name=MODEL_NAME,
                                          iteration=FIRST_RUN_ITERATION + 2, served_folder=tmp_path / "served")
    second_entry["files"]["data.json"]["sha256"] = "0" * 64
    with serve_folder(folder=tmp_path / "served") as storage_url:
        models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                           storage_url=storage_url)
        ensure_pretrained_model(model_folder=models_folder / MODEL_NAME, manifest={
            "drive_folder": LOCAL_DRIVE_FOLDER, "drive_folder_url": None, "models": {MODEL_NAME: first_entry}},
            models_folder=models_folder)
        with pytest.raises(expected_exception=ValueError, match="the manifest expects"):
            ensure_pretrained_model(model_folder=models_folder / MODEL_NAME, manifest={
                "drive_folder": LOCAL_DRIVE_FOLDER, "drive_folder_url": None, "models": {MODEL_NAME: second_entry}},
                models_folder=models_folder)

    assert json.loads(s=(models_folder / MODEL_NAME / PUBLICATION_RECORD_NAME).read_text()) == first_entry
    assert list_models_folder(models_folder=models_folder) == ["manifest.json", MODEL_NAME]


def test_launches_at_the_same_time_download_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that two launches asking for a missing model at the same time download it once, the second one waiting
    for the lock of the model and then finding it up to date.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder.
    """
    write_classifier_run(run_folder=tmp_path / "run")
    model_entry = publish_to_local_drive(run_folder=tmp_path / "run", model_name=MODEL_NAME,
                                         iteration=FIRST_RUN_ITERATION, served_folder=tmp_path / "served")
    with serve_folder(folder=tmp_path / "served") as storage_url:
        models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                           storage_url=storage_url)
        manifest = {"drive_folder": LOCAL_DRIVE_FOLDER, "drive_folder_url": None,
                    "models": {MODEL_NAME: model_entry}}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            launches = [executor.submit(ensure_pretrained_model, model_folder=models_folder / MODEL_NAME,
                                        manifest=manifest, models_folder=models_folder) for _ in range(2)]
            downloads = sorted(launch.result() for launch in launches)

    assert downloads == [False, True]
    assert json.loads(s=(models_folder / MODEL_NAME / PUBLICATION_RECORD_NAME).read_text()) == model_entry
    assert list_models_folder(models_folder=models_folder) == ["manifest.json", MODEL_NAME]


def test_unshared_file_is_told_as_a_web_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that a file Drive answers with a web page instead of its bytes (its sign-in page for a file that is not
    shared with anyone who has the link) fails the download after its retries with that reason, leaving no model.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder.
    """
    write_classifier_run(run_folder=tmp_path / "run")
    model_entry = publish_to_local_drive(run_folder=tmp_path / "run", model_name=MODEL_NAME,
                                         iteration=FIRST_RUN_ITERATION, served_folder=tmp_path / "served")
    model_entry["files"]["data.json"]["drive_file_id"] = "identifier-of-a-file-that-is-not-shared"
    with serve_folder(folder=tmp_path / "served") as storage_url:
        models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                           storage_url=storage_url)
        with pytest.raises(expected_exception=ValueError, match="answered a web page instead of data.json"):
            ensure_pretrained_model(model_folder=models_folder / MODEL_NAME, manifest={
                "drive_folder": LOCAL_DRIVE_FOLDER, "drive_folder_url": None, "models": {MODEL_NAME: model_entry}},
                models_folder=models_folder)
    assert list_models_folder(models_folder=models_folder) == ["manifest.json"]


def test_unknown_or_unpublished_names(tmp_path: Path) -> None:
    """
    Verifies that a missing folder of the models folder that the manifest does not name is refused with the closest
    published name, that one built locally is used as it is, and that a manifest entry without Drive file identifier
    (written by hand, or before the models moved to Drive) refuses the download of a published model.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    manifest = {"drive_folder": None, "drive_folder_url": None, "models": {MODEL_NAME: {
        "iteration": 3, "files": {"data.json": {"bytes": 2, "sha256": "0" * 64}}}}}
    with pytest.raises(expected_exception=FileNotFoundError, match=f"did you mean {MODEL_NAME}\\?"):
        ensure_pretrained_model(model_folder=tmp_path / MISSPELLED_MODEL_NAME, manifest=manifest,
                                models_folder=tmp_path)

    (tmp_path / "locally-built-model").mkdir()
    assert not ensure_pretrained_model(model_folder=tmp_path / "locally-built-model", manifest=manifest,
                                       models_folder=tmp_path)
    with pytest.raises(expected_exception=ValueError, match="gives no Drive file identifier for data.json"):
        ensure_pretrained_model(model_folder=tmp_path / MODEL_NAME, manifest=manifest, models_folder=tmp_path)


def test_runs_outside_the_models_folder_are_left_to_the_transfer(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that the source runs of this machine and the components trained from random weights download nothing and
    never read the manifest.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture pointing the manifest to a missing file.
    """
    monkeypatch.setattr(target=pretrained_models, name="MANIFEST_PATH", value=tmp_path / "missing.json")
    assert ensure_pretrained_models(experiment_folders=[str(tmp_path / "run"), None]) == []


def test_rewritten_source_folder_keeps_the_download_up_to_date(tmp_path: Path) -> None:
    """
    Verifies that a manifest entry whose run folder is written again (a machine path replaced by
    '${EXPERIMENTS_ROOT}/...') leaves a downloaded model up to date, the folder changing no file, while a newer
    iteration still makes it outdated.

    Args:
        tmp_path (Path): The pytest temporary directory, holding the downloaded model.
    """
    model_folder = tmp_path / MODEL_NAME
    (model_folder / "Weights").mkdir(parents=True)
    (model_folder / "Weights" / "model.pt").write_bytes(data=b"weights")
    model_entry = {"task": "classification", "run_name": "run", "source_experiment_folder": "/home/user/runs/run",
                   "iteration": FIRST_RUN_ITERATION, "weights": "averaged", "published": "2026-12-13",
                   "files": {"Weights/model.pt": {"bytes": len(b"weights"), "sha256": "unused", "drive_file_id": "id"}}}
    (model_folder / PUBLICATION_RECORD_NAME).write_text(data=json.dumps(obj=model_entry))

    assert is_model_up_to_date(model_folder=model_folder,
                               model_entry={**model_entry, "source_experiment_folder": "${EXPERIMENTS_ROOT}/runs/run"})
    assert not is_model_up_to_date(model_folder=model_folder,
                                   model_entry={**model_entry, "iteration": FIRST_RUN_ITERATION + 1})
