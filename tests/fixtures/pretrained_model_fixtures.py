"""
Fixtures of the tests of the published pretrained models (vision_training/models/pretrained_models.py and the
publication and download scripts of scripts/models/): a trained classifier run holding a moving average of its weights,
a local folder served over HTTP standing for the public Google Cloud Storage bucket, so that the downloads run without
network, the publication of a run into that local bucket with its manifest entry, and the models folder of the
repository moved into the temporary folder of a test.
"""

import contextlib
import datetime
import functools
import http.server
import shutil
import threading
import pytest
import torch

from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from vision_training.models import pretrained_models
from vision_training.models.classification.image_classifier import ImageClassifier
from vision_training.models.pretrained_models import (MANIFEST_FILE_NAME, PRETRAINED_MODELS_FOLDER_NAME,
                                                      build_published_folder, get_model_storage_path,
                                                      write_manifest)
from vision_training.trainers.checkpointing import save_checkpoint
from vision_training.trainers.weight_averaging import AVERAGED_MODEL_STATE_KEY, NUMBER_UPDATES_KEY
from tests.fixtures.configuration_fixtures import get_detection_model_configuration
from tests.models.test_model_transfer import get_classifier_configuration, write_source_run

# Name of the local bucket, the folder of the served folder holding the published models
LOCAL_BUCKET_NAME = "local-bucket"

# Iteration of the first checkpoint of the classifier runs (write_source_run of tests/models/test_model_transfer.py)
FIRST_RUN_ITERATION = 3


class QuietRequestHandler(http.server.SimpleHTTPRequestHandler):
    """
    Serves the files of the local bucket without printing a line per request, so that the output captured by the
    tests holds only the messages of the code under test.
    """

    def log_message(self, format: str, *arguments: Any) -> None:
        """
        Drops the log line of a request.

        Args:
            format (str): The format of the log line.
            *arguments (Any): The values of the log line.
        """


@contextlib.contextmanager
def serve_folder(folder: Path) -> Iterator[str]:
    """
    Serves a folder over HTTP on a free local port for the duration of a test, standing for the public address of
    Google Cloud Storage, the buckets being the folders of the served folder.

    Args:
        folder (Path): The served folder.

    Yields:
        str: The address of the served folder, e.g. 'http://127.0.0.1:43210'.
    """
    server = http.server.ThreadingHTTPServer(server_address=("127.0.0.1", 0),
                                             RequestHandlerClass=functools.partial(QuietRequestHandler,
                                                                                   directory=str(folder)))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()


def write_classifier_run(run_folder: Path) -> Tuple[Dict[str, Any], ImageClassifier, ImageClassifier]:
    """
    Writes a trained image classifier run sharing the backbone of the detector of the tests, its checkpoint of
    FIRST_RUN_ITERATION holding a moving average of its weights that differs from its trained weights, so that the
    tests tell which of the two a published model holds.

    Args:
        run_folder (Path): The run folder.

    Returns:
        Tuple[Dict[str, Any], ImageClassifier, ImageClassifier]: The configuration of the run, its trained model and
            the model holding the moving average of its weights.
    """
    detection_configuration, device, dtype = get_detection_model_configuration()
    classifier_configuration = get_classifier_configuration(detection_configuration=detection_configuration)
    torch.manual_seed(seed=0)
    classifier = ImageClassifier(configuration=classifier_configuration, device=device, dtype=dtype)
    torch.manual_seed(seed=1)
    averaged_classifier = ImageClassifier(configuration=classifier_configuration, device=device, dtype=dtype)
    write_source_run(run_folder=run_folder, configuration=classifier_configuration, model=classifier,
                     averaged_model=averaged_classifier, class_names=["square", "circle"])
    return classifier_configuration, classifier, averaged_classifier


def save_later_checkpoint(run_folder: Path, model: torch.nn.Module, iteration: int) -> None:
    """
    Saves a later checkpoint of a run, as a training that went on, its moving average being the model itself, so that
    the tests publish a newer version of a model.

    Args:
        run_folder (Path): The run folder.
        model (torch.nn.Module): The model whose weights are saved.
        iteration (int): The iteration of the checkpoint, after FIRST_RUN_ITERATION.
    """
    save_checkpoint(weights_directory=run_folder / "Weights", iteration=iteration, model=model,
                    optimizer=torch.optim.Adam(params=model.parameters()), metadata={"task": "classification"},
                    exponential_moving_average_state={AVERAGED_MODEL_STATE_KEY: model.state_dict(),
                                                      NUMBER_UPDATES_KEY: iteration})


def publish_to_local_bucket(run_folder: Path, model_name: str, iteration: int, served_folder: Path) -> Dict[str, Any]:
    """
    Publishes a checkpoint of a run into the local bucket as the publication script uploads it, its files at
    '<bucket>/<name>/iteration_<n>/', and gives its manifest entry.

    Args:
        run_folder (Path): The trained run folder.
        model_name (str): The name of the published model.
        iteration (int): The published iteration.
        served_folder (Path): The served folder holding the local bucket.

    Returns:
        Dict[str, Any]: The manifest entry of the published model.
    """
    storage_folder = (served_folder / LOCAL_BUCKET_NAME /
                      get_model_storage_path(model_name=model_name, iteration=iteration))
    published_folder = build_published_folder(experiment_folder=run_folder, iteration=iteration,
                                              output_folder=storage_folder)
    return {"task": published_folder["task"], "run_name": run_folder.name,
            "source_experiment_folder": str(run_folder), "iteration": iteration,
            "weights": published_folder["weights"], "published": datetime.date.today().isoformat(),
            "files": published_folder["files"]}


def move_models_folder(monkeypatch: pytest.MonkeyPatch, repository_root: Path, storage_url: str,
                       bucket: str | None = LOCAL_BUCKET_NAME) -> Path:
    """
    Moves the published models folder of the repository into the temporary folder of a test, with an empty manifest
    naming the local bucket, and points the public storage address to the local server, so that the configuration
    loader, the trainings and the configuration check resolve, download and read the models of the test.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest fixture replacing the constants of the module.
        repository_root (Path): The folder standing for the repository root.
        storage_url (str): The address of the served folder (serve_folder).
        bucket (str | None): The bucket of the manifest, None for a manifest without bucket. Defaults to
            LOCAL_BUCKET_NAME.

    Returns:
        Path: The models folder, holding the manifest.
    """
    models_folder = repository_root / PRETRAINED_MODELS_FOLDER_NAME
    models_folder.mkdir(parents=True)
    write_manifest(manifest={"bucket": bucket, "models": {}}, manifest_path=models_folder / MANIFEST_FILE_NAME)
    monkeypatch.setattr(target=pretrained_models, name="REPOSITORY_ROOT", value=repository_root)
    monkeypatch.setattr(target=pretrained_models, name="PRETRAINED_MODELS_FOLDER", value=models_folder)
    monkeypatch.setattr(target=pretrained_models, name="MANIFEST_PATH", value=models_folder / MANIFEST_FILE_NAME)
    monkeypatch.setattr(target=pretrained_models, name="PUBLIC_STORAGE_URL", value=storage_url)
    monkeypatch.setattr(target=pretrained_models, name="FIRST_RETRY_WAIT_SECONDS", value=0.0)
    return models_folder


def list_models_folder(models_folder: Path) -> List[str]:
    """
    Lists what a models folder holds besides the lock files of the downloads ('.<name>.lock', kept so that two
    launches never lock different files), so that the tests see the staging and previous folders a download would
    leave.

    Args:
        models_folder (Path): The models folder.

    Returns:
        List[str]: The sorted names of its files and folders, the lock files left out.
    """
    return sorted(path.name for path in models_folder.iterdir() if not path.name.endswith(".lock"))


def copy_bucket_object(source_path: Path, served_folder: Path, object_url: str) -> None:
    """
    Copies a file to an object of the local bucket, as 'gcloud storage cp --no-clobber' uploads it, an existing object
    being kept.

    Args:
        source_path (Path): The uploaded file.
        served_folder (Path): The served folder holding the local bucket.
        object_url (str): The object, 'gs://<bucket>/<path>'.
    """
    object_path = served_folder / object_url.removeprefix("gs://")
    if object_path.exists():
        return
    object_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src=source_path, dst=object_path)
