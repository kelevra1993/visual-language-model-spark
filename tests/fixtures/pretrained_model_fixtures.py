"""
Fixtures of the tests of the published pretrained models (vision_training/models/pretrained_models.py and the
publication and download scripts of scripts/models/): a trained classifier run holding a moving average of its weights,
a local folder served over HTTP standing for the shared Google Drive folder and its public download address (a file
read by its Drive file identifier, a web page answered for an unknown identifier as Drive answers its sign-in page),
so that the downloads run without network, the publication of a run into that local folder with its manifest entry,
and the models folder of the repository moved into the temporary folder of a test.
"""

import contextlib
import datetime
import functools
import http.server
import shutil
import threading
import urllib.parse
import pytest
import torch

from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from vision_training.models import pretrained_models
from vision_training.models.classification.image_classifier import ImageClassifier
from vision_training.models.pretrained_models import (DRIVE_FILE_IDENTIFIER_KEY, MANIFEST_FILE_NAME,
                                                      PRETRAINED_MODELS_FOLDER_NAME, build_published_folder,
                                                      get_model_storage_path, write_manifest)
from vision_training.trainers.checkpointing import save_checkpoint
from vision_training.trainers.weight_averaging import AVERAGED_MODEL_STATE_KEY, NUMBER_UPDATES_KEY
from tests.fixtures.configuration_fixtures import get_detection_model_configuration
from tests.models.test_model_transfer import get_classifier_configuration, write_source_run

# Shared Drive folder of the tests, as rclone would name it, standing for the served folder; a file of the served folder
# has its path in it as Drive file identifier
LOCAL_DRIVE_FOLDER = "local_drive:Pretrained Models"

# Iteration of the first checkpoint of the classifier runs (write_source_run of tests/models/test_model_transfer.py)
FIRST_RUN_ITERATION = 3

# Page answered for an unknown file identifier, as Drive answers its sign-in page for a file that is not shared
SIGN_IN_PAGE = b"<html><head><title>Google Drive: Sign-in</title></head></html>"


class DriveRequestHandler(http.server.BaseHTTPRequestHandler):
    """
    Answers the public download address of Drive ('/download?id=<identifier>&export=download&confirm=t') from the
    served folder, the identifier being the path of the file in it, and the sign-in page of Drive for an unknown
    identifier, without printing a line per request, so that the output captured by the tests holds only the messages
    of the code under test.
    """

    def __init__(self, *arguments: Any, served_folder: Path) -> None:
        """
        Keeps the served folder, then answers the request.

        Args:
            *arguments (Any): The request, client address and server of BaseHTTPRequestHandler.
            served_folder (Path): The folder standing for the shared Drive folder.
        """
        self.served_folder = served_folder
        super().__init__(*arguments)

    def do_GET(self) -> None:
        """
        Answers a download: the bytes of the file named by the 'id' of the query, or the sign-in page.
        """
        parsed_url = urllib.parse.urlparse(url=self.path)
        identifiers = urllib.parse.parse_qs(qs=parsed_url.query).get("id", [""])
        file_path = self.served_folder / identifiers[0]
        found = parsed_url.path == "/download" and identifiers[0] != "" and file_path.is_file()
        body = file_path.read_bytes() if found else SIGN_IN_PAGE
        self.send_response(code=200)
        self.send_header(keyword="Content-Type", value="application/octet-stream" if found else "text/html")
        self.send_header(keyword="Content-Length", value=str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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
    Serves a folder over HTTP on a free local port for the duration of a test, standing for the public download address
    of Google Drive, its files being the files of the shared folder.

    Args:
        folder (Path): The served folder.

    Yields:
        str: The address of the server, e.g. 'http://127.0.0.1:43210'.
    """
    folder.mkdir(parents=True, exist_ok=True)
    server = http.server.ThreadingHTTPServer(server_address=("127.0.0.1", 0),
                                             RequestHandlerClass=functools.partial(DriveRequestHandler,
                                                                                   served_folder=folder))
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


def publish_to_local_drive(run_folder: Path, model_name: str, iteration: int, served_folder: Path) -> Dict[str, Any]:
    """
    Publishes a checkpoint of a run into the local Drive folder as the publication script uploads it, its files at
    '<task>/<name>/iteration_<n>/', and gives its manifest entry, the Drive file identifier of every file being its path
    in the served folder.

    Args:
        run_folder (Path): The trained run folder.
        model_name (str): The name of the published model.
        iteration (int): The published iteration.
        served_folder (Path): The served folder standing for the shared Drive folder.

    Returns:
        Dict[str, Any]: The manifest entry of the published model.
    """
    # Built aside, then moved to the version folder of its task, read from its checkpoint
    building_folder = served_folder / ".building"
    published_folder = build_published_folder(experiment_folder=run_folder, iteration=iteration,
                                              output_folder=building_folder)
    storage_path = get_model_storage_path(task=published_folder["task"], model_name=model_name, iteration=iteration)
    (served_folder / storage_path).parent.mkdir(parents=True, exist_ok=True)
    building_folder.rename(target=served_folder / storage_path)
    files = {relative_path: {**file_description, DRIVE_FILE_IDENTIFIER_KEY: f"{storage_path}/{relative_path}"}
             for relative_path, file_description in published_folder["files"].items()}
    return {"task": published_folder["task"], "run_name": run_folder.name,
            "source_experiment_folder": str(run_folder), "iteration": iteration,
            "weights": published_folder["weights"], "published": datetime.date.today().isoformat(), "files": files}


def move_models_folder(monkeypatch: pytest.MonkeyPatch, repository_root: Path, storage_url: str,
                       drive_folder: str | None = LOCAL_DRIVE_FOLDER) -> Path:
    """
    Moves the published models folder of the repository into the temporary folder of a test, with an empty manifest
    naming the local Drive folder, and points the public download address to the local server, so that the
    configuration loader, the trainings and the configuration check resolve, download and read the models of the test.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest fixture replacing the constants of the module.
        repository_root (Path): The folder standing for the repository root.
        storage_url (str): The address of the server (serve_folder).
        drive_folder (str | None): The Drive folder of the manifest, None for a manifest without Drive folder. Defaults
            to LOCAL_DRIVE_FOLDER.

    Returns:
        Path: The models folder, holding the manifest.
    """
    models_folder = repository_root / PRETRAINED_MODELS_FOLDER_NAME
    models_folder.mkdir(parents=True)
    write_manifest(manifest={"drive_folder": drive_folder, "drive_folder_url": None, "models": {}},
                   manifest_path=models_folder / MANIFEST_FILE_NAME)
    monkeypatch.setattr(target=pretrained_models, name="REPOSITORY_ROOT", value=repository_root)
    monkeypatch.setattr(target=pretrained_models, name="PRETRAINED_MODELS_FOLDER", value=models_folder)
    monkeypatch.setattr(target=pretrained_models, name="MANIFEST_PATH", value=models_folder / MANIFEST_FILE_NAME)
    monkeypatch.setattr(target=pretrained_models, name="PUBLIC_DOWNLOAD_URL", value=f"{storage_url}/download")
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


def map_drive_path(remote_path: str, served_folder: Path) -> Path:
    """
    Gives the file or folder of the served folder that an rclone path inside the local Drive folder names, for the
    stand-in of rclone of the publication tests.

    Args:
        remote_path (str): The rclone path, '<LOCAL_DRIVE_FOLDER>/<path>' or LOCAL_DRIVE_FOLDER itself.
        served_folder (Path): The served folder standing for the shared Drive folder.

    Returns:
        Path: The local path.

    Raises:
        ValueError: If the path is outside the local Drive folder.
    """
    if remote_path != LOCAL_DRIVE_FOLDER and not remote_path.startswith(f"{LOCAL_DRIVE_FOLDER}/"):
        raise ValueError(f"Expected a path inside {LOCAL_DRIVE_FOLDER}, got {remote_path}.")
    return served_folder / remote_path.removeprefix(LOCAL_DRIVE_FOLDER).lstrip("/")


def copy_drive_file(source_path: Path, served_folder: Path, remote_path: str) -> None:
    """
    Copies a file into the local Drive folder, as 'rclone copyto --checksum' uploads it, an existing file with the same
    content being kept and any other replaced.

    Args:
        source_path (Path): The uploaded file.
        served_folder (Path): The served folder standing for the shared Drive folder.
        remote_path (str): The rclone path of the uploaded file.
    """
    file_path = map_drive_path(remote_path=remote_path, served_folder=served_folder)
    if file_path.is_file() and file_path.read_bytes() == source_path.read_bytes():
        return
    file_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src=source_path, dst=file_path)
