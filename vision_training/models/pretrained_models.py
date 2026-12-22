"""
Pretrained models shared with the users of the repository: the last checkpoint of a trained run (its moving average of
the weights when it keeps one), published by scripts/models/publish_pretrained_model.py to a Google Drive folder shared
with anyone who has its link (one subfolder per task), and downloaded without account into the git-ignored
'pretrained_models/<name>/' folder of the repository by scripts/models/download_pretrained_models.py, or automatically
when a new training or the configuration check (--check_paths) reads it. A published model is a trimmed run folder, so
that the transfer between runs (vision_training/models/model_transfer.py) reads it as any run: its
'training_configuration.yaml', the record of its data (without the image lists of its splits) and label dictionary, and
one checkpoint holding only its weights with the checkpoint registry. The tracked 'pretrained_models/manifest.json'
names the shared Drive folder and, for every model, the published iteration and the size, SHA-256 and Drive file
identifier of its files, so that every download is checked and a model published again replaces the copy of a user at
their next launch.
"""

import difflib
import fcntl
import hashlib
import json
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import torch

from pathlib import Path
from tqdm import tqdm
from typing import Any, Dict, List, Optional, Tuple

from vision_training.data.data_record import DATA_RECORD_FILE_NAME
from vision_training.data.label_mapping import RUN_LABEL_DICTIONARY_FILE_NAME
from vision_training.trainers.checkpointing import (CHECKPOINT_REGISTRY_NAME, EXPONENTIAL_MOVING_AVERAGE_STATE_KEY,
                                                    GRAM_TEACHER_STATE_KEY, find_non_finite_tensors,
                                                    get_checkpoint_file, update_checkpoint_registry)
from vision_training.trainers.weight_averaging import AVERAGED_MODEL_STATE_KEY
from vision_training.utilities.os_utilities import format_path_link, print_color

# Root folder of the repository, from which the paths 'pretrained_models/<name>' of the configurations are resolved,
# and the git-ignored folder of the downloaded models with its tracked manifest
REPOSITORY_ROOT = Path(__file__).absolute().parents[2]
PRETRAINED_MODELS_FOLDER_NAME = "pretrained_models"
PRETRAINED_MODELS_FOLDER = REPOSITORY_ROOT / PRETRAINED_MODELS_FOLDER_NAME
MANIFEST_FILE_NAME = "manifest.json"
MANIFEST_PATH = PRETRAINED_MODELS_FOLDER / MANIFEST_FILE_NAME

# Record written into a downloaded model folder, the manifest entry it was downloaded from, compared with the manifest
# at every launch so that a model published again is downloaded again
PUBLICATION_RECORD_NAME = "publication.json"

# Key of the run folder a model was published from in its manifest entry, written under a root of the .env of the owner
# ('${EXPERIMENTS_ROOT}/...'): rewriting it changes no file of the model, so it never makes a download outdated
SOURCE_FOLDER_KEY = "source_experiment_folder"

# Key of a published checkpoint naming the weights it holds, "averaged" (the moving average of the weights of the run)
# or "trained"
PUBLISHED_WEIGHTS_KEY = "published_weights"

# Files of the run folder kept in a published model, those the transfer reads, a missing one being left out
PUBLISHED_RUN_FILE_NAMES = ["training_configuration.yaml", DATA_RECORD_FILE_NAME, RUN_LABEL_DICTIONARY_FILE_NAME]

# Entries of the record of the data of a run left out of a published model: the image list of every split, which the
# transfer never reads and which weighs about a gigabyte for the 18.9 million images of ImageNet
RECORD_SPLITS_KEY = "splits"
SPLIT_IMAGES_KEY = "images"

# Keys of the manifest: the shared Drive folder as rclone names it on the machine of the publisher (null until the first
# publication), its public link, and the published models
MANIFEST_KEYS = ["drive_folder", "drive_folder_url", "models"]

# Public download address of the Google Drive files shared with anyone who has their link, read over HTTPS without
# account, 'confirm=t' skipping the virus scan page Drive shows before the files it cannot scan (above 100 megabytes)
PUBLIC_DOWNLOAD_URL = "https://drive.usercontent.google.com/download"

# Key of the Drive file identifier of every file of a manifest entry, from which the file is downloaded
DRIVE_FILE_IDENTIFIER_KEY = "drive_file_id"

# Model names: lowercase words of letters and digits joined by dashes, e.g. 'imagenet-classification-small'
MODEL_NAME_PATTERN = re.compile(pattern=r"[a-z0-9]+(-[a-z0-9]+)*")

# Download attempts of a file before giving up, the wait before an attempt doubling from the first one, and the size of
# the chunks read from the network
DOWNLOAD_ATTEMPTS = 3
FIRST_RETRY_WAIT_SECONDS = 2.0
DOWNLOAD_CHUNK_BYTES = 1 << 20
DOWNLOAD_TIMEOUT_SECONDS = 60.0


def resolve_pretrained_path(experiment_folder: str) -> str:
    """
    Resolves the source run of a 'pretrained.experiment_folder' setting for the configuration loader: a path starting
    with 'pretrained_models/' names a published model and is taken from the root of the repository, whatever the
    folder the program runs from, so that the tracked configurations name the shared models on every machine. Every
    other path is kept as written.

    Args:
        experiment_folder (str): The 'experiment_folder' of a 'pretrained' block.

    Returns:
        str: The absolute path of a published model, the setting unchanged otherwise.
    """
    folder_path = Path(experiment_folder)
    if not folder_path.is_absolute() and folder_path.parts and folder_path.parts[0] == PRETRAINED_MODELS_FOLDER_NAME:
        return str(REPOSITORY_ROOT / folder_path)
    return experiment_folder


def read_manifest(manifest_path: Path) -> Dict[str, Any]:
    """
    Reads the manifest of the published models, the source of every download and of the publication script: the
    'drive_folder' holding them as rclone names it on the machine of the publisher (None until it is set), its public
    'drive_folder_url' (None until the first publication shares it) and the 'models' keyed by name.

    Args:
        manifest_path (Path): The manifest file, MANIFEST_PATH in the repository.

    Returns:
        Dict[str, Any]: The manifest.

    Raises:
        ValueError: If the file does not hold exactly the keys of MANIFEST_KEYS, 'models' being a mapping.
    """
    manifest = json.loads(s=manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or sorted(manifest) != sorted(MANIFEST_KEYS) or \
            not isinstance(manifest["models"], dict):
        raise ValueError(f"{manifest_path} must hold a 'drive_folder' (null or an rclone path such as "
                         f"'google_drive:Pretrained Models'), a 'drive_folder_url' (null or a link) and a 'models' "
                         f"mapping.")
    return manifest


def write_manifest(manifest: Dict[str, Any], manifest_path: Path) -> None:
    """
    Writes the manifest of the published models after a publication, the models sorted by name and indented, so that
    a publication changes only the lines of its model in the tracked file.

    Args:
        manifest (Dict[str, Any]): The manifest, with the keys of MANIFEST_KEYS.
        manifest_path (Path): The manifest file.
    """
    sorted_models = {model_name: manifest["models"][model_name] for model_name in sorted(manifest["models"])}
    sorted_manifest = {"drive_folder": manifest["drive_folder"], "drive_folder_url": manifest["drive_folder_url"],
                       "models": sorted_models}
    manifest_path.write_text(data=json.dumps(obj=sorted_manifest, indent=4) + "\n", encoding="utf-8")


def compute_file_sha256(file_path: Path) -> str:
    """
    Computes the SHA-256 of a file of a published model, recorded in the manifest at its publication and checked after
    every download.

    Args:
        file_path (Path): The file.

    Returns:
        str: The hexadecimal digest.
    """
    with open(file=file_path, mode="rb") as opened_file:
        return hashlib.file_digest(opened_file, "sha256").hexdigest()


def select_published_weights(checkpoint: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], str]:
    """
    Chooses the weights of a checkpoint that a publication shares: the moving average of the weights when the run kept
    one, its trained weights otherwise, whatever their scores, the longest trainings being expected to end on their
    best weights.

    Args:
        checkpoint (Dict[str, Any]): The checkpoint of the run, as the trainers save it.

    Returns:
        Tuple[Dict[str, torch.Tensor], str]: The model state, and "averaged" or "trained".
    """
    if EXPONENTIAL_MOVING_AVERAGE_STATE_KEY in checkpoint:
        return checkpoint[EXPONENTIAL_MOVING_AVERAGE_STATE_KEY][AVERAGED_MODEL_STATE_KEY], "averaged"
    return checkpoint["model_state"], "trained"


def build_published_checkpoint(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """
    Trims a checkpoint of a run to what a published model needs: its chosen weights as 'model_state' (see
    select_published_weights), named under PUBLISHED_WEIGHTS_KEY, and the values stored with them (iteration, task,
    run name, loaded backbone blocks...), without the optimizer state, the second copy of the weights and the Gram
    teacher of a DINO run, about a quarter of the training checkpoint.

    Args:
        checkpoint (Dict[str, Any]): The checkpoint of the run.

    Returns:
        Dict[str, Any]: The published checkpoint.

    Raises:
        ValueError: If the chosen weights hold NaN or infinite values.
    """
    model_state, published_weights = select_published_weights(checkpoint=checkpoint)
    non_finite_names = find_non_finite_tensors(state_dictionary=model_state)
    if non_finite_names:
        raise ValueError(f"The {published_weights} weights of iteration {checkpoint['iteration']} hold NaN or infinite "
                         f"values (in {', '.join(non_finite_names[:5])}), they are not published.")

    # Every stored value but the optimizer state, the moving average and the Gram teacher, which only a resumed
    # training reads, the chosen weights replacing the trained ones
    published_checkpoint = {key: value for key, value in checkpoint.items()
                            if key not in ["optimizer_state", EXPONENTIAL_MOVING_AVERAGE_STATE_KEY,
                                           GRAM_TEACHER_STATE_KEY]}
    published_checkpoint.update({"model_state": model_state, PUBLISHED_WEIGHTS_KEY: published_weights})
    return published_checkpoint


def list_folder_files(folder: Path) -> Dict[str, Dict[str, Any]]:
    """
    Describes the files of a published model folder for its manifest entry: the size and SHA-256 of every file, keyed
    by its path relative to the folder, the publication record left out.

    Args:
        folder (Path): The published model folder.

    Returns:
        Dict[str, Dict[str, Any]]: The 'bytes' and 'sha256' of every file, in path order.
    """
    return {file_path.relative_to(folder).as_posix(): {"bytes": file_path.stat().st_size,
                                                       "sha256": compute_file_sha256(file_path=file_path)}
            for file_path in sorted(folder.rglob(pattern="*"))
            if file_path.is_file() and file_path.name != PUBLICATION_RECORD_NAME}


def write_published_data_record(source_path: Path, destination_path: Path) -> None:
    """
    Writes the record of the data of a published model ('data.json'): the record of its run without the image list of
    every split, so that the users download the classes the transfer reads (read_source_class_names and
    read_source_keypoint_channels of model_transfer.py) and the size and labels fingerprint of every split, not the
    file names of every training image.

    Args:
        source_path (Path): The record of the data of the run.
        destination_path (Path): The record of the published model.
    """
    # The records written before the splits or their images were recorded have none to leave out
    data_record = json.loads(s=source_path.read_text(encoding="utf-8"))
    for split_record in data_record.get(RECORD_SPLITS_KEY, {}).values():
        split_record.pop(SPLIT_IMAGES_KEY, None)
    destination_path.write_text(data=json.dumps(obj=data_record, indent=2), encoding="utf-8")


def build_published_folder(experiment_folder: Path, iteration: int, output_folder: Path) -> Dict[str, Any]:
    """
    Builds the folder of a published model from a checkpoint of a trained run, for the publication script: the files
    the transfer reads (PUBLISHED_RUN_FILE_NAMES) copied as they are, the record of the data without its image lists
    (write_published_data_record), the trimmed checkpoint
    (build_published_checkpoint) saved where the trainers save it with a registry naming it alone, so that
    'pretrained.iteration: null' finds it, then read back and compared tensor by tensor with the chosen weights.

    Args:
        experiment_folder (Path): The trained run folder.
        iteration (int): The published checkpoint iteration.
        output_folder (Path): The new folder of the published model, which must not exist.

    Returns:
        Dict[str, Any]: The 'iteration', the 'task' of the run (stored in its checkpoints by the trainers), the
            'weights' ("averaged" or "trained") and the 'files' of the folder (list_folder_files).

    Raises:
        FileExistsError: If the output folder exists.
        FileNotFoundError: If the run has no 'training_configuration.yaml' or no checkpoint at the iteration.
        ValueError: If the chosen weights hold NaN or infinite values, or if the saved checkpoint differs from them.
    """
    if output_folder.exists():
        raise FileExistsError(f"The published model folder already exists: {format_path_link(path=output_folder)}")
    if not (experiment_folder / "training_configuration.yaml").is_file():
        raise FileNotFoundError(f"No 'training_configuration.yaml' in the run: "
                                f"{format_path_link(path=experiment_folder)}")
    source_checkpoint_path = get_checkpoint_file(weights_directory=experiment_folder / "Weights", iteration=iteration)
    if not source_checkpoint_path.is_file():
        raise FileNotFoundError(f"No checkpoint of iteration {iteration}: "
                                f"{format_path_link(path=source_checkpoint_path)}")

    # Files of the run read by the transfer, a run without data record or label dictionary keeping none, the record of
    # the data written without its image lists
    output_folder.mkdir(parents=True)
    for file_name in PUBLISHED_RUN_FILE_NAMES:
        if not (experiment_folder / file_name).is_file():
            continue
        if file_name == DATA_RECORD_FILE_NAME:
            write_published_data_record(source_path=experiment_folder / file_name,
                                        destination_path=output_folder / file_name)
        else:
            shutil.copy2(src=experiment_folder / file_name, dst=output_folder / file_name)

    # Trimmed checkpoint saved where the trainers save it, with a registry naming it as the last one
    checkpoint = torch.load(f=source_checkpoint_path, map_location="cpu", weights_only=True)
    published_checkpoint = build_published_checkpoint(checkpoint=checkpoint)
    published_checkpoint_path = get_checkpoint_file(weights_directory=output_folder / "Weights", iteration=iteration)
    published_checkpoint_path.parent.mkdir(parents=True)
    torch.save(obj=published_checkpoint, f=published_checkpoint_path)
    update_checkpoint_registry(weights_directory=output_folder / "Weights", iteration=iteration)

    # The saved weights read back must be the chosen ones, tensor by tensor
    saved_state = torch.load(f=published_checkpoint_path, map_location="cpu", weights_only=True)["model_state"]
    chosen_state = published_checkpoint["model_state"]
    if set(saved_state) != set(chosen_state) or not all(torch.equal(input=saved_state[tensor_name],
                                                                    other=chosen_state[tensor_name])
                                                        for tensor_name in chosen_state):
        raise ValueError(f"The saved weights differ from the published ones: "
                         f"{format_path_link(path=published_checkpoint_path)}")
    return {"iteration": iteration, "task": published_checkpoint["task"],
            "weights": published_checkpoint[PUBLISHED_WEIGHTS_KEY], "files": list_folder_files(folder=output_folder)}


def get_model_storage_path(task: str, model_name: str, iteration: int) -> str:
    """
    Gives the folder of a published model version inside the shared Drive folder: one subfolder per task, then one per
    model and published iteration, so that a model published again never replaces the files an older commit of the
    repository still downloads.

    Args:
        task (str): The task of the model, e.g. 'classification' or 'object_detection'.
        model_name (str): The name of the model.
        iteration (int): The published iteration.

    Returns:
        str: The folder, '<task>/<name>/iteration_<iteration>'.
    """
    return f"{task}/{model_name}/iteration_{iteration}"


def build_download_url(download_url: str, file_identifier: str) -> str:
    """
    Gives the public address of one file of a published model, from its Drive file identifier, the file being
    readable by anyone because the shared folder holding it is.

    Args:
        download_url (str): The public download address of Drive files, PUBLIC_DOWNLOAD_URL.
        file_identifier (str): The Drive file identifier recorded in the manifest.

    Returns:
        str: The address of the file.
    """
    query = urllib.parse.urlencode(query={"id": file_identifier, "export": "download", "confirm": "t"})
    return f"{download_url}?{query}"


def download_file(url: str, destination: Path, expected_bytes: int, expected_sha256: str) -> None:
    """
    Downloads one file of a published model and checks it, for download_pretrained_model: the bytes are written to a
    '.partial' file shown with a progress bar in megabytes, then compared with the size and SHA-256 of the manifest,
    the file being renamed to its destination only when both match. A web page answered instead of the file (the
    sign-in page of a file that is not shared, or the page of a file whose daily download quota is reached) is told as
    such. A network error, a web page or a mismatch is retried DOWNLOAD_ATTEMPTS times, waiting longer before each
    attempt.

    Args:
        url (str): The address of the file.
        destination (Path): The path of the downloaded file.
        expected_bytes (int): The size recorded in the manifest.
        expected_sha256 (str): The SHA-256 recorded in the manifest.

    Raises:
        ValueError: If the last attempt still gives a web page, or another size or SHA-256 than the manifest.
        urllib.error.URLError: If the last attempt fails on the network.
    """
    partial_path = destination.with_name(destination.name + ".partial")
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt_index in range(DOWNLOAD_ATTEMPTS):
        # Wait longer before every new attempt
        if attempt_index > 0:
            time.sleep(FIRST_RETRY_WAIT_SECONDS * 2 ** (attempt_index - 1))
        try:
            # Stream the file to the partial file, the progress counted in megabytes, a web page being refused
            with urllib.request.urlopen(url=url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response, \
                    open(file=partial_path, mode="wb") as partial_file, \
                    tqdm(total=expected_bytes / 1e6, desc=f"  {destination.name}", leave=False,
                         bar_format="{desc}: {percentage:3.0f}% {n:.1f}/{total:.1f} Megabytes") as progress_bar:
                if response.headers.get_content_type() == "text/html":
                    raise ValueError(f"Google Drive answered a web page instead of {destination.name} ({url}): the "
                                     f"file is not shared with anyone who has the link, or its daily download quota "
                                     f"is reached (try again later).")
                while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                    partial_file.write(chunk)
                    progress_bar.update(len(chunk) / 1e6)

            # The file is kept only when its size and digest are those of the manifest
            downloaded_bytes = partial_path.stat().st_size
            downloaded_sha256 = compute_file_sha256(file_path=partial_path)
            if downloaded_bytes != expected_bytes or downloaded_sha256 != expected_sha256:
                raise ValueError(f"{url} gave {downloaded_bytes} bytes of SHA-256 {downloaded_sha256}, the manifest "
                                 f"expects {expected_bytes} bytes of SHA-256 {expected_sha256}.")
            partial_path.replace(target=destination)
            return
        except (urllib.error.URLError, OSError, ValueError) as download_error:
            partial_path.unlink(missing_ok=True)
            if attempt_index == DOWNLOAD_ATTEMPTS - 1:
                raise
            print_color(color="yellow", output=f"Download attempt {attempt_index + 1} of {DOWNLOAD_ATTEMPTS} failed, "
                                               f"retrying: {download_error}", indent=1)


def count_model_bytes(model_entry: Dict[str, Any]) -> int:
    """
    Counts the bytes of the files of a published model, written in the tables of the scripts and the README of the
    published models.

    Args:
        model_entry (Dict[str, Any]): The manifest entry of the model.

    Returns:
        int: The total size of its files.
    """
    return sum(file_description["bytes"] for file_description in model_entry["files"].values())


def download_pretrained_model(model_name: str, manifest: Dict[str, Any], models_folder: Path,
                              download_url: Optional[str] = None) -> Path:
    """
    Downloads a published model into '<models_folder>/<name>/': every file of its manifest entry is downloaded from its
    Drive file identifier and checked (download_file) into a hidden staging folder, the manifest entry is recorded in
    it (PUBLICATION_RECORD_NAME), then the staging folder replaces the previous copy, so that a failed download never
    leaves a model folder half written and keeps the previous copy.

    Args:
        model_name (str): The name of the model, a key of the manifest 'models'.
        manifest (Dict[str, Any]): The manifest of the published models.
        models_folder (Path): The folder of the downloaded models, PRETRAINED_MODELS_FOLDER in the repository.
        download_url (Optional[str]): The public download address of Drive files, None for PUBLIC_DOWNLOAD_URL.
            Defaults to None.

    Returns:
        Path: The folder of the downloaded model.

    Raises:
        ValueError: If a file of the entry has no Drive file identifier, or if a downloaded file differs from the
            manifest.
        urllib.error.URLError: If a file cannot be downloaded.
    """
    model_entry = manifest["models"][model_name]
    missing_identifiers = [relative_path for relative_path, file_description in model_entry["files"].items()
                           if DRIVE_FILE_IDENTIFIER_KEY not in file_description]
    if missing_identifiers:
        raise ValueError(f"The manifest entry of {model_name} gives no Drive file identifier for "
                         f"{', '.join(missing_identifiers)}: publish it again with "
                         f"scripts/models/publish_pretrained_model.py.")
    model_folder = models_folder / model_name
    staging_folder = models_folder / f".{model_name}.download"
    previous_folder = models_folder / f".{model_name}.previous"
    shutil.rmtree(path=staging_folder, ignore_errors=True)
    model_megabytes = count_model_bytes(model_entry=model_entry) / 1e6
    print_color(color="blue", output=f"Downloading The Pretrained Model {model_name} (published "
                                     f"{model_entry['published']}, {model_megabytes:.1f} Megabytes) Into : "
                                     f"{format_path_link(path=model_folder)}")

    # Every file checked against the manifest in the staging folder, removed on failure
    try:
        for relative_path, file_description in model_entry["files"].items():
            download_file(url=build_download_url(download_url=PUBLIC_DOWNLOAD_URL if download_url is None
                                                 else download_url,
                                                 file_identifier=file_description[DRIVE_FILE_IDENTIFIER_KEY]),
                          destination=staging_folder / relative_path, expected_bytes=file_description["bytes"],
                          expected_sha256=file_description["sha256"])
        (staging_folder / PUBLICATION_RECORD_NAME).write_text(data=json.dumps(obj=model_entry, indent=4) + "\n",
                                                              encoding="utf-8")
    except Exception:
        shutil.rmtree(path=staging_folder, ignore_errors=True)
        raise

    # The checked staging folder replaces the previous copy
    shutil.rmtree(path=previous_folder, ignore_errors=True)
    if model_folder.exists():
        model_folder.rename(target=previous_folder)
    staging_folder.rename(target=model_folder)
    shutil.rmtree(path=previous_folder, ignore_errors=True)
    return model_folder


def is_model_up_to_date(model_folder: Path, model_entry: Dict[str, Any]) -> bool:
    """
    Tells whether a downloaded model is the version of the manifest, without reading its weights, checked at every
    launch: its publication record must be the manifest entry, the way the manifest writes the run folder it comes from
    aside (SOURCE_FOLDER_KEY, which changes no file), and every file must have its recorded size.

    Args:
        model_folder (Path): The folder of the downloaded model.
        model_entry (Dict[str, Any]): The manifest entry of the model.

    Returns:
        bool: True when the folder holds the published version.
    """
    record_path = model_folder / PUBLICATION_RECORD_NAME
    if not record_path.is_file():
        return False
    publication_record = json.loads(s=record_path.read_text(encoding="utf-8"))
    if {key: value for key, value in publication_record.items() if key != SOURCE_FOLDER_KEY} != \
            {key: value for key, value in model_entry.items() if key != SOURCE_FOLDER_KEY}:
        return False
    return all((model_folder / relative_path).is_file() and
               (model_folder / relative_path).stat().st_size == file_description["bytes"]
               for relative_path, file_description in model_entry["files"].items())


def describe_unknown_model(model_name: str, manifest: Dict[str, Any]) -> str:
    """
    Explains that a name is not a published model, for a configuration or a download command holding a typo: the
    closest published names, then every published name.

    Args:
        model_name (str): The unknown name.
        manifest (Dict[str, Any]): The manifest of the published models.

    Returns:
        str: The message.
    """
    close_names = difflib.get_close_matches(word=model_name, possibilities=list(manifest["models"]))
    published_names = ", ".join(sorted(manifest["models"])) or "none yet"
    return (f"'{model_name}' is not a published pretrained model"
            f"{' (did you mean ' + ', '.join(close_names) + '?)' if close_names else ''}; published models: "
            f"{published_names}.")


def ensure_pretrained_model(model_folder: Path, manifest: Dict[str, Any], models_folder: Path,
                            download_url: Optional[str] = None) -> bool:
    """
    Makes a published model available before a new training or the configuration check reads it: a folder of the
    models folder named in the manifest is downloaded when it is missing or holds another version than the manifest,
    after a 'git pull' bringing a model published again. A folder of the models folder that the manifest does not name
    is used as it is when it exists (a model built by the publication script before its upload), and refused
    otherwise with the published names. A folder elsewhere is a run of this machine, left to the transfer. The check
    and the download hold a lock on '.<name>.lock' in the models folder, so that two trainings launched together
    download a model once.

    Args:
        model_folder (Path): The 'pretrained.experiment_folder' of a section, resolved (resolve_pretrained_path).
        manifest (Dict[str, Any]): The manifest of the published models.
        models_folder (Path): The folder of the downloaded models.
        download_url (Optional[str]): The public download address of Drive files, None for PUBLIC_DOWNLOAD_URL.
            Defaults to None.

    Returns:
        bool: True when the model was downloaded.

    Raises:
        FileNotFoundError: If the folder is in the models folder, missing and not published, naming the closest
            published names.
        ValueError: If the manifest entry lacks a Drive file identifier, or if a downloaded file differs from the
            manifest.
        urllib.error.URLError: If a file cannot be downloaded.
    """
    if model_folder.parent != models_folder:
        return False
    model_name = model_folder.name

    # A model the manifest does not name is used as built locally, or refused with the published names
    if model_name not in manifest["models"]:
        if model_folder.is_dir():
            return False
        raise FileNotFoundError(describe_unknown_model(model_name=model_name, manifest=manifest))

    # The published version, downloaded unless the folder already holds it, one launch at a time per model: a training
    # started at the same time waits for the download and then finds the model up to date
    model_entry = manifest["models"][model_name]
    with open(file=models_folder / f".{model_name}.lock", mode="w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if is_model_up_to_date(model_folder=model_folder, model_entry=model_entry):
            return False
        download_pretrained_model(model_name=model_name, manifest=manifest, models_folder=models_folder,
                                  download_url=download_url)
        return True


def ensure_pretrained_models(experiment_folders: List[Optional[str]]) -> List[str]:
    """
    Downloads the published models named by the 'pretrained.experiment_folder' settings of a new training
    (BaseTrainer.initialise_pretrained_components) or of a configuration checked with --check_paths, missing or older
    than the manifest of the repository, so that a newcomer only launches the training.

    Args:
        experiment_folders (List[Optional[str]]): The resolved 'pretrained.experiment_folder' of every section, None for
            the components trained from random weights.

    Returns:
        List[str]: The names of the downloaded models.

    Raises:
        FileNotFoundError: If a folder of the models folder is neither published nor built locally.
        ValueError: If a manifest entry lacks a Drive file identifier, or if a downloaded file differs from the
            manifest.
        urllib.error.URLError: If a file cannot be downloaded.
    """
    # Only the folders of the models folder are published models, the other source runs being runs of this machine
    model_folders = sorted({Path(experiment_folder) for experiment_folder in experiment_folders
                            if experiment_folder is not None and
                            Path(experiment_folder).parent == PRETRAINED_MODELS_FOLDER})
    if not model_folders:
        return []
    manifest = read_manifest(manifest_path=MANIFEST_PATH)
    return [model_folder.name for model_folder in model_folders
            if ensure_pretrained_model(model_folder=model_folder, manifest=manifest,
                                       models_folder=PRETRAINED_MODELS_FOLDER)]
