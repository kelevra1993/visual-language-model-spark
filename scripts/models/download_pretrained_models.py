"""
Download of the pretrained models shared with the users of the repository, for a newcomer or a machine that will
train offline: the models named in the tracked 'pretrained_models/manifest.json' (every one by default) are downloaded
over public HTTPS from the bucket of the manifest into the git-ignored 'pretrained_models/<name>/' folders, each file
checked against its size and SHA-256, a model already holding its published version being left as it is
(ensure_pretrained_model of vision_training/models/pretrained_models.py, also called by a new training). With --list,
the published models are listed with their state on this machine. The models are published by
scripts/models/publish_pretrained_model.py.
"""

import argparse
import sys
import urllib.error

from pathlib import Path
from typing import Any, Dict, List, Optional

from vision_training.core.contracts import EvaluationTable
from vision_training.evaluation.report_formatting import build_table_renderables, print_report
from vision_training.models.pretrained_models import (MANIFEST_FILE_NAME, PRETRAINED_MODELS_FOLDER,
                                                      PRETRAINED_MODELS_FOLDER_NAME, count_model_bytes,
                                                      describe_unknown_model, ensure_pretrained_model,
                                                      get_storage_base_url, is_model_up_to_date, read_manifest)
from vision_training.trainers.metric_tracking import MetricTracker
from vision_training.utilities.os_utilities import format_path_link, print_color


def parse_download_arguments(arguments: List[str]) -> argparse.Namespace:
    """
    Reads the models to download from the command line of the script: none to download every published model, some
    names, or the listing of the published models.

    Args:
        arguments (List[str]): The command line arguments, without the script name.

    Returns:
        argparse.Namespace: The arguments of download_pretrained_models.

    Raises:
        SystemExit: After printing the usage and the error when '--models' is given without a name.
    """
    # The description and the examples keep their line breaks, argparse wrapping the help of every argument
    parser = argparse.ArgumentParser(
        prog="uv run python -m scripts.models.download_pretrained_models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=f"Downloads the pretrained models of the repository into {PRETRAINED_MODELS_FOLDER_NAME}/, every\n"
                    f"published model by default.",
        epilog="Examples:\n"
               "  uv run python -m scripts.models.download_pretrained_models\n"
               "  uv run python -m scripts.models.download_pretrained_models --models imagenet-classification-small\n"
               "  uv run python -m scripts.models.download_pretrained_models --list")
    parser.add_argument("--models", type=str, nargs="+", default=None,
                        help="Names of the models to download (default: every published model).")
    parser.add_argument("--list", action="store_true",
                        help="List the published models and whether this machine holds them, without downloading.")
    return parser.parse_args(args=arguments)


def describe_model_state(model_folder: Path, model_entry: Dict[str, Any]) -> str:
    """
    Tells the state of a published model on this machine, for the listing: downloaded at its published version,
    downloaded at an older version (downloaded again at the next training), or missing.

    Args:
        model_folder (Path): The folder of the model, '<models folder>/<name>'.
        model_entry (Dict[str, Any]): The manifest entry of the model.

    Returns:
        str: "Up To Date", "Outdated" or "Missing".
    """
    if is_model_up_to_date(model_folder=model_folder, model_entry=model_entry):
        return "Up To Date"
    return "Outdated" if model_folder.is_dir() else "Missing"


def build_models_table(manifest: Dict[str, Any], models_folder: Path) -> EvaluationTable:
    """
    Lays out the published models for the listing: their name, task, published iteration and weights, size and state
    on this machine.

    Args:
        manifest (Dict[str, Any]): The manifest of the published models.
        models_folder (Path): The folder of the downloaded models.

    Returns:
        EvaluationTable: The table, in the layout of the evaluation reports.
    """
    rows = [[model_name, model_entry["task"], MetricTracker.format_grouped_number(value=model_entry["iteration"]),
             model_entry["weights"], f"{count_model_bytes(model_entry=model_entry) / 1e6:.1f}",
             describe_model_state(model_folder=models_folder / model_name, model_entry=model_entry)]
            for model_name, model_entry in sorted(manifest["models"].items())]
    return {"title": "Published Pretrained Models",
            "columns": ["Name", "Task", "Iteration", "Weights", "Megabytes", "On This Machine"],
            "rows": rows, "sort_column": None, "per_class": False, "percent_columns": [],
            "legend": "Weights: 'averaged' for the moving average of the weights of the run, 'trained' otherwise. An "
                      "outdated model is downloaded again by the next training that uses it."}


def download_pretrained_models(model_names: Optional[List[str]], list_only: bool, models_folder: Path) -> int:
    """
    Downloads the published models, the entry point of the script: the names given (every published model when None)
    are checked against the manifest, then every model missing or older than the manifest is downloaded and checked,
    the next models still being downloaded after a failure, so that one call reports every problem. With list_only the
    published models are listed instead.

    Args:
        model_names (Optional[List[str]]): The names of the models to download, None for every published model.
        list_only (bool): Whether to list the models instead of downloading them.
        models_folder (Path): The folder of the pretrained models, holding the manifest.

    Returns:
        int: The exit code, 0 when every model is on this machine at its published version, 1 otherwise.
    """
    manifest_path = models_folder / MANIFEST_FILE_NAME
    manifest = read_manifest(manifest_path=manifest_path)
    if not manifest["models"]:
        print_color(color="yellow", output=f"No pretrained model is published yet : "
                                           f"{format_path_link(path=manifest_path)}")
        return 0 if model_names is None else 1
    if list_only:
        print_report(renderables=build_table_renderables(table=build_models_table(manifest=manifest,
                                                                                  models_folder=models_folder)))
        return 0

    # Every name must be published, a typo being refused before any download
    selected_names = sorted(manifest["models"]) if model_names is None else model_names
    unknown_names = [model_name for model_name in selected_names if model_name not in manifest["models"]]
    if unknown_names:
        for model_name in unknown_names:
            print_color(color="red", output=describe_unknown_model(model_name=model_name, manifest=manifest))
        return 1

    # Every model downloaded unless it already holds its published version, a failure reported without stopping
    base_url = get_storage_base_url(manifest=manifest)
    failed_names = []
    for model_name in selected_names:
        model_folder = models_folder / model_name
        try:
            downloaded = ensure_pretrained_model(model_folder=model_folder, manifest=manifest,
                                                 models_folder=models_folder, base_url=base_url)
        except (urllib.error.URLError, OSError, ValueError) as download_error:
            print_color(color="red", output=f"{model_name} could not be downloaded: {download_error}")
            failed_names.append(model_name)
            continue
        print_color(color="green", output=f"{model_name} {'Downloaded' if downloaded else 'Already Up To Date'} : "
                                          f"{format_path_link(path=model_folder)}")
    if failed_names:
        return 1

    # How a configuration uses the downloaded models
    print_color(color="green", output=f"In a configuration: experiment_folder: {PRETRAINED_MODELS_FOLDER_NAME}/<name>")
    return 0


if __name__ == "__main__":
    # The models read from the command line, downloaded into the published models folder of the repository
    download_arguments = parse_download_arguments(arguments=sys.argv[1:])
    sys.exit(download_pretrained_models(model_names=download_arguments.models, list_only=download_arguments.list,
                                        models_folder=PRETRAINED_MODELS_FOLDER))
