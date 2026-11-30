"""
Publication of the pretrained models shared with the users of the repository, run by the owner of the public Google
Cloud Storage bucket named in 'pretrained_models/manifest.json'. Given a trained run and a name, the last checkpoint of
the run is trimmed into a published model folder (build_published_folder of vision_training/models/pretrained_models.py:
the moving average of the weights when the run kept one, its trained weights otherwise, without the optimizer state),
uploaded with gcloud under '<name>/iteration_<n>/', downloaded back over public HTTPS to check it, installed into
'pretrained_models/<name>' and recorded in the manifest and in 'pretrained_models/README.md'. Launched without
arguments, every published model whose run of this machine holds a newer checkpoint is published again. The users then
receive the new versions after a 'git pull', at their next training (ensure_pretrained_models) or with
scripts/models/download_pretrained_models.py. Without a bucket in the manifest nothing is uploaded: the models are
installed for this machine only.
"""

import argparse
import datetime
import shutil
import subprocess
import sys
import urllib.error

from pathlib import Path
from typing import Any, Dict, List, Optional

from vision_training.core.contracts import EvaluationTable
from vision_training.evaluation.report_formatting import build_table_renderables, print_report
from vision_training.models.pretrained_models import (MANIFEST_FILE_NAME, MODEL_NAME_PATTERN,
                                                      PRETRAINED_MODELS_FOLDER, PRETRAINED_MODELS_FOLDER_NAME,
                                                      build_published_folder, count_model_bytes,
                                                      download_pretrained_model, get_model_storage_path,
                                                      get_storage_base_url, read_manifest, write_manifest)
from vision_training.trainers.checkpointing import get_last_checkpoint_iteration
from vision_training.trainers.metric_tracking import MetricTracker
from vision_training.utilities.os_utilities import format_path_link, print_color

# Free Standard storage of Google Cloud Storage per billing account, in the regions us-east1, us-west1 and us-central1,
# beyond which a publication is refused, the older versions kept in the bucket counting too
FREE_TIER_STORAGE_BYTES = 5_000_000_000

# README of the published models, written again from the manifest at every publication
MODELS_README_NAME = "README.md"

# Commit message tag of the publications, printed with the commands that share the new manifest
PUBLICATION_COMMIT_TAG = "[MODELS]"


def parse_publication_arguments(arguments: List[str]) -> argparse.Namespace:
    """
    Reads the publication to make from the command line of the script: a run and the name of its model for a first or
    replacing publication, nothing to publish again every model whose run holds a newer checkpoint, and the dry run and
    confirmation flags. A '~' left by the shell at the start of the run folder ('--experiment_folder=~/Data/...') is
    expanded to the home folder, and the folder is made absolute, since the manifest records it.

    Args:
        arguments (List[str]): The command line arguments, without the script name.

    Returns:
        argparse.Namespace: The arguments of publish_pretrained_models.

    Raises:
        SystemExit: After printing the usage and the error when only one of '--experiment_folder' and '--name' is
            given.
    """
    # The description and the examples keep their line breaks, argparse wrapping the help of every argument
    parser = argparse.ArgumentParser(
        prog="uv run python -m scripts.models.publish_pretrained_model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Publishes the last checkpoint of a run as a pretrained model of the repository, or, without\n"
                    "arguments, publishes again every model whose run holds a newer checkpoint.",
        epilog="Examples:\n"
               "  uv run python -m scripts.models.publish_pretrained_model \\\n"
               "      --experiment_folder ~/Data/<run> --name imagenet-classification-small\n"
               "  uv run python -m scripts.models.publish_pretrained_model --dry_run")
    # The run and the name of a first or replacing publication
    parser.add_argument("--experiment_folder", type=Path, default=None,
                        help="Trained run folder holding 'Weights' and 'training_configuration.yaml', published from "
                             "its last checkpoint (with --name).")
    parser.add_argument("--name", type=str, default=None,
                        help="Name of the published model, lowercase words of letters and digits joined by dashes, "
                             "e.g. imagenet-classification-small (with --experiment_folder).")
    # What the publication does
    parser.add_argument("--dry_run", action="store_true",
                        help="Build and list the models without uploading or installing anything.")
    parser.add_argument("--yes", action="store_true",
                        help="Upload without asking for a confirmation.")
    parsed_arguments = parser.parse_args(args=arguments)

    # A first publication names both its run and its model
    if (parsed_arguments.experiment_folder is None) != (parsed_arguments.name is None):
        parser.error("--experiment_folder and --name are given together, or neither to publish again every model "
                     "whose run holds a newer checkpoint.")
    if parsed_arguments.experiment_folder is not None:
        parsed_arguments.experiment_folder = parsed_arguments.experiment_folder.expanduser().absolute()
    return parsed_arguments


def plan_new_publication(experiment_folder: Path, model_name: str,
                         manifest: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Plans the publication of the last checkpoint of a run under a name, the first publication of a model or its
    replacement by another run: the name and the run are checked before anything is built, and a model already
    published from this run at its last iteration is not published again.

    Args:
        experiment_folder (Path): The absolute run folder.
        model_name (str): The name of the published model.
        manifest (Dict[str, Any]): The manifest of the published models.

    Returns:
        Optional[Dict[str, Any]]: The 'name', 'experiment_folder', 'iteration' and 'published_iteration' (None for a
            new name) of the publication, None when the model is already published from this checkpoint.

    Raises:
        ValueError: If the name is not lowercase words of letters and digits joined by dashes.
        FileNotFoundError: If the run folder does not exist or holds no checkpoint.
    """
    if not MODEL_NAME_PATTERN.fullmatch(string=model_name):
        raise ValueError(f"'{model_name}' is not a model name: lowercase words of letters and digits joined by dashes, "
                         f"e.g. imagenet-classification-small.")
    if not experiment_folder.is_dir():
        raise FileNotFoundError(f"The run folder does not exist: {format_path_link(path=experiment_folder)}")
    iteration = get_last_checkpoint_iteration(weights_directory=experiment_folder / "Weights")
    if iteration == 0:
        raise FileNotFoundError(f"The run holds no checkpoint: {format_path_link(path=experiment_folder)}")

    # A model published from this run at its last checkpoint is left as it is, another run replacing it
    published_iteration = None
    if model_name in manifest["models"]:
        model_entry = manifest["models"][model_name]
        published_iteration = model_entry["iteration"]
        if Path(model_entry["source_experiment_folder"]) == experiment_folder and published_iteration >= iteration:
            print_color(color="green", output=f"{model_name} Is Already Published From The Last Checkpoint Of Its Run "
                                              f"(Iteration {published_iteration})")
            return None
        if Path(model_entry["source_experiment_folder"]) != experiment_folder:
            print_color(color="yellow", output=f"{model_name} Was Published From Another Run, Which This One Replaces: "
                                               f"{model_entry['run_name']}")
    return {"name": model_name, "experiment_folder": experiment_folder, "iteration": iteration,
            "published_iteration": published_iteration}


def plan_republications(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Plans the publications of the script launched without arguments: every published model whose run, found on this
    machine at its recorded folder, holds a checkpoint newer than the published one, so that a pretraining that went on
    is shared again with one command. The runs missing on this machine are named and skipped.

    Args:
        manifest (Dict[str, Any]): The manifest of the published models.

    Returns:
        List[Dict[str, Any]]: The 'name', 'experiment_folder', 'iteration' and 'published_iteration' of every
            publication, in name order.
    """
    publications = []
    for model_name in sorted(manifest["models"]):
        # Runs of another machine or deleted cannot be published again from here
        model_entry = manifest["models"][model_name]
        experiment_folder = Path(model_entry["source_experiment_folder"])
        if not experiment_folder.is_dir():
            print_color(color="yellow", output=f"{model_name} Is Skipped, Its Run Is Not On This Machine: "
                                               f"{format_path_link(path=experiment_folder)}")
            continue

        # Only a checkpoint newer than the published one gives a new version
        iteration = get_last_checkpoint_iteration(weights_directory=experiment_folder / "Weights")
        if iteration > model_entry["iteration"]:
            publications.append({"name": model_name, "experiment_folder": experiment_folder, "iteration": iteration,
                                 "published_iteration": model_entry["iteration"]})
    return publications


def build_manifest_entry(publication: Dict[str, Any], published_folder: Dict[str, Any]) -> Dict[str, Any]:
    """
    Writes the manifest entry of a published model, read by every download and by the next publications: the task and
    the run it comes from, the published iteration and weights, the date and the size and SHA-256 of its files.

    Args:
        publication (Dict[str, Any]): The planned publication (plan_new_publication, plan_republications).
        published_folder (Dict[str, Any]): The description of the built folder (build_published_folder).

    Returns:
        Dict[str, Any]: The manifest entry.
    """
    return {"task": published_folder["task"], "run_name": publication["experiment_folder"].name,
            "source_experiment_folder": str(publication["experiment_folder"]),
            "iteration": published_folder["iteration"], "weights": published_folder["weights"],
            "published": datetime.date.today().isoformat(), "files": published_folder["files"]}


def build_publication_table(publications: List[Dict[str, Any]]) -> EvaluationTable:
    """
    Lays out the publications about to be uploaded, shown before the confirmation: the name, the run, the published and
    new iterations, the weights chosen and the size of every model.

    Args:
        publications (List[Dict[str, Any]]): The planned publications, each with its manifest 'entry'.

    Returns:
        EvaluationTable: The table, in the layout of the evaluation reports.
    """
    rows = []
    for publication in publications:
        # The published iteration, '—' for a new model, then the new one, with their digits grouped by three
        published_iteration = publication["published_iteration"]
        iteration_text = (("—" if published_iteration is None else
                           MetricTracker.format_grouped_number(value=published_iteration)) + " → " +
                          MetricTracker.format_grouped_number(value=publication["iteration"]))
        model_megabytes = count_model_bytes(model_entry=publication["entry"]) / 1e6
        rows.append([publication["name"], publication["entry"]["run_name"], iteration_text,
                     publication["entry"]["weights"], f"{model_megabytes:.1f}"])
    return {"title": "Pretrained Models To Publish", "columns": ["Name", "Run", "Iteration", "Weights", "Megabytes"],
            "rows": rows, "sort_column": None, "per_class": False, "percent_columns": [],
            "legend": "Weights: 'averaged' for the moving average of the weights of the run, 'trained' otherwise."}


def run_gcloud(arguments: List[str]) -> str:
    """
    Runs a gcloud command of the publication (bucket size, account, upload) with the account logged in on this
    machine, the owner of the bucket.

    Args:
        arguments (List[str]): The arguments of gcloud, e.g. ["storage", "du", "--summarize", "gs://<bucket>"].

    Returns:
        str: The standard output of the command.

    Raises:
        FileNotFoundError: If gcloud is not installed.
        RuntimeError: If the command fails, with its error output.
    """
    if shutil.which(cmd="gcloud") is None:
        raise FileNotFoundError("gcloud is not installed: the publication uploads with the Google Cloud CLI "
                                "(https://cloud.google.com/sdk/docs/install).")
    completed_process = subprocess.run(args=["gcloud", *arguments], capture_output=True, text=True, check=False)
    if completed_process.returncode != 0:
        raise RuntimeError(f"'gcloud {' '.join(arguments)}' failed: {completed_process.stderr.strip()}")
    return completed_process.stdout


def measure_bucket_bytes(bucket: str) -> int:
    """
    Measures the bytes stored in the bucket of the published models, every version kept, so that a publication never
    takes the bucket beyond the free storage (FREE_TIER_STORAGE_BYTES).

    Args:
        bucket (str): The name of the bucket.

    Returns:
        int: The bytes stored, 0 for an empty bucket.

    Raises:
        ValueError: If gcloud prints a size that is not a number of bytes.
    """
    # 'gcloud storage du --summarize' prints '<bytes>  gs://<bucket>', an empty output being read as an empty bucket
    output = run_gcloud(arguments=["storage", "du", "--summarize", f"gs://{bucket}"]).split()
    if not output:
        return 0
    if not output[0].isdigit():
        raise ValueError(f"Expected 'gcloud storage du --summarize gs://{bucket}' to start with a number of bytes, "
                         f"got {' '.join(output)!r}.")
    return int(output[0])


def upload_published_folder(published_folder: Path, bucket: str, model_name: str, iteration: int) -> None:
    """
    Uploads the files of a built model folder to its version folder of the bucket ('<name>/iteration_<n>/'), file by
    file at their path in the folder. An object already there is never overwritten (--no-clobber), the download that
    follows checking it against the manifest entry.

    Args:
        published_folder (Path): The built model folder.
        bucket (str): The name of the bucket.
        model_name (str): The name of the model.
        iteration (int): The published iteration.
    """
    storage_path = get_model_storage_path(model_name=model_name, iteration=iteration)
    for file_path in sorted(published_folder.rglob(pattern="*")):
        if file_path.is_file():
            relative_path = file_path.relative_to(published_folder).as_posix()
            print_color(color="blue", output=f"Uploading {relative_path} ({file_path.stat().st_size / 1e6:.1f} "
                                             f"Megabytes)", indent=1)
            run_gcloud(arguments=["storage", "cp", "--no-clobber", str(file_path),
                                  f"gs://{bucket}/{storage_path}/{relative_path}"])


def write_models_readme(manifest: Dict[str, Any], readme_path: Path) -> None:
    """
    Writes the README of the published models from the manifest, at every publication, so that the users find the
    models, their sizes and the commands to download and use them next to the downloaded folders, and the owner of the
    bucket the commands of a publication.

    Args:
        manifest (Dict[str, Any]): The manifest of the published models.
        readme_path (Path): The README file.
    """
    # One row per published model, or a sentence when none is published yet
    model_rows = [f"| {model_name} | {model_entry['task']} | {model_entry['run_name']} | "
                  f"{MetricTracker.format_grouped_number(value=model_entry['iteration'])} | {model_entry['weights']} | "
                  f"{count_model_bytes(model_entry=model_entry) / 1e6:.1f} | {model_entry['published']} |"
                  for model_name, model_entry in sorted(manifest["models"].items())]
    models_table = "\n".join(["| Name | Task | Run | Iteration | Weights | Megabytes | Published |",
                              "| --- | --- | --- | ---: | --- | ---: | --- |", *model_rows]) if model_rows else \
        "No model is published yet."
    bucket_text = f"`gs://{manifest['bucket']}`" if manifest["bucket"] is not None else "not set yet"

    readme_lines = [
        "# Pretrained Models",
        "",
        "<!-- Written by scripts/models/publish_pretrained_model.py from manifest.json at every publication: edit the "
        "script, not this file. -->",
        "",
        "## Table Of Content",
        "- [Description](#description)",
        "- [Published Models](#published-models)",
        "- [Downloading The Models](#downloading-the-models)",
        "- [Using A Model In A Configuration](#using-a-model-in-a-configuration)",
        "- [Publishing A Model](#publishing-a-model)",
        "",
        "## Description",
        "This folder holds the models trained for this repository and shared with its users. Git tracks only "
        "`manifest.json` and this file. The model folders are downloaded from a public Google Cloud Storage bucket, "
        "without an account.",
        "",
        "Each model is the last checkpoint of a training run. It keeps the moving average of the weights when the run "
        "kept one (`averaged`), and the trained weights otherwise (`trained`). The optimizer state is left out.",
        "",
        "## Published Models",
        "If you are looking for a model, this table lists every published one, with the size of its download.",
        "",
        models_table,
        "",
        "The ImageNet images are licensed for non-commercial research only. Check the ImageNet terms of access before "
        "using a model trained on them in a product.",
        "",
        "## Downloading The Models",
        "A training downloads the models it needs by itself. Should you need them before, for instance on a machine "
        "that will train offline, download them with one command.",
        "",
        "```bash",
        "# Download every published model",
        "uv run python -m scripts.models.download_pretrained_models",
        "",
        "# Download some of them",
        "uv run python -m scripts.models.download_pretrained_models --models <name> <name>",
        "",
        "# List the models and whether this machine holds them",
        "uv run python -m scripts.models.download_pretrained_models --list",
        "```",
        "",
        "## Using A Model In A Configuration",
        "In order to start a training from a published model, point the `pretrained` block of a section to its "
        "folder. The path is taken from the root of the repository.",
        "",
        "```yaml",
        "Backbone:",
        "  pretrained:",
        f"    experiment_folder: {PRETRAINED_MODELS_FOLDER_NAME}/<name>",
        "    iteration: null",
        "```",
        "",
        "A new training downloads the model when it is missing, or when `git pull` brought a newer version. "
        "`check_configuration --check_paths` does the same.",
        "",
        "## Publishing A Model",
        f"Only the owner of the bucket publishes. The bucket is {bucket_text}.",
        "",
        "Before the first publication, the owner creates the bucket once, in a region of the free tier, and lets "
        "anyone read it.",
        "",
        "```bash",
        "# Log in with the account that owns the bucket",
        "gcloud auth login",
        "",
        "# Create the bucket in a free tier region, without soft delete",
        "gcloud storage buckets create gs://<bucket> --project=<project> --location=us-central1 "
        "--default-storage-class=STANDARD --uniform-bucket-level-access --soft-delete-duration=0",
        "",
        "# Let anyone read the models over HTTPS",
        "gcloud storage buckets add-iam-policy-binding gs://<bucket> --member=allUsers "
        "--role=roles/storage.objectViewer",
        "",
        "# Get an email if the bill of the billing account reaches one dollar",
        "gcloud billing budgets create --billing-account=<billing account> --display-name=pretrained-models "
        "--budget-amount=1USD --threshold-rule=percent=0.5",
        "```",
        "",
        "Then write the bucket name in `manifest.json` (`\"bucket\": \"<bucket>\"`) and commit it. Until then, the "
        "script installs the models on this machine only.",
        "",
        "Each time a run should be shared, publish its last checkpoint. The script shows the models, asks for a "
        "confirmation, uploads them, downloads them back to check them, and updates `manifest.json` and this file.",
        "",
        "```bash",
        "# Publish the last checkpoint of a run under a name",
        "uv run python -m scripts.models.publish_pretrained_model --experiment_folder ~/Data/<run> --name <name>",
        "",
        "# Publish again every model whose run holds a newer checkpoint",
        "uv run python -m scripts.models.publish_pretrained_model",
        "",
        "# Build and list the models without uploading anything",
        "uv run python -m scripts.models.publish_pretrained_model --dry_run",
        "```",
        "",
        f"Every version stays in the bucket under `<name>/iteration_<n>/`, so that an older commit still downloads "
        f"its models. A publication taking the bucket beyond {FREE_TIER_STORAGE_BYTES / 1e9:.0f} gigabytes, the free "
        f"storage, is refused. Delete an old version with `gcloud storage rm --recursive "
        f"gs://<bucket>/<name>/iteration_<n>`.",
        "",
        "Commit `manifest.json` and this file after a publication. The users receive the new versions after a "
        "`git pull`.",
        ""]
    readme_path.write_text(data="\n".join(readme_lines), encoding="utf-8")


def install_published_folder(published_folder: Path, model_folder: Path) -> None:
    """
    Installs a built model folder at its place in the models folder of this machine, replacing the previous copy, for
    a publication without bucket: the folder holds no publication record, so that the launches use it as it is.

    Args:
        published_folder (Path): The built model folder.
        model_folder (Path): The folder of the model, '<models folder>/<name>'.
    """
    shutil.rmtree(path=model_folder, ignore_errors=True)
    published_folder.rename(target=model_folder)


def confirm_upload(question: str) -> bool:
    """
    Asks the owner of the bucket to confirm the upload shown in the table, an empty answer refusing it.

    Args:
        question (str): The question, naming the account, the bucket and the size.

    Returns:
        bool: Whether the answer is yes.
    """
    return input(f"{question} [y/N] ").strip().lower() in ["y", "yes"]


def publish_pretrained_models(experiment_folder: Optional[Path], model_name: Optional[str], dry_run: bool,
                              assume_yes: bool, models_folder: Path) -> int:
    """
    Publishes pretrained models, the entry point of the script: plans the publications (a run and its name, or every
    published model whose run holds a newer checkpoint), builds every model folder in a hidden staging folder of the
    models folder and shows them. Without a bucket in the manifest, the folders are installed for this machine only.
    With one, after the free storage guard and the confirmation, every model is uploaded, downloaded back over public
    HTTPS into the models folder (which checks every file against its new manifest entry and installs it), then
    recorded in the manifest and the README. The staging folders are always removed.

    Args:
        experiment_folder (Optional[Path]): The absolute run folder to publish, None to publish again every model whose
            run holds a newer checkpoint.
        model_name (Optional[str]): The name of the published model, None with experiment_folder.
        dry_run (bool): Whether to only build and list the models.
        assume_yes (bool): Whether to upload without asking.
        models_folder (Path): The folder of the pretrained models, holding the manifest.

    Returns:
        int: The exit code, 0 when every planned model is published or nothing needs it, 1 when the upload is refused
            by the free storage guard.

    Raises:
        RuntimeError: If a gcloud command fails, or if an uploaded model cannot be downloaded back over public HTTPS.
    """
    manifest_path = models_folder / MANIFEST_FILE_NAME
    manifest = read_manifest(manifest_path=manifest_path)

    # The publications: the run given, or every published model whose run holds a newer checkpoint
    if experiment_folder is not None and model_name is not None:
        publication = plan_new_publication(experiment_folder=experiment_folder, model_name=model_name,
                                           manifest=manifest)
        publications = [] if publication is None else [publication]
    else:
        publications = plan_republications(manifest=manifest)
    if not publications:
        print_color(color="green", output="Nothing To Publish")
        return 0

    try:
        # Every model built into its staging folder and described for the manifest
        for publication in publications:
            publication["staging_folder"] = models_folder / f".{publication['name']}.publish"
            shutil.rmtree(path=publication["staging_folder"], ignore_errors=True)
            print_color(color="blue", output=f"Building {publication['name']} From Iteration "
                                             f"{MetricTracker.format_grouped_number(value=publication['iteration'])} "
                                             f"Of : {format_path_link(path=publication['experiment_folder'])}")
            published_folder = build_published_folder(experiment_folder=publication["experiment_folder"],
                                                      iteration=publication["iteration"],
                                                      output_folder=publication["staging_folder"])
            publication["entry"] = build_manifest_entry(publication=publication, published_folder=published_folder)
        print_report(renderables=build_table_renderables(table=build_publication_table(publications=publications)))
        if dry_run:
            print_color(color="green", output="Dry Run: Nothing Uploaded Or Installed")
            return 0

        # Without a bucket, the models are installed for this machine only
        if manifest["bucket"] is None:
            for publication in publications:
                install_published_folder(published_folder=publication["staging_folder"],
                                         model_folder=models_folder / publication["name"])
                print_color(color="green", output=f"Installed On This Machine Only : "
                                                  f"{format_path_link(path=models_folder / publication['name'])}")
            print_color(color="yellow", output=f"No bucket is set in {format_path_link(path=manifest_path)}: nothing "
                                               f"was uploaded, the models are installed on this machine only.")
            return 0

        # The bucket stays within the free storage, every version kept
        bucket = manifest["bucket"]
        new_bytes = sum(count_model_bytes(model_entry=publication["entry"]) for publication in publications)
        bucket_bytes = measure_bucket_bytes(bucket=bucket)
        if bucket_bytes + new_bytes > FREE_TIER_STORAGE_BYTES:
            print_color(color="red", output=f"Publication refused: the bucket holds {bucket_bytes / 1e6:.1f} Megabytes "
                                            f"and would exceed the {FREE_TIER_STORAGE_BYTES / 1e6:.0f} Megabytes of "
                                            f"free storage. Delete old versions first: gcloud storage rm --recursive "
                                            f"gs://{bucket}/<name>/iteration_<n>")
            return 1

        # The owner confirms the account, the bucket and the size
        account = run_gcloud(arguments=["config", "get-value", "account"]).strip()
        if not assume_yes and not confirm_upload(question=f"Upload {len(publications)} model(s), "
                                                          f"{new_bytes / 1e6:.1f} Megabytes, to gs://{bucket} as "
                                                          f"{account}?"):
            print_color(color="yellow", output="Nothing Uploaded")
            return 0

        # Every model uploaded, checked by its public download, then recorded, one model at a time
        base_url = get_storage_base_url(manifest=manifest)
        for publication in publications:
            storage_path = get_model_storage_path(model_name=publication["name"], iteration=publication["iteration"])
            print_color(color="blue", output=f"Uploading {publication['name']} To gs://{bucket}/{storage_path}")
            upload_published_folder(published_folder=publication["staging_folder"], bucket=bucket,
                                    model_name=publication["name"], iteration=publication["iteration"])
            published_manifest = {"bucket": bucket, "models": {**manifest["models"],
                                                               publication["name"]: publication["entry"]}}
            try:
                download_pretrained_model(model_name=publication["name"], manifest=published_manifest,
                                          models_folder=models_folder, base_url=base_url)
            except urllib.error.URLError as download_error:
                raise RuntimeError(f"{publication['name']} was uploaded but cannot be downloaded over public HTTPS "
                                   f"({download_error}): the bucket must let anyone read it "
                                   f"(roles/storage.objectViewer for allUsers).") from download_error
            manifest = published_manifest
            write_manifest(manifest=manifest, manifest_path=manifest_path)
            write_models_readme(manifest=manifest, readme_path=models_folder / MODELS_README_NAME)
            print_color(color="green", output=f"Published {publication['name']}")
    finally:
        for publication in publications:
            if "staging_folder" in publication:
                shutil.rmtree(path=publication["staging_folder"], ignore_errors=True)

    # The users receive the new versions once the manifest is pushed
    published_names = ", ".join(publication["name"] for publication in publications)
    print_color(color="green", output="Commit the manifest so that the users download the new versions:\n"
                                      f"  git add {PRETRAINED_MODELS_FOLDER_NAME}/{MANIFEST_FILE_NAME} "
                                      f"{PRETRAINED_MODELS_FOLDER_NAME}/{MODELS_README_NAME}\n"
                                      f"  git commit -m \"{PUBLICATION_COMMIT_TAG} Publish {published_names}.\"\n"
                                      f"  git push\n"
                                      f"In a configuration: experiment_folder: {PRETRAINED_MODELS_FOLDER_NAME}/<name>")
    return 0


if __name__ == "__main__":
    # The publication read from the command line, the published models folder of the repository holding the manifest
    publication_arguments = parse_publication_arguments(arguments=sys.argv[1:])
    sys.exit(publish_pretrained_models(experiment_folder=publication_arguments.experiment_folder,
                                       model_name=publication_arguments.name, dry_run=publication_arguments.dry_run,
                                       assume_yes=publication_arguments.yes, models_folder=PRETRAINED_MODELS_FOLDER))
