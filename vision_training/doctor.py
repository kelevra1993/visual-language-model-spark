"""
Preflight check of a machine before its first training, run once after the installation or whenever a launch fails on a
machine setting rather than on a configuration: the Python of .python-version, PyTorch and the GPU, the '.env' file of
the repository (vision_training/configuration_processing/environment_paths.py) with its DATA_ROOT and EXPERIMENTS_ROOT,
their free space and the write access of the experiments root, the synthetic datasets that the synthetic
configurations read under DATA_ROOT (with the command generating a missing one), Docker, the NVIDIA container runtime
and the Triton image the exports and the serving use, the pretrained models of pretrained_models/manifest.json and,
with --check_configs, the tracked configurations of vision_training/configurations loaded as a training loads them.
Every row is printed in one table with its fix; the exit code is 1 when a required check fails, 0 otherwise.
example :
uv run python -m vision_training.doctor --check_configs
"""

import argparse
import io
import os
import shutil
import subprocess
import sys

from contextlib import redirect_stdout
from pathlib import Path
from rich.table import Table
from typing import Dict, List, Optional

import torch

from vision_training.check_configuration import LOADING_ERRORS
from vision_training.configuration_processing import environment_paths
from vision_training.configuration_processing.configuration_loader import prepare_experiment_configuration
from vision_training.configuration_processing.configuration_values import ConfigurationError
from vision_training.data.synthetic.create_synthetic_dataset import TASK_DEFAULT_SUBFOLDERS
from vision_training.deployment.triton_server import TRITON_IMAGE, check_triton_available
from vision_training.models.pretrained_models import (MANIFEST_PATH, PRETRAINED_MODELS_FOLDER, is_model_up_to_date,
                                                      read_manifest)
from vision_training.utilities.os_utilities import create_terminal_console

# Repository root, holding .python-version and the tracked configurations
REPOSITORY_ROOT = Path(__file__).absolute().parents[1]
CONFIGURATIONS_FOLDER = REPOSITORY_ROOT / "vision_training" / "configurations"

# Statuses of a row: passed, a warning that leaves the trainings possible, a failure that stops them (exit code 1)
PASS_STATUS, WARNING_STATUS, FAILURE_STATUS = "pass", "warn", "fail"
STATUS_STYLES = {PASS_STATUS: "bold green", WARNING_STATUS: "bold yellow", FAILURE_STATUS: "bold red"}

# Free space below which a root gets a warning, in gigabytes (a synthetic dataset of the recipe takes tens of them)
MINIMUM_FREE_GIGABYTES = 20.0

# Seconds a docker command has to answer before its check is given up
DOCKER_TIMEOUT_SECONDS = 20.0

# Variables of .env the tracked configurations need
REQUIRED_VARIABLES = ["DATA_ROOT", "EXPERIMENTS_ROOT"]


def build_row(section: str, check: str, status: str, detail: str) -> Dict[str, str]:
    """
    Builds one row of the doctor table, the unit every check returns, so that the report and the exit code are made
    from the same list.

    Args:
        section (str): The group of the check, e.g. 'Environment file'.
        check (str): What is checked, e.g. 'DATA_ROOT'.
        status (str): PASS_STATUS, WARNING_STATUS or FAILURE_STATUS.
        detail (str): The value found, followed by the fix when the check does not pass.

    Returns:
        Dict[str, str]: The row.
    """
    return {"section": section, "check": check, "status": status, "detail": detail}


def check_python_and_torch(repository_root: Path) -> List[Dict[str, str]]:
    """
    Checks the interpreter against the version pinned by .python-version, which uv installs, then names the PyTorch
    version and the GPU the trainings run on, a machine without GPU training on the CPU only.

    Args:
        repository_root (Path): The repository, holding .python-version.

    Returns:
        List[Dict[str, str]]: The rows of the Python version, PyTorch and the GPU.
    """
    rows = []
    pinned_version = (repository_root / ".python-version").read_text(encoding="utf-8").strip()
    running_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if pinned_version.split(".")[:2] == running_version.split("."):
        rows.append(build_row(section="Python", check="Python version", status=PASS_STATUS,
                              detail=f"{sys.version.split()[0]} (pinned {pinned_version})"))
    else:
        rows.append(build_row(section="Python", check="Python version", status=FAILURE_STATUS,
                              detail=f"{running_version} instead of {pinned_version}: run 'uv python install' then "
                                     f"'uv sync', and launch through 'uv run'."))
    rows.append(build_row(section="Python", check="PyTorch", status=PASS_STATUS, detail=torch.__version__))

    # The GPU named without allocating on it
    if torch.cuda.is_available():
        rows.append(build_row(section="Python", check="GPU", status=PASS_STATUS,
                              detail=f"{torch.cuda.get_device_name(device=0)} (CUDA {torch.version.cuda})"))
    else:
        rows.append(build_row(section="Python", check="GPU", status=WARNING_STATUS,
                              detail="no CUDA GPU visible: the trainings run on the CPU, slowly, and the TensorRT and "
                                     "Triton checks of the exports need a GPU."))
    return rows


def find_existing_parent(folder: Path) -> Path:
    """
    Finds the nearest existing folder of a path, whose write access and free space stand for those of a root not
    created yet (the experiments root before the first training creates it).

    Args:
        folder (Path): An absolute folder.

    Returns:
        Path: The folder itself when it exists, otherwise its nearest existing parent.
    """
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    return folder


def check_environment_file(environment: Optional[Dict[str, str]],
                           environment_problems: List[str]) -> List[Dict[str, str]]:
    """
    Checks the '.env' file of the repository, which gives the folders of the tracked configurations: present and well
    formed, DATA_ROOT and EXPERIMENTS_ROOT set to absolute paths, the experiments root writable (the trainings create
    their run folders in it) and both roots with free space left.

    Args:
        environment (Optional[Dict[str, str]]): The variables of '.env', None when it is missing or malformed.
        environment_problems (List[str]): The malformed lines of '.env', empty when it reads.

    Returns:
        List[Dict[str, str]]: The rows of the file, of every required variable and of the free space of every root.
    """
    section = "Environment file"
    environment_file_path = environment_paths.ENVIRONMENT_FILE_PATH
    if environment_problems:
        return [build_row(section=section, check=".env", status=FAILURE_STATUS,
                          detail=f"malformed: {' '.join(environment_problems)}")]
    if environment is None:
        return [build_row(section=section, check=".env", status=FAILURE_STATUS,
                          detail=f"missing at {environment_file_path}: run 'cp "
                                 f"{environment_paths.ENVIRONMENT_TEMPLATE_NAME} .env' in the repository root, then "
                                 f"set {' and '.join(REQUIRED_VARIABLES)}.")]
    rows = [build_row(section=section, check=".env", status=PASS_STATUS, detail=str(environment_file_path))]

    # Every required variable, an absolute path, then its write access or existence and its free space
    for name in REQUIRED_VARIABLES:
        if name not in environment or not environment[name]:
            rows.append(build_row(section=section, check=name, status=FAILURE_STATUS,
                                  detail=f"not set: add '{name}=<absolute path>' to .env (see .env.example)."))
            continue
        root = Path(environment[name])
        if not root.is_absolute():
            rows.append(build_row(section=section, check=name, status=FAILURE_STATUS,
                                  detail=f"'{root}' is not an absolute path ('~' and '$HOME' are not expanded): write "
                                         f"the full path in .env."))
            continue
        existing_folder = find_existing_parent(folder=root)
        if name == "EXPERIMENTS_ROOT" and not os.access(path=existing_folder, mode=os.W_OK):
            rows.append(build_row(section=section, check=name, status=FAILURE_STATUS,
                                  detail=f"{root} is not writable ({existing_folder} refuses writing): choose a folder "
                                         f"of yours in .env."))
            continue
        if name == "DATA_ROOT" and not root.is_dir():
            rows.append(build_row(section=section, check=name, status=WARNING_STATUS,
                                  detail=f"{root} does not exist yet: the synthetic dataset generator creates it."))
        else:
            rows.append(build_row(section=section, check=name, status=PASS_STATUS, detail=str(root)))
        free_gigabytes = shutil.disk_usage(path=existing_folder).free / 1e9
        rows.append(build_row(section=section, check=f"Free space of {name}",
                              status=PASS_STATUS if free_gigabytes >= MINIMUM_FREE_GIGABYTES else WARNING_STATUS,
                              detail=f"{free_gigabytes:.1f} gigabytes" + (
                                  "" if free_gigabytes >= MINIMUM_FREE_GIGABYTES else
                                  f", below {MINIMUM_FREE_GIGABYTES:.0f}: free some space or move the root.")))
    return rows


def check_synthetic_datasets(environment: Optional[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Lists the synthetic datasets the synthetic configurations read under DATA_ROOT (TASK_DEFAULT_SUBFOLDERS of the
    generator), so that a newcomer sees which tasks can train at once and the command generating the others.

    Args:
        environment (Optional[Dict[str, str]]): The variables of '.env', None when it is missing or malformed.

    Returns:
        List[Dict[str, str]]: One row per task, none without an absolute DATA_ROOT (reported by the file rows).
    """
    if environment is None or "DATA_ROOT" not in environment or not Path(environment["DATA_ROOT"]).is_absolute():
        return []
    rows = []
    for task, subfolder in TASK_DEFAULT_SUBFOLDERS.items():
        dataset_folder = Path(environment["DATA_ROOT"]) / subfolder
        if (dataset_folder / "label_mapping.json").is_file() and (dataset_folder / "train" / "labels.json").is_file():
            rows.append(build_row(section="Synthetic datasets", check=task, status=PASS_STATUS,
                                  detail=str(dataset_folder)))
        else:
            rows.append(build_row(section="Synthetic datasets", check=task, status=WARNING_STATUS,
                                  detail=f"not generated in {dataset_folder}: uv run python -m "
                                         f"vision_training.data.synthetic.create_synthetic_dataset --task={task} "
                                         f"--quick"))
    return rows


def check_serving() -> List[Dict[str, str]]:
    """
    Checks what the exports and the serving need beyond the trainings: a GPU, Docker and the Triton image
    (check_triton_available of the export), then the NVIDIA container runtime giving the containers the GPU; a
    machine that only trains gets warnings, never failures.

    Returns:
        List[Dict[str, str]]: The rows of Triton and of the NVIDIA container runtime.
    """
    rows = []
    try:
        check_triton_available(purpose="Serving", remedy="Export with --skip_tensorrt_check meanwhile.")
        rows.append(build_row(section="Serving", check="Docker and Triton image", status=PASS_STATUS,
                              detail=TRITON_IMAGE))
    except RuntimeError as error:
        rows.append(build_row(section="Serving", check="Docker and Triton image", status=WARNING_STATUS,
                              detail=str(error)))
        return rows

    # Runtimes Docker knows, the NVIDIA one giving the GPU to the Triton container
    try:
        runtimes = subprocess.run(args=["docker", "info", "--format", "{{json .Runtimes}}"], capture_output=True,
                                  text=True, check=False, timeout=DOCKER_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        rows.append(build_row(section="Serving", check="NVIDIA container runtime", status=WARNING_STATUS,
                              detail=f"docker info did not answer within {DOCKER_TIMEOUT_SECONDS:.0f} seconds."))
        return rows
    if runtimes.returncode == 0 and "nvidia" in runtimes.stdout:
        rows.append(build_row(section="Serving", check="NVIDIA container runtime", status=PASS_STATUS,
                              detail="nvidia"))
    else:
        rows.append(build_row(section="Serving", check="NVIDIA container runtime", status=WARNING_STATUS,
                              detail=f"not found by 'docker info' ({(runtimes.stderr or runtimes.stdout).strip()[:120]}"
                                     f"): install the NVIDIA Container Toolkit for the Triton container."))
    return rows


def check_pretrained_models(models_folder: Path, manifest_path: Path) -> List[Dict[str, str]]:
    """
    Lists the published pretrained models of the manifest and whether their downloaded copy is the published version,
    a missing copy being downloaded by the first training whose configuration names it.

    Args:
        models_folder (Path): The pretrained_models folder of the repository.
        manifest_path (Path): Its manifest.

    Returns:
        List[Dict[str, str]]: One row per published model.
    """
    rows = []
    for model_name, model_entry in read_manifest(manifest_path=manifest_path)["models"].items():
        model_folder = models_folder / model_name
        if not model_folder.is_dir():
            rows.append(build_row(section="Pretrained models", check=model_name, status=PASS_STATUS,
                                  detail="not downloaded: the first training naming it downloads it."))
        elif is_model_up_to_date(model_folder=model_folder, model_entry=model_entry):
            rows.append(build_row(section="Pretrained models", check=model_name, status=PASS_STATUS,
                                  detail=f"iteration {model_entry['iteration']}, up to date"))
        else:
            rows.append(build_row(section="Pretrained models", check=model_name, status=WARNING_STATUS,
                                  detail="outdated or incomplete: uv run python -m "
                                         "scripts.models.download_pretrained_models"))
    return rows


def check_tracked_configurations(configurations_folder: Path) -> List[Dict[str, str]]:
    """
    Loads every tracked configuration as a training loads it (prepare_experiment_configuration, as the check of
    vision_training/check_configuration.py does without --check_paths), so that a machine whose .env or datasets do not
    fit the configurations is told before a launch: a missing dataset file (the label mapping of a dataset not
    generated or not downloaded) gives a warning, any other problem a failure.

    Args:
        configurations_folder (Path): The folder of the configurations of every task.

    Returns:
        List[Dict[str, str]]: One row per configuration file.
    """
    rows = []
    for configuration_path in sorted(configurations_folder.glob(pattern="*/configuration_*.yaml")):
        check_name = f"{configuration_path.parent.name}/{configuration_path.name}"
        try:
            with redirect_stdout(new_target=io.StringIO()):
                prepare_experiment_configuration(configuration_path=configuration_path)
            rows.append(build_row(section="Configurations", check=check_name, status=PASS_STATUS, detail="valid"))
        except ConfigurationError as error:
            rows.append(build_row(section="Configurations", check=check_name, status=FAILURE_STATUS,
                                  detail=" ".join(error.errors)))
        except FileNotFoundError as error:
            rows.append(build_row(section="Configurations", check=check_name, status=WARNING_STATUS,
                                  detail=f"{error} (its dataset is not on this machine)"))
        except LOADING_ERRORS as error:
            rows.append(build_row(section="Configurations", check=check_name, status=FAILURE_STATUS,
                                  detail=f"{type(error).__name__}: {error}"))
    return rows


def run_doctor_checks(check_configurations: bool) -> List[Dict[str, str]]:
    """
    Runs every check of the doctor in the order of the table: Python and the GPU, the '.env' file, the synthetic
    datasets, the serving, the pretrained models and, when asked, the tracked configurations.

    Args:
        check_configurations (bool): Also load every tracked configuration (check_tracked_configurations).

    Returns:
        List[Dict[str, str]]: Every row of the table.
    """
    # The .env read once, a malformed one reported by its row instead of stopping the doctor
    environment, environment_problems = None, []
    try:
        environment = environment_paths.load_repository_environment()
    except ConfigurationError as error:
        environment_problems = error.errors

    rows = check_python_and_torch(repository_root=REPOSITORY_ROOT)
    rows += check_environment_file(environment=environment, environment_problems=environment_problems)
    rows += check_synthetic_datasets(environment=environment)
    rows += check_serving()
    rows += check_pretrained_models(models_folder=PRETRAINED_MODELS_FOLDER, manifest_path=MANIFEST_PATH)
    if check_configurations:
        rows += check_tracked_configurations(configurations_folder=CONFIGURATIONS_FOLDER)
    return rows


def print_doctor_report(rows: List[Dict[str, str]]) -> None:
    """
    Prints the rows of the doctor in one table, the status coloured and the fix in the detail of every row that does
    not pass, followed by the count of every status.

    Args:
        rows (List[Dict[str, str]]): The rows of run_doctor_checks.
    """
    table = Table(title="Machine Check", title_justify="left", expand=False)
    for column_name in ["Section", "Check", "Status", "Detail"]:
        table.add_column(header=column_name, overflow="fold")
    for row in rows:
        table.add_row(row["section"], row["check"], f"[{STATUS_STYLES[row['status']]}]{row['status']}[/]",
                      row["detail"])
    console = create_terminal_console(highlight=False, emoji=False)
    console.print(table)
    counts = {status: sum(row["status"] == status for row in rows) for status in STATUS_STYLES}
    console.print(f"Passed : {counts[PASS_STATUS]} | Warnings : {counts[WARNING_STATUS]} | "
                  f"Failures : {counts[FAILURE_STATUS]}")


def main(arguments: List[str]) -> int:
    """
    Entry point of the doctor: reads its single option, runs the checks and prints them.

    Args:
        arguments (List[str]): The command line arguments, without the script name.

    Returns:
        int: The exit code, 1 when a check fails, 0 otherwise.
    """
    parser = argparse.ArgumentParser(prog="uv run python -m vision_training.doctor",
                                     description="Checks the machine before a training: Python, GPU, .env, synthetic "
                                                 "datasets, Docker and Triton, pretrained models.")
    parser.add_argument("--check_configs", action="store_true",
                        help="Also load every tracked configuration of vision_training/configurations.")
    parsed_arguments = parser.parse_args(args=arguments)
    rows = run_doctor_checks(check_configurations=parsed_arguments.check_configs)
    print_doctor_report(rows=rows)
    return 1 if any(row["status"] == FAILURE_STATUS for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main(arguments=sys.argv[1:]))
