"""
End-to-end smoke run of the repository for a new machine or a new engineer: every step of the lifecycle of a model,
each run through its own command as a user runs it, on a tiny synthetic classification dataset, so that a first day
shows the whole pipeline working within minutes. It generates the dataset
(vision_training/data/synthetic/create_synthetic_dataset.py), writes a configuration from the tracked synthetic
classification configuration with its paths in the output folder, checks it (vision_training/check_configuration.py),
trains it for a few iterations (vision_training/main.py), evaluates its checkpoint
(scripts/evaluation/evaluate_checkpoint.py), exports it in TorchScript and ONNX into a model repository of the output
folder (vision_training/deployment/export_model.py, which runs on a CUDA GPU: both last steps are skipped and named
without one), runs the ONNX model on a test image with ONNX Runtime on the CPU, and closes with a table of what every
step wrote. The output folder defaults to EXPERIMENTS_ROOT/onboarding_smoke of
the .env of the repository; nothing is written elsewhere.
example :
uv run python -m scripts.onboarding.run_smoke_pipeline --skip_tensorrt_check
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import cv2
import numpy as np
import onnxruntime
import torch
import yaml

from pathlib import Path
from rich.table import Table
from typing import Any, Dict, List

from vision_training.configuration_processing.configuration_values import ConfigurationError
from vision_training.configuration_processing.environment_paths import load_repository_environment
from vision_training.deployment.input_contract import check_input_contract
from vision_training.utilities.os_utilities import create_terminal_console, format_path_link, print_color

# Repository root, the folder every step runs from, and the tracked configuration the smoke configuration copies
REPOSITORY_ROOT = Path(__file__).absolute().parents[2]
SOURCE_CONFIGURATION_PATH = (REPOSITORY_ROOT / "vision_training" / "configurations" / "classification" /
                             "configuration_synthetic_shapes.yaml")

# Folder of the smoke run under the EXPERIMENTS_ROOT of .env when --output_folder is not given
DEFAULT_OUTPUT_SUBFOLDER = "onboarding_smoke"

# Split sizes of the tiny dataset, and the settings of the short training: iterations, batch size, image size and the
# interval of its logs, its single checkpoint saved and evaluated at the last iteration
SMOKE_SPLIT_SIZES = {"train": 64, "validation": 16, "test": 16}
SMOKE_TRAINING_SETTINGS = {"number_iterations": 20, "batch_size": 8, "image_size": 128, "information_dump": 10}

# Accuracy line of the evaluation report (Results.txt), read for the closing table
ACCURACY_PATTERN = re.compile(pattern=r"^\s*Accuracy\s+(?P<accuracy>[\d.]+ %)", flags=re.MULTILINE)


def parse_smoke_arguments(arguments: List[str]) -> argparse.Namespace:
    """
    Reads the settings of the smoke run from the command line: its output folder, by default under the EXPERIMENTS_ROOT
    of .env, and whether the export skips the TensorRT engine check, which needs Docker, the Triton image and a GPU.

    Args:
        arguments (List[str]): The command line arguments, without the script name.

    Returns:
        argparse.Namespace: 'output_folder' (absolute) and 'skip_tensorrt_check'.

    Raises:
        SystemExit: With the usage and the error when no output folder is given and .env gives no absolute
            EXPERIMENTS_ROOT.
    """
    parser = argparse.ArgumentParser(prog="uv run python -m scripts.onboarding.run_smoke_pipeline",
                                     description="Generates, checks, trains, evaluates, exports and runs a tiny "
                                                 "synthetic classifier, every step through its own command.")
    parser.add_argument("--output_folder", type=Path, default=None,
                        help=f"Folder of the dataset, run and exports of the smoke run, whose previous smoke run is "
                             f"replaced (default: EXPERIMENTS_ROOT/{DEFAULT_OUTPUT_SUBFOLDER} of .env).")
    parser.add_argument("--skip_tensorrt_check", action="store_true",
                        help="Export without building the TensorRT engine in the Triton container (no Docker or GPU "
                             "needed).")
    parsed_arguments = parser.parse_args(args=arguments)

    # The folder given, or the one of the experiments root of .env
    if parsed_arguments.output_folder is not None:
        parsed_arguments.output_folder = parsed_arguments.output_folder.expanduser().absolute()
        return parsed_arguments
    try:
        environment = load_repository_environment()
    except ConfigurationError as error:
        parser.error(message=f"the .env of the repository is malformed: {' '.join(error.errors)}")
    if environment is None or "EXPERIMENTS_ROOT" not in environment or \
            not Path(environment["EXPERIMENTS_ROOT"]).is_absolute():
        parser.error(message="argument --output_folder: not given, and the .env of the repository gives no absolute "
                             "EXPERIMENTS_ROOT: run 'cp .env.example .env' and set it, or give --output_folder")
    parsed_arguments.output_folder = Path(environment["EXPERIMENTS_ROOT"]) / DEFAULT_OUTPUT_SUBFOLDER
    return parsed_arguments


def run_step(step_name: str, command: List[str], log_folder: Path) -> float:
    """
    Runs one step of the smoke run as its own command from the repository root, its console written to a log file of
    the output folder, and stops the smoke run with that log when the command fails.

    Args:
        step_name (str): The name of the step, naming its log file.
        command (List[str]): The command, the Python of this interpreter first.
        log_folder (Path): The folder of the log files.

    Returns:
        float: The seconds the step took.

    Raises:
        RuntimeError: If the command exits with a code other than 0, naming its log file.
    """
    print_color(color="blue", output=f"{step_name} : {' '.join(command[1:])}")
    log_path = log_folder / f"{step_name.lower().replace(' ', '_')}.log"
    start_time = time.time()
    with open(log_path, "w", encoding="utf-8") as log_file:
        completed_process = subprocess.run(args=command, cwd=REPOSITORY_ROOT, stdout=log_file,
                                           stderr=subprocess.STDOUT, check=False)
    if completed_process.returncode != 0:
        raise RuntimeError(f"The step '{step_name}' failed with exit code {completed_process.returncode}: see "
                           f"{log_path}")
    return time.time() - start_time


def write_smoke_configuration(dataset_folder: Path, experiment_folder: Path, configuration_path: Path) -> None:
    """
    Writes the configuration of the smoke run from the tracked synthetic classification configuration: its folders in
    the output folder, a short training whose only checkpoint is the last iteration, small images and batches, the
    tracking and the diagnosis modes off, every other setting kept as the repository ships it.

    Args:
        dataset_folder (Path): The folder of the tiny dataset.
        experiment_folder (Path): The experiment folder of the smoke run.
        configuration_path (Path): The configuration file written.
    """
    configuration = yaml.safe_load(stream=SOURCE_CONFIGURATION_PATH.read_text(encoding="utf-8"))
    experiment_configuration = configuration["ExperimentConfiguration"]

    # Folders of the output folder in place of the placeholders of the tracked file
    experiment_configuration["experiment_folder"] = str(experiment_folder)
    for split_name in SMOKE_SPLIT_SIZES:
        experiment_configuration[f"{split_name}_data_folder"] = str(dataset_folder / split_name)
    configuration["Data"]["label_mapping"]["mapping_file_path"] = str(dataset_folder / "label_mapping.json")

    # A short training saving and evaluating its last iteration only, without tracking nor diagnosis
    number_iterations = SMOKE_TRAINING_SETTINGS["number_iterations"]
    experiment_configuration.update({"number_iterations": number_iterations,
                                     "weight_saving_iterations": number_iterations,
                                     "intermediate_weight_saving_iterations": 0,
                                     "batch_size": SMOKE_TRAINING_SETTINGS["batch_size"],
                                     "information_dump": SMOKE_TRAINING_SETTINGS["information_dump"]})
    experiment_configuration["tracking"]["activated"] = False
    for mode_name, mode_value in experiment_configuration["diagnosis_modes"].items():
        experiment_configuration["diagnosis_modes"][mode_name] = {**mode_value, "activated": False} \
            if isinstance(mode_value, dict) else False
    configuration["Data"]["image_settings"]["size"] = SMOKE_TRAINING_SETTINGS["image_size"]
    configuration_path.write_text(data=yaml.safe_dump(data=configuration, sort_keys=False), encoding="utf-8")


def find_single_run_folder(experiment_folder: Path) -> Path:
    """
    Finds the run folder the training created in the experiment folder of the smoke run, named after its settings.

    Args:
        experiment_folder (Path): The experiment folder of the smoke run.

    Returns:
        Path: The run folder.

    Raises:
        RuntimeError: If the experiment folder does not hold exactly one run folder.
    """
    run_folders = [path.parent for path in experiment_folder.glob(pattern="*/training_configuration.yaml")]
    if len(run_folders) != 1:
        raise RuntimeError(f"Expected one run folder in {experiment_folder}, found {len(run_folders)}.")
    return run_folders[0]


def run_onnx_runtime_check(model_repository: Path, test_folder: Path) -> Dict[str, Any]:
    """
    Runs the exported ONNX classifier on the first test image with ONNX Runtime on the CPU, as a client of the model
    would: the input contract of the ONNX metadata checked (check_input_contract), the image read in BGR, resized to
    the input size of the contract (longest side, then centred padding for 'keep_ratio', both sides for 'stretch') and
    given as float32 NCHW values in 0-255, the normalization being inside the model.

    Args:
        model_repository (Path): The model repository of the export.
        test_folder (Path): The test split of the tiny dataset.

    Returns:
        Dict[str, Any]: 'model_path', 'image', 'output_name' and 'output_shape' of the first output, and
            'predicted_index', the index of its largest value.

    Raises:
        RuntimeError: If the repository holds no ONNX model, the contract resizes in another way, or the output holds a
            value that is not finite.
    """
    model_paths = sorted(model_repository.rglob(pattern="model.onnx"))
    if not model_paths:
        raise RuntimeError(f"No model.onnx in {model_repository}.")
    session = onnxruntime.InferenceSession(str(model_paths[0]), providers=["CPUExecutionProvider"])
    input_contract = session.get_modelmeta().custom_metadata_map
    check_input_contract(input_contract=input_contract)
    if input_contract["input_resize"] not in ["keep_ratio", "stretch"]:
        raise RuntimeError(f"The smoke check resizes 'keep_ratio' and 'stretch' inputs only, not "
                           f"'{input_contract['input_resize']}'.")

    # First test image resized as the contract says, padded around the centre for keep_ratio
    labels = json.loads((test_folder / "labels.json").read_text(encoding="utf-8"))
    image_path = test_folder / "data" / labels["samples"][0]["file_name"]
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    input_size = int(input_contract["input_size"])
    canvas = np.full(shape=(input_size, input_size, 3), fill_value=float(input_contract["input_padding_value"]),
                     dtype=np.float32)
    scale = input_size / max(image.shape[:2]) if input_contract["input_resize"] == "keep_ratio" else None
    resized_size = (input_size, input_size) if scale is None else \
        (round(image.shape[1] * scale), round(image.shape[0] * scale))
    resized_image = cv2.resize(src=image, dsize=resized_size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    top, left = (input_size - resized_size[1]) // 2, (input_size - resized_size[0]) // 2
    canvas[top:top + resized_size[1], left:left + resized_size[0]] = resized_image

    # One forward pass, its first output finite
    network_input = session.get_inputs()[0]
    outputs = session.run(output_names=None, input_feed={network_input.name: canvas.transpose(2, 0, 1)[None]})
    if not np.isfinite(outputs[0]).all():
        raise RuntimeError(f"The ONNX model gave values that are not finite on {image_path}.")
    return {"model_path": model_paths[0], "image": image_path.name, "output_name": session.get_outputs()[0].name,
            "output_shape": list(outputs[0].shape), "predicted_index": int(np.argmax(outputs[0]))}


def run_smoke_pipeline(output_folder: Path, skip_tensorrt_check: bool) -> Dict[str, Any]:
    """
    Runs every step of the smoke run in turn into the output folder, each through its own command, and gathers what
    the closing table shows.

    Args:
        output_folder (Path): The folder of the dataset, the run, the exports and the logs, whose previous smoke run
            folders (dataset, experiments, model_repository, logs) are replaced.
        skip_tensorrt_check (bool): Export without building the TensorRT engine.

    Returns:
        Dict[str, Any]: The seconds of every step, the run folder, the test accuracy of the evaluation, the exported
            files and the result of the ONNX Runtime check (None without a CUDA GPU, the export being skipped).

    Raises:
        RuntimeError: If a step fails, naming its log file, or the evaluation report holds no accuracy.
    """
    dataset_folder, experiment_folder = output_folder / "dataset", output_folder / "experiments"
    model_repository, log_folder = output_folder / "model_repository", output_folder / "logs"
    configuration_path = output_folder / "smoke_configuration.yaml"

    # A fresh folder for every smoke run, the folders of a previous one replaced
    for folder in [dataset_folder, experiment_folder, model_repository, log_folder]:
        if folder.exists():
            shutil.rmtree(path=folder)
    log_folder.mkdir(parents=True)
    python = sys.executable
    step_seconds = {}

    # Dataset, configuration, check and training
    step_seconds["Dataset"] = run_step(step_name="Dataset", log_folder=log_folder, command=[
        python, "-m", "vision_training.data.synthetic.create_synthetic_dataset", "--task", "classification",
        "--output_folder", str(dataset_folder), "--split_sizes",
        *[f"{split_name}={size}" for split_name, size in SMOKE_SPLIT_SIZES.items()], "--number_workers", "2"])
    write_smoke_configuration(dataset_folder=dataset_folder, experiment_folder=experiment_folder,
                              configuration_path=configuration_path)
    step_seconds["Check"] = run_step(step_name="Check", log_folder=log_folder, command=[
        python, "-m", "vision_training.check_configuration", f"--configuration_path={configuration_path}",
        "--check_paths"])
    step_seconds["Training"] = run_step(step_name="Training", log_folder=log_folder, command=[
        python, "-m", "vision_training.main", f"--configuration_path={configuration_path}"])
    run_folder = find_single_run_folder(experiment_folder=experiment_folder)

    # Evaluation of the last checkpoint, then the export in both formats and ONNX Runtime on a test image, the export
    # building its reference on a CUDA GPU
    step_seconds["Evaluation"] = run_step(step_name="Evaluation", log_folder=log_folder, command=[
        python, "-m", "scripts.evaluation.evaluate_checkpoint", "--experiment_folder", str(run_folder),
        "--track_evaluation", "False"])
    onnx_check = None
    if torch.cuda.is_available():
        export_command = [python, "-m", "vision_training.deployment.export_model", "--experiment_folder",
                          str(run_folder), "--formats", "torchscript", "onnx", "--repository", str(model_repository)]
        step_seconds["Export"] = run_step(step_name="Export", log_folder=log_folder,
                                          command=export_command + (["--skip_tensorrt_check"] if skip_tensorrt_check
                                                                    else []))
        onnx_start_time = time.time()
        onnx_check = run_onnx_runtime_check(model_repository=model_repository, test_folder=dataset_folder / "test")
        step_seconds["ONNX Runtime"] = time.time() - onnx_start_time

    # Test accuracy of the evaluation report, which the evaluation step must have written
    results_path = run_folder / "Checkpoint_Evaluation" / "Results.txt"
    accuracy_match = ACCURACY_PATTERN.search(string=results_path.read_text(encoding="utf-8")) \
        if results_path.is_file() else None
    if accuracy_match is None:
        raise RuntimeError(f"The evaluation step wrote no accuracy line in {results_path}.")
    return {"step_seconds": step_seconds, "run_folder": run_folder, "test_accuracy": accuracy_match.group("accuracy"),
            "exported_files": sorted(path for path in model_repository.rglob(pattern="*") if path.is_file()),
            "onnx_check": onnx_check}


def print_smoke_summary(summary: Dict[str, Any], output_folder: Path) -> None:
    """
    Prints the closing table of the smoke run: every step with its time, the run folder, the test accuracy of the
    evaluated checkpoint (near chance after so few iterations, the run only proving that the pipeline works), the
    exported files and the output of the ONNX model on a test image.

    Args:
        summary (Dict[str, Any]): What run_smoke_pipeline gathered.
        output_folder (Path): The output folder of the smoke run.
    """
    table = Table(title="Smoke Run", title_justify="left")
    table.add_column(header="Step")
    table.add_column(header="Result", overflow="fold")
    for step_name, seconds in summary["step_seconds"].items():
        table.add_row(step_name, f"done in {seconds:.1f} seconds")
    table.add_row("Run folder", str(summary["run_folder"]))
    table.add_row("Test accuracy", f"{summary['test_accuracy']} after "
                                   f"{SMOKE_TRAINING_SETTINGS['number_iterations']} iterations")
    onnx_check = summary["onnx_check"]
    if onnx_check is None:
        table.add_row("Export", "skipped: export_model.py builds its reference on a CUDA GPU, none is visible")
    else:
        table.add_row("Exported files", "\n".join(str(path.relative_to(output_folder))
                                                  for path in summary["exported_files"]))
        table.add_row("ONNX Runtime", f"{onnx_check['output_name']} {onnx_check['output_shape']} on "
                                      f"{onnx_check['image']}, class index {onnx_check['predicted_index']}")
    create_terminal_console(highlight=False, emoji=False).print(table)
    print_color(color="green", output=f"Smoke Run Passed : {format_path_link(path=output_folder)}")


if __name__ == "__main__":
    # Output folder and TensorRT choice read from the command line
    smoke_arguments = parse_smoke_arguments(arguments=sys.argv[1:])
    smoke_summary = run_smoke_pipeline(output_folder=smoke_arguments.output_folder,
                                       skip_tensorrt_check=smoke_arguments.skip_tensorrt_check)
    print_smoke_summary(summary=smoke_summary, output_folder=smoke_arguments.output_folder)
