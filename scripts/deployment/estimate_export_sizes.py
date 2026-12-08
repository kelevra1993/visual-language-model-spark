"""
Export Sizes panel of configurations without launching their trainings: the model of a launch file (or of the saved
configuration of a run) is built on the CPU with random weights, which give the sizes of the trained ones, with the
optimizer and moving average of its configuration, and the size of every file it is turned into (PyTorch weights,
TorchScript, ONNX, TensorRT engines, training checkpoint) is estimated by estimate_export_sizes of
vision_training/deployment/export_size_estimates.py, the panel every training of a task Triton serves prints at launch.
Several configurations are estimated one after the other, so that architectures or image sizes are compared before any
of them is trained; the Export Sizes page of the control panel (vision_training/control_panel/export_size_explorer.py)
runs this script as a job and reads the JSON file it writes. Run as a script with the configuration files given as
arguments (parse_export_size_arguments), its help printed when none is given.
"""

import argparse
import json
import sys
import time
import torch

from pathlib import Path
from typing import Any, Dict, List, Optional

from vision_training.configuration_processing.configuration_loader import prepare_experiment_configuration
from vision_training.configuration_processing.configuration_values import ConfigurationError
from vision_training.configuration_processing.run_name import build_run_name
from vision_training.deployment.export_formats import hide_known_export_warnings
from vision_training.deployment.export_size_estimates import estimate_export_sizes, print_export_size_summary
from vision_training.deployment.export_specifications import INFERENCE_MODEL_CLASSES
from vision_training.models.model_registry import MODEL_DTYPE, TASK_MODEL_CLASSES
from vision_training.utilities.os_utilities import format_path_link

# Threads of the CPU forward pass and trace, few so that the loader workers of the running trainings keep their cores
DEFAULT_THREADS = 4


def build_estimate_optimizer(model: torch.nn.Module, optimizer_name: str) -> torch.optim.Optimizer:
    """
    Builds an optimizer of the class BaseTrainer.create_optimizer builds for 'Optimization.optimizer' (Adam, AdamW, or
    SGD with Nesterov momentum 0.9) over the parameters of the model, so that the checkpoint estimate counts the state
    the training will keep for every parameter; the learning rate and weight decay do not change any size.

    Args:
        model (torch.nn.Module): The model of the configuration.
        optimizer_name (str): 'Optimization.optimizer', 'adam', 'adamw' or 'sgd'.

    Returns:
        torch.optim.Optimizer: The optimizer.

    Raises:
        ValueError: If the optimizer is not one the trainer builds.
    """
    if optimizer_name == "adam":
        return torch.optim.Adam(params=model.parameters(), lr=1e-3)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(params=model.parameters(), lr=1e-3)
    if optimizer_name == "sgd":
        return torch.optim.SGD(params=model.parameters(), lr=1e-3, momentum=0.9, nesterov=True)
    raise ValueError(f"Expected 'Optimization.optimizer' adam, adamw or sgd, got {optimizer_name!r}.")


def estimate_configuration_sizes(configuration_path: Path) -> Dict[str, Any]:
    """
    Estimates the export sizes of one configuration: loaded and checked as a training loads it, its model built on the
    CPU in training mode as at launch, then the Export Sizes panel printed and returned as a record.

    Args:
        configuration_path (Path): A launch file, or the 'training_configuration.yaml' of a run.

    Returns:
        Dict[str, Any]: 'configuration_path', 'task', 'run_name', 'image_size', and either 'errors' (an invalid
            configuration, a task Triton does not serve) or the 'exported_parameters', 'total_parameters', 'rows'
            (label, lowest and highest bytes, method), 'seconds' and 'errors' of the estimate.
    """
    record: Dict[str, Any] = {"configuration_path": str(configuration_path), "task": None, "run_name": None,
                              "image_size": None, "rows": [], "errors": []}
    try:
        experiment_configuration, model_configuration = prepare_experiment_configuration(
            configuration_path=configuration_path)
    except ConfigurationError as error:
        record["errors"] = list(error.errors)
        return record
    task = experiment_configuration["task"]
    record.update({"task": task, "run_name": build_run_name(experiment_configuration=experiment_configuration,
                                                            model_configuration=model_configuration),
                   "image_size": model_configuration["Data"]["image_settings"]["size"]})
    if task not in INFERENCE_MODEL_CLASSES:
        record["errors"] = [f"The task {task} is not exported (no inference model), so it has no export sizes."]
        return record

    # Model of the configuration in training mode with the optimizer and moving average of its configuration
    model = TASK_MODEL_CLASSES[task](configuration=model_configuration, device=torch.device("cpu"), dtype=MODEL_DTYPE)
    optimization_configuration = model_configuration["Optimization"]
    export_sizes = estimate_export_sizes(
        task=task, model=model.train(),
        optimizer=build_estimate_optimizer(model=model, optimizer_name=optimization_configuration["optimizer"]),
        keeps_moving_average=optimization_configuration["exponential_moving_average"]["activated"])
    print_export_size_summary(export_sizes=export_sizes)
    record.update({"exported_parameters": export_sizes["exported_parameters"],
                   "total_parameters": export_sizes["total_parameters"],
                   "rows": [dict(row) for row in export_sizes["rows"]], "seconds": export_sizes["seconds"],
                   "errors": list(export_sizes["errors"])})
    return record


def estimate_export_sizes_of_configurations(configuration_paths: List[Path], output_json: Optional[Path],
                                            threads: int) -> List[Dict[str, Any]]:
    """
    Estimates the export sizes of every configuration in turn and writes the records to a JSON file after each one,
    so that the page following the job shows the first estimates while the next ones run.

    Args:
        configuration_paths (List[Path]): The configuration files.
        output_json (Path): The JSON file of the records, written again after every configuration; None to only print.
        threads (int): The threads of the CPU forward pass and trace.

    Returns:
        List[Dict[str, Any]]: The record of every configuration (estimate_configuration_sizes).

    Raises:
        FileNotFoundError: If a configuration file does not exist, before any estimate.
    """
    missing_paths = [path for path in configuration_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Missing configuration files: {[str(path) for path in missing_paths]}.")
    torch.set_num_threads(threads)
    records = []
    for configuration_index, configuration_path in enumerate(configuration_paths, start=1):
        print(f"\nConfiguration {configuration_index} of {len(configuration_paths)} : "
              f"{format_path_link(path=configuration_path)}", flush=True)
        start_time = time.perf_counter()
        record = estimate_configuration_sizes(configuration_path=configuration_path)
        record["total_seconds"] = time.perf_counter() - start_time
        for error in record["errors"]:
            print(f"   {error}", flush=True)
        records.append(record)
        if output_json is not None:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(obj={"complete": configuration_index == len(configuration_paths),
                                                   "records": records}, indent=2))
    return records


def parse_export_size_arguments(arguments: List[str]) -> argparse.Namespace:
    """
    Reads the configuration files, the JSON output and the threads from the command line; launched without any
    argument, the script prints the help of every argument and stops. A '~' left by the shell at the start of a path is
    expanded to the home folder.

    Args:
        arguments (List[str]): The command line arguments, without the script name.

    Returns:
        argparse.Namespace: The arguments of estimate_export_sizes_of_configurations.
    """
    parser = argparse.ArgumentParser(
        prog="uv run python -m scripts.deployment.estimate_export_sizes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Prints the Export Sizes panel of configurations without training them: the model is built on\n"
                    "the CPU and the size of every exported file and of the checkpoints is estimated.",
        epilog="Example, two launch files compared:\n"
               "  uv run python -m scripts.deployment.estimate_export_sizes \\\n"
               "      --configuration_paths \\\n"
               "      vision_training/configurations/classification/configuration_small_model.yaml \\\n"
               "      vision_training/configurations/classification/configuration_medium_model.yaml")
    parser.add_argument("--configuration_paths", type=Path, nargs="+", required=True,
                        help="Launch files, or 'training_configuration.yaml' files of runs (required).")
    parser.add_argument("--output_json", type=Path, default=None,
                        help="JSON file of the estimates, written after every configuration (default: none, the "
                             "panels are only printed).")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS,
                        help="CPU threads of the forward pass and of the trace (default: %(default)s).")
    if not arguments:
        parser.print_help()
        sys.exit(0)
    parsed_arguments = parser.parse_args(args=arguments)
    parsed_arguments.configuration_paths = [path.expanduser() for path in parsed_arguments.configuration_paths]
    if parsed_arguments.output_json is not None:
        parsed_arguments.output_json = parsed_arguments.output_json.expanduser()
    return parsed_arguments


if __name__ == "__main__":
    # Configuration files read from the command line, the help printed when none is given
    export_size_arguments = parse_export_size_arguments(arguments=sys.argv[1:])

    # The harmless library warnings printed while tracing are always hidden
    hide_known_export_warnings()
    estimate_export_sizes_of_configurations(configuration_paths=export_size_arguments.configuration_paths,
                                            output_json=export_size_arguments.output_json,
                                            threads=export_size_arguments.threads)
