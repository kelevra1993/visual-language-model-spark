"""
Tests of the distributed data parallel training of the trainers of vision_training/trainers, in two processes on the
CPU (gloo) started as torchrun starts them: the trainer of every task trains on two disjoint shares of the training
batches, ends with the same weights in both processes and leaves every file of the run to the first process, a
LeJEPA self-supervised run included, whose SIGReg loss averages its statistics over the processes; a non-finite loss
of one process is skipped by both, a stop asked in one process stops both at the same iteration with the last
checkpoint saved, an error of one process alone ends the training of both, a run resumes from one process to two and
back, two processes finding different checkpoints refuse to train together, and the diagnosis modes are refused.
"""

import hashlib
import json
import os
import signal
import pytest
import torch
import torch.multiprocessing as torch_multiprocessing
import yaml

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from tests.trainers.test_distributed import NUMBER_TEST_PROCESSES, find_free_port, join_test_processes
from tests.trainers.test_optional_validation_loader import TASK_SMOKE_SETTINGS
from vision_training.configuration_processing import environment_paths
from vision_training.configuration_processing.configuration_loader import load_experiment_configuration
from vision_training.core.contracts import SAMPLE_IDENTIFIERS_KEY
from vision_training.core.task_registry import get_trainer_class
from vision_training.data.synthetic.create_synthetic_dataset import create_synthetic_dataset
from vision_training.trainers import base_trainer
from vision_training.trainers.base_trainer import BaseTrainer
from vision_training.trainers.checkpointing import get_last_checkpoint_iteration
from vision_training.trainers.distributed import DistributedContext, cleanup_distributed

# Training iterations of the runs of the tests, saving at iteration 2 and evaluating at iteration 4 (smoke schedules)
NUMBER_TEST_ITERATIONS = 4

# Events a test process can meet at a chosen training step (ProcessHooks)
HOOK_NAMES = ("non_finite_step", "stop_step", "error_step")


class ProcessHooks:
    """
    Wraps the training step, the forward pass and the optimizer step of the trainer of a test process, to record the
    samples of its training batches and its optimizer steps, and to make it meet, at a chosen training step, a
    non-finite loss, a stop signal or an error of its own.
    """

    def __init__(self, trainer: BaseTrainer, non_finite_step: Optional[int], stop_step: Optional[int],
                 error_step: Optional[int]) -> None:
        """
        Replaces the methods of the trainer by those of the hooks.

        Args:
            trainer (BaseTrainer): The trainer of the process.
            non_finite_step (Optional[int]): The training step, counted from 1, whose losses become NaN, None for none.
            stop_step (Optional[int]): The training step before which the process sends itself SIGINT, None for none.
            error_step (Optional[int]): The training step raising an error in this process alone, None for none.
        """
        self.trainer = trainer
        self.non_finite_step = non_finite_step
        self.stop_step = stop_step
        self.error_step = error_step
        self.original_training_step: Callable[..., torch.Tensor] = trainer.run_training_step
        self.original_forward_pass: Callable[..., Dict[str, Any]] = trainer.forward_pass
        self.original_optimizer_step: Callable[..., None] = trainer.step_optimizer
        self.training_steps = 0
        self.optimizer_steps = 0
        self.batch_samples: List[List[int]] = []
        trainer.run_training_step = self.run_training_step
        trainer.forward_pass = self.forward_pass
        trainer.step_optimizer = self.step_optimizer

    def run_training_step(self, batch: Dict[str, Any], iteration: int,
                          tracker_dictionary: Optional[Dict[str, Any]]) -> torch.Tensor:
        """
        Records the samples of the training batch, sends the stop signal or raises the error of the chosen step, then
        runs the training step of the trainer.

        Args:
            batch (Dict[str, Any]): The training batch.
            iteration (int): The training iteration.
            tracker_dictionary (Optional[Dict[str, Any]]): The training trackers of the interval.

        Returns:
            torch.Tensor: The total training loss of the batch.

        Raises:
            RuntimeError: At the error step of this process.
        """
        self.training_steps += 1
        if SAMPLE_IDENTIFIERS_KEY in batch:
            self.batch_samples.append(batch[SAMPLE_IDENTIFIERS_KEY].tolist())
        if self.training_steps == self.stop_step:
            os.kill(os.getpid(), signal.SIGINT)
        if self.training_steps == self.error_step:
            raise RuntimeError("Error met by this process alone.")
        return self.original_training_step(batch=batch, iteration=iteration, tracker_dictionary=tracker_dictionary)

    def forward_pass(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs the forward pass of the trainer, its losses becoming NaN at the non-finite step of this process.

        Args:
            batch (Dict[str, Any]): The prepared batch.

        Returns:
            Dict[str, Any]: The outputs of the forward pass.
        """
        model_outputs = self.original_forward_pass(batch=batch)
        if not self.trainer.model.training or self.training_steps != self.non_finite_step:
            return model_outputs
        return {output_key: output_value * float("nan") if output_key.endswith("_loss") else output_value
                for output_key, output_value in model_outputs.items()}

    def step_optimizer(self, iteration: int) -> None:
        """
        Counts the optimizer step, then runs it.

        Args:
            iteration (int): The training iteration.
        """
        self.optimizer_steps += 1
        self.original_optimizer_step(iteration=iteration)


def build_trainer(configuration_path: Path) -> BaseTrainer:
    """
    Builds the trainer of a configuration file exactly like main.py does.

    Args:
        configuration_path (Path): The configuration file.

    Returns:
        BaseTrainer: The trainer of its task.
    """
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    return get_trainer_class(task=experiment_configuration["task"])(
        experiment_configuration=experiment_configuration, model_configuration=model_configuration,
        configuration_path=configuration_path)


def hash_parameters(trainer: BaseTrainer) -> str:
    """
    Hashes the trainable parameters of the model of a trainer, the same in every process of a distributed training
    after every step (its buffers, updated by the batches of every process, being copied from the first process at the
    start of every forward pass only).

    Args:
        trainer (BaseTrainer): The trainer.

    Returns:
        str: The SHA-256 of the parameters, in their order.
    """
    parameter_hash = hashlib.sha256()
    for parameter in trainer.model.parameters():
        parameter_hash.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return parameter_hash.hexdigest()


def train_in_process(process_index: int, port: int, environment_file: str, configuration_files: List[str],
                     hook_steps: Dict[str, Dict[int, int]], output_folder: str) -> None:
    """
    Trains the run of a configuration file in one of the test processes, as main.py does under torchrun, with the hooks
    of the process, and writes what it saw to 'process_<rank>.json' of the output folder.

    Args:
        process_index (int): The rank of the process, given by torch.multiprocessing.spawn.
        port (int): The port of the rendezvous.
        environment_file (str): The '.env' file of the test, read by the configuration loader.
        configuration_files (List[str]): The configuration file of every process, by rank.
        hook_steps (Dict[str, Dict[int, int]]): The 'non_finite_step', 'stop_step' and 'error_step' of the processes
            meeting them, keyed by rank.
        output_folder (str): The folder receiving the results of every process.
    """
    join_test_processes(process_index=process_index, port=port)
    environment_paths.ENVIRONMENT_FILE_PATH = Path(environment_file)
    try:
        trainer = build_trainer(configuration_path=Path(configuration_files[process_index]))
        hooks = ProcessHooks(trainer=trainer, **{
            hook_name: hook_steps[hook_name][process_index]
            if hook_name in hook_steps and process_index in hook_steps[hook_name] else None
            for hook_name in HOOK_NAMES})
        start_iteration = trainer.start_iteration
        trainer.run_training_loop()
        results = {"start_iteration": start_iteration, "parameter_hash": hash_parameters(trainer=trainer),
                   "batch_samples": hooks.batch_samples, "optimizer_steps": hooks.optimizer_steps,
                   "training_steps": hooks.training_steps, "experiment_folder": str(trainer.experiment_folder)}
    finally:
        cleanup_distributed()
    (Path(output_folder) / f"process_{process_index}.json").write_text(data=json.dumps(obj=results))


def prepare_task_run(temporary_directory: Path, task_name: str, number_iterations: int,
                     configuration_settings: Optional[Dict[str, Any]] = None) -> Path:
    """
    Generates the small dataset of a task and writes its smoke configuration (TASK_SMOKE_SETTINGS), with the training
    and validation splits twice as large so that every process gets the batches a single process would.

    Args:
        temporary_directory (Path): The pytest temporary directory.
        task_name (str): The task, a key of TASK_SMOKE_SETTINGS.
        number_iterations (int): The training iterations of the run.
        configuration_settings (Optional[Dict[str, Any]]): The settings given to the write_smoke_configuration of the
            task in place of those of TASK_SMOKE_SETTINGS, e.g. the LeJEPA method of the self-supervised task, or
            None for those. Defaults to None.

    Returns:
        Path: The configuration file of the run.
    """
    task_settings = TASK_SMOKE_SETTINGS[task_name]
    smoke_module = task_settings["module"]
    dataset_settings = dict(task_settings["dataset_settings"])
    dataset_settings["split_sizes"] = {split_name: NUMBER_TEST_PROCESSES * split_size if split_name != "test" else
                                       split_size for split_name, split_size in dataset_settings["split_sizes"].items()}
    dataset_folder = temporary_directory / "synthetic_dataset"
    if not dataset_folder.exists():
        create_synthetic_dataset(output_folder=str(dataset_folder), image_size=smoke_module.SMOKE_IMAGE_SIZE,
                                 number_workers=1, **dataset_settings)
    configuration_path = smoke_module.write_smoke_configuration(temporary_directory=temporary_directory,
                                                                dataset_folder=dataset_folder,
                                                                number_iterations=number_iterations,
                                                                **(task_settings["configuration_settings"]
                                                                   if configuration_settings is None
                                                                   else configuration_settings))

    # The receptive field printed by some smoke configurations left out, which changes nothing to the training
    configuration = yaml.safe_load(stream=configuration_path.read_text())
    configuration["ExperimentConfiguration"]["diagnosis_modes"]["compute_receptive_field"] = False
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))
    return configuration_path


def write_configuration_copy(configuration_path: Path, experiment_folder: Path, number_iterations: int) -> Path:
    """
    Writes a copy of a configuration file with another experiment folder and number of iterations.

    Args:
        configuration_path (Path): The configuration file.
        experiment_folder (Path): The 'ExperimentConfiguration.experiment_folder' of the copy.
        number_iterations (int): The 'ExperimentConfiguration.number_iterations' of the copy.

    Returns:
        Path: The written copy, next to the configuration file.
    """
    configuration = yaml.safe_load(stream=configuration_path.read_text())
    configuration["ExperimentConfiguration"].update({"experiment_folder": str(experiment_folder),
                                                     "number_iterations": number_iterations})
    copy_path = configuration_path.with_name(f"{experiment_folder.name}_{number_iterations}_{configuration_path.name}")
    copy_path.write_text(data=yaml.safe_dump(data=configuration))
    return copy_path


def run_processes(temporary_directory: Path, configuration_files: List[Path],
                  hook_steps: Optional[Dict[str, Dict[int, int]]] = None) -> List[Dict[str, Any]]:
    """
    Trains the runs of the configuration files in two processes started as torchrun starts them, every process with
    its own configuration file, and reads what every process saw.

    Args:
        temporary_directory (Path): The pytest temporary directory, receiving the results.
        configuration_files (List[Path]): The configuration file of every process, by rank.
        hook_steps (Optional[Dict[str, Dict[int, int]]]): The hook steps of the processes (train_in_process), None
            for none.

    Returns:
        List[Dict[str, Any]]: The results of every process, by rank.
    """
    output_folder = temporary_directory / f"results_{find_free_port()}"
    output_folder.mkdir()
    torch_multiprocessing.spawn(fn=train_in_process, args=(
        find_free_port(), str(environment_paths.ENVIRONMENT_FILE_PATH), [str(path) for path in configuration_files],
        hook_steps or {}, str(output_folder)), nprocs=NUMBER_TEST_PROCESSES, join=True)
    return [json.loads(s=(output_folder / f"process_{process_index}.json").read_text())
            for process_index in range(NUMBER_TEST_PROCESSES)]


@pytest.mark.parametrize(argnames="task_name", argvalues=list(TASK_SMOKE_SETTINGS))
def test_every_task_trains_in_two_processes(tmp_path: Path, task_name: str) -> None:
    """
    Verifies, for the trainer of every task, that two processes train on disjoint shares of the training samples, end
    with the same weights after every step averaged their gradients, and that the first process alone writes the run:
    the second one, given another experiment folder, creates nothing there, while the first one saves its checkpoints.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task_name (str): The task whose trainer is tested, a key of TASK_SMOKE_SETTINGS.
    """
    configuration_path = prepare_task_run(temporary_directory=tmp_path, task_name=task_name,
                                          number_iterations=NUMBER_TEST_ITERATIONS)
    second_process_configuration_path = write_configuration_copy(
        configuration_path=configuration_path, experiment_folder=tmp_path / "second_process_experiments",
        number_iterations=NUMBER_TEST_ITERATIONS)
    first_results, second_results = run_processes(
        temporary_directory=tmp_path, configuration_files=[configuration_path, second_process_configuration_path])

    # Every step taken by both processes, which end with the same weights
    for results in [first_results, second_results]:
        assert results["start_iteration"] == 1 and results["optimizer_steps"] == NUMBER_TEST_ITERATIONS
    assert first_results["parameter_hash"] == second_results["parameter_hash"]

    # The first batches of the two processes share no sample
    if first_results["batch_samples"]:
        assert not set(first_results["batch_samples"][0]) & set(second_results["batch_samples"][0])

    # The run written by the first process only
    assert get_last_checkpoint_iteration(
        weights_directory=Path(first_results["experiment_folder"]) / "Weights") == NUMBER_TEST_ITERATIONS
    assert not (tmp_path / "second_process_experiments").exists()


def test_lejepa_run_trains_in_two_processes(tmp_path: Path) -> None:
    """
    Verifies that a LeJEPA self-supervised run trains in two processes: its SIGReg loss averages the statistics of
    the embeddings over the processes inside the forward pass of every training and validation batch
    (average_across_processes), a collective call both processes must reach together, and the run takes every step,
    ends with the same weights in both processes and is written by the first one, evaluation included.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = prepare_task_run(temporary_directory=tmp_path, task_name="self_supervised",
                                          number_iterations=NUMBER_TEST_ITERATIONS,
                                          configuration_settings={"method": "lejepa"})
    second_process_configuration_path = write_configuration_copy(
        configuration_path=configuration_path, experiment_folder=tmp_path / "second_process_experiments",
        number_iterations=NUMBER_TEST_ITERATIONS)
    first_results, second_results = run_processes(
        temporary_directory=tmp_path, configuration_files=[configuration_path, second_process_configuration_path])

    # Every step taken by both processes, which end with the same weights
    for results in [first_results, second_results]:
        assert results["start_iteration"] == 1 and results["optimizer_steps"] == NUMBER_TEST_ITERATIONS
    assert first_results["parameter_hash"] == second_results["parameter_hash"]
    assert "LEJEPA-W0.05-L2x32" in Path(first_results["experiment_folder"]).name

    # The run written and evaluated by the first process only
    experiment_folder = Path(first_results["experiment_folder"])
    assert get_last_checkpoint_iteration(weights_directory=experiment_folder / "Weights") == NUMBER_TEST_ITERATIONS
    assert (experiment_folder / "Results.txt").exists()
    assert not (tmp_path / "second_process_experiments").exists()


def test_non_finite_loss_of_one_process_is_skipped_by_both(tmp_path: Path) -> None:
    """
    Verifies that a NaN loss in the second process alone makes both processes skip the optimizer step of that
    iteration, the averaged loss being NaN in both, and that both go on training with the same weights.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = prepare_task_run(temporary_directory=tmp_path, task_name="classification",
                                          number_iterations=NUMBER_TEST_ITERATIONS)
    first_results, second_results = run_processes(
        temporary_directory=tmp_path, configuration_files=[configuration_path, configuration_path],
        hook_steps={"non_finite_step": {1: 2}})
    for results in [first_results, second_results]:
        assert results["training_steps"] == NUMBER_TEST_ITERATIONS
        assert results["optimizer_steps"] == NUMBER_TEST_ITERATIONS - 1
    assert first_results["parameter_hash"] == second_results["parameter_hash"]


def test_stop_signal_of_one_process_stops_both(tmp_path: Path) -> None:
    """
    Verifies that Ctrl+C reaching the second process alone during the training stops both processes at the end of the
    same iteration instead of interrupting it, the first process saving the checkpoint of the last step.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = prepare_task_run(temporary_directory=tmp_path, task_name="classification",
                                          number_iterations=NUMBER_TEST_ITERATIONS + 4)
    first_results, second_results = run_processes(
        temporary_directory=tmp_path, configuration_files=[configuration_path, configuration_path],
        hook_steps={"stop_step": {1: 3}})
    for results in [first_results, second_results]:
        assert results["training_steps"] == results["optimizer_steps"] == 3
    assert first_results["parameter_hash"] == second_results["parameter_hash"]
    assert get_last_checkpoint_iteration(weights_directory=Path(first_results["experiment_folder"]) / "Weights") == 3


def test_error_of_one_process_ends_the_training_of_both(tmp_path: Path) -> None:
    """
    Verifies that an error met by the second process alone, which the first one never sees, ends the training of both
    processes with an error instead of leaving the first one waiting for its gradients.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = prepare_task_run(temporary_directory=tmp_path, task_name="classification",
                                          number_iterations=NUMBER_TEST_ITERATIONS)
    with pytest.raises(expected_exception=torch_multiprocessing.ProcessRaisedException,
                       match="met an error the other processes did not see"):
        run_processes(temporary_directory=tmp_path, configuration_files=[configuration_path, configuration_path],
                      hook_steps={"error_step": {1: 2}})


def test_run_resumes_from_one_process_to_two_and_back(tmp_path: Path) -> None:
    """
    Verifies that a run trained by a single process resumes in two processes from its last checkpoint, both reading it
    and ending with the same weights, and that the checkpoint of the two processes resumes in a single process.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = prepare_task_run(temporary_directory=tmp_path, task_name="classification", number_iterations=2)
    single_process_trainer = build_trainer(configuration_path=configuration_path)
    single_process_trainer.run_training_loop()

    # Two processes resume at iteration 3 and save iteration 4
    longer_configuration_path = write_configuration_copy(
        configuration_path=configuration_path, experiment_folder=tmp_path / "experiments",
        number_iterations=NUMBER_TEST_ITERATIONS)
    first_results, second_results = run_processes(
        temporary_directory=tmp_path, configuration_files=[longer_configuration_path, longer_configuration_path])
    assert first_results["start_iteration"] == second_results["start_iteration"] == 3
    assert first_results["parameter_hash"] == second_results["parameter_hash"]

    # A single process resumes from the checkpoint of the two processes
    final_configuration_path = write_configuration_copy(
        configuration_path=configuration_path, experiment_folder=tmp_path / "experiments",
        number_iterations=NUMBER_TEST_ITERATIONS + 1)
    resumed_trainer = build_trainer(configuration_path=final_configuration_path)
    assert resumed_trainer.start_iteration == NUMBER_TEST_ITERATIONS + 1
    assert hash_parameters(trainer=resumed_trainer) == first_results["parameter_hash"]


def test_processes_finding_different_checkpoints_refuse_to_train(tmp_path: Path) -> None:
    """
    Verifies that two processes resuming from different checkpoints, the second one reading another experiment folder
    without the checkpoint of the run, stop the launch with an error naming the iterations, instead of training apart
    with their own optimizer states.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = prepare_task_run(temporary_directory=tmp_path, task_name="classification", number_iterations=2)
    build_trainer(configuration_path=configuration_path).run_training_loop()
    second_process_configuration_path = write_configuration_copy(
        configuration_path=configuration_path, experiment_folder=tmp_path / "other_experiments", number_iterations=2)
    with pytest.raises(expected_exception=torch_multiprocessing.ProcessRaisedException,
                       match="process 1 found start_iteration = 1 instead of 3"):
        run_processes(temporary_directory=tmp_path,
                      configuration_files=[configuration_path, second_process_configuration_path])


def test_diagnosis_modes_are_refused_in_a_distributed_training(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that a diagnosis mode ending the program is refused by a process of a distributed training before
    anything is built, the diagnoses running in a single process.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture giving the trainer the context of a distributed process.
    """
    configuration_path = prepare_task_run(temporary_directory=tmp_path, task_name="classification", number_iterations=2)
    configuration = yaml.safe_load(stream=configuration_path.read_text())
    configuration["ExperimentConfiguration"]["diagnosis_modes"]["view_input_images"] = True
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))
    distributed_context = DistributedContext(enabled=True, rank=0, local_rank=0, world_size=2, shared_seed=0,
                                             coordination_group=None)
    monkeypatch.setattr(target=base_trainer, name="get_distributed_context", value=lambda: distributed_context)
    with pytest.raises(expected_exception=ValueError, match="run in a single process"):
        build_trainer(configuration_path=configuration_path)
