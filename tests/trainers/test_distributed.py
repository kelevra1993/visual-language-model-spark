"""
Tests of the helpers of the distributed data parallel training of vision_training/trainers/distributed.py: a launch
without torchrun stays a single process without process group, the stop signals become stop requests, and, in two
processes on the CPU (gloo), the shared seed, the averaged metrics with their stop requests and non-finite losses, the
check of the launch values, the waits for the first process, the averaged gradients of the wrapped model, through
its forward and through another of its methods, and the average of a tensor over the processes with its gradients,
which makes the SIGReg loss of the self-supervised task the one of the whole batch.
"""

import json
import os
import random
import signal
import socket
import time
import pytest
import torch
import torch.multiprocessing as torch_multiprocessing

from pathlib import Path
from typing import Any, Dict
from torch import nn

from vision_training.losses.self_supervised_losses import compute_sigreg_loss
from vision_training.trainers import distributed
from vision_training.trainers.distributed import (ModelMethodRouter, StopRequest, average_across_processes,
                                                  average_metrics_across_processes, check_processes_agree,
                                                  cleanup_distributed, get_distributed_context,
                                                  initialize_distributed, main_process_first, request_stop_on_signals,
                                                  shared_python_random_state, sum_across_processes,
                                                  wrap_training_model)

# Number of processes of the distributed tests, each on the CPU
NUMBER_TEST_PROCESSES = 2

# Images of every process, random directions and seed of the SIGReg loss computed by the distributed tests
SIGREG_IMAGES_PER_PROCESS = 4
SIGREG_NUMBER_DIRECTIONS = 16
SIGREG_SEED = 3


def create_sigreg_embeddings() -> torch.Tensor:
    """
    Creates the embeddings of the two views of the images of every test process, the same in every process, each one
    then taking its own images.

    Returns:
        torch.Tensor: The [2, NUMBER_TEST_PROCESSES * SIGREG_IMAGES_PER_PROCESS, 6] embeddings.
    """
    generator = torch.Generator().manual_seed(21)
    return torch.randn(size=(2, NUMBER_TEST_PROCESSES * SIGREG_IMAGES_PER_PROCESS, 6), generator=generator)


class DoublingModel(nn.Module):
    """
    Small model of the router tests: a linear layer, called by its forward or by another method doubling its output,
    as forward_detection_stages is called by the detection distillation.
    """

    def __init__(self) -> None:
        """
        Builds the linear layer with the same weights in every process.
        """
        super().__init__()
        torch.manual_seed(seed=0)
        self.linear = nn.Linear(in_features=3, out_features=1)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Applies the linear layer.

        Args:
            input_tensor (torch.Tensor): The [B, 3] inputs.

        Returns:
            torch.Tensor: The [B, 1] outputs.
        """
        return self.linear(input_tensor)

    def forward_doubled(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Applies the linear layer and doubles its output, a method other than forward.

        Args:
            input_tensor (torch.Tensor): The [B, 3] inputs.

        Returns:
            torch.Tensor: The [B, 1] doubled outputs.
        """
        return 2 * self.linear(input_tensor)


def find_free_port() -> int:
    """
    Finds a free port of the machine for the rendezvous of the test processes.

    Returns:
        int: The port.
    """
    with socket.socket(family=socket.AF_INET, type=socket.SOCK_STREAM) as probe_socket:
        probe_socket.bind(("127.0.0.1", 0))
        return probe_socket.getsockname()[1]


def join_test_processes(process_index: int, port: int) -> None:
    """
    Sets the environment torchrun gives a process of a distributed training on one machine, on the CPU, and joins the
    other test processes (initialize_distributed).

    Args:
        process_index (int): The rank of the process.
        port (int): The port of the rendezvous.
    """
    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(process_index),
                       "LOCAL_RANK": str(process_index), "WORLD_SIZE": str(NUMBER_TEST_PROCESSES),
                       "CUDA_VISIBLE_DEVICES": ""})
    initialize_distributed()


def run_helper_checks(process_index: int, port: int, output_folder: str) -> None:
    """
    Runs every helper of the distributed training in one of the test processes and writes what it saw to
    'process_<rank>.json' of the output folder, for test_helpers_in_two_processes.

    Args:
        process_index (int): The rank of the process, given by torch.multiprocessing.spawn.
        port (int): The port of the rendezvous.
        output_folder (str): The folder receiving the results of every process.
    """
    join_test_processes(process_index=process_index, port=port)
    context = get_distributed_context()
    device = torch.device("cpu")
    results: Dict[str, Any] = {"enabled": context.enabled, "rank": context.rank, "world_size": context.world_size,
                               "shared_seed": context.shared_seed}
    try:
        # Metrics of different values, a metric given by the first process only, and a stop asked by the second one
        metric_dictionary = {"total_loss": torch.tensor(data=1.0 + 2 * process_index)}
        if process_index == 0:
            metric_dictionary["accuracy"] = torch.tensor(data=0.5)
        results["averaged_metrics"], results["stop_requested"] = average_metrics_across_processes(
            metric_dictionary=metric_dictionary, metric_keys=["total_loss", "accuracy", "missing"],
            stop_requested=process_index == 1, device=device)

        # A non-finite loss of the second process makes the averaged loss non-finite in both
        non_finite_metrics, _ = average_metrics_across_processes(
            metric_dictionary={"total_loss": torch.tensor(data=float("nan") if process_index == 1 else 1.0)},
            metric_keys=["total_loss"], stop_requested=False, device=device)
        results["non_finite_loss"] = str(non_finite_metrics["total_loss"])
        results["summed_count"] = sum_across_processes(value=process_index + 1, device=device)

        # Same launch values pass, a value of the second process differing from the first one stops both
        check_processes_agree(distributed_context=context, launch_values={"start_iteration": 5})
        try:
            check_processes_agree(distributed_context=context,
                                  launch_values={"start_iteration": 5, "label_count": 3 + process_index})
            results["disagreement"] = None
        except ValueError as error:
            results["disagreement"] = str(error)

        # The second process starts the block once the first one has written its file
        with main_process_first(distributed_context=context):
            if process_index == 0:
                time.sleep(0.5)
                (Path(output_folder) / "written_first.txt").write_text(data="first")
            results["file_found_in_block"] = (Path(output_folder) / "written_first.txt").is_file()

        # Same draws under the shared seed, the own generator of every process given back after
        random.seed(a=100 + process_index)
        with shared_python_random_state(distributed_context=context):
            results["shared_draw"] = random.random()
        results["own_draw"] = random.random()

        # Gradients of different inputs averaged over the processes, through the forward and through another method
        model = DoublingModel()
        training_model = wrap_training_model(model=model, distributed_context=context, finds_unused_parameters=False)
        inputs = torch.full(size=(2, 3), fill_value=float(process_index + 1))
        training_model(input_tensor=inputs).sum().backward()
        results["forward_gradient"] = model.linear.weight.grad.tolist()
        model.zero_grad()
        training_model(method_name="forward_doubled", input_tensor=inputs).sum().backward()
        results["method_gradient"] = model.linear.weight.grad.tolist()

        # Values 1 and 2 of the processes averaged with their gradients, the loss of every process weighing the
        # average by its own factor
        process_values = torch.tensor(data=[float(process_index + 1)], requires_grad=True)
        process_average = average_across_processes(values=process_values)
        ((process_index + 1) * process_average.square()).sum().backward()
        results["process_average"] = process_average.tolist()
        results["process_average_gradient"] = process_values.grad.tolist()

        # SIGReg loss of the images of this process, measured on the images of both
        first_image = process_index * SIGREG_IMAGES_PER_PROCESS
        process_embeddings = create_sigreg_embeddings()[:, first_image:first_image + SIGREG_IMAGES_PER_PROCESS]
        process_embeddings.requires_grad_(requires_grad=True)
        sigreg_loss = compute_sigreg_loss(embeddings=process_embeddings, seed=SIGREG_SEED,
                                          number_directions=SIGREG_NUMBER_DIRECTIONS)
        sigreg_loss.backward()
        results["sigreg_loss"] = float(sigreg_loss.detach())
        results["sigreg_gradient"] = process_embeddings.grad.tolist()
    finally:
        cleanup_distributed()
    (Path(output_folder) / f"process_{process_index}.json").write_text(data=json.dumps(obj=results))


def test_launch_without_torchrun_is_a_single_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that a launch without WORLD_SIZE, or with a single process, starts no process group and gives the single
    process context, which writes the files of the run, and that ending it does nothing.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest fixture setting the environment of the launch.
    """
    monkeypatch.delenv(name="WORLD_SIZE", raising=False)
    context = initialize_distributed()
    assert context is distributed.SINGLE_PROCESS_CONTEXT and get_distributed_context() is context
    assert not context.enabled and context.is_main_process and not torch.distributed.is_initialized()

    monkeypatch.setenv(name="WORLD_SIZE", value="1")
    assert not initialize_distributed().enabled and not torch.distributed.is_initialized()
    cleanup_distributed()
    assert get_distributed_context() is distributed.SINGLE_PROCESS_CONTEXT


def test_single_process_helpers_change_nothing() -> None:
    """
    Verifies that without distribution the training model is the router calling the model unchanged, its forward and
    its other methods, that the random generator of Python is left as it is, and that the checks and waits do nothing.
    """
    context = distributed.SINGLE_PROCESS_CONTEXT
    model = DoublingModel()
    training_model = wrap_training_model(model=model, distributed_context=context, finds_unused_parameters=False)
    inputs = torch.ones(size=(2, 3))
    assert isinstance(training_model, ModelMethodRouter) and training_model.model is model
    assert torch.equal(training_model(input_tensor=inputs), model(input_tensor=inputs))
    assert torch.equal(training_model(method_name="forward_doubled", input_tensor=inputs),
                       model.forward_doubled(input_tensor=inputs))

    # The draws continue the sequence of the generator, as if the block were not there
    random.seed(a=7)
    expected_draws = [random.random() for _ in range(2)]
    random.seed(a=7)
    with shared_python_random_state(distributed_context=context):
        first_draw = random.random()
    assert [first_draw, random.random()] == expected_draws

    check_processes_agree(distributed_context=context, launch_values={"start_iteration": 1})
    with main_process_first(distributed_context=context):
        pass

    # A tensor averaged over the only process is the tensor itself
    assert average_across_processes(values=inputs) is inputs


def test_stop_signals_become_a_stop_request() -> None:
    """
    Verifies that Ctrl+C (SIGINT) and SIGTERM sent during the training loop of a distributed training are recorded as
    a stop request instead of interrupting the process, and that the previous handlers come back after the loop.
    """
    stop_request = StopRequest()
    previous_handlers = {signal_number: signal.getsignal(signal_number) for signal_number in distributed.STOP_SIGNALS}
    with request_stop_on_signals(stop_request=stop_request):
        assert not stop_request.requested
        for signal_number in distributed.STOP_SIGNALS:
            os.kill(os.getpid(), signal_number)
        assert stop_request.requested
    assert {signal_number: signal.getsignal(signal_number)
            for signal_number in distributed.STOP_SIGNALS} == previous_handlers


def test_helpers_in_two_processes(tmp_path: Path) -> None:
    """
    Verifies in two processes on the CPU that they share the seed of the launch, average their metrics over the
    processes giving them with a stop asked by one of them, see a non-finite loss of one of them together, sum their
    counts, stop together on launch values that differ, let the first process run a block before the other and draw
    the same values under the shared seed only, that the wrapped model averages the gradients of its forward and of
    its other methods, and that a tensor averaged over the processes carries the gradients of the losses of both: the
    SIGReg loss of every process is then the one of a single process holding the images of both, and its gradients
    those of that loss once DistributedDataParallel has averaged them.

    Args:
        tmp_path (Path): The pytest temporary directory receiving the results of the processes.
    """
    torch_multiprocessing.spawn(fn=run_helper_checks, args=(find_free_port(), str(tmp_path)),
                                nprocs=NUMBER_TEST_PROCESSES, join=True)
    first_results, second_results = [json.loads(s=(tmp_path / f"process_{process_index}.json").read_text())
                                     for process_index in range(NUMBER_TEST_PROCESSES)]

    for process_index, results in enumerate([first_results, second_results]):
        assert results["enabled"] and results["rank"] == process_index and results["world_size"] == 2
        assert results["averaged_metrics"] == {"total_loss": 2.0, "accuracy": 0.5} and results["stop_requested"]
        assert results["non_finite_loss"] == "nan" and results["summed_count"] == 3
        assert "process 1 found label_count = 4 instead of 3" in results["disagreement"]
        assert results["file_found_in_block"]
    assert first_results["shared_seed"] == second_results["shared_seed"]
    assert first_results["shared_draw"] == second_results["shared_draw"]
    assert first_results["own_draw"] != second_results["own_draw"]

    # Averaged gradients of the inputs 1 and 2 of the processes, the same in both, doubled by the other method
    assert first_results["forward_gradient"] == second_results["forward_gradient"] == [[3.0, 3.0, 3.0]]
    assert first_results["method_gradient"] == second_results["method_gradient"] == [[6.0, 6.0, 6.0]]

    # Mean 1.5 of the values 1 and 2; the losses 1 * mean^2 and 2 * mean^2 give the gradients 3 and 6 for the mean,
    # summed then halved by the mean for the value of every process
    assert first_results["process_average"] == second_results["process_average"] == [1.5]
    assert first_results["process_average_gradient"] == second_results["process_average_gradient"] == [4.5]

    # SIGReg loss and gradients of one process holding the images of both
    embeddings = create_sigreg_embeddings().requires_grad_(requires_grad=True)
    expected_loss = compute_sigreg_loss(embeddings=embeddings, seed=SIGREG_SEED,
                                        number_directions=SIGREG_NUMBER_DIRECTIONS)
    expected_loss.backward()
    for process_index, results in enumerate([first_results, second_results]):
        first_image = process_index * SIGREG_IMAGES_PER_PROCESS
        assert results["sigreg_loss"] == pytest.approx(float(expected_loss.detach()), rel=1e-5)

        # Every process holds the gradients of the losses of both, which DistributedDataParallel then averages
        expected_gradient = NUMBER_TEST_PROCESSES * embeddings.grad[:, first_image:first_image +
                                                                    SIGREG_IMAGES_PER_PROCESS]
        assert torch.allclose(input=torch.tensor(data=results["sigreg_gradient"]), other=expected_gradient,
                              rtol=1e-4, atol=1e-7)
