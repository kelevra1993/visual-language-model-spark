"""
Distributed data parallel training of the trainers of vision_training/trainers over several GPUs, on one machine or on
several (two DGX Sparks for instance), launched by torchrun: one process per GPU, every process training the same model
on its own share of the training batches, each GPU taking the whole 'batch_size' (the batch of a step grows with the
number of GPUs), and DistributedDataParallel averaging their gradients at every step. main.py starts the process group
(initialize_distributed) and ends it (cleanup_distributed); BaseTrainer reads the context (get_distributed_context) to
wrap its model (wrap_training_model), average its metrics (average_metrics_across_processes), stop every process at
the same iteration (StopRequest) and leave every file of the run to the first process; the loaders of
vision_training/data/loaders.py share the batches out, and the losses measuring a statistic of the whole batch average
it over the processes with its gradients (average_across_processes). A launch without torchrun (no WORLD_SIZE) trains
in one process, exactly as before, without any process group.
"""

import os
import random
import signal
import torch
import torch.distributed as torch_distributed

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from types import FrameType
from typing import Any, Dict, Iterator, List, Optional, Tuple
from torch import nn
from torch.nn.parallel import DistributedDataParallel

# Longest wait of a GPU collective (gradients, metrics) for a slower process, beyond which the group is aborted
COLLECTIVE_TIMEOUT = timedelta(minutes=60)

# Longest wait of the other processes while the first one saves a checkpoint or evaluates the test split alone, which
# can last long on the largest test splits
COORDINATION_TIMEOUT = timedelta(hours=12)

# Signals stopping a distributed training at the end of its iteration: Ctrl+C and the stop sent by torchrun
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


@dataclass(frozen=True)
class DistributedContext:
    """
    Describes the process a training runs in, read by BaseTrainer and its loaders: the only process of a launch without
    torchrun (enabled False), or one of the world_size processes of a distributed training, one per GPU.

    Attributes:
        enabled (bool): True for a distributed training of several processes.
        rank (int): The index of the process among all of them, 0 for the process writing the files of the run.
        local_rank (int): The index of the process on its machine, which is also the index of its GPU.
        world_size (int): The number of processes, one per GPU.
        shared_seed (int): A seed drawn by the first process at every launch and given to every process, so that they
            build their datasets in the same order and share out the same batches of every pass.
        coordination_group (Optional[torch_distributed.ProcessGroup]): The CPU (gloo) group of the waits and checks
            between processes, whose timeout covers a test evaluation run by the first process alone, None without
            distribution.
    """
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    shared_seed: int
    coordination_group: Optional[torch_distributed.ProcessGroup]

    @property
    def is_main_process(self) -> bool:
        """
        Tells whether this process writes the files of the run (run folder, TensorBoard, MLflow, checkpoints, test
        evaluations), the first one of a distributed training and the only one otherwise.

        Returns:
            bool: True for the process of rank 0.
        """
        return self.rank == 0


# Context of a launch without torchrun, the only process of the training
SINGLE_PROCESS_CONTEXT = DistributedContext(enabled=False, rank=0, local_rank=0, world_size=1, shared_seed=0,
                                            coordination_group=None)

# Context of the current process, set by initialize_distributed and reset by cleanup_distributed
active_context = SINGLE_PROCESS_CONTEXT


def initialize_distributed() -> DistributedContext:
    """
    Joins the processes of a distributed training launched by torchrun, at the start of main.py, before anything
    reaches the GPU: the GPU of the process is chosen from its local rank, the process group is started (NCCL between
    GPUs, gloo without GPU), a CPU group is added for the long waits and checks between processes, and the first
    process draws the seed shared by all of them. A launch without torchrun, or with a single process, starts nothing
    and trains as before.

    Returns:
        DistributedContext: The context of this process, also given by get_distributed_context.

    Raises:
        ValueError: If the process has no GPU of its own, more processes being started on a machine than it has GPUs.
    """
    global active_context
    world_size = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    if world_size == 1:
        active_context = SINGLE_PROCESS_CONTEXT
        return active_context
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])

    # One GPU per process, the one of its local rank, NCCL exchanging the gradients between GPUs
    backend = "gloo"
    if torch.cuda.is_available():
        number_gpus = torch.cuda.device_count()
        if local_rank >= number_gpus:
            raise ValueError(f"The process of local rank {local_rank} needs GPU {local_rank}, but this machine shows "
                             f"{number_gpus} GPU(s): start at most {number_gpus} process(es) per machine "
                             f"(torchrun --nproc_per_node).")
        torch.cuda.set_device(device=local_rank)
        backend = "nccl"
    torch_distributed.init_process_group(backend=backend, timeout=COLLECTIVE_TIMEOUT)

    # CPU group of the waits for the first process and of the checks between processes, with its own long timeout
    coordination_group = torch_distributed.new_group(backend="gloo", timeout=COORDINATION_TIMEOUT)

    # Seed of the launch drawn by the first process and given to the others
    shared_seeds = [random.randrange(2 ** 62) if rank == 0 else None]
    torch_distributed.broadcast_object_list(object_list=shared_seeds, src=0, group=coordination_group)
    active_context = DistributedContext(enabled=True, rank=rank, local_rank=local_rank, world_size=world_size,
                                        shared_seed=shared_seeds[0], coordination_group=coordination_group)
    return active_context


def get_distributed_context() -> DistributedContext:
    """
    Gives the context of the current process to BaseTrainer, set by initialize_distributed: the single process context
    for a launch without torchrun, for the standalone evaluations and for the tests building a trainer directly.

    Returns:
        DistributedContext: The context of this process.
    """
    return active_context


def cleanup_distributed() -> None:
    """
    Ends the process group of a distributed training at the end of main.py, whatever ended the training, so that
    torchrun sees every process leave cleanly. Nothing happens without a process group.
    """
    global active_context
    if torch_distributed.is_initialized():
        torch_distributed.destroy_process_group()
    active_context = SINGLE_PROCESS_CONTEXT


def wait_for_every_process(distributed_context: DistributedContext) -> None:
    """
    Waits until every process of a distributed training reaches this point, on the CPU group with its long timeout:
    the other processes wait there while the first one saves a checkpoint or evaluates the test split alone. Nothing
    happens without distribution.

    Args:
        distributed_context (DistributedContext): The context of this process.
    """
    if distributed_context.enabled:
        torch_distributed.barrier(group=distributed_context.coordination_group)


@contextmanager
def main_process_first(distributed_context: DistributedContext) -> Iterator[None]:
    """
    Runs a block in the first process before the others, for the blocks writing files the others then read (the
    published models a new run downloads), so that two processes of one machine never write the same file together.
    The block runs once in every process, the others starting it once the first one has finished it.

    Args:
        distributed_context (DistributedContext): The context of this process.

    Yields:
        None: Control to the block, in turn.
    """
    if distributed_context.enabled and not distributed_context.is_main_process:
        wait_for_every_process(distributed_context=distributed_context)
    yield
    if distributed_context.enabled and distributed_context.is_main_process:
        wait_for_every_process(distributed_context=distributed_context)


@contextmanager
def shared_python_random_state(distributed_context: DistributedContext) -> Iterator[None]:
    """
    Runs a block with the random generator of Python seeded with the seed shared by the processes of a distributed
    training, then gives every process its own generator back: the datasets shuffling their samples once when they
    are built, every process builds them in the same order, so that the indices the processes share out name the same
    samples in all of them. Nothing changes without distribution.

    Args:
        distributed_context (DistributedContext): The context of this process.

    Yields:
        None: Control to the block, on the shared seed.
    """
    if not distributed_context.enabled:
        yield
        return
    python_random_state = random.getstate()
    random.seed(a=distributed_context.shared_seed)
    try:
        yield
    finally:
        random.setstate(python_random_state)


def check_processes_agree(distributed_context: DistributedContext, launch_values: Dict[str, Any]) -> None:
    """
    Compares the values every process of a distributed training found at its launch (iteration it resumes from,
    classes, trainable parameters, batches of a pass...) with those of the first process, once the model is restored,
    so that a process reading another run folder, another checkpoint or other data stops the launch with a clear error
    instead of training silently apart: the optimizer states, for one, are never exchanged between processes. Every
    process raises the same error. Nothing is checked without distribution.

    Args:
        distributed_context (DistributedContext): The context of this process.
        launch_values (Dict[str, Any]): The values of this process, keyed by name, the same names in every process.

    Raises:
        ValueError: If a process found another value than the first process.
    """
    if not distributed_context.enabled:
        return
    gathered_values: List[Optional[Dict[str, Any]]] = [None] * distributed_context.world_size
    torch_distributed.all_gather_object(object_list=gathered_values, obj=launch_values,
                                        group=distributed_context.coordination_group)

    # Every value of every process compared with the one of the first process
    reference_values = gathered_values[0]
    differences = [f"process {rank} found {value_name} = {process_values[value_name]!r} instead of "
                   f"{reference_values[value_name]!r}"
                   for rank, process_values in enumerate(gathered_values) for value_name in reference_values
                   if process_values[value_name] != reference_values[value_name]]
    if differences:
        raise ValueError(f"The processes of the distributed training disagree: {'; '.join(differences)}. Every machine "
                         f"must read the same configuration and find the data, the run folder with its checkpoints "
                         f"and the pretrained runs at the same paths, with the same content.")


class ModelMethodRouter(nn.Module):
    """
    Routes a training or validation forward pass to a method of the task model: its forward, or another method such as
    forward_detection_stages of the detection distillation, so that the DistributedDataParallel wrapper around it,
    which only sees the calls of its own forward, prepares the averaging of the gradients of every method. Without
    distribution, it calls the model as before. The model is its only module, with all of its parameters.
    """

    def __init__(self, model: nn.Module) -> None:
        """
        Keeps the task model whose methods are called.

        Args:
            model (nn.Module): The task model built by the trainer.
        """
        super().__init__()
        self.model = model

    def forward(self, method_name: str = "forward", **model_arguments: Any) -> Any:
        """
        Calls a method of the task model with the arguments of the trainer, its forward through the module call so that
        its hooks run.

        Args:
            method_name (str): The name of the method of the model. Defaults to "forward".
            **model_arguments (Any): The keyword arguments of the method (images, targets...).

        Returns:
            Any: The outputs of the method (the losses and outputs of the model).
        """
        if method_name == "forward":
            return self.model(**model_arguments)
        return getattr(self.model, method_name)(**model_arguments)


def wrap_training_model(model: nn.Module, distributed_context: DistributedContext,
                        finds_unused_parameters: bool) -> nn.Module:
    """
    Gives the module the training and validation forward passes of BaseTrainer call: the router of the task model,
    wrapped in a distributed training by DistributedDataParallel, which first copies the weights and buffers of the
    first process to the others (the random starting weights of a new run) and then averages the gradients of every
    step over the processes. The batch normalization layers keep their statistics per GPU, every GPU normalizing over
    its whole 'batch_size' as a single GPU does, and the buffers of the first process are copied to the others at every
    forward pass, so that the saved statistics are the same in every process.

    Args:
        model (nn.Module): The task model, already on its device.
        distributed_context (DistributedContext): The context of this process.
        finds_unused_parameters (bool): Whether some parameters may get no gradient at a step (the detection heads
            without positive region, the keypoint heads without keypoint), which the wrapper must then look for at
            every step.

    Returns:
        nn.Module: The router of the model, wrapped by DistributedDataParallel in a distributed training.
    """
    router = ModelMethodRouter(model=model)
    if not distributed_context.enabled:
        return router
    device_identifiers = [distributed_context.local_rank] if next(model.parameters()).is_cuda else None
    return DistributedDataParallel(module=router, device_ids=device_identifiers,
                                   find_unused_parameters=finds_unused_parameters)


def average_metrics_across_processes(metric_dictionary: Dict[str, torch.Tensor], metric_keys: List[str],
                                     stop_requested: bool, device: torch.device) -> Tuple[Dict[str, float], bool]:
    """
    Averages the scalar metrics of the batches of a training or validation step over the processes of a distributed
    training in one reduction, read from the device in one transfer, together with their stop requests, so that every
    process tracks, prints and checks the same values: a non-finite loss in one process makes the averaged loss
    non-finite in all of them, which then skip the optimizer step together, and a stop requested in one process stops
    all of them at the same iteration. A metric missing from the batch of some processes is averaged over those giving
    it.

    Args:
        metric_dictionary (Dict[str, torch.Tensor]): The scalar metrics of the batch of this process, on the device or
            on the host.
        metric_keys (List[str]): The keys of the averaged metrics, in the same order in every process.
        stop_requested (bool): Whether a stop was requested in this process (StopRequest).
        device (torch.device): The device of the model, on which the reduction runs.

    Returns:
        Tuple[Dict[str, float], bool]: The averaged value of every metric given by at least one process, and whether
            any process requested a stop.
    """
    # The value and the presence of every metric, then the stop request, summed over the processes in one reduction
    entries = []
    for metric_key in metric_keys:
        if metric_key in metric_dictionary:
            entries.append(metric_dictionary[metric_key].detach().to(device=device, dtype=torch.float32).reshape(()))
            entries.append(torch.ones(size=(), device=device))
        else:
            entries.extend([torch.zeros(size=(), device=device), torch.zeros(size=(), device=device)])
    entries.append(torch.tensor(data=float(stop_requested), device=device))
    summed_entries = torch.stack(tensors=entries)
    torch_distributed.all_reduce(tensor=summed_entries, op=torch_distributed.ReduceOp.SUM)
    summed_values = summed_entries.tolist()

    # Mean of every metric over the processes giving it
    averaged_metrics = {metric_key: summed_values[2 * key_index] / summed_values[2 * key_index + 1]
                        for key_index, metric_key in enumerate(metric_keys) if summed_values[2 * key_index + 1] > 0}
    return averaged_metrics, summed_values[-1] > 0


def sum_across_processes(value: float, device: torch.device) -> float:
    """
    Sums a count of every process of a distributed training (the real frames of the training batches of an interval,
    for the frame throughput of the sequence tasks), at a console summary all the processes reach together.

    Args:
        value (float): The count of this process.
        device (torch.device): The device of the model, on which the reduction runs.

    Returns:
        float: The sum over the processes.
    """
    summed_value = torch.tensor(data=float(value), device=device)
    torch_distributed.all_reduce(tensor=summed_value, op=torch_distributed.ReduceOp.SUM)
    return float(summed_value.item())


class ProcessSum(torch.autograd.Function):
    """
    Sum of a tensor over the processes of a distributed training that gradients cross, for average_across_processes:
    the forward pass sums the values of every process, and the backward pass sums the gradients every process holds
    for that sum, so that the values of a process receive the gradient of the losses of all the processes.
    """

    @staticmethod
    def forward(context: Any, values: torch.Tensor) -> torch.Tensor:
        """
        Sums the values over the processes.

        Args:
            context (Any): The context of the autograd function, unused.
            values (torch.Tensor): The values of this process.

        Returns:
            torch.Tensor: The sum of the values of every process, the same in each of them.
        """
        summed_values = values.clone(memory_format=torch.contiguous_format)
        torch_distributed.all_reduce(tensor=summed_values, op=torch_distributed.ReduceOp.SUM)
        return summed_values

    @staticmethod
    def backward(context: Any, gradients: torch.Tensor) -> torch.Tensor:
        """
        Sums over the processes the gradients each of them holds for the sum.

        Args:
            context (Any): The context of the autograd function, unused.
            gradients (torch.Tensor): The gradients of the loss of this process for the sum.

        Returns:
            torch.Tensor: The gradients of the losses of every process for the values of this process.
        """
        summed_gradients = gradients.clone(memory_format=torch.contiguous_format)
        torch_distributed.all_reduce(tensor=summed_gradients, op=torch_distributed.ReduceOp.SUM)
        return summed_gradients


def average_across_processes(values: torch.Tensor) -> torch.Tensor:
    """
    Averages a tensor over the processes of a distributed training, gradients included, for a loss measuring a
    statistic of the whole batch of a step and not of the share of one process (the SIGReg loss of the LeJEPA method
    of the self-supervised task): every process then computes the same loss, and the gradients DistributedDataParallel
    averages are those of that loss for the whole batch. Every process must call it at the same point of its forward
    pass. Without distribution the tensor is returned as it is.

    Args:
        values (torch.Tensor): The values of this process, of the same shape in every process.

    Returns:
        torch.Tensor: The mean of the values over the processes.
    """
    if not active_context.enabled:
        return values
    return ProcessSum.apply(values) / active_context.world_size


class StopRequest:
    """
    Records the stop of a distributed training asked by Ctrl+C or by torchrun (SIGINT, SIGTERM) instead of interrupting
    the process at once: an interrupted process would leave the others waiting for its gradients, so the request is
    shared with the metrics of the next step (average_metrics_across_processes) and every process stops at the end of
    the same iteration, the first one saving the last checkpoint. Repeated signals change nothing.
    """

    def __init__(self) -> None:
        """
        Starts without request.
        """
        self.requested = False

    def record_signal(self, signal_number: int, frame: Optional[FrameType]) -> None:
        """
        Records a stop request, as the handler of the stop signals.

        Args:
            signal_number (int): The number of the received signal.
            frame (Optional[FrameType]): The frame interrupted by the signal, unused.
        """
        self.requested = True


@contextmanager
def request_stop_on_signals(stop_request: StopRequest) -> Iterator[None]:
    """
    Turns the stop signals (SIGINT, SIGTERM) into stop requests during the training loop of a distributed training,
    their previous handlers being restored when the loop ends, so that the final checkpoint is saved whatever signal
    arrives meanwhile.

    Args:
        stop_request (StopRequest): The request set by the signals.

    Yields:
        None: Control to the training loop.
    """
    previous_handlers = {signal_number: signal.signal(signal_number, stop_request.record_signal)
                         for signal_number in STOP_SIGNALS}
    try:
        yield
    finally:
        for signal_number, previous_handler in previous_handlers.items():
            signal.signal(signal_number, previous_handler)
