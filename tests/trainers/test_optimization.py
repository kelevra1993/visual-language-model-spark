"""
Tests of the optimization settings of the trainers: the learning rate factor of
vision_training/trainers/learning_rate_schedule.py, the optimizer and schedule during training, and the weight decay
applied to the weights only (split_weight_decay_groups).
"""

import math
import pytest
import torch

from pathlib import Path
from torch import nn
from typing import Any, Dict

from vision_training.trainers.base_trainer import split_weight_decay_groups
from vision_training.trainers.learning_rate_schedule import compute_learning_rate_factor
from tests.fixtures.dummy_task import DummyDataset, DummyTrainer, build_dummy_configurations


def get_optimization_configuration(learning_rate_schedule: str) -> Dict[str, Any]:
    """
    Supplies an 'Optimization' section with a warm-up of 4 iterations, a cosine decay of 10 iterations down to 10 %
    of the learning rate, and the given schedule.

    Args:
        learning_rate_schedule (str): "constant" or "cosine".

    Returns:
        Dict[str, Any]: The optimization settings.
    """
    return {"optimizer": "adam", "weight_decay": 0.0, "learning_rate_schedule": learning_rate_schedule,
            "warmup_iterations": 4, "decay_iterations": 10, "minimum_learning_rate_ratio": 0.1,
            "exponential_moving_average": {"activated": False, "decay": 0.9998}}


@pytest.mark.parametrize(argnames=("iteration", "learning_rate_schedule", "expected_factor"), argvalues=[
    (1, "constant", 0.25), (9, "cosine", 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * 0.5)))])
def test_learning_rate_factor(iteration: int, learning_rate_schedule: str, expected_factor: float) -> None:
    """
    Verifies the learning rate schedule at two points: the first iteration of the linear warm-up, and the middle of
    the cosine decay, halfway between the full and the minimum learning rate.

    Args:
        iteration (int): The training iteration.
        learning_rate_schedule (str): "constant" or "cosine".
        expected_factor (float): The expected learning rate factor.
    """
    assert compute_learning_rate_factor(iteration=iteration, optimization_configuration=get_optimization_configuration(
        learning_rate_schedule=learning_rate_schedule)) == pytest.approx(expected=expected_factor)


@pytest.mark.parametrize(argnames=("optimizer_name", "optimizer_class"), argvalues=[("adamw", torch.optim.AdamW)])
def test_optimizer_and_schedule_in_training(tmp_path: Path, optimizer_name: str, optimizer_class: type) -> None:
    """
    Verifies the optimization of the general trainer: the configured optimizer with its weight decay, the learning
    rate of the schedule at every step (a warm-up of 2 iterations then a cosine decay of 3).

    Args:
        tmp_path (Path): The pytest temporary directory.
        optimizer_name (str): The configured optimizer.
        optimizer_class (type): The expected optimizer class.
    """
    configuration_path = tmp_path / "configuration.yaml"
    configuration_path.write_text(data="dummy: true\n")
    experiment_configuration, model_configuration = build_dummy_configurations(
        experiment_folder=tmp_path / "experiments", number_iterations=5)
    model_configuration["Optimization"].update({"optimizer": optimizer_name, "weight_decay": 0.01,
                                                "learning_rate_schedule": "cosine", "warmup_iterations": 2,
                                                "decay_iterations": 3})
    datasets = {split_name: DummyDataset(sample_identifiers=list(range(4)), seed=seed)
                for seed, split_name in enumerate(["train", "validation", "test"])}
    trainer = DummyTrainer(experiment_configuration=experiment_configuration, model_configuration=model_configuration,
                           configuration_path=configuration_path, datasets=datasets)
    assert type(trainer.optimizer) is optimizer_class
    assert trainer.optimizer.param_groups[0]["weight_decay"] == 0.01

    # A training step applies the warm-up learning rate
    trainer.optimizer.zero_grad()
    sum(parameter.sum() for parameter in trainer.model.parameters()).backward()
    trainer.step_optimizer(iteration=1)
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(expected=0.5 * 0.01)

    # The training loop follows the schedule, down to the minimum learning rate at the end of the decay
    trainer.run_training_loop()
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(expected=0.01 * 0.01)


@pytest.mark.parametrize(argnames="weight_decay", argvalues=[0.0, 0.01])
def test_weight_decay_applies_to_the_weights_only(tmp_path: Path, weight_decay: float) -> None:
    """
    Verifies that a run with a weight decay decays only the weights of the model, in the first group, its biases and
    normalization layers being in a second group at a weight decay of 0, every parameter in exactly one group, and that
    a run without weight decay keeps one group holding every parameter, the layout of the checkpoints saved before.

    Args:
        tmp_path (Path): The pytest temporary directory.
        weight_decay (float): The weight decay of the run.
    """
    configuration_path = tmp_path / "configuration.yaml"
    configuration_path.write_text(data="dummy: true\n")
    experiment_configuration, model_configuration = build_dummy_configurations(
        experiment_folder=tmp_path / "experiments", number_iterations=5)
    model_configuration["Optimization"].update({"optimizer": "adamw", "weight_decay": weight_decay})
    datasets = {split_name: DummyDataset(sample_identifiers=list(range(4)), seed=seed)
                for seed, split_name in enumerate(["train", "validation", "test"])}
    trainer = DummyTrainer(experiment_configuration=experiment_configuration, model_configuration=model_configuration,
                           configuration_path=configuration_path, datasets=datasets)
    parameter_groups = trainer.optimizer.param_groups
    grouped_identifiers = [id(parameter) for parameter_group in parameter_groups
                           for parameter in parameter_group["params"]]
    assert sorted(grouped_identifiers) == sorted(id(parameter) for parameter in trainer.model.parameters())

    # Without weight decay one group, with it the weights decayed and the vectors not
    if weight_decay == 0.0:
        assert len(parameter_groups) == 1
        return
    assert [parameter_group["weight_decay"] for parameter_group in parameter_groups] == [weight_decay, 0.0]
    assert all(parameter.ndim >= 2 for parameter in parameter_groups[0]["params"])
    assert all(parameter.ndim <= 1 for parameter in parameter_groups[1]["params"])


def test_positional_embedding_and_learning_rates_kept_by_the_split() -> None:
    """
    Verifies that the split of the parameter groups leaves the positional embedding of a transformer without weight
    decay although it has three dimensions, keeps the learning rate of every group on both of its parts, and leaves out
    a part without parameters.
    """
    model = nn.Sequential(nn.Linear(in_features=4, out_features=3),
                          nn.Linear(in_features=3, out_features=2, bias=False))
    model.register_parameter(name="positional_embedding", param=nn.Parameter(data=torch.zeros(size=(1, 5, 3))))
    first_layer, second_layer = model[0], model[1]
    split_groups = split_weight_decay_groups(parameter_groups=[
        {"params": [first_layer.weight, first_layer.bias, model.positional_embedding]},
        {"params": [second_layer.weight], "lr": 0.5}], model=model)
    assert [[id(parameter) for parameter in group["params"]] for group in split_groups] == [
        [id(first_layer.weight)], [id(first_layer.bias), id(model.positional_embedding)], [id(second_layer.weight)]]
    assert [group.get("weight_decay") for group in split_groups] == [None, 0.0, None]
    assert split_groups[2]["lr"] == 0.5
