"""
Tests of vision_training/losses/distillation_losses.py, the loss of the knowledge distillation of the classification
and object detection trainers: the Kullback-Leibler divergence of the softened teacher and student probabilities times
the square of the temperature, over the softmax of the classes or the sigmoid of every class, 0 when the student gives
the teacher probabilities or without any sample, computed in float32 under the bfloat16 autocast, its gradient
reaching the student only, and refused for logits of other shapes or an unknown output mode.
"""

import pytest
import torch

from torch.nn import functional

from vision_training.losses.distillation_losses import compute_distillation_loss


def test_multi_class_loss_is_the_softened_divergence_times_the_squared_temperature() -> None:
    """
    Verifies that the multi-class loss is the divergence from the softmax of the teacher logits to the one of the
    student logits, both divided by the temperature, averaged over the samples and multiplied by the square of the
    temperature (torch.nn.functional.kl_div with the batch mean), whatever the temperature.
    """
    generator = torch.Generator().manual_seed(0)
    student_logits = torch.randn(size=(6, 4), generator=generator) * 3.0
    teacher_logits = torch.randn(size=(6, 4), generator=generator) * 3.0
    for temperature in [1.0, 2.0, 4.0]:
        loss = compute_distillation_loss(student_logits=student_logits, teacher_logits=teacher_logits,
                                         temperature=temperature, output_mode="multi_class")
        expected_loss = functional.kl_div(input=functional.log_softmax(input=student_logits / temperature, dim=-1),
                                          target=functional.softmax(input=teacher_logits / temperature, dim=-1),
                                          reduction="batchmean") * temperature ** 2
        assert torch.allclose(input=loss, other=expected_loss, atol=1e-6)


def test_multi_label_loss_averages_the_divergence_of_every_class() -> None:
    """
    Verifies that the multi-label loss is the divergence of the two Bernoulli distributions of every class (sigmoids of
    the logits divided by the temperature), averaged over the classes and the samples and multiplied by the square of
    the temperature, and that it stays finite for very large logits.
    """
    student_logits = torch.tensor(data=[[2.0, -1.0, 0.5], [0.0, 3.0, -2.0]])
    teacher_logits = torch.tensor(data=[[1.0, 1.0, -0.5], [-2.0, 4.0, 0.0]])
    temperature = 2.0
    teacher_probabilities = torch.sigmoid(input=teacher_logits / temperature)
    student_probabilities = torch.sigmoid(input=student_logits / temperature)
    class_divergences = (teacher_probabilities * torch.log(input=teacher_probabilities / student_probabilities) +
                         (1.0 - teacher_probabilities) * torch.log(input=(1.0 - teacher_probabilities) /
                                                                   (1.0 - student_probabilities)))
    loss = compute_distillation_loss(student_logits=student_logits, teacher_logits=teacher_logits,
                                     temperature=temperature, output_mode="multi_label")
    assert torch.allclose(input=loss, other=class_divergences.mean() * temperature ** 2, atol=1e-6)

    # Logits far beyond the float32 range of the sigmoid saturations
    large_loss = compute_distillation_loss(student_logits=torch.tensor(data=[[200.0, -200.0]]),
                                           teacher_logits=torch.tensor(data=[[-200.0, 200.0]]), temperature=1.0,
                                           output_mode="multi_label")
    assert torch.isfinite(input=large_loss) and large_loss > 0


@pytest.mark.parametrize(argnames="output_mode", argvalues=["multi_class", "multi_label"])
def test_loss_is_zero_for_the_teacher_logits_and_without_samples(output_mode: str) -> None:
    """
    Verifies that a student giving the logits of its teacher has a zero loss, and that a batch without any sample (a
    detection batch without sampled proposal) gives a zero loss that keeps the graph of the student.

    Args:
        output_mode (str): The output mode of the classes.
    """
    logits = torch.tensor(data=[[1.5, -0.5, 0.2], [0.0, 2.0, -3.0]])
    assert torch.allclose(input=compute_distillation_loss(student_logits=logits, teacher_logits=logits.clone(),
                                                          temperature=3.0, output_mode=output_mode),
                          other=torch.tensor(data=0.0), atol=1e-6)
    empty_student_logits = torch.zeros(size=(0, 3), requires_grad=True)
    empty_loss = compute_distillation_loss(student_logits=empty_student_logits, teacher_logits=torch.zeros(size=(0, 3)),
                                           temperature=2.0, output_mode=output_mode)
    assert empty_loss.item() == 0.0 and empty_loss.requires_grad


def test_loss_is_computed_in_float32_and_trains_the_student_only() -> None:
    """
    Verifies that the loss of bfloat16 logits under the bfloat16 autocast of the trainings is a float32 value close to
    the float32 loss, and that its gradient reaches the student logits while the teacher logits, computed without
    gradient, get none.
    """
    generator = torch.Generator().manual_seed(1)
    student_logits = torch.randn(size=(8, 5), generator=generator).requires_grad_(requires_grad=True)
    teacher_logits = torch.randn(size=(8, 5), generator=generator)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        bfloat16_loss = compute_distillation_loss(student_logits=student_logits.to(dtype=torch.bfloat16),
                                                  teacher_logits=teacher_logits.to(dtype=torch.bfloat16),
                                                  temperature=2.0, output_mode="multi_class")
    float32_loss = compute_distillation_loss(student_logits=student_logits, teacher_logits=teacher_logits,
                                             temperature=2.0, output_mode="multi_class")
    assert bfloat16_loss.dtype == torch.float32
    assert torch.allclose(input=bfloat16_loss, other=float32_loss, rtol=0.05)
    float32_loss.backward()
    assert student_logits.grad is not None and student_logits.grad.abs().sum() > 0
    assert teacher_logits.grad is None


def test_other_shapes_and_unknown_output_modes_are_refused() -> None:
    """
    Verifies that a teacher predicting another number of classes than its student, and an unknown output mode, stop
    the loss with an error naming the problem.
    """
    with pytest.raises(expected_exception=ValueError, match=r"same shape, got \(2, 3\) and \(2, 4\)"):
        compute_distillation_loss(student_logits=torch.zeros(size=(2, 3)), teacher_logits=torch.zeros(size=(2, 4)),
                                  temperature=1.0, output_mode="multi_class")
    with pytest.raises(expected_exception=ValueError, match="'multi_class' or 'multi_label', got 'binary'"):
        compute_distillation_loss(student_logits=torch.zeros(size=(2, 3)), teacher_logits=torch.zeros(size=(2, 3)),
                                  temperature=1.0, output_mode="binary")
