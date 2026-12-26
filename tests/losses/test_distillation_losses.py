"""
Tests of vision_training/losses/distillation_losses.py, the loss of the knowledge distillation of the classification
and object detection trainers: the Kullback-Leibler divergence of the softened teacher and student probabilities times
the square of the temperature, over the softmax of the classes or the sigmoid of every class, 0 when the student gives
the teacher probabilities or without any sample, computed in float32 under the bfloat16 autocast, its gradient
reaching the student only, and refused for logits of other shapes or an unknown output mode. The three losses the
detection trainer adds to it are tested too: the bounded regression of the boxes, paid by the proposals the student
regresses worse than its teacher, the attention transfer between the feature maps of two detectors of other channels,
sizes and levels, and the distillation of the objectness maps of their region proposal networks, the levels of the two
detectors being paired by the size of their maps.
"""

import pytest
import torch

from torch.nn import functional

from vision_training.losses.distillation_losses import (BOUNDED_REGRESSION_MARGIN, compute_attention_transfer_loss,
                                                        compute_bounded_regression_loss, compute_distillation_loss,
                                                        compute_objectness_distillation_loss, match_teacher_levels)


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


def test_bounded_regression_is_paid_by_the_proposals_the_student_regresses_worse() -> None:
    """
    Verifies the box distillation loss: a proposal pays the squared distance between the offsets of the student and
    its ground truth offsets, summed over its four coordinates, when it exceeds the one of the teacher, and nothing
    when the student is as close as or closer than the teacher, the loss being the mean over every proposal. It is 0
    for a student giving the offsets of its teacher and without any proposal, its gradient reaches the student
    offsets of the paying proposals only, and offsets of other shapes are refused.
    """
    target_offsets = torch.zeros(size=(4, 4))
    student_offsets = torch.tensor(data=[[0.3, 0.0, 0.0, 0.4], [0.1, 0.0, 0.0, 0.0], [0.2, 0.2, 0.0, 0.0],
                                         [0.0, 0.0, 0.5, 0.0]], requires_grad=True)
    teacher_offsets = torch.tensor(data=[[0.1, 0.0, 0.0, 0.0], [0.3, 0.0, 0.0, 0.0], [0.2, 0.2, 0.0, 0.0],
                                         [0.0, 0.6, 0.0, 0.0]])

    # Squared errors of the student 0.25, 0.01, 0.08 and 0.25, of the teacher 0.01, 0.09, 0.08 and 0.36: only the
    # first proposal is regressed worse by the student
    assert BOUNDED_REGRESSION_MARGIN == 0.0
    loss = compute_bounded_regression_loss(student_offsets=student_offsets, teacher_offsets=teacher_offsets,
                                           target_offsets=target_offsets)
    assert float(loss) == pytest.approx(expected=0.25 / 4)
    loss.backward()
    assert torch.allclose(input=student_offsets.grad[0], other=torch.tensor(data=[0.6, 0.0, 0.0, 0.8]) / 4)
    assert bool((student_offsets.grad[1:] == 0).all())

    # The offsets of the teacher itself and no proposal give 0, the latter with a graph
    assert float(compute_bounded_regression_loss(student_offsets=teacher_offsets, teacher_offsets=teacher_offsets,
                                                 target_offsets=target_offsets)) == 0.0
    empty_loss = compute_bounded_regression_loss(student_offsets=student_offsets[:0],
                                                 teacher_offsets=teacher_offsets[:0], target_offsets=target_offsets[:0])
    assert float(empty_loss) == 0.0 and empty_loss.requires_grad and empty_loss.dtype == torch.float32

    # Computed in float32 from the bfloat16 offsets of the forward passes
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        mixed_precision_loss = compute_bounded_regression_loss(
            student_offsets=student_offsets.to(dtype=torch.bfloat16), teacher_offsets=teacher_offsets,
            target_offsets=target_offsets)
    assert mixed_precision_loss.dtype == torch.float32
    with pytest.raises(expected_exception=ValueError, match="must have the same shape"):
        compute_bounded_regression_loss(student_offsets=student_offsets, teacher_offsets=teacher_offsets[:3],
                                        target_offsets=target_offsets)


def test_teacher_levels_are_paired_by_the_size_of_their_maps() -> None:
    """
    Verifies that every level of a student is paired with the level of its teacher whose map is the closest in size
    on a logarithmic scale, a teacher level being paired with several student levels when the teacher has fewer of
    them, for feature maps and for objectness maps alike. The student levels sharing a map size take the teacher
    levels as close in size in the order of the blocks, so that two detectors whose two last levels share a map size
    are paired level by level whatever their block numbers, and a finer teacher map comes before a coarser one as
    close.
    """
    student_maps = {"4": torch.zeros(size=(2, 8, 32, 32)), "5": torch.zeros(size=(2, 8, 16, 16)),
                    "6": torch.zeros(size=(2, 8, 8, 8))}
    teacher_maps = {"5": torch.zeros(size=(2, 16, 64, 64)), "6": torch.zeros(size=(2, 16, 32, 32)),
                    "7": torch.zeros(size=(2, 16, 16, 16))}
    assert match_teacher_levels(student_maps=student_maps, teacher_maps=teacher_maps) == {"4": "6", "5": "7",
                                                                                         "6": "7"}

    # Two levels of the same map size are paired in the order of the blocks, whatever the order of the dictionaries:
    # a detector with itself, then with a teacher of one more block, and with a teacher holding one such level
    same_size_maps = {"7": torch.zeros(size=(2, 8, 4, 4)), "6": torch.zeros(size=(2, 8, 4, 4)),
                      "5": torch.zeros(size=(2, 8, 8, 8))}
    assert match_teacher_levels(student_maps=same_size_maps, teacher_maps=dict(reversed(same_size_maps.items()))) == {
        "7": "7", "6": "6", "5": "5"}
    deeper_teacher_maps = {"6": torch.zeros(size=(2, 16, 8, 8)), "7": torch.zeros(size=(2, 16, 4, 4)),
                           "8": torch.zeros(size=(2, 16, 4, 4))}
    assert match_teacher_levels(student_maps=same_size_maps, teacher_maps=deeper_teacher_maps) == {
        "7": "8", "6": "7", "5": "6"}
    assert match_teacher_levels(student_maps=same_size_maps, teacher_maps={
        "3": torch.zeros(size=(2, 16, 8, 8)), "4": torch.zeros(size=(2, 16, 4, 4))}) == {"7": "4", "6": "4", "5": "3"}

    # A student map of 24 cells lies as far from 12 cells as from 48 cells: the finer map comes first
    assert match_teacher_levels(student_maps={"5": torch.zeros(size=(2, 24, 24))},
                                teacher_maps={"3": torch.zeros(size=(2, 12, 12)),
                                              "2": torch.zeros(size=(2, 48, 48))}) == {"5": "2"}


def test_attention_transfer_compares_where_two_detectors_are_active() -> None:
    """
    Verifies the feature distillation loss: the squared distance between the attention maps of the student and of the
    teacher (mean squared activation over the channels, scaled to a unit norm), averaged over the images and the
    levels. It is 0 for maps active at the same places whatever their channel counts and the scale of their
    activations, takes the attention of a larger teacher map resized to the map of the student, is 2 for maps active
    at disjoint places, and its gradient reaches the student only.
    """
    generator = torch.Generator().manual_seed(0)
    student_features = torch.randn(size=(2, 4, 8, 8), generator=generator)

    # A teacher with twice the channels, every channel three times as active at the same places
    teacher_features = torch.cat(tensors=[student_features, student_features], dim=1) * 3.0
    assert float(compute_attention_transfer_loss(student_feature_maps={"5": student_features},
                                                 teacher_feature_maps={"6": teacher_features})) == pytest.approx(
        expected=0.0, abs=1e-6)

    # The loss of other activations is the squared distance between the two unit attention maps
    other_features = torch.randn(size=(2, 6, 8, 8), generator=generator)
    student_attention = functional.normalize(input=student_features.square().mean(dim=1).flatten(start_dim=1), dim=1)
    other_attention = functional.normalize(input=other_features.square().mean(dim=1).flatten(start_dim=1), dim=1)
    expected_loss = (student_attention - other_attention).square().sum(dim=1).mean()
    loss = compute_attention_transfer_loss(student_feature_maps={"5": student_features},
                                           teacher_feature_maps={"6": other_features})
    assert float(loss) == pytest.approx(expected=float(expected_loss), rel=1e-5) and 0.0 < float(loss) < 2.0

    # A teacher map twice as large, each of its cells repeated, is resized to the same attention
    larger_features = other_features.repeat_interleave(repeats=2, dim=2).repeat_interleave(repeats=2, dim=3)
    assert float(compute_attention_transfer_loss(
        student_feature_maps={"5": student_features},
        teacher_feature_maps={"6": larger_features})) == pytest.approx(expected=float(expected_loss), rel=1e-5)

    # Two levels are averaged, each compared with the teacher level of its size; disjoint places give 2
    left_features = torch.zeros(size=(1, 2, 4, 4))
    left_features[:, :, :, :2] = 1.0
    right_features = torch.zeros(size=(1, 3, 4, 4))
    right_features[:, :, :, 2:] = 5.0
    two_level_loss = compute_attention_transfer_loss(
        student_feature_maps={"5": student_features[:1], "6": left_features},
        teacher_feature_maps={"5": student_features[:1] * 2.0, "6": right_features})
    assert float(two_level_loss) == pytest.approx(expected=(0.0 + 2.0) / 2, abs=1e-5)

    # Computed in float32, the gradient reaching the student only
    student_features.requires_grad_(requires_grad=True)
    other_features.requires_grad_(requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        mixed_precision_loss = compute_attention_transfer_loss(
            student_feature_maps={"5": student_features.to(dtype=torch.bfloat16)},
            teacher_feature_maps={"6": other_features.detach()})
    assert mixed_precision_loss.dtype == torch.float32
    mixed_precision_loss.backward()
    assert student_features.grad is not None and other_features.grad is None


def test_objectness_distillation_compares_the_softened_objectness_of_every_position() -> None:
    """
    Verifies the region proposal distillation loss: the multi-label distillation loss of the objectness logits of
    every position, one probability per position, averaged over the levels, the map of the teacher level of the
    closest size being resized to the map of the student. It is 0 for the objectness of the teacher and the same
    whatever the order of the levels in the dictionaries.
    """
    generator = torch.Generator().manual_seed(0)
    student_maps = {"5": torch.randn(size=(2, 8, 8), generator=generator),
                    "6": torch.randn(size=(2, 4, 4), generator=generator)}
    teacher_maps = {"6": torch.randn(size=(2, 4, 4), generator=generator),
                    "5": torch.randn(size=(2, 8, 8), generator=generator)}
    loss = compute_objectness_distillation_loss(student_objectness_maps=student_maps,
                                                teacher_objectness_maps=teacher_maps, temperature=2.0)
    expected_loss = torch.stack(tensors=[compute_distillation_loss(
        student_logits=student_maps[level].reshape(-1, 1), teacher_logits=teacher_maps[level].reshape(-1, 1),
        temperature=2.0, output_mode="multi_label") for level in ["5", "6"]]).mean()
    assert float(loss) == pytest.approx(expected=float(expected_loss), rel=1e-6) and float(loss) > 0.0
    assert float(compute_objectness_distillation_loss(student_objectness_maps=student_maps,
                                                      teacher_objectness_maps=student_maps,
                                                      temperature=2.0)) == pytest.approx(expected=0.0, abs=1e-7)

    # A teacher map twice as large, each of its cells repeated, is resized to the same logits
    larger_teacher_maps = {"3": teacher_maps["5"].repeat_interleave(repeats=2, dim=1).repeat_interleave(
        repeats=2, dim=2)}
    assert float(compute_objectness_distillation_loss(
        student_objectness_maps={"5": student_maps["5"]}, teacher_objectness_maps=larger_teacher_maps,
        temperature=2.0)) == pytest.approx(expected=float(compute_distillation_loss(
            student_logits=student_maps["5"].reshape(-1, 1), teacher_logits=teacher_maps["5"].reshape(-1, 1),
            temperature=2.0, output_mode="multi_label")), rel=1e-5)
