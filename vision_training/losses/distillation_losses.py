"""
Loss of the knowledge distillation of the tasks holding the 'Distillation' section: the student learns the class
probabilities a trained teacher run gives to the same augmented images, both softened by a temperature, instead of
only the one-hot labels (Hinton et al., 2015, "Distilling the Knowledge in a Neural Network").
The classification trainer compares the logits of the images, the sequence classification trainer those of the
sequences, the sequence labelling trainer those of their real frames, the segmentation trainer those of the pixels,
the detection trainer the logits of the proposals sampled by the student, which the teacher predicts on its own
feature maps (TwoStageDetector.predict_proposals).
The detection trainer may add three losses to it, each with its own weight of the 'Distillation' section: the bounded
box regression of the foreground proposals (compute_bounded_regression_loss), the attention transfer between the
feature maps of the two detectors (compute_attention_transfer_loss) and the distillation of the objectness maps of
their region proposal networks (compute_objectness_distillation_loss), the levels of the two detectors being paired
by the size of their maps (match_teacher_levels). The instance segmentation trainer adds the distillation of the masks
of the positive proposals ('Distillation.mask_weight'), every pixel of a mask being one decision of
compute_distillation_loss.
"""

import math
import torch

from torch.nn import functional
from typing import Dict

# Margin m of the bounded box regression loss (Chen et al., 2017, Eq. 4): the student pays its squared offset error
# when this error plus m exceeds the one of the teacher. The paper gives no value; 0 compares the two errors as they are
BOUNDED_REGRESSION_MARGIN = 0.0


def compute_distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float,
                              output_mode: str) -> torch.Tensor:
    """
    Computes the distillation loss of the trainers teaching a student with a teacher run: the Kullback-Leibler
    divergence from the teacher probabilities to the student probabilities, both computed from the logits divided by
    the temperature, times the square of the temperature so that its gradients keep the scale of those of the ground
    truth loss whatever the temperature. A softmax over the classes for one class per sample ("multi_class", the
    images or the sequences of the classifiers and the proposals of the detector with their background class), an
    independent sigmoid per class for several classes per sample ("multi_label", the divergence of every class
    averaged, the classes being the pixels of a mask for the mask distillation of the instance segmentation).
    Computed in float32, the forward passes running in bfloat16, and 0 when the student gives the teacher
    probabilities.

    Args:
        student_logits (torch.Tensor): The [N, K] logits of the student, with gradient.
        teacher_logits (torch.Tensor): The [N, K] logits of the teacher on the same samples, without gradient.
        temperature (float): The temperature T dividing both logits, 'Distillation.temperature', above 0.
        output_mode (str): "multi_class" (softmax) or "multi_label" (sigmoid of every class).

    Returns:
        torch.Tensor: The scalar loss, averaged over the N samples, 0 without any sample.

    Raises:
        ValueError: If the two logits differ in shape, or if the output mode is unknown.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(f"The student and teacher logits must have the same shape, got {tuple(student_logits.shape)} "
                         f"and {tuple(teacher_logits.shape)}: the teacher must predict the classes of the student.")

    # No sample (e.g. a batch without sampled proposal) gives a zero loss that keeps the graph of the student
    if student_logits.shape[0] == 0:
        return student_logits.sum() * 0.0

    with torch.autocast(device_type=student_logits.device.type, enabled=False):
        student_scaled_logits = student_logits.to(dtype=torch.float32) / temperature
        teacher_scaled_logits = teacher_logits.to(dtype=torch.float32) / temperature

        # One class per sample: divergence of the two softmax distributions, summed over the classes
        if output_mode == "multi_class":
            teacher_log_probabilities = functional.log_softmax(input=teacher_scaled_logits, dim=-1)
            student_log_probabilities = functional.log_softmax(input=student_scaled_logits, dim=-1)
            divergence = (teacher_log_probabilities.exp() *
                          (teacher_log_probabilities - student_log_probabilities)).sum(dim=-1)

        # Several classes per sample: divergence of the two Bernoulli distributions of every class, from the log
        # sigmoids of the logits and of their opposites, which stay finite for large logits
        elif output_mode == "multi_label":
            teacher_probabilities = torch.sigmoid(input=teacher_scaled_logits)
            positive_terms = teacher_probabilities * (functional.logsigmoid(input=teacher_scaled_logits) -
                                                      functional.logsigmoid(input=student_scaled_logits))
            negative_terms = (1.0 - teacher_probabilities) * (functional.logsigmoid(input=-teacher_scaled_logits) -
                                                              functional.logsigmoid(input=-student_scaled_logits))
            divergence = (positive_terms + negative_terms).mean(dim=-1)
        else:
            raise ValueError(f"The output mode must be 'multi_class' or 'multi_label', got {output_mode!r}.")

        return divergence.mean() * temperature ** 2


def compute_bounded_regression_loss(student_offsets: torch.Tensor, teacher_offsets: torch.Tensor,
                                    target_offsets: torch.Tensor) -> torch.Tensor:
    """
    Computes the box distillation loss of the detection trainer ('Distillation.box_weight'), the bounded regression
    loss of Chen et al. (2017, "Learning Efficient Object Detection Models with Knowledge Distillation", Eq. 4): a
    foreground proposal pays the squared distance between the offsets of the student and its ground truth offsets
    only when this distance, plus BOUNDED_REGRESSION_MARGIN, exceeds the one of the teacher on the same proposal, and
    nothing otherwise. The teacher offsets are thus an upper bound of the error of the student and never a target,
    since a teacher box may be worse than the ground truth box. Computed in float32, the forward passes running in
    bfloat16.

    Args:
        student_offsets (torch.Tensor): The [P, 4] offsets [dx, dy, dw, dh] of the student for the class of the
            ground truth box of every foreground proposal, with gradient.
        teacher_offsets (torch.Tensor): The [P, 4] offsets of the teacher for the same proposals and classes, without
            gradient.
        target_offsets (torch.Tensor): The [P, 4] offsets of the proposals towards their ground truth boxes.

    Returns:
        torch.Tensor: The scalar loss, averaged over the P proposals, 0 without any proposal.

    Raises:
        ValueError: If the three offsets differ in shape.
    """
    if not student_offsets.shape == teacher_offsets.shape == target_offsets.shape:
        raise ValueError(f"The student, teacher and target offsets must have the same shape, got "
                         f"{tuple(student_offsets.shape)}, {tuple(teacher_offsets.shape)} and "
                         f"{tuple(target_offsets.shape)}.")

    # No foreground proposal gives a zero loss that keeps the graph of the student
    if student_offsets.shape[0] == 0:
        return student_offsets.sum().to(dtype=torch.float32) * 0.0

    with torch.autocast(device_type=student_offsets.device.type, enabled=False):
        # Squared distance of the offsets of both detectors to the ground truth offsets, summed over the coordinates
        float_targets = target_offsets.to(dtype=torch.float32)
        student_errors = (student_offsets.to(dtype=torch.float32) - float_targets).square().sum(dim=-1)
        teacher_errors = (teacher_offsets.to(dtype=torch.float32) - float_targets).square().sum(dim=-1)

        # The proposals the student regresses worse than the teacher pay their error, the others nothing
        student_is_worse = student_errors + BOUNDED_REGRESSION_MARGIN > teacher_errors
        return (student_errors * student_is_worse.to(dtype=torch.float32)).mean()


def match_teacher_levels(student_maps: Dict[str, torch.Tensor], teacher_maps: Dict[str, torch.Tensor]
                         ) -> Dict[str, str]:
    """
    Pairs every level of a student detector with a level of its teacher, for the losses comparing the maps of the two
    detectors level by level (compute_attention_transfer_loss, compute_objectness_distillation_loss): the two
    detectors may have other levels, other strides and another input size, but both see the same image, so the level
    of the teacher whose map is the closest in size to the one of the student covers it with the closest cells. The
    sizes are compared by their ratio. Two levels of a detector share a map size when its last block does not pool:
    the student levels of one map size then take the teacher levels as close in size in the order of the blocks,
    the first student level the first of them, so that the last levels of two such detectors are paired one to one
    whatever their block numbers. Between a finer and a coarser teacher map as close, the finer one comes first. A
    teacher level may be paired with several student levels.

    Args:
        student_maps (Dict[str, torch.Tensor]): The [..., H, W] maps of the student, keyed by detection level, the
            number of a backbone block.
        teacher_maps (Dict[str, torch.Tensor]): The [..., H, W] maps of the teacher, keyed by detection level.

    Returns:
        Dict[str, str]: The teacher level of every student level, in the order of the student levels.
    """
    matched_levels = {}
    for student_level, student_map in student_maps.items():
        student_height = student_map.shape[-2]

        # Teacher levels the closest in size on a logarithmic scale, the finer maps first, then the first blocks
        size_gaps = {teacher_level: abs(math.log(teacher_map.shape[-2] / student_height))
                     for teacher_level, teacher_map in teacher_maps.items()}
        closest_levels = sorted(
            (-teacher_maps[teacher_level].shape[-2], int(teacher_level), teacher_level)
            for teacher_level, size_gap in size_gaps.items()
            if math.isclose(size_gap, min(size_gaps.values()), rel_tol=1e-9, abs_tol=1e-12))

        # Place of the student level among the student levels of its map size, which take these levels in order
        level_rank = sum(1 for other_level, other_map in student_maps.items()
                         if other_map.shape[-2] == student_height and int(other_level) < int(student_level))
        matched_levels[student_level] = closest_levels[min(level_rank, len(closest_levels) - 1)][2]
    return matched_levels


def compute_attention_transfer_loss(student_feature_maps: Dict[str, torch.Tensor],
                                    teacher_feature_maps: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Computes the feature distillation loss of the detection trainer ('Distillation.feature_weight'), the attention
    transfer of Zagoruyko and Komodakis (2017, "Paying More Attention to Attention", Eq. 2): the attention map of a
    feature map is the mean of its squared activations over its channels, flattened and scaled to a unit L2 norm, and
    the loss is the squared distance between the attention maps of the student and of the teacher. It compares where
    the two detectors are active and not their activations, so it needs no adapter layer between detectors of other
    channel counts. Every student level is compared with the teacher level of the closest size
    (match_teacher_levels), the attention of the teacher being resized to the map of the student, and the loss is
    averaged over the images and over the levels: within [0, 2] whatever the size of the maps, where the code of the
    authors averages it over the positions too, with a beta of 1000. Computed in float32.

    Args:
        student_feature_maps (Dict[str, torch.Tensor]): The [B, C, H, W] feature maps of the student after its neck,
            keyed by detection level, with gradient.
        teacher_feature_maps (Dict[str, torch.Tensor]): The [B, C_t, H_t, W_t] feature maps of the teacher on the
            same images, keyed by its own detection levels, without gradient.

    Returns:
        torch.Tensor: The scalar loss, 0 when the two detectors are active at the same places.
    """
    level_losses = []
    matched_levels = match_teacher_levels(student_maps=student_feature_maps, teacher_maps=teacher_feature_maps)
    for student_level, teacher_level in matched_levels.items():
        student_features = student_feature_maps[student_level]
        with torch.autocast(device_type=student_features.device.type, enabled=False):
            # Mean squared activation of every position over the channels, of shape [B, 1, H, W]
            student_attention = student_features.to(dtype=torch.float32).square().mean(dim=1, keepdim=True)
            teacher_attention = teacher_feature_maps[teacher_level].to(dtype=torch.float32).square().mean(
                dim=1, keepdim=True)

            # Attention of the teacher brought to the positions of the student
            if teacher_attention.shape[-2:] != student_attention.shape[-2:]:
                teacher_attention = functional.interpolate(input=teacher_attention, size=student_attention.shape[-2:],
                                                           mode="bilinear", align_corners=False)

            # Squared distance between the two attention maps of unit norm, of every image
            attention_differences = (functional.normalize(input=student_attention.flatten(start_dim=1), dim=1) -
                                     functional.normalize(input=teacher_attention.flatten(start_dim=1), dim=1))
            level_losses.append(attention_differences.square().sum(dim=1).mean())
    return torch.stack(tensors=level_losses).mean()


def compute_objectness_distillation_loss(student_objectness_maps: Dict[str, torch.Tensor],
                                         teacher_objectness_maps: Dict[str, torch.Tensor],
                                         temperature: float) -> torch.Tensor:
    """
    Computes the region proposal distillation loss of the detection trainer ('Distillation.proposal_weight'): the
    objectness map of a level holds, for every position, the highest objectness logit of its anchors
    (get_objectness_maps), and the student learns the softened objectness probability of the teacher at every
    position (compute_distillation_loss in multi-label mode, one probability per position). The two detectors may
    have other anchors, which Chen et al. (2017) compare one by one, so the comparison per position is a choice of
    this repository: every student level is compared with the teacher level of the closest size
    (match_teacher_levels), the map of the teacher being resized to the one of the student, and the loss is averaged
    over the levels.

    Args:
        student_objectness_maps (Dict[str, torch.Tensor]): The [B, H, W] objectness logits of the student, keyed by
            detection level, with gradient.
        teacher_objectness_maps (Dict[str, torch.Tensor]): The [B, H_t, W_t] objectness logits of the teacher on the
            same images, keyed by its own detection levels, without gradient.
        temperature (float): The temperature T dividing both logits, 'Distillation.temperature', above 0.

    Returns:
        torch.Tensor: The scalar loss, 0 when the student gives the objectness probabilities of the teacher.
    """
    level_losses = []
    matched_levels = match_teacher_levels(student_maps=student_objectness_maps, teacher_maps=teacher_objectness_maps)
    for student_level, teacher_level in matched_levels.items():
        student_logits = student_objectness_maps[student_level]
        teacher_logits = teacher_objectness_maps[teacher_level].to(dtype=torch.float32)

        # Objectness logits of the teacher brought to the positions of the student
        if teacher_logits.shape[-2:] != student_logits.shape[-2:]:
            teacher_logits = functional.interpolate(input=teacher_logits.unsqueeze(dim=1),
                                                    size=student_logits.shape[-2:], mode="bilinear",
                                                    align_corners=False).squeeze(dim=1)

        # One row per position, its single column being its objectness logit
        level_losses.append(compute_distillation_loss(
            student_logits=student_logits.reshape(-1, 1), teacher_logits=teacher_logits.reshape(-1, 1),
            temperature=temperature, output_mode="multi_label"))
    return torch.stack(tensors=level_losses).mean()
