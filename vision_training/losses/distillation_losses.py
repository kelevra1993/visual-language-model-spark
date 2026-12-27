"""
Loss of the knowledge distillation of the tasks holding the 'Distillation' section: the student learns the class
probabilities a trained teacher run gives to the same augmented images, both softened by a temperature, instead of
only the one-hot labels (Hinton et al., 2015, "Distilling the Knowledge in a Neural Network").
The classification trainer compares the logits of the images, the sequence classification trainer those of the
sequences, the sequence labelling trainer those of their real frames, the segmentation trainer those of the pixels,
the detection trainer the logits of the proposals sampled by the student, which the teacher classifies on its own
feature maps (TwoStageDetector.classify_proposals).
The instance segmentation trainer adds the distillation of the masks of the positive proposals
('Distillation.mask_weight'), every pixel of a mask being one decision of compute_distillation_loss.
"""

import torch

from torch.nn import functional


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
