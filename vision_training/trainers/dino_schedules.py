"""
Schedules and loss weights of the DINO method of the self-supervised task, read by the self-supervised trainer at
every training step: the temperature of the teacher, warmed up over the first iterations, the weight of every loss in
the total loss, and, for the Gram anchoring of DINOv3 ('ProjectionHead.dino.gram_anchoring'), the weights of the
losses once the anchoring starts and the number of times the Gram teacher has been refreshed. Every value only depends
on the iteration, so that a resumed run continues the schedules exactly without storing any state, like the learning
rate schedule.
"""

import math

from typing import Dict, Optional

from vision_training.data.augmentations import NUMBER_VIEWS

# Temperature dividing the prototype scores of the teacher: its value at the first iteration and after the warm-up
# (warmup_teacher_temp and teacher_temp of DINOv2), a sharper teacher being reached once its targets are reliable
TEACHER_TEMPERATURE_RANGE = (0.04, 0.07)

# Iterations over which the weights of the losses move to their values of the Gram anchoring once it starts, on a
# cosine (the cosine_epochs of the loss weight schedules of the DINOv3 refinement recipe)
GRAM_WEIGHT_RAMP_ITERATIONS = 1000

# Weight of the KoLeo regularizer of the image tokens of one global view (dino.koleo_loss_weight of DINOv2) and of the
# iBOT loss of the hidden patch tokens (ibot.loss_weight)
KOLEO_LOSS_WEIGHT = 0.1
IBOT_LOSS_WEIGHT = 1.0

# Largest norm of the gradients of the backbone and of each head of the DINO method, each clipped on its own before
# the optimizer step (optim.clip_grad of DINOv2)
GRADIENT_CLIPPING_NORM = 3.0


def compute_dino_loss_weights(number_local_views: int, local_loss_weight: float = 1.0,
                              gram_loss_weight: Optional[float] = None) -> Dict[str, float]:
    """
    Gives the weight of every loss of the DINO method in the total loss of a training step, keyed by the loss outputs
    of SelfSupervisedModel.compute_dino_losses, as DINOv2 assembles them: the two DINO losses share a weight of 1 by
    their numbers of pairs of views (2 pairs of global views, 2 pairs per local view, so 1/9 and 8/9 with 8 local
    views), the KoLeo regularizer, averaged over the global views by the model, counts once per global view, and the
    iBOT loss once. The Gram anchoring lowers the DINO loss of the local views and adds the Gram loss, each by its
    ramped weight of the iteration.

    Args:
        number_local_views (int): The number of local views of every image, 0 for none.
        local_loss_weight (float): The factor of the DINO loss of the local views, below 1 during the Gram anchoring.
            Defaults to 1.0.
        gram_loss_weight (Optional[float]): The weight of the Gram loss, or None for a step without Gram loss.
            Defaults to None.

    Returns:
        Dict[str, float]: The weight of every loss the step computes.
    """
    number_global_pairs = NUMBER_VIEWS * (NUMBER_VIEWS - 1)
    number_local_pairs = NUMBER_VIEWS * number_local_views
    number_pairs = number_global_pairs + number_local_pairs
    loss_weights = {"dino_global_loss": number_global_pairs / number_pairs,
                    "koleo_loss": KOLEO_LOSS_WEIGHT * NUMBER_VIEWS, "ibot_loss": IBOT_LOSS_WEIGHT}

    # Losses only some steps compute: the local views of the run, and the Gram anchoring
    if number_local_views > 0:
        loss_weights["dino_local_loss"] = local_loss_weight * number_local_pairs / number_pairs
    if gram_loss_weight is not None:
        loss_weights["gram_loss"] = gram_loss_weight
    return loss_weights


def compute_teacher_temperature(iteration: int, warmup_iterations: int) -> float:
    """
    Gives the temperature of the teacher of the DINO method at a training iteration: a linear warm-up from the first
    value of TEACHER_TEMPERATURE_RANGE to the second over the warm-up iterations, then the second value. A low
    temperature sharpens the targets of the teacher, which the first iterations need while every image still gets
    nearly the same scores.

    Args:
        iteration (int): The training iteration, starting at 1.
        warmup_iterations (int): The number of iterations of the warm-up, 0 for the final temperature at once.

    Returns:
        float: The teacher temperature.
    """
    starting_temperature, final_temperature = TEACHER_TEMPERATURE_RANGE
    if iteration > warmup_iterations:
        return final_temperature
    return starting_temperature + (final_temperature - starting_temperature) * (iteration - 1) / warmup_iterations


def compute_ramped_weight(iteration: int, start_iteration: int, starting_weight: float, final_weight: float,
                          ramp_iterations: int = GRAM_WEIGHT_RAMP_ITERATIONS) -> float:
    """
    Gives the weight of a loss of the DINO method whose value changes when the Gram anchoring starts: the starting
    weight up to the start iteration, then a cosine ramp to the final weight over the ramp iterations, then the final
    weight. The Gram loss goes from 0 to its weight this way, and the DINO loss of the local views from 1 to its
    weight of the anchoring, so that the losses of the run never jump.

    Args:
        iteration (int): The training iteration, starting at 1.
        start_iteration (int): The last iteration at the starting weight, the Gram anchoring starting right after it.
        starting_weight (float): The weight before the start.
        final_weight (float): The weight after the ramp.
        ramp_iterations (int): The number of iterations of the ramp, at least 1. Defaults to
            GRAM_WEIGHT_RAMP_ITERATIONS.

    Returns:
        float: The weight of the loss at the iteration.
    """
    if iteration <= start_iteration:
        return starting_weight
    ramp_progress = min(1.0, (iteration - start_iteration) / ramp_iterations)
    return final_weight + (starting_weight - final_weight) * 0.5 * (1.0 + math.cos(math.pi * ramp_progress))


def count_gram_teacher_updates(iteration: int, start_iteration: int, update_interval: int,
                               maximum_updates: int) -> int:
    """
    Counts the refreshes of the Gram teacher due once a training iteration is done: the Gram teacher, taken from the
    teacher when the Gram anchoring starts, is replaced by the teacher of the moment every update interval after the
    start, up to the maximum number of refreshes, as the DINOv3 refinement recipe does. The trainer refreshes it when
    the count of the iteration is above the one of its Gram teacher.

    Args:
        iteration (int): The training iteration just done, starting at 1.
        start_iteration (int): The last iteration before the Gram anchoring.
        update_interval (int): The number of iterations between two refreshes, at least 1.
        maximum_updates (int): The largest number of refreshes, 0 for a Gram teacher never refreshed.

    Returns:
        int: The number of refreshes due, between 0 and the maximum.
    """
    if iteration <= start_iteration:
        return 0
    return min(maximum_updates, (iteration - start_iteration) // update_interval)
