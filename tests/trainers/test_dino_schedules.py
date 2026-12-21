"""
Tests of the schedules of the DINO method of the self-supervised task (vision_training/trainers/dino_schedules.py),
read by the self-supervised trainer at every training step: the warm-up of the teacher temperature, the cosine ramp of
the loss weights when the Gram anchoring starts, and the number of refreshes of the Gram teacher, each depending on
the iteration only, and the weight of every loss in the total loss.
"""

import pytest

from vision_training.trainers.dino_schedules import (GRAM_WEIGHT_RAMP_ITERATIONS, TEACHER_TEMPERATURE_RANGE,
                                                     compute_dino_loss_weights, compute_ramped_weight,
                                                     compute_teacher_temperature, count_gram_teacher_updates)


def test_dino_loss_weights_follow_the_numbers_of_view_pairs() -> None:
    """
    Verifies the weights of the losses of a step: with 8 local views the DINO losses of the global and of the local
    views weigh 1/9 and 8/9, the 2 and 16 pairs of views of the 18 of an image, the KoLeo regularizer 0.1 for each of
    the 2 global views and the iBOT loss 1; without local views the global DINO loss weighs 1 and no local loss is
    listed; the Gram anchoring halves the local loss and adds the Gram loss with its weight.
    """
    assert compute_dino_loss_weights(number_local_views=8) == pytest.approx(
        expected={"dino_global_loss": 1 / 9, "dino_local_loss": 8 / 9, "koleo_loss": 0.2, "ibot_loss": 1.0})
    assert compute_dino_loss_weights(number_local_views=0) == pytest.approx(
        expected={"dino_global_loss": 1.0, "koleo_loss": 0.2, "ibot_loss": 1.0})
    assert compute_dino_loss_weights(number_local_views=2, local_loss_weight=0.5,
                                     gram_loss_weight=2.0) == pytest.approx(
        expected={"dino_global_loss": 1 / 3, "dino_local_loss": 1 / 3, "koleo_loss": 0.2, "ibot_loss": 1.0,
                  "gram_loss": 2.0})
    assert compute_dino_loss_weights(number_local_views=2, gram_loss_weight=0.0)["gram_loss"] == 0.0


def test_teacher_temperature_warms_up_linearly_then_stays() -> None:
    """
    Verifies the teacher temperature: the starting value at the first iteration, halfway between both values in the
    middle of the warm-up, the final value right after it and for every later iteration, and the final value at once
    without warm-up.
    """
    starting_temperature, final_temperature = TEACHER_TEMPERATURE_RANGE

    assert compute_teacher_temperature(iteration=1, warmup_iterations=100) == pytest.approx(
        expected=starting_temperature)
    assert compute_teacher_temperature(iteration=51, warmup_iterations=100) == pytest.approx(
        expected=(starting_temperature + final_temperature) / 2)
    assert compute_teacher_temperature(iteration=100, warmup_iterations=100) < final_temperature
    assert compute_teacher_temperature(iteration=101, warmup_iterations=100) == final_temperature
    assert compute_teacher_temperature(iteration=10_000, warmup_iterations=100) == final_temperature
    assert compute_teacher_temperature(iteration=1, warmup_iterations=0) == final_temperature


def test_teacher_temperature_never_decreases() -> None:
    """
    Verifies that the teacher temperature rises at every iteration of the warm-up and never falls afterwards.
    """
    temperatures = [compute_teacher_temperature(iteration=iteration, warmup_iterations=30)
                    for iteration in range(1, 60)]

    assert all(next_temperature >= temperature
               for temperature, next_temperature in zip(temperatures, temperatures[1:]))
    assert temperatures[29] > temperatures[0]


def test_ramped_weight_moves_on_a_cosine_after_the_start() -> None:
    """
    Verifies the weight of a loss changed by the Gram anchoring: the starting weight up to the start iteration, the
    middle of both weights halfway through the ramp, the final weight at the end of the ramp and afterwards, both for
    a weight that rises (the Gram loss, 0 to 2) and one that falls (the local DINO loss, 1 to 0.5).
    """
    for starting_weight, final_weight in [(0.0, 2.0), (1.0, 0.5)]:
        assert compute_ramped_weight(iteration=1, start_iteration=500, starting_weight=starting_weight,
                                     final_weight=final_weight) == starting_weight
        assert compute_ramped_weight(iteration=500, start_iteration=500, starting_weight=starting_weight,
                                     final_weight=final_weight) == starting_weight
        assert compute_ramped_weight(iteration=500 + GRAM_WEIGHT_RAMP_ITERATIONS // 2, start_iteration=500,
                                     starting_weight=starting_weight, final_weight=final_weight) == pytest.approx(
            expected=(starting_weight + final_weight) / 2)
        assert compute_ramped_weight(iteration=500 + GRAM_WEIGHT_RAMP_ITERATIONS, start_iteration=500,
                                     starting_weight=starting_weight, final_weight=final_weight) == pytest.approx(
            expected=final_weight)
        assert compute_ramped_weight(iteration=1_000_000, start_iteration=500, starting_weight=starting_weight,
                                     final_weight=final_weight) == pytest.approx(expected=final_weight)


def test_ramped_weight_starts_slowly() -> None:
    """
    Verifies the shape of the ramp: a tenth of the way through, the cosine has moved by less than a tenth of the
    change, and a ramp of one iteration reaches the final weight at the first iteration after the start.
    """
    early_weight = compute_ramped_weight(iteration=110, start_iteration=10, starting_weight=0.0, final_weight=2.0,
                                         ramp_iterations=1000)

    assert 0.0 < early_weight < 0.2
    assert compute_ramped_weight(iteration=11, start_iteration=10, starting_weight=0.0, final_weight=2.0,
                                 ramp_iterations=1) == pytest.approx(expected=2.0)


def test_gram_teacher_updates_follow_the_interval_up_to_the_maximum() -> None:
    """
    Verifies the refreshes of the Gram teacher with a start at iteration 1,000, an interval of 100 and at most 3
    refreshes: none up to iteration 1,099, the first one once iteration 1,100 is done, the third at 1,300, and no
    more afterwards, as the DINOv3 recipe refreshes at 1,010,000, 1,020,000 and 1,030,000 after a start at 1,000,000.
    """
    update_counts = {iteration: count_gram_teacher_updates(iteration=iteration, start_iteration=1000,
                                                           update_interval=100, maximum_updates=3)
                     for iteration in [1, 1000, 1099, 1100, 1199, 1200, 1300, 1400, 50_000]}

    assert update_counts == {1: 0, 1000: 0, 1099: 0, 1100: 1, 1199: 1, 1200: 2, 1300: 3, 1400: 3, 50_000: 3}
    assert count_gram_teacher_updates(iteration=1_030_000, start_iteration=1_000_000, update_interval=10_000,
                                      maximum_updates=3) == 3
    assert count_gram_teacher_updates(iteration=5000, start_iteration=1000, update_interval=100,
                                      maximum_updates=0) == 0
