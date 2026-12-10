"""
Tests of vision_training/losses/segmentation_losses.py: the pixel cross entropy (ignored pixels, class weights on the
whole smoothed loss of a pixel, the focal factor of every class on its own term, the smoothed target kept as optimum),
the soft Dice loss (absent classes, ignored pixels), the Lovász-Softmax loss (1 - IoU of hard predictions, absent
classes, ignored pixels) and the boundary loss (errors weighted by their closeness to the true edges).
"""

import pytest
import torch

from vision_training.core.contracts import IGNORED_LABEL_INDEX
from vision_training.losses.segmentation_losses import (compute_boundary_loss, compute_dice_loss,
                                                        compute_lovasz_softmax_loss,
                                                        compute_segmentation_cross_entropy)
from vision_training.utilities.mask_morphology import compute_edge_distance_weights


def build_logits_and_masks() -> tuple[torch.Tensor, torch.Tensor]:
    """
    Builds random logits of 3 classes on two 4 x 4 images, with masks holding every class and two ignored pixels.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The [2, 3, 4, 4] logits and the [2, 4, 4] masks.
    """
    generator = torch.Generator().manual_seed(0)
    class_logits = torch.randn(size=(2, 3, 4, 4), generator=generator)
    masks = torch.randint(low=0, high=3, size=(2, 4, 4), generator=generator)
    masks[0, 0, 0] = IGNORED_LABEL_INDEX
    masks[1, 3, 3] = IGNORED_LABEL_INDEX
    return class_logits, masks


def test_cross_entropy_without_focal_factor_is_the_weighted_smoothed_cross_entropy() -> None:
    """
    Verifies that with a focal gamma of 0 the loss is the smoothed cross entropy of every labelled pixel weighted by the
    class weight of its true class, averaged over the sum of those weights, and without label smoothing exactly the
    weighted mean cross entropy of PyTorch with its ignore index, as before the smoothing was weighted per pixel.
    """
    class_logits, masks = build_logits_and_masks()
    class_weights = torch.tensor(data=[0.5, 1.0, 3.0])
    labelled_pixels = masks != IGNORED_LABEL_INDEX

    # With label smoothing, the whole smoothed loss of each pixel takes the weight of its true class
    loss = compute_segmentation_cross_entropy(class_logits=class_logits, masks=masks, label_smoothing=0.1,
                                              class_weights=class_weights, focal_gamma=0.0)
    pixel_losses = torch.nn.functional.cross_entropy(input=class_logits, target=masks, ignore_index=IGNORED_LABEL_INDEX,
                                                     label_smoothing=0.1, reduction="none")
    pixel_weights = class_weights[masks.clamp(min=0)] * labelled_pixels
    assert torch.allclose(input=loss, other=(pixel_losses * pixel_weights).sum() / pixel_weights.sum())

    # Without label smoothing, the weighted mean cross entropy of PyTorch
    unsmoothed_loss = compute_segmentation_cross_entropy(class_logits=class_logits, masks=masks, label_smoothing=0.0,
                                                         class_weights=class_weights, focal_gamma=0.0)
    assert torch.allclose(input=unsmoothed_loss, other=torch.nn.functional.cross_entropy(
        input=class_logits, target=masks, weight=class_weights, ignore_index=IGNORED_LABEL_INDEX))


def test_focal_cross_entropy_puts_the_focal_factor_of_every_class_on_its_own_term() -> None:
    """
    Verifies the focal cross entropy: without label smoothing it is the focal loss (1 - p_t) ** gamma * -log p_t of
    every labelled pixel weighted by its true class, exactly as before the smoothing was weighted per pixel; with label
    smoothing every term of the smoothed target is multiplied by the focal factor of its own class,
    sum_c q_c (1 - p_c) ** gamma * -log p_c, the whole loss of a pixel taking the weight of its true class.
    """
    class_logits, masks = build_logits_and_masks()
    class_weights = torch.tensor(data=[0.5, 1.0, 3.0])
    labelled_pixels = masks != IGNORED_LABEL_INDEX
    true_classes = masks.clamp(min=0)
    pixel_weights = class_weights[true_classes] * labelled_pixels
    probabilities = torch.softmax(input=class_logits, dim=1)

    # Without label smoothing, the weighted cross entropy times the focal factor of the true class
    unsmoothed_loss = compute_segmentation_cross_entropy(class_logits=class_logits, masks=masks, label_smoothing=0.0,
                                                         class_weights=class_weights, focal_gamma=2.0)
    weighted_losses = torch.nn.functional.cross_entropy(input=class_logits, target=masks, weight=class_weights,
                                                        ignore_index=IGNORED_LABEL_INDEX, reduction="none")
    true_probabilities = probabilities.gather(dim=1, index=true_classes.unsqueeze(dim=1)).squeeze(dim=1)
    expected_unsmoothed_loss = (weighted_losses * (1.0 - true_probabilities) ** 2.0).sum() / pixel_weights.sum()
    assert unsmoothed_loss.item() == pytest.approx(expected=expected_unsmoothed_loss.item(), rel=1e-6)

    # With label smoothing, the focal factor of every class on its term of the smoothed target
    smoothed_loss = compute_segmentation_cross_entropy(class_logits=class_logits, masks=masks, label_smoothing=0.1,
                                                       class_weights=class_weights, focal_gamma=2.0)
    one_hot_targets = torch.nn.functional.one_hot(input=true_classes, num_classes=3).permute(0, 3, 1, 2)
    smoothed_targets = 0.9 * one_hot_targets + 0.1 / 3
    pixel_losses = (smoothed_targets * (1.0 - probabilities) ** 2.0 * -torch.log(input=probabilities)).sum(dim=1)
    expected_smoothed_loss = (pixel_losses * pixel_weights).sum() / pixel_weights.sum()
    assert smoothed_loss.item() == pytest.approx(expected=expected_smoothed_loss.item(), rel=1e-5)


@pytest.mark.parametrize(argnames="focal_gamma", argvalues=[0.0, 2.0])
def test_smoothed_cross_entropy_keeps_its_optimum_whatever_the_class_weights(focal_gamma: float) -> None:
    """
    Verifies that label smoothing keeps a pixel trained alone at the optimum of its smoothed loss whatever the class
    weights: with weights [1, 20, 1000] (a rare class, and a class absent from training, weighted like a class of a
    single pixel) and a smoothing of 0.1, a class-0 pixel converges to the smoothed target [0.933, 0.033, 0.033]
    without focal factor, and to the probabilities [0.715, 0.142, 0.142] of unit weights with a focal gamma of 2, the
    smoothing terms of the other classes still holding back its confidence. The 'weight' argument of the PyTorch cross
    entropy sent it to the weight-1000 class, and the focal factor of the true class on the whole smoothed loss to a
    probability near 1.

    Args:
        focal_gamma (float): The focusing parameter of the focal factor.
    """
    masks = torch.zeros(size=(1, 1, 1), dtype=torch.int64)
    trained_probabilities = {}
    for weights_name, class_weights in [("unit", torch.ones(size=(3,))),
                                        ("balanced", torch.tensor(data=[1.0, 20.0, 1000.0]))]:
        logits = torch.zeros(size=(1, 3, 1, 1), requires_grad=True)
        optimizer = torch.optim.SGD(params=[logits], lr=0.5)
        for _ in range(3000):
            optimizer.zero_grad()
            compute_segmentation_cross_entropy(class_logits=logits, masks=masks, label_smoothing=0.1,
                                               class_weights=class_weights, focal_gamma=focal_gamma).backward()
            optimizer.step()
        trained_probabilities[weights_name] = torch.softmax(input=logits.detach(), dim=1).flatten()

    expected_probabilities = torch.tensor(data=[0.9 + 0.1 / 3, 0.1 / 3, 0.1 / 3] if focal_gamma == 0.0 else
                                          [0.7153, 0.1423, 0.1423])
    assert torch.allclose(input=trained_probabilities["unit"], other=expected_probabilities, atol=1e-3)
    assert torch.allclose(input=trained_probabilities["balanced"], other=expected_probabilities, atol=1e-3)


def test_dice_loss_leaves_out_the_absent_classes() -> None:
    """
    Verifies that a class absent from the labelled pixels does not enter the mean Dice, whatever its probabilities,
    and that a batch without labelled pixel gives a loss of 0.
    """
    masks = torch.tensor(data=[[[0, 0, 1, 1]]])
    logits = torch.zeros(size=(1, 3, 1, 4))
    logits[:, 2] = torch.tensor(data=[5.0, -5.0, 5.0, -5.0])

    # Mean Dice of the present classes 0 and 1 only, computed by hand from the probabilities
    probabilities = torch.softmax(input=logits, dim=1)[0, :, 0]
    targets = torch.tensor(data=[[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    present_dice = [2.0 * (probabilities[class_index] * targets[class_index]).sum() /
                    (probabilities[class_index].sum() + targets[class_index].sum()) for class_index in [0, 1]]
    expected_loss = 1.0 - (present_dice[0] + present_dice[1]) / 2.0
    assert torch.allclose(input=compute_dice_loss(class_logits=logits, masks=masks), other=expected_loss)
    ignored_masks = torch.full(size=(1, 1, 4), fill_value=IGNORED_LABEL_INDEX)
    assert compute_dice_loss(class_logits=logits, masks=ignored_masks) == 0.0


def test_lovasz_loss_of_hard_predictions_is_one_minus_the_iou() -> None:
    """
    Verifies that for hard predictions (probabilities of 0 or 1) the Lovász-Softmax loss is exactly the mean of
    1 - IoU over the classes present in the labelled pixels: an absent class predicted on some pixels and the ignored
    pixels being left out.
    """
    # Class 0 on the first 4 pixels, class 1 on the next 4, the last pixel ignored; predictions: class 0 on the first
    # 3 pixels, class 1 on the next 3, the absent class 2 on the last 3
    masks = torch.tensor(data=[[[0, 0, 0, 0, 1, 1, 1, 1, IGNORED_LABEL_INDEX]]])
    predicted_classes = torch.tensor(data=[0, 0, 0, 1, 1, 1, 2, 2, 2])
    predicted_one_hot = torch.nn.functional.one_hot(input=predicted_classes, num_classes=3).float()
    class_logits = 100.0 * predicted_one_hot.T.reshape(1, 3, 1, 9)

    # IoU of class 0: 3 / 4, of class 1: 2 / (4 + 3 - 2) = 2 / 5
    expected_loss = ((1.0 - 3 / 4) + (1.0 - 2 / 5)) / 2.0
    assert compute_lovasz_softmax_loss(class_logits=class_logits, masks=masks).item() == pytest.approx(
        expected=expected_loss, abs=1e-6)

    # A perfect prediction gives 0, a batch without labelled pixel gives 0
    true_one_hot = torch.nn.functional.one_hot(input=masks.clamp(min=0)[0, 0], num_classes=3).float()
    perfect_logits = 100.0 * true_one_hot.T.reshape(1, 3, 1, 9)
    assert compute_lovasz_softmax_loss(class_logits=perfect_logits, masks=masks).item() == pytest.approx(
        expected=0.0, abs=1e-6)
    ignored_masks = torch.full(size=(1, 1, 9), fill_value=IGNORED_LABEL_INDEX)
    assert compute_lovasz_softmax_loss(class_logits=class_logits, masks=ignored_masks).item() == 0.0


def test_boundary_loss_only_counts_the_pixels_near_the_edges() -> None:
    """
    Verifies that the boundary loss is the cross entropy of the pixels weighted by their closeness to the true edge,
    so that any logits on the pixels farther than the boundary distance change nothing, and that a mask without edge
    gives a loss of 0.
    """
    masks = torch.zeros(size=(1, 4, 16), dtype=torch.int64)
    masks[0, :, 8:] = 1
    class_logits = torch.randn(size=(1, 2, 4, 16), generator=torch.Generator().manual_seed(0))
    edge_weights = compute_edge_distance_weights(masks=masks, maximum_distance=2)
    loss = compute_boundary_loss(class_logits=class_logits, masks=masks, edge_weights=edge_weights)

    # Weighted mean of the cross entropy of every pixel
    pixel_losses = torch.nn.functional.cross_entropy(input=class_logits, target=masks, reduction="none")
    assert loss.item() == pytest.approx(expected=float((pixel_losses * edge_weights).sum() / edge_weights.sum()))

    # Pixels 3 columns or more away from the edge between columns 7 and 8 take no part
    changed_logits = class_logits.clone()
    changed_logits[..., :5] = 50.0
    changed_logits[..., 11:] = -50.0
    assert compute_boundary_loss(class_logits=changed_logits, masks=masks, edge_weights=edge_weights).item() == \
        pytest.approx(expected=loss.item())

    # A mask of a single class has no edge
    uniform_masks = torch.zeros(size=(1, 4, 16), dtype=torch.int64)
    assert compute_boundary_loss(class_logits=class_logits, masks=uniform_masks,
                                 edge_weights=compute_edge_distance_weights(masks=uniform_masks,
                                                                            maximum_distance=2)).item() == 0.0
