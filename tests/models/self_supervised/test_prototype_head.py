"""
Tests of the prototype head of the DINO method of the self-supervised task
(vision_training/models/self_supervised/prototype_head.py), built twice by the self-supervised model for its image
tokens and its patch tokens: the scores are the products of the prototypes with the L2 normalized bottleneck vectors,
so they do not depend on the scale of these vectors, the prototype layer has no bias and keeps its starting weights
under the He initialization of the trainer, and the head takes an empty batch of tokens and the bfloat16 autocast of
mixed precision.
"""

import pytest
import torch

from torch.nn import functional as torch_functional

from vision_training.models.components.convolution_block import BATCH_NORMALIZATION_MOMENTUM
from vision_training.models.components.weight_initialization import initialize_weights
from vision_training.models.self_supervised.prototype_head import (PROTOTYPE_INITIALIZATION_STANDARD_DEVIATION,
                                                                   PrototypeHead)

DEVICE = torch.device(device="cpu")


def build_prototype_head(fully_connected_normalization: str = "none", number_prototypes: int = 12) -> PrototypeHead:
    """
    Builds a seeded prototype head on tokens of 16 features, with one hidden layer of 24 units and a bottleneck of 8.

    Args:
        fully_connected_normalization (str): The normalization of the hidden layer. Defaults to "none".
        number_prototypes (int): The number of prototypes. Defaults to 12.

    Returns:
        PrototypeHead: The head.
    """
    torch.manual_seed(seed=0)
    return PrototypeHead(input_features=16, fully_connected=[24, 8],
                         fully_connected_normalization=fully_connected_normalization,
                         batch_normalization_momentum=BATCH_NORMALIZATION_MOMENTUM,
                         number_prototypes=number_prototypes, device=DEVICE, dtype=torch.float32)


@pytest.mark.parametrize("fully_connected_normalization", ["none", "layer"])
def test_scores_are_the_prototypes_times_the_normalized_bottleneck_vectors(fully_connected_normalization: str) -> None:
    """
    Verifies the scores against the layers run by hand: the hidden layers, the bottleneck layer, the L2
    normalization, then the product with every prototype, so that a score never exceeds the norm of its prototype.

    Args:
        fully_connected_normalization (str): The normalization of the hidden layer.
    """
    head = build_prototype_head(fully_connected_normalization=fully_connected_normalization)
    tokens = torch.randn(size=(5, 16))

    bottleneck_vectors = head.bottleneck_layer(head.fully_connected_block(tokens))
    expected_scores = torch_functional.normalize(input=bottleneck_vectors, dim=1) @ head.prototype_layer.weight.T
    scores = head(tokens=tokens)

    assert scores.shape == (5, 12)
    assert torch.allclose(input=scores, other=expected_scores, atol=1e-6)
    assert bool((scores.abs() <= head.prototype_layer.weight.norm(dim=1) + 1e-6).all())


def test_scores_do_not_depend_on_the_scale_of_the_bottleneck_vectors() -> None:
    """
    Verifies the L2 normalization before the prototypes: a bottleneck layer whose weights and bias are multiplied by
    3 gives the same scores.
    """
    head = build_prototype_head()
    tokens = torch.randn(size=(4, 16))
    scores = head(tokens=tokens)
    with torch.no_grad():
        head.bottleneck_layer.weight.mul_(3.0)
        head.bottleneck_layer.bias.mul_(3.0)

    assert torch.allclose(input=head(tokens=tokens), other=scores, atol=1e-5)


def test_prototype_layer_has_no_bias_and_keeps_its_starting_weights() -> None:
    """
    Verifies the prototype layer: no bias, starting weights drawn with the standard deviation of DINOv2, and left
    unchanged by the He initialization the trainer applies to a new model, which redraws the other linear layers.
    """
    head = build_prototype_head(number_prototypes=2000)
    prototype_weights = head.prototype_layer.weight.detach().clone()
    bottleneck_weights = head.bottleneck_layer.weight.detach().clone()
    initialize_weights(model=head, weight_initialization="he")

    assert head.prototype_layer.bias is None
    assert float(prototype_weights.std()) == pytest.approx(expected=PROTOTYPE_INITIALIZATION_STANDARD_DEVIATION,
                                                           rel=0.05)
    assert torch.equal(head.prototype_layer.weight, prototype_weights)
    assert not torch.equal(head.bottleneck_layer.weight, bottleneck_weights)


def test_head_takes_an_empty_batch_and_mixed_precision() -> None:
    """
    Verifies that a batch without token, the hidden tokens of a batch whose views are all unmasked, gives empty
    scores, and that the scores are finite under the bfloat16 autocast of mixed precision.
    """
    head = build_prototype_head()
    assert head(tokens=torch.zeros(size=(0, 16))).shape == (0, 12)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        scores = head(tokens=torch.randn(size=(3, 16)))
    assert scores.dtype == torch.bfloat16 and bool(torch.isfinite(input=scores).all())
