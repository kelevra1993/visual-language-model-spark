"""
Tests of the heads of the self-supervised task (vision_training/models/self_supervised/prototype_head.py). The
prototype head of the DINO method, built twice by the self-supervised model for its image tokens and its patch tokens:
the scores are the cosine similarities of the bottleneck vectors with the rows of the prototype layer times the scale
of every prototype, so they depend neither on the length of these vectors nor on the length of the rows, the prototype
layer has no bias and its scales start at 1 whatever the weight initialization of the trainer, and the head takes an
empty batch of tokens and the bfloat16 autocast of mixed precision. The projection head of the LeJEPA method, the
layers the prototype head starts with: its embeddings are the outputs of its last layer, neither normalized nor
scored, with a batch normalization of its hidden layers when asked to, and the tensors of the prototype head keep the
names saved by the runs trained before the two heads were split.
"""

import pytest
import torch

from torch.nn import functional as torch_functional

from vision_training.models.components.convolution_block import BATCH_NORMALIZATION_MOMENTUM
from vision_training.models.components.weight_initialization import initialize_weights
from vision_training.models.self_supervised.prototype_head import (PROTOTYPE_STARTING_SCALE, ProjectionHead,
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
    normalization, then the product with every row of the prototype layer divided by its norm and multiplied by its
    scale, so that a score is a cosine similarity, between -1 and 1, while the scales are at their starting value.

    Args:
        fully_connected_normalization (str): The normalization of the hidden layer.
    """
    head = build_prototype_head(fully_connected_normalization=fully_connected_normalization)
    tokens = torch.randn(size=(5, 16))
    with torch.no_grad():
        head.prototype_scale.copy_(torch.linspace(start=0.5, end=2.0, steps=12).reshape(12, 1))

    bottleneck_vectors = head.bottleneck_layer(head.fully_connected_block(tokens))
    unit_prototypes = torch_functional.normalize(input=head.prototype_layer.weight, dim=1)
    cosine_similarities = torch_functional.normalize(input=bottleneck_vectors, dim=1) @ unit_prototypes.T
    scores = head(tokens=tokens)

    assert scores.shape == (5, 12)
    assert torch.allclose(input=scores, other=cosine_similarities * head.prototype_scale.T, atol=1e-6)
    assert torch.allclose(input=head.compute_prototypes(), other=head.prototype_scale * unit_prototypes, atol=1e-6)
    assert bool((cosine_similarities.abs() <= 1.0 + 1e-6).all())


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


def test_scores_follow_the_scales_and_not_the_length_of_the_prototype_rows() -> None:
    """
    Verifies the weight normalization of the prototype layer: rows multiplied by 5 give the same scores, scales
    multiplied by 2 give scores twice as large, and both kinds of parameters receive a gradient from the scores.
    """
    head = build_prototype_head()
    tokens = torch.randn(size=(4, 16))
    scores = head(tokens=tokens).detach()
    with torch.no_grad():
        head.prototype_layer.weight.mul_(5.0)
    assert torch.allclose(input=head(tokens=tokens), other=scores, atol=1e-6)

    with torch.no_grad():
        head.prototype_scale.mul_(2.0)
    assert torch.allclose(input=head(tokens=tokens), other=2.0 * scores, atol=1e-6)

    head(tokens=tokens).square().sum().backward()
    assert all(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0
               for parameter in head.list_prototype_parameters())


def test_prototypes_have_no_bias_and_start_at_unit_scale_whatever_the_initialization() -> None:
    """
    Verifies the prototypes of a new head: a layer without bias and one scale per prototype at
    PROTOTYPE_STARTING_SCALE, listed together for the trainer, and scores staying cosine similarities after the He
    initialization the trainer applies to a new model, which redraws the rows of the layer but leaves the scales.
    """
    head = build_prototype_head(number_prototypes=40)
    tokens = torch.randn(size=(6, 16))

    assert head.prototype_layer.bias is None
    assert head.prototype_scale.shape == (40, 1)
    assert bool((head.prototype_scale == PROTOTYPE_STARTING_SCALE).all())
    prototype_parameters = head.list_prototype_parameters()
    assert len(prototype_parameters) == 2
    assert prototype_parameters[0] is head.prototype_layer.weight and prototype_parameters[1] is head.prototype_scale

    initialize_weights(model=head, weight_initialization="he")
    assert bool((head.prototype_scale == PROTOTYPE_STARTING_SCALE).all())
    assert torch.allclose(input=head.compute_prototypes().norm(dim=1), other=torch.ones(size=(40,)), atol=1e-6)
    scores = head(tokens=tokens)
    assert bool((scores.abs() <= 1.0 + 1e-6).all()) and float(scores.detach().std()) > 0.1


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


@pytest.mark.parametrize("fully_connected_normalization", ["none", "layer", "batch"])
def test_projection_head_gives_the_outputs_of_its_last_layer(fully_connected_normalization: str) -> None:
    """
    Verifies the embeddings of the projection head of LeJEPA against its layers run by hand: the hidden layer with
    its normalization, then the last layer, whose outputs are returned as they are, without the L2 normalization of
    the prototype head, so that the SIGReg loss sees their lengths. The head holds no prototype.

    Args:
        fully_connected_normalization (str): The normalization of the hidden layer.
    """
    torch.manual_seed(seed=0)
    head = ProjectionHead(input_features=16, fully_connected=[24, 8],
                          fully_connected_normalization=fully_connected_normalization,
                          batch_normalization_momentum=BATCH_NORMALIZATION_MOMENTUM, device=DEVICE,
                          dtype=torch.float32).eval()
    tokens = torch.randn(size=(5, 16))
    embeddings = head(tokens=tokens)

    assert head.input_features == 16 and head.bottleneck_size == 8 and embeddings.shape == (5, 8)
    assert torch.equal(embeddings, head.bottleneck_layer(head.fully_connected_block(tokens)))
    assert not torch.allclose(input=embeddings.norm(dim=1), other=torch.ones(size=(5,)), atol=1e-3)
    assert not hasattr(head, "prototype_layer")
    normalization_layers = ["batch" if isinstance(module, torch.nn.BatchNorm1d) else "layer"
                            for module in head.modules()
                            if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.LayerNorm))]
    assert normalization_layers == ([] if fully_connected_normalization == "none"
                                    else [fully_connected_normalization])


def test_prototype_head_keeps_the_tensor_names_of_saved_runs() -> None:
    """
    Verifies that the prototype head, now built on the projection head, names its tensors as the DINO runs saved
    before did, so that their checkpoints load: the hidden layer, the bottleneck layer, the prototype layer without
    bias and the scales of the prototypes.
    """
    head = build_prototype_head()

    assert isinstance(head, ProjectionHead)
    assert list(head.state_dict()) == ["prototype_scale", "fully_connected_block.0.weight",
                                       "fully_connected_block.0.bias", "bottleneck_layer.weight",
                                       "bottleneck_layer.bias", "prototype_layer.weight"]
