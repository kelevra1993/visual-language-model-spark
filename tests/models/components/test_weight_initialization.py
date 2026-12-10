"""
Tests of the starting weights chosen by 'Optimization.weight_initialization' (initialize_weights of
vision_training/models/components/weight_initialization.py), applied by the base trainer to every newly built model:
the PyTorch default left as it is, the He initialisation of the convolution and linear layers, and the layers keeping
their own starting weights (the marked last convolutions of the keypoint heads, the attention projections).
"""

import math
import pytest
import torch

from torch import nn

from vision_training.models.components.weight_initialization import initialize_weights, keep_initialization


def build_small_network() -> nn.Sequential:
    """
    Builds a network holding every layer type the He initialisation draws again, wide enough for the standard
    deviation of their weights to be measured within a few percent, an attention module and a batch normalization.

    Returns:
        nn.Sequential: The network, with the PyTorch default starting weights.
    """
    torch.manual_seed(seed=0)
    return nn.Sequential(nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3),
                         nn.BatchNorm2d(num_features=128),
                         nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=2, stride=2),
                         nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3),
                         nn.Linear(in_features=512, out_features=256),
                         nn.MultiheadAttention(embed_dim=64, num_heads=4))


def test_pytorch_initialization_keeps_the_weights_drawn_at_build_time() -> None:
    """
    Verifies that "pytorch" leaves every parameter of the model exactly as the layers drew it when they were built.
    """
    network = build_small_network()
    original_state = {name: value.clone() for name, value in network.state_dict().items()}
    initialize_weights(model=network, weight_initialization="pytorch")
    for name, value in network.state_dict().items():
        assert torch.equal(value, original_state[name]), name


def test_he_initialization_draws_the_convolution_and_linear_layers_again() -> None:
    """
    Verifies that "he" gives every convolution and linear layer weights of standard deviation sqrt(2 / fan_in) around
    a mean of 0, the He normal law for ReLU, where the PyTorch default is sqrt(3) times smaller, and biases of 0, while
    the batch normalization and the attention module keep their parameters.
    """
    network = build_small_network()
    attention_state = {name: value.clone() for name, value in network[5].state_dict().items()}
    initialize_weights(model=network, weight_initialization="he")

    # He standard deviation and zero biases on every drawn layer, the fan in read as PyTorch computes it
    for layer in [network[0], network[2], network[3], network[4]]:
        fan_in = layer.weight[0].numel() if not isinstance(layer, nn.ConvTranspose2d) else \
            layer.weight.shape[1] * layer.weight[0, 0].numel()
        expected_deviation = math.sqrt(2.0 / fan_in)
        assert layer.weight.std().item() == pytest.approx(expected=expected_deviation, rel=0.05)
        assert abs(layer.weight.mean().item()) < 0.05 * expected_deviation
        assert torch.count_nonzero(input=layer.bias).item() == 0

    # Normalization scale of 1 and shift of 0, and the attention module as it was built
    assert torch.equal(network[1].weight, torch.ones(128)) and torch.equal(network[1].bias, torch.zeros(128))
    for name, value in network[5].state_dict().items():
        assert torch.equal(value, attention_state[name]), name


def test_he_initialization_leaves_the_marked_layers() -> None:
    """
    Verifies that a layer marked by keep_initialization, such as the last convolution of a keypoint head started at
    the prior probability, keeps the weights its model gave it, while an unmarked layer of the same model is drawn
    again.
    """
    network = nn.Sequential(nn.Conv2d(in_channels=8, out_channels=8, kernel_size=3),
                            nn.Conv2d(in_channels=8, out_channels=4, kernel_size=1))
    nn.init.constant_(tensor=network[1].weight, val=0.001)
    nn.init.constant_(tensor=network[1].bias, val=-4.6)
    keep_initialization(layer=network[1])
    unmarked_weights = network[0].weight.clone()
    initialize_weights(model=network, weight_initialization="he")
    assert torch.all(network[1].weight == 0.001) and torch.all(network[1].bias == -4.6)
    assert not torch.equal(network[0].weight, unmarked_weights)


def test_unknown_weight_initialization_is_refused() -> None:
    """
    Verifies that an initialisation other than "pytorch" and "he" is refused with the accepted names.
    """
    with pytest.raises(expected_exception=ValueError, match=r"must be one of \['pytorch', 'he'\], got 'xavier'"):
        initialize_weights(model=build_small_network(), weight_initialization="xavier")
