"""
Starting weights of the convolution and linear layers of a model trained from scratch, chosen once for the whole model
by 'Optimization.weight_initialization': "pytorch" keeps the default initialisation every layer drew when it was built,
"he" draws them again with the He initialisation (He et al., 2015), suited to ReLU activations. The base trainer
applies it right after building the model, before the components transferred from other runs replace their weights
and before a resumed run loads its checkpoint, so that only the parts trained from scratch keep it. The layers of the
ConvNeXt blocks of the backbone draw the truncated normal law of the official ConvNeXt code when built
(initialize_truncated_normal) and keep it with both choices.
"""

import torch

from torch import nn

# Starting weights a run can choose for its convolution and linear layers
WEIGHT_INITIALIZATIONS = ["pytorch", "he"]

# Attribute of a layer whose model sets its own starting weights (the last convolution of the keypoint heads, started
# at the prior probability, the convolution and linear layers of the ConvNeXt blocks), which the He initialisation
# leaves as they are
KEPT_INITIALIZATION_ATTRIBUTE = "keeps_its_initialization"

# Layers whose weights the He initialisation draws again
HE_INITIALIZED_LAYER_TYPES = (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d, nn.Linear)


def keep_initialization(layer: nn.Module) -> None:
    """
    Marks a layer whose starting weights its model sets on purpose, so that initialize_weights leaves them as they
    are, such as the last convolution of the keypoint heads, started at the prior probability of a keypoint.

    Args:
        layer (nn.Module): The layer keeping the starting weights its model gave it.
    """
    setattr(layer, KEPT_INITIALIZATION_ATTRIBUTE, True)


def initialize_truncated_normal(layer: nn.Module, standard_deviation: float) -> None:
    """
    Draws the weights of a convolution or linear layer of the ConvNeXt blocks of the backbone
    (models/components/convnext.py) from a normal law of the given standard deviation truncated to [-2, 2], and sets
    its bias to 0, as _init_weights of the official ConvNeXt code (trunc_normal_ with std 0.02), then marks the layer
    with keep_initialization, so that the He initialisation, calibrated for ReLU layers without layer scale, leaves it.

    Args:
        layer (nn.Module): The convolution or linear layer, just built.
        standard_deviation (float): The standard deviation of the normal law before truncation.
    """
    with torch.no_grad():
        nn.init.trunc_normal_(tensor=layer.weight, mean=0.0, std=standard_deviation, a=-2.0, b=2.0)
        if layer.bias is not None:
            nn.init.zeros_(tensor=layer.bias)
    keep_initialization(layer=layer)


def initialize_weights(model: nn.Module, weight_initialization: str) -> None:
    """
    Draws the starting weights of a newly built model with the initialisation of 'Optimization.weight_initialization',
    called once by the base trainer right after build_model, whatever the task. "pytorch" keeps the weights drawn when
    the layers were built. "he" draws the weights of every convolution and linear layer from a normal law of variance
    2 / (number of inputs of an output), the He initialisation for ReLU activations, and sets their biases to 0. The
    layers marked by keep_initialization (the ConvNeXt layers among them) and the projections of the attention layers,
    which set their own starting weights, keep them, and the normalization layers keep their scale of 1 and shift of
    0.

    Args:
        model (nn.Module): The model just built, before any transferred component or checkpoint is loaded.
        weight_initialization (str): The initialisation, one of WEIGHT_INITIALIZATIONS.
    """
    if weight_initialization not in WEIGHT_INITIALIZATIONS:
        raise ValueError(f"The weight initialization must be one of {WEIGHT_INITIALIZATIONS}, got "
                         f"{weight_initialization!r}.")
    if weight_initialization == "pytorch":
        return

    # Layers keeping their own starting weights: the marked layers and every layer of an attention module
    kept_layers = set()
    for module in model.modules():
        if getattr(module, KEPT_INITIALIZATION_ATTRIBUTE, False):
            kept_layers.add(module)
        if isinstance(module, nn.MultiheadAttention):
            kept_layers.update(module.modules())

    # Draw the weights of every other convolution and linear layer from the He normal law, with biases at 0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, HE_INITIALIZED_LAYER_TYPES) and module not in kept_layers:
                nn.init.kaiming_normal_(tensor=module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(tensor=module.bias)
