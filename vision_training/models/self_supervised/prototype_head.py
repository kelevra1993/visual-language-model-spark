"""
Prototype head of the DINO method of the self-supervised task: the fully connected layers mapping a token of the
backbone (the image token, or a patch token) to its scores over a set of learned prototypes, which the losses of the
method compare between the student and the teacher (vision_training/losses/self_supervised_losses.py). The
self-supervised model builds two of them, one for the image tokens (DINO loss) and one for the patch tokens (iBOT
loss). Like the projection head of the other methods, the heads only serve the self-supervised training: the backbone,
not the heads, initialises the other tasks.
"""

import torch

from torch import nn
from torch.nn import functional as torch_functional
from typing import List

from vision_training.models.components.fully_connected_block import build_fully_connected_block
from vision_training.models.components.weight_initialization import initialize_truncated_normal

# Standard deviation of the truncated normal law of the starting weights of the prototype layer, as the head of DINOv2
PROTOTYPE_INITIALIZATION_STANDARD_DEVIATION = 0.02


class PrototypeHead(nn.Module):
    """
    Prototype head of the DINO method: hidden fully connected layers, each one linear, optionally batch or layer
    normalized, then ReLU, a linear layer giving the bottleneck vector, its L2 normalization, and a linear layer
    without bias whose rows are the prototypes. The score of a prototype is then the cosine similarity of the
    bottleneck vector with the prototype times the norm of the prototype, as in the head of DINOv2, whose hidden
    layers use a GELU instead of the ReLU of the fully connected layers of this repository.
    """

    def __init__(self, input_features: int, fully_connected: List[int], fully_connected_normalization: str,
                 batch_normalization_momentum: float, number_prototypes: int, device: torch.device,
                 dtype: torch.dtype) -> None:
        """
        Builds the hidden layers, the bottleneck layer and the prototype layer.

        Args:
            input_features (int): The size of the tokens given to the head.
            fully_connected (List[int]): The units of every layer before the prototypes, the last one being the size
                of the bottleneck vector, e.g. [2048, 2048, 256].
            fully_connected_normalization (str): The normalization of the outputs of every hidden layer before its
                ReLU: "batch", "layer" or "none".
            batch_normalization_momentum (float): The momentum of the running statistics of the batch normalization
                layers (PyTorch convention), unused by the other normalizations.
            number_prototypes (int): The number of prototypes, the size of the scores.
            device (torch.device): The device of the parameters.
            dtype (torch.dtype): The precision of the parameters.
        """
        super(PrototypeHead, self).__init__()
        self.input_features = input_features
        self.bottleneck_size = fully_connected[-1]
        self.number_prototypes = number_prototypes
        hidden_layers = fully_connected[:-1]

        # Hidden layers without dropout, then the linear layer giving the bottleneck vector
        self.fully_connected_block = build_fully_connected_block(
            input_dimension=input_features, dimensions=hidden_layers, dropout_rate=0.0, add_dropout_layers=False,
            normalization=fully_connected_normalization, batch_normalization_momentum=batch_normalization_momentum,
            device=device, dtype=dtype)
        self.bottleneck_layer = nn.Linear(in_features=hidden_layers[-1] if hidden_layers else input_features,
                                          out_features=self.bottleneck_size, device=device, dtype=dtype)

        # Prototypes, one row each, without bias, kept at their starting weights by the weight initialization
        self.prototype_layer = nn.Linear(in_features=self.bottleneck_size, out_features=number_prototypes, bias=False,
                                         device=device, dtype=dtype)
        initialize_truncated_normal(layer=self.prototype_layer,
                                    standard_deviation=PROTOTYPE_INITIALIZATION_STANDARD_DEVIATION)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Scores the tokens against the prototypes.

        Args:
            tokens (torch.Tensor): The [N, input_features] image tokens or patch tokens.

        Returns:
            torch.Tensor: The [N, number_prototypes] prototype scores.
        """
        # Bottleneck vectors, L2 normalized in float32 at least so that the norm keeps its precision under the
        # bfloat16 autocast of mixed precision
        bottleneck_vectors = self.bottleneck_layer(input=self.fully_connected_block(input=tokens))
        normalization_dtype = torch.promote_types(bottleneck_vectors.dtype, torch.float32)
        normalized_vectors = torch_functional.normalize(input=bottleneck_vectors.to(dtype=normalization_dtype),
                                                        p=2.0, dim=-1)
        return self.prototype_layer(input=normalized_vectors.to(dtype=bottleneck_vectors.dtype))
