"""
Heads of the self-supervised task and their summary panel. ProjectionHead holds the fully connected layers mapping a
token of the backbone to a smaller vector: it is the head of the LeJEPA method, whose losses read its outputs, the
embeddings, as they are. PrototypeHead adds, for the DINO method, the L2 normalization of that vector and its scores
over a set of learned prototypes, which the losses compare between the student and the teacher
(vision_training/losses/self_supervised_losses.py); the self-supervised model builds two of them, one for the image
tokens (DINO loss) and one for the patch tokens (iBOT loss). The heads only serve the self-supervised training: the
backbone, not the heads, initialises the other tasks.
"""

import torch

from torch import nn
from torch.nn import functional as torch_functional
from typing import Any, Dict, List

from vision_training.models.components.fully_connected_block import build_fully_connected_block
from vision_training.utilities.console_tables import format_grouped_number, print_settings_panel

# Starting scale of every prototype, the gain of the weight normalization of the prototype layer, as the head of DINOv2
PROTOTYPE_STARTING_SCALE = 1.0


def print_heads_summary(head_configuration: Dict[str, Any], input_features: int) -> None:
    """
    Prints the settings of the heads of the method of a run in the architecture summary of the self-supervised model
    at the start of a run, as a table of one row: pooling giving the representation, size of the representation, layers
    with the bottleneck last, normalization of the hidden layers, then, for the DINO and iBOT heads, which have the same
    layers, the prototypes, or, for the head of LeJEPA, the weight of its SIGReg loss, and the local views compared
    with the global ones.

    Args:
        head_configuration (Dict[str, Any]): The 'ProjectionHead' section.
        input_features (int): The size of the pooled representation given to the head of the image tokens.
    """
    method = head_configuration["method"]
    method_configuration = head_configuration[method]
    settings = {"Global Pooling": head_configuration["global_pooling"],
                "Representation Size": format_grouped_number(value=input_features),
                "Layers": str(head_configuration["fully_connected"]),
                "Normalization": head_configuration["fully_connected_normalization"]}

    # Settings of the method: the prototypes of DINO, or the embedding size and the SIGReg weight of LeJEPA
    if method == "dino":
        title = "DINO And iBOT Heads"
        settings.update({"Bottleneck Size": str(head_configuration["fully_connected"][-1]),
                         "Prototypes": format_grouped_number(value=method_configuration["number_prototypes"])})
    else:
        title = "LeJEPA Head"
        settings.update({"Embedding Size": str(head_configuration["fully_connected"][-1]),
                         "SIGReg Weight": f"{method_configuration['regularization_weight']:g}"})
    settings["Local Views"] = (f"{method_configuration['number_local_views']} of "
                               f"{method_configuration['local_view_size']} pixels")
    print_settings_panel(title=title, border_style="green", settings=settings)


class ProjectionHead(nn.Module):
    """
    Projection head of the self-supervised model: hidden fully connected layers, each one linear, optionally
    normalized, then ReLU, and a last linear layer giving the bottleneck vector, without normalization nor activation.
    The LeJEPA method uses it as it is, on the image token of every view: its outputs are the embeddings its
    prediction and SIGReg losses compare, and its hidden layers are batch normalized as in the official code. The DINO
    method adds prototypes on top of it (PrototypeHead).
    """

    def __init__(self, input_features: int, fully_connected: List[int], fully_connected_normalization: str,
                 batch_normalization_momentum: float, device: torch.device, dtype: torch.dtype) -> None:
        """
        Builds the hidden layers and the bottleneck layer.

        Args:
            input_features (int): The size of the tokens given to the head.
            fully_connected (List[int]): The units of every layer, the last one being the size of the bottleneck
                vector, e.g. [2048, 2048, 128].
            fully_connected_normalization (str): The normalization of the outputs of every hidden layer before its
                ReLU: "batch", "layer" or "none".
            batch_normalization_momentum (float): The momentum of the running statistics of the batch normalization
                layers (PyTorch convention), unused by the other normalizations.
            device (torch.device): The device of the parameters.
            dtype (torch.dtype): The precision of the parameters.
        """
        super(ProjectionHead, self).__init__()
        self.input_features = input_features
        self.bottleneck_size = fully_connected[-1]
        hidden_layers = fully_connected[:-1]

        # Hidden layers without dropout, then the linear layer giving the bottleneck vector
        self.fully_connected_block = build_fully_connected_block(
            input_dimension=input_features, dimensions=hidden_layers, dropout_rate=0.0, add_dropout_layers=False,
            normalization=fully_connected_normalization, batch_normalization_momentum=batch_normalization_momentum,
            device=device, dtype=dtype)
        self.bottleneck_layer = nn.Linear(in_features=hidden_layers[-1] if hidden_layers else input_features,
                                          out_features=self.bottleneck_size, device=device, dtype=dtype)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Maps the tokens to their bottleneck vectors, the embeddings of the LeJEPA method.

        Args:
            tokens (torch.Tensor): The [N, input_features] image tokens or patch tokens.

        Returns:
            torch.Tensor: The [N, bottleneck_size] bottleneck vectors.
        """
        return self.bottleneck_layer(input=self.fully_connected_block(input=tokens))


class PrototypeHead(ProjectionHead):
    """
    Prototype head of the DINO method of the self-supervised model: the layers of ProjectionHead, whose hidden layers
    are layer normalized or not, the L2 normalization of the bottleneck vector, and a weight-normalized linear layer
    without bias whose rows are the prototypes: every row is divided by its norm and multiplied by a learned scale
    starting at PROTOTYPE_STARTING_SCALE. The score of a prototype is then the cosine similarity of the bottleneck
    vector with the prototype times the scale of the prototype, as in the head of DINOv2, whose hidden layers use a
    GELU instead of the ReLU of the fully connected layers of this repository. With scores between -1 and 1 from the
    first iteration, the targets of the teacher differ between images at once; the layer without weight normalization
    of DINOv3 starts from scores near 0 and targets near uniform.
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
                ReLU: "layer" or "none" in the runs of the DINO method, whose checks refuse "batch".
            batch_normalization_momentum (float): The momentum of the running statistics of the batch normalization
                layers (PyTorch convention), unused by the other normalizations.
            number_prototypes (int): The number of prototypes, the size of the scores.
            device (torch.device): The device of the parameters.
            dtype (torch.dtype): The precision of the parameters.
        """
        super(PrototypeHead, self).__init__(input_features=input_features, fully_connected=fully_connected,
                                            fully_connected_normalization=fully_connected_normalization,
                                            batch_normalization_momentum=batch_normalization_momentum, device=device,
                                            dtype=dtype)
        self.number_prototypes = number_prototypes

        # Prototypes without bias: the direction of each one is a row of the layer, its length the learned scale
        self.prototype_layer = nn.Linear(in_features=self.bottleneck_size, out_features=number_prototypes, bias=False,
                                         device=device, dtype=dtype)
        self.prototype_scale = nn.Parameter(data=torch.full(size=(number_prototypes, 1),
                                                            fill_value=PROTOTYPE_STARTING_SCALE, device=device,
                                                            dtype=dtype))

    def compute_prototypes(self) -> torch.Tensor:
        """
        Gives the prototypes the bottleneck vectors are compared with: the rows of the prototype layer, each divided
        by its norm and multiplied by its scale (weight normalization).

        Returns:
            torch.Tensor: The [number_prototypes, bottleneck_size] prototypes.
        """
        return self.prototype_scale * torch_functional.normalize(input=self.prototype_layer.weight, p=2.0, dim=1)

    def list_prototype_parameters(self) -> List[nn.Parameter]:
        """
        Lists the parameters of the prototypes, which the trainer leaves at their starting values during the first
        iterations of a run ('ProjectionHead.dino.prototype_freeze_iterations').

        Returns:
            List[nn.Parameter]: The weights of the prototype layer and the scales of the prototypes.
        """
        return [self.prototype_layer.weight, self.prototype_scale]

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
        bottleneck_vectors = super().forward(tokens=tokens)
        normalization_dtype = torch.promote_types(bottleneck_vectors.dtype, torch.float32)
        normalized_vectors = torch_functional.normalize(input=bottleneck_vectors.to(dtype=normalization_dtype),
                                                        p=2.0, dim=-1)
        return torch_functional.linear(input=normalized_vectors.to(dtype=bottleneck_vectors.dtype),
                                       weight=self.compute_prototypes())
