"""
ConvNeXt blocks of the Backbone (Liu et al., "A ConvNet for the 2020s", CVPR 2022, https://arxiv.org/abs/2201.03545),
switched on by 'Backbone.modules.convnext' from block CONVNEXT_STARTING_BLOCK of models/backbones/backbone.py: DropPath,
the stochastic depth of the residual branches ('Backbone.modules.drop_path_rate'), ConvNeXtLayer, the Block of the
official models/convnext.py (7x7 depthwise convolution, layer normalization, 4x inverted bottleneck with GELU, layer
scale, residual addition), and ConvNeXtBlock, the layers of one resolution. A ConvNeXtBlock keeps the interface of the
ConvolutionBlock read by the Backbone (compute_layers then apply_pooling and its 2x2 max pooling, the module names of
the summary, the receptive field layers), so that the detection levels, the skip outputs of the mask heads, the
pre-pooling outputs of the segmentation decoder and the block-by-block transfer between runs work unchanged.
"""

import torch

from torch import nn
from typing import Any, Dict, List, Optional

from vision_training.core.contracts import SequenceGrouping
from vision_training.models.components.convolution_block import ChannelLayerNormalizer
from vision_training.models.components.weight_initialization import initialize_truncated_normal

# Side of the depthwise convolution of every ConvNeXt layer, with the padding keeping the feature map size
CONVNEXT_KERNEL_SIZE = 7
CONVNEXT_PADDING = 3

# Width of the hidden layer of the inverted bottleneck, as a multiple of the channels of the block
CONVNEXT_EXPANSION_RATIO = 4

# Starting value of every channel of the layer scale, which multiplies the residual branch so that a layer starts close
# to the identity (section 3.2 of the paper)
LAYER_SCALE_INITIAL_VALUE = 1e-6

# Value added to the variance by the layer normalizations of the ConvNeXt blocks, that of the official code
CONVNEXT_NORMALIZATION_EPSILON = 1e-6

# Standard deviation of the truncated normal law the convolution and linear layers start from (_init_weights of the
# official code; the 0.2 printed in table 5 of the paper is a typo)
CONVNEXT_INITIALIZATION_STANDARD_DEVIATION = 0.02


class DropPath(nn.Module):
    """
    Stochastic depth of the ConvNeXt layers (Huang et al., 2016): in training, the residual branch of every sample is
    dropped with the given probability and the kept ones are divided by the keep probability, so that the expected
    output is unchanged; in evaluation mode, and with a probability of 0, it is the identity, so that the exported
    models trace no random operation. Equivalent to the DropPath of timm used by the official ConvNeXt code.
    """

    def __init__(self, drop_probability: float) -> None:
        """
        Stores the probability of dropping the residual branch of a sample.

        Args:
            drop_probability (float): The drop probability, within [0, 1).

        Raises:
            ValueError: If the probability is outside [0, 1).
        """
        super(DropPath, self).__init__()
        if not 0.0 <= drop_probability < 1.0:
            raise ValueError(f"Expected a drop path probability within [0, 1), got {drop_probability!r}.")
        self.drop_probability = drop_probability

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Drops the residual branch of random samples of the batch in training.

        Args:
            input_tensor (torch.Tensor): The residual branch, [Batch, ...].

        Returns:
            torch.Tensor: The branch with the dropped samples at 0 and the kept ones divided by the keep probability,
                or the input itself in evaluation mode or without drop.
        """
        if not self.training or self.drop_probability == 0.0:
            return input_tensor

        # One Bernoulli draw per sample, broadcast over its other dimensions
        keep_probability = 1.0 - self.drop_probability
        mask_shape = (input_tensor.shape[0],) + (1,) * (input_tensor.ndim - 1)
        keep_mask = input_tensor.new_empty(size=mask_shape).bernoulli_(p=keep_probability)
        return input_tensor * keep_mask / keep_probability

    def extra_repr(self) -> str:
        """
        Gives the drop probability in the printed model.

        Returns:
            str: The description of the module settings.
        """
        return f"drop_probability={self.drop_probability}"


class ConvNeXtLayer(nn.Module):
    """
    One ConvNeXt layer, the Block of the official models/convnext.py: a 7x7 depthwise convolution mixes the positions of
    every channel, a layer normalization over the channels, then two linear layers on the channels of every position
    (an inverted bottleneck of CONVNEXT_EXPANSION_RATIO times the channels with a GELU between them), the layer scale
    multiplying every channel of the branch, and the stochastic depth, the branch being added to the input. The linear
    layers run on the channels-last map, as in the official code, the map being permuted once before the normalization
    and once after the layer scale.
    """

    def __init__(self, channels: int, drop_path_rate: float, device: torch.device, dtype: torch.dtype) -> None:
        """
        Builds the layer, its convolution and linear layers drawn from the truncated normal law of the official code
        and its layer scale at LAYER_SCALE_INITIAL_VALUE.

        Args:
            channels (int): The channels of the input and output feature maps.
            drop_path_rate (float): The probability of dropping the residual branch of a sample in training.
            device (torch.device): The device of the parameters.
            dtype (torch.dtype): The precision of the parameters.
        """
        super(ConvNeXtLayer, self).__init__()

        # Spatial mixing of every channel on its own, then the normalization of the channels of every position
        self.depthwise_convolution = nn.Conv2d(in_channels=channels, out_channels=channels,
                                               kernel_size=CONVNEXT_KERNEL_SIZE, padding=CONVNEXT_PADDING,
                                               groups=channels, device=device, dtype=dtype)
        self.normalization = nn.LayerNorm(normalized_shape=channels, eps=CONVNEXT_NORMALIZATION_EPSILON, device=device,
                                          dtype=dtype)

        # Inverted bottleneck mixing the channels of every position
        self.pointwise_expansion = nn.Linear(in_features=channels, out_features=CONVNEXT_EXPANSION_RATIO * channels,
                                             device=device, dtype=dtype)
        self.activation = nn.GELU()
        self.pointwise_reduction = nn.Linear(in_features=CONVNEXT_EXPANSION_RATIO * channels, out_features=channels,
                                             device=device, dtype=dtype)

        # Starting weights of the official code, kept by the He initialisation
        for layer in [self.depthwise_convolution, self.pointwise_expansion, self.pointwise_reduction]:
            initialize_truncated_normal(layer=layer, standard_deviation=CONVNEXT_INITIALIZATION_STANDARD_DEVIATION)

        # Scale of every channel of the residual branch, a 1-D parameter that the weight decay leaves out, then the
        # stochastic depth of the branch
        self.layer_scale = nn.Parameter(torch.full(size=(channels,), fill_value=LAYER_SCALE_INITIAL_VALUE,
                                                   device=device, dtype=dtype))
        self.drop_path = DropPath(drop_probability=drop_path_rate)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Adds the residual branch of the layer to its input.

        Args:
            input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] feature map.

        Returns:
            torch.Tensor: The feature map of the same shape.
        """
        # Depthwise convolution, then the channels-last map for the normalization and the linear layers
        branch_tensor = self.depthwise_convolution(input_tensor).permute(0, 2, 3, 1)
        branch_tensor = self.normalization(branch_tensor)
        branch_tensor = self.pointwise_reduction(self.activation(self.pointwise_expansion(branch_tensor)))

        # Layer scale on the channels, back to channels-first, then the residual addition
        branch_tensor = (self.layer_scale * branch_tensor).permute(0, 3, 1, 2)
        return input_tensor + self.drop_path(input_tensor=branch_tensor)


class ConvNeXtBlock(nn.Module):
    """
    Backbone block of ConvNeXt layers at one resolution, used by the Backbone from block CONVNEXT_STARTING_BLOCK when
    'Backbone.modules.convnext' is on. A block changing the channel count starts with a layer normalization and a 1x1
    convolution, as the downsampling layers between the stages of the official code without their stride, the
    resolution being halved by the max pooling ending every block. Its ConvNeXt layers follow, then a layer
    normalization of the block output, read by the next block and by the heads, as the normalizations of the
    official detection and segmentation backbones, then the 2x2 max pooling, absent from the last block without
    'last_max_pooling'. Its layer normalizations do not depend on the batch, so that the 'feature_map_normalization' of
    the backbone and the sequence grouping of the sequence tasks only act on the blocks before it.
    """

    def __init__(self, input_channels: int, output_channels: int, number_layers: int, drop_path_rates: List[float],
                 add_pooling: bool, device: torch.device, dtype: torch.dtype) -> None:
        """
        Builds the channel projection when the channel count changes, the ConvNeXt layers, the output normalization and
        the pooling.

        Args:
            input_channels (int): The channels of the input feature map.
            output_channels (int): The channels of every ConvNeXt layer and of the output.
            number_layers (int): The number of ConvNeXt layers.
            drop_path_rates (List[float]): The stochastic depth of every layer, in order, ramped linearly over the
                ConvNeXt layers of the whole backbone.
            add_pooling (bool): Whether a 2x2 max pooling ends the block.
            device (torch.device): The device of the parameters.
            dtype (torch.dtype): The precision of the parameters.

        Raises:
            ValueError: If the number of drop path rates is not the number of layers.
        """
        super(ConvNeXtBlock, self).__init__()
        if len(drop_path_rates) != number_layers:
            raise ValueError(f"Expected one drop path rate per ConvNeXt layer ({number_layers}), got "
                             f"{len(drop_path_rates)}.")
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.number_layers = number_layers
        self.add_pooling = add_pooling
        self.drop_path_rates = list(drop_path_rates)

        # Layer normalization and 1x1 convolution bringing the input to the channels of the block
        self.entry_normalization = None
        self.entry_projection = None
        if input_channels != output_channels:
            self.entry_normalization = ChannelLayerNormalizer(channels=input_channels, device=device, dtype=dtype,
                                                              epsilon=CONVNEXT_NORMALIZATION_EPSILON)
            self.entry_projection = nn.Conv2d(in_channels=input_channels, out_channels=output_channels, kernel_size=1,
                                              device=device, dtype=dtype)
            initialize_truncated_normal(layer=self.entry_projection,
                                        standard_deviation=CONVNEXT_INITIALIZATION_STANDARD_DEVIATION)

        # ConvNeXt layers, then the normalization of the block output
        self.layers = nn.ModuleList(modules=[ConvNeXtLayer(channels=output_channels, drop_path_rate=drop_path_rate,
                                                           device=device, dtype=dtype)
                                             for drop_path_rate in drop_path_rates])
        self.output_normalization = ChannelLayerNormalizer(channels=output_channels, device=device, dtype=dtype,
                                                           epsilon=CONVNEXT_NORMALIZATION_EPSILON)

        # Max pooling halving the resolution at the end of the block
        self.pooling = nn.MaxPool2d(kernel_size=2, stride=2) if add_pooling else None

    def forward(self, input_tensor: torch.Tensor, sequence_grouping: Optional[SequenceGrouping] = None) -> torch.Tensor:
        """
        Runs the layers of the block then its pooling (see compute_layers and apply_pooling).

        Args:
            input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] input feature map.
            sequence_grouping (Optional[SequenceGrouping]): The sequences of the frames of the batch, unused by the
                layer normalizations of the block.

        Returns:
            torch.Tensor: The pooled [Batch, Out_Channels, Out_Height, Out_Width] output.
        """
        return self.apply_pooling(input_tensor=self.compute_layers(input_tensor=input_tensor,
                                                                   sequence_grouping=sequence_grouping))

    def compute_layers(self, input_tensor: torch.Tensor,
                       sequence_grouping: Optional[SequenceGrouping] = None) -> torch.Tensor:
        """
        Runs the channel projection, the ConvNeXt layers and the output normalization, the output before the pooling
        being the skip connection of the segmentation decoder and the skip output of the mask heads.

        Args:
            input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] input feature map.
            sequence_grouping (Optional[SequenceGrouping]): The sequences of the frames of the batch, unused by the
                layer normalizations of the block, taken for the interface of the ConvolutionBlock.

        Returns:
            torch.Tensor: The [Batch, Out_Channels, Height, Width] output before the pooling.
        """
        current_tensor = input_tensor
        if self.entry_projection is not None:
            current_tensor = self.entry_projection(self.entry_normalization(input_tensor=current_tensor))
        for layer in self.layers:
            current_tensor = layer(input_tensor=current_tensor)
        return self.output_normalization(input_tensor=current_tensor)

    def apply_pooling(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Applies the 2x2 max pooling of the block, or returns the map unchanged without pooling.

        Args:
            input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] output of compute_layers, or any map of
                the same size (the one-channel map of Backbone.compute_skip_output_information).

        Returns:
            torch.Tensor: The pooled feature map, or the input feature map without pooling.
        """
        if self.pooling is None:
            return input_tensor
        return self.pooling(input_tensor)

    def count_residual_additions(self) -> int:
        """
        Counts the residual additions of the block, one per ConvNeXt layer, as ConvolutionBlock.count_residual_additions
        does for the residual shortcuts.

        Returns:
            int: The number of ConvNeXt layers.
        """
        return self.number_layers

    def get_active_module_names(self) -> List[str]:
        """
        Lists the modules of the block for the summary of the Backbone: ConvNeXt, the channel projection when the
        block changes the channel count, and the stochastic depth when a layer drops its branch.

        Returns:
            List[str]: The names of the modules of the block.
        """
        module_names = ["ConvNeXt"]
        if self.entry_projection is not None:
            module_names.append("Channel Projection")
        if any(drop_path_rate > 0.0 for drop_path_rate in self.drop_path_rates):
            module_names.append("Stochastic Depth")
        return module_names

    def get_receptive_field_layers(self) -> List[Dict[str, Any]]:
        """
        Lists the spatial operations of the block for the receptive field of the Backbone: the 1x1 channel projection,
        the 7x7 depthwise convolution of every ConvNeXt layer (its linear layers act on single positions), and the max
        pooling.

        Returns:
            List[Dict[str, Any]]: One dictionary per spatial operation with keys 'name', 'kernel_size', 'stride' and
                'padding'.
        """
        receptive_field_layers = []
        if self.entry_projection is not None:
            receptive_field_layers.append({"name": "Projection", "kernel_size": 1, "stride": 1, "padding": 0})
        for layer_index in range(self.number_layers):
            receptive_field_layers.append({"name": f"ConvNeXt {layer_index + 1}", "kernel_size": CONVNEXT_KERNEL_SIZE,
                                           "stride": 1, "padding": CONVNEXT_PADDING})
        if self.add_pooling:
            receptive_field_layers.append({"name": "Max Pooling", "kernel_size": 2, "stride": 2, "padding": 0})
        return receptive_field_layers
