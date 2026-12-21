"""
Attention blocks of the Backbone, the hybrid design of section 5 of documentation/improving_grade.md, switched on by
'Backbone.modules.attention_starting_block' of models/backbones/backbone.py: the blocks before it stay
ConvolutionBlocks, whose feature map is the patch embedding of the hybrid ViT (Dosovitskiy et al., 2020, section 3.1,
1x1 patches), and the blocks from it are AttentionBlocks. PositionConvolution is the position encoding generator of
CPVT (Chu et al., 2021, PosCNN of the official Twins code), AttentionLayer the pre-normalization encoder layer of ViT
(multi-head self-attention then an MLP of 4 times the channels with GELU), and AttentionBlock the layers of one
resolution. An AttentionBlock keeps the interface of the ConvolutionBlock read by the Backbone (compute_layers then
apply_pooling and its 2x2 max pooling, the module names of the summary, the receptive field layers), so that the
detection levels, the skip outputs of the mask heads, the outputs before pooling of the segmentation decoder and the
block-by-block transfer work unchanged.
"""

import math
import torch

from torch import nn
from torch.nn import functional
from typing import Any, Dict, List, Optional

from vision_training.core.contracts import SequenceGrouping
from vision_training.models.components.weight_initialization import initialize_truncated_normal, keep_initialization

# Channels of every attention head, the head count of a block being its channels divided by it (table 3 of CoAtNet,
# whose table 8 finds that heads of 64 channels slightly hurt), so that the channels of an attention block are multiples
# of it
ATTENTION_HEAD_CHANNELS = 32

# Width of the hidden layer of the MLP of every attention layer, as a multiple of the channels of the block (mlp_ratio 4
# of ViT and DeiT)
ATTENTION_EXPANSION_RATIO = 4

# Value added to the variance by the layer normalizations of the attention blocks, that of DeiT and of the official ViT
ATTENTION_NORMALIZATION_EPSILON = 1e-6

# Standard deviation of the truncated normal law the linear layers and the channel projection start from
# (init_weights_vit_timm of timm, trunc_normal_ with std 0.02)
ATTENTION_INITIALIZATION_STANDARD_DEVIATION = 0.02

# Side of the depthwise convolution of the position encoding, with the zero padding keeping the map size, which gives
# the tokens their absolute position (section 3.2 of CPVT)
POSITION_CONVOLUTION_KERNEL_SIZE = 3
POSITION_CONVOLUTION_PADDING = 1


class PositionConvolution(nn.Module):
    """
    Position encoding of the attention blocks, the PEG of CPVT (PosCNN of the official Twins code): a 3x3 depthwise
    convolution with bias and zero padding over the token map, added to the tokens. Computed from the tokens and their
    neighbours instead of being a table of one vector per position, it gives every token its position whatever the
    size of the map, so that a backbone trained at 256 pixels keeps its attention blocks at 1024 pixels without the
    interpolation a learned positional embedding would need. The base trainer leaves its weights out of the weight
    decay, as Twins does (UNDECAYED_PARAMETER_NAMES).
    """

    def __init__(self, channels: int, device: torch.device, dtype: torch.dtype) -> None:
        """
        Builds the depthwise convolution, its weights drawn from the normal law of variance 2 / fan-out of the official
        Twins code and its bias at 0, kept by the He initialisation of the run.

        Args:
            channels (int): The channels of the tokens.
            device (torch.device): The device of the parameters.
            dtype (torch.dtype): The precision of the parameters.
        """
        super(PositionConvolution, self).__init__()
        self.convolution = nn.Conv2d(in_channels=channels, out_channels=channels,
                                     kernel_size=POSITION_CONVOLUTION_KERNEL_SIZE,
                                     padding=POSITION_CONVOLUTION_PADDING, groups=channels, bias=True, device=device,
                                     dtype=dtype)

        # Fan-out of a depthwise convolution: its kernel positions times one output channel per group
        fan_out = POSITION_CONVOLUTION_KERNEL_SIZE * POSITION_CONVOLUTION_KERNEL_SIZE
        with torch.no_grad():
            nn.init.normal_(tensor=self.convolution.weight, mean=0.0, std=math.sqrt(2.0 / fan_out))
            nn.init.zeros_(tensor=self.convolution.bias)
        keep_initialization(layer=self.convolution)

    def forward(self, token_tensor: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """
        Adds the position encoding to the tokens of a map.

        Args:
            token_tensor (torch.Tensor): The [Batch, Height x Width, Channels] tokens, in the row order of the map.
            height (int): The height of the token map.
            width (int): The width of the token map.

        Returns:
            torch.Tensor: The tokens with their position encoding, of the same shape.
        """
        # Fold the tokens back into their map, convolve it, then flatten the encoding in the same order
        feature_map = token_tensor.transpose(dim0=1, dim1=2).unflatten(dim=2, sizes=(height, width))
        return token_tensor + self.convolution(feature_map).flatten(start_dim=2).transpose(dim0=1, dim1=2)


class AttentionLayer(nn.Module):
    """
    One attention layer, the pre-normalization encoder layer of ViT (Encoder1DBlock of the official code, Block of
    timm): the tokens go through a layer normalization and a multi-head self-attention whose output is added to them,
    then through a layer normalization and an MLP of ATTENTION_EXPANSION_RATIO times the channels with a GELU, added to
    them again. The attention computes its queries, keys and values with one linear layer with bias (qkv_bias of DeiT),
    splits them into heads of ATTENTION_HEAD_CHANNELS channels, runs scaled_dot_product_attention, which picks the
    fused kernel of the device, and projects the heads back to the channels.
    """

    def __init__(self, channels: int, device: torch.device, dtype: torch.dtype) -> None:
        """
        Builds the normalizations, the attention and the MLP, the linear layers drawn from the truncated normal law of
        timm and kept by the He initialisation of the run.

        Args:
            channels (int): The channels of the tokens, a multiple of ATTENTION_HEAD_CHANNELS.
            device (torch.device): The device of the parameters.
            dtype (torch.dtype): The precision of the parameters.

        Raises:
            ValueError: If the channels are not a positive multiple of ATTENTION_HEAD_CHANNELS.
        """
        super(AttentionLayer, self).__init__()
        if channels <= 0 or channels % ATTENTION_HEAD_CHANNELS != 0:
            raise ValueError(f"The channels of an attention layer must be a positive multiple of "
                             f"{ATTENTION_HEAD_CHANNELS} (ATTENTION_HEAD_CHANNELS), got {channels}.")
        self.channels = channels
        self.number_heads = channels // ATTENTION_HEAD_CHANNELS

        # Normalization then multi-head self-attention: one projection giving the queries, keys and values, then the
        # projection of the concatenated heads
        self.attention_normalization = nn.LayerNorm(normalized_shape=channels, eps=ATTENTION_NORMALIZATION_EPSILON,
                                                    device=device, dtype=dtype)
        self.query_key_value = nn.Linear(in_features=channels, out_features=3 * channels, bias=True, device=device,
                                         dtype=dtype)
        self.output_projection = nn.Linear(in_features=channels, out_features=channels, device=device, dtype=dtype)

        # Normalization then MLP of the tokens
        self.mlp_normalization = nn.LayerNorm(normalized_shape=channels, eps=ATTENTION_NORMALIZATION_EPSILON,
                                              device=device, dtype=dtype)
        self.mlp_expansion = nn.Linear(in_features=channels, out_features=ATTENTION_EXPANSION_RATIO * channels,
                                       device=device, dtype=dtype)
        self.activation = nn.GELU()
        self.mlp_reduction = nn.Linear(in_features=ATTENTION_EXPANSION_RATIO * channels, out_features=channels,
                                       device=device, dtype=dtype)

        # Starting weights of timm, kept by the He initialisation
        for layer in [self.query_key_value, self.output_projection, self.mlp_expansion, self.mlp_reduction]:
            initialize_truncated_normal(layer=layer, standard_deviation=ATTENTION_INITIALIZATION_STANDARD_DEVIATION)

    def compute_attention(self, token_tensor: torch.Tensor) -> torch.Tensor:
        """
        Computes the multi-head self-attention of normalized tokens, every token attending to every token of its map.

        Args:
            token_tensor (torch.Tensor): The normalized [Batch, Tokens, Channels] tokens.

        Returns:
            torch.Tensor: The [Batch, Tokens, Channels] output of the attention, before its residual addition.
        """
        # Queries, keys and values split into heads: [3, Batch, Heads, Tokens, Head channels]
        query_key_value = self.query_key_value(token_tensor).unflatten(
            dim=-1, sizes=(3, self.number_heads, ATTENTION_HEAD_CHANNELS)).permute(2, 0, 3, 1, 4)
        query, key, value = query_key_value.unbind(dim=0)

        # Attention of every head with the scale 1 / sqrt(head channels), then the heads concatenated and projected
        attended_tensor = functional.scaled_dot_product_attention(query=query, key=key, value=value)
        return self.output_projection(attended_tensor.transpose(dim0=1, dim1=2).flatten(start_dim=2))

    def forward(self, token_tensor: torch.Tensor) -> torch.Tensor:
        """
        Adds the attention then the MLP of the normalized tokens to the tokens.

        Args:
            token_tensor (torch.Tensor): The [Batch, Tokens, Channels] tokens.

        Returns:
            torch.Tensor: The tokens of the same shape.
        """
        token_tensor = token_tensor + self.compute_attention(token_tensor=self.attention_normalization(token_tensor))
        mlp_tensor = self.mlp_expansion(self.mlp_normalization(token_tensor))
        return token_tensor + self.mlp_reduction(self.activation(mlp_tensor))


class AttentionBlock(nn.Module):
    """
    Backbone block of attention layers at one resolution, used by the Backbone from 'Backbone.modules.
    attention_starting_block'. A block changing the channel count starts with a 1x1 convolution, the projection of the
    1x1 patches of the hybrid ViT. The map is then flattened into one token per position, the attention layers follow,
    the position convolution being added after the first one (table 6 of CPVT, PosCNN after the first block of a stage
    in Twins), then a layer normalization of the block output, read by the next block and by the heads as the output
    normalizations of the Swin detection backbone. The tokens are folded back into a map, which the 2x2 max pooling
    halves, absent from the last block without 'last_max_pooling'. Its layer normalizations do not depend on the batch,
    so that the 'feature_map_normalization' of the backbone and the sequence grouping of the sequence tasks only act on
    the blocks before it.
    """

    def __init__(self, input_channels: int, output_channels: int, number_layers: int, input_size: int,
                 add_pooling: bool, device: torch.device, dtype: torch.dtype) -> None:
        """
        Builds the channel projection when the channel count changes, the attention layers, the position convolution,
        the output normalization and the pooling.

        Args:
            input_channels (int): The channels of the input feature map.
            output_channels (int): The channels of every attention layer and of the output, a multiple of
                ATTENTION_HEAD_CHANNELS.
            number_layers (int): The number of attention layers, at least 1.
            input_size (int): The side of the square map the block receives at the image size of the Backbone, which
                describes its global attention in the receptive field (get_receptive_field_layers); the layers
                themselves take maps of any size.
            add_pooling (bool): Whether a 2x2 max pooling ends the block.
            device (torch.device): The device of the parameters.
            dtype (torch.dtype): The precision of the parameters.

        Raises:
            ValueError: If the block has no layer or a map side below 1.
        """
        super(AttentionBlock, self).__init__()
        if number_layers < 1:
            raise ValueError(f"An attention block needs at least one attention layer, got {number_layers}.")
        if input_size < 1:
            raise ValueError(f"The map received by an attention block must have a side of at least 1, got "
                             f"{input_size}.")
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.number_layers = number_layers
        self.input_size = input_size
        self.add_pooling = add_pooling

        # 1x1 convolution bringing the input to the channels of the block, the projection of the hybrid ViT
        self.channel_projection = None
        if input_channels != output_channels:
            self.channel_projection = nn.Conv2d(in_channels=input_channels, out_channels=output_channels,
                                                kernel_size=1, device=device, dtype=dtype)
            initialize_truncated_normal(layer=self.channel_projection,
                                        standard_deviation=ATTENTION_INITIALIZATION_STANDARD_DEVIATION)

        # Attention layers, the position convolution added after the first one, then the normalization of the output
        self.layers = nn.ModuleList(modules=[AttentionLayer(channels=output_channels, device=device, dtype=dtype)
                                             for _ in range(number_layers)])
        self.number_heads = self.layers[0].number_heads
        self.position_convolution = PositionConvolution(channels=output_channels, device=device, dtype=dtype)
        self.output_normalization = nn.LayerNorm(normalized_shape=output_channels, eps=ATTENTION_NORMALIZATION_EPSILON,
                                                 device=device, dtype=dtype)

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

    def compute_layers(self, input_tensor: torch.Tensor, sequence_grouping: Optional[SequenceGrouping] = None,
                       token_masks: Optional[torch.Tensor] = None,
                       mask_token: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Runs the channel projection, the attention layers with the position convolution and the output normalization,
        the output before the pooling being the skip connection of the segmentation decoder and a detection level
        before its pooling. The DINO method of the self-supervised task hides tokens from its student here: at the
        masked positions, the mask token takes the place of the token before the first attention layer, so that the
        layers must tell what was there from the surrounding tokens.

        Args:
            input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] input feature map.
            sequence_grouping (Optional[SequenceGrouping]): The sequences of the frames of the batch, unused by the
                layer normalizations of the block, taken for the interface of the ConvolutionBlock.
            token_masks (Optional[torch.Tensor]): The [Batch, Height, Width] boolean masks of the positions of the map
                hidden from the layers, True for a hidden position, or None to hide none. Defaults to None.
            mask_token (Optional[torch.Tensor]): The [Out_Channels] vector replacing the hidden tokens, a parameter of
                the self-supervised model, required with the masks. Defaults to None.

        Returns:
            torch.Tensor: The [Batch, Out_Channels, Height, Width] output before the pooling.

        Raises:
            ValueError: If the masks come without the mask token, or do not have the size of the map.
        """
        # Bring the map to the channels of the block, then flatten it into one token per position, row after row
        feature_map = input_tensor
        if self.channel_projection is not None:
            feature_map = self.channel_projection(feature_map)
        height, width = feature_map.shape[2], feature_map.shape[3]
        token_tensor = feature_map.flatten(start_dim=2).transpose(dim0=1, dim1=2)

        # The mask token replaces the tokens of the hidden positions before the first attention layer
        if token_masks is not None:
            if mask_token is None:
                raise ValueError("The token masks of an attention block need the mask token replacing the hidden "
                                 "tokens.")
            if tuple(token_masks.shape) != (feature_map.shape[0], height, width):
                raise ValueError(f"The token masks must have the shape of the map of the block, "
                                 f"{(feature_map.shape[0], height, width)}, got {tuple(token_masks.shape)}.")
            token_tensor = torch.where(condition=token_masks.flatten(start_dim=1).unsqueeze(dim=-1),
                                       input=mask_token.to(dtype=token_tensor.dtype), other=token_tensor)

        # Attention layers, the position encoding being added once, after the first layer
        for layer_index, layer in enumerate(self.layers):
            token_tensor = layer(token_tensor=token_tensor)
            if layer_index == 0:
                token_tensor = self.position_convolution(token_tensor=token_tensor, height=height, width=width)

        # Normalize the output tokens, then fold them back into a contiguous map for the pooling and the heads
        token_tensor = self.output_normalization(token_tensor)
        return token_tensor.transpose(dim0=1, dim1=2).unflatten(dim=2, sizes=(height, width)).contiguous()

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
        Counts the residual additions of the block, as ConvolutionBlock.count_residual_additions does for the residual
        shortcuts: two per attention layer (after the attention and after the MLP) and one for the position
        convolution.

        Returns:
            int: The number of residual additions.
        """
        return 2 * self.number_layers + 1

    def get_active_module_names(self) -> List[str]:
        """
        Lists the modules of the block for the summary of the Backbone: the self-attention with its head count, the
        position convolution, and the channel projection when the block changes the channel count.

        Returns:
            List[str]: The names of the modules of the block.
        """
        # Head count in words, singular for a block of one head
        head_word = "Head" if self.number_heads == 1 else "Heads"
        module_names = [f"Self-Attention ({self.number_heads} {head_word})", "Position Convolution"]
        if self.channel_projection is not None:
            module_names.append("Channel Projection")
        return module_names

    def get_receptive_field_layers(self) -> List[Dict[str, Any]]:
        """
        Lists the spatial operations of the block for the receptive field of the Backbone: the 1x1 channel projection,
        every attention layer, and the max pooling. Every token of a global attention layer reads every token of its
        map, so over a map of side s the layer is described as a kernel of side 2s - 1 with a padding of s - 1, centred
        on the token: the map keeps its size and the receptive field grows by the whole map. The position convolution
        and the MLP add nothing beyond it.

        Returns:
            List[Dict[str, Any]]: One dictionary per spatial operation with keys 'name', 'kernel_size', 'stride' and
                'padding'.
        """
        receptive_field_layers = []
        if self.channel_projection is not None:
            receptive_field_layers.append({"name": "Projection", "kernel_size": 1, "stride": 1, "padding": 0})
        for layer_index in range(self.number_layers):
            receptive_field_layers.append({"name": f"Attention {layer_index + 1}",
                                           "kernel_size": 2 * self.input_size - 1, "stride": 1,
                                           "padding": self.input_size - 1})
        if self.add_pooling:
            receptive_field_layers.append({"name": "Max Pooling", "kernel_size": 2, "stride": 2, "padding": 0})
        return receptive_field_layers
