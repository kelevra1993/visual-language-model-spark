"""
Inception module replacing the plain convolution of a ConvolutionBlock layer when 'modules.inception' is enabled:
parallel 1x1, 3x3, double 3x3 and pooling branches capturing features at several spatial extents, their channel
reductions normalized with the normalization of the block as in the Inception of "Batch Normalization" (BN-Inception).
"""

import torch
from torch import nn
from typing import Callable, Optional

from vision_training.core.contracts import SequenceGrouping
from vision_training.models.components.sequence_normalization import SequenceBatchNormalization


class InceptionConvolution(nn.Module):
    """
    Implements the Inception module of "Going Deeper with Convolutions" (https://arxiv.org/abs/1409.4842) with the
    changes of "Batch Normalization: Accelerating Deep Network Training" (BN-Inception,
    https://arxiv.org/abs/1502.03167): a normalization after the inner convolutions of the branches, and two stacked
    3x3 convolutions in place of the 5x5 one, which see the same 5x5 extent with fewer weights.

    Within the training pipeline, this module replaces the plain 3x3 convolution of a ConvolutionBlock layer of the
    backbone or of the heads using inception. Parallel branches with different extents let a single layer capture
    features of several sizes, which helps the downstream heads handle objects of varying sizes. The output channels
    are split across the four branches as follows:
    1x1 (1/4), 1x1 -> 3x3 (1/2), 1x1 -> 3x3 -> 3x3 (1/8) and 3x3 max pooling -> 1x1 (1/8).
    The inner convolutions (the reductions and the first 3x3 of the double branch) are followed by the normalization
    of the block and a ReLU; the last convolution of every branch is not, the block normalizing and activating the
    concatenated output as it does for a plain convolution.
    """

    def __init__(self, input_channels: int, output_channels: int, bias: bool,
                 build_normalization_layer: Callable[..., Optional[nn.Module]], device: torch.device,
                 dtype: torch.dtype) -> None:
        """
        Initializes the four parallel branches of the Inception module, with the normalization layers of their inner
        convolutions built like those of the convolution block holding the module.

        Args:
            input_channels (int): The number of channels of the input feature map.
            output_channels (int): The total number of channels after concatenating all branches.
                Must be a multiple of 8 so that every branch receives a whole number of channels.
            bias (bool): Whether to include a learnable bias term in the branch convolutions.
            build_normalization_layer (Callable[..., Optional[nn.Module]]): The normalization builder of the
                convolution block (ConvolutionBlock.build_normalization_layer), called with the channels, the device
                and the dtype, returning the batch, layer or sequence normalization layer, or None without one.
            device (torch.device): The device on which to allocate the parameters.
            dtype (torch.dtype): The desired data type of the parameters.

        Raises:
            ValueError: If output_channels is not a multiple of 8.
        """
        super(InceptionConvolution, self).__init__()

        # Guarantee an integer channel split across the branches, since the smallest branches receive 1/8 of them
        if output_channels % 8 != 0:
            raise ValueError(f"Inception modules require output channels that are multiples of 8,"
                             f" but {output_channels} were requested.")

        # Store the channel sizes for downstream introspection (e.g. summaries)
        self.in_channels = input_channels
        self.out_channels = output_channels

        # Direct 1x1 branch capturing point-wise channel interactions
        self.branch_1x1 = nn.Conv2d(in_channels=input_channels, out_channels=output_channels // 4, kernel_size=1,
                                    bias=bias, device=device, dtype=dtype)

        # 1x1 channel reduction, normalized, followed by a 3x3 convolution for medium spatial extents
        self.branch_3x3_reduction = nn.Conv2d(in_channels=input_channels, out_channels=output_channels // 2,
                                              kernel_size=1, bias=bias, device=device, dtype=dtype)
        self.branch_3x3_reduction_normalization = build_normalization_layer(channels=output_channels // 2,
                                                                            device=device, dtype=dtype)
        self.branch_3x3 = nn.Conv2d(in_channels=output_channels // 2, out_channels=output_channels // 2,
                                    kernel_size=3, padding=1, bias=bias, device=device, dtype=dtype)

        # 1x1 channel reduction, normalized, followed by two 3x3 convolutions (the first one normalized) covering the
        # 5x5 extent of the original 5x5 branch
        self.branch_double_3x3_reduction = nn.Conv2d(in_channels=input_channels, out_channels=output_channels // 8,
                                                     kernel_size=1, bias=bias, device=device, dtype=dtype)
        self.branch_double_3x3_reduction_normalization = build_normalization_layer(channels=output_channels // 8,
                                                                                   device=device, dtype=dtype)
        self.branch_double_3x3_first = nn.Conv2d(in_channels=output_channels // 8, out_channels=output_channels // 8,
                                                 kernel_size=3, padding=1, bias=bias, device=device, dtype=dtype)
        self.branch_double_3x3_first_normalization = build_normalization_layer(channels=output_channels // 8,
                                                                               device=device, dtype=dtype)
        self.branch_double_3x3_second = nn.Conv2d(in_channels=output_channels // 8, out_channels=output_channels // 8,
                                                  kernel_size=3, padding=1, bias=bias, device=device, dtype=dtype)

        # Stride-1 max pooling followed by a 1x1 projection to the channel share of the branch, keeping the spatial size
        # of the other branches
        self.branch_pooling = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.branch_pooling_projection = nn.Conv2d(in_channels=input_channels, out_channels=output_channels // 8,
                                                   kernel_size=1, bias=bias, device=device, dtype=dtype)

    @staticmethod
    def normalize_and_activate(input_tensor: torch.Tensor, normalization_layer: Optional[nn.Module],
                               sequence_grouping: Optional[SequenceGrouping]) -> torch.Tensor:
        """
        Normalizes the output of an inner convolution of a branch with the normalization of the block, the sequence
        normalization receiving the sequence of every frame, then applies the ReLU before the next convolution.

        Args:
            input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] output of the inner convolution.
            normalization_layer (Optional[nn.Module]): The normalization layer, or None without normalization.
            sequence_grouping (Optional[SequenceGrouping]): The sequence of every frame of the batch, or None.

        Returns:
            torch.Tensor: The normalized and activated feature map.
        """
        if isinstance(normalization_layer, SequenceBatchNormalization):
            input_tensor = normalization_layer(input_tensor=input_tensor, sequence_grouping=sequence_grouping)
        elif normalization_layer is not None:
            input_tensor = normalization_layer(input_tensor)
        return torch.relu(input=input_tensor)

    def forward(self, input_tensor: torch.Tensor, sequence_grouping: Optional[SequenceGrouping] = None) -> torch.Tensor:
        """
        Processes the feature map through the four parallel branches and concatenates their outputs.

        Args:
            input_tensor (torch.Tensor): The feature map of shape [Batch, In_Channels, Height, Width].
            sequence_grouping (Optional[SequenceGrouping]): The sequence of every frame of the batch, read by the
                sequence normalization layers only, or None (the whole batch as one sequence for these layers).

        Returns:
            torch.Tensor: The concatenated feature map of shape [Batch, Out_Channels, Height, Width].
        """
        # Point-wise branch without activation
        output_1x1 = self.branch_1x1(input=input_tensor)

        # 3x3 branch, its reduction normalized and activated
        output_3x3 = self.branch_3x3(input=self.normalize_and_activate(
            input_tensor=self.branch_3x3_reduction(input=input_tensor),
            normalization_layer=self.branch_3x3_reduction_normalization, sequence_grouping=sequence_grouping))

        # Double 3x3 branch, its reduction and its first 3x3 normalized and activated
        output_double_3x3 = self.normalize_and_activate(
            input_tensor=self.branch_double_3x3_reduction(input=input_tensor),
            normalization_layer=self.branch_double_3x3_reduction_normalization, sequence_grouping=sequence_grouping)
        output_double_3x3 = self.normalize_and_activate(
            input_tensor=self.branch_double_3x3_first(input=output_double_3x3),
            normalization_layer=self.branch_double_3x3_first_normalization, sequence_grouping=sequence_grouping)
        output_double_3x3 = self.branch_double_3x3_second(input=output_double_3x3)

        # Pooling branch projected back to its channel share
        output_pooling = self.branch_pooling_projection(input=self.branch_pooling(input=input_tensor))

        # Concatenate every branch along the channel dimension
        return torch.cat(tensors=[output_1x1, output_3x3, output_double_3x3, output_pooling], dim=1)
