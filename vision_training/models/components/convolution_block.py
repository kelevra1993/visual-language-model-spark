"""
Convolution block shared by the Backbone, the region proposal heads and the detection heads: convolutions with batch,
layer or sequence normalization, activation, dropout and pooling, optionally with Squeeze-and-Excitation, residual
shortcuts (original or pre-activation placement, with optional 1x1 projection shortcuts on a channel change) and
Inception modules, plus the channel layer normalization it uses
and the receptive field layers it lists.
"""

# Definition of the convolution block
import torch
from torch import nn
from typing import List, Dict, Any, Optional

from vision_training.core.contracts import SequenceGrouping
from vision_training.models.components.inception import InceptionConvolution
from vision_training.models.components.sequence_normalization import SequenceBatchNormalization
from vision_training.models.components.squeeze_and_excitation import SqueezeAndExcitation

# Momentum of the running mean and variance of the batch normalization layers of the backbone and of the
# classification heads (PyTorch convention): every training batch moves them by this fraction, about the last 10
# batches being followed
BATCH_NORMALIZATION_MOMENTUM = 0.1

# Value added to the variance by the layer normalization of the "layer" feature map normalization, the PyTorch default
LAYER_NORMALIZATION_EPSILON = 1e-5


class ChannelLayerNormalizer(nn.Module):
    """
    Applies Layer Normalization over the channel dimension for 4D image tensors.

    This class is required because PyTorch's native LayerNorm expects the
    normalized dimension to be the last dimension. This wrapper permutes
    the tensor so normalization is applied across the channel dimension correctly.
    """

    def __init__(self, channels: int, device: torch.device, dtype: torch.dtype,
                 epsilon: float = LAYER_NORMALIZATION_EPSILON) -> None:
        """
        Builds the layer normalization over the channels of a feature map, the "layer" choice of
        'feature_map_normalization' used by every convolution block of the backbones, decoders and heads, and the
        normalization of the ConvNeXt blocks of the backbone (models/components/convnext.py), at a smaller epsilon.

        Args:
            channels (int): The number of channels in the input tensor.
            device (torch.device): The device on which to allocate the parameters.
            dtype (torch.dtype): The desired data type of returned parameters.
            epsilon (float): The value added to the variance before its square root, LAYER_NORMALIZATION_EPSILON (the
                PyTorch default) for the convolution blocks.
        """
        super().__init__()
        self.normalizer = nn.LayerNorm(normalized_shape=channels, eps=epsilon, device=device, dtype=dtype)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass for channel-wise layer normalization.

        Args:
            input_tensor (torch.Tensor): The input image tensor of shape (Batch, Channels, Height, Width).

        Returns:
            torch.Tensor: The normalized tensor of shape (Batch, Channels, Height, Width).
        """
        # Permute from [Batch, Channels, Height, Width] to [Batch, Height, Width, Channels]
        input_tensor = input_tensor.permute(0, 2, 3, 1)
        input_tensor = self.normalizer(input_tensor)

        # Permute back to [Batch, Channels, Height, Width]
        return input_tensor.permute(0, 3, 1, 2)


class ConvolutionBlock(nn.Module):
    """
    Constructs a block of convolutional layers for feature extraction in the object detection pipeline.

    This block allows for a configurable number of convolutional layers, optionally followed by
    normalization, an activation function, dropout, and a final pooling layer to reduce spatial dimensions.
    It is shared by the Backbone, the Region Proposal heads and the Detection heads, and can optionally
    integrate the following optional architecture modules:
        - Squeeze-and-Excitation channel recalibration after every convolution layer.
        - Residual shortcuts added around every pair of convolution layers (from the second layer when the first one
          changes the channel count, so that a block of two such layers gets none), to the normalized and
          recalibrated output of the layer closing the pair and before its activation, as in the original residual
          networks: the branch can lower the values of the shortcut as well as raise them, and Squeeze-and-Excitation
          rescales the residual branch only and never the shortcut, which would otherwise be halved at every pair by
          the gates of about 0.5 of an untrained network.
        - Projection shortcuts, with the original placement of the residual shortcuts: a block whose first layer
          changes the channel count passes its input through a 1x1 convolution and a normalization, so that its
          first pair starts from the block input as with equal channels, every layer being inside a pair.
        - Pre-activation residual shortcuts ("Identity Mappings in Deep Residual Networks", He et al., 2016), with
          the residual shortcuts: every layer normalizes and activates its input before its convolution, the layer
          closing a pair adds the shortcut to its recalibrated convolution output with nothing after the addition, so
          that the shortcuts form an identity path through the block, and the block ends with a normalization and an
          activation of its output, so that the heads and the next block receive a normalized and activated feature
          map as with the original placement.
        - Inception modules replacing the plain convolution of every layer.

    The layers are stored in `self.block` in the exact order of the historical nn.Sequential implementation
    (convolution, normalization, activation, dropout per layer, then pooling), so checkpoints trained with the
    plain configuration keep identical state_dict keys. The pre-activation layers are stored as normalization,
    activation, convolution and dropout, the normalization covering the input channels of the layer, so that their
    checkpoints cannot be loaded by the original placement. The projection shortcut is kept outside `self.block`
    (`projection_convolution`, `projection_normalization`), only in the blocks of two layers or more changing their
    channel count.
    """

    def __init__(self, input_channels: int, output_channels: int, bias: bool, number_layers: int,
                 kernel_size: int, stride: int, padding: int, feature_map_normalization: str,
                 batch_normalization_momentum: float, activation: bool, dropout_rate: float, add_pooling: bool,
                 device: torch.device, dtype: torch.dtype, squeeze_and_excite: bool, residual: bool,
                 pre_activation: bool, projection_shortcut: bool, inception: bool) -> None:
        """
        Builds the layers of the block, the unit stacked by the backbones, the decoders and the heads of every
        task, from the settings of their configuration section, after checking the requested normalization.

        Args:
            input_channels (int): The number of channels in the input feature map.
            output_channels (int): The number of channels produced by the convolution.
            bias (bool): Whether to include a learnable bias term in the convolutional layers.
            number_layers (int): The total number of convolutional layers to stack within this block.
            kernel_size (int): The size of the square convolving kernel.
            stride (int): The stride of the convolution.
            padding (int): The padding added to both sides of the input.
            feature_map_normalization (str): Strategy for normalization ("batch", "layer", "sequence" (batch
                normalization with the statistics of each sequence, backbone of the sequence models only) or "none").
            batch_normalization_momentum (float): The momentum of the running mean and variance of the batch and
                sequence normalization layers (PyTorch convention: each training batch moves them by this fraction, 0.1
                following about the last 10 batches and 0.01 about the last 100), unused by the other normalizations.
            activation (bool): Whether to apply a ReLU activation function after each convolution.
            dropout_rate (float): The probability of an element to be zeroed in the dropout layer.
            add_pooling (bool): Whether to apply a max pooling layer at the very end of the block.
            device (torch.device): The device on which to allocate the parameters.
            dtype (torch.dtype): The desired data type of returned parameters.
            squeeze_and_excite (bool): Whether to recalibrate channels with Squeeze-and-Excitation after every layer,
                before the residual shortcut is added.
            residual (bool): Whether to add residual shortcuts around every pair of convolution layers (from the
                second layer when the first one changes the channel count), before the activation of the layer
                closing each pair.
            pre_activation (bool): Whether the residual shortcuts use the pre-activation placement (normalization and
                activation before every convolution, nothing after the addition, the block output normalized and
                activated). Requires the residual shortcuts and the activation.
            projection_shortcut (bool): Whether a block changing the channel count adds a 1x1 convolution and a
                normalization on the shortcut of its first pair, which then starts from the block input, instead of
                leaving its first layer outside the pairs. Requires the residual shortcuts in the original placement,
                and changes nothing in a block keeping its channel count.
            inception (bool): Whether to replace every plain convolution with an Inception module.
        """
        super(ConvolutionBlock, self).__init__()

        # Store the structural parameters for summaries and receptive field computation
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.number_layers = number_layers
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.add_pooling = add_pooling
        self.squeeze_and_excite = squeeze_and_excite
        self.residual = residual
        self.pre_activation = pre_activation
        self.inception = inception

        # The projection shortcut only exists in a block changing its channel count with a pair to close (2+ layers)
        self.projection_shortcut = projection_shortcut and input_channels != output_channels and number_layers >= 2

        # Validate the requested normalization strategy, kept with its momentum for every normalization layer built
        normalization_strategy = str(feature_map_normalization).lower().strip()
        valid_strategies = ["batch", "layer", "sequence", "none", "null"]
        if normalization_strategy not in valid_strategies:
            raise ValueError(f"Invalid feature_map_normalization: {feature_map_normalization}."
                             f" Must be one of {valid_strategies}.")
        self.normalization_strategy = normalization_strategy
        self.batch_normalization_momentum = batch_normalization_momentum

        # Residual additions and inception concatenations require the spatial size to be preserved by every layer
        if (residual or inception) and stride != 1:
            raise ValueError(f"Residual shortcuts and inception modules require a stride of 1, but got {stride}.")

        # The pre-activation placement only reorders the layers of residual pairs that have an activation
        if pre_activation and not (residual and activation):
            raise ValueError("Pre-activation shortcuts require the residual shortcuts and the activation.")

        # The projection shortcuts project the shortcut of a pair in the original placement
        if projection_shortcut and not (residual and not pre_activation):
            raise ValueError("Projection shortcuts require the residual shortcuts in the original placement, without "
                             "pre-activation.")

        # When the first layer changes the channel count, the block input cannot be added to a layer output,
        # so the shortcut pairs are shifted by one layer (parity 1) and start from the first layer's output, unless a
        # projection shortcut brings the block input to the output channels
        self.residual_parity = 1 if input_channels != output_channels and not self.projection_shortcut else 0

        # Initialize a list to hold the sequence of layers for the block
        layers = []

        # Per layer, keep the indices of its convolution/normalization/activation modules, of its activation module
        # (applied after the shortcut addition by the layer closing a residual pair) and of its dropout module
        self.layer_module_indices = []
        self.layer_activation_indices = []
        self.layer_dropout_indices = []

        # Squeeze-and-Excitation modules are kept outside self.block so the plain configuration keys are unchanged
        self.squeeze_and_excitation_layers = nn.ModuleList()

        # Determine the number of input channels for the current layer being constructed
        current_input_channels = input_channels

        # Iteratively build the specified number of convolutional layers
        for layer_index in range(number_layers):
            layer_start_index = len(layers)

            # Pre-activation placement: normalize and activate the input of the layer before its convolution, without
            # an in-place activation since the input is also the shortcut, or a block output kept by the heads
            if pre_activation:
                normalization_layer = self.build_normalization_layer(channels=current_input_channels, device=device,
                                                                     dtype=dtype)
                if normalization_layer is not None:
                    layers.append(normalization_layer)
                self.layer_activation_indices.append(len(layers))
                layers.append(nn.ReLU(inplace=False))

            # Append the feature extraction layer: an Inception module or a plain convolution
            if inception:
                layers.append(InceptionConvolution(input_channels=current_input_channels,
                                                   output_channels=output_channels, bias=bias,
                                                   build_normalization_layer=self.build_normalization_layer,
                                                   device=device, dtype=dtype))
            else:
                layers.append(nn.Conv2d(in_channels=current_input_channels, out_channels=output_channels,
                                        kernel_size=kernel_size, stride=stride, padding=padding, bias=bias,
                                        device=device, dtype=dtype))

            # Original placement: normalize the output of the convolution with the selected strategy, then activate it
            if not pre_activation:
                normalization_layer = self.build_normalization_layer(channels=output_channels, device=device,
                                                                     dtype=dtype)
                if normalization_layer is not None:
                    layers.append(normalization_layer)

                # Conditionally apply the activation function to introduce non-linearity to the network
                self.layer_activation_indices.append(len(layers) if activation else None)
                if activation:
                    layers.append(nn.ReLU(inplace=True))

            self.layer_module_indices.append(list(range(layer_start_index, len(layers))))

            # Apply dropout if a rate greater than zero is specified to prevent model overfitting
            if dropout_rate > 0.0:
                self.layer_dropout_indices.append(len(layers))
                layers.append(nn.Dropout2d(p=dropout_rate))
            else:
                self.layer_dropout_indices.append(None)

            # Create the channel recalibration module associated with this layer
            if squeeze_and_excite:
                self.squeeze_and_excitation_layers.append(SqueezeAndExcitation(channels=output_channels,
                                                                               device=device, dtype=dtype))

            # Update the input channels for any subsequent convolutional layers within this block
            current_input_channels = output_channels

        # Pre-activation placement: the output of the last layer is neither normalized nor activated, so the block
        # ends with both, kept outside self.block like the Squeeze-and-Excitation modules
        self.output_normalization = None
        self.output_activation = None
        if pre_activation:
            self.output_normalization = self.build_normalization_layer(channels=output_channels, device=device,
                                                                       dtype=dtype)
            self.output_activation = nn.ReLU(inplace=False)

        # Projection shortcut of a block changing its channel count: a 1x1 convolution, without bias when a
        # normalization follows it, then the normalization of the block, kept outside self.block
        self.projection_convolution = None
        self.projection_normalization = None
        if self.projection_shortcut:
            self.projection_normalization = self.build_normalization_layer(channels=output_channels, device=device,
                                                                           dtype=dtype)
            self.projection_convolution = nn.Conv2d(in_channels=input_channels, out_channels=output_channels,
                                                    kernel_size=1, stride=1, padding=0,
                                                    bias=self.projection_normalization is None, device=device,
                                                    dtype=dtype)

        # Conditionally apply max pooling at the end of the block to reduce the spatial dimensions of the feature map
        self.pooling_index = None
        if add_pooling:
            self.pooling_index = len(layers)
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        # Group all constructed layers into a module list, iterated layer by layer in the forward pass
        self.block = nn.ModuleList(modules=layers)

    def build_normalization_layer(self, channels: int, device: torch.device,
                                  dtype: torch.dtype) -> Optional[nn.Module]:
        """
        Builds one normalization layer of the block with its normalization strategy: after every convolution with the
        original placement, and before every convolution and at the end of the block with the pre-activation one.

        Args:
            channels (int): The number of channels of the normalized feature map.
            device (torch.device): The device on which to allocate the parameters.
            dtype (torch.dtype): The desired data type of the parameters.

        Returns:
            Optional[nn.Module]: The batch, layer or sequence normalization layer, the batch statistics following the
                training batches at the configured momentum, or None without normalization.
        """
        if self.normalization_strategy == "batch":
            return nn.BatchNorm2d(num_features=channels, momentum=self.batch_normalization_momentum, device=device,
                                  dtype=dtype)
        if self.normalization_strategy == "layer":
            return ChannelLayerNormalizer(channels=channels, device=device, dtype=dtype)
        if self.normalization_strategy == "sequence":
            return SequenceBatchNormalization(num_features=channels, momentum=self.batch_normalization_momentum,
                                              device=device, dtype=dtype)
        return None

    @staticmethod
    def apply_layer_module(module: nn.Module, input_tensor: torch.Tensor,
                           sequence_grouping: Optional[SequenceGrouping]) -> torch.Tensor:
        """
        Applies one module of the layers of the block, the sequence normalization layers and the Inception modules,
        whose inner convolutions are normalized like the block, receiving the sequence of every frame of the batch.

        Args:
            module (nn.Module): The convolution, normalization or activation module.
            input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] feature map.
            sequence_grouping (Optional[SequenceGrouping]): The sequence of every frame of the batch, or None.

        Returns:
            torch.Tensor: The output of the module.
        """
        if isinstance(module, (SequenceBatchNormalization, InceptionConvolution)):
            return module(input_tensor=input_tensor, sequence_grouping=sequence_grouping)
        return module(input_tensor)

    def forward(self, input_tensor: torch.Tensor, sequence_grouping: Optional[SequenceGrouping] = None) -> torch.Tensor:
        """
        Processes the input tensor through the sequence of convolutional layers to extract features, then through the
        optional pooling layer (see compute_layers and apply_pooling).

        Args:
            input_tensor (torch.Tensor): The input feature map to be processed by the network of shape [Batch,
                Channels, Height, Width].
            sequence_grouping (Optional[SequenceGrouping]): The sequence of every frame of the batch, read by the
                sequence normalization layers only, or None (the whole batch as one sequence for these layers).

        Returns:
            torch.Tensor: The resulting feature map after passing through the convolutional block of shape [Batch,
                Out_Channels, Out_Height, Out_Width].
        """
        return self.apply_pooling(input_tensor=self.compute_layers(input_tensor=input_tensor,
                                                                   sequence_grouping=sequence_grouping))

    def compute_layers(self, input_tensor: torch.Tensor,
                       sequence_grouping: Optional[SequenceGrouping] = None) -> torch.Tensor:
        """
        Processes the input tensor through the convolutional layers of the block, without its final pooling: the
        feature map at the input resolution, which the segmentation decoder reads as a skip connection.

        Each layer applies convolution, normalization and activation, then the optional Squeeze-and-Excitation
        recalibration and dropout. The layer closing a residual pair applies convolution, normalization, recalibration,
        the shortcut addition and only then its activation, so that the shortcut is never rescaled and the branch can
        lower its values as well as raise them. With the pre-activation placement, each layer applies normalization,
        activation and convolution, then the recalibration, the shortcut addition for the layer closing a pair and the
        dropout, and the output of the block is normalized and activated.

        Args:
            input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] input feature map.
            sequence_grouping (Optional[SequenceGrouping]): The sequence of every frame of the batch, read by the
                sequence normalization layers only, or None (the whole batch as one sequence for these layers).

        Returns:
            torch.Tensor: The [Batch, Out_Channels, Height, Width] feature map before the pooling.
        """
        current_tensor = input_tensor
        shortcut_tensor = None

        # Iterate through each convolution layer of the block
        for layer_index, module_indices in enumerate(self.layer_module_indices):
            # Store the layer input as the shortcut that will be added two layers later, the block input of a block
            # changing its channel count going through its projection shortcut
            if self.residual and layer_index % 2 == self.residual_parity:
                shortcut_tensor = current_tensor
                if layer_index == 0 and self.projection_convolution is not None:
                    shortcut_tensor = self.projection_convolution(current_tensor)
                    if self.projection_normalization is not None:
                        shortcut_tensor = self.apply_layer_module(module=self.projection_normalization,
                                                                  input_tensor=shortcut_tensor,
                                                                  sequence_grouping=sequence_grouping)
            closes_pair = self.residual and layer_index % 2 == (1 - self.residual_parity) and layer_index != 0

            # Apply the convolution, normalization and activation modules of this layer, in their order, the
            # activation of a layer closing a pair being left for after the shortcut addition with the original
            # placement (the pre-activation layers activate their input before their convolution)
            for module_index in module_indices:
                if closes_pair and not self.pre_activation and \
                        module_index == self.layer_activation_indices[layer_index]:
                    continue
                current_tensor = self.apply_layer_module(module=self.block[module_index], input_tensor=current_tensor,
                                                         sequence_grouping=sequence_grouping)

            # Recalibrate the channels of the layer output, before the shortcut is added so that only the residual
            # branch is rescaled and the shortcut is never halved by the gates
            if self.squeeze_and_excite:
                current_tensor = self.squeeze_and_excitation_layers[layer_index](input_tensor=current_tensor)

            # Close the pair of layers: add the shortcut to the branch before the activation, as in the original
            # residual networks, then apply the activation of the layer to the sum, or leave the sum untouched with
            # the pre-activation placement so that the shortcuts form an identity path
            if closes_pair:
                current_tensor = current_tensor + shortcut_tensor
                if not self.pre_activation and self.layer_activation_indices[layer_index] is not None:
                    current_tensor = self.block[self.layer_activation_indices[layer_index]](current_tensor)

            # Apply the dropout of this layer, if any
            if self.layer_dropout_indices[layer_index] is not None:
                current_tensor = self.block[self.layer_dropout_indices[layer_index]](current_tensor)

        # Normalize and activate the output of the pre-activation layers, which ends with a convolution or a sum
        if self.pre_activation:
            if self.output_normalization is not None:
                current_tensor = self.apply_layer_module(module=self.output_normalization, input_tensor=current_tensor,
                                                         sequence_grouping=sequence_grouping)
            current_tensor = self.output_activation(current_tensor)

        return current_tensor

    def apply_pooling(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Applies the final max pooling of the block to the output of its layers, halving its height and width, or
        returns it unchanged for a block without pooling.

        Args:
            input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] output of compute_layers.

        Returns:
            torch.Tensor: The pooled feature map, or the input feature map without pooling.
        """
        if self.pooling_index is None:
            return input_tensor
        return self.block[self.pooling_index](input_tensor)

    def count_residual_additions(self) -> int:
        """
        Counts the shortcut additions of the block, made by compute_layers at every layer closing a residual pair, so
        that the summaries of the Backbone and of the detection and mask heads list the residual shortcuts of a block
        only when it adds one. A block whose first layer changes the channel count closes its first pair at its third
        layer (parity 1), so with two layers it adds none and computes like a block without shortcuts, unless it has a
        projection shortcut, which closes its first pair at its second layer.

        Returns:
            int: The number of shortcut additions, 0 without the residual shortcuts.
        """
        # Count the layers closing a pair with the condition of compute_layers
        return sum(1 for layer_index in range(self.number_layers)
                   if self.residual and layer_index % 2 == (1 - self.residual_parity) and layer_index != 0)

    def get_active_module_names(self) -> List[str]:
        """
        Lists the architecture modules used by this block, so that the Backbone and Detection summaries can show
        which convolution modules are actually used by each block. The residual shortcuts are listed only for a block
        adding at least one (count_residual_additions); a pre-activation block adding none is listed by its
        pre-activation layers, whose order still differs from a plain block.

        Returns:
            List[str]: The names of the used modules, empty for a plain convolution block.
        """
        # Name the residual placement only when the block adds a shortcut, or keeps the pre-activation order without one
        residual_name = None
        if self.residual and self.count_residual_additions() > 0:
            residual_name = "Pre-Activation Residual Shortcuts" if self.pre_activation else "Residual Shortcuts"
            if self.projection_shortcut:
                residual_name = "Residual Shortcuts With Projection"
        elif self.pre_activation:
            residual_name = "Pre-Activation Layers"

        # Keep the used modules in their order within a layer: Inception, the residual placement, Squeeze-and-Excitation
        module_names = ["Inception"] if self.inception else []
        if residual_name is not None:
            module_names.append(residual_name)
        if self.squeeze_and_excite:
            module_names.append("Squeeze-and-Excitation")
        return module_names

    def get_receptive_field_layers(self) -> List[Dict[str, Any]]:
        """
        Lists the spatial operations of the block used by the Backbone to compute its receptive field.

        Inception layers are described by their largest spatial path (1x1 then two 3x3, equivalent to a 5x5
        kernel).
        Squeeze-and-Excitation and residual shortcuts do not change the convolutional receptive field.

        Returns:
            List[Dict[str, Any]]: One dictionary per spatial operation with keys 'name', 'kernel_size',
                                  'stride' and 'padding'.
        """
        receptive_field_layers = []

        # Describe every convolution layer of the block
        for layer_index in range(self.number_layers):
            if self.inception:
                receptive_field_layers.append({"name": f"Inception {layer_index + 1}", "kernel_size": 5,
                                               "stride": 1, "padding": 2})
            else:
                receptive_field_layers.append({"name": f"Convolution {layer_index + 1}",
                                               "kernel_size": self.kernel_size, "stride": self.stride,
                                               "padding": self.padding})

        # Describe the final pooling layer
        if self.add_pooling:
            receptive_field_layers.append({"name": "Max Pooling", "kernel_size": 2, "stride": 2, "padding": 0})

        return receptive_field_layers
