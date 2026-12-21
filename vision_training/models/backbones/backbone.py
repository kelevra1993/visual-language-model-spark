"""
Feature extractor of every task model: the Backbone class (stacked ConvolutionBlocks, then AttentionBlocks from
'modules.attention_starting_block' when it is set, input normalization, detection block outputs, block outputs before
pooling for the segmentation decoder, skip outputs for the mask heads of the instance segmentation, summaries and
receptive field), build_backbone, called by the detector, the image classifier, the sequence models and the semantic
segmenter so that a backbone trained for one task can initialise another one, and split_skip_outputs, which separates
the skip outputs from the detection block outputs before the neck.
"""

import torch
from torch import nn
from torch.nn import functional as torch_functional
from typing import Dict, Any, List, Optional, Tuple

from vision_training.core.contracts import SequenceGrouping
from vision_training.models.components.attention_block import AttentionBlock
from vision_training.models.components.convolution_block import BATCH_NORMALIZATION_MOMENTUM, ConvolutionBlock
from vision_training.models.components.input_normalization import InputNormalizer
from vision_training.utilities.console_tables import (build_summary_table, format_feature_map_shape,
                                                     print_summary_panel)

# Convolution block (1-indexed) from which inception modules replace the plain convolutions of a backbone using them
INCEPTION_STARTING_BLOCK = 3

# Smallest block (1-indexed) from which attention blocks may replace the convolution blocks of a backbone using them
# ('modules.attention_starting_block'): block 4 receives 1/8 of the image, where the search space of CoAtNet starts
# attention, and the blocks before it, read by the mask heads and the first skips of the segmentation decoder, stay
# convolutional
ATTENTION_MINIMUM_STARTING_BLOCK = 4

# Largest number of tokens in the map the first attention block receives (64 x 64), every token attending to every
# token of its map: 1024-pixel images start attention at block 5 at the earliest
MAXIMUM_GLOBAL_ATTENTION_TOKENS = 4096

# Prefix of the keys of the skip outputs among the backbone outputs, 'skip_0' being the normalized input image and
# 'skip_<b>' the output of block b before its pooling, so that they never mix with the detection block keys
SKIP_OUTPUT_PREFIX = "skip_"


class Backbone(nn.Module):
    """
    Constructs the foundational feature extractor backbone consisting of multiple stacked ConvolutionBlocks, replaced by
    AttentionBlocks from 'modules.attention_starting_block' when it is set (the hybrid design of section 5 of
    documentation/improving_grade.md, the convolution blocks giving the tokens of the attention blocks).

    In the context of the visual language model pipeline, this module is responsible for ingesting the raw input
    images and iteratively downsampling their spatial dimensions while expanding their channel capacity. The resulting
    high-level semantic feature maps, as well as intermediate multi-scale representations (detection blocks), are
    subsequently passed to downstream modules like the Region Proposal Network and the Feature Pyramid Network
    to localize and identify objects.
    """

    def __init__(self, input_channels: int, convolutions: Dict[str, List[int]], modules: Dict[str, Any],
                 last_max_pooling: bool, normalization: Dict[str, Any], detection_convolution_block_indices: List[int],
                 input_image_size: int, device: torch.device, dtype: torch.dtype,
                 skip_block_indices: Optional[List[int]] = None) -> None:
        """
        Initializes the Backbone with the specified convolution blocks and structural parameters.

        Args:
            input_channels (int): The number of initial input channels for the images.
            convolutions (Dict[str, List[int]]): Dictionary mapping block indices to [number_layers, output_channels].
            modules (Dict[str, Any]): Dictionary specifying which advanced modules to use ('squeeze_and_excite',
                'residual_nets', 'residual_nets_v2' for the pre-activation placement of the shortcuts,
                'residual_projections' for the 1x1 projection shortcuts of the blocks changing their channel count,
                'inception' from block INCEPTION_STARTING_BLOCK, 'attention_starting_block', the first of the
                AttentionBlocks replacing the convolution blocks up to the last block, or None for convolution blocks
                only).
            last_max_pooling (bool): Whether to apply max pooling at the very end of the last convolution block.
            normalization (Dict[str, Any]): Dictionary containing the 'feature_map_normalization' strategy, whose
                batch statistics follow BATCH_NORMALIZATION_MOMENTUM, and the 'input_normalization' /
                'per_sample_normalization' input image flags.
            detection_convolution_block_indices (List[int]): A list of block indices (1-indexed) whose intermediate
                feature maps are explicitly captured and returned for downstream multi-scale feature enhancement.
            input_image_size (int): The spatial dimension (height and width) of the square input image, used to
                dynamically compute downstream tensor sizes.
            device (torch.device): The device on which to allocate the parameters.
            dtype (torch.dtype): The desired data type of returned parameters.
            skip_block_indices (Optional[List[int]]): The blocks whose output before pooling is also returned, under
                the key 'skip_<block>', 0 standing for the normalized input image, for the mask heads of the instance
                segmentation reading finer maps than the detection levels. None or empty for none.

        Raises:
            ValueError: If a skip block lies outside the backbone, or if 'attention_starting_block' is not None nor a
                block from ATTENTION_MINIMUM_STARTING_BLOCK to the last one, or gives its first attention block more
                than MAXIMUM_GLOBAL_ATTENTION_TOKENS tokens at the input image size.
        """
        super(Backbone, self).__init__()

        # Store device and data type for dynamic dummy tensor generation
        self.device = device
        self.dtype = dtype

        # Get input image size
        self.input_image_size = input_image_size

        # Initialize the sequential container for the backbone convolution blocks
        self.convolution_blocks = nn.ModuleList()

        # Set detection convolution indices
        self.detection_convolution_block_indices = detection_convolution_block_indices

        # Blocks also returned before their pooling for the mask heads, 0 for the normalized input image
        self.skip_block_indices = sorted(skip_block_indices or [])
        if any(block_index < 0 or block_index > len(convolutions) for block_index in self.skip_block_indices):
            raise ValueError(f"The skip blocks {self.skip_block_indices} must lie between 0 (the input image) and "
                             f"the last block {len(convolutions)}.")

        # Keep the number of image channels for dummy tensor generation in summaries
        self.input_channels = input_channels

        # Set the current input channels to the initial provided argument
        current_input_channels = input_channels

        # Extract chosen feature map normalization strategy, its batch statistics following the fixed momentum
        self.feature_map_normalization = normalization["feature_map_normalization"]

        # Normalize the raw [0, 255] input images before feature extraction
        self.input_normalizer = InputNormalizer(input_normalization=normalization["input_normalization"],
                                                per_sample_normalization=normalization["per_sample_normalization"])

        # Extract the advanced architecture modules, every flag must be explicitly set in the configuration
        self.squeeze_and_excite = bool(modules["squeeze_and_excite"])
        self.residual_nets = bool(modules["residual_nets"])
        self.residual_nets_v2 = bool(modules["residual_nets_v2"])
        self.residual_projections = bool(modules["residual_projections"])
        self.inception = bool(modules["inception"])

        # Count total blocks to identify the last block during iteration
        number_of_blocks = len(convolutions)

        # First attention block, None for a backbone of convolution blocks only, within the blocks that may hold one
        self.attention_starting_block = modules["attention_starting_block"]
        if self.attention_starting_block is not None:
            if isinstance(self.attention_starting_block, bool) or not isinstance(self.attention_starting_block, int) \
                    or not ATTENTION_MINIMUM_STARTING_BLOCK <= self.attention_starting_block <= number_of_blocks:
                raise ValueError(f"'attention_starting_block' must be None or a block from "
                                 f"{ATTENTION_MINIMUM_STARTING_BLOCK} (ATTENTION_MINIMUM_STARTING_BLOCK) to the last "
                                 f"block {number_of_blocks}, got {self.attention_starting_block!r}.")

            # Side of the map the first attention block receives, halved by the pooling of every block before it
            attention_input_size = input_image_size
            for _ in range(self.attention_starting_block - 1):
                attention_input_size //= 2
            if attention_input_size * attention_input_size > MAXIMUM_GLOBAL_ATTENTION_TOKENS:
                raise ValueError(f"The first attention block (block {self.attention_starting_block}) would receive a "
                                 f"{attention_input_size}x{attention_input_size} map, "
                                 f"{attention_input_size * attention_input_size} tokens at {input_image_size} pixels, "
                                 f"more than the {MAXIMUM_GLOBAL_ATTENTION_TOKENS} tokens of global attention "
                                 f"(MAXIMUM_GLOBAL_ATTENTION_TOKENS): start the attention blocks at a later block.")

        # Side of the map the next block receives, halved by the pooling of every block
        current_feature_map_size = input_image_size

        # Iterate through the convolution blocks configuration to build the feature extraction path
        # In current Python implementations, dictionary items maintain their insertion order
        for index, (convolution_block_index, convolution_block_information) in enumerate(convolutions.items()):
            number_layers, output_channels = convolution_block_information

            # Determine whether to add pooling based on if this is the final block in the backbone
            is_last_block = (index == number_of_blocks - 1)
            add_pooling = last_max_pooling if is_last_block else True

            # Residual shortcuts, in their original or pre-activation placement, start at the second block and
            # inception at block INCEPTION_STARTING_BLOCK, so the first block always extracts plain low-level features
            # from the raw image with a convolution, a normalization and an activation
            block_number = index + 1
            use_residual = self.residual_nets and block_number > 1
            use_pre_activation = use_residual and self.residual_nets_v2
            use_projection_shortcut = use_residual and self.residual_projections
            use_inception = self.inception and block_number >= INCEPTION_STARTING_BLOCK

            # Attention block from the starting block, the layers reading the tokens of the map the block receives
            if self.attention_starting_block is not None and block_number >= self.attention_starting_block:
                backbone_block = AttentionBlock(input_channels=current_input_channels, output_channels=output_channels,
                                                number_layers=number_layers, input_size=current_feature_map_size,
                                                add_pooling=add_pooling, device=device, dtype=dtype)

            # Instantiate the convolution block with the explicitly provided parameters
            else:
                backbone_block = ConvolutionBlock(input_channels=current_input_channels,
                                                  output_channels=output_channels, bias=True,
                                                  number_layers=number_layers, kernel_size=3, stride=1, padding=1,
                                                  feature_map_normalization=self.feature_map_normalization,
                                                  batch_normalization_momentum=BATCH_NORMALIZATION_MOMENTUM,
                                                  activation=True, dropout_rate=0.0,
                                                  add_pooling=add_pooling, device=device, dtype=dtype,
                                                  squeeze_and_excite=self.squeeze_and_excite, residual=use_residual,
                                                  pre_activation=use_pre_activation,
                                                  projection_shortcut=use_projection_shortcut,
                                                  inception=use_inception)

            # Append the constructed block to the module list read block by block by the forward pass and the transfer
            self.convolution_blocks.append(backbone_block)

            # Update the input channels and the map size for the subsequent block
            current_input_channels = output_channels
            if add_pooling:
                current_feature_map_size //= 2

    def forward(self, input_tensor: torch.Tensor, sequence_grouping: Optional[SequenceGrouping] = None,
                return_pre_pooling_outputs: bool = False, token_masks: Optional[torch.Tensor] = None,
                mask_token: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Processes the input tensor through the sequence of convolution blocks, keeping the intermediate feature maps
        read by the task heads: the outputs of the detection blocks (after their pooling) for the detector, with the
        skip outputs of the mask heads ('skip_0' the normalized input image, 'skip_<b>' block b before its pooling),
        or the output of every block before its pooling for the segmentation decoder, whose skip connections start at
        the input resolution. For the student of the DINO method of the self-supervised task, the positions of the
        final map given by the token masks are hidden from the attention blocks: the mask token replaces their tokens
        at the entrance of the first attention block, the convolution blocks before it still reading the whole image.

        Args:
            input_tensor (torch.Tensor): The input image tensor to be processed of shape [Batch, Channels, Height,
                Width].
            sequence_grouping (Optional[SequenceGrouping]): The sequence of every frame of the batch, given by the frame
                encoder of the sequence models to the sequence normalization layers, or None for a batch of images.
            return_pre_pooling_outputs (bool): True to keep the output of every block before its pooling, block b
                being at 1 / 2**(b-1) of the input resolution, instead of the outputs of the detection blocks.
            token_masks (Optional[torch.Tensor]): The [Batch, Final_Height, Final_Width] boolean masks of the
                positions of the final feature map hidden from the attention blocks, True for a hidden position, or
                None to hide none. Defaults to None.
            mask_token (Optional[torch.Tensor]): The vector replacing the hidden tokens, with the channels of the first
                attention block (get_mask_token_channels), required with the masks. Defaults to None.

        Returns:
            Tuple[torch.Tensor, Dict[str, torch.Tensor]]: A tuple containing:
                - The final resulting feature map of shape [Batch, Out_Channels, Final_Height, Final_Width]
                - A dictionary mapping block indices to intermediate feature maps of shape [Batch, Channels, H, W],
                  with the skip outputs under their 'skip_' keys (split_skip_outputs separates them).

        Raises:
            ValueError: If token masks are given to a backbone without attention blocks.
        """
        if token_masks is not None and self.attention_starting_block is None:
            raise ValueError("Token masks hide tokens from the attention blocks: the backbone needs "
                             "'attention_starting_block'.")

        # Normalize the raw input images, then use them as the starting tensor of the feature extraction path
        current_tensor = self.input_normalizer(input_tensor=input_tensor)

        # Creation of output tensor dictionary, with the normalized input image when a mask head reads it
        output_tensor_dictionary = {}
        if not return_pre_pooling_outputs and 0 in self.skip_block_indices:
            output_tensor_dictionary[f"{SKIP_OUTPUT_PREFIX}0"] = current_tensor

        # Iterate through each convolution block and sequentially process the feature map, its layers then its pooling
        for block_index, block in enumerate(self.convolution_blocks, start=1):
            if token_masks is not None and block_index == self.attention_starting_block:
                # The masks of the final map enlarged to the map of the first attention block, each hidden position
                # covering the tokens the later poolings merge into it
                block_masks = torch_functional.interpolate(
                    input=token_masks.unsqueeze(dim=1).to(dtype=current_tensor.dtype),
                    size=(current_tensor.shape[2], current_tensor.shape[3]), mode="nearest").squeeze(dim=1) > 0.5
                pre_pooling_tensor = block.compute_layers(input_tensor=current_tensor,
                                                          sequence_grouping=sequence_grouping,
                                                          token_masks=block_masks, mask_token=mask_token)
            else:
                pre_pooling_tensor = block.compute_layers(input_tensor=current_tensor,
                                                          sequence_grouping=sequence_grouping)
            current_tensor = block.apply_pooling(input_tensor=pre_pooling_tensor)

            # Keep every block output before its pooling, or only the outputs of the detection blocks
            if return_pre_pooling_outputs:
                output_tensor_dictionary[str(block_index)] = pre_pooling_tensor
            elif block_index in self.detection_convolution_block_indices:
                output_tensor_dictionary[str(block_index)] = current_tensor

            # Outputs before pooling read by the mask heads, under their own keys
            if not return_pre_pooling_outputs and block_index in self.skip_block_indices:
                output_tensor_dictionary[f"{SKIP_OUTPUT_PREFIX}{block_index}"] = pre_pooling_tensor

        return current_tensor, output_tensor_dictionary

    def get_mask_token_channels(self) -> int:
        """
        Gives the size of the mask token of the DINO method of the self-supervised task, which replaces the hidden
        tokens at the entrance of the first attention block (forward): the channels of that block.

        Returns:
            int: The channels of the first attention block.

        Raises:
            ValueError: If the backbone has no attention block.
        """
        if self.attention_starting_block is None:
            raise ValueError("The mask token enters at the first attention block: the backbone needs "
                             "'attention_starting_block'.")
        return self.convolution_blocks[self.attention_starting_block - 1].output_channels

    def print_summary(self) -> None:
        """
        Prints the Backbone Architecture panel at the launch of every training: the input shape and the normalization
        on one line, then one table row per block with its output shape traced on a dummy image of the input image size
        (with its type when the backbone holds attention blocks, and its modules unless every block uses the same ones,
        given once on the settings line), so that the user checks that the resolutions and channel depths match the
        heads reading the blocks, the last row giving the output of the backbone.
        """
        # Dummy image on the device and in the precision of the weights (float32 or float64), traced block by block
        dummy_tensor = torch.zeros(size=(1, self.input_channels, self.input_image_size, self.input_image_size),
                                   device=self.device, dtype=self.dtype)

        # Settings of every block: the input shape and the normalization, layer in the attention blocks
        normalization_text = str(object=self.feature_map_normalization).capitalize()
        if self.attention_starting_block is not None:
            normalization_text += ", Layer In The Attention Blocks"
        settings = {"Input": format_feature_map_shape(shape=list(dummy_tensor.shape)),
                    "Normalization": normalization_text}

        # Trace the shapes in evaluation mode and without gradients, so that the summary leaves the batch normalization
        # statistics untouched (they may be those of a backbone transferred from another run), then restore the mode
        was_training = self.training
        self.eval()
        block_kinds, block_modules, block_outputs = [], [], []
        for block in self.convolution_blocks:
            with torch.no_grad():
                dummy_tensor = block(input_tensor=dummy_tensor)
            block_kinds.append("Attention" if isinstance(block, AttentionBlock) else "Convolution")
            block_modules.append(", ".join(block.get_active_module_names()) or "-")
            block_outputs.append(format_feature_map_shape(shape=list(dummy_tensor.shape)))
        self.train(mode=was_training)

        # The kind of block only with attention blocks, the modules once when every block uses the same ones
        column_names, columns = ["Block"], [[str(block_number) for block_number in range(1, len(block_outputs) + 1)]]
        if self.attention_starting_block is not None:
            column_names.append("Type")
            columns.append(block_kinds)
        if len(set(block_modules)) > 1:
            column_names.append("Modules")
            columns.append(block_modules)
        elif block_modules[0] != "-":
            settings["Modules"] = block_modules[0]
        column_names.append("Output")
        columns.append(block_outputs)
        table = build_summary_table(column_names=column_names, rows=[list(row) for row in zip(*columns)])
        print_summary_panel(title="Backbone Architecture", border_style="blue", settings=settings, tables=[table])

    def compute_detection_input_information(self) -> Dict[str, Dict[str, int]]:
        """
        Executes a dry-run forward pass with a dummy tensor to securely determine the
        spatial feature map sizes (assuming square maps) and channel depths for each
        designated detection block using the initialized input image size.

        This dynamically resolves the exact structural dimensions required by the Region Proposal
        Network (and Anchors) during its initialization phase, avoiding error-prone
        hardcoded size calculations that could break if pooling logic or strides change. The pass runs in evaluation
        mode and without gradients, the mode of the backbone being restored afterwards, so that the batch normalization
        statistics are left untouched.

        Returns:
            Dict[str, Dict[str, int]]: A dictionary mapping the stringified detection block index to
            a dictionary containing 'feature_map_size' and 'number_channels'.
        """
        # Instantiate a dummy input tensor of the specified shape on self.device, in the precision of the weights so
        # that float64 models can be built as well as float32 ones
        dummy_tensor = torch.zeros(size=(1, self.input_channels, self.input_image_size, self.input_image_size),
                                   device=self.device, dtype=self.dtype)

        # Dictionary to store the dynamically computed structural information for each detection block
        detection_information = {}

        # Probe in evaluation mode and without gradients, as print_summary does, so that the batch normalization
        # statistics stay untouched and a block receiving a 1 x 1 map does not need more than one value per channel,
        # then restore the mode
        was_training = self.training
        self.eval()

        # Sequentially pass the dummy tensor through all convolution blocks
        for block_index, block in enumerate(self.convolution_blocks, start=1):
            with torch.no_grad():
                dummy_tensor = block(input_tensor=dummy_tensor)

            # If this block is designated as an detection, extract its spatial dimension and channel depth
            if block_index in self.detection_convolution_block_indices:
                detection_information[str(object=block_index)] = {"feature_map_size": dummy_tensor.shape[2],
                                                                 "number_channels": dummy_tensor.shape[1]}
        self.train(mode=was_training)

        return detection_information

    def compute_skip_output_information(self) -> Dict[str, Dict[str, int]]:
        """
        Gives the size and channels of every skip output (skip_block_indices), so that the mask heads of the instance
        segmentation set the spatial scale of their RoIAlign on it and the channels of the layers reading it. The sizes
        come from the poolings of the blocks alone, applied to a one-channel map, so that no batch normalization
        statistic moves, and the channels from the blocks.

        Returns:
            Dict[str, Dict[str, int]]: The 'feature_map_size' and 'number_channels' of every skip output, keyed by its
                'skip_<block>' key, empty without skip blocks.
        """
        # The normalized input image keeps the size and channels of the input
        skip_information = {}
        if 0 in self.skip_block_indices:
            skip_information[f"{SKIP_OUTPUT_PREFIX}0"] = {"feature_map_size": self.input_image_size,
                                                          "number_channels": self.input_channels}

        # Size of the input of every block, halved by the pooling of the blocks before it
        size_tensor = torch.zeros(size=(1, 1, self.input_image_size, self.input_image_size), device=self.device,
                                  dtype=self.dtype)
        for block_index, block in enumerate(self.convolution_blocks, start=1):
            if block_index in self.skip_block_indices:
                skip_information[f"{SKIP_OUTPUT_PREFIX}{block_index}"] = {"feature_map_size": size_tensor.shape[2],
                                                                          "number_channels": block.output_channels}
            size_tensor = block.apply_pooling(input_tensor=size_tensor)
        return skip_information

    def compute_receptive_field_information(self) -> List[Dict[str, Any]]:
        """
        Computes the output size, cumulative stride and receptive field of every spatial layer of the Backbone.

        This diagnostic indicates which object sizes each detection block can observe, which should be compared
        with the anchor scales assigned to that block. The recursion used for every layer is:
            receptive_field += (kernel_size - 1) * cumulative_stride
            cumulative_stride *= stride
            output_size = floor((output_size + 2 * padding - kernel_size) / stride) + 1

        Returns:
            List[Dict[str, Any]]: One dictionary per spatial layer with keys 'block_number', 'name', 'output_size',
                                  'output_channels', 'stride', 'receptive_field' and 'is_detection_block_output'.
        """
        receptive_field_information = []

        # A single input pixel observes itself, with a unit stride over the input image
        receptive_field = 1
        cumulative_stride = 1
        output_size = self.input_image_size

        # Iterate through each block and accumulate the receptive field of its spatial layers
        for block_number, block in enumerate(self.convolution_blocks, start=1):
            block_layers = block.get_receptive_field_layers()

            for layer_index, layer in enumerate(block_layers):
                receptive_field += (layer["kernel_size"] - 1) * cumulative_stride
                cumulative_stride *= layer["stride"]
                output_size = (output_size + 2 * layer["padding"] - layer["kernel_size"]) // layer["stride"] + 1

                # The last layer of a detection block produces the feature map sent to the detection heads
                is_detection_block_output = (block_number in self.detection_convolution_block_indices
                                             and layer_index == len(block_layers) - 1)

                receptive_field_information.append({"block_number": block_number, "name": layer["name"],
                                                    "output_size": output_size,
                                                    "output_channels": block.output_channels,
                                                    "stride": cumulative_stride, "receptive_field": receptive_field,
                                                    "is_detection_block_output": is_detection_block_output})

        return receptive_field_information


def build_backbone(backbone_configuration: Dict[str, Any], input_image_size: int, device: torch.device,
                   dtype: torch.dtype, detection_convolution_block_indices: Optional[List[int]] = None,
                   skip_block_indices: Optional[List[int]] = None) -> Backbone:
    """
    Builds the Backbone of a task model from the 'Backbone' configuration section. Every task model (detector,
    classifiers, sequence models) builds its feature extractor through this function, so that their backbones are
    identical for identical settings and a backbone trained for one task can initialise another one. Only the
    two-stage detector of the object detection and instance segmentation gives the blocks feeding its heads, the
    levels of its 'DetectionLevels' section, and the instance segmenter the skip blocks of its mask heads; the other
    tasks read the final feature map or every block.

    Args:
        backbone_configuration (Dict[str, Any]): The 'Backbone' configuration section (blocks, modules and
            normalization).
        input_image_size (int): The size of the square input images, used to compute the feature map sizes.
        device (torch.device): The device of the parameters.
        dtype (torch.dtype): The precision of the parameters.
        detection_convolution_block_indices (Optional[List[int]]): The increasing block numbers whose feature maps
            feed the detection heads, None for the tasks without detection heads.
        skip_block_indices (Optional[List[int]]): The blocks also returned before their pooling for the mask heads,
            0 for the normalized input image, None for none.

    Returns:
        Backbone: The feature extractor.
    """
    return Backbone(input_channels=backbone_configuration["input_channels"],
                    convolutions=backbone_configuration["convolutions"], modules=backbone_configuration["modules"],
                    last_max_pooling=backbone_configuration["last_max_pooling"],
                    normalization=backbone_configuration["normalization"],
                    detection_convolution_block_indices=detection_convolution_block_indices or [],
                    input_image_size=input_image_size, device=device, dtype=dtype,
                    skip_block_indices=skip_block_indices)


def split_skip_outputs(output_tensor_dictionary: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor],
                                                                                   Dict[str, torch.Tensor]]:
    """
    Separates the skip outputs of the backbone ('skip_<block>' keys) from the outputs of the detection blocks, so that
    the neck and the detection heads of the two-stage detector only see the detection levels and the mask heads of
    the instance segmentation receive the skip outputs.

    Args:
        output_tensor_dictionary (Dict[str, torch.Tensor]): The intermediate outputs returned by Backbone.forward.

    Returns:
        Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]: The detection block outputs keyed by block, then the
            skip outputs keyed by their 'skip_<block>' key, empty without skip blocks.
    """
    level_outputs = {key: tensor for key, tensor in output_tensor_dictionary.items()
                     if not key.startswith(SKIP_OUTPUT_PREFIX)}
    skip_outputs = {key: tensor for key, tensor in output_tensor_dictionary.items()
                    if key.startswith(SKIP_OUTPUT_PREFIX)}
    return level_outputs, skip_outputs
