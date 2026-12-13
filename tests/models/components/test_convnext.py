"""
Tests of the ConvNeXt blocks of the backbone (vision_training/models/components/convnext.py and their use by
Backbone with 'modules.convnext'): the layer computing the Block of the official ConvNeXt code, the stochastic depth
in training and evaluation, the blocks replacing the convolution blocks from CONVNEXT_STARTING_BLOCK with the linearly
ramped drop path rates, the outputs read by the heads, the receptive field and the summary, the starting weights kept
by the He initialisation, the layer scale left out of the weight decay and kept FP32 by the FP16 export.
"""

import pytest
import torch

from torch import nn
from torch.nn import functional

from vision_training.deployment.export_formats import HALF_PRECISION_MODULE_TYPES, convert_to_half_precision
from vision_training.models.backbones.backbone import CONVNEXT_STARTING_BLOCK, Backbone
from vision_training.models.components.convnext import (CONVNEXT_INITIALIZATION_STANDARD_DEVIATION,
                                                        CONVNEXT_NORMALIZATION_EPSILON, LAYER_SCALE_INITIAL_VALUE,
                                                        ConvNeXtBlock, ConvNeXtLayer, DropPath)
from vision_training.models.components.convolution_block import ConvolutionBlock
from vision_training.models.components.weight_initialization import initialize_weights
from vision_training.trainers.base_trainer import split_weight_decay_groups

DEVICE = torch.device(device="cpu")
DTYPE = torch.float32

# Backbone modules with the ConvNeXt blocks and the plain blocks before them without modules
CONVNEXT_MODULES = {"squeeze_and_excite": False, "residual_nets": False, "residual_nets_v2": False,
                    "residual_projections": False, "inception": False, "convnext": True, "drop_path_rate": 0.3}

# Blocks of the test backbone: two plain blocks, then ConvNeXt blocks keeping, changing and keeping their channels
TEST_CONVOLUTIONS = {"1": [1, 8], "2": [2, 16], "3": [2, 16], "4": [3, 32], "5": [2, 32]}

# Normalizations of the test backbone, batch normalization in the plain blocks
TEST_NORMALIZATION = {"feature_map_normalization": "batch", "input_normalization": True,
                      "per_sample_normalization": False}


class BlockImageModel(nn.Module):
    """
    Inference model of the FP16 conversion test, a ConvNeXt block taking its input under the 'images' name of the
    image tasks, as HalfPrecisionImageModel calls the models it wraps.
    """

    def __init__(self, block: ConvNeXtBlock) -> None:
        """
        Wraps the block.

        Args:
            block (ConvNeXtBlock): The ConvNeXt block.
        """
        super(BlockImageModel, self).__init__()
        self.block = block

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Runs the block.

        Args:
            images (torch.Tensor): The [Batch, Channels, Height, Width] input map.

        Returns:
            torch.Tensor: The pooled output of the block.
        """
        return self.block(input_tensor=images)


def build_convnext_backbone(drop_path_rate: float, skip_block_indices: list) -> Backbone:
    """
    Builds the seeded test backbone with the ConvNeXt blocks, for 64 pixel images, its fourth and fifth blocks feeding
    detection heads.

    Args:
        drop_path_rate (float): The 'drop_path_rate' of the backbone modules.
        skip_block_indices (list): The blocks also returned before their pooling.

    Returns:
        Backbone: The backbone.
    """
    torch.manual_seed(seed=0)
    return Backbone(input_channels=3, convolutions=TEST_CONVOLUTIONS,
                    modules={**CONVNEXT_MODULES, "drop_path_rate": drop_path_rate}, last_max_pooling=False,
                    normalization=TEST_NORMALIZATION, detection_convolution_block_indices=[4, 5], input_image_size=64,
                    device=DEVICE, dtype=DTYPE, skip_block_indices=skip_block_indices)


def compute_official_block(layer: ConvNeXtLayer, input_tensor: torch.Tensor) -> torch.Tensor:
    """
    Computes the forward of the Block of the official models/convnext.py (lines 37-50) from the tensors of a ConvNeXt
    layer, with functional operations only: depthwise 7x7 convolution, channels-last layer normalization at epsilon
    1e-6, linear expansion, GELU, linear reduction, gamma, back to channels-first, residual addition.

    Args:
        layer (ConvNeXtLayer): The layer whose tensors are read.
        input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] input.

    Returns:
        torch.Tensor: The output of the official block.
    """
    channels = input_tensor.shape[1]
    output = functional.conv2d(input=input_tensor, weight=layer.depthwise_convolution.weight,
                               bias=layer.depthwise_convolution.bias, padding=3, groups=channels)
    output = output.permute(0, 2, 3, 1)
    output = functional.layer_norm(input=output, normalized_shape=(channels,), weight=layer.normalization.weight,
                                   bias=layer.normalization.bias, eps=1e-6)
    output = functional.linear(input=output, weight=layer.pointwise_expansion.weight,
                               bias=layer.pointwise_expansion.bias)
    output = functional.gelu(input=output)
    output = functional.linear(input=output, weight=layer.pointwise_reduction.weight,
                               bias=layer.pointwise_reduction.bias)
    output = layer.layer_scale * output
    return input_tensor + output.permute(0, 3, 1, 2)


def test_convnext_layer_computes_the_official_block() -> None:
    """
    Verifies that a ConvNeXt layer gives the output of the official Block on the same tensors, with a layer scale far
    from its starting value so that the branch weighs in the output, and that it starts at the official values: a
    layer scale of 1e-6 (output within 1e-4 of the input), layer normalization at epsilon 1e-6, 7x7 depthwise
    convolution and a 4x hidden layer.
    """
    torch.manual_seed(seed=0)
    layer = ConvNeXtLayer(channels=16, drop_path_rate=0.0, device=DEVICE, dtype=DTYPE)
    input_tensor = torch.randn(size=(2, 16, 9, 9))

    # Starting values of the official code
    assert torch.equal(layer.layer_scale, torch.full(size=(16,), fill_value=LAYER_SCALE_INITIAL_VALUE))
    assert layer.normalization.eps == CONVNEXT_NORMALIZATION_EPSILON == 1e-6
    assert layer.depthwise_convolution.kernel_size == (7, 7) and layer.depthwise_convolution.groups == 16
    assert layer.pointwise_expansion.out_features == 64
    assert torch.allclose(input=layer(input_tensor=input_tensor), other=input_tensor, atol=1e-4)

    # Same output as the official block once the branch weighs in
    with torch.no_grad():
        layer.layer_scale.copy_(torch.linspace(start=-1.0, end=1.0, steps=16))
    official_output = compute_official_block(layer=layer, input_tensor=input_tensor)
    assert torch.allclose(input=layer(input_tensor=input_tensor), other=official_output, atol=1e-6)


def test_drop_path_drops_whole_samples_in_training_only() -> None:
    """
    Verifies that the stochastic depth keeps or drops the branch of a whole sample in training, the kept samples
    divided by the keep probability so that the mean stays about 1, is the identity in evaluation mode and with a
    probability of 0, and refuses a probability outside [0, 1).
    """
    torch.manual_seed(seed=0)
    drop_path = DropPath(drop_probability=0.25)
    branch = torch.ones(size=(4000, 3, 2, 2))

    # Every sample entirely dropped or entirely kept at 1 / 0.75, about a quarter dropped
    dropped_branch = drop_path(input_tensor=branch)
    sample_values = dropped_branch.flatten(start_dim=1)
    assert torch.equal(sample_values.min(dim=1).values, sample_values.max(dim=1).values)
    assert sample_values[:, 0].unique().tolist() == pytest.approx(expected=[0.0, 1 / 0.75])
    assert abs(float((sample_values[:, 0] == 0).float().mean()) - 0.25) < 0.03
    assert abs(float(dropped_branch.mean()) - 1.0) < 0.05

    # Identity in evaluation mode and without drop
    drop_path.eval()
    assert drop_path(input_tensor=branch) is branch
    assert DropPath(drop_probability=0.0)(input_tensor=branch) is branch
    for drop_probability in [-0.1, 1.0]:
        with pytest.raises(expected_exception=ValueError, match="within \\[0, 1\\)"):
            DropPath(drop_probability=drop_probability)


def test_backbone_builds_convnext_blocks_from_the_starting_block() -> None:
    """
    Verifies that 'modules.convnext' keeps convolution blocks before CONVNEXT_STARTING_BLOCK and builds ConvNeXt blocks
    from it, their drop path rates ramped linearly from 0 at the first ConvNeXt layer to 'drop_path_rate' at the last
    one of the backbone, a channel projection only in the block changing the channel count, and every tensor under
    the 'convolution_blocks.<index>.' prefix read by the block-by-block transfer.
    """
    backbone = build_convnext_backbone(drop_path_rate=0.3, skip_block_indices=[])
    assert CONVNEXT_STARTING_BLOCK == 3
    assert [type(block) for block in backbone.convolution_blocks] == [ConvolutionBlock, ConvolutionBlock,
                                                                      ConvNeXtBlock, ConvNeXtBlock, ConvNeXtBlock]

    # Seven ConvNeXt layers, from 0 to 0.3 by steps of 0.05, in the order of the blocks
    drop_path_rates = [layer.drop_path.drop_probability for block in backbone.convolution_blocks[2:]
                       for layer in block.layers]
    assert drop_path_rates == pytest.approx(expected=[0.05 * layer_index for layer_index in range(7)])

    # Channel projection in block 4 only, which goes from 16 to 32 channels
    assert [block.entry_projection is not None for block in backbone.convolution_blocks[2:]] == [False, True, False]
    assert [block.get_active_module_names() for block in backbone.convolution_blocks[2:]] == [
        ["ConvNeXt", "Stochastic Depth"], ["ConvNeXt", "Channel Projection", "Stochastic Depth"],
        ["ConvNeXt", "Stochastic Depth"]]
    assert all(parameter_name.startswith("convolution_blocks.") for parameter_name, _ in backbone.named_parameters())

    # Without stochastic depth, every rate is 0 and the summary does not list it
    backbone = build_convnext_backbone(drop_path_rate=0.0, skip_block_indices=[])
    assert all(layer.drop_path.drop_probability == 0.0 for block in backbone.convolution_blocks[2:]
               for layer in block.layers)
    assert backbone.convolution_blocks[2].get_active_module_names() == ["ConvNeXt"]


def test_convnext_backbone_gives_the_outputs_read_by_the_heads() -> None:
    """
    Verifies that a ConvNeXt backbone gives the maps the heads read with the sizes the backbone announces: the outputs
    of the detection blocks after their pooling (compute_detection_input_information), the skip outputs before the
    pooling (compute_skip_output_information), every block before its pooling for the segmentation decoder, and a
    gradient reaching every parameter, the stochastic depth active.
    """
    backbone = build_convnext_backbone(drop_path_rate=0.3, skip_block_indices=[0, 1, 3])
    images = torch.rand(size=(4, 3, 64, 64), generator=torch.Generator().manual_seed(1)) * 255
    final_map, outputs = backbone(input_tensor=images)
    assert tuple(final_map.shape) == (4, 32, 4, 4)
    assert {key: tuple(tensor.shape) for key, tensor in outputs.items()} == {
        "skip_0": (4, 3, 64, 64), "skip_1": (4, 8, 64, 64), "skip_3": (4, 16, 16, 16), "4": (4, 32, 4, 4),
        "5": (4, 32, 4, 4)}
    assert backbone.compute_detection_input_information() == {"4": {"feature_map_size": 4, "number_channels": 32},
                                                               "5": {"feature_map_size": 4, "number_channels": 32}}
    assert backbone.compute_skip_output_information()["skip_3"] == {"feature_map_size": 16, "number_channels": 16}

    # Every block before its pooling, for the skip connections of the segmentation decoder
    _, pre_pooling_outputs = backbone(input_tensor=images, return_pre_pooling_outputs=True)
    assert {key: tuple(tensor.shape) for key, tensor in pre_pooling_outputs.items()} == {
        "1": (4, 8, 64, 64), "2": (4, 16, 32, 32), "3": (4, 16, 16, 16), "4": (4, 32, 8, 8), "5": (4, 32, 4, 4)}

    # Gradients through every parameter, the layer scales included
    final_map.square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in backbone.parameters())

    # Deterministic in evaluation mode, the stochastic depth being the identity
    backbone.eval()
    with torch.no_grad():
        assert torch.equal(backbone(input_tensor=images)[0], backbone(input_tensor=images)[0])


def test_convnext_receptive_field_counts_the_depthwise_convolutions() -> None:
    """
    Verifies the receptive field of the ConvNeXt blocks: the 1x1 projection leaves it unchanged, every 7x7 depthwise
    convolution adds 6 times the stride of its block, and the pooling 1 time, the plain blocks before them adding their
    3x3 convolutions and poolings.
    """
    backbone = build_convnext_backbone(drop_path_rate=0.0, skip_block_indices=[])
    rows = [(row["block_number"], row["name"], row["stride"], row["receptive_field"])
            for row in backbone.compute_receptive_field_information()]
    assert rows == [(1, "Convolution 1", 1, 3), (1, "Max Pooling", 2, 4), (2, "Convolution 1", 2, 8),
                    (2, "Convolution 2", 2, 12), (2, "Max Pooling", 4, 14), (3, "ConvNeXt 1", 4, 38),
                    (3, "ConvNeXt 2", 4, 62), (3, "Max Pooling", 8, 66), (4, "Projection", 8, 66),
                    (4, "ConvNeXt 1", 8, 114), (4, "ConvNeXt 2", 8, 162), (4, "ConvNeXt 3", 8, 210),
                    (4, "Max Pooling", 16, 218), (5, "ConvNeXt 1", 16, 314), (5, "ConvNeXt 2", 16, 410)]


def test_convnext_layers_keep_their_truncated_normal_with_the_he_initialization() -> None:
    """
    Verifies that the convolution and linear layers of the ConvNeXt blocks start from the truncated normal law of the
    official code (standard deviation 0.02, biases 0) and keep it through the He initialisation, which draws the
    convolutions of the plain blocks again, the layer scales staying at their starting value.
    """
    backbone = build_convnext_backbone(drop_path_rate=0.0, skip_block_indices=[])
    convnext_state = {name: tensor.clone() for name, tensor in backbone.convolution_blocks[2:].state_dict().items()}
    plain_weight = backbone.convolution_blocks[1].block[0].weight.clone()

    # Truncated normal of standard deviation 0.02 on the widest layer, biases at 0
    expansion = backbone.convolution_blocks[3].layers[0].pointwise_expansion
    assert abs(float(expansion.weight.detach().std()) - CONVNEXT_INITIALIZATION_STANDARD_DEVIATION) < 0.002
    assert torch.count_nonzero(expansion.bias) == 0

    # The He initialisation draws the plain blocks only
    initialize_weights(model=backbone, weight_initialization="he")
    assert all(torch.equal(tensor, convnext_state[name])
               for name, tensor in backbone.convolution_blocks[2:].state_dict().items())
    assert not torch.equal(backbone.convolution_blocks[1].block[0].weight, plain_weight)


def test_layer_scale_is_not_decayed_and_stays_fp32_in_the_fp16_export() -> None:
    """
    Verifies that the layer scales are among the parameters without weight decay, and that the FP16 conversion of the
    TorchScript export keeps them FP32, a starting value of 1e-6 being below the normal range of FP16, while the
    convolution and linear layers of the ConvNeXt layers go to FP16, the FP16 block giving the FP32 outputs within
    2e-2.
    """
    backbone = build_convnext_backbone(drop_path_rate=0.0, skip_block_indices=[])
    layer_scale_identifiers = {id(parameter) for name, parameter in backbone.named_parameters()
                               if name.endswith("layer_scale")}
    weight_decay_groups = split_weight_decay_groups(parameter_groups=[{"params": list(backbone.parameters())}],
                                                    model=backbone)
    undecayed_identifiers = {id(parameter) for group in weight_decay_groups if "weight_decay" in group
                             for parameter in group["params"]}
    assert len(layer_scale_identifiers) == 7 and layer_scale_identifiers <= undecayed_identifiers

    # The conversion of the export runs on the GPU only; without one, the modules it converts are checked
    convnext_layer = backbone.convolution_blocks[2].layers[0]
    if not torch.cuda.is_available():
        assert not isinstance(convnext_layer, HALF_PRECISION_MODULE_TYPES)
        assert isinstance(convnext_layer.pointwise_expansion, HALF_PRECISION_MODULE_TYPES)
        return
    inference_model = BlockImageModel(block=backbone.convolution_blocks[3]).cuda().eval()
    half_precision_model = convert_to_half_precision(inference_model=inference_model, input_names=["images"])
    converted_layer = next(module for module in half_precision_model.modules() if isinstance(module, ConvNeXtLayer))
    assert converted_layer.layer_scale.dtype == torch.float32
    assert converted_layer.pointwise_expansion.weight.dtype == torch.float16
    assert converted_layer.depthwise_convolution.weight.dtype == torch.float16

    # FP32 outputs of the FP16 block close to those of the FP32 block, a trained layer scale weighing in
    with torch.no_grad():
        for module in [inference_model, half_precision_model]:
            for layer in [module_layer for module_layer in module.modules() if isinstance(module_layer, ConvNeXtLayer)]:
                layer.layer_scale.fill_(0.5)
        images = torch.randn(size=(2, 16, 8, 8), generator=torch.Generator().manual_seed(2)).cuda()
        half_precision_outputs = half_precision_model(images=images)
        assert half_precision_outputs.dtype == torch.float32
        assert torch.allclose(input=half_precision_outputs, other=inference_model(images=images), atol=2e-2)
