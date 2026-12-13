"""
Tests of the building blocks of vision_training/models/components and of the backbone: squeeze and excitation, inception
convolution, input normalization strategies, convolution block keys, residual shortcuts in their original and
pre-activation placements with the module names the summaries show, backbone receptive field.
"""

import pytest
import torch

from vision_training.models.backbones.backbone import Backbone
from vision_training.models.components.convolution_block import ChannelLayerNormalizer, ConvolutionBlock
from vision_training.models.components.inception import InceptionConvolution
from vision_training.models.components.input_normalization import InputNormalizer
from vision_training.models.components.sequence_normalization import SequenceBatchNormalization
from vision_training.models.components.squeeze_and_excitation import SqueezeAndExcitation

DEVICE = torch.device(device="cpu")
DTYPE = torch.float32

# Complete Backbone modules configuration with every module disabled, as every key must be explicitly set
PLAIN_MODULES = {"squeeze_and_excite": False, "residual_nets": False, "residual_nets_v2": False,
                 "residual_projections": False, "inception": False, "convnext": False, "drop_path_rate": 0.0}


def test_squeeze_and_excitation_rescales_channels() -> None:
    """
    Verifies that Squeeze-and-Excitation keeps the feature map shape and only rescales each channel by a
    factor in (0, 1), which is the contract relied upon by the ConvolutionBlock layers of the backbone.
    """
    torch.manual_seed(seed=0)
    squeeze_and_excitation_module = SqueezeAndExcitation(channels=16, device=DEVICE, dtype=DTYPE)
    input_tensor = torch.rand(size=(2, 16, 8, 8)) + 0.1

    output_tensor = squeeze_and_excitation_module(input_tensor=input_tensor)

    # The recalibration keeps the shape and applies one scale per channel, identical at every spatial position
    assert output_tensor.shape == input_tensor.shape
    channel_scales = output_tensor / input_tensor
    assert torch.allclose(input=channel_scales, other=channel_scales[:, :, :1, :1].expand_as(channel_scales), atol=1e-6)
    assert torch.all(channel_scales > 0.0) and torch.all(channel_scales < 1.0)


def inception_module_normalization_builder(channels: int, device: torch.device,
                                           dtype: torch.dtype) -> torch.nn.BatchNorm2d:
    """
    Builds the batch normalization of an Inception module built outside a convolution block, by the test of its
    channel validation.

    Args:
        channels (int): The normalized channels.
        device (torch.device): The device of the parameters.
        dtype (torch.dtype): The data type of the parameters.

    Returns:
        torch.nn.BatchNorm2d: The batch normalization layer.
    """
    return torch.nn.BatchNorm2d(num_features=channels, device=device, dtype=dtype)


def build_inception_test_block(feature_map_normalization: str) -> ConvolutionBlock:
    """
    Builds a one-layer convolution block whose layer is an Inception module, from 3 to 32 channels, compared across
    feature map normalizations by the Inception tests.

    Args:
        feature_map_normalization (str): The normalization of the block ("batch", "layer", "sequence" or "none").

    Returns:
        ConvolutionBlock: The block, its Inception module being its first layer.
    """
    return ConvolutionBlock(input_channels=3, output_channels=32, bias=True, number_layers=1, kernel_size=3, stride=1,
                            padding=1, feature_map_normalization=feature_map_normalization,
                            batch_normalization_momentum=0.1, activation=True, dropout_rate=0.0, add_pooling=False,
                            device=DEVICE, dtype=DTYPE, squeeze_and_excite=False, residual=False,
                            pre_activation=False, projection_shortcut=False, inception=True)


def test_inception_output_channels_and_validation() -> None:
    """
    Verifies that the Inception module preserves the spatial size, outputs the requested number of channels,
    and rejects channel counts that cannot be split across its four branches.
    """
    inception_module = build_inception_test_block(feature_map_normalization="batch").block[0]
    output_tensor = inception_module(input_tensor=torch.rand(size=(2, 3, 16, 16)))
    assert list(output_tensor.shape) == [2, 32, 16, 16]

    # Output channels must be multiples of 8
    with pytest.raises(expected_exception=ValueError):
        InceptionConvolution(input_channels=3, output_channels=12, bias=True,
                             build_normalization_layer=inception_module_normalization_builder, device=DEVICE,
                             dtype=DTYPE)


def test_input_normalization_strategies() -> None:
    """
    Verifies the two input normalization strategies applied at the entrance of the Backbone:
    range normalization to [-0.5, 0.5] and per-sample standardization to zero mean and unit variance.
    """
    torch.manual_seed(seed=0)
    input_tensor = torch.randint(low=0, high=256, size=(3, 3, 32, 32)).to(dtype=DTYPE)

    # Range normalization maps 0 to -0.5 and 255 to 0.5
    range_normalizer = InputNormalizer(input_normalization=True, per_sample_normalization=False)
    assert torch.allclose(input=range_normalizer(input_tensor=input_tensor), other=input_tensor / 255.0 - 0.5)

    # Per-sample standardization gives every image a zero mean and a unit standard deviation
    per_sample_normalizer = InputNormalizer(input_normalization=True, per_sample_normalization=True)
    standardized_tensor = per_sample_normalizer(input_tensor=input_tensor)
    assert torch.allclose(input=standardized_tensor.mean(dim=(1, 2, 3)), other=torch.zeros(size=(3,)), atol=1e-5)
    assert torch.allclose(input=standardized_tensor.std(dim=(1, 2, 3), unbiased=False), other=torch.ones(size=(3,)),
                          atol=1e-4)

    # A uniform image is lower-bounded by 1/sqrt(N) instead of dividing by a zero deviation
    uniform_tensor = torch.full(size=(1, 3, 4, 4), fill_value=7.0)
    assert torch.all(torch.isfinite(per_sample_normalizer(input_tensor=uniform_tensor)))

    # Disabled normalization leaves the images untouched
    identity_normalizer = InputNormalizer(input_normalization=False, per_sample_normalization=False)
    assert torch.equal(input=identity_normalizer(input_tensor=input_tensor), other=input_tensor)


def test_plain_convolution_block_state_dictionary_keys() -> None:
    """
    Verifies that the plain ConvolutionBlock keeps the state_dict keys of the historical nn.Sequential
    implementation, so that checkpoints trained before the architecture modules existed can still be loaded.
    """
    convolution_block = ConvolutionBlock(input_channels=3, output_channels=16, bias=True, number_layers=2,
                                         kernel_size=3, stride=1, padding=1, feature_map_normalization="batch",
                                         batch_normalization_momentum=0.1, activation=True, dropout_rate=0.0,
                                         add_pooling=True, device=DEVICE, dtype=DTYPE, squeeze_and_excite=False,
                                         residual=False, pre_activation=False, projection_shortcut=False,
                                         inception=False)

    # Layout per layer: convolution (0 / 3), batch normalization (1 / 4), activation (2 / 5), then pooling (6)
    expected_keys = ["block.0.weight", "block.0.bias",
                     "block.1.weight", "block.1.bias", "block.1.running_mean", "block.1.running_var",
                     "block.1.num_batches_tracked",
                     "block.3.weight", "block.3.bias",
                     "block.4.weight", "block.4.bias", "block.4.running_mean", "block.4.running_var",
                     "block.4.num_batches_tracked"]
    assert list(convolution_block.state_dict().keys()) == expected_keys


@pytest.mark.parametrize(argnames="squeeze_and_excite", argvalues=[True])
def test_residual_shortcut_placement(squeeze_and_excite: bool) -> None:
    """
    Verifies the residual shortcut pairing: with equal input and output channels the block
    input is added to the output of the second layer, before its activation. Zeroing every convolution makes both
    branch layers output zero, so the block output must be the ReLU of the block input: the input itself where it is
    positive, which an addition after the activation would leave negative. With Squeeze-and-Excitation, whose zeroed
    gates are 0.5, the recalibration comes before the addition and rescales the zero branch only, so the shortcut
    must not be halved.

    Args:
        squeeze_and_excite (bool): Whether the layers recalibrate their channels with Squeeze-and-Excitation.
    """
    convolution_block = ConvolutionBlock(input_channels=8, output_channels=8, bias=True, number_layers=2,
                                         kernel_size=3, stride=1, padding=1, feature_map_normalization="none",
                                         batch_normalization_momentum=0.1, activation=True, dropout_rate=0.0,
                                         add_pooling=False,
                                         device=DEVICE, dtype=DTYPE, squeeze_and_excite=squeeze_and_excite,
                                         residual=True, pre_activation=False, projection_shortcut=False,
                                         inception=False)

    # Zero every parameter so that each convolution outputs 0, the second layer then giving ReLU(0 + input)
    with torch.no_grad():
        for parameter in convolution_block.parameters():
            parameter.zero_()

    input_tensor = torch.randn(size=(2, 8, 6, 6))
    assert torch.equal(input=convolution_block(input_tensor=input_tensor), other=torch.relu(input=input_tensor))

    # Residual shortcuts require the spatial size to be preserved
    with pytest.raises(expected_exception=ValueError):
        ConvolutionBlock(input_channels=8, output_channels=8, bias=True, number_layers=2, kernel_size=3, stride=2,
                         padding=1, feature_map_normalization="none", batch_normalization_momentum=0.1, activation=True,
                         dropout_rate=0.0, add_pooling=False, device=DEVICE, dtype=DTYPE, squeeze_and_excite=False,
                         residual=True, pre_activation=False, projection_shortcut=False, inception=False)


@pytest.mark.parametrize(argnames=("input_channels", "number_layers"), argvalues=[(3, 3)])
def test_pre_activation_shortcut_placement(input_channels: int, number_layers: int) -> None:
    """
    Verifies the pre-activation placement of the residual shortcuts against the formula of "Identity Mappings in Deep
    Residual Networks", computed by hand with the convolutions of the block: without normalization every layer is a
    ReLU then a convolution, the pair adds its shortcut to its branch with nothing after the sum, and the block output
    is activated. With changing channels the first layer has no shortcut and the pair starts from its output. The
    input of the block, read by the shortcut, is left unchanged.

    Args:
        input_channels (int): The channels of the block input, 8 (equal to the output) or 3 (changing).
        number_layers (int): The convolution layers of the block.
    """
    torch.manual_seed(seed=0)
    convolution_block = ConvolutionBlock(input_channels=input_channels, output_channels=8, bias=True,
                                         number_layers=number_layers, kernel_size=3, stride=1, padding=1,
                                         feature_map_normalization="none", batch_normalization_momentum=0.1,
                                         activation=True, dropout_rate=0.0, add_pooling=False, device=DEVICE,
                                         dtype=DTYPE, squeeze_and_excite=False, residual=True, pre_activation=True,
                                         projection_shortcut=False, inception=False)
    convolutions = [module for module in convolution_block.block if isinstance(module, torch.nn.Conv2d)]
    input_tensor = torch.randn(size=(2, input_channels, 6, 6))
    original_input_tensor = input_tensor.clone()

    with torch.no_grad():
        # Equal channels: one pair from the block input, changing channels: a first layer alone, then one pair
        if input_channels == 8:
            shortcut_tensor = input_tensor
            branch_tensor = convolutions[1](torch.relu(input=convolutions[0](torch.relu(input=input_tensor))))
        else:
            shortcut_tensor = convolutions[0](torch.relu(input=input_tensor))
            branch_tensor = convolutions[2](torch.relu(input=convolutions[1](torch.relu(input=shortcut_tensor))))
        expected_tensor = torch.relu(input=shortcut_tensor + branch_tensor)
        output_tensor = convolution_block(input_tensor=input_tensor)

    assert torch.allclose(input=output_tensor, other=expected_tensor, atol=1e-6)
    assert torch.equal(input=input_tensor, other=original_input_tensor)


def build_residual_test_block(input_channels: int, number_layers: int, residual: bool,
                              pre_activation: bool) -> ConvolutionBlock:
    """
    Builds the small convolution block, without normalization nor pooling, compared with and without its residual
    shortcuts by the test of the summary names, the channels ending at 8.

    Args:
        input_channels (int): The channels of the block input, 8 (equal to the output) or 3 (changing).
        number_layers (int): The convolution layers of the block.
        residual (bool): Whether the block has the residual shortcuts.
        pre_activation (bool): Whether the shortcuts use the pre-activation placement.

    Returns:
        ConvolutionBlock: The block, in evaluation mode.
    """
    return ConvolutionBlock(input_channels=input_channels, output_channels=8, bias=True, number_layers=number_layers,
                            kernel_size=3, stride=1, padding=1, feature_map_normalization="none",
                            batch_normalization_momentum=0.1, activation=True, dropout_rate=0.0, add_pooling=False,
                            device=DEVICE, dtype=DTYPE, squeeze_and_excite=False, residual=residual,
                            pre_activation=pre_activation, projection_shortcut=False, inception=False).eval()


@pytest.mark.parametrize(argnames=("input_channels", "number_layers", "expected_additions"), argvalues=[(3, 2, 0)])
def test_summary_names_the_shortcuts_of_blocks_adding_one(input_channels: int, number_layers: int,
                                                          expected_additions: int) -> None:
    """
    Verifies that the summaries list the residual shortcuts of a block only when it adds one, the count of
    count_residual_additions being checked against the computation itself: with the same weights, the block gives the
    output of the block without shortcuts exactly when it adds none. A block whose first layer changes the channel
    count (3 to 8) closes its first pair at its third layer, so with two layers it adds none, like the blocks 2, 4 and 6
    of the synthetic configurations, that the summaries listed with residual shortcuts. A pre-activation block adding
    none is listed by its pre-activation layers.

    Args:
        input_channels (int): The channels of the block input, 8 (equal to the output) or 3 (changing).
        number_layers (int): The convolution layers of the block.
        expected_additions (int): The shortcut additions the block makes.
    """
    torch.manual_seed(seed=0)
    residual_block = build_residual_test_block(input_channels=input_channels, number_layers=number_layers,
                                               residual=True, pre_activation=False)
    plain_block = build_residual_test_block(input_channels=input_channels, number_layers=number_layers,
                                            residual=False, pre_activation=False)
    plain_block.load_state_dict(state_dict=residual_block.state_dict())

    # The count matches the computation: the outputs of the two blocks differ exactly when a shortcut is added
    input_tensor = torch.randn(size=(2, input_channels, 6, 6))
    with torch.no_grad():
        outputs_equal = torch.equal(input=residual_block(input_tensor=input_tensor),
                                    other=plain_block(input_tensor=input_tensor))
    assert residual_block.count_residual_additions() == expected_additions
    assert plain_block.count_residual_additions() == 0
    assert outputs_equal == (expected_additions == 0)

    # The names follow the count, in the original and pre-activation placements
    pre_activation_block = build_residual_test_block(input_channels=input_channels, number_layers=number_layers,
                                                     residual=True, pre_activation=True)
    assert residual_block.get_active_module_names() == (["Residual Shortcuts"] if expected_additions else [])
    assert plain_block.get_active_module_names() == []
    assert pre_activation_block.get_active_module_names() == (
        ["Pre-Activation Residual Shortcuts"] if expected_additions else ["Pre-Activation Layers"])


def test_backbone_pre_activation_starts_at_the_second_block() -> None:
    """
    Verifies that the pre-activation shortcuts of 'residual_nets_v2' are used from the second block of the backbone,
    like the residual shortcuts, the first block keeping its plain convolution, normalization and activation on the
    image.
    """
    backbone = Backbone(input_channels=3, convolutions={"1": [1, 16], "2": [2, 32], "3": [3, 32]},
                        modules={**PLAIN_MODULES, "residual_nets": True, "residual_nets_v2": True},
                        last_max_pooling=False,
                        normalization={"feature_map_normalization": "batch", "batch_normalization_momentum": 0.1,
                                       "input_normalization": True, "per_sample_normalization": False},
                        detection_convolution_block_indices=[], input_image_size=32, device=DEVICE, dtype=DTYPE)

    assert [block.residual for block in backbone.convolution_blocks] == [False, True, True]
    assert [block.pre_activation for block in backbone.convolution_blocks] == [False, True, True]


def test_backbone_receptive_field() -> None:
    """
    Verifies the receptive field recursion on the backbone of the example configuration (1024 pixel input,
    pooling after every block but the last), whose detection blocks 5, 6 and 7 are expected to observe
    250, 666 and 1434 input pixels respectively (hand computed).
    """
    convolutions = {"1": [1, 16], "2": [2, 32], "3": [2, 32], "4": [4, 32], "5": [4, 64], "6": [6, 64], "7": [6, 64]}
    backbone = Backbone(input_channels=3, convolutions=convolutions, modules=PLAIN_MODULES, last_max_pooling=False,
                        normalization={"feature_map_normalization": "batch", "batch_normalization_momentum": 0.1,
                                       "input_normalization": False, "per_sample_normalization": False},
                        detection_convolution_block_indices=[5, 6, 7], input_image_size=1024,
                        device=DEVICE, dtype=DTYPE)

    receptive_field_information = backbone.compute_receptive_field_information()
    detection_receptive_fields = {layer["block_number"]: layer["receptive_field"]
                                  for layer in receptive_field_information if layer["is_detection_block_output"]}

    assert detection_receptive_fields == {5: 250, 6: 666, 7: 1434}


@pytest.mark.parametrize(argnames="squeeze_and_excite", argvalues=[False, True])
def test_projection_shortcut_puts_every_layer_in_a_pair(squeeze_and_excite: bool) -> None:
    """
    Verifies the projection shortcut of a block changing its channel count (3 to 8, two layers), against the formula
    computed by hand: the block input goes through the 1x1 projection, then is added to the output of the second layer
    before its activation, so that the block adds one shortcut where it adds none without projection. A block keeping
    its channel count gets no projection layers, its state keys staying those of the block without projection, and the
    projection refuses the pre-activation placement.

    Args:
        squeeze_and_excite (bool): Whether the layers recalibrate their channels with Squeeze-and-Excitation.
    """
    torch.manual_seed(seed=0)
    convolution_block = ConvolutionBlock(input_channels=3, output_channels=8, bias=True, number_layers=2,
                                         kernel_size=3, stride=1, padding=1, feature_map_normalization="none",
                                         batch_normalization_momentum=0.1, activation=True, dropout_rate=0.0,
                                         add_pooling=False, device=DEVICE, dtype=DTYPE,
                                         squeeze_and_excite=squeeze_and_excite, residual=True, pre_activation=False,
                                         projection_shortcut=True, inception=False).eval()
    convolutions = [module for module in convolution_block.block if isinstance(module, torch.nn.Conv2d)]
    input_tensor = torch.randn(size=(2, 3, 6, 6))

    # The second layer adds the projected block input to its recalibrated output, then activates the sum
    with torch.no_grad():
        branch_tensor = torch.relu(input=convolutions[0](input_tensor))
        if squeeze_and_excite:
            branch_tensor = convolution_block.squeeze_and_excitation_layers[0](input_tensor=branch_tensor)
        branch_tensor = convolutions[1](branch_tensor)
        if squeeze_and_excite:
            branch_tensor = convolution_block.squeeze_and_excitation_layers[1](input_tensor=branch_tensor)
        expected_tensor = torch.relu(input=branch_tensor + convolution_block.projection_convolution(input_tensor))
        output_tensor = convolution_block(input_tensor=input_tensor)
    assert torch.allclose(input=output_tensor, other=expected_tensor, atol=1e-6)
    assert convolution_block.count_residual_additions() == 1
    assert "Residual Shortcuts With Projection" in convolution_block.get_active_module_names()

    # A block keeping its channel count has no projection layers
    equal_channel_block = build_residual_test_block(input_channels=8, number_layers=2, residual=True,
                                                    pre_activation=False)
    projected_equal_channel_block = ConvolutionBlock(
        input_channels=8, output_channels=8, bias=True, number_layers=2, kernel_size=3, stride=1, padding=1,
        feature_map_normalization="none", batch_normalization_momentum=0.1, activation=True, dropout_rate=0.0,
        add_pooling=False, device=DEVICE, dtype=DTYPE, squeeze_and_excite=False, residual=True, pre_activation=False,
        projection_shortcut=True, inception=False)
    assert list(projected_equal_channel_block.state_dict().keys()) == list(equal_channel_block.state_dict().keys())

    # The projection is made for the original placement of the residual shortcuts
    with pytest.raises(expected_exception=ValueError, match="Projection shortcuts require"):
        ConvolutionBlock(input_channels=3, output_channels=8, bias=True, number_layers=2, kernel_size=3, stride=1,
                         padding=1, feature_map_normalization="none", batch_normalization_momentum=0.1,
                         activation=True, dropout_rate=0.0, add_pooling=False, device=DEVICE, dtype=DTYPE,
                         squeeze_and_excite=False, residual=True, pre_activation=True, projection_shortcut=True,
                         inception=False)


def test_backbone_projection_shortcuts_on_the_blocks_changing_their_channels() -> None:
    """
    Verifies that 'residual_projections' gives a projection shortcut, a 1x1 convolution without bias followed by a
    batch normalization, to the backbone blocks from the second one that change their channel count only, the first
    block staying plain.
    """
    backbone = Backbone(input_channels=3, convolutions={"1": [1, 16], "2": [2, 32], "3": [2, 32]},
                        modules={**PLAIN_MODULES, "residual_nets": True, "residual_projections": True},
                        last_max_pooling=False,
                        normalization={"feature_map_normalization": "batch", "batch_normalization_momentum": 0.1,
                                       "input_normalization": True, "per_sample_normalization": False},
                        detection_convolution_block_indices=[], input_image_size=32, device=DEVICE, dtype=DTYPE)

    assert [block.projection_convolution is not None for block in backbone.convolution_blocks] == [False, True, False]
    projection_convolution = backbone.convolution_blocks[1].projection_convolution
    assert projection_convolution.kernel_size == (1, 1) and projection_convolution.bias is None
    assert isinstance(backbone.convolution_blocks[1].projection_normalization, torch.nn.BatchNorm2d)
    assert [block.count_residual_additions() for block in backbone.convolution_blocks] == [0, 1, 1]


def apply_inner_normalization(tensor: torch.Tensor, normalization_layer: torch.nn.Module) -> torch.Tensor:
    """
    Applies an inner normalization layer of an Inception module by hand in its test, a sequence normalization
    without grouping (the whole batch as one sequence), and nothing for a block without normalization.

    Args:
        tensor (torch.Tensor): The output of an inner convolution of a branch.
        normalization_layer (torch.nn.Module): The normalization layer, or None.

    Returns:
        torch.Tensor: The normalized tensor.
    """
    if normalization_layer is None:
        return tensor
    if isinstance(normalization_layer, SequenceBatchNormalization):
        return normalization_layer(input_tensor=tensor)
    return normalization_layer(tensor)


@pytest.mark.parametrize(argnames=("feature_map_normalization", "normalization_class"),
                         argvalues=[("batch", torch.nn.BatchNorm2d), ("layer", ChannelLayerNormalizer),
                                    ("sequence", SequenceBatchNormalization), ("none", type(None))])
def test_inception_branches_follow_bn_inception(feature_map_normalization: str, normalization_class: type) -> None:
    """
    Verifies the branches of the Inception module of BN-Inception: a 1x1 projection after the pooling, two 3x3
    convolutions in place of the 5x5 one, and the normalization of the block, of the same type, after the two channel
    reductions and the first 3x3 of the double branch, none without normalization. The module computes the formula
    written by hand from its layers, the sequence normalization receiving the sequence of every frame.

    Args:
        feature_map_normalization (str): The normalization of the block.
        normalization_class (type): The expected class of the inner normalization layers.
    """
    torch.manual_seed(seed=0)
    inception_block = build_inception_test_block(feature_map_normalization=feature_map_normalization).eval()
    inception_module = inception_block.block[0]
    assert inception_module.branch_pooling_projection.kernel_size == (1, 1)
    assert inception_module.branch_double_3x3_first.kernel_size == (3, 3)
    assert inception_module.branch_double_3x3_second.kernel_size == (3, 3)
    assert not any(module.kernel_size == (5, 5) for module in inception_module.modules()
                   if isinstance(module, torch.nn.Conv2d))
    inner_normalizations = [inception_module.branch_3x3_reduction_normalization,
                            inception_module.branch_double_3x3_reduction_normalization,
                            inception_module.branch_double_3x3_first_normalization]
    assert all(type(normalization_layer) is normalization_class for normalization_layer in inner_normalizations)

    # The output is the concatenation of the four branches computed by hand, the inner normalizations of a batch of
    # one sequence (no grouping) applied as plain layers
    input_tensor = torch.rand(size=(2, 3, 16, 16))
    with torch.no_grad():
        expected_tensor = torch.cat(tensors=[
            inception_module.branch_1x1(input_tensor),
            inception_module.branch_3x3(torch.relu(input=apply_inner_normalization(
                tensor=inception_module.branch_3x3_reduction(input_tensor),
                normalization_layer=inner_normalizations[0]))),
            inception_module.branch_double_3x3_second(torch.relu(input=apply_inner_normalization(
                tensor=inception_module.branch_double_3x3_first(torch.relu(input=apply_inner_normalization(
                    tensor=inception_module.branch_double_3x3_reduction(input_tensor),
                    normalization_layer=inner_normalizations[1]))),
                normalization_layer=inner_normalizations[2]))),
            inception_module.branch_pooling_projection(inception_module.branch_pooling(input_tensor))], dim=1)
        output_tensor = inception_module(input_tensor=input_tensor)
    assert torch.allclose(input=output_tensor, other=expected_tensor, atol=1e-6)

    # The block runs the module, the sequence normalization receiving no grouping
    assert list(inception_block(input_tensor=input_tensor).shape) == [2, 32, 16, 16]
