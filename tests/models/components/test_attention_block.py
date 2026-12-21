"""
Tests of the attention blocks of the backbone (vision_training/models/components/attention_block.py and their use by
Backbone with 'modules.attention_starting_block', section 5 of documentation/improving_grade.md): the layer computing
the pre-normalization encoder layer of ViT and timm, the position convolution of CPVT and Twins, the blocks replacing
the convolution blocks from the starting block, the outputs read by the heads at any map size, the receptive field and
the summary, the starting weights kept by the He initialisation, the position convolution left out of the weight
decay, the layers converted by the FP16 export, the refused settings, and the mask token of the DINO method of the
self-supervised task, which replaces the hidden tokens at the entrance of the first attention block.
"""

import pytest
import torch

from torch import nn
from torch.nn import functional

from vision_training.deployment.export_formats import HALF_PRECISION_MODULE_TYPES, convert_to_half_precision
from vision_training.models.backbones.backbone import (ATTENTION_MINIMUM_STARTING_BLOCK,
                                                       MAXIMUM_GLOBAL_ATTENTION_TOKENS, Backbone)
from vision_training.models.classification.classification_head import compute_pooled_features
from vision_training.models.components.attention_block import (ATTENTION_HEAD_CHANNELS,
                                                               ATTENTION_INITIALIZATION_STANDARD_DEVIATION,
                                                               ATTENTION_NORMALIZATION_EPSILON, AttentionBlock,
                                                               AttentionLayer, PositionConvolution)
from vision_training.models.components.convolution_block import ConvolutionBlock
from vision_training.models.components.weight_initialization import initialize_weights
from vision_training.trainers.base_trainer import split_weight_decay_groups

DEVICE = torch.device(device="cpu")
DTYPE = torch.float32

# Backbone modules with attention blocks from block 4 and plain convolution blocks before them
ATTENTION_MODULES = {"squeeze_and_excite": False, "residual_nets": False, "residual_nets_v2": False,
                     "residual_projections": False, "inception": False, "attention_starting_block": 4}

# Blocks of the test backbone: three plain blocks, then attention blocks changing their channels from 16 to 32 and 64
TEST_CONVOLUTIONS = {"1": [1, 8], "2": [1, 16], "3": [1, 16], "4": [2, 32], "5": [2, 64]}

# Normalizations of the test backbone, batch normalization in the plain blocks
TEST_NORMALIZATION = {"feature_map_normalization": "batch", "input_normalization": True,
                      "per_sample_normalization": False}


class BlockImageModel(nn.Module):
    """
    Inference model of the FP16 conversion test, an attention block taking its input under the 'images' name of the
    image tasks, as HalfPrecisionImageModel calls the models it wraps.
    """

    def __init__(self, block: AttentionBlock) -> None:
        """
        Wraps the block.

        Args:
            block (AttentionBlock): The attention block.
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


def build_attention_backbone(skip_block_indices: list, attention_starting_block: int = 4,
                             input_image_size: int = 64) -> Backbone:
    """
    Builds the seeded test backbone with attention blocks, its fourth and fifth blocks feeding detection heads.

    Args:
        skip_block_indices (list): The blocks also returned before their pooling.
        attention_starting_block (int): The first attention block. Defaults to 4.
        input_image_size (int): The side of the images. Defaults to 64, block 4 then receiving an 8x8 map.

    Returns:
        Backbone: The backbone.
    """
    torch.manual_seed(seed=0)
    return Backbone(input_channels=3, convolutions=TEST_CONVOLUTIONS,
                    modules={**ATTENTION_MODULES, "attention_starting_block": attention_starting_block},
                    last_max_pooling=False, normalization=TEST_NORMALIZATION,
                    detection_convolution_block_indices=[4, 5], input_image_size=input_image_size, device=DEVICE,
                    dtype=DTYPE, skip_block_indices=skip_block_indices)


def compute_reference_layer(layer: AttentionLayer, token_tensor: torch.Tensor) -> torch.Tensor:
    """
    Computes the pre-normalization encoder layer of ViT (Encoder1DBlock of vit_jax/models_vit.py:138-156, Block of
    timm/models/vision_transformer.py:215) from the tensors of an attention layer, with functional operations and an
    explicit softmax instead of scaled_dot_product_attention: layer normalization at epsilon 1e-6, queries, keys and
    values split into heads of 32 channels, softmax of the scaled dot products, heads concatenated and projected,
    residual addition, layer normalization, MLP with the exact GELU of timm and DeiT, residual addition.

    Args:
        layer (AttentionLayer): The layer whose tensors are read.
        token_tensor (torch.Tensor): The [Batch, Tokens, Channels] input tokens.

    Returns:
        torch.Tensor: The output of the reference layer.
    """
    batch_size, number_tokens, channels = token_tensor.shape
    number_heads = channels // 32

    # Multi-head self-attention of the normalized tokens
    normalized_tokens = functional.layer_norm(input=token_tensor, normalized_shape=(channels,),
                                              weight=layer.attention_normalization.weight,
                                              bias=layer.attention_normalization.bias, eps=1e-6)
    query_key_value = functional.linear(input=normalized_tokens, weight=layer.query_key_value.weight,
                                        bias=layer.query_key_value.bias)
    query, key, value = query_key_value.reshape(batch_size, number_tokens, 3, number_heads, 32).permute(2, 0, 3, 1, 4)
    attention_weights = torch.softmax(input=query @ key.transpose(-2, -1) / 32 ** 0.5, dim=-1)
    attended_tokens = (attention_weights @ value).transpose(1, 2).reshape(batch_size, number_tokens, channels)
    token_tensor = token_tensor + functional.linear(input=attended_tokens, weight=layer.output_projection.weight,
                                                    bias=layer.output_projection.bias)

    # MLP of the normalized tokens
    normalized_tokens = functional.layer_norm(input=token_tensor, normalized_shape=(channels,),
                                              weight=layer.mlp_normalization.weight,
                                              bias=layer.mlp_normalization.bias, eps=1e-6)
    hidden_tokens = functional.gelu(input=functional.linear(input=normalized_tokens, weight=layer.mlp_expansion.weight,
                                                            bias=layer.mlp_expansion.bias))
    return token_tensor + functional.linear(input=hidden_tokens, weight=layer.mlp_reduction.weight,
                                            bias=layer.mlp_reduction.bias)


def test_attention_layer_computes_the_reference_encoder_layer() -> None:
    """
    Verifies that an attention layer gives the output of the reference pre-normalization encoder layer on the same
    tensors, with normalization scales and shifts away from their starting values, and that it starts at the published
    values: heads of 32 channels, layer normalization at epsilon 1e-6, an MLP of 4 times the channels and biases on the
    queries, keys and values.
    """
    torch.manual_seed(seed=0)
    layer = AttentionLayer(channels=64, device=DEVICE, dtype=DTYPE)
    token_tensor = torch.randn(size=(3, 20, 64))

    # Published starting values
    assert ATTENTION_HEAD_CHANNELS == 32 and layer.number_heads == 2
    assert layer.attention_normalization.eps == ATTENTION_NORMALIZATION_EPSILON == 1e-6
    assert layer.mlp_expansion.out_features == 256 and layer.query_key_value.bias is not None

    # Same output as the reference layer, the normalizations moved away from the identity
    with torch.no_grad():
        for normalization in [layer.attention_normalization, layer.mlp_normalization]:
            normalization.weight.copy_(torch.linspace(start=0.5, end=1.5, steps=64))
            normalization.bias.copy_(torch.linspace(start=-0.2, end=0.2, steps=64))
        layer_output = layer(token_tensor=token_tensor)
        reference_output = compute_reference_layer(layer=layer, token_tensor=token_tensor)
    assert torch.allclose(input=layer_output, other=reference_output, atol=1e-5)

    # Channels that do not split into heads of 32 channels are refused
    with pytest.raises(expected_exception=ValueError, match="multiple of 32"):
        AttentionLayer(channels=48, device=DEVICE, dtype=DTYPE)


def test_position_convolution_adds_the_depthwise_convolution_with_zero_padding() -> None:
    """
    Verifies that the position convolution adds to the tokens the 3x3 depthwise convolution with bias and zero padding
    of their map (PosCNN of the official Twins code), in the row order of the flattened map, and that the zero padding
    tells the border tokens of a constant map from its inner tokens, the absolute position of CPVT.
    """
    torch.manual_seed(seed=0)
    position_convolution = PositionConvolution(channels=8, device=DEVICE, dtype=DTYPE)
    assert position_convolution.convolution.groups == 8 and position_convolution.convolution.padding == (1, 1)
    feature_map = torch.randn(size=(2, 8, 5, 6))
    token_tensor = feature_map.flatten(start_dim=2).transpose(1, 2)

    # Tokens plus the convolution of their map, flattened in the same order
    with torch.no_grad():
        output_tokens = position_convolution(token_tensor=token_tensor, height=5, width=6)
        expected_map = feature_map + functional.conv2d(
            input=feature_map, weight=position_convolution.convolution.weight,
            bias=position_convolution.convolution.bias, padding=1, groups=8)
    assert torch.allclose(input=output_tokens, other=expected_map.flatten(start_dim=2).transpose(1, 2), atol=1e-6)

    # A constant map gives the same encoding to its inner tokens and another one to its corners
    with torch.no_grad():
        constant_tokens = torch.ones(size=(1, 30, 8))
        encoded_map = position_convolution(token_tensor=constant_tokens, height=5, width=6).transpose(1, 2).reshape(
            1, 8, 5, 6)
    assert torch.allclose(input=encoded_map[..., 1, 1], other=encoded_map[..., 3, 4], atol=1e-6)
    assert not torch.allclose(input=encoded_map[..., 0, 0], other=encoded_map[..., 2, 2], atol=1e-3)


def test_backbone_builds_attention_blocks_from_the_starting_block() -> None:
    """
    Verifies that 'modules.attention_starting_block' keeps convolution blocks before the starting block and builds
    attention blocks from it, with one head per 32 channels, a channel projection in the blocks changing their channel
    count, the size of the map each block receives, the module names of the summary, the residual additions, and every
    tensor under the 'convolution_blocks.<index>.' prefix read by the block-by-block transfer; without the setting the
    backbone keeps its convolution blocks only.
    """
    backbone = build_attention_backbone(skip_block_indices=[])
    assert ATTENTION_MINIMUM_STARTING_BLOCK == 4
    assert [type(block) for block in backbone.convolution_blocks] == [ConvolutionBlock] * 3 + [AttentionBlock] * 2
    attention_blocks = list(backbone.convolution_blocks)[3:]
    assert [block.number_heads for block in attention_blocks] == [1, 2]
    assert [block.input_size for block in attention_blocks] == [8, 4]
    assert [block.get_active_module_names() for block in attention_blocks] == [
        ["Self-Attention (1 Head)", "Position Convolution", "Channel Projection"],
        ["Self-Attention (2 Heads)", "Position Convolution", "Channel Projection"]]
    assert [block.count_residual_additions() for block in attention_blocks] == [5, 5]
    assert all(parameter_name.startswith("convolution_blocks.") for parameter_name, _ in backbone.named_parameters())

    # Without attention blocks, every block is a convolution block
    torch.manual_seed(seed=0)
    convolution_backbone = Backbone(input_channels=3, convolutions=TEST_CONVOLUTIONS,
                                    modules={**ATTENTION_MODULES, "attention_starting_block": None},
                                    last_max_pooling=False, normalization=TEST_NORMALIZATION,
                                    detection_convolution_block_indices=[], input_image_size=64, device=DEVICE,
                                    dtype=DTYPE)
    assert all(isinstance(block, ConvolutionBlock) for block in convolution_backbone.convolution_blocks)


def test_attention_backbone_gives_the_outputs_read_by_the_heads() -> None:
    """
    Verifies that an attention backbone gives the maps the heads read with the sizes the backbone announces: the
    outputs of the detection blocks after their pooling (compute_detection_input_information), the skip outputs
    before the pooling (compute_skip_output_information), every block before its pooling for the segmentation decoder,
    a gradient reaching every parameter, and the same layers running at another image size, the position convolution
    taking any map.
    """
    backbone = build_attention_backbone(skip_block_indices=[0, 1, 3])
    images = torch.rand(size=(4, 3, 64, 64), generator=torch.Generator().manual_seed(1)) * 255
    final_map, outputs = backbone(input_tensor=images)
    assert tuple(final_map.shape) == (4, 64, 4, 4)
    assert {key: tuple(tensor.shape) for key, tensor in outputs.items()} == {
        "skip_0": (4, 3, 64, 64), "skip_1": (4, 8, 64, 64), "skip_3": (4, 16, 16, 16), "4": (4, 32, 4, 4),
        "5": (4, 64, 4, 4)}
    assert backbone.compute_detection_input_information() == {"4": {"feature_map_size": 4, "number_channels": 32},
                                                               "5": {"feature_map_size": 4, "number_channels": 64}}
    assert backbone.compute_skip_output_information()["skip_3"] == {"feature_map_size": 16, "number_channels": 16}

    # Every block before its pooling, for the skip connections of the segmentation decoder
    _, pre_pooling_outputs = backbone(input_tensor=images, return_pre_pooling_outputs=True)
    assert {key: tuple(tensor.shape) for key, tensor in pre_pooling_outputs.items()} == {
        "1": (4, 8, 64, 64), "2": (4, 16, 32, 32), "3": (4, 16, 16, 16), "4": (4, 32, 8, 8), "5": (4, 64, 4, 4)}

    # Gradients through every parameter, the position convolutions included
    final_map.square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in backbone.parameters())

    # The same weights at twice the image size, the attention blocks receiving 16x16 and 8x8 maps
    backbone.eval()
    with torch.no_grad():
        larger_map, _ = backbone(input_tensor=torch.rand(size=(2, 3, 128, 128)) * 255)
    assert tuple(larger_map.shape) == (2, 64, 8, 8) and torch.isfinite(larger_map).all()


def test_attention_receptive_field_covers_the_whole_map() -> None:
    """
    Verifies the receptive field of the attention blocks: the 1x1 projection leaves it unchanged, every global
    attention layer over a map of side s adds 2 (s - 1) times the stride of its block, the map keeping its size, and
    the flattened head reads the size of the final map, as for convolution blocks.
    """
    backbone = build_attention_backbone(skip_block_indices=[])
    rows = [(row["block_number"], row["name"], row["output_size"], row["stride"], row["receptive_field"])
            for row in backbone.compute_receptive_field_information()]
    assert rows == [(1, "Convolution 1", 64, 1, 3), (1, "Max Pooling", 32, 2, 4), (2, "Convolution 1", 32, 2, 8),
                    (2, "Max Pooling", 16, 4, 10), (3, "Convolution 1", 16, 4, 18), (3, "Max Pooling", 8, 8, 22),
                    (4, "Projection", 8, 8, 22), (4, "Attention 1", 8, 8, 134), (4, "Attention 2", 8, 8, 246),
                    (4, "Max Pooling", 4, 16, 254), (5, "Projection", 4, 16, 254), (5, "Attention 1", 4, 16, 350),
                    (5, "Attention 2", 4, 16, 446)]
    assert compute_pooled_features(global_pooling="flatten", backbone=backbone) == 64 * 4 * 4


def test_attention_layers_keep_their_truncated_normal_with_the_he_initialization() -> None:
    """
    Verifies that the linear layers and channel projections of the attention blocks start from the truncated normal
    law of timm (standard deviation 0.02, biases 0) and keep it, with the position convolutions, through the He
    initialisation, which draws the convolutions of the plain blocks again.
    """
    backbone = build_attention_backbone(skip_block_indices=[])
    attention_state = {name: tensor.clone() for name, tensor in backbone.convolution_blocks[3:].state_dict().items()}
    plain_weight = backbone.convolution_blocks[1].block[0].weight.clone()

    # Truncated normal of standard deviation 0.02 on the widest layer, biases at 0
    expansion = backbone.convolution_blocks[4].layers[0].mlp_expansion
    assert abs(float(expansion.weight.detach().std()) - ATTENTION_INITIALIZATION_STANDARD_DEVIATION) < 0.002
    assert torch.count_nonzero(expansion.bias) == 0

    # The He initialisation draws the plain blocks only
    initialize_weights(model=backbone, weight_initialization="he")
    assert all(torch.equal(tensor, attention_state[name])
               for name, tensor in backbone.convolution_blocks[3:].state_dict().items())
    assert not torch.equal(backbone.convolution_blocks[1].block[0].weight, plain_weight)


def test_position_convolution_is_not_decayed_and_the_fp16_export_converts_the_layers() -> None:
    """
    Verifies that the weights of the position convolutions are among the parameters without weight decay, as in Twins,
    while the linear layers of the attention are decayed, and that the FP16 conversion of the TorchScript export turns
    the linear layers and convolutions of an attention block to FP16 and keeps its layer normalizations FP32, the FP16
    block giving the FP32 outputs within 3e-2.
    """
    backbone = build_attention_backbone(skip_block_indices=[])
    weight_decay_groups = split_weight_decay_groups(parameter_groups=[{"params": list(backbone.parameters())}],
                                                    model=backbone)
    undecayed_identifiers = {id(parameter) for group in weight_decay_groups if "weight_decay" in group
                             for parameter in group["params"]}
    position_weights = [parameter for name, parameter in backbone.named_parameters()
                        if name.endswith("position_convolution.convolution.weight")]
    assert len(position_weights) == 2 and all(id(parameter) in undecayed_identifiers for parameter in position_weights)
    assert id(backbone.convolution_blocks[3].layers[0].query_key_value.weight) not in undecayed_identifiers

    # The conversion of the export runs on the GPU only; without one, the modules it converts are checked
    attention_layer = backbone.convolution_blocks[4].layers[0]
    if not torch.cuda.is_available():
        assert isinstance(attention_layer.query_key_value, HALF_PRECISION_MODULE_TYPES)
        assert not isinstance(attention_layer.attention_normalization, HALF_PRECISION_MODULE_TYPES)
        return
    inference_model = BlockImageModel(block=backbone.convolution_blocks[4]).cuda().eval()
    half_precision_model = convert_to_half_precision(inference_model=inference_model, input_names=["images"])
    converted_layer = next(module for module in half_precision_model.modules() if isinstance(module, AttentionLayer))
    assert converted_layer.query_key_value.weight.dtype == torch.float16
    assert converted_layer.attention_normalization.weight.dtype == torch.float32
    with torch.no_grad():
        images = torch.randn(size=(2, 32, 8, 8), generator=torch.Generator().manual_seed(2)).cuda()
        half_precision_outputs = half_precision_model(images=images)
        assert half_precision_outputs.dtype == torch.float32
        assert torch.allclose(input=half_precision_outputs, other=inference_model(images=images), atol=3e-2)


def test_backbone_refuses_attention_blocks_it_cannot_build() -> None:
    """
    Verifies that the backbone refuses a starting block before ATTENTION_MINIMUM_STARTING_BLOCK or after its last
    block, a first attention block receiving more than MAXIMUM_GLOBAL_ATTENTION_TOKENS tokens, and attention channels
    that do not split into heads of 32 channels.
    """
    for attention_starting_block in [3, 6]:
        with pytest.raises(expected_exception=ValueError, match="'attention_starting_block'"):
            build_attention_backbone(skip_block_indices=[], attention_starting_block=attention_starting_block)

    # 1024 pixels give block 4 a 128x128 map, 16,384 tokens
    assert MAXIMUM_GLOBAL_ATTENTION_TOKENS == 4096
    with pytest.raises(expected_exception=ValueError, match="4096"):
        build_attention_backbone(skip_block_indices=[], input_image_size=1024)

    # 8 channels in an attention block
    with pytest.raises(expected_exception=ValueError, match="multiple of 32"):
        AttentionBlock(input_channels=8, output_channels=8, number_layers=1, input_size=4, add_pooling=True,
                       device=DEVICE, dtype=DTYPE)


def test_mask_token_replaces_the_hidden_tokens_of_an_attention_block() -> None:
    """
    Verifies the token masks of an attention block: the output with masks equals the output of the block on a map
    whose hidden positions hold the mask token, masks hiding nothing leave the output unchanged, and the gradient of
    the output reaches the mask token.
    """
    torch.manual_seed(seed=0)
    block = AttentionBlock(input_channels=32, output_channels=32, number_layers=2, input_size=4, add_pooling=False,
                           device=DEVICE, dtype=DTYPE)
    feature_map = torch.randn(size=(2, 32, 4, 4))
    mask_token = torch.randn(size=(32,), requires_grad=True)
    token_masks = torch.zeros(size=(2, 4, 4), dtype=torch.bool)
    token_masks[0, 1, 2] = True
    token_masks[1, 0, :] = True

    # Map whose hidden positions hold the mask token, the block having no channel projection
    replaced_map = torch.where(condition=token_masks.unsqueeze(dim=1), input=mask_token.detach().reshape(1, 32, 1, 1),
                               other=feature_map)
    masked_output = block.compute_layers(input_tensor=feature_map, token_masks=token_masks, mask_token=mask_token)
    unmasked_output = block.compute_layers(input_tensor=feature_map)

    assert torch.allclose(input=masked_output, other=block.compute_layers(input_tensor=replaced_map), atol=1e-6)
    assert not torch.allclose(input=masked_output, other=unmasked_output, atol=1e-3)
    assert torch.equal(block.compute_layers(input_tensor=feature_map, token_masks=torch.zeros_like(input=token_masks),
                                            mask_token=mask_token), unmasked_output)

    masked_output.sum().backward()
    assert mask_token.grad is not None and float(mask_token.grad.abs().sum()) > 0.0


def test_mask_token_enters_after_the_channel_projection() -> None:
    """
    Verifies that a block changing its channels replaces the hidden tokens after its 1x1 projection: the mask token
    has the output channels of the block, and the output does not depend on the input at the hidden positions.
    """
    torch.manual_seed(seed=0)
    block = AttentionBlock(input_channels=16, output_channels=32, number_layers=1, input_size=4, add_pooling=False,
                           device=DEVICE, dtype=DTYPE)
    feature_map = torch.randn(size=(1, 16, 4, 4))
    other_map = feature_map.clone()
    other_map[0, :, 2, 3] = 5.0
    mask_token = torch.randn(size=(32,))
    token_masks = torch.zeros(size=(1, 4, 4), dtype=torch.bool)
    token_masks[0, 2, 3] = True

    masked_output = block.compute_layers(input_tensor=feature_map, token_masks=token_masks, mask_token=mask_token)
    other_output = block.compute_layers(input_tensor=other_map, token_masks=token_masks, mask_token=mask_token)

    assert torch.allclose(input=masked_output, other=other_output, atol=1e-6)
    assert not torch.allclose(input=block.compute_layers(input_tensor=feature_map),
                              other=block.compute_layers(input_tensor=other_map), atol=1e-3)


def test_backbone_hides_the_masked_positions_from_its_first_attention_block() -> None:
    """
    Verifies the token masks of the backbone, given at the resolution of its final map: block 4 of the test backbone
    receives an 8x8 map and block 5 a 4x4 one, so a hidden position of the 4x4 final map hides the 2x2 tokens of
    block 4 that the pooling merges into it. The output equals the blocks run by hand with the enlarged masks, masks
    hiding nothing give the output without masks, and the mask token has the channels of block 4.
    """
    backbone = build_attention_backbone(skip_block_indices=[]).eval()
    images = torch.rand(size=(2, 3, 64, 64)) * 255.0
    mask_token = torch.randn(size=(backbone.get_mask_token_channels(),))
    token_masks = torch.zeros(size=(2, 4, 4), dtype=torch.bool)
    token_masks[0, 1, 2] = True
    token_masks[1, 3, 0] = True

    # Blocks run by hand, the masks enlarged to the 8x8 map of block 4
    with torch.no_grad():
        current_tensor = backbone.input_normalizer(input_tensor=images)
        for block in backbone.convolution_blocks[:3]:
            current_tensor = block(input_tensor=current_tensor)
        enlarged_masks = token_masks.repeat_interleave(repeats=2, dim=1).repeat_interleave(repeats=2, dim=2)
        current_tensor = backbone.convolution_blocks[3].apply_pooling(
            input_tensor=backbone.convolution_blocks[3].compute_layers(
                input_tensor=current_tensor, token_masks=enlarged_masks, mask_token=mask_token))
        expected_map = backbone.convolution_blocks[4](input_tensor=current_tensor)

        masked_map, _ = backbone(input_tensor=images, token_masks=token_masks, mask_token=mask_token)
        unmasked_map, _ = backbone(input_tensor=images)
        empty_masks_map, _ = backbone(input_tensor=images, token_masks=torch.zeros_like(input=token_masks),
                                      mask_token=mask_token)

    assert backbone.get_mask_token_channels() == 32
    assert enlarged_masks.shape == (2, 8, 8) and int(enlarged_masks.sum()) == 8
    assert torch.allclose(input=masked_map, other=expected_map, atol=1e-6)
    assert not torch.allclose(input=masked_map, other=unmasked_map, atol=1e-3)
    assert torch.equal(empty_masks_map, unmasked_map)


def test_token_masks_refuse_missing_token_wrong_shape_and_convolution_backbones() -> None:
    """
    Verifies the errors of the token masks: masks without the mask token, masks of another size than the map of the
    block, and masks given to a backbone without attention blocks, which also has no mask token size.
    """
    torch.manual_seed(seed=0)
    block = AttentionBlock(input_channels=32, output_channels=32, number_layers=1, input_size=4, add_pooling=False,
                           device=DEVICE, dtype=DTYPE)
    feature_map = torch.randn(size=(2, 32, 4, 4))
    with pytest.raises(ValueError, match="need the mask token"):
        block.compute_layers(input_tensor=feature_map, token_masks=torch.zeros(size=(2, 4, 4), dtype=torch.bool))
    with pytest.raises(ValueError, match=r"\(2, 4, 4\), got \(2, 2, 2\)"):
        block.compute_layers(input_tensor=feature_map, token_masks=torch.zeros(size=(2, 2, 2), dtype=torch.bool),
                             mask_token=torch.zeros(size=(32,)))

    # Backbone of convolution blocks only
    convolution_backbone = Backbone(
        input_channels=3, convolutions=TEST_CONVOLUTIONS,
        modules={**ATTENTION_MODULES, "attention_starting_block": None},
        last_max_pooling=False, normalization=TEST_NORMALIZATION, detection_convolution_block_indices=[4, 5],
        input_image_size=64, device=DEVICE, dtype=DTYPE, skip_block_indices=[])
    with pytest.raises(ValueError, match="attention_starting_block"):
        convolution_backbone(input_tensor=torch.zeros(size=(1, 3, 64, 64)),
                             token_masks=torch.zeros(size=(1, 4, 4), dtype=torch.bool),
                             mask_token=torch.zeros(size=(32,)))
    with pytest.raises(ValueError, match="attention_starting_block"):
        convolution_backbone.get_mask_token_channels()
