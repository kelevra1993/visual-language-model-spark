"""
Tests of the model of the self-supervised task, SelfSupervisedModel of
vision_training/models/self_supervised/self_supervised_model.py, and of InferenceEncoder, its exported version: the
sizes of the flattened representations and of the embeddings, the loss and batch metrics of Barlow Twins with second
views, and the L2 normalized representations of the encoder, which holds the backbone and the pooling only, the
projection head staying out of its exports. For the DINO method: its two prototype heads and its mask token in place
of the projection head, the targets of the teacher, the losses of the student reaching every parameter, the hidden
positions seen by the teacher only, the Gram loss, and the refused settings.
"""

import copy
import pytest
import torch

from torch.nn import functional as torch_functional

from vision_training.data.token_masks import draw_token_masks
from vision_training.models.self_supervised.inference_encoder import InferenceEncoder
from vision_training.models.self_supervised.self_supervised_model import SelfSupervisedModel
from tests.fixtures.configuration_fixtures import get_self_supervised_model_configuration

# Keys of the loss and of the batch metrics returned by the model with second views, for each method
METHOD_OUTPUT_KEYS = {"simclr": ["embeddings", "info_nce_loss", "positive_pair_accuracy",
                                 "embedding_standard_deviation"],
                      "barlow_twins": ["embeddings", "barlow_twins_loss", "cross_correlation_diagonal",
                                       "cross_correlation_off_diagonal", "embedding_standard_deviation"]}


def create_test_images(number_images: int) -> torch.Tensor:
    """
    Creates float BGR images in [0, 255] of random content at the 64 pixel input size of the test configuration.

    Args:
        number_images (int): The number of images of the batch.

    Returns:
        torch.Tensor: The [N, 3, 64, 64] images.
    """
    generator = torch.Generator().manual_seed(0)
    return torch.rand(size=(number_images, 3, 64, 64), generator=generator) * 255.0


@pytest.mark.parametrize(argnames=("global_pooling", "representation_size"), argvalues=[("flatten", 32 * 8 * 8)])
def test_model_gives_representations_and_embeddings(global_pooling: str, representation_size: int) -> None:
    """
    Verifies the outputs of the model without second views, as in the evaluation: the representation of every image
    (the 32 x 8 x 8 values of the final feature map flattened) and its embedding of 8.

    Args:
        global_pooling (str): The reduction of the final feature map.
        representation_size (int): The expected size of the representations.
    """
    configuration, device, dtype = get_self_supervised_model_configuration(method="simclr",
                                                                           global_pooling=global_pooling)
    model = SelfSupervisedModel(configuration=configuration, device=device, dtype=dtype).eval()
    assert model.representation_size == representation_size
    with torch.no_grad():
        outputs = model(input_tensor=create_test_images(number_images=3))
    assert sorted(outputs) == ["embeddings", "representations"]
    assert outputs["representations"].shape == (3, representation_size) and outputs["embeddings"].shape == (3, 8)


@pytest.mark.parametrize(argnames="method", argvalues=["barlow_twins"])
def test_model_computes_the_loss_of_its_method(method: str) -> None:
    """
    Verifies the outputs of the model with second views, as in training and validation: the embeddings of the first
    views, the loss of the method and its batch metrics, the loss training every parameter of the backbone and the
    projection head.

    Args:
        method (str): The self-supervised method.
    """
    configuration, device, dtype = get_self_supervised_model_configuration(method=method, global_pooling="average")
    model = SelfSupervisedModel(configuration=configuration, device=device, dtype=dtype).train()
    images = create_test_images(number_images=4)
    outputs = model(input_tensor=images, second_view_tensor=images.flip(dims=(3,)))
    assert sorted(outputs) == sorted(METHOD_OUTPUT_KEYS[method])
    assert outputs["embeddings"].shape == (4, 8)

    # The loss reaches the backbone and the projection head
    loss_key = "info_nce_loss" if method == "simclr" else "barlow_twins_loss"
    outputs[loss_key].backward()
    assert all(parameter.grad is not None for parameter in model.parameters() if parameter.requires_grad)


@pytest.mark.parametrize(argnames="global_pooling", argvalues=["average", "flatten"])
def test_inference_encoder_gives_the_normalized_representations(global_pooling: str) -> None:
    """
    Verifies that the exported encoder returns the L2 normalized representations of the model, the pooled (or
    flattened) final feature map before the projection head, the vectors compared by the k-nearest neighbour
    evaluation, and that it holds the weights of the backbone only, so that its exports leave out the projection head
    used by the training loss.

    Args:
        global_pooling (str): The reduction of the final feature map, "average" or "flatten".
    """
    configuration, device, dtype = get_self_supervised_model_configuration(method="simclr",
                                                                           global_pooling=global_pooling)
    model = SelfSupervisedModel(configuration=configuration, device=device, dtype=dtype).eval()
    encoder = InferenceEncoder(model=model).eval()
    images = create_test_images(number_images=3)
    with torch.no_grad():
        encoded_images = encoder(images=images)
        expected_representations = torch_functional.normalize(input=model(input_tensor=images)["representations"],
                                                              dim=1)
    assert encoder.representation_size == model.representation_size
    assert encoded_images.shape == (3, 32 if global_pooling == "average" else model.representation_size)
    assert torch.allclose(input=encoded_images, other=expected_representations)
    assert torch.allclose(input=encoded_images.norm(dim=1), other=torch.ones(size=(3,)))

    # The weights of the encoder are those of the backbone, without the projection head
    assert set(encoder.state_dict()) == {f"backbone.{tensor_name}" for tensor_name in model.backbone.state_dict()}


def build_dino_model() -> SelfSupervisedModel:
    """
    Builds the seeded DINO model of the test configuration: block 4 of the backbone an attention block giving an 8x8
    map of 32 channels at 64 pixels, heads of [16, 8] units and 24 prototypes.

    Returns:
        SelfSupervisedModel: The model, in training mode.
    """
    configuration, device, dtype = get_self_supervised_model_configuration(method="dino", global_pooling="average")
    torch.manual_seed(seed=0)
    return SelfSupervisedModel(configuration=configuration, device=device, dtype=dtype).train()


def create_dino_batch(number_images: int) -> tuple:
    """
    Creates the views and token masks of a DINO batch: two 64 pixel global views of every image, two 32 pixel local
    views, and the masks of the 8x8 final map of the global views, every view being masked so that the batch holds
    hidden positions.

    Args:
        number_images (int): The number of images of the batch.

    Returns:
        tuple: The [2N, 3, 64, 64] global views, the [2N, 3, 32, 32] local views and the [2N, 8, 8] token masks.
    """
    generator = torch.Generator().manual_seed(1)
    global_views = torch.rand(size=(2 * number_images, 3, 64, 64), generator=generator) * 255.0
    local_views = torch.rand(size=(2 * number_images, 3, 32, 32), generator=generator) * 255.0
    token_masks = torch.zeros(size=(2 * number_images, 8, 8), dtype=torch.bool)
    token_masks[:, 2:5, 1:6] = True
    token_masks[0] = False
    return global_views, local_views, token_masks


def test_dino_model_builds_prototype_heads_and_a_mask_token() -> None:
    """
    Verifies the parts of the DINO model: no projection head, a DINO head and an iBOT head of 24 prototypes on the 32
    channels of the final map, a mask token of the 32 channels of the first attention block starting at zero, the
    representations alone without second views, and an error for second views, whose losses need the teacher.
    """
    model = build_dino_model()
    images = create_test_images(number_images=3)

    assert model.projection_head is None
    assert model.dino_head.input_features == 32 and model.ibot_head.input_features == 32
    assert model.dino_head.number_prototypes == 24 and model.ibot_head.number_prototypes == 24
    assert model.mask_token.shape == (32,) and float(model.mask_token.detach().abs().sum()) == 0.0
    assert model.token_grid_size == 8
    assert list(model.get_size_components()) == ["Backbone", "DINO Head", "iBOT Head", "Total Model"]
    with torch.no_grad():
        outputs = model.eval()(input_tensor=images)
    assert list(outputs) == ["representations"] and outputs["representations"].shape == (3, 32)
    with pytest.raises(ValueError, match="compute_teacher_targets"):
        model(input_tensor=images, second_view_tensor=images)


def test_dino_teacher_gives_targets_for_both_views_and_the_hidden_positions() -> None:
    """
    Verifies the targets of the teacher: one distribution over the 24 prototypes for each of the two global views of
    every image and for every hidden position, each summing to 1, without gradient, and unchanged by the mask token,
    the teacher seeing the whole views, whose patch tokens it also returns for the Gram loss measured before the
    Gram anchoring starts.
    """
    teacher = build_dino_model().eval()
    global_views, _, token_masks = create_dino_batch(number_images=4)
    targets = teacher.compute_teacher_targets(global_views=global_views, token_masks=token_masks, temperature=0.07)
    with torch.no_grad():
        teacher.mask_token.fill_(value=3.0)
    targets_with_other_token = teacher.compute_teacher_targets(global_views=global_views, token_masks=token_masks,
                                                               temperature=0.07)

    assert targets["image_targets"].shape == (2, 4, 24)
    assert targets["patch_targets"].shape == (int(token_masks.sum()), 24)
    assert not targets["image_targets"].requires_grad and not targets["patch_targets"].requires_grad
    assert torch.allclose(input=targets["image_targets"].sum(dim=-1), other=torch.ones(size=(2, 4)), atol=1e-5)
    assert torch.allclose(input=targets["patch_targets"].sum(dim=-1),
                          other=torch.ones(size=(int(token_masks.sum()),)), atol=1e-5)
    assert torch.equal(targets["patch_targets"], targets_with_other_token["patch_targets"])

    # Patch tokens of the whole global views: every position of the 8x8 final map of the 8 views, 32 channels
    assert targets["patch_tokens"].shape == (8, 64, 32) and not targets["patch_tokens"].requires_grad
    assert torch.equal(targets["patch_tokens"], teacher.compute_tokens(images=global_views)[1])


def test_dino_student_losses_reach_every_parameter() -> None:
    """
    Verifies the losses of the student against the targets of a teacher, a copy of the model in evaluation mode: the
    DINO losses of the global and of the local views, the iBOT loss and the KoLeo regularizer are finite scalars, the
    standard deviation of the image tokens comes without gradient, and the sum of the losses gives a gradient to
    every parameter of the backbone and of both heads, the mask token included.
    """
    model = build_dino_model()
    teacher = copy.deepcopy(model).eval()
    global_views, local_views, token_masks = create_dino_batch(number_images=4)
    targets = teacher.compute_teacher_targets(global_views=global_views, token_masks=token_masks, temperature=0.07)
    outputs = model.compute_dino_losses(global_views=global_views, local_views=local_views, token_masks=token_masks,
                                        image_targets=targets["image_targets"],
                                        patch_targets=targets["patch_targets"])

    loss_keys = ["dino_global_loss", "ibot_loss", "koleo_loss", "dino_local_loss"]
    assert list(outputs) == loss_keys + ["image_token_standard_deviation"]
    assert all(outputs[loss_key].shape == () and bool(torch.isfinite(input=outputs[loss_key]))
               for loss_key in loss_keys)
    assert not outputs["image_token_standard_deviation"].requires_grad

    sum(outputs[loss_key] for loss_key in loss_keys).backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert float(model.mask_token.grad.abs().sum()) > 0.0


def test_dino_student_without_local_views_and_with_the_gram_teacher() -> None:
    """
    Verifies the optional losses of the student: without local views it gives no DINO loss of the local views, and
    with the patch tokens of a Gram teacher it gives the Gram loss, 0 when these are its own patch tokens on the same
    masked views and above 0 for those of another model. The Gram loss reaches the backbone when the student is
    trained on it and holds no gradient when it is only measured.
    """
    model = build_dino_model().eval()
    global_views, _, token_masks = create_dino_batch(number_images=3)
    targets = model.compute_teacher_targets(global_views=global_views, token_masks=token_masks, temperature=0.07)
    with torch.no_grad():
        own_patch_tokens = model.compute_tokens(images=global_views, token_masks=token_masks)[1]
        other_patch_tokens = model.compute_tokens(images=global_views.flip(dims=(3,)))[1]
        loss_arguments = {"global_views": global_views, "local_views": None, "token_masks": token_masks,
                          "image_targets": targets["image_targets"], "patch_targets": targets["patch_targets"]}
        outputs = model.compute_dino_losses(**loss_arguments)
        own_gram_outputs = model.compute_dino_losses(**loss_arguments, gram_patch_tokens=own_patch_tokens)
        other_gram_outputs = model.compute_dino_losses(**loss_arguments, gram_patch_tokens=other_patch_tokens)

    assert "dino_local_loss" not in outputs and "gram_loss" not in outputs
    assert own_patch_tokens.shape == (6, 64, 32)
    assert float(own_gram_outputs["gram_loss"]) == pytest.approx(expected=0.0, abs=1e-10)
    assert float(other_gram_outputs["gram_loss"]) > 1e-4

    # With gradients: a trained Gram loss reaches the backbone, a measured one is cut from it at the same value
    trained_loss = model.compute_dino_losses(**loss_arguments, gram_patch_tokens=other_patch_tokens)["gram_loss"]
    measured_loss = model.compute_dino_losses(**loss_arguments, gram_patch_tokens=other_patch_tokens,
                                              train_gram_loss=False)["gram_loss"]
    assert trained_loss.requires_grad and not measured_loss.requires_grad
    assert float(measured_loss) == pytest.approx(expected=float(trained_loss.detach()), rel=1e-6)
    trained_loss.backward()
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0
               for parameter in model.backbone.parameters())


def test_dino_student_does_not_see_the_hidden_positions() -> None:
    """
    Verifies that the token masks hide the positions from the student: its iBOT loss changes with the value of the
    mask token, which stands at the hidden positions, while masks hiding nothing leave its patch tokens those of the
    whole views.
    """
    model = build_dino_model().eval()
    global_views, _, token_masks = create_dino_batch(number_images=3)
    targets = model.compute_teacher_targets(global_views=global_views, token_masks=token_masks, temperature=0.07)
    loss_arguments = {"global_views": global_views, "local_views": None, "token_masks": token_masks,
                      "image_targets": targets["image_targets"], "patch_targets": targets["patch_targets"]}
    with torch.no_grad():
        first_loss = model.compute_dino_losses(**loss_arguments)["ibot_loss"]
        whole_tokens = model.compute_tokens(images=global_views)[1]
        unmasked_tokens = model.compute_tokens(images=global_views, token_masks=torch.zeros_like(input=token_masks))[1]
        model.mask_token.fill_(value=2.0)
        second_loss = model.compute_dino_losses(**loss_arguments)["ibot_loss"]

    assert float(first_loss) != pytest.approx(expected=float(second_loss), abs=1e-4)
    assert torch.equal(whole_tokens, unmasked_tokens)


def test_dino_model_takes_the_masks_of_the_trainer() -> None:
    """
    Verifies the model on the masks the trainer draws for the 8x8 final map (draw_token_masks): half of the views
    masked, the losses finite.
    """
    model = build_dino_model()
    global_views, local_views, _ = create_dino_batch(number_images=4)
    token_masks = draw_token_masks(number_views=8, grid_height=8, grid_width=8)
    targets = copy.deepcopy(model).eval().compute_teacher_targets(global_views=global_views, token_masks=token_masks,
                                                                  temperature=0.04)
    outputs = model.compute_dino_losses(global_views=global_views, local_views=local_views, token_masks=token_masks,
                                        image_targets=targets["image_targets"],
                                        patch_targets=targets["patch_targets"])

    assert int(token_masks.flatten(start_dim=1).any(dim=1).sum()) == 4
    assert all(bool(torch.isfinite(input=value)) for value in outputs.values())


def test_dino_gradient_clipping_groups_cover_every_parameter_once() -> None:
    """
    Verifies the groups of parameters clipped together, the backbone with the mask token and each head: every
    parameter of the model belongs to exactly one group, and the prototype layers are those of the two heads.
    """
    model = build_dino_model()
    clipping_groups = model.list_gradient_clipping_groups()
    grouped_identifiers = [id(parameter) for group in clipping_groups for parameter in group]

    assert len(clipping_groups) == 3
    assert sorted(grouped_identifiers) == sorted(id(parameter) for parameter in model.parameters())
    assert any(parameter is model.mask_token for parameter in clipping_groups[0])
    prototype_parameters = model.list_prototype_parameters()
    expected_parameters = [model.dino_head.prototype_layer.weight, model.dino_head.prototype_scale,
                           model.ibot_head.prototype_layer.weight, model.ibot_head.prototype_scale]
    assert len(prototype_parameters) == len(expected_parameters)
    assert all(parameter is expected for parameter, expected in zip(prototype_parameters, expected_parameters))


def test_dino_model_refuses_a_flattened_map_and_a_backbone_without_attention() -> None:
    """
    Verifies the settings the DINO method refuses: a flattened final feature map, whose size changes between the
    global and the local views, and a backbone without attention blocks, which has no place for the mask token.
    """
    configuration, device, dtype = get_self_supervised_model_configuration(method="dino", global_pooling="flatten")
    with pytest.raises(ValueError, match="flatten"):
        SelfSupervisedModel(configuration=configuration, device=device, dtype=dtype)

    configuration, device, dtype = get_self_supervised_model_configuration(method="dino", global_pooling="average")
    configuration["Backbone"]["modules"]["attention_starting_block"] = None
    with pytest.raises(ValueError, match="attention_starting_block"):
        SelfSupervisedModel(configuration=configuration, device=device, dtype=dtype)
