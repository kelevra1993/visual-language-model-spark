"""
Tests of the losses of the LeJEPA method of the self-supervised task (vision_training/losses/self_supervised_losses.py),
which the self-supervised model computes on the embeddings its head gives to the views of a batch: the prediction loss
against a loop over the images and the views, with its centre left in the gradients, the SIGReg loss against the
Epps-Pulley test written from its formula with complex numbers, near 1 on Gaussian embeddings and growing with the
batch on collapsed ones, its random directions drawn from the seed alone, and both losses in float32 under the bfloat16
autocast of mixed precision.
"""

import pytest
import torch

from vision_training.losses.self_supervised_losses import (SIGREG_MAXIMUM_POINT, SIGREG_NUMBER_POINTS,
                                                           compute_prediction_loss, compute_sigreg_loss,
                                                           draw_sigreg_directions)


def compute_reference_sigreg(embeddings: torch.Tensor, directions: torch.Tensor) -> float:
    """
    SIGReg loss written from the formula of the LeJEPA paper, in float64 with complex numbers: for every view and every
    direction, the N projected values give the empirical characteristic function, the mean of exp(i t x), at points t
    spread over the negative and the positive half lines; its squared distance to exp(-t^2 / 2), weighted by
    exp(-t^2 / 2), is integrated over the points by the trapezoid rule and multiplied by N.

    Args:
        embeddings (torch.Tensor): The [V, N, K] embeddings of the V views of N images.
        directions (torch.Tensor): The [K, M] directions, every column of norm 1.

    Returns:
        float: The mean of the test over the views and the directions.
    """
    points = torch.linspace(start=-SIGREG_MAXIMUM_POINT, end=SIGREG_MAXIMUM_POINT, steps=2 * SIGREG_NUMBER_POINTS - 1,
                            dtype=torch.float64)
    target_function = torch.exp(input=-0.5 * points.square())
    statistics = []
    for view_embeddings in embeddings.double():
        for direction in directions.double().T:
            projected_values = view_embeddings @ direction
            characteristic_function = torch.exp(input=1j * projected_values[:, None] * points[None, :]).mean(dim=0)
            weighted_errors = (characteristic_function - target_function).abs().square() * target_function
            statistics.append(float(torch.trapezoid(y=weighted_errors, x=points)) * len(projected_values))
    return sum(statistics) / len(statistics)


@pytest.mark.parametrize("number_global_views", [1, 2, 4])
def test_prediction_loss_matches_the_loop_over_images_and_views(number_global_views: int) -> None:
    """
    The prediction loss equals the mean, over the views, the images and the values, of the squared difference between
    an embedding and the mean embedding of the global views of its image.

    Args:
        number_global_views (int): The number of views averaged into the centre of an image.
    """
    generator = torch.Generator().manual_seed(0)
    embeddings = torch.randn(size=(4, 5, 3), generator=generator)

    expected_terms = []
    for image_index in range(5):
        centre = sum(embeddings[view_index, image_index] for view_index in range(number_global_views))
        centre = centre / number_global_views
        for view_index in range(4):
            expected_terms.extend(((embeddings[view_index, image_index] - centre) ** 2).tolist())
    expected_loss = sum(expected_terms) / len(expected_terms)

    loss = compute_prediction_loss(embeddings=embeddings, number_global_views=number_global_views)
    assert float(loss) == pytest.approx(expected_loss, rel=1e-5)


def test_prediction_loss_is_zero_for_equal_views_and_trains_the_centre() -> None:
    """
    Views of an image sharing one embedding give a loss of 0, whatever the images, and the centre stays in the
    gradients: two equal global views receive the gradient of a local view away from them, pulled towards it, which a
    centre cut from the gradients would leave at 0.
    """
    generator = torch.Generator().manual_seed(1)
    image_embeddings = torch.randn(size=(1, 6, 4), generator=generator)
    assert float(compute_prediction_loss(embeddings=image_embeddings.expand(3, 6, 4), number_global_views=2)) == 0.0

    # Two equal global views and a local view one unit away on every value
    embeddings = torch.cat(tensors=[image_embeddings, image_embeddings, image_embeddings + 1.0],
                           dim=0).requires_grad_(requires_grad=True)
    loss = compute_prediction_loss(embeddings=embeddings, number_global_views=2)
    loss.backward()
    assert float(loss.detach()) == pytest.approx(1.0 / 3.0, rel=1e-5)

    # d loss / d global value = 2 * (centre - local) / (V * N * K) through the centre, shared by the two global views
    expected_global_gradient = 2.0 * (-1.0) * 0.5 / (3 * 6 * 4)
    assert torch.allclose(input=embeddings.grad[:2], other=torch.full(size=(2, 6, 4),
                                                                      fill_value=expected_global_gradient), atol=1e-7)
    assert torch.allclose(input=embeddings.grad[2], other=-2.0 * embeddings.grad[0], atol=1e-7)


@pytest.mark.parametrize("number_global_views", [0, 4])
def test_prediction_loss_refuses_a_wrong_number_of_global_views(number_global_views: int) -> None:
    """
    A centre averaged over no view, or over more views than given, is refused.

    Args:
        number_global_views (int): The refused number of global views.
    """
    with pytest.raises(ValueError, match="between 1 and the 3 view"):
        compute_prediction_loss(embeddings=torch.zeros(size=(3, 2, 4)), number_global_views=number_global_views)


@pytest.mark.parametrize("number_views", [1, 3])
def test_sigreg_loss_matches_the_test_written_from_its_formula(number_views: int) -> None:
    """
    The SIGReg loss, computed on the positive points with doubled weights and with cosines and sines, equals the
    Epps-Pulley test written with complex numbers over the negative and the positive points, for embeddings near the
    Gaussian law and for embeddings far from it.

    Args:
        number_views (int): The number of views of every image.
    """
    generator = torch.Generator().manual_seed(2)
    gaussian_embeddings = torch.randn(size=(number_views, 12, 6), generator=generator)
    far_embeddings = 3.0 * gaussian_embeddings + 2.0
    directions = draw_sigreg_directions(embedding_size=6, seed=7, device=torch.device("cpu"), number_directions=9)

    for embeddings in [gaussian_embeddings, far_embeddings]:
        loss = compute_sigreg_loss(embeddings=embeddings, seed=7, number_directions=9)
        assert float(loss) == pytest.approx(compute_reference_sigreg(embeddings=embeddings, directions=directions),
                                            rel=1e-4)


def test_sigreg_loss_is_near_one_for_gaussian_embeddings_and_grows_with_a_collapse() -> None:
    """
    Embeddings drawn from the Gaussian law give a loss near 1 whatever the batch size. Collapsed embeddings, every
    image at zero, at one common vector or spread over 8 of their 128 values only, give a much larger loss, which
    doubles when the batch doubles: this is what keeps a LeJEPA run from collapsing.
    """
    generator = torch.Generator().manual_seed(3)
    common_vector = torch.randn(size=(1, 1, 128), generator=generator)
    losses = {}
    for number_images in [64, 128]:
        few_values = torch.zeros(size=(1, number_images, 128))
        few_values[..., :8] = torch.randn(size=(1, number_images, 8), generator=generator)
        candidates = {"gaussian": torch.randn(size=(1, number_images, 128), generator=generator),
                      "zero": torch.zeros(size=(1, number_images, 128)),
                      "common": common_vector.expand(1, number_images, 128), "few_values": few_values}
        losses[number_images] = {name: float(compute_sigreg_loss(embeddings=embeddings, seed=11))
                                 for name, embeddings in candidates.items()}

    for number_images in [64, 128]:
        assert 0.7 < losses[number_images]["gaussian"] < 1.5
    assert losses[64]["zero"] > 20.0 and losses[64]["common"] > 20.0 and losses[64]["few_values"] > 15.0

    # The test of embeddings shared by every image does not depend on their number, so the loss is proportional to it
    assert losses[128]["zero"] == pytest.approx(2.0 * losses[64]["zero"], rel=1e-4)
    assert losses[128]["common"] == pytest.approx(2.0 * losses[64]["common"], rel=1e-4)
    assert losses[128]["few_values"] > 1.5 * losses[64]["few_values"]


def test_sigreg_directions_only_depend_on_the_seed() -> None:
    """
    The directions have a norm of 1, are the same for the same seed and differ for another one, and their draw leaves
    the random generator of the training untouched.
    """
    device = torch.device("cpu")
    directions = draw_sigreg_directions(embedding_size=16, seed=5, device=device, number_directions=32)
    assert directions.shape == (16, 32) and directions.dtype == torch.float32
    assert torch.allclose(input=directions.norm(dim=0), other=torch.ones(32), atol=1e-5)
    assert torch.equal(directions, draw_sigreg_directions(embedding_size=16, seed=5, device=device,
                                                          number_directions=32))
    assert not torch.equal(directions, draw_sigreg_directions(embedding_size=16, seed=6, device=device,
                                                              number_directions=32))

    # Same next draw of the global generator with and without a draw of directions in between
    torch.manual_seed(seed=0)
    expected_draw = torch.rand(size=(3,))
    torch.manual_seed(seed=0)
    draw_sigreg_directions(embedding_size=16, seed=5, device=device)
    assert torch.equal(torch.rand(size=(3,)), expected_draw)

    # The loss reads its directions from its seed
    embeddings = torch.randn(size=(2, 8, 16), generator=torch.Generator().manual_seed(4))
    first_loss = compute_sigreg_loss(embeddings=embeddings, seed=5, number_directions=32)
    assert float(first_loss) == float(compute_sigreg_loss(embeddings=embeddings, seed=5, number_directions=32))
    assert float(first_loss) != float(compute_sigreg_loss(embeddings=embeddings, seed=6, number_directions=32))


def test_sigreg_gradients_spread_collapsed_embeddings() -> None:
    """
    Following the gradients of the SIGReg loss alone, embeddings that start almost equal spread: the loss falls
    several times and the standard deviation of their values rises towards 1, the one of the Gaussian law.
    """
    generator = torch.Generator().manual_seed(5)
    embeddings = (0.01 * torch.randn(size=(1, 64, 8), generator=generator)).requires_grad_(requires_grad=True)
    optimizer = torch.optim.Adam(params=[embeddings], lr=0.05)
    starting_loss = float(compute_sigreg_loss(embeddings=embeddings.detach(), seed=0, number_directions=64))

    for step in range(1, 151):
        optimizer.zero_grad()
        compute_sigreg_loss(embeddings=embeddings, seed=step, number_directions=64).backward()
        optimizer.step()

    final_loss = float(compute_sigreg_loss(embeddings=embeddings.detach(), seed=0, number_directions=64))
    assert final_loss < 0.2 * starting_loss
    assert 0.6 < float(embeddings.detach().std(dim=1).mean()) < 1.4


def test_lejepa_losses_stay_in_float32_under_bfloat16_autocast() -> None:
    """
    Under the bfloat16 autocast of mixed precision, both losses are computed in float32 from bfloat16 embeddings, close
    to their values on the same embeddings in float32.
    """
    generator = torch.Generator().manual_seed(6)
    embeddings = torch.randn(size=(3, 16, 8), generator=generator).to(dtype=torch.bfloat16)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        prediction_loss = compute_prediction_loss(embeddings=embeddings, number_global_views=2)
        sigreg_loss = compute_sigreg_loss(embeddings=embeddings, seed=1, number_directions=32)

    assert prediction_loss.dtype == torch.float32 and sigreg_loss.dtype == torch.float32
    assert float(prediction_loss) == pytest.approx(
        float(compute_prediction_loss(embeddings=embeddings.float(), number_global_views=2)), rel=1e-6)
    assert float(sigreg_loss) == pytest.approx(
        float(compute_sigreg_loss(embeddings=embeddings.float(), seed=1, number_directions=32)), rel=1e-6)
