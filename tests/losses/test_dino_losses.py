"""
Tests of the losses of the DINO method of the self-supervised task (vision_training/losses/self_supervised_losses.py),
which the self-supervised model computes on the prototype scores of its student against the targets of its teacher:
the Sinkhorn-Knopp targets against the normalization written by hand from DINOv2 and on scores that would overflow,
the DINO loss and the iBOT loss against loops over the images, views and tokens, the KoLeo regularizer against a loop
over the nearest neighbours, the Gram anchoring loss of DINOv3 against a loop over the images, and every loss in
float32 under the bfloat16 autocast of mixed precision.
"""

import math
import pytest
import torch

from torch.nn import functional as torch_functional

from vision_training.losses.self_supervised_losses import (DINO_STUDENT_TEMPERATURE, KOLEO_EPSILON,
                                                           compute_dino_loss, compute_gram_loss, compute_ibot_loss,
                                                           compute_koleo_loss, compute_patch_similarities,
                                                           compute_sinkhorn_knopp_targets)


def compute_reference_sinkhorn_knopp(teacher_logits: torch.Tensor, temperature: float,
                                     number_iterations: int) -> torch.Tensor:
    """
    Sinkhorn-Knopp normalization written as in DINOv2, on the exponential of the scores in float64: the matrix is
    divided by its sum, then normalized in turn over the tokens (every prototype weighing 1 / K) and over the
    prototypes (every token weighing 1 / N), and multiplied by N at the end.

    Args:
        teacher_logits (torch.Tensor): The [N, K] prototype scores of the teacher.
        temperature (float): The teacher temperature.
        number_iterations (int): The number of normalizations.

    Returns:
        torch.Tensor: The [N, K] float64 targets.
    """
    assignments = torch.exp(input=teacher_logits.double() / temperature).T
    number_prototypes, number_tokens = assignments.shape
    assignments = assignments / assignments.sum()
    for _ in range(number_iterations):
        assignments = assignments / assignments.sum(dim=1, keepdim=True) / number_prototypes
        assignments = assignments / assignments.sum(dim=0, keepdim=True) / number_tokens
    return (assignments * number_tokens).T


@pytest.mark.parametrize("number_iterations", [1, 3])
def test_sinkhorn_knopp_targets_match_the_normalization_written_by_hand(number_iterations: int) -> None:
    """
    The targets computed on the logarithms equal the normalization of DINOv2 written on the exponentials.

    Args:
        number_iterations (int): The number of normalizations.
    """
    generator = torch.Generator().manual_seed(0)
    teacher_logits = torch.randn(size=(12, 7), generator=generator)

    targets = compute_sinkhorn_knopp_targets(teacher_logits=teacher_logits, temperature=0.07,
                                             number_iterations=number_iterations)
    expected_targets = compute_reference_sinkhorn_knopp(teacher_logits=teacher_logits, temperature=0.07,
                                                        number_iterations=number_iterations)

    assert targets.dtype == torch.float32
    assert not targets.requires_grad
    assert torch.allclose(input=targets.double(), other=expected_targets, atol=1e-6)


def test_sinkhorn_knopp_targets_sum_to_one_and_spread_over_the_prototypes() -> None:
    """
    The targets of every token sum to 1, and the batch is spread over the prototypes: a teacher that scores one
    prototype far above the others for every token, the collapse a plain softmax would follow, still gives every
    prototype a share of the batch close to the even share N / K.
    """
    generator = torch.Generator().manual_seed(1)
    teacher_logits = torch.randn(size=(64, 8), generator=generator) * 0.01
    teacher_logits[:, 0] += 0.5

    targets = compute_sinkhorn_knopp_targets(teacher_logits=teacher_logits, temperature=0.07)
    softmax_targets = torch.softmax(input=teacher_logits / 0.07, dim=1)

    assert torch.allclose(input=targets.sum(dim=1), other=torch.ones(64), atol=1e-5)
    assert float(softmax_targets.sum(dim=0)[0]) > 60.0
    assert torch.allclose(input=targets.sum(dim=0), other=torch.full(size=(8,), fill_value=8.0), rtol=0.05)


def test_sinkhorn_knopp_targets_stay_finite_on_large_scores() -> None:
    """
    Scores whose exponential overflows float32 (1,000 at a temperature of 0.04) still give finite targets summing
    to 1, the normalization being computed on the logarithms.
    """
    generator = torch.Generator().manual_seed(2)
    teacher_logits = torch.randn(size=(6, 5), generator=generator) * 1000.0

    targets = compute_sinkhorn_knopp_targets(teacher_logits=teacher_logits, temperature=0.04)

    assert torch.isinf(input=torch.exp(input=teacher_logits / 0.04)).any()
    assert torch.isfinite(input=targets).all()
    assert torch.allclose(input=targets.sum(dim=1), other=torch.ones(6), atol=1e-5)


def test_sinkhorn_knopp_targets_of_an_empty_batch_and_without_iteration() -> None:
    """
    A batch without token, as the hidden tokens of a batch whose views are all unmasked, gives empty targets, and a
    number of iterations below 1 raises an error.
    """
    targets = compute_sinkhorn_knopp_targets(teacher_logits=torch.zeros(size=(0, 5)), temperature=0.07)
    assert targets.shape == (0, 5)

    with pytest.raises(ValueError, match="at least 1 iteration"):
        compute_sinkhorn_knopp_targets(teacher_logits=torch.zeros(size=(4, 5)), temperature=0.07, number_iterations=0)


@pytest.mark.parametrize("number_student_views, ignore_same_view", [(2, True), (2, False), (5, False)])
def test_dino_loss_matches_the_loop_over_images_and_views(number_student_views: int, ignore_same_view: bool) -> None:
    """
    The DINO loss equals the loop of DINOv2: for every image, every student view and every teacher view, the
    cross-entropy between the teacher targets and the softmax of the student scores divided by the student
    temperature, the pairs of the same view being skipped when asked, divided by the number of terms.

    Args:
        number_student_views (int): The number of student views, 2 global or 5 local ones.
        ignore_same_view (bool): True to skip the pairs of a view with itself.
    """
    generator = torch.Generator().manual_seed(3)
    student_logits = torch.randn(size=(number_student_views, 4, 6), generator=generator)
    teacher_targets = torch.softmax(input=torch.randn(size=(2, 4, 6), generator=generator), dim=-1)

    # Loop over the images, the student views and the teacher views
    expected_loss, number_terms = 0.0, 0
    for image_index in range(4):
        for student_view_index in range(number_student_views):
            for teacher_view_index in range(2):
                if ignore_same_view and student_view_index == teacher_view_index:
                    continue
                student_logarithms = torch.log_softmax(
                    input=student_logits[student_view_index, image_index] / DINO_STUDENT_TEMPERATURE, dim=0)
                expected_loss += float(-(teacher_targets[teacher_view_index, image_index] * student_logarithms).sum())
                number_terms += 1

    loss = compute_dino_loss(student_logits=student_logits, teacher_targets=teacher_targets,
                             ignore_same_view=ignore_same_view)
    assert float(loss) == pytest.approx(expected=expected_loss / number_terms, rel=1e-5)


def test_dino_loss_is_lowest_when_the_student_gives_the_teacher_targets() -> None:
    """
    A student whose distribution is the teacher targets gives the entropy of the targets, the lowest value of the
    loss, and a student with random scores gives more.
    """
    generator = torch.Generator().manual_seed(4)
    teacher_targets = torch.softmax(input=torch.randn(size=(1, 8, 6), generator=generator), dim=-1)
    matching_logits = torch.log(input=teacher_targets) * DINO_STUDENT_TEMPERATURE
    random_logits = torch.randn(size=(1, 8, 6), generator=generator)

    matching_loss = compute_dino_loss(student_logits=matching_logits, teacher_targets=teacher_targets,
                                      ignore_same_view=False)
    random_loss = compute_dino_loss(student_logits=random_logits, teacher_targets=teacher_targets,
                                    ignore_same_view=False)
    target_entropy = -(teacher_targets * torch.log(input=teacher_targets)).sum(dim=-1).mean()

    assert float(matching_loss) == pytest.approx(expected=float(target_entropy), rel=1e-5)
    assert float(random_loss) > float(matching_loss)


def test_dino_loss_refuses_a_single_view_compared_with_itself() -> None:
    """
    One student view and one teacher view with the same views left out leave no pair, which raises an error.
    """
    with pytest.raises(ValueError, match="pair of different views"):
        compute_dino_loss(student_logits=torch.zeros(size=(1, 2, 3)),
                          teacher_targets=torch.full(size=(1, 2, 3), fill_value=1.0 / 3.0), ignore_same_view=True)


def test_ibot_loss_matches_the_loop_over_views_and_tokens() -> None:
    """
    The iBOT loss equals the loop of DINOv2: for every view, the mean over its hidden tokens of the cross-entropy
    between the teacher targets and the softmax of the student scores, summed over the views and divided by the number
    of views, the unmasked view counting in that number.
    """
    generator = torch.Generator().manual_seed(5)
    token_masks = torch.tensor(data=[[[True, False], [True, True]], [[False, False], [False, False]],
                                     [[False, True], [False, False]]])
    number_hidden_tokens = int(token_masks.sum())
    student_logits = torch.randn(size=(number_hidden_tokens, 6), generator=generator)
    teacher_targets = torch.softmax(input=torch.randn(size=(number_hidden_tokens, 6), generator=generator), dim=-1)

    # Loop over the views, the hidden tokens being in the order of the flattened masks
    expected_loss, token_index = 0.0, 0
    for view_mask in token_masks.flatten(start_dim=1):
        view_losses = []
        for _ in range(int(view_mask.sum())):
            student_logarithms = torch.log_softmax(input=student_logits[token_index] / DINO_STUDENT_TEMPERATURE,
                                                   dim=0)
            view_losses.append(float(-(teacher_targets[token_index] * student_logarithms).sum()))
            token_index += 1
        if view_losses:
            expected_loss += sum(view_losses) / len(view_losses)

    loss = compute_ibot_loss(student_logits=student_logits, teacher_targets=teacher_targets, token_masks=token_masks)
    assert float(loss) == pytest.approx(expected=expected_loss / 3, rel=1e-5)


def test_ibot_loss_without_hidden_token_and_with_wrong_count() -> None:
    """
    A batch whose views are all unmasked gives a loss of 0 that still carries a gradient path, and masks that do not
    hide as many tokens as there are student scores raise an error naming both counts.
    """
    student_logits = torch.zeros(size=(0, 6), requires_grad=True)
    loss = compute_ibot_loss(student_logits=student_logits, teacher_targets=torch.zeros(size=(0, 6)),
                             token_masks=torch.zeros(size=(2, 2, 2), dtype=torch.bool))
    assert float(loss.detach()) == 0.0
    loss.backward()

    with pytest.raises(ValueError, match="hide 1 tokens while the student gives the scores of 3"):
        compute_ibot_loss(student_logits=torch.zeros(size=(3, 6)), teacher_targets=torch.zeros(size=(3, 6)),
                          token_masks=torch.tensor(data=[[True, False, False, False]]))


def test_koleo_loss_matches_the_loop_over_nearest_neighbours() -> None:
    """
    The KoLeo regularizer equals the loop of its definition: every embedding is L2 normalized, its nearest other
    embedding is found, and minus the logarithm of their distance is averaged over the batch.
    """
    generator = torch.Generator().manual_seed(6)
    embeddings = torch.randn(size=(7, 5), generator=generator)

    normalized_embeddings = torch_functional.normalize(input=embeddings, dim=1)
    expected_terms = []
    for embedding_index in range(7):
        distances = [float((normalized_embeddings[embedding_index] - normalized_embeddings[other_index]).norm())
                     for other_index in range(7) if other_index != embedding_index]
        expected_terms.append(-math.log(min(distances) + KOLEO_EPSILON))

    loss = compute_koleo_loss(embeddings=embeddings)
    assert float(loss) == pytest.approx(expected=sum(expected_terms) / 7, rel=1e-4)


def test_koleo_loss_pushes_nearest_neighbours_apart() -> None:
    """
    A gradient step on the KoLeo regularizer moves two close embeddings away from each other, and a batch of a single
    image, which has no neighbour, gives a loss of 0.
    """
    embeddings = torch.tensor(data=[[1.0, 0.0], [0.99, 0.1], [-1.0, 0.2]], requires_grad=True)
    loss = compute_koleo_loss(embeddings=embeddings)
    loss.backward()
    moved_embeddings = torch_functional.normalize(input=(embeddings - 0.05 * embeddings.grad).detach(), dim=1)
    starting_embeddings = torch_functional.normalize(input=embeddings.detach(), dim=1)

    assert float((moved_embeddings[0] - moved_embeddings[1]).norm()) > float(
        (starting_embeddings[0] - starting_embeddings[1]).norm())
    assert float(compute_koleo_loss(embeddings=torch.ones(size=(1, 4)))) == 0.0


def test_gram_loss_matches_the_loop_over_images() -> None:
    """
    The Gram loss equals the loop of its definition: for every image, the cosine similarities of every pair of patch
    tokens of the student and of the Gram teacher, and the mean of their squared differences over the pairs and the
    images.
    """
    generator = torch.Generator().manual_seed(7)
    student_tokens = torch.randn(size=(3, 6, 4), generator=generator)
    teacher_tokens = torch.randn(size=(3, 6, 4), generator=generator)

    squared_differences = []
    for image_index in range(3):
        for first_token_index in range(6):
            for second_token_index in range(6):
                student_similarity = torch_functional.cosine_similarity(
                    x1=student_tokens[image_index, first_token_index],
                    x2=student_tokens[image_index, second_token_index], dim=0)
                teacher_similarity = torch_functional.cosine_similarity(
                    x1=teacher_tokens[image_index, first_token_index],
                    x2=teacher_tokens[image_index, second_token_index], dim=0)
                squared_differences.append(float(student_similarity - teacher_similarity) ** 2)

    loss = compute_gram_loss(student_patch_tokens=student_tokens, teacher_patch_tokens=teacher_tokens)
    assert float(loss) == pytest.approx(expected=sum(squared_differences) / len(squared_differences), rel=1e-5)


def test_gram_loss_only_reads_the_similarities_between_patches() -> None:
    """
    The Gram loss is 0 when the student tokens are those of the Gram teacher, and stays 0 when the student tokens are
    scaled or rotated in their feature space, since the similarities between the patches of an image are unchanged:
    the loss constrains the structure of the patch tokens, not their values. Other student tokens give a loss above 0
    whose gradient only reaches the student.
    """
    generator = torch.Generator().manual_seed(8)
    teacher_tokens = torch.randn(size=(2, 5, 4), generator=generator, requires_grad=True)
    rotation, _ = torch.linalg.qr(torch.randn(size=(4, 4), generator=generator))
    rotated_student_tokens = (teacher_tokens.detach() @ rotation) * 3.0
    other_student_tokens = torch.randn(size=(2, 5, 4), generator=generator, requires_grad=True)

    assert float(compute_gram_loss(student_patch_tokens=teacher_tokens.detach(),
                                   teacher_patch_tokens=teacher_tokens)) == pytest.approx(expected=0.0, abs=1e-10)
    assert float(compute_gram_loss(student_patch_tokens=rotated_student_tokens,
                                   teacher_patch_tokens=teacher_tokens)) == pytest.approx(expected=0.0, abs=1e-10)

    loss = compute_gram_loss(student_patch_tokens=other_student_tokens, teacher_patch_tokens=teacher_tokens)
    loss.backward()
    assert float(loss.detach()) > 0.01
    assert other_student_tokens.grad is not None and float(other_student_tokens.grad.abs().sum()) > 0.0
    assert teacher_tokens.grad is None


def test_gram_loss_refuses_tokens_of_different_shapes() -> None:
    """
    A student and a Gram teacher giving different numbers of patch tokens raise an error naming both shapes.
    """
    with pytest.raises(ValueError, match=r"\(2, 4, 3\).*\(2, 16, 3\)"):
        compute_gram_loss(student_patch_tokens=torch.zeros(size=(2, 4, 3)),
                          teacher_patch_tokens=torch.zeros(size=(2, 16, 3)))


def test_patch_similarities_are_cosine_similarities() -> None:
    """
    The patch similarities of an image are 1 on the diagonal, symmetric and within [-1, 1].
    """
    generator = torch.Generator().manual_seed(9)
    similarities = compute_patch_similarities(patch_tokens=torch.randn(size=(2, 6, 4), generator=generator))

    assert similarities.shape == (2, 6, 6)
    assert torch.allclose(input=torch.diagonal(input=similarities, dim1=1, dim2=2), other=torch.ones(2, 6), atol=1e-5)
    assert torch.allclose(input=similarities, other=similarities.transpose(1, 2), atol=1e-6)
    assert float(similarities.abs().max()) <= 1.0 + 1e-5


def test_dino_losses_stay_in_float32_under_bfloat16_autocast() -> None:
    """
    Under the bfloat16 autocast of mixed precision, every loss of the DINO method and the Sinkhorn-Knopp targets are
    computed in float32 from bfloat16 inputs.
    """
    generator = torch.Generator().manual_seed(10)
    student_logits = torch.randn(size=(2, 4, 6), generator=generator).to(dtype=torch.bfloat16)
    teacher_logits = torch.randn(size=(8, 6), generator=generator).to(dtype=torch.bfloat16)
    patch_tokens = torch.randn(size=(2, 4, 6), generator=generator).to(dtype=torch.bfloat16)
    token_masks = torch.tensor(data=[[True, True, False, False], [False, True, False, False]])

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        targets = compute_sinkhorn_knopp_targets(teacher_logits=teacher_logits, temperature=0.07)
        losses = [
            compute_dino_loss(student_logits=student_logits, teacher_targets=targets.reshape(2, 4, 6),
                              ignore_same_view=True),
            compute_ibot_loss(student_logits=student_logits.reshape(8, 6)[:3], teacher_targets=targets[:3],
                              token_masks=token_masks),
            compute_koleo_loss(embeddings=teacher_logits),
            compute_gram_loss(student_patch_tokens=patch_tokens, teacher_patch_tokens=patch_tokens.flip(dims=[1]))]

    assert targets.dtype == torch.float32
    assert all(loss.dtype == torch.float32 and bool(torch.isfinite(input=loss)) for loss in losses)
