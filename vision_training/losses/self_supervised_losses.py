"""
Losses of the self-supervised task, comparing what the model gives for the random views of every image of a batch:
InfoNCE (SimCLR), where every view must find the view of its own image among all the views of the batch, Barlow
Twins, where the cross-correlation of the embedding features of both views must be the identity, and DINO, where a
student must give every view the prototype distribution a teacher, the moving average of its weights, gives to the
global views (DINO loss on the image tokens, iBOT loss on the hidden patch tokens, KoLeo regularizer, with the
Sinkhorn-Knopp targets of the teacher), then the Gram anchoring of DINOv3 on the patch similarities. The losses of
SimCLR and Barlow Twins come with the batch metrics tracked by the trainer, and the standard deviation of the
normalized embeddings watches the collapse of every method. Computed in float32, outside the bfloat16 autocast of
mixed precision. The cross-correlation of Barlow Twins is also the correlation matrix of the decorrelation loss of the
image classifier.
"""

import torch

from torch.nn import functional as torch_functional
from typing import Dict

# Self-supervised methods of 'ProjectionHead.method'
SELF_SUPERVISED_METHODS = ["simclr", "barlow_twins", "dino"]

# Small value added to the variance of every feature before the normalization of compute_feature_cross_correlation
# (Barlow Twins and the decorrelation loss of the image classifier), so that a constant feature does not divide by zero
BARLOW_TWINS_NORMALIZATION_EPSILON = 1e-5

# Temperature dividing the prototype scores of the student of the DINO method (student_temp of DINOv2)
DINO_STUDENT_TEMPERATURE = 0.1

# Normalizations of the Sinkhorn-Knopp targets of the teacher of the DINO method, as in DINOv2
SINKHORN_KNOPP_ITERATIONS = 3

# Small value keeping the normalization and the logarithm of the KoLeo regularizer finite, as in DINOv2
KOLEO_EPSILON = 1e-8


def compute_info_nce_loss(first_embeddings: torch.Tensor, second_embeddings: torch.Tensor,
                          temperature: float) -> Dict[str, torch.Tensor]:
    """
    Computes the InfoNCE loss of SimCLR on the embeddings of the two views of a batch of N images, the loss pulling
    the views of the same image together and pushing the views of different images apart. The 2N embeddings are L2
    normalized and compared by cosine similarity, divided by the temperature: every view i is a classification among
    the 2N - 1 other views (its own similarity being masked), whose right answer is the other view of its image, at
    index i + N for a first view and i - N for a second view. The cross-entropy of these 2N classifications is the
    loss, log(2N - 1) for random embeddings. The share of views whose most similar view is their partner is tracked
    as the positive pair accuracy.

    Args:
        first_embeddings (torch.Tensor): The [N, D] embeddings of the first views.
        second_embeddings (torch.Tensor): The [N, D] embeddings of the second views, in the order of the first ones.
        temperature (float): The temperature dividing the cosine similarities, e.g. 0.1.

    Returns:
        Dict[str, torch.Tensor]: The scalar 'info_nce_loss', and the 'positive_pair_accuracy' without gradient.
    """
    with torch.autocast(device_type=first_embeddings.device.type, enabled=False):
        number_images = first_embeddings.shape[0]

        # Cosine similarity of every pair of the 2N views, divided by the temperature
        embeddings = torch_functional.normalize(input=torch.cat(tensors=[first_embeddings, second_embeddings],
                                                                dim=0).float(), dim=1)
        similarity_logits = embeddings @ embeddings.T / temperature

        # A view never chooses itself: its own similarity is masked out of its classification
        self_similarity_mask = torch.eye(n=2 * number_images, dtype=torch.bool, device=embeddings.device)
        similarity_logits = similarity_logits.masked_fill(mask=self_similarity_mask, value=float("-inf"))

        # The partner of the first view i is the second view at i + N, and the partner of the second view i + N is
        # the first view at i
        view_indices = torch.arange(end=number_images, device=embeddings.device)
        partner_indices = torch.cat(tensors=[view_indices + number_images, view_indices], dim=0)
        info_nce_loss = torch_functional.cross_entropy(input=similarity_logits, target=partner_indices)

        # Share of the views whose most similar view is their partner
        with torch.no_grad():
            positive_pair_accuracy = (similarity_logits.argmax(dim=1) == partner_indices).float().mean()
    return {"info_nce_loss": info_nce_loss, "positive_pair_accuracy": positive_pair_accuracy}


def compute_feature_cross_correlation(first_embeddings: torch.Tensor, second_embeddings: torch.Tensor) -> torch.Tensor:
    """
    Computes the [D, D] cross-correlation of the features of two batches of N vectors, in float32 outside the bfloat16
    autocast: every feature is normalized over the batch (zero mean, unit variance), then the normalized features of
    the first batch are multiplied with those of the second one and averaged over the batch. It is the matrix of
    Barlow Twins, comparing the embeddings of the two views of every image, and, given the same features twice, the
    correlation matrix of the decorrelation loss of the image classifier (compute_decorrelation_loss), whose diagonal
    is then 1 for every feature that varies over the batch.

    Args:
        first_embeddings (torch.Tensor): The [N, D] first vectors, e.g. the embeddings of the first views.
        second_embeddings (torch.Tensor): The [N, D] second vectors, in the order of the first ones.

    Returns:
        torch.Tensor: The [D, D] float32 cross-correlation, the correlation of feature i of the first vectors with
            feature j of the second ones at row i and column j.
    """
    with torch.autocast(device_type=first_embeddings.device.type, enabled=False):
        number_images = first_embeddings.shape[0]

        # Every feature normalized over the vectors of the batch
        normalized_views = []
        for view_embeddings in [first_embeddings.float(), second_embeddings.float()]:
            feature_means = view_embeddings.mean(dim=0, keepdim=True)
            feature_variances = view_embeddings.var(dim=0, unbiased=False, keepdim=True)
            normalized_views.append((view_embeddings - feature_means) /
                                    torch.sqrt(input=feature_variances + BARLOW_TWINS_NORMALIZATION_EPSILON))

        # Cross-correlation of the features of the first vectors with those of the second vectors
        return normalized_views[0].T @ normalized_views[1] / number_images


def compute_barlow_twins_loss(first_embeddings: torch.Tensor, second_embeddings: torch.Tensor,
                              off_diagonal_weight: float) -> Dict[str, torch.Tensor]:
    """
    Computes the Barlow Twins loss on the embeddings of the two views of a batch of N images. Every embedding feature
    is normalized over the batch (zero mean, unit variance), then the [D, D] cross-correlation of the features of the
    first views with those of the second views is computed. Its diagonal is pushed to 1, so that every feature takes
    the same value on both views of an image (invariance), and its off-diagonal terms to 0, weighted by the
    off-diagonal weight, so that the features carry different information (redundancy reduction), which also prevents
    the collapse to a constant embedding. The mean diagonal and the mean absolute off-diagonal correlations are tracked.

    Args:
        first_embeddings (torch.Tensor): The [N, D] embeddings of the first views.
        second_embeddings (torch.Tensor): The [N, D] embeddings of the second views, in the order of the first ones.
        off_diagonal_weight (float): The weight of the off-diagonal terms against the diagonal ones, e.g. 0.005.

    Returns:
        Dict[str, torch.Tensor]: The scalar 'barlow_twins_loss', and the 'cross_correlation_diagonal' and
            'cross_correlation_off_diagonal' without gradient.
    """
    with torch.autocast(device_type=first_embeddings.device.type, enabled=False):
        embedding_dimension = first_embeddings.shape[1]

        # Cross-correlation of the features of the first views with those of the second views, every feature
        # normalized over the views of the batch
        cross_correlation = compute_feature_cross_correlation(first_embeddings=first_embeddings,
                                                              second_embeddings=second_embeddings)
        diagonal = torch.diagonal(input=cross_correlation)
        off_diagonal = cross_correlation - torch.diag_embed(input=diagonal)

        # Invariance term on the diagonal, redundancy reduction term off the diagonal
        invariance_term = (diagonal - 1.0).pow(exponent=2).sum()
        redundancy_term = off_diagonal.pow(exponent=2).sum()
        barlow_twins_loss = invariance_term + off_diagonal_weight * redundancy_term

        # Mean correlation of every feature with itself, and mean absolute correlation of two different features
        with torch.no_grad():
            number_off_diagonal_terms = max(embedding_dimension * (embedding_dimension - 1), 1)
            cross_correlation_diagonal = diagonal.mean()
            cross_correlation_off_diagonal = off_diagonal.abs().sum() / number_off_diagonal_terms
    return {"barlow_twins_loss": barlow_twins_loss, "cross_correlation_diagonal": cross_correlation_diagonal,
            "cross_correlation_off_diagonal": cross_correlation_off_diagonal}


def compute_embedding_standard_deviation(embeddings: torch.Tensor) -> torch.Tensor:
    """
    Measures how spread the embeddings of a batch are, the warning sign of a collapse of the self-supervised training:
    the standard deviation over the batch of every feature of the L2 normalized embeddings, averaged over the features
    and multiplied by the square root of the dimension D. Embeddings spread over the whole sphere give about 1, and
    collapsed embeddings, all equal whatever the image, give 0. The trainer also measures the representations of the
    test images with it, which are not negative after the ReLU and the pooling of the backbone: spread over their part
    of the sphere, they stay well below 1 (about 0.5 to 0.7), only the trend and the fall to 0 telling a collapse.

    Args:
        embeddings (torch.Tensor): The [N, D] embeddings of a batch, or the [N, F] representations of the test images.

    Returns:
        torch.Tensor: The scalar standard deviation, without gradient.
    """
    with torch.no_grad(), torch.autocast(device_type=embeddings.device.type, enabled=False):
        normalized_embeddings = torch_functional.normalize(input=embeddings.float(), dim=1)
        feature_standard_deviations = normalized_embeddings.std(dim=0, unbiased=False)
        return feature_standard_deviations.mean() * normalized_embeddings.shape[1] ** 0.5


def compute_sinkhorn_knopp_targets(teacher_logits: torch.Tensor, temperature: float,
                                   number_iterations: int = SINKHORN_KNOPP_ITERATIONS) -> torch.Tensor:
    """
    Turns the prototype scores the teacher of the DINO method gives to a batch of tokens into the targets of the
    student, by the Sinkhorn-Knopp normalization of DINOv2: the scores, divided by the teacher temperature, are
    normalized in turn over the tokens, so that every prototype receives the same total weight over the batch, and
    over the prototypes, so that the targets of a token sum to 1. Spreading the batch evenly over the prototypes is
    what keeps the method from collapsing onto a few of them, the role the centering had in the first DINO. Computed
    on the logarithms, the same normalizations without the overflow of the exponential of a large score.

    Args:
        teacher_logits (torch.Tensor): The [N, K] prototype scores of N tokens of the teacher: the image tokens of
            the global views, or the patch tokens hidden from the student.
        temperature (float): The teacher temperature dividing the scores, e.g. 0.07.
        number_iterations (int): The number of normalizations over the tokens then over the prototypes, at least 1.
            Defaults to SINKHORN_KNOPP_ITERATIONS.

    Returns:
        torch.Tensor: The [N, K] float32 targets without gradient, every row summing to 1.

    Raises:
        ValueError: If the number of iterations is below 1.
    """
    if number_iterations < 1:
        raise ValueError(f"The Sinkhorn-Knopp normalization needs at least 1 iteration, got {number_iterations}.")
    with torch.no_grad(), torch.autocast(device_type=teacher_logits.device.type, enabled=False):
        logarithm_targets = teacher_logits.float() / temperature
        for _ in range(number_iterations):
            # Every prototype receives the same total weight over the tokens of the batch
            logarithm_targets = logarithm_targets - torch.logsumexp(input=logarithm_targets, dim=0, keepdim=True)

            # The targets of every token sum to the same weight over the prototypes
            logarithm_targets = logarithm_targets - torch.logsumexp(input=logarithm_targets, dim=1, keepdim=True)
        return torch.exp(input=logarithm_targets)


def compute_dino_loss(student_logits: torch.Tensor, teacher_targets: torch.Tensor,
                      ignore_same_view: bool) -> torch.Tensor:
    """
    Computes the image-level loss of the DINO method: the cross-entropy between the targets the teacher gives to a
    view of an image and the prototype distribution the student gives to another view of the same image, its scores
    being divided by DINO_STUDENT_TEMPERATURE, averaged over the images and over the pairs of a student view and a
    teacher view. The student learns to describe an image the same way whatever the part of it that it sees. Between
    the global views, which both networks see, the pairs of the same view are left out.

    Args:
        student_logits (torch.Tensor): The [S, N, K] prototype scores of the S student views of the N images.
        teacher_targets (torch.Tensor): The [T, N, K] targets of the T teacher views of the same images, every one
            summing to 1 (compute_sinkhorn_knopp_targets).
        ignore_same_view (bool): True when the student views are the teacher views, in the same order, to leave out
            the pairs of a view with itself.

    Returns:
        torch.Tensor: The scalar loss.

    Raises:
        ValueError: If the pairs of the same view are left out and no other pair remains.
    """
    with torch.autocast(device_type=student_logits.device.type, enabled=False):
        number_student_views, number_images, _ = student_logits.shape
        number_teacher_views = teacher_targets.shape[0]
        number_pairs = number_student_views * number_teacher_views
        if ignore_same_view:
            number_pairs -= min(number_student_views, number_teacher_views)
        if number_pairs < 1:
            raise ValueError(f"The DINO loss needs a pair of different views, got {number_student_views} student "
                             f"view(s) and {number_teacher_views} teacher view(s) with the same views left out.")

        # Cross-entropy of every student view with every teacher view, summed over the images
        student_logarithms = torch_functional.log_softmax(input=student_logits.float() / DINO_STUDENT_TEMPERATURE,
                                                          dim=-1)
        pair_losses = -torch.einsum("snk,tnk->st", student_logarithms, teacher_targets.float())

        # Pairs of a view with itself removed, then the mean over the images and the remaining pairs
        if ignore_same_view:
            same_view_mask = torch.eye(n=number_student_views, m=number_teacher_views, dtype=torch.bool,
                                       device=pair_losses.device)
            pair_losses = pair_losses.masked_fill(mask=same_view_mask, value=0.0)
        return pair_losses.sum() / (number_images * number_pairs)


def compute_ibot_loss(student_logits: torch.Tensor, teacher_targets: torch.Tensor,
                      token_masks: torch.Tensor) -> torch.Tensor:
    """
    Computes the patch-level loss of the DINO method (iBOT): at every position hidden from the student by the token
    masks of the global views, the cross-entropy between the targets the teacher gives to the patch token, which it
    sees, and the prototype distribution the student gives to it from the surrounding tokens, its scores being divided
    by DINO_STUDENT_TEMPERATURE. The losses of the hidden tokens of a view are averaged, then summed over the views
    and divided by the number of views, masked or not, as in DINOv2. This is the loss that teaches the patch tokens.

    Args:
        student_logits (torch.Tensor): The [M, K] prototype scores of the M hidden tokens of the student, in the order
            of the True positions of the flattened masks.
        teacher_targets (torch.Tensor): The [M, K] targets of the same tokens of the teacher, every one summing to 1.
        token_masks (torch.Tensor): The [V, H, W] or [V, H * W] boolean masks of the V global views, True for a hidden
            token.

    Returns:
        torch.Tensor: The scalar loss, 0 for a batch without hidden token.

    Raises:
        ValueError: If the masks do not hide as many tokens as there are student scores.
    """
    with torch.autocast(device_type=student_logits.device.type, enabled=False):
        flat_masks = token_masks.flatten(start_dim=1)
        if int(flat_masks.sum()) != student_logits.shape[0]:
            raise ValueError(f"The token masks hide {int(flat_masks.sum())} tokens while the student gives the scores "
                             f"of {student_logits.shape[0]}.")

        # Cross-entropy of every hidden token
        student_logarithms = torch_functional.log_softmax(input=student_logits.float() / DINO_STUDENT_TEMPERATURE,
                                                          dim=-1)
        token_losses = -(teacher_targets.float() * student_logarithms).sum(dim=-1)

        # Every token weighs the inverse of the number of hidden tokens of its view, a mean over the tokens of a view
        view_token_counts = flat_masks.sum(dim=1, keepdim=True).clamp(min=1)
        token_weights = (1.0 / view_token_counts).expand_as(flat_masks)[flat_masks]
        return (token_losses * token_weights).sum() / flat_masks.shape[0]


def compute_koleo_loss(embeddings: torch.Tensor) -> torch.Tensor:
    """
    Computes the KoLeo regularizer of the DINO method on the image tokens of one global view of a batch, before the
    prototype head: every token is L2 normalized, its nearest neighbour in the batch is found, and the loss is the
    mean of minus the logarithm of their distance. Pushing every token away from its nearest neighbour spreads the
    tokens of the batch over the sphere, which the nearest-neighbour search of the evaluation benefits from.

    Args:
        embeddings (torch.Tensor): The [N, D] image tokens of one view of the N images.

    Returns:
        torch.Tensor: The scalar loss, 0 for a batch of a single image, which has no neighbour.
    """
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        if embeddings.shape[0] < 2:
            return embeddings.float().sum() * 0.0
        normalized_embeddings = torch_functional.normalize(input=embeddings.float(), p=2.0, dim=-1,
                                                           eps=KOLEO_EPSILON)

        # Nearest neighbour of every token: the highest dot product, its own being masked
        with torch.no_grad():
            dot_products = normalized_embeddings @ normalized_embeddings.T
            dot_products.fill_diagonal_(fill_value=-1.0)
            neighbour_indices = dot_products.argmax(dim=1)

        # Minus the logarithm of the distance to the nearest neighbour
        neighbour_distances = torch_functional.pairwise_distance(x1=normalized_embeddings,
                                                                 x2=normalized_embeddings[neighbour_indices],
                                                                 p=2.0, eps=KOLEO_EPSILON)
        return -torch.log(input=neighbour_distances + KOLEO_EPSILON).mean()


def compute_patch_similarities(patch_tokens: torch.Tensor) -> torch.Tensor:
    """
    Computes the cosine similarity of every pair of patch tokens of an image, the Gram matrix compared by the Gram
    anchoring of the DINO method and drawn by the patch similarity images of its evaluation.

    Args:
        patch_tokens (torch.Tensor): The [N, T, C] patch tokens of N images, T positions of the final feature map.

    Returns:
        torch.Tensor: The [N, T, T] float32 similarities, in [-1, 1].
    """
    with torch.autocast(device_type=patch_tokens.device.type, enabled=False):
        normalized_tokens = torch_functional.normalize(input=patch_tokens.float(), dim=-1)
        return normalized_tokens @ normalized_tokens.transpose(-1, -2)


def compute_gram_loss(student_patch_tokens: torch.Tensor, teacher_patch_tokens: torch.Tensor) -> torch.Tensor:
    """
    Computes the Gram anchoring loss of DINOv3 on the patch tokens of the global views: the mean squared difference
    between the patch similarities of the student (compute_patch_similarities) and those of the Gram teacher, an
    earlier copy of the teacher, image by image. It lets the patch tokens move while the similarities between the
    patches of an image stay those of the earlier model, whose dense features had not yet degraded.

    Args:
        student_patch_tokens (torch.Tensor): The [N, T, C] patch tokens of the student on N global views.
        teacher_patch_tokens (torch.Tensor): The [N, T, C] patch tokens of the Gram teacher on the same views, at the
            same T positions.

    Returns:
        torch.Tensor: The scalar loss.

    Raises:
        ValueError: If the student and the teacher do not give tokens of the same shape.
    """
    if student_patch_tokens.shape != teacher_patch_tokens.shape:
        raise ValueError(f"The Gram loss compares patch tokens of the same shape, got "
                         f"{tuple(student_patch_tokens.shape)} for the student and "
                         f"{tuple(teacher_patch_tokens.shape)} for the Gram teacher.")
    with torch.autocast(device_type=student_patch_tokens.device.type, enabled=False):
        student_similarities = compute_patch_similarities(patch_tokens=student_patch_tokens)
        with torch.no_grad():
            teacher_similarities = compute_patch_similarities(patch_tokens=teacher_patch_tokens)
        return torch_functional.mse_loss(input=student_similarities, target=teacher_similarities)
