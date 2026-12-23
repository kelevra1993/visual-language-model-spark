"""
Losses of the two methods of the self-supervised task. DINO: a student must give every random view of an image the
prototype distribution a teacher, the moving average of its weights, gives to the global views (DINO loss on the image
tokens, iBOT loss on the hidden patch tokens, KoLeo regularizer, with the Sinkhorn-Knopp targets of the teacher), then
the Gram anchoring of DINOv3 on the patch similarities. LeJEPA: the embedding of every view of an image must predict
the mean embedding of its global views (prediction loss), while the embeddings of a batch are kept spread like a
Gaussian law in every direction (SIGReg loss), without teacher. The standard deviation of the normalized embeddings
watches the collapse, on the image tokens of a training batch and on the representations of the test images. Computed
in float32, outside the bfloat16 autocast of mixed precision, for the self-supervised model and its trainer.
"""

import torch

from torch.nn import functional as torch_functional

from vision_training.trainers.distributed import average_across_processes, get_distributed_context

# Temperature dividing the prototype scores of the student of the DINO method (student_temp of DINOv2)
DINO_STUDENT_TEMPERATURE = 0.1

# Normalizations of the Sinkhorn-Knopp targets of the teacher of the DINO method, as in DINOv2
SINKHORN_KNOPP_ITERATIONS = 3

# Small value keeping the normalization and the logarithm of the KoLeo regularizer finite, as in DINOv2
KOLEO_EPSILON = 1e-8

# Random directions the embeddings of a view are projected on by the SIGReg loss of the LeJEPA method, drawn again at
# every training step (num_slices of the official LeJEPA code)
SIGREG_NUMBER_DIRECTIONS = 1024

# Points at which the SIGReg loss compares the characteristic function of every projection with the one of the
# Gaussian law: SIGREG_NUMBER_POINTS points spread evenly from 0 to SIGREG_MAXIMUM_POINT, the negative points following
# by symmetry (n_points and t_max of the Epps-Pulley test of the official LeJEPA code)
SIGREG_NUMBER_POINTS = 17
SIGREG_MAXIMUM_POINT = 3.0


def compute_embedding_standard_deviation(embeddings: torch.Tensor) -> torch.Tensor:
    """
    Measures how spread the embeddings of a batch are, the warning sign of a collapse of the self-supervised training:
    the standard deviation over the batch of every feature of the L2 normalized embeddings, averaged over the features
    and multiplied by the square root of the dimension D. Embeddings spread over the whole sphere give about 1, and
    collapsed embeddings, all equal whatever the image, give 0. The model measures the image tokens of the first views
    of a batch with it, and the trainer the representations of the test images: they need not reach 1, only the trend
    and the fall to 0 telling a collapse.

    Args:
        embeddings (torch.Tensor): The [N, D] image tokens of a batch, or representations of the test images.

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


def compute_prediction_loss(embeddings: torch.Tensor, number_global_views: int) -> torch.Tensor:
    """
    Computes the prediction loss of the LeJEPA method: the centre of an image is the mean of the embeddings of its
    global views, and the loss is the mean squared difference between the embedding of every view of the image, global
    or local, and that centre, over the views, the images and the values of the embeddings. The centre is not cut from
    the gradients, the method having neither teacher nor stop-gradient: giving every image the same embedding brings
    this loss to 0, which the SIGReg loss alone prevents (compute_sigreg_loss).

    Args:
        embeddings (torch.Tensor): The [V, N, K] embeddings the head gives to the V views of N images, the global
            views first.
        number_global_views (int): The number of global views, the first views, averaged into the centre.

    Returns:
        torch.Tensor: The scalar loss.

    Raises:
        ValueError: If the number of global views is below 1 or above the number of views.
    """
    if not 1 <= number_global_views <= embeddings.shape[0]:
        raise ValueError(f"The prediction loss averages the global views of an image into its centre: their number "
                         f"must be between 1 and the {embeddings.shape[0]} view(s) given, got {number_global_views}.")
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        embeddings = embeddings.float()
        centres = embeddings[:number_global_views].mean(dim=0)
        return (centres - embeddings).square().mean()


def draw_sigreg_directions(embedding_size: int, seed: int, device: torch.device,
                           number_directions: int = SIGREG_NUMBER_DIRECTIONS) -> torch.Tensor:
    """
    Draws the random directions the SIGReg loss of the LeJEPA method projects the embeddings of a batch on: Gaussian
    vectors of the size of the embeddings, each divided by its norm. The draw only depends on the seed, the training
    iteration, so that every step tests new directions, that a resumed run draws those of its iteration again, and
    that the processes of a distributed training project on the same ones. The draws of the other random generators
    are left untouched.

    Args:
        embedding_size (int): The size K of the embeddings.
        seed (int): The seed of the draw, the training iteration.
        device (torch.device): The device of the embeddings.
        number_directions (int): The number M of directions. Defaults to SIGREG_NUMBER_DIRECTIONS.

    Returns:
        torch.Tensor: The [K, M] float32 directions, every column of norm 1.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    directions = torch.randn(size=(embedding_size, number_directions), generator=generator, device=device)
    return directions / directions.norm(p=2, dim=0, keepdim=True)


def compute_sigreg_loss(embeddings: torch.Tensor, seed: int,
                        number_directions: int = SIGREG_NUMBER_DIRECTIONS) -> torch.Tensor:
    """
    Computes the SIGReg loss of the LeJEPA method (Sketched Isotropic Gaussian Regularization), which keeps the
    embeddings from collapsing without teacher: the N embeddings of a view are projected on random directions
    (draw_sigreg_directions), and every projection is compared with the Gaussian law of mean 0 and variance 1 by the
    Epps-Pulley test. The test measures, at SIGREG_NUMBER_POINTS points t, the squared distance between the empirical
    characteristic function of the N projected values, the mean of cos(t x) and sin(t x), and exp(-t^2 / 2), the one of
    that law, weights the points by exp(-t^2 / 2) and by the trapezoid rule, and multiplies the sum by N. The loss is
    the mean of the test over the directions and the views. It is near 1 for Gaussian embeddings whatever N and grows
    with N for embeddings away from the law, so its weight and the batch size go together. In a distributed training
    the means over the images are those of the batches of every process (average_across_processes).

    Args:
        embeddings (torch.Tensor): The [V, N, K] embeddings the head gives to the V views of N images.
        seed (int): The seed of the directions, the training iteration.
        number_directions (int): The number of random directions. Defaults to SIGREG_NUMBER_DIRECTIONS.

    Returns:
        torch.Tensor: The scalar loss.
    """
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        embeddings = embeddings.float()
        number_images = embeddings.shape[1] * get_distributed_context().world_size
        directions = draw_sigreg_directions(embedding_size=embeddings.shape[-1], seed=seed, device=embeddings.device,
                                            number_directions=number_directions)

        # Points of the test on the positive half line, and the characteristic function of the Gaussian law there
        points = torch.linspace(start=0.0, end=SIGREG_MAXIMUM_POINT, steps=SIGREG_NUMBER_POINTS,
                                device=embeddings.device)
        target_function = torch.exp(input=-0.5 * points.square())

        # Trapezoid weights of the points, doubled for the negative half line, times the window of the test
        point_spacing = SIGREG_MAXIMUM_POINT / (SIGREG_NUMBER_POINTS - 1)
        point_weights = torch.full(size=(SIGREG_NUMBER_POINTS,), fill_value=2.0 * point_spacing,
                                   device=embeddings.device)
        point_weights[[0, -1]] = point_spacing
        point_weights = point_weights * target_function

        # Empirical characteristic function of every projection of every view: means over the images of the batch
        projected_points = (embeddings @ directions).unsqueeze(dim=-1) * points
        cosine_means = average_across_processes(values=torch.cos(input=projected_points).mean(dim=1))
        sine_means = average_across_processes(values=torch.sin(input=projected_points).mean(dim=1))

        # Weighted squared distance to the Gaussian law, per view and direction, then their mean
        squared_errors = (cosine_means - target_function).square() + sine_means.square()
        return ((squared_errors @ point_weights) * number_images).mean()
