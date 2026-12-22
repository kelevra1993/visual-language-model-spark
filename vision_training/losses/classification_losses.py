"""
Classification losses shared by the classification-like tasks: the multi-class or multi-label loss of the logits,
the weighted, smoothed (and optionally focal) cross entropy of every sample that the multi-class loss, the pixel loss of
the semantic segmentation and the frame loss of the sequence labelling share, the conversion of the logits to
probabilities and the balanced class weights (of the classes with one class per sample, of the positive targets of
every class with several), and the decorrelation loss of the hidden features of the image classifier
('ClassificationHead.decorrelation'). Used by the image classifier, the sequence models, the segmentation losses and the
classification trainer.
"""

import torch

from typing import Dict, List, Optional, Tuple

from vision_training.core.contracts import IGNORED_LABEL_INDEX

# Small value added to the variance of every feature before the normalization of compute_feature_correlation, so that a
# constant feature does not divide by zero
FEATURE_NORMALIZATION_EPSILON = 1e-5


def compute_weighted_cross_entropy(class_logits: torch.Tensor, labels: torch.Tensor, label_smoothing: float,
                                   class_weights: torch.Tensor,
                                   focal_gamma: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the weighted, smoothed cross entropy of every sample of a single class, the common part of the multi-class
    loss of the classification-like tasks (compute_classification_loss), of the pixel loss of the semantic segmentation
    (compute_segmentation_cross_entropy) and of the frame loss of the sequence labelling and frame selection
    (compute_sequence_labelling_loss), each normalising the sum of the weighted losses by the sum of the weights.

    The weight of the true class of a sample multiplies its whole smoothed loss, so that the smoothed target stays the
    optimum of every sample whatever the class weights. The 'weight' argument of the PyTorch cross entropy instead
    weights the smoothing part class by class, which pulls every sample towards the heavily weighted classes (rare
    classes, and above all a class absent from training, weighted like a class of a single sample), while its weighted
    mean divides by the true class weights only. Without label smoothing both give the same losses.

    With a focal gamma, every term of the smoothed target is multiplied by the focal factor (1 - p_c) ** gamma of its
    own class c, the categorical focal cross entropy of a soft target (as categorical_focal_crossentropy of
    keras/src/losses/losses.py): the term of the true class is lowered on the samples already well classified, while the
    smoothing terms of the other classes, whose probabilities are small, keep about their full weight and still hold
    back over-confident samples. Multiplying the whole smoothed loss by the factor of the true class would let it fall
    to 0 as the true probability reaches 1, undoing the smoothing. Without label smoothing it is the focal loss
    (1 - p_t) ** gamma * -log p_t.

    Args:
        class_logits (torch.Tensor): The [N, K, ...] class logits, the classes on the second axis.
        labels (torch.Tensor): The [N, ...] int64 class indices, IGNORED_LABEL_INDEX for a sample without class.
        label_smoothing (float): The label smoothing, 0 for none.
        class_weights (torch.Tensor): The [K] weight of every class.
        focal_gamma (float): The focusing parameter of the focal factor, 0 for the plain cross entropy.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The [N, ...] weighted losses of the samples and the [N, ...] weights of
            their true classes, both 0 for a sample without class.
    """
    labelled_samples = labels != IGNORED_LABEL_INDEX
    true_classes = labels.clamp(min=0)
    if focal_gamma > 0:
        # Focal factor of the true class on its term, from the log-probabilities of every class
        log_probabilities = torch.log_softmax(input=class_logits, dim=1)
        true_log_probabilities = log_probabilities.gather(dim=1, index=true_classes.unsqueeze(dim=1)).squeeze(dim=1)
        sample_losses = -(1.0 - label_smoothing) * (1.0 - true_log_probabilities.exp()) ** focal_gamma * \
            true_log_probabilities

        # Smoothing terms of every class, each with the focal factor of its own class
        if label_smoothing > 0:
            focal_log_probabilities = (1.0 - log_probabilities.exp()) ** focal_gamma * log_probabilities
            sample_losses = sample_losses - label_smoothing / class_logits.shape[1] * focal_log_probabilities.sum(dim=1)
        sample_losses = sample_losses * labelled_samples
    else:
        # Smoothed cross entropy of every sample, 0 for a sample without class
        sample_losses = torch.nn.functional.cross_entropy(input=class_logits, target=labels,
                                                          ignore_index=IGNORED_LABEL_INDEX,
                                                          label_smoothing=label_smoothing, reduction="none")

    # Weight of the true class of every sample on its whole loss, 0 for a sample without class
    sample_weights = class_weights[true_classes] * labelled_samples
    return sample_losses * sample_weights, sample_weights


def compute_classification_loss(class_logits: torch.Tensor, labels: torch.Tensor, output_mode: str,
                                label_smoothing: float, class_weights: torch.Tensor) -> torch.Tensor:
    """
    Computes the classification loss of the classification-like tasks: the cross entropy of the softmax for a single
    class per sample, or the binary cross entropy of the sigmoid of every class for several classes per sample. Both
    support label smoothing and per-class weights (e.g. to balance rare classes), the smoothed targets staying the
    optimum of every sample whatever the weights.

    With a single class per sample, the weight of its true class multiplies the whole smoothed loss of a sample, and
    the weighted losses are averaged over the sum of the weights: without label smoothing this is the 'weight' of the
    cross entropy. Unlike that argument with label smoothing, the smoothing part of the loss is not weighted class by
    class, which would pull the probabilities of every sample towards the heavily weighted classes (rare classes, and
    above all a class absent from training, weighted like a class of a single sample). With several classes per
    sample, the weight of a class multiplies only the loss of its positive targets (the samples holding the class), its
    negative targets keeping 1: without label smoothing this is the 'pos_weight' of the binary cross entropy.

    Args:
        class_logits (torch.Tensor): The [N, K] class logits.
        labels (torch.Tensor): The [N] int64 class indices ("multi_class"), IGNORED_LABEL_INDEX for a sample without
            class, or the [N, K] multi-hot targets ("multi_label").
        output_mode (str): "multi_class" or "multi_label".
        label_smoothing (float): The label smoothing, 0 for none.
        class_weights (torch.Tensor): The [K] weight of every class ("multi_class"), or of the positive targets of
            every class ("multi_label").

    Returns:
        torch.Tensor: The scalar loss.
    """
    if output_mode == "multi_class":
        # Smoothed cross entropy of every sample weighted by its true class, averaged over the sum of the weights like
        # the weighted mean of the cross entropy
        weighted_losses, sample_weights = compute_weighted_cross_entropy(
            class_logits=class_logits, labels=labels, label_smoothing=label_smoothing, class_weights=class_weights,
            focal_gamma=0.0)
        return weighted_losses.sum() / sample_weights.sum()

    # Smooth the multi-hot targets towards 0.5, the same amount for the positive and the negative classes
    smoothed_targets = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing

    # Weight the positive targets of every class by its class weight and keep 1 on its negative targets, so that the
    # balanced weights give the few samples holding a rare class as much say in its loss as the many without it
    target_weights = torch.where(condition=labels > 0.5, input=class_weights, other=1.0)
    return torch.nn.functional.binary_cross_entropy_with_logits(input=class_logits, target=smoothed_targets,
                                                                weight=target_weights)


def compute_feature_correlation(features: torch.Tensor) -> torch.Tensor:
    """
    Computes the [D, D] correlation matrix of the features of a batch of N vectors, read by the decorrelation loss of
    the image classifier (compute_decorrelation_loss), in float32 outside the bfloat16 autocast: every feature is
    normalized over the batch (zero mean, unit variance), then the normalized features are multiplied with each other
    and averaged over the batch. The diagonal is 1 for every feature that varies over the batch.

    Args:
        features (torch.Tensor): The [N, D] vectors, e.g. the hidden features of the images of a batch.

    Returns:
        torch.Tensor: The [D, D] float32 correlations, that of feature i with feature j at row i and column j.
    """
    with torch.autocast(device_type=features.device.type, enabled=False):
        # Every feature normalized over the vectors of the batch
        features = features.float()
        feature_means = features.mean(dim=0, keepdim=True)
        feature_variances = features.var(dim=0, unbiased=False, keepdim=True)
        normalized_features = (features - feature_means) / torch.sqrt(
            input=feature_variances + FEATURE_NORMALIZATION_EPSILON)
        return normalized_features.T @ normalized_features / features.shape[0]


def compute_decorrelation_loss(hidden_features: torch.Tensor, weight: float) -> Dict[str, torch.Tensor]:
    """
    Computes the decorrelation loss the image classifier adds to its classification loss
    ('ClassificationHead.decorrelation'), so that the units of one hidden layer of its head carry different
    information: every feature is normalized over the batch, and the squared off-diagonal terms of their [D, D]
    correlation matrix (compute_feature_correlation) are summed and multiplied by the weight, as the DeCov penalty of
    Cogswell et al. (2016) does with the covariances. The correlation matrix of N images has a rank of at most N - 1,
    so the sum keeps a floor with more features than images, and the sampling noise alone gives about
    D(D - 1) / (N - 1). A feature whose variance over the batch is far below FEATURE_NORMALIZATION_EPSILON counts as
    constant, with correlations near 0. The mean absolute off-diagonal correlation is tracked by the classification
    trainer.

    Args:
        hidden_features (torch.Tensor): The [N, D] features of the decorrelated hidden layer, before its ReLU.
        weight (float): The weight of the sum of the squared off-diagonal correlations in the loss.

    Returns:
        Dict[str, torch.Tensor]: The scalar 'decorrelation_loss', and the 'hidden_feature_correlation' (mean absolute
            correlation of two different features) without gradient.
    """
    with torch.autocast(device_type=hidden_features.device.type, enabled=False):
        feature_dimension = hidden_features.shape[1]

        # Correlation of every pair of features over the batch, without the one of a feature with itself
        correlation = compute_feature_correlation(features=hidden_features)
        off_diagonal = correlation - torch.diag_embed(input=torch.diagonal(input=correlation))
        decorrelation_loss = weight * off_diagonal.pow(exponent=2).sum()

        # Mean absolute correlation of two different features
        with torch.no_grad():
            number_off_diagonal_terms = max(feature_dimension * (feature_dimension - 1), 1)
            hidden_feature_correlation = off_diagonal.abs().sum() / number_off_diagonal_terms
    return {"decorrelation_loss": decorrelation_loss, "hidden_feature_correlation": hidden_feature_correlation}


def convert_logits_to_probabilities(class_logits: torch.Tensor, output_mode: str) -> torch.Tensor:
    """
    Turns class logits into the class probabilities returned by the classification-like models: a softmax over the
    classes for a single class per sample, an independent sigmoid per class for several classes per sample.

    Args:
        class_logits (torch.Tensor): The [..., K] class logits.
        output_mode (str): "multi_class" or "multi_label".

    Returns:
        torch.Tensor: The [..., K] class probabilities.
    """
    if output_mode == "multi_class":
        return torch.softmax(input=class_logits, dim=-1)
    return torch.sigmoid(input=class_logits)


def compute_balanced_class_weights(class_counts: List[int], number_samples: Optional[int] = None) -> torch.Tensor:
    """
    Computes the balanced class weights of the training split ('class_weighting: "balanced"' of the classification
    head and of the segmentation loss), which the trainers set in the model for compute_classification_loss and the
    segmentation and sequence losses.

    With one class per sample (number_samples None), the weights are inversely proportional to the class frequencies,
    so that every class weighs the same in the loss whatever its number of samples, a class without any sample getting
    the weight of a class with a single one. With several classes per sample (number_samples given), every class is
    its own yes-or-no question and its weight is that of its positive targets: its number of samples without the class
    over its number of samples with it, so that its positive targets weigh as much in its binary cross entropy as its
    negative ones. A class absent from every sample or present in every sample has nothing to balance and keeps 1.

    Args:
        class_counts (List[int]): The number of training samples of every class.
        number_samples (Optional[int]): The number of training samples, given for several classes per sample only.

    Returns:
        torch.Tensor: The [K] float32 class weights, averaging 1 over the training samples with one class per sample.
    """
    counts = torch.tensor(data=class_counts, dtype=torch.float64)
    if number_samples is None:
        clamped_counts = counts.clamp(min=1.0)
        return (clamped_counts.sum() / (len(class_counts) * clamped_counts)).to(dtype=torch.float32)

    # A class cannot be held by more samples than the split holds
    if class_counts and max(class_counts) > number_samples:
        raise ValueError(f"A class is held by {max(class_counts)} training samples, more than the {number_samples} "
                         f"samples of the training split.")

    # Negative over positive samples of every class, 1 for a class without positive or without negative sample
    negative_counts = number_samples - counts
    positive_weights = negative_counts / counts.clamp(min=1.0)
    balanced_classes = (counts > 0) & (negative_counts > 0)
    return torch.where(condition=balanced_classes, input=positive_weights, other=1.0).to(dtype=torch.float32)
