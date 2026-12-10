"""
Losses of the sequence labelling (M2M) and frame selection (SEL) tasks: the per-frame classification loss with label
smoothing, ignoring the padding frames (IGNORED_LABEL_INDEX), and the selection loss making the frames of a sequence
compete for every wanted class on their log-odds against the unselected class. Called by
models/sequence/sequence_labeller.py and models/sequence/frame_selector.py during training.
"""

import torch

from vision_training.core.contracts import IGNORED_LABEL_INDEX
from vision_training.losses.classification_losses import compute_weighted_cross_entropy


def compute_sequence_labelling_loss(class_logits: torch.Tensor, labels: torch.Tensor, label_smoothing: float,
                                    class_weights: torch.Tensor) -> torch.Tensor:
    """
    Computes the loss of the sequence labelling task: the cross entropy of the softmax of every frame, averaged over
    the labelled frames only, the padding frames and the frames of unmapped categories (label -100) being ignored.
    It supports label smoothing and per-class weights like the multi-class classification loss
    (compute_weighted_cross_entropy): the whole smoothed loss of a frame takes the weight of its true class, so that the
    smoothed target stays the optimum of every frame whatever the class weights. The weighted frame losses are summed
    and divided by the class weights of the labelled frames, clamped above 0 like the segmentation losses, which gives
    the weighted mean of the cross entropy without label smoothing, and 0 instead of NaN for a batch without any
    labelled frame, whose NaN would otherwise reach the tracked loss of the interval.

    Args:
        class_logits (torch.Tensor): The [B, T, K] class logits of every frame.
        labels (torch.Tensor): The [B, T] int64 class index of every frame, -100 for the frames without class.
        label_smoothing (float): The label smoothing, 0 for none.
        class_weights (torch.Tensor): The [K] weight of every class in the loss.

    Returns:
        torch.Tensor: The scalar loss, 0 for a batch without labelled frame.
    """
    # Weighted and smoothed cross entropy of every frame and the weight of its true class, 0 on the frames without
    # class, normalised by the weights of the labelled frames like the weighted mean
    weighted_frame_losses, frame_weights = compute_weighted_cross_entropy(
        class_logits=class_logits.reshape(-1, class_logits.shape[-1]), labels=labels.reshape(-1),
        label_smoothing=label_smoothing, class_weights=class_weights, focal_gamma=0.0)
    return weighted_frame_losses.sum() / frame_weights.sum().clamp(min=torch.finfo(torch.float32).tiny)


def compute_frame_selection_loss(class_logits: torch.Tensor, labels: torch.Tensor,
                                 wanted_class_mask: torch.Tensor) -> torch.Tensor:
    """
    Computes the selection loss of the frame selection task, which answers "which frames of this sequence are the
    best for this class" rather than "which class is this frame": for every wanted class, the softmax over the frames
    of the sequence of its log-odds against the unselected class, z(f, c) - z(f, unselected), is trained towards its
    true frames (1 / N on each of its N true frames). The frames of a sequence then compete for every class with the
    gain the Hungarian decoding ranks them by, log p(f, c) - log p(f, unselected), equal to these log-odds. Like the
    per-frame probabilities and both decodings, the loss is unchanged by an offset added to all the logits of a frame:
    on the raw logits, a frame raising its unselected logit with its wanted one could bring the loss near 0 while
    every decoding picks another frame. The padding frames (label -100) take no part, and a class without true frame
    in a sequence is left out.

    Args:
        class_logits (torch.Tensor): The [B, T, K] class logits of every frame.
        labels (torch.Tensor): The [B, T] int64 class index of every frame, -100 for the padding frames.
        wanted_class_mask (torch.Tensor): The [K] weights of the classes, 1 for the wanted classes and 0 for the
            single unselected class (FrameSelector.get_unselected_class_index), whose logit is read through the mask
            without leaving the device.

    Returns:
        torch.Tensor: The scalar loss, averaged over the wanted classes of every sequence.
    """
    real_frames = labels != IGNORED_LABEL_INDEX
    logits = class_logits.float()
    class_mask = wanted_class_mask.to(dtype=logits.dtype)

    # Log-odds of every class against the unselected class in every frame, the gain of the Hungarian decoding
    unselected_logits = (logits * (1.0 - class_mask)).sum(dim=-1, keepdim=True)
    log_odds = logits - unselected_logits

    # Distribution of every class over the real frames of its sequence, the padding frames getting no probability
    masked_logits = log_odds.masked_fill(mask=~real_frames[:, :, None], value=torch.finfo(logits.dtype).min)
    frame_log_probabilities = torch.log_softmax(input=masked_logits, dim=1).masked_fill(
        mask=~real_frames[:, :, None], value=0.0)

    # Target of every class: an equal share on each of its true frames
    true_frames = torch.nn.functional.one_hot(input=labels.clamp(min=0), num_classes=logits.shape[-1]).to(
        dtype=logits.dtype) * real_frames[:, :, None]
    number_true_frames = true_frames.sum(dim=1)
    target_distributions = true_frames / number_true_frames.clamp(min=1.0)[:, None, :]

    # Cross entropy of every class of every sequence, averaged over the wanted classes holding true frames
    class_losses = -(target_distributions * frame_log_probabilities).sum(dim=1)
    counted_classes = (number_true_frames > 0).to(dtype=logits.dtype) * class_mask[None, :]
    return (class_losses * counted_classes).sum() / counted_classes.sum().clamp(min=1.0)
