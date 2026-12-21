"""
Token masks of the DINO method of the self-supervised task: for every batch, the positions of the final feature map of
the global views that the student no longer sees, a learned mask token taking their place at the first attention block
of the backbone, while the teacher sees the whole views and gives the target of every hidden position (the iBOT loss of
vision_training/losses/self_supervised_losses.py). Drawn on the host by the self-supervised trainer right after the
views, as the collate function of DINOv2 does: half of the views are masked, on 10 % to 50 % of their tokens, in
rectangular blocks completed by single tokens.
"""

import math
import random
import torch

from typing import Tuple

# Share of the global views of a batch that are masked, the others keeping every token (mask_sample_probability of
# DINOv2)
MASKED_VIEW_PROBABILITY = 0.5

# Lowest and highest share of the tokens of a masked view that are hidden (mask_ratio_min_max of DINOv2)
MASK_RATIO_RANGE = (0.1, 0.5)

# Smallest block of a mask in tokens, lowest height / width ratio of a block (the highest being its inverse) and draws
# of a block before the mask is completed by single tokens, as the masking generator of DINOv2 taken from BEiT
MINIMUM_BLOCK_TOKENS = 4
MINIMUM_BLOCK_ASPECT_RATIO = 0.3
MAXIMUM_BLOCK_ATTEMPTS = 10


def add_mask_block(mask: torch.Tensor, maximum_block_tokens: int) -> int:
    """
    Adds one rectangular block to the token mask of a view, the way the masks of the iBOT loss hide whole regions
    instead of scattered tokens: a block of random area and aspect ratio is drawn at a random place until one hides at
    least one new token without hiding more than allowed, up to MAXIMUM_BLOCK_ATTEMPTS times.

    Args:
        mask (torch.Tensor): The [H, W] boolean mask of the view, True for a hidden token, changed in place.
        maximum_block_tokens (int): The largest number of new tokens the block may hide.

    Returns:
        int: The number of tokens newly hidden by the block, 0 when no draw fitted.
    """
    grid_height, grid_width = mask.shape
    logarithm_ratio_range = (math.log(MINIMUM_BLOCK_ASPECT_RATIO), math.log(1.0 / MINIMUM_BLOCK_ASPECT_RATIO))
    for _ in range(MAXIMUM_BLOCK_ATTEMPTS):
        # Area and aspect ratio of the block, then its sides in tokens
        target_area = random.uniform(MINIMUM_BLOCK_TOKENS, maximum_block_tokens)
        aspect_ratio = math.exp(random.uniform(*logarithm_ratio_range))
        block_height = int(round(math.sqrt(target_area * aspect_ratio)))
        block_width = int(round(math.sqrt(target_area / aspect_ratio)))
        if not (block_width < grid_width and block_height < grid_height):
            continue

        # A block is kept when it hides at least one new token and no more than allowed
        top = random.randint(0, grid_height - block_height)
        left = random.randint(0, grid_width - block_width)
        block = mask[top:top + block_height, left:left + block_width]
        number_new_tokens = block_height * block_width - int(block.sum())
        if 0 < number_new_tokens <= maximum_block_tokens:
            block.fill_(value=True)
            return number_new_tokens
    return 0


def draw_view_mask(grid_height: int, grid_width: int, number_masked_tokens: int) -> torch.Tensor:
    """
    Draws the token mask of one global view of the DINO method, hiding exactly the asked number of tokens: blocks are
    added while they fit (add_mask_block), each one hiding at most half of the tokens of the view, then single tokens
    drawn at random complete the count.

    Args:
        grid_height (int): The height of the final feature map of the view, in tokens.
        grid_width (int): The width of the final feature map of the view, in tokens.
        number_masked_tokens (int): The number of hidden tokens, between 0 and grid_height * grid_width.

    Returns:
        torch.Tensor: The [H, W] boolean mask, True for a hidden token.

    Raises:
        ValueError: If the number of hidden tokens is not between 0 and the number of tokens of the view.
    """
    number_tokens = grid_height * grid_width
    if not 0 <= number_masked_tokens <= number_tokens:
        raise ValueError(f"A view of {number_tokens} tokens hides between 0 and {number_tokens} of them, got "
                         f"{number_masked_tokens}.")
    mask = torch.zeros(size=(grid_height, grid_width), dtype=torch.bool)
    largest_block_tokens = max(int(MASK_RATIO_RANGE[1] * number_tokens), 1)

    # Blocks while one fits in the tokens left to hide
    number_hidden_tokens = 0
    while number_hidden_tokens < number_masked_tokens:
        number_new_tokens = add_mask_block(mask=mask, maximum_block_tokens=min(
            number_masked_tokens - number_hidden_tokens, largest_block_tokens))
        if number_new_tokens == 0:
            break
        number_hidden_tokens += number_new_tokens

    # Single tokens drawn among the visible ones for the rest of the count
    number_missing_tokens = number_masked_tokens - number_hidden_tokens
    if number_missing_tokens > 0:
        visible_positions = torch.nonzero(input=~mask.flatten()).flatten().tolist()
        mask.view(-1)[random.sample(population=visible_positions, k=number_missing_tokens)] = True
    return mask


def draw_token_masks(number_views: int, grid_height: int, grid_width: int,
                     masked_view_probability: float = MASKED_VIEW_PROBABILITY,
                     mask_ratio_range: Tuple[float, float] = MASK_RATIO_RANGE) -> torch.Tensor:
    """
    Draws the token masks of the global views of a batch of the DINO method, read by the student backbone and by the
    iBOT loss: a share of the views is masked, the others keep every token, and the masked views hide shares of their
    tokens spread over the ratio range, the i-th one drawing its share in the i-th of as many equal steps of the
    range, so that every batch holds lightly and heavily masked views. The views are then shuffled, so that the masked
    ones fall on any image and on either global view.

    Args:
        number_views (int): The number of global views of the batch, both views of every image.
        grid_height (int): The height of the final feature map of a global view, in tokens.
        grid_width (int): The width of the final feature map of a global view, in tokens.
        masked_view_probability (float): The share of the views that are masked, between 0 and 1. Defaults to
            MASKED_VIEW_PROBABILITY.
        mask_ratio_range (Tuple[float, float]): The lowest and highest share of hidden tokens of a masked view.
            Defaults to MASK_RATIO_RANGE.

    Returns:
        torch.Tensor: The [number_views, H, W] boolean masks on the host, True for a hidden token.
    """
    number_tokens = grid_height * grid_width
    number_masked_views = int(number_views * masked_view_probability)
    minimum_ratio, maximum_ratio = mask_ratio_range
    ratio_step = (maximum_ratio - minimum_ratio) / max(number_masked_views, 1)

    # Masked views, each with a share of hidden tokens drawn in its own step of the ratio range
    masks = []
    for view_index in range(number_masked_views):
        mask_ratio = random.uniform(minimum_ratio + view_index * ratio_step,
                                    minimum_ratio + (view_index + 1) * ratio_step)
        masks.append(draw_view_mask(grid_height=grid_height, grid_width=grid_width,
                                    number_masked_tokens=int(number_tokens * mask_ratio)))

    # Views keeping every token, then a random order over the batch
    masks += [torch.zeros(size=(grid_height, grid_width), dtype=torch.bool)
              for _ in range(number_views - number_masked_views)]
    random.shuffle(masks)
    return torch.stack(tensors=masks)
