"""
Tests of the token masks of the DINO method of the self-supervised task (vision_training/data/token_masks.py), drawn by
the self-supervised trainer for the global views of every batch and read by the student backbone and by the iBOT loss:
a mask hides exactly the asked number of tokens, mostly in rectangular blocks, the asked share of the views of a batch
is masked within the ratio range while the others keep every token, the masked views fall on any place of the batch,
and the masks follow the seed of the run.
"""

import random
import pytest
import torch

from vision_training.data.token_masks import (MASK_RATIO_RANGE, MASKED_VIEW_PROBABILITY, add_mask_block,
                                              draw_token_masks, draw_view_mask)

# Sides of the token grid of the tests, the final feature map of a 256 pixel view on a backbone of stride 16
GRID_HEIGHT = 16
GRID_WIDTH = 16


@pytest.mark.parametrize("number_masked_tokens", [0, 1, 7, 25, 128, 255, 256])
def test_view_mask_hides_exact_number_of_tokens(number_masked_tokens: int) -> None:
    """
    The mask of a view hides exactly the asked number of tokens, from none to every one, the single tokens completing
    what the blocks could not fit.

    Args:
        number_masked_tokens (int): The asked number of hidden tokens.
    """
    random.seed(0)
    mask = draw_view_mask(grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH, number_masked_tokens=number_masked_tokens)

    assert mask.shape == (GRID_HEIGHT, GRID_WIDTH)
    assert mask.dtype == torch.bool
    assert int(mask.sum()) == number_masked_tokens


def test_view_mask_refuses_count_outside_grid() -> None:
    """
    A number of hidden tokens above the tokens of the view or below zero raises an error naming both.
    """
    with pytest.raises(ValueError, match="256"):
        draw_view_mask(grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH, number_masked_tokens=257)
    with pytest.raises(ValueError, match="-1"):
        draw_view_mask(grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH, number_masked_tokens=-1)


def test_mask_block_is_a_rectangle_within_its_limit() -> None:
    """
    A block added to an empty mask is one full rectangle hiding at most the allowed number of tokens, and the count it
    returns is the number of tokens it hid.
    """
    random.seed(1)
    for _ in range(50):
        mask = torch.zeros(size=(GRID_HEIGHT, GRID_WIDTH), dtype=torch.bool)
        number_new_tokens = add_mask_block(mask=mask, maximum_block_tokens=40)
        assert number_new_tokens == int(mask.sum())
        assert number_new_tokens <= 40
        if number_new_tokens == 0:
            continue

        # The hidden tokens fill the rectangle between their first and last rows and columns
        hidden_rows = torch.nonzero(input=mask.any(dim=1)).flatten()
        hidden_columns = torch.nonzero(input=mask.any(dim=0)).flatten()
        rectangle_area = (int(hidden_rows[-1] - hidden_rows[0]) + 1) * (int(hidden_columns[-1] - hidden_columns[0]) + 1)
        assert rectangle_area == number_new_tokens


def test_view_mask_hides_tokens_in_blocks() -> None:
    """
    The hidden tokens of a mask are grouped: over many masks hiding a quarter of the tokens, a hidden token has far
    more hidden neighbours than the quarter that scattered tokens would give.
    """
    random.seed(2)
    hidden_neighbour_shares = []
    for _ in range(40):
        mask = draw_view_mask(grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH, number_masked_tokens=64)

        # Share of the horizontal neighbours of the hidden tokens that are hidden as well
        hidden_pairs = (mask[:, :-1] & mask[:, 1:]).sum()
        hidden_neighbour_shares.append(float(hidden_pairs) / float(mask[:, :-1].sum()))

    assert sum(hidden_neighbour_shares) / len(hidden_neighbour_shares) > 0.6


@pytest.mark.parametrize("number_views", [2, 8, 64, 65])
def test_token_masks_mask_the_asked_share_of_views(number_views: int) -> None:
    """
    The share of MASKED_VIEW_PROBABILITY of the views of a batch is masked, rounded down, each within the ratio range
    of MASK_RATIO_RANGE, and the other views keep every token.

    Args:
        number_views (int): The number of global views of the batch.
    """
    random.seed(3)
    masks = draw_token_masks(number_views=number_views, grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH)
    number_tokens = GRID_HEIGHT * GRID_WIDTH

    assert masks.shape == (number_views, GRID_HEIGHT, GRID_WIDTH)
    assert masks.dtype == torch.bool
    hidden_counts = masks.flatten(start_dim=1).sum(dim=1)
    masked_counts = hidden_counts[hidden_counts > 0]
    assert len(masked_counts) == int(number_views * MASKED_VIEW_PROBABILITY)
    assert int(masked_counts.min()) >= int(number_tokens * MASK_RATIO_RANGE[0])
    assert int(masked_counts.max()) <= int(number_tokens * MASK_RATIO_RANGE[1])


def test_token_masks_spread_ratios_over_the_range() -> None:
    """
    The masked views of a batch draw their shares of hidden tokens in equal steps of the ratio range, so that a batch
    holds both lightly and heavily masked views: with 32 masked views, the lightest hides under 15 % of its tokens and
    the heaviest over 45 %.
    """
    random.seed(4)
    masks = draw_token_masks(number_views=64, grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH)
    hidden_shares = masks.flatten(start_dim=1).float().mean(dim=1)
    masked_shares = hidden_shares[hidden_shares > 0]

    assert float(masked_shares.min()) < 0.15
    assert float(masked_shares.max()) > 0.45


def test_token_masks_are_shuffled_over_the_batch() -> None:
    """
    The masked views are not the first ones of the batch: over several draws, both halves of the batch, the first and
    the second global views of the images, receive masked views.
    """
    random.seed(5)
    first_half_counts, second_half_counts = 0, 0
    for _ in range(10):
        masks = draw_token_masks(number_views=16, grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH)
        masked_views = masks.flatten(start_dim=1).any(dim=1)
        first_half_counts += int(masked_views[:8].sum())
        second_half_counts += int(masked_views[8:].sum())

    assert first_half_counts + second_half_counts == 80
    assert first_half_counts >= 20 and second_half_counts >= 20


def test_token_masks_accept_other_probability_and_range() -> None:
    """
    A probability of 1 masks every view and a probability of 0 none, and a ratio range of one value hides that share of
    the tokens of every masked view.
    """
    random.seed(6)
    every_view_masks = draw_token_masks(number_views=6, grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH,
                                        masked_view_probability=1.0, mask_ratio_range=(0.25, 0.25))
    no_view_masks = draw_token_masks(number_views=6, grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH,
                                     masked_view_probability=0.0)

    assert every_view_masks.flatten(start_dim=1).sum(dim=1).tolist() == [64] * 6
    assert int(no_view_masks.sum()) == 0


def test_token_masks_follow_the_seed() -> None:
    """
    Two draws after the same seed give the same masks, and another seed gives other masks, so that a run is
    reproducible.
    """
    random.seed(7)
    first_masks = draw_token_masks(number_views=8, grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH)
    random.seed(7)
    second_masks = draw_token_masks(number_views=8, grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH)
    random.seed(8)
    other_masks = draw_token_masks(number_views=8, grid_height=GRID_HEIGHT, grid_width=GRID_WIDTH)

    assert torch.equal(first_masks, second_masks)
    assert not torch.equal(first_masks, other_masks)


def test_token_masks_on_a_small_grid() -> None:
    """
    A grid too small for a block of MINIMUM_BLOCK_TOKENS still gets its masks, the single tokens giving the count.
    """
    random.seed(9)
    masks = draw_token_masks(number_views=4, grid_height=2, grid_width=2, masked_view_probability=1.0,
                             mask_ratio_range=(0.5, 0.5))

    assert masks.flatten(start_dim=1).sum(dim=1).tolist() == [2] * 4
