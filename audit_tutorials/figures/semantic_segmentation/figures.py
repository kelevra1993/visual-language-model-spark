"""
Facts of the semantic segmentation audit video (audit_tutorials/storyboards/08_semantic_segmentation), read from
documentation/task_audit/semantic_segmentation.md by the shared reader audit_reader.py: the scorecard of the report, the
severity and status of every finding, every number the chapters quote (the setup of the GB10 ablations, the ladder of
changes lifting the 36-class synthetic recipe out of its background collapse, the label smoothing weights, the tile
starts, the collapsed Mean IoU, and the timings and memory of the Dice, Lovász, histogram, boundary and deep
supervision probes), and the navigation counts of the five chapters. Each number is read from the section of its finding
so that a changed report changes the video, or stops the build when a number is gone. The tile starts are recomputed by
the live compute_tile_starts of the repository and checked against the report, and the live
compute_segmentation_cross_entropy is verified against PyTorch's weighted mean cross entropy on CPU. Started by
audit_tutorials/figures/make_figures.py, which writes the facts to facts.json for the storyboards.
"""

import math
import torch

from pathlib import Path
from typing import Any, Dict, List

from audit_tutorials.figures.audit_reader import build_series_facts
from vision_training.losses.segmentation_losses import compute_segmentation_cross_entropy
from vision_training.models.segmentation.sliding_window import compute_tile_starts

# Report of the series, in the folder of the audit reports given as the experiments folder of the build
REPORT_NAME = "semantic_segmentation.md"

# Structural navigation counts of the single-video semantic segmentation audit series
NAVIGATION_CHAPTER_COUNT = 5
NAVIGATION_STORY_STEPS = 5
NAVIGATION_CHAPTER_2_PRIORITY = 2
NAVIGATION_CHAPTER_2_SMALLER = 5
NAVIGATION_CHAPTER_3_PRIORITY = 4
NAVIGATION_CHAPTER_3_SMALLER = 4
NAVIGATION_CHAPTER_4_METRICS_PRIORITY = 1
NAVIGATION_CHAPTER_4_METRICS_SMALLER = 3
NAVIGATION_CHAPTER_4_SPEED_AGENDA_ITEMS = 6
NAVIGATION_CHAPTER_4_SMALLER_SPEED_PARTS = 3
NAVIGATION_CHAPTER_5_TOPICS = 4
NAVIGATION_MAXIMUM_POSITION = 10

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'non_issues' or
# 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 measurements, from the introduction of the report
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.first_measurement_date": ("report", r"on NVIDIA GB10 \(`([0-9-]+)`–`[0-9-]+`\)", "text"),
    "audit.last_measurement_date": ("report", r"on NVIDIA GB10 \(`[0-9-]+`–`([0-9-]+)`\)", "text"),

    # Setup of the GB10 ablations on the synthetic shapes data set, from the summary of the report
    "setup.class_count": ("report", r"on real ([0-9]+)-class `synthetic_shapes`, `B=", "integer"),
    "setup.batch_size": ("report", r"`B=([0-9]+)`, AdamW", "integer"),
    "setup.learning_rate": ("report", r"AdamW `([0-9e-]+)`\)", "text"),
    "setup.small_image_size": ("report", r"\*\*`([0-9]+)×[0-9]+` \(`[0-9 ]+` train", "integer"),
    "setup.small_train_images": ("report", r"\*\*`[0-9]+×[0-9]+` \(`([0-9 ]+)` train / `[0-9]+` val", "integer"),
    "setup.small_validation_images": ("report", r"\*\*`[0-9]+×[0-9]+` \(`[0-9 ]+` train / `([0-9]+)` val", "integer"),
    "setup.small_steps": ("report", r"` val, ([0-9 ]+) steps\):\*\*", "integer"),
    "setup.large_image_size": ("report", r"\*\*`([0-9]+)×[0-9]+` full ladder", "integer"),
    "setup.large_train_images": ("report", r"full ladder \(`([0-9 ]+)` train", "integer"),
    "setup.large_validation_images": ("report", r"full ladder \(`[0-9 ]+` train / `([0-9]+)` val", "integer"),
    "setup.large_steps": ("report", r"` val, ([0-9 ]+) cosine steps", "integer"),
    "setup.background_share": ("report", r"classes, `([0-9.]+) %` background, average foreground", "percent"),
    "setup.foreground_prior": ("report", r"average foreground prior `([0-9.]+) %`", "percent"),

    # The ladder at the larger size: the repository default, then the stabilized U-Net, the shortcuts, the Log-Dice
    "ladder.default_foreground": ("report", r"`B1` repo default [^\n]*?\*\*`([0-9.]+) %` fg mIoU\*\*", "percent"),
    "ladder.default_all_classes": ("report", r"`B1` repo default [^\n]*?\(`([0-9.]+) %` all-mIoU", "percent"),
    "ladder.default_binary": ("report", r"`B1` repo default [^\n]*?`([0-9.]+) %` binary fg IoU", "percent"),
    "ladder.default_active": ("report", r"`B1` repo default [^\n]*?`([0-9]+)/[0-9]+` classes active", "integer"),
    "ladder.default_parameters": ("report", r"`SE=True`, `([0-9 ]+)` params\)", "integer"),
    "ladder.stabilized_foreground": ("report", r"\*\*fewer params `[0-9 ]+`\*\*\): \*\*`([0-9.]+) %` fg mIoU",
                                     "percent"),
    "ladder.stabilized_gain": ("report", r"fg mIoU \(`(\+[0-9.]+)` points\)\*\*", "points"),
    "ladder.stabilized_all_classes": ("report", r"`B2` \(`[0-9]+` ch[^\n]*?`([0-9.]+) %` all-mIoU", "percent"),
    "ladder.stabilized_binary": ("report", r"`B2` \(`[0-9]+` ch[^\n]*?`([0-9.]+) %` binary fg IoU", "percent"),
    "ladder.stabilized_parameters": ("report", r"\*\*fewer params `([0-9 ]+)`\*\*", "integer"),
    "ladder.stabilized_active": ("report", r"binary fg IoU, \*\*`([0-9]+)/[0-9]+` classes active\*\*\.", "integer"),
    "ladder.stabilized_channels": ("report", r"`B2` \(`([0-9]+)` ch \+ `CE`", "integer"),
    "ladder.shortcut_foreground": ("report", r"`B3` \(`B2` \+ [^\n]*?\*\*`([0-9.]+) %` fg mIoU \(", "percent"),
    "ladder.shortcut_gain": ("report", r"\(`(\+[0-9.]+)` points over `B2`\)", "points"),
    "ladder.shortcut_all_classes": ("report", r"`B3` \(`B2` \+ [^\n]*?`([0-9.]+) %` all-mIoU", "percent"),
    "ladder.shortcut_parameters": ("report", r"BN after upsampling \[L5\], `([0-9 ]+)` params\)", "integer"),
    "ladder.logdice_weight": ("report", r"`B3` \+ `([0-9.]+)×` foreground-only Log-Dice", "number"),
    "ladder.logdice_foreground": ("report", r"\*\*`B4` [^\n]*?\*\*`([0-9.]+) %` fg mIoU \(", "percent"),
    "ladder.logdice_all_classes": ("report", r"\*\*`B4` [^\n]*?`([0-9.]+) %` all-mIoU", "percent"),
    "ladder.logdice_total_gain": ("report", r"\(`(\+[0-9.]+)` points / `[0-9.]+×` over `B1`", "points"),
    "ladder.logdice_ratio": ("report", r"`[0-9.+]+` points / `([0-9.]+)×` over `B1`", "number"),
    "ladder.logdice_gain": ("report", r"over `B1`, `(\+[0-9.]+)` points over `B3`\)", "points"),
    "ladder.shortcut_binary": ("L1", r"binary fg IoU\*\* \(`([0-9.]+) % -> [0-9.]+ %`\)", "percent"),
    "ladder.logdice_binary": ("L1", r"binary fg IoU\*\* \(`[0-9.]+ % -> ([0-9.]+) %`\)", "percent"),
    "ladder.logdice_binary_gain": ("L1", r"\*\*`(\+[0-9.]+)` points binary fg IoU\*\*", "points"),

    # The ladder at the smaller size, with the class weights of the report
    "small.default_foreground": ("report", r"repo default stalled at \*\*`([0-9.]+) %` foreground mIoU", "percent"),
    "small.default_all_classes": ("report", r"foreground mIoU\*\* \(`([0-9.]+) %` all-class", "percent"),
    "small.default_active": ("report", r"`([0-9]+)/[0-9]+` classes active\); dropping", "integer"),
    "small.stabilized_foreground": ("report", r"jumped \*\*`[0-9.]+×` to `([0-9.]+) %` fg mIoU\*\*; adding",
                                    "percent"),
    "small.stabilized_ratio": ("report", r"jumped \*\*`([0-9.]+)×` to `[0-9.]+ %` fg mIoU\*\*; adding", "number"),
    "small.sqrt_foreground": ("report", r"class weights \(\[L6\]\) jumped \*\*`[0-9.]+×` to `([0-9.]+) %`",
                              "percent"),
    "small.sqrt_ratio": ("report", r"class weights \(\[L6\]\) jumped \*\*`([0-9.]+)×`", "number"),
    "small.sqrt_active": ("report", r"\(`([0-9]+)/[0-9]+` classes active\), whereas", "integer"),
    "small.balanced_foreground": ("report", r"uncapped repo `\"balanced\"` degraded to `([0-9.]+) %`", "percent"),
    "small.balanced_binary": ("report", r"collapsed `binary_fg_IoU` to `([0-9.]+) %`", "percent"),

    # The background basin of cross entropy plus soft Dice
    "l1.prior_mean_iou": ("report", r"`mIoU ≈ ([0-9.]+) %`", "percent"),
    "l1.dice_weaker": ("L1", r"Soft Dice gradients \*\*([0-9]+)× weaker than unweighted CE\*\*", "integer"),
    "l1.background_dice_stronger": ("report", r"background Dice gradient is \*\*([0-9]+)× larger\*\*", "integer"),
    "l1.focal_gamma": ("L1", r"Enable `focal_gamma: ([0-9.]+)`", "number"),
    "l1.focal_boost": ("L1", r"\(([0-9.]+)× relative foreground boost", "number"),
    "l1.focal_background_probability": ("L1", r"boost at `q_0 = ([0-9.]+)`", "number"),

    # The narrow last decoder level
    "l2.final_channels": ("L2", r"Decoder level `\"1\": \[1, ([0-9]+)\]`", "integer"),
    "l2.class_count": ("L2", r"forces ([0-9]+) classes \(including", "integer"),
    "l2.filled_hollow_pairs": ("L2", r"including ([0-9]+) filled/hollow pairs", "integer"),
    "l2.example_channels": ("L2", r"`configuration_example.yaml` uses `\[1, ([0-9]+)\]`", "integer"),
    "l2.fix_channels": ("L2", r"Widen decoder level `\"1\"` to at least `\[2, ([0-9]+)\]`", "integer"),

    # The residual shortcuts missing where a block changes its channel count
    "l3.backbone_blocks_without": ("L3", r"2-layer decoder block and ([0-9]+) of [0-9]+ backbone blocks", "integer"),
    "l3.backbone_block_count": ("L3", r"2-layer decoder block and [0-9]+ of ([0-9]+) backbone blocks", "integer"),

    # The recipe without warmup, schedule, moving average, deep supervision or backbone learning rate factor
    "l4.convolution_count": ("L4", r"leaves a ([0-9]+)-conv unshortcutted U-Net", "integer"),
    "l4.warmup_iterations": ("L4", r"([0-9]+)\+ warmup iterations", "integer"),
    "l4.backbone_multiplier": ("L4", r"`learning_rate_multiplier: ([0-9.]+)` for pretrained", "number"),

    # Class weights and receptive field, the medium-severity learning items measured or proven
    "l6.weight_ratio_low": ("L6", r"giving ([0-9]+)×–[0-9 ]+× weight ratios", "integer"),
    "l6.weight_ratio_high": ("L6", r"giving [0-9]+×–([0-9 ]+)× weight ratios", "integer"),
    "l6.balanced_background": ("L6", r"over-predicted foreground \(`([0-9.]+) %` bg vs", "percent"),
    "l6.true_background": ("L6", r"bg vs `([0-9.]+) %` true", "percent"),
    "l6.sqrt_binary": ("L6", r"weights kept `([0-9.]+) %` binary FG IoU", "percent"),
    "l6.sqrt_gain_ratio": ("L6", r"\(`([0-9.]+)×` higher than both", "number"),
    "l6.receptive_field": ("L6", r"receptive field `([0-9]+) px` <", "integer"),
    "l6.largest_shape": ("L6", r"< `([0-9]+) px` max shape size", "integer"),

    # Label smoothing and balanced class weights in the cross entropy
    "b1.label_smoothing": ("B1", r"`label_smoothing = ([0-9.]+)` inflates", "number"),
    "b1.background_inflation": ("B1", r"effective weight by \*\*([0-9.]+)×\*\*", "number"),
    "b1.background_weight": ("B1", r"`w\[0\] ≈ ([0-9.]+)`", "number"),
    "b1.mean_weight": ("B1", r"`mean\(w\) ≈ ([0-9.]+)`", "number"),

    # The tile starts of the sliding window
    "b2.tile_length": ("B2", r"whenever `length = ([0-9]+), tile_size", "integer"),
    "b2.tile_size": ("B2", r"`length = [0-9]+, tile_size = ([0-9]+), overlap", "integer"),
    "b2.overlap": ("B2", r"overlap = ([0-9]+)` \(`step", "integer"),
    "b2.step": ("B2", r"\(`step = ([0-9]+)`\)", "integer"),
    "b2.reported_starts": ("B2", r"produces `\[([0-9, ]+)\]` whenever", "text"),
    "b2.tiles_evaluated": ("B2", r"evaluates \*\*([0-9]+) tiles instead of [0-9]+\*\*", "integer"),
    "b2.tiles_needed": ("B2", r"\*\*[0-9]+ tiles instead of ([0-9]+)\*\*", "integer"),
    "b2.compute_ratio": ("B2", r"\(`([0-9.]+)×` compute\)", "number"),

    # The background class in the headline means and the smaller metric items
    "m1.collapsed_background": ("M1", r"collapsed binary model \(`([0-9.]+) %` background\)", "percent"),
    "m1.collapsed_mean_iou": ("M1", r"score `([0-9.]+) %` Mean IoU", "percent"),
    "m1.boundary_background": ("M1", r"still yields ~`([0-9.]+) %` class-0", "percent"),
    "m2.thin_stroke_pixels": ("M2", r"swallows entire thin strokes \(`<= ([0-9]+) px`\)", "integer"),

    # The one-hot Dice loss and its gather and scatter replacement
    "p1.current_milliseconds": ("P1", r"\(`([0-9.]+) ms / [0-9.]+ GiB` current", "number"),
    "p1.current_gibibytes": ("P1", r"\(`[0-9.]+ ms / ([0-9.]+) GiB` current", "number"),
    "p1.gather_milliseconds": ("P1", r"vs `([0-9.]+) ms / [0-9.]+ GiB` gather", "number"),
    "p1.gather_gibibytes": ("P1", r"vs `[0-9.]+ ms / ([0-9.]+) GiB` gather", "number"),
    "p1.time_saved_milliseconds": ("P1", r"`-([0-9.]+) ms/step`", "number"),
    "p1.speedup": ("P1", r"`([0-9.]+)×` faster", "number"),
    "p1.memory_change": ("P1", r"`(-[0-9.]+) %` VRAM", "percent"),
    "p1.batch_size": ("P1", r"at `B=([0-9]+), K=[0-9]+, [0-9]+×[0-9]+` BF16", "integer"),
    "p1.class_count": ("P1", r"at `B=[0-9]+, K=([0-9]+), [0-9]+×[0-9]+` BF16", "integer"),
    "p1.image_size": ("P1", r"at `B=[0-9]+, K=[0-9]+, ([0-9]+)×[0-9]+` BF16", "integer"),
    "p1.synchronizations": ("P1", r"trigger \*\*([0-9]+) GPU-to-CPU syncs\*\*", "integer"),
    "p1.maximum_difference": ("P1", r"`([0-9e-]+)` max diff", "text"),
    "p1.reported_one_hot_size": ("P1", r"tensor \(`([0-9.]+) GiB` at `B=[0-9]+", "number"),
    "p1.reported_one_hot_batch": ("P1", r"tensor \(`[0-9.]+ GiB` at `B=([0-9]+)", "integer"),

    # The per-step batch metrics synchronizations
    "p2.tolist_syncs": ("P2", r"and ([0-9]+) `\.tolist\(\)` syncs", "integer"),

    # The Lovász sorts and the softmaxes computed again by every loss
    "p3.milliseconds": ("P3", r"\(`([0-9.]+) ms/step` and", "number"),
    "p3.gibibytes": ("P3", r"ms/step` and `([0-9.]+) GiB` at `B=", "number"),
    "p3.batch_size": ("P3", r"GiB` at `B=([0-9]+), K=[0-9]+", "integer"),
    "p3.large_batch_milliseconds": ("P3", r"`>([0-9]+) ms/step` at `B=[0-9]+`", "integer"),
    "p3.large_batch_size": ("P3", r"`>[0-9]+ ms/step` at `B=([0-9]+)`", "integer"),
    "p3.softmax_count": ("P3", r"autograd overhead and ([0-9]+)× redundant", "integer"),

    # The separable pooling of the boundary metrics, refuted by its timing
    "p4.current_milliseconds": ("P4", r"\(`([0-9.]+) ms / [0-9.]+ GiB` current 2D loop", "number"),
    "p4.current_gibibytes": ("P4", r"\(`[0-9.]+ ms / ([0-9.]+) GiB` current 2D loop", "number"),
    "p4.separable_milliseconds": ("P4", r"vs `([0-9.]+) ms / [0-9.]+ GiB` chunked separable", "number"),
    "p4.separable_gibibytes": ("P4", r"vs `[0-9.]+ ms / ([0-9.]+) GiB` chunked separable", "number"),
    "p4.speed_ratio": ("P4", r"tol=4` — `([0-9.]+)×`\)", "number"),
    "p4.memory_ratio": ("P4", r"use `([0-9.]+)×` more VRAM", "number"),
    "p4.tolerance": ("P4", r"at `tolerance = ([0-9]+)`", "integer"),
    "p4.kernel_launches": ("P4", r"launching ~([0-9]+) GPU kernels", "integer"),
    "p4.large_tolerance": ("P4", r"\(`tolerance >= ([0-9]+)`\)", "integer"),

    # The contention of the probability histograms
    "p5.skewed_milliseconds": ("P5", r"\(`([0-9.]+) ms` on [0-9]+ %-background", "number"),
    "p5.background_share": ("P5", r"on ([0-9]+) %-background skewed", "percent"),
    "p5.uniform_milliseconds": ("P5", r"vs `([0-9.]+) ms` on uniform", "number"),
    "p5.slowdown": ("P5", r"\*\*`([0-9.]+)×` slowdown", "number"),
    "p5.extra_milliseconds": ("P5", r"slowdown / `\+([0-9.]+) ms`\*\*", "number"),
    "p5.batch_size": ("P5", r"probabilities at `B=([0-9]+), K=[0-9]+, [0-9]+×[0-9]+`", "integer"),
    "p5.class_count": ("P5", r"probabilities at `B=[0-9]+, K=([0-9]+), [0-9]+×[0-9]+`", "integer"),
    "p5.image_size": ("P5", r"probabilities at `B=[0-9]+, K=[0-9]+, ([0-9]+)×[0-9]+`", "integer"),
    "p5.histogram_bins": ("P5", r"minlength=([0-9]+)", "integer"),
    "p5.near_zero_share": ("P5", r">`([0-9.]+) %` of pixels", "percent"),

    # The smaller speed and memory optimizations
    "p6.deep_supervision_overhead": ("P6", r"measured \*\*`\+([0-9]+) %`\*\* wall time", "percent"),
    "p6.deep_supervision_seconds": ("P6", r"`([0-9.]+) s` vs `[0-9.]+ s` even", "number"),
    "p6.plain_seconds": ("P6", r"`[0-9.]+ s` vs `([0-9.]+) s` even", "number"),
    "p6.auxiliary_multiplier": ("P6", r"loss VRAM and compute by ([0-9]+)×", "integer"),
    "p6.auxiliary_head_count": ("P6", r"when ([0-9]+) auxiliary levels are active", "integer"),
    "p6.downsample_saving": ("P6", r"cuts auxiliary loss cost ~([0-9]+)×", "integer"),
    "p6.thread_speedup_low": ("P6", r"speeds startup ~([0-9]+)–[0-9]+×", "integer"),
    "p6.thread_speedup_high": ("P6", r"speeds startup ~[0-9]+–([0-9]+)×", "integer"),
    "p6.original_resolution_mib": ("P6", r"allocates ~([0-9]+) MiB–[0-9.]+ GiB", "integer"),
    "p6.original_resolution_gib": ("P6", r"allocates ~[0-9]+ MiB–([0-9.]+) GiB", "number"),
    "p6.tiled_vram_gib": ("P6", r"\(`([0-9.]+) GiB` for a [0-9]+×[0-9]+ image", "number"),
    "p6.tiled_image_size": ("P6", r"for a ([0-9]+)×[0-9]+ image at `K=", "integer"),

    # The ignored label of the verified non-issues
    "non_issues.ignored_label": ("non_issues", r"`IGNORED_LABEL_INDEX = (-[0-9]+)`", "text"),
}

# Bins of the coverage rows drawn under the tiles of one image side, coarse enough for readable cells
COVERAGE_BIN_COUNT = 23

# Pixels of the content area spanned by the image side in the tile scene, from its left edge
TILE_RULER_LEFT = 300
TILE_RULER_RIGHT = 1700


def compute_even_tile_starts(length: int, tile_size: int, step: int) -> List[int]:
    """
    Gives the tile starts of the fix the report proposes for compute_tile_starts: as many tiles as the step needs to
    keep at least the configured overlap, math.ceil((length - tile_size) / step) + 1, spread evenly over
    [0, length - tile_size], so that no tile repeats another one pixel away.

    Args:
        length (int): The pixels of the image side.
        tile_size (int): The side of the square tiles, the network input size.
        step (int): The tile size minus the overlap.

    Returns:
        List[int]: The first pixel of every tile, in increasing order.
    """
    tile_count = math.ceil((length - tile_size) / step) + 1
    return [round(tile_index * (length - tile_size) / (tile_count - 1)) for tile_index in range(tile_count)]


def compute_coverage_row(tile_starts: List[int], tile_size: int, length: int, bin_count: int) -> List[int]:
    """
    Counts the tiles covering the centre pixel of every bin of an image side, the weight the sliding window gives every
    tile there when it averages the overlapping tiles, for the coverage rows of the tile scene of the bugs chapter.

    Args:
        tile_starts (List[int]): The first pixel of every tile.
        tile_size (int): The side of the square tiles.
        length (int): The pixels of the image side.
        bin_count (int): The bins of the row.

    Returns:
        List[int]: The tiles covering the centre of every bin.
    """
    bin_width = length / bin_count
    centres = [int((bin_index + 0.5) * bin_width) for bin_index in range(bin_count)]
    return [sum(1 for start in tile_starts if start <= centre < start + tile_size) for centre in centres]


def compute_tile_boxes(tile_starts: List[int], tile_size: int, length: int, top: int, row_height: int,
                       row_gap: int) -> List[List[int]]:
    """
    Places every tile of an image side as a box of the tile scene, one row per tile, the side drawn from
    TILE_RULER_LEFT to TILE_RULER_RIGHT pixels of the content area, so that two tiles one pixel apart show as two
    nearly identical bars.

    Args:
        tile_starts (List[int]): The first pixel of every tile.
        tile_size (int): The side of the square tiles.
        length (int): The pixels of the image side.
        top (int): The top of the first row, in pixels of the content area.
        row_height (int): The height of a tile bar.
        row_gap (int): The gap between two bars.

    Returns:
        List[List[int]]: The [left, top, right, bottom] box of every tile.
    """
    scale = (TILE_RULER_RIGHT - TILE_RULER_LEFT) / length
    boxes = []
    for tile_index, start in enumerate(tile_starts):
        row_top = top + tile_index * (row_height + row_gap)
        boxes.append([round(TILE_RULER_LEFT + start * scale), row_top,
                      round(TILE_RULER_LEFT + (start + tile_size) * scale), row_top + row_height])
    return boxes


def build_collapse_grid(background_share: float, side: int) -> List[List[int]]:
    """
    Draws the true mask of the collapsed binary model of the metric chapter as a grid of side x side pixels, 1 for the
    foreground pixels gathered in one block near the centre and 0 for the background, with as many foreground cells as
    the background share of the report leaves.

    Args:
        background_share (float): The share of background pixels, between 0 and 1.
        side (int): The cells of a side of the grid.

    Returns:
        List[List[int]]: The rows of the grid.

    Raises:
        ValueError: If the background share does not give a whole number of cells.
    """
    foreground_cells = (1.0 - background_share) * side * side
    if abs(foreground_cells - round(foreground_cells)) > 1e-6:
        raise ValueError(f"A background share of {background_share} gives {foreground_cells} foreground cells of a "
                         f"{side}x{side} grid, not a whole number.")
    rows = [[0] * side for _ in range(side)]

    # Fill the foreground cells row by row from the centre of the grid, as one object
    remaining = int(round(foreground_cells))
    for row_index in range(side // 2 - 1, side):
        for column_index in range(side // 2 - 2, side):
            if remaining == 0:
                return rows
            rows[row_index][column_index] = 1
            remaining -= 1
            if column_index == side // 2 + 2:
                break
    return rows


def verify_cross_entropy_pytorch_parity(label_smoothing: float, background_weight: float, mean_weight: float) -> None:
    """
    Verifies against live PyTorch on CPU that compute_segmentation_cross_entropy with focal_gamma=0 matches
    torch.nn.functional.cross_entropy(..., reduction="mean") under non-uniform class weights and label smoothing, so the
    video's live-code nuance on the smoothing denominator remains truthful if the loss ever changes.

    Args:
        label_smoothing (float): Label smoothing value from the audit report.
        background_weight (float): Background class weight from the audit report.
        mean_weight (float): Approximate mean class weight from the audit report.

    Raises:
        ValueError: If the live repository loss diverges from PyTorch's weighted mean cross entropy.
    """
    generator = torch.Generator().manual_seed(0)
    class_logits = torch.randn(size=(2, 4, 8, 8), generator=generator)
    masks = torch.randint(low=0, high=4, size=(2, 8, 8), generator=generator)
    masks[0, 0, 0] = -100

    # Construct non-uniform class weights matching the report's background and mean weights
    foreground_weight = (4.0 * mean_weight - background_weight) / 3.0
    class_weights = torch.tensor(data=[background_weight, foreground_weight, foreground_weight, foreground_weight],
                                 dtype=torch.float32)

    pytorch_loss = torch.nn.functional.cross_entropy(input=class_logits, target=masks, weight=class_weights,
                                                     ignore_index=-100, label_smoothing=label_smoothing,
                                                     reduction="mean")
    repository_loss = compute_segmentation_cross_entropy(class_logits=class_logits, masks=masks,
                                                         label_smoothing=label_smoothing, class_weights=class_weights,
                                                         focal_gamma=0.0)
    if abs(float(pytorch_loss) - float(repository_loss)) > 1e-5:
        raise ValueError(f"compute_segmentation_cross_entropy ({float(repository_loss):.6f}) no longer matches "
                         f"PyTorch F.cross_entropy reduction='mean' ({float(pytorch_loss):.6f}).")


def build_navigation_facts() -> Dict[str, Any]:
    """
    Produces the chapter counts, per-chapter finding totals, and positional indices for the on-screen navigation
    headers and agendas of the semantic segmentation audit video so no storyboard carries hard-coded cardinal counts.

    Returns:
        Dict[str, Any]: Navigation facts keyed under 'nav.*'.
    """
    navigation_facts: Dict[str, Any] = {
        "nav.chapters_total": NAVIGATION_CHAPTER_COUNT,
        "nav.story_steps": NAVIGATION_STORY_STEPS,
        "nav.ch2_priority": NAVIGATION_CHAPTER_2_PRIORITY,
        "nav.ch2_smaller": NAVIGATION_CHAPTER_2_SMALLER,
        "nav.ch2_total": NAVIGATION_CHAPTER_2_PRIORITY + NAVIGATION_CHAPTER_2_SMALLER,
        "nav.ch3_priority": NAVIGATION_CHAPTER_3_PRIORITY,
        "nav.ch3_smaller": NAVIGATION_CHAPTER_3_SMALLER,
        "nav.ch3_total": NAVIGATION_CHAPTER_3_PRIORITY + NAVIGATION_CHAPTER_3_SMALLER,
        "nav.ch4_metrics_priority": NAVIGATION_CHAPTER_4_METRICS_PRIORITY,
        "nav.ch4_metrics_smaller": NAVIGATION_CHAPTER_4_METRICS_SMALLER,
        "nav.ch4_metrics_total": NAVIGATION_CHAPTER_4_METRICS_PRIORITY + NAVIGATION_CHAPTER_4_METRICS_SMALLER,
        "nav.ch4_speed_total": NAVIGATION_CHAPTER_4_SPEED_AGENDA_ITEMS,
        "nav.ch4_total": (NAVIGATION_CHAPTER_4_METRICS_PRIORITY + NAVIGATION_CHAPTER_4_METRICS_SMALLER
                          + NAVIGATION_CHAPTER_4_SPEED_AGENDA_ITEMS),
        "nav.smaller_parts": NAVIGATION_CHAPTER_4_SMALLER_SPEED_PARTS,
        "nav.ch5_topics": NAVIGATION_CHAPTER_5_TOPICS,
    }

    # Add numbered position tokens so agendas and top screen markers interpolate clean integer indices
    for position_index in range(1, NAVIGATION_MAXIMUM_POSITION + 1):
        navigation_facts[f"nav.pos_{position_index}"] = position_index
    return navigation_facts


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts and worked examples from the numbers read: the bars of the two ablation ladders,
    the smoothed weight of a background pixel, the tile starts of the real compute_tile_starts and of the even fix with
    their coverage rows and boxes, the grid of the collapsed binary model, the relative gradients of the Dice loss, and
    the bars of the timings, each checked against the numbers of the report.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If a number recomputed from the report or the code disagrees with the one the report writes.
    """
    # The smoothed weight of a background pixel under balanced weights: its own class weight kept by 1 - smoothing,
    # plus the smoothing share of the mean class weight
    smoothing = facts["b1.label_smoothing"]
    smoothed_background_weight = (1.0 - smoothing) * facts["b1.background_weight"] + smoothing * facts["b1.mean_weight"]
    if round(smoothed_background_weight / facts["b1.background_weight"], 1) != facts["b1.background_inflation"]:
        raise ValueError("The smoothed background weight of the report does not give its inflation.")

    # Verify live code parity against PyTorch's weighted mean cross entropy
    verify_cross_entropy_pytorch_parity(label_smoothing=smoothing, background_weight=facts["b1.background_weight"],
                                        mean_weight=facts["b1.mean_weight"])

    # The tile starts of the repository function, which must be those the report quotes
    tile_length, tile_size, overlap = facts["b2.tile_length"], facts["b2.tile_size"], facts["b2.overlap"]
    current_starts = compute_tile_starts(length=tile_length, tile_size=tile_size, overlap=overlap)
    if ", ".join(str(start) for start in current_starts) != facts["b2.reported_starts"]:
        raise ValueError(f"compute_tile_starts gives {current_starts}, the report quotes "
                         f"[{facts['b2.reported_starts']}].")
    if tile_size - overlap != facts["b2.step"] or len(current_starts) ** 2 != facts["b2.tiles_evaluated"]:
        raise ValueError("The step or the tile count of the report does not follow from its side, tile and overlap.")
    if round(facts["b2.tiles_evaluated"] / facts["b2.tiles_needed"], 2) != facts["b2.compute_ratio"]:
        raise ValueError("The compute ratio of the report does not follow from its tile counts.")

    # The even starts of the fix, and the overlap a pair of tiles per side would leave
    even_starts = compute_even_tile_starts(length=tile_length, tile_size=tile_size, step=facts["b2.step"])
    two_tile_overlap = 2 * tile_size - tile_length

    # The headline mean of the collapsed binary model, background IoU and a foreground IoU of 0 averaged
    if abs((facts["m1.collapsed_background"] + 0.0) / 2.0 - facts["m1.collapsed_mean_iou"]) > 1e-6:
        raise ValueError("The collapsed Mean IoU of the report is not the mean of its background IoU and 0.")

    # The prior predictor: background IoU equal to its share, every other class 0, over all the classes
    prior_mean_iou = round(facts["setup.background_share"] / facts["setup.class_count"], 4)
    if abs(prior_mean_iou - facts["l1.prior_mean_iou"]) > 1e-4:
        raise ValueError("The mean IoU of the prior predictor does not follow from the background share.")

    # The focal boost: the focal factor of a rare foreground pixel over that of a background pixel at the prior
    focal_boost = ((1.0 - facts["setup.foreground_prior"]) / (1.0 - facts["l1.focal_background_probability"])) ** \
        facts["l1.focal_gamma"]
    if round(focal_boost, 1) != facts["l1.focal_boost"]:
        raise ValueError(f"The focal boost recomputed from the priors is {focal_boost:.2f}, the report says "
                         f"{facts['l1.focal_boost']}.")

    # The ladder gains, each recomputed from the scores of the rung and of the rung below it
    ladder_steps = [("ladder.stabilized_foreground", "ladder.default_foreground", "ladder.stabilized_gain"),
                    ("ladder.shortcut_foreground", "ladder.stabilized_foreground", "ladder.shortcut_gain"),
                    ("ladder.logdice_foreground", "ladder.shortcut_foreground", "ladder.logdice_gain"),
                    ("ladder.logdice_binary", "ladder.shortcut_binary", "ladder.logdice_binary_gain")]
    for higher_name, lower_name, gain_name in ladder_steps:
        if abs(facts[higher_name] - facts[lower_name] - facts[gain_name]) > 1e-4:
            raise ValueError(f"The gain {gain_name} of the report is not {higher_name} minus {lower_name}.")
    if round(facts["ladder.logdice_foreground"] / facts["ladder.default_foreground"], 1) != \
            facts["ladder.logdice_ratio"]:
        raise ValueError("The ratio of the last rung over the default does not follow from the report.")
    if round(facts["small.sqrt_foreground"] / facts["small.stabilized_foreground"], 1) != \
            facts["l6.sqrt_gain_ratio"]:
        raise ValueError("The gain of the dampened weights does not follow from the smaller ladder.")

    # The timings of the probes, and the one-hot tensor of the Dice loss counted in bytes from its shape
    if round(facts["p1.current_milliseconds"] / facts["p1.gather_milliseconds"], 2) != facts["p1.speedup"] or \
            round(facts["p1.gather_gibibytes"] / facts["p1.current_gibibytes"] - 1.0, 3) != facts["p1.memory_change"]:
        raise ValueError("The speed-up or the memory change of the Dice probe does not follow from its timings.")
    if abs(facts["p1.current_milliseconds"] - facts["p1.gather_milliseconds"] - facts["p1.time_saved_milliseconds"]) \
            > 1e-6:
        raise ValueError("The saved milliseconds of the Dice probe do not follow from its timings.")
    one_hot_bytes = facts["p1.reported_one_hot_batch"] * facts["p1.image_size"] ** 2 * facts["p1.class_count"] * 8
    if round(one_hot_bytes / 1e9, 2) != facts["p1.reported_one_hot_size"]:
        raise ValueError("The one-hot size of the report does not follow from its shape, even in decimal gigabytes.")
    measured_one_hot_bytes = facts["p1.batch_size"] * facts["p1.image_size"] ** 2 * facts["p1.class_count"] * 8
    if round(facts["p4.current_milliseconds"] / facts["p4.separable_milliseconds"], 2) != facts["p4.speed_ratio"] or \
            round(facts["p4.separable_gibibytes"] / facts["p4.current_gibibytes"], 1) != facts["p4.memory_ratio"]:
        raise ValueError("The ratios of the separable pooling probe do not follow from its timings.")
    if round(facts["p5.skewed_milliseconds"] / facts["p5.uniform_milliseconds"], 2) != facts["p5.slowdown"] or \
            abs(facts["p5.skewed_milliseconds"] - facts["p5.uniform_milliseconds"] - facts["p5.extra_milliseconds"]) \
            > 1e-6:
        raise ValueError("The slowdown of the histogram probe does not follow from its timings.")
    if round(facts["p6.deep_supervision_seconds"] / facts["p6.plain_seconds"] - 1.0, 2) != \
            facts["p6.deep_supervision_overhead"]:
        raise ValueError("The deep supervision overhead does not follow from its two wall times.")

    return {
        "setup.foreground_class_count": facts["setup.class_count"] - 1,
        "b1.smoothed_background_weight": round(smoothed_background_weight, 4),
        "b1.weight_bars": [facts["b1.background_weight"], round(smoothed_background_weight, 4)],
        "b2.current_starts": current_starts,
        "b2.even_starts": even_starts,
        "b2.fixed_tiles_evaluated": len(even_starts) ** 2,
        "b2.two_tile_overlap": two_tile_overlap,
        "b2.current_coverage": [compute_coverage_row(tile_starts=current_starts, tile_size=tile_size,
                                                     length=tile_length, bin_count=COVERAGE_BIN_COUNT)],
        "b2.even_coverage": [compute_coverage_row(tile_starts=even_starts, tile_size=tile_size, length=tile_length,
                                                  bin_count=COVERAGE_BIN_COUNT)],
        "b2.current_boxes": compute_tile_boxes(tile_starts=current_starts, tile_size=tile_size, length=tile_length,
                                               top=90, row_height=34, row_gap=8),
        "b2.even_boxes": compute_tile_boxes(tile_starts=even_starts, tile_size=tile_size, length=tile_length,
                                            top=340, row_height=34, row_gap=8),
        "ladder.foreground_bars": [facts["ladder.default_foreground"], facts["ladder.stabilized_foreground"],
                                   facts["ladder.shortcut_foreground"], facts["ladder.logdice_foreground"]],
        "small.foreground_bars": [facts["small.default_foreground"], facts["small.stabilized_foreground"],
                                  facts["small.balanced_foreground"], facts["small.sqrt_foreground"]],
        "l1.gradient_bars": [1.0, round(1.0 / facts["l1.dice_weaker"], 4)],
        "m1.true_grid": build_collapse_grid(background_share=facts["m1.collapsed_background"], side=10),
        "m1.predicted_grid": [[0] * 10 for _ in range(10)],
        "m1.foreground_iou": 0.0,
        "p1.memory_reduction": round(-facts["p1.memory_change"], 4),
        "p1.measured_one_hot_gibibytes": round(measured_one_hot_bytes / 2 ** 30, 2),
        "p1.reported_one_hot_gibibytes": round(one_hot_bytes / 2 ** 30, 2),
        "p1.time_bars": [facts["p1.current_milliseconds"], facts["p1.gather_milliseconds"]],
        "p1.memory_bars": [facts["p1.current_gibibytes"], facts["p1.gather_gibibytes"]],
        "p4.time_bars": [facts["p4.current_milliseconds"], facts["p4.separable_milliseconds"]],
        "p4.memory_bars": [facts["p4.current_gibibytes"], facts["p4.separable_gibibytes"]],
        "p5.time_bars": [facts["p5.uniform_milliseconds"], facts["p5.skewed_milliseconds"]],
        "p6.deep_supervision_bars": [facts["p6.plain_seconds"], facts["p6.deep_supervision_seconds"]],
    }


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the semantic segmentation audit video from its report and appends the navigation counts; the
    video has no image figure, its charts being drawn by the diagram elements of the storyboards from these facts.

    Args:
        output_folder (Path): The figures folder of the series in the cache (facts.json is written there by the runner).
        experiments_folder (Path): The folder of the audit reports, documentation/task_audit.
        force (bool): Unused, nothing being cached.

    Returns:
        Dict[str, Any]: The facts of the series.
    """
    facts = build_series_facts(report_path=experiments_folder / REPORT_NAME, fact_patterns=FACT_PATTERNS,
                               derive_facts=derive_facts)
    facts.update(build_navigation_facts())
    return facts
