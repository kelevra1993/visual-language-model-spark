"""
Facts of the self-supervised learning audit video (audit_tutorials/storyboards/13_self_supervised), read from
documentation/task_audit/self_supervised.md by the shared reader audit_reader.py: the scorecard of the report, the
severity and status of every finding, and every number the chapters quote (the black bars of the letterboxed crops and
their ablation, the Barlow Twins weight and the projector width ablation, the counted shapes templates, the refuted
output normalization, the k-NN vote, the centering in both regimes, the timings of the views and of the evaluation),
each read from the section of its finding so that a changed report changes the video, or stops the build when a number
is gone. The settings the chapters show from the self-supervised configuration files are read from those files and
checked against the report. Started by audit_tutorials/figures/make_figures.py, which writes the facts to facts.json
for the storyboards.
"""

import math
import yaml

from pathlib import Path
from typing import Any, Dict, List

from audit_tutorials.figures.audit_reader import build_series_facts
from tutorial_builder.figure_context import find_repository_root

# Report of the series, in the folder of the audit reports given as the experiments folder of the build
REPORT_NAME = "self_supervised.md"

# Folder of the self-supervised configuration files, relative to the repository, and the two files the chapters show
CONFIGURATION_FOLDER = Path("vision_training/configurations/self_supervised")
EXAMPLE_CONFIGURATION_NAME = "configuration_example.yaml"
COUNTED_SHAPES_CONFIGURATION_NAMES = ["configuration_counted_shapes_simclr.yaml",
                                      "configuration_counted_shapes_barlow_twins.yaml"]

# Structural navigation counts of the single-video self-supervised learning audit series
NAVIGATION_CHAPTER_COUNT = 5
NAVIGATION_STORY_STEPS = 5
NAVIGATION_CHAPTER_2_PRIORITY = 1
NAVIGATION_CHAPTER_2_SMALLER = 4
NAVIGATION_CHAPTER_3_PRIORITY = 7
NAVIGATION_CHAPTER_3_SMALLER = 1
NAVIGATION_CHAPTER_4_METRICS_PRIORITY = 2
NAVIGATION_CHAPTER_4_METRICS_SMALLER = 2
NAVIGATION_CHAPTER_4_SPEED_PRIORITY = 4
NAVIGATION_MAXIMUM_POSITION = 8

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'overview:<ID>',
# 'non_issues' or 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 measurements, and the length of the ablations, from the introduction
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.first_measurement_date": ("report", r"on NVIDIA GB10 \(`([0-9-]+)`–`[0-9-]+`\)", "text"),
    "audit.last_measurement_date": ("report", r"on NVIDIA GB10 \(`[0-9-]+`–`([0-9-]+)`\)", "text"),
    "setup.steps": ("report", r"converged-checkpoint checks, and ([0-9 ]+)-step real `synthetic_shapes`", "integer"),

    # Setup of the GB10 ablations, written in the letterbox ablation and again in the projector width ablation
    "setup.classes": ("L1", r"\(([0-9]+)-class `synthetic_shapes`, `[0-9]+ px`, `B=[0-9]+`, 50/50", "integer"),
    "setup.image_size": ("L1", r"-class `synthetic_shapes`, `([0-9]+) px`, `B=[0-9]+`, 50/50", "integer"),
    "setup.batch_size": ("L1", r"-class `synthetic_shapes`, `[0-9]+ px`, `B=([0-9]+)`, 50/50", "integer"),
    "l2.classes": ("L2", r"\(([0-9]+)-class `synthetic_shapes`, `[0-9]+ px`, `B=[0-9]+`\)", "integer"),
    "l2.image_size": ("L2", r"-class `synthetic_shapes`, `([0-9]+) px`, `B=[0-9]+`\)", "integer"),
    "l2.batch_size": ("L2", r"-class `synthetic_shapes`, `[0-9]+ px`, `B=([0-9]+)`\)", "integer"),

    # The equal-depth transfer refused for the pooling after the last block
    "b1.source_blocks": ("B1", r"Transferring a ([0-9]+)-block SSL backbone", "integer"),
    "b1.target_blocks": ("B1", r"into a ([0-9]+)-block downstream model", "integer"),
    "b1.shorter_blocks": ("B1", r"transferring into a ([0-9]+)-block or [0-9]+-block model succeeds", "integer"),
    "b1.deeper_blocks": ("B1", r"transferring into a [0-9]+-block or ([0-9]+)-block model succeeds", "integer"),

    # The smaller bugs: dead biases, export carrying the projection head, and unclamped noise
    "b2.dead_weights": ("B2", r"\(([0-9 ]+) dead weights", "integer"),
    "b2.redundant_biases": ("B2", r"holds ([0-9 ]+) redundant biases", "integer"),
    "b3.export_ratio_low": ("B3", r"\*\*([0-9]+)×–[0-9]+×\*\*", "integer"),
    "b3.export_ratio_high": ("B3", r"\*\*[0-9]+×–([0-9]+)×\*\*", "integer"),
    "b3.export_megabytes_bloated": ("B3", r"\(`([0-9.]+) MB` vs", "number"),
    "b3.export_megabytes_clean": ("B3", r"vs `([0-9.]+) MB` on Barlow Twins", "number"),
    "b3.negative_noise": ("B3", r"Negative noise values \(`(-[0-9]+)` on black", "integer"),

    # The letterboxed canvas cropped across its black bars: the black share measured per aspect ratio
    "l1.views_per_ratio": ("L1", r"\(`([0-9]+)` views per aspect ratio", "integer"),
    "l1.black_share_first": ("L1", r"black-bar pixel share is \*\*`([0-9.]+) %`\*\*", "percent"),
    "l1.aspect_first": ("L1", r"black-bar pixel share is \*\*`[0-9.]+ %`\*\* \(`([0-9:]+)`\)", "text"),
    "l1.black_share_second": ("L1", r"\(`[0-9:]+`\), \*\*`([0-9.]+) %`\*\* \(`[0-9:]+`\), and", "percent"),
    "l1.aspect_second": ("L1", r"\(`[0-9:]+`\), \*\*`[0-9.]+ %`\*\* \(`([0-9:]+)`\), and", "text"),
    "l1.black_share_third": ("L1", r", and \*\*`([0-9.]+) %`\*\* \(`[0-9:]+`\), with", "percent"),
    "l1.aspect_third": ("L1", r", and \*\*`[0-9.]+ %`\*\* \(`([0-9:]+)`\), with", "text"),
    "l1.over_half_share": ("L1", r"with \*\*`([0-9.]+) %`\*\* of `[0-9:]+` views exceeding", "percent"),
    "l1.letterbox_ratio": ("L1", r"50/50 `([0-9:]+)` landscape/portrait letterbox", "text"),

    # The letterbox ablation: crop across the bars (the repository) against crop inside the image window
    "l1.repository_knn": ("L1", r"stalled at \*\*`([0-9.]+) %` k-NN", "percent"),
    "l1.repository_linear": ("L1", r"stalled at \*\*`[0-9.]+ %` k-NN / `([0-9.]+) %` linear probe\*\*", "percent"),
    "l1.repository_erank": ("L1", r"\(`erank = ([0-9.]+)`, inflated", "number"),
    "l1.window_knn": ("L1", r"jumped to `([0-9.]+) %` k-NN", "percent"),
    "l1.window_knn_gain": ("L1", r"jumped to `[0-9.]+ %` k-NN \(`(\+[0-9.]+)` points\)", "points"),
    "l1.window_linear": ("L1", r"and `([0-9.]+) %` linear probe \(`\+[0-9.]+` points\)", "percent"),
    "l1.window_linear_gain": ("L1", r"linear probe \(`(\+[0-9.]+)` points\)", "points"),
    "l1.square_knn": ("L1", r"square unletterboxed `C3` reached `([0-9.]+) %`", "percent"),
    "l1.square_linear": ("L1", r"square unletterboxed `C3` reached `[0-9.]+ %` / `([0-9.]+) %`", "percent"),
    "l1.canvas_size": ("L1", r"downsampled to `([0-9]+)` on CPU", "integer"),
    "l1.smallest_crop_pixels": ("L1", r"cropped to ~`([0-9]+) px`", "integer"),

    # The unscaled Barlow Twins weight and the projector width ablation
    "l2.paper_dimension": ("L2", r"Zbontar et al\. for \$D = ([0-9]+)\$", "integer"),
    "l2.weight": ("L2", r"Raw-sum \$\\lambda = ([0-9.]+)\$", "number"),
    "l2.template_dimension": ("L2", r"At \$D = ([0-9]+)\$, redundancy pressure", "integer"),
    "l2.template_weaker": ("L2", r"\*\*([0-9]+)× weaker\*\* \(`[0-9.]+`\), and", "integer"),
    "l2.template_pressure": ("L2", r"\*\*[0-9]+× weaker\*\* \(`([0-9.]+)`\), and", "number"),
    "l2.small_dimension": ("L2", r"and at \$D = ([0-9]+)\$ \(`configuration_synthetic_shapes", "integer"),
    "l2.small_weaker": ("L2", r"\*\*([0-9]+)× weaker\*\* \(`[0-9.]+`\)\.", "integer"),
    "l2.small_pressure": ("L2", r"\*\*[0-9]+× weaker\*\* \(`([0-9.]+)`\)\.", "number"),
    "l2.toy_steps": ("L2", r"earlier ([0-9]+)-step toy probe", "integer"),
    "l2.toy_batch": ("L2", r"toy probe at `B=([0-9]+)`", "integer"),
    "l2.wide_dimension": ("L2", r"wide `C1` \(`D=([0-9]+), w=[0-9.]+`\)", "integer"),
    "l2.wide_weight": ("L2", r"wide `C1` \(`D=[0-9]+, w=([0-9.]+)`\)", "number"),
    "l2.narrow_dimension": ("L2", r"narrowed `C2` \(`D=([0-9]+), w=[0-9.]+`\)", "integer"),
    "l2.narrow_weight": ("L2", r"narrowed `C2` \(`D=[0-9]+, w=([0-9.]+)`\)", "number"),
    "l2.wide_knn": ("L2", r"at \*\*`([0-9.]+) %` \(`[0-9.]+ %` centered\) vs", "percent"),
    "l2.wide_centered": ("L2", r"\*\*`[0-9.]+ %` \(`([0-9.]+) %` centered\) vs", "percent"),
    "l2.narrow_knn": ("L2", r"vs `([0-9.]+) %` \(`[0-9.]+ %` centered, `-", "percent"),
    "l2.narrow_centered": ("L2", r"vs `[0-9.]+ %` \(`([0-9.]+) %` centered,", "percent"),
    "l2.narrow_gap": ("L2", r"centered, `(-[0-9.]+)` points\) k-NN", "points"),
    "l2.wide_linear": ("L2", r"and `([0-9.]+) %` vs `[0-9.]+ %` linear probe", "percent"),
    "l2.narrow_linear": ("L2", r"and `[0-9.]+ %` vs `([0-9.]+) %` linear probe", "percent"),
    "l2.wide_erank": ("L2", r"\(`erank ([0-9.]+)` vs `[0-9.]+`\)", "number"),
    "l2.narrow_erank": ("L2", r"\(`erank [0-9.]+` vs `([0-9.]+)`\)", "number"),
    "l2.simclr_knn": ("L2", r"SimCLR `C3` \(`([0-9.]+) %` k-NN", "percent"),
    "l2.simclr_linear": ("L2", r"SimCLR `C3` \(`[0-9.]+ %` k-NN / `([0-9.]+) %` linear\)", "percent"),
    "l2.simclr_batch_limit": ("L2", r"\(`B <= ([0-9]+)`\)", "integer"),

    # The contradictions of the counted shapes templates
    "l3.flip_probability": ("L3", r"\(`p = ([0-9.]+)` each", "number"),
    "l3.flipped_pairs": ("L3", r"→ `([0-9.]+) %` of positive pairs are flipped", "percent"),
    "l3.black_out_probability": ("L3", r"`random_black_out` \(`p = ([0-9.]+), grid_size", "number"),
    "l3.black_out_grid": ("L3", r"grid_size = ([0-9]+)`, zeroing", "integer"),
    "l3.black_out_share": ("L3", r"zeroing `~([0-9.]+) %` of View 2", "percent"),
    "l3.simclr_head_millions": ("L3", r"holds `([0-9.]+)M` \(SimCLR\)", "number"),
    "l3.barlow_head_millions": ("L3", r"to `([0-9.]+)M` \(Barlow Twins\)", "number"),
    "l3.backbone_thousands": ("L3", r"a `~([0-9]+)K`-parameter backbone", "integer"),
    "l3.head_share_low": ("L3", r"\(`([0-9]+)–[0-9]+ %` of weights in the discarded head\)", "integer"),
    "l3.head_share_high": ("L3", r"\(`[0-9]+–([0-9]+) %` of weights in the discarded head\)", "integer"),

    # The 64-channel ImageNet-22k template
    "l4.block_count": ("L4", r"All ([0-9]+) blocks use width", "integer"),
    "l4.width": ("L4", r"blocks use width `([0-9]+)`", "integer"),
    "l4.class_count": ("L4", r"`Effective Rank <= [0-9]+` for ([0-9 ]+) ImageNet classes", "integer"),
    "l4.projector_width": ("L4", r"projecting `[0-9]+ -> \[([0-9]+), [0-9]+, [0-9]+\]`", "integer"),
    "l4.expansion": ("overview:L4", r"expanded ([0-9]+)× into", "integer"),
    "l4.head_ratio": ("L4", r"feeding a ([0-9]+)× larger projector", "integer"),
    "l4.pyramid_top": ("L4", r"pyramid \(`[0-9]+ -> [0-9]+ -> [0-9]+ -> ([0-9]+)`\)", "integer"),

    # The optimization defaults of every self-supervised template
    "l5.configuration_count": ("L5", r"All ([0-9]+) SSL configs use constant Adam", "integer"),

    # The output normalization refuted at an embedding of 128, and the statistics of the views
    "l6.embedding_size": ("L6", r"\(`\+ BatchNorm1d\(([0-9]+), affine=False\)`\)", "integer"),
    "l6.plain_knn": ("L6", r"finishing \*\*`([0-9.]+) %` vs `[0-9.]+ %` k-NN", "percent"),
    "l6.normalized_knn": ("L6", r"finishing \*\*`[0-9.]+ %` vs `([0-9.]+) %` k-NN", "percent"),
    "l6.knn_gap": ("L6", r"finishing \*\*`[0-9.]+ %` vs `[0-9.]+ %` k-NN \(`(-[0-9.]+)` points\)", "points"),
    "l6.plain_centered": ("L6", r"\*\*, `([0-9.]+) %` vs `[0-9.]+ %` centered", "percent"),
    "l6.normalized_centered": ("L6", r"\*\*, `[0-9.]+ %` vs `([0-9.]+) %` centered", "percent"),
    "l6.plain_linear": ("L6", r"and \*\*`([0-9.]+) %` vs `[0-9.]+ %` linear probe", "percent"),
    "l6.normalized_linear": ("L6", r"and \*\*`[0-9.]+ %` vs `([0-9.]+) %` linear probe", "percent"),
    "l6.linear_gap": ("L6", r"linear probe \(`(-[0-9.]+)` points, `erank", "points"),
    "l6.jitter_low": ("L6", r"ranges `\(([0-9.]+), [0-9.]+\)` \(mean", "number"),
    "l6.jitter_high": ("L6", r"ranges `\([0-9.]+, ([0-9.]+)\)` \(mean", "number"),
    "l6.jitter_mean": ("L6", r"\(mean `([0-9.]+)`\)", "number"),
    "l6.blur_sigma": ("L6", r"`blur_sigma_range: \(([0-9.]+), [0-9.]+\)`", "number"),
    "l6.blur_kernel": ("L6", r"truncated `([0-9]+)×[0-9]+` kernel", "integer"),
    "l6.blur_half_width_sigmas": ("L6", r"\(`([0-9.]+)σ` half-width", "number"),
    "l6.blur_cut": ("L6", r"cutting the Gaussian at `([0-9.]+)`", "number"),
    "l6.blur_recommended_low": ("L6", r"Uniform\(([0-9.]+), [0-9.]+\)", "number"),
    "l6.blur_recommended_high": ("L6", r"Uniform\([0-9.]+, ([0-9.]+)\)", "number"),

    # Grouped batch sampler normalization momentum
    "l7.bn_momentum": ("L7", r"\(`momentum = ([0-9.]+)`\)", "number"),

    # The k-NN vote of the ImageNet-22k template
    "m1.neighbours": ("M1", r"`number_neighbours: ([0-9]+) > number_reference_images_per_class: [0-9]+`", "integer"),
    "m1.references_per_class": ("M1", r"`number_neighbours: [0-9]+ > number_reference_images_per_class: ([0-9]+)`",
                                "integer"),
    "m1.wrong_share_minimum": ("M1", r"at least `([0-9.]+) %` of voting neighbors", "percent"),

    # Centering of the representations: the cosine range, the four short runs and the converged checkpoint
    "m2.mean_cosine": ("M2", r"mean pairwise cosine was `([0-9.]+)`", "number"),
    "m2.minimum_cosine": ("M2", r"mean pairwise cosine was `[0-9.]+`, min `([0-9.]+)`", "number"),
    "m2.centered_mean_cosine": ("M2", r"dropping to mean `([0-9.]+)`", "number"),
    "m2.centered_minimum_cosine": ("M2", r"dropping to mean `[0-9.]+`, min `(-[0-9.]+)`", "number"),
    "m2.status_gain_low": ("M2", r"\(\*\*`(\+[0-9.]+)` to `\+[0-9.]+` pts\*\*", "points"),
    "m2.status_gain_high": ("M2", r"\(\*\*`\+[0-9.]+` to `(\+[0-9.]+)` pts\*\*", "points"),
    "m2.status_change_small": ("M2", r"\*\*`(-[0-9.]+)` to `-[0-9.]+` pts\*\*", "points"),
    "m2.status_change_large": ("M2", r"\*\*`-[0-9.]+` to `(-[0-9.]+)` pts\*\*", "points"),
    "m2.short_image_size": ("M2", r"\(`([0-9]+) px`, `k=[0-9]+`\)", "integer"),
    "m2.short_neighbours": ("M2", r"\(`[0-9]+ px`, `k=([0-9]+)`\)", "integer"),
    "m2.simclr_before": ("M2", r"`C3 \+[0-9.]+` points \(`([0-9.]+) % ->", "percent"),
    "m2.simclr_gain": ("M2", r"`C3 (\+[0-9.]+)` points", "points"),
    "m2.simclr_after": ("M2", r"`C3 \+[0-9.]+` points \(`[0-9.]+ % -> ([0-9.]+) %`\)", "percent"),
    "m2.normalized_before": ("M2", r"`C4 \+[0-9.]+` points \(`([0-9.]+) % ->", "percent"),
    "m2.normalized_gain": ("M2", r"`C4 (\+[0-9.]+)` points", "points"),
    "m2.normalized_after": ("M2", r"`C4 \+[0-9.]+` points \(`[0-9.]+ % -> ([0-9.]+) %`\)", "percent"),
    "m2.wide_before": ("M2", r"`C1 \+[0-9.]+` point \(`([0-9.]+) % ->", "percent"),
    "m2.wide_gain": ("M2", r"`C1 (\+[0-9.]+)` point", "points"),
    "m2.wide_after": ("M2", r"`C1 \+[0-9.]+` point \(`[0-9.]+ % -> ([0-9.]+) %`\)", "percent"),
    "m2.narrow_before": ("M2", r"`C2 \+[0-9.]+` points \(`([0-9.]+) % ->", "percent"),
    "m2.narrow_gain": ("M2", r"`C2 (\+[0-9.]+)` points", "points"),
    "m2.narrow_after": ("M2", r"`C2 \+[0-9.]+` points \(`[0-9.]+ % -> ([0-9.]+) %`\)", "percent"),
    "m2.converged_steps": ("M2", r"on the converged ([0-9 ]+)-step `SE=True` `[0-9]+ px` tutorial", "integer"),
    "m2.converged_image_size": ("M2", r"`SE=True` `([0-9]+) px` tutorial checkpoint", "integer"),
    "m2.converged_references": ("M2", r"\(`([0-9 ]+)` refs, `[0-9 ]+` test\)", "integer"),
    "m2.converged_tests": ("M2", r"\(`[0-9 ]+` refs, `([0-9 ]+)` test\)", "integer"),
    "m2.small_neighbours": ("M2", r"\(`k=([0-9]+)`: `[0-9.]+ % -> [0-9.]+ %`, `-[0-9.]+` points; `k=", "integer"),
    "m2.small_before": ("M2", r"\(`k=[0-9]+`: `([0-9.]+) % -> [0-9.]+ %`, `-[0-9.]+` points; `k=", "percent"),
    "m2.small_after": ("M2", r"\(`k=[0-9]+`: `[0-9.]+ % -> ([0-9.]+) %`, `-[0-9.]+` points; `k=", "percent"),
    "m2.small_change": ("M2", r"\(`k=[0-9]+`: `[0-9.]+ % -> [0-9.]+ %`, `(-[0-9.]+)` points; `k=", "points"),
    "m2.large_neighbours": ("M2", r"points; `k=([0-9]+)`: `[0-9.]+ % -> [0-9.]+ %`", "integer"),
    "m2.large_before": ("M2", r"points; `k=[0-9]+`: `([0-9.]+) % -> [0-9.]+ %`", "percent"),
    "m2.large_after": ("M2", r"points; `k=[0-9]+`: `[0-9.]+ % -> ([0-9.]+) %`", "percent"),
    "m2.large_change": ("M2", r"points; `k=[0-9]+`: `[0-9.]+ % -> [0-9.]+ %`, `(-[0-9.]+)` points\)", "points"),

    # Early unsettled batch normalization evaluations
    "m3.early_iteration_low": ("M3", r"iterations ([0-9]+)–[0-9]+ can show", "integer"),
    "m3.early_iteration_high": ("M3", r"iterations [0-9]+–([0-9]+) can show", "integer"),

    # The views drawn image by image, against a batched path
    "p1.small_batch": ("P1", r"\(`[0-9.]+ ms` at `B=([0-9]+)`, `[0-9.]+ ms` at", "integer"),
    "p1.medium_batch": ("P1", r"\(`[0-9.]+ ms` at `B=[0-9]+`, `[0-9.]+ ms` at `B=([0-9]+)`", "integer"),
    "p1.large_batch": ("P1", r"ms` at `B=([0-9]+)` vs `", "integer"),
    "p1.loop_small_milliseconds": ("P1", r"\(`([0-9.]+) ms` at `B=[0-9]+`, `", "number"),
    "p1.loop_medium_milliseconds": ("P1", r"\(`[0-9.]+ ms` at `B=[0-9]+`, `([0-9.]+) ms` at", "number"),
    "p1.loop_large_milliseconds": ("P1", r"`([0-9.]+) ms` at `B=[0-9]+` vs `", "number"),
    "p1.batched_small_milliseconds": ("P1", r"vs `([0-9.]+) / [0-9.]+ / [0-9.]+ ms` batched", "number"),
    "p1.batched_medium_milliseconds": ("P1", r"vs `[0-9.]+ / ([0-9.]+) / [0-9.]+ ms` batched", "number"),
    "p1.batched_large_milliseconds": ("P1", r"vs `[0-9.]+ / [0-9.]+ / ([0-9.]+) ms` batched", "number"),
    "p1.slowdown_low": ("P1", r"`([0-9.]+)–[0-9.]+×` slower than batched GPU\)", "number"),
    "p1.slowdown_high": ("P1", r"`[0-9.]+–([0-9.]+)×` slower than batched GPU\)", "number"),
    "p1.kernels_low": ("P1", r"Launches ([0-9 ]+)–[0-9 ]+ tiny", "integer"),
    "p1.kernels_high": ("P1", r"Launches [0-9 ]+–([0-9 ]+) tiny", "integer"),
    "p1.discarded_reports": ("P1", r"formats ([0-9]+) discarded report strings", "integer"),
    "p1.expected_low": ("P1", r"\(([0-9]+)–[0-9]+× expected view-generation speedup\)", "integer"),
    "p1.expected_high": ("P1", r"\([0-9]+–([0-9]+)× expected view-generation speedup\)", "integer"),

    # The projection head run by the evaluation for nothing
    "p2.slowdown": ("P2", r"\(`\+([0-9.]+) %` on compact", "percent"),
    "p2.compact_head": ("P2", r"on compact `(\[[0-9, ]+\])` SimCLR", "text"),
    "p2.without_head_milliseconds": ("P2", r"`([0-9.]+) ms` vs `[0-9.]+ ms` over", "number"),
    "p2.with_head_milliseconds": ("P2", r"`[0-9.]+ ms` vs `([0-9.]+) ms` over", "number"),
    "p2.timed_batches": ("P2", r"over ([0-9]+)×[0-9]+ images", "integer"),
    "p2.timed_batch_size": ("P2", r"over [0-9]+×([0-9]+) images", "integer"),
    "p2.head_millions_low": ("P2", r"Evaluation runs the ([0-9.]+)M–[0-9.]+M `projection_head`", "number"),
    "p2.head_millions_high": ("P2", r"Evaluation runs the [0-9.]+M–([0-9.]+)M `projection_head`", "number"),
    "p2.barlow_param_share_low": ("P2", r"`([0-9]+)–[0-9]+ %` of Barlow Twins parameters", "integer"),
    "p2.barlow_param_share_high": ("P2", r"`[0-9]+–([0-9]+) %` of Barlow Twins parameters", "integer"),
    "p2.images_per_checkpoint": ("P2", r"on up to ([0-9 ]+) images/checkpoint", "integer"),

    # The k-NN search and the effective rank on the CPU
    "p3.reference_count": ("P3", r"@ \[F, ([0-9 ]+)\]` \+ `topk`", "integer"),
    "p3.bank_megabytes": ("P3", r"reference bank is only `([0-9]+) MB` on GPU", "integer"),
    "p3.decomposition_gibibytes": ("P3", r"on CPU \(`([0-9.]+) GiB` and", "number"),

    # The verified non-issues quoted by the last chapter, read so that it stops building if one is withdrawn
    "non_issues.info_nce_denominator": ("non_issues", r"uses exact `([0-9N -]+)` self-masked denominator", "text"),
    "non_issues.barlow_epsilon": ("non_issues", r"with `eps = ([0-9e.-]+)` inside `sqrt`", "text"),
    "non_issues.collapse_measure": ("non_issues", r"implements exact (SimSiam) collapse std", "text"),
    "non_issues.batch_leak": ("non_issues", r"(Multi-GPU / MoCo BN leakage) does not apply", "text"),
    "non_issues.independent_views": ("non_issues", r"`create_views` produces (independent RNG draws)", "text"),
    "non_issues.no_self_overlap": ("non_issues", r"k-NN queries test against train with (zero self-overlap)", "text"),

    # The startup and evaluation input of a large data set
    "p4.record_millions": ("P4", r"re-materializes all ([0-9.]+)M `SerializedRecords`", "number"),
    "p4.memory_ratio": ("P4", r"\(~([0-9]+)× less RAM\)", "integer"),
    "p4.unpickle_count": ("P4", r"unpickles `SerializedRecords` up to ([0-9]+) times", "integer"),
    "p4.decoded_thousands": ("P4", r"decodes ~([0-9]+)k reference \+ test JPEGs twice", "integer"),
}


def build_block_grid(source_blocks: int, shorter_blocks: int, deeper_blocks: int,
                     target_blocks: int) -> List[List[float]]:
    """
    Draws the backbones of the transfer scene of the bugs chapter as a grid: one row per backbone (the self-supervised
    source without the pooling after its last block, then the targets with it, shorter, deeper and as deep), one
    column per convolution block of the deepest backbone and a last column for the max pooling, 1 for a block, 0.5 for
    the pooling and 0 for an empty slot.

    Args:
        source_blocks (int): The blocks of the self-supervised source backbone.
        shorter_blocks (int): The blocks of the shorter target, whose transfer loads.
        deeper_blocks (int): The blocks of the deeper target, whose transfer loads.
        target_blocks (int): The blocks of the target as deep as the source, whose transfer is refused.

    Returns:
        List[List[float]]: The rows of the grid, the source first.
    """
    column_count = max(source_blocks, shorter_blocks, deeper_blocks, target_blocks)
    rows = [[1.0] * source_blocks + [0.0] * (column_count - source_blocks) + [0.0]]
    for block_count in [shorter_blocks, deeper_blocks, target_blocks]:
        rows.append([1.0] * block_count + [0.0] * (column_count - block_count) + [0.5])
    return rows


def build_flip_grid(flip_probability: float) -> List[List[float]]:
    """
    Draws the flips of the counted shapes scene of the accuracy chapter: one row per flip state of the first view
    (none, left-right, up-down, both) and one column per state of the second view, each cell the probability of that
    pair of states, the diagonal holding the pairs of the same orientation. Both flips are drawn on their own with the
    same probability for every view.

    Args:
        flip_probability (float): The probability of each flip, the same for both flips.

    Returns:
        List[List[float]]: The 4 x 4 probabilities, rows for the first view and columns for the second.
    """
    # Probability of each flip state of one view: none, left-right only, up-down only, both
    state_probabilities = [(1.0 - flip_probability) ** 2, flip_probability * (1.0 - flip_probability),
                           (1.0 - flip_probability) * flip_probability, flip_probability ** 2]
    return [[round(first * second, 4) for second in state_probabilities] for first in state_probabilities]


def build_vote_grid(neighbours: int, references_per_class: int) -> List[List[int]]:
    """
    Draws the vote of the k-NN scene of the metrics chapter: one row of one cell per voting neighbour, 1 for the
    neighbours the right class can give at best (its reference images, all of them nearest for a perfect encoder) and
    0 for the neighbours left to the other classes.

    Args:
        neighbours (int): The neighbours voting for the class of a test image.
        references_per_class (int): The reference images of a class.

    Returns:
        List[List[int]]: The single row of the grid.
    """
    right_class_votes = min(neighbours, references_per_class)
    return [[1] * right_class_votes + [0] * (neighbours - right_class_votes)]


def check_close(name: str, computed: float, written: float, tolerance: float) -> None:
    """
    Stops the build when a value recomputed from the numbers of the report disagrees with the value the report writes,
    so that the chapters never show a pair of numbers that contradict each other.

    Args:
        name (str): The fact checked, named in the error.
        computed (float): The value recomputed from other numbers of the report.
        written (float): The value the report writes.
        tolerance (float): The largest difference accepted, for the rounding of the report.

    Raises:
        ValueError: If the values differ by more than the tolerance.
    """
    if abs(computed - written) > tolerance:
        raise ValueError(f"{name}: recomputed {computed}, the report writes {written}.")


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts and worked examples from the numbers read: the bars of the black share, the
    redundancy pressure of Barlow Twins at every width, the orientation grid of the flips of the counted shapes
    templates, the parameters of their heads, the bars of the centering and of the timings, and the grid of the
    transfer, after checking every gain, gap, ratio and share the report writes against the numbers it recomputes
    them from.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If the setups of both ablations differ, or a gain, gap, ratio, share or pressure recomputed from
            the numbers of the report disagrees with the one it writes.
    """
    # Both ablations of the accuracy chapter ran with the same setup
    for name in ["classes", "image_size", "batch_size"]:
        if facts[f"setup.{name}"] != facts[f"l2.{name}"]:
            raise ValueError(f"The letterbox and projector ablations of the report differ in {name}.")
    if facts["l1.letterbox_ratio"] != facts["l1.aspect_second"]:
        raise ValueError("The letterbox ratio of the ablation is not the ratio of the second black share measured.")

    # Gains and gaps of the ablations, recomputed from their accuracies
    check_close(name="l1.window_knn_gain", computed=facts["l1.window_knn"] - facts["l1.repository_knn"],
                written=facts["l1.window_knn_gain"], tolerance=1e-4)
    check_close(name="l1.window_linear_gain", computed=facts["l1.window_linear"] - facts["l1.repository_linear"],
                written=facts["l1.window_linear_gain"], tolerance=1e-4)
    check_close(name="l2.narrow_gap", computed=facts["l2.narrow_knn"] - facts["l2.wide_knn"],
                written=facts["l2.narrow_gap"], tolerance=1e-4)
    check_close(name="l6.knn_gap", computed=facts["l6.normalized_knn"] - facts["l6.plain_knn"],
                written=facts["l6.knn_gap"], tolerance=1e-4)
    check_close(name="l6.linear_gap", computed=facts["l6.normalized_linear"] - facts["l6.plain_linear"],
                written=facts["l6.linear_gap"], tolerance=1e-4)
    for run_name in ["simclr", "normalized", "wide", "narrow"]:
        check_close(name=f"m2.{run_name}_gain", computed=facts[f"m2.{run_name}_after"] - facts[f"m2.{run_name}_before"],
                    written=facts[f"m2.{run_name}_gain"], tolerance=1e-4)
    for size_name in ["small", "large"]:
        check_close(name=f"m2.{size_name}_change",
                    computed=facts[f"m2.{size_name}_after"] - facts[f"m2.{size_name}_before"],
                    written=facts[f"m2.{size_name}_change"], tolerance=1e-4)
        check_close(name=f"m2.status_change_{size_name}", computed=facts[f"m2.{size_name}_change"],
                    written=facts[f"m2.status_change_{size_name}"], tolerance=1e-4)

    # The range of the centering gains written in the status of the finding, recomputed from the four short runs
    short_gains = [facts[f"m2.{run_name}_gain"] for run_name in ["simclr", "normalized", "wide", "narrow"]]
    check_close(name="m2.status_gain_low", computed=min(short_gains), written=facts["m2.status_gain_low"],
                tolerance=1e-4)
    check_close(name="m2.status_gain_high", computed=max(short_gains), written=facts["m2.status_gain_high"],
                tolerance=1e-4)

    # Redundancy pressure per feature of Barlow Twins, (D - 1) x weight, at the width of the paper, of the template,
    # of the synthetic shapes file and of both projectors of the width ablation
    weight = facts["l2.weight"]
    paper_pressure = (facts["l2.paper_dimension"] - 1) * weight
    template_pressure = (facts["l2.template_dimension"] - 1) * weight
    small_pressure = (facts["l2.small_dimension"] - 1) * weight
    wide_pressure = (facts["l2.wide_dimension"] - 1) * facts["l2.wide_weight"]
    narrow_pressure = (facts["l2.narrow_dimension"] - 1) * facts["l2.narrow_weight"]
    check_close(name="l2.template_pressure", computed=template_pressure, written=facts["l2.template_pressure"],
                tolerance=0.05)
    check_close(name="l2.small_pressure", computed=small_pressure, written=facts["l2.small_pressure"], tolerance=1e-3)
    if round(paper_pressure / template_pressure) != facts["l2.template_weaker"] or \
            round(paper_pressure / small_pressure) != facts["l2.small_weaker"]:
        raise ValueError("The redundancy pressures of the report do not give its 'weaker' ratios.")
    check_close(name="l2 equal pressures of the width ablation", computed=narrow_pressure, written=wide_pressure,
                tolerance=0.1)

    # Flips of the counted shapes templates: the pairs of the same orientation are the diagonal of the flip grid
    flip_grid = build_flip_grid(flip_probability=facts["l3.flip_probability"])
    same_orientation = sum(flip_grid[index][index] for index in range(len(flip_grid)))
    check_close(name="l3.flipped_pairs", computed=1.0 - same_orientation, written=facts["l3.flipped_pairs"],
                tolerance=1e-4)

    # Parameters of the heads of the counted shapes templates against their backbone, and their share of the weights
    backbone_parameters = facts["l3.backbone_thousands"] * 1000
    simclr_head_parameters = facts["l3.simclr_head_millions"] * 1e6
    barlow_head_parameters = facts["l3.barlow_head_millions"] * 1e6
    if math.floor(100 * simclr_head_parameters / (simclr_head_parameters + backbone_parameters)) != \
            facts["l3.head_share_low"] or \
            math.floor(100 * barlow_head_parameters / (barlow_head_parameters + backbone_parameters)) != \
            facts["l3.head_share_high"]:
        raise ValueError("The head and backbone parameters of the report do not give its share of the weights.")

    # The 64-channel template expands its representation into the projector
    if facts["l4.projector_width"] / facts["l4.width"] != facts["l4.expansion"]:
        raise ValueError("The projector and backbone widths of the report do not give its expansion.")

    # The truncated blur: its half-width in sigmas and the value of the Gaussian where the kernel cuts it
    half_width_sigmas = (facts["l6.blur_kernel"] - 1) / 2 / facts["l6.blur_sigma"]
    check_close(name="l6.blur_half_width_sigmas", computed=half_width_sigmas,
                written=facts["l6.blur_half_width_sigmas"], tolerance=1e-3)
    check_close(name="l6.blur_cut", computed=math.exp(-half_width_sigmas ** 2 / 2), written=facts["l6.blur_cut"],
                tolerance=1e-3)

    # Timings: the views image by image against the batched views, and the evaluation with and without the head
    for batch_name in ["small", "medium", "large"]:
        if facts[f"p1.loop_{batch_name}_milliseconds"] <= facts[f"p1.batched_{batch_name}_milliseconds"]:
            raise ValueError(f"The batched views are not faster at the {batch_name} batch of the report.")
    medium_ratio = facts["p1.loop_medium_milliseconds"] / facts["p1.batched_medium_milliseconds"]
    large_ratio = facts["p1.loop_large_milliseconds"] / facts["p1.batched_large_milliseconds"]
    if round(medium_ratio, 1) != facts["p1.slowdown_low"] or round(large_ratio, 1) != facts["p1.slowdown_high"]:
        raise ValueError("The timings of the views of the report do not give its slowdown range.")
    check_close(name="p2.slowdown",
                computed=facts["p2.with_head_milliseconds"] / facts["p2.without_head_milliseconds"] - 1.0,
                written=facts["p2.slowdown"], tolerance=1e-4)

    # The vote of the k-NN: the right class gives at most its reference images
    check_close(name="m1.wrong_share_minimum",
                computed=1.0 - min(facts["m1.neighbours"], facts["m1.references_per_class"]) / facts["m1.neighbours"],
                written=facts["m1.wrong_share_minimum"], tolerance=1e-4)

    return {
        "audit.accuracy_measured": sum(1 for name, value in facts.items()
                                       if name.startswith("L") and name.endswith(".status") and "GB10" in value),
        "b1.block_grid": build_block_grid(source_blocks=facts["b1.source_blocks"],
                                          shorter_blocks=facts["b1.shorter_blocks"],
                                          deeper_blocks=facts["b1.deeper_blocks"],
                                          target_blocks=facts["b1.target_blocks"]),
        "l1.black_share_bars": [facts["l1.black_share_first"], facts["l1.black_share_second"],
                                facts["l1.black_share_third"]],
        "l1.aspect_labels": [facts["l1.aspect_first"], facts["l1.aspect_second"], facts["l1.aspect_third"]],
        "l2.paper_pressure": round(paper_pressure, 2),
        "l2.template_pressure_recomputed": round(template_pressure, 2),
        "l2.small_pressure_recomputed": round(small_pressure, 2),
        "l2.wide_pressure": round(wide_pressure, 2),
        "l2.narrow_pressure": round(narrow_pressure, 2),
        "l2.pressure_bars": [round(paper_pressure, 2), round(template_pressure, 2), round(small_pressure, 2)],
        "l3.orientation_grid": [[1 if row_index == column_index else 0 for column_index in range(len(flip_grid))]
                                for row_index in range(len(flip_grid))],
        "l3.same_orientation": round(same_orientation, 4),
        "l3.parameter_bars": [backbone_parameters, simclr_head_parameters, barlow_head_parameters],
        "l3.backbone_parameters": backbone_parameters,
        "m2.gain_bars": [facts["m2.simclr_gain"], facts["m2.normalized_gain"], facts["m2.wide_gain"],
                         facts["m2.narrow_gain"], abs(facts["m2.small_change"]), abs(facts["m2.large_change"])],
        "p1.loop_bars": [facts["p1.loop_small_milliseconds"], facts["p1.loop_medium_milliseconds"],
                         facts["p1.loop_large_milliseconds"]],
        "p1.batched_bars": [facts["p1.batched_small_milliseconds"], facts["p1.batched_medium_milliseconds"],
                            facts["p1.batched_large_milliseconds"]],
        "p2.timed_images": facts["p2.timed_batches"] * facts["p2.timed_batch_size"],
    }


def check_configurations(facts: Dict[str, Any], repository_root: Path) -> Dict[str, Any]:
    """
    Reads the self-supervised configuration files the chapters show and checks them against the report, so that a
    video never shows a setting of a file next to a claim of the report that the file no longer supports: the
    letterbox and crop of the ImageNet-22k template, its Barlow Twins weight and widths, its k-NN vote, the flips,
    black-out and pooling of the counted shapes templates, and the optimization defaults of every template.

    Args:
        facts (Dict[str, Any]): The facts read from the report and derived from it.
        repository_root (Path): The root of the repository, holding CONFIGURATION_FOLDER.

    Returns:
        Dict[str, Any]: The facts read from the files: the k-NN vote grid of the template and its settings.

    Raises:
        ValueError: If a configuration file disagrees with the report.
    """
    configuration_folder = repository_root / CONFIGURATION_FOLDER
    example = yaml.safe_load(stream=(configuration_folder / EXAMPLE_CONFIGURATION_NAME).read_text(encoding="utf-8"))

    # The ImageNet-22k template letterboxes its images and crops the views anywhere on the padded canvas
    if example["Data"]["image_settings"]["keep_ratio"] is not True or \
            example["Data"]["data_augmentation"]["types"]["random_crop"]["activated"] is not True or \
            example["Data"]["image_settings"]["size"] != facts["l1.canvas_size"]:
        raise ValueError("The ImageNet-22k template no longer letterboxes and crops its views as the report says.")

    # Its Barlow Twins weight, projector width and backbone widths
    widths = [block[1] for block in example["Backbone"]["convolutions"].values()]
    if example["ProjectionHead"]["barlow_twins"]["off_diagonal_weight"] != facts["l2.weight"] or \
            example["ProjectionHead"]["fully_connected"][-1] != facts["l2.template_dimension"] or \
            len(widths) != facts["l4.block_count"] or set(widths) != {facts["l4.width"]}:
        raise ValueError("The head or backbone of the ImageNet-22k template differs from the report.")

    # Its k-NN vote, shown as a grid of voters
    evaluation = example["ExperimentConfiguration"]["evaluation"]
    if evaluation["number_neighbours"] != facts["m1.neighbours"] or \
            evaluation["number_reference_images_per_class"] != facts["m1.references_per_class"]:
        raise ValueError("The k-NN settings of the ImageNet-22k template differ from the report.")

    # The counted shapes templates flatten the map while flipping both ways and blacking out the second view
    for configuration_name in COUNTED_SHAPES_CONFIGURATION_NAMES:
        counted = yaml.safe_load(stream=(configuration_folder / configuration_name).read_text(encoding="utf-8"))
        types = counted["Data"]["data_augmentation"]["types"]
        flips = [types[flip_name] for flip_name in ["random_left_right_flip", "random_up_down_flip"]]
        if counted["ProjectionHead"]["global_pooling"] != "flatten" or not types["random_black_out"]["activated"] or \
                any(not flip["activated"] or flip["probability"] != facts["l3.flip_probability"] for flip in flips):
            raise ValueError(f"{configuration_name} no longer holds the contradictions the report describes.")

    # Every self-supervised template trains with a constant Adam, no warmup, no weight decay and no averaging
    configuration_paths = sorted(configuration_folder.glob(pattern="*.yaml"))
    if len(configuration_paths) != facts["l5.configuration_count"]:
        raise ValueError(f"{len(configuration_paths)} self-supervised templates, the report counts "
                         f"{facts['l5.configuration_count']}.")
    for configuration_path in configuration_paths:
        optimization = yaml.safe_load(stream=configuration_path.read_text(encoding="utf-8"))["Optimization"]
        if optimization["optimizer"] != "adam" or optimization["learning_rate_schedule"] != "constant" or \
                optimization["warmup_iterations"] != 0 or optimization["weight_decay"] != 0.0 or \
                optimization["exponential_moving_average"]["activated"]:
            raise ValueError(f"{configuration_path.name} no longer uses the optimization defaults of the report.")

    return {"m1.vote_grid": build_vote_grid(neighbours=evaluation["number_neighbours"],
                                            references_per_class=evaluation["number_reference_images_per_class"])}


def build_navigation_facts() -> Dict[str, Any]:
    """
    Produces the chapter counts, per-chapter finding totals, and positional indices for the on-screen navigation
    headers and agendas of the self-supervised learning audit video so no storyboard carries hard-coded cardinal counts.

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
        "nav.ch4_speed_total": NAVIGATION_CHAPTER_4_SPEED_PRIORITY,
        "nav.ch4_total": (NAVIGATION_CHAPTER_4_METRICS_PRIORITY + NAVIGATION_CHAPTER_4_METRICS_SMALLER
                          + NAVIGATION_CHAPTER_4_SPEED_PRIORITY),
    }

    # Add numbered position tokens so agendas and top screen markers interpolate clean integer indices
    for position_index in range(1, NAVIGATION_MAXIMUM_POSITION + 1):
        navigation_facts[f"nav.pos_{position_index}"] = position_index
    return navigation_facts


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the self-supervised learning audit video from its report and checks the configuration files it
    shows; the video has no image figure, its charts being drawn by the diagram elements of the storyboards from these
    facts.

    Args:
        output_folder (Path): The figures folder of the series in the cache (facts.json is written there by the runner).
        experiments_folder (Path): The folder of the audit reports, documentation/task_audit.
        force (bool): Unused, nothing being cached.

    Returns:
        Dict[str, Any]: The facts of the series.
    """
    facts = build_series_facts(report_path=experiments_folder / REPORT_NAME, fact_patterns=FACT_PATTERNS,
                               derive_facts=derive_facts)
    facts.update(check_configurations(facts=facts, repository_root=find_repository_root()))
    facts.update(build_navigation_facts())
    return facts
