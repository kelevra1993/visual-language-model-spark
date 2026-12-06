"""
Facts of the keypoint detection audit video (audit_tutorials/storyboards/07_keypoint_detection), read from
documentation/task_audit/keypoint_detection.md by the shared reader audit_reader.py: the scorecard of the report, the
severity and status of every finding, and every number the chapters quote (the higher resolution branch ablation, the
diluted push loss, the grouping checks on a converged checkpoint and the refuted continuous tag distance, the memory and
time of the heatmap loss, the grouping speed), each read from the section of its finding so that a changed report
changes the video, or stops the build when a number is gone. The script also runs the grouping of the repository
(match_candidates_to_objects of vision_training/models/keypoints/keypoint_grouping.py) on the counterexample of the
report, and computes the curves and tensor sizes the diagrams draw from the formulas of the code. Started by
audit_tutorials/figures/make_figures.py, which writes the facts to facts.json for the storyboards.
"""

import math

import numpy as np

from pathlib import Path
from scipy.optimize import linear_sum_assignment
from typing import Any, Dict, List

from audit_tutorials.figures.audit_reader import build_series_facts
from vision_training.models.keypoints.keypoint_grouping import (TAG_DISTANCE_COST, UNMATCHED_COST,
                                                                match_candidates_to_objects)

# Report of the series, in the folder of the audit reports given as the experiments folder of the build
REPORT_NAME = "keypoint_detection.md"

# Bytes of one float32 value, and of a gibibyte and a decimal gigabyte, for the tensor sizes the report quotes
FLOAT32_BYTES = 4
GIBIBYTE_BYTES = 2 ** 30
GIGABYTE_BYTES = 1e9

# Structural navigation counts of the single-video keypoint detection audit series
NAVIGATION_CHAPTER_COUNT = 5
NAVIGATION_STORY_STEPS = 5
NAVIGATION_CHAPTER_2_PRIORITY = 8
NAVIGATION_CHAPTER_2_SMALLER = 5
NAVIGATION_CHAPTER_3_PRIORITY = 4
NAVIGATION_CHAPTER_3_SMALLER = 2
NAVIGATION_CHAPTER_4_METRICS_PRIORITY = 1
NAVIGATION_CHAPTER_4_METRICS_SMALLER = 1
NAVIGATION_CHAPTER_4_SPEED_TOTAL = 5
NAVIGATION_CHAPTER_4_SMALLER_PARTS = 2
NAVIGATION_MAXIMUM_POSITION = 13

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'overview:<ID>' or
# 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 measurements, and the model of the ablations, from the introduction
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.first_measurement_date": ("report", r"on NVIDIA GB10 \(`([0-9-]+)`–`[0-9-]+`\)", "text"),
    "audit.last_measurement_date": ("report", r"on NVIDIA GB10 \(`[0-9-]+`–`([0-9-]+)`\)", "text"),
    "audit.checkpoint": ("B3", r"`(Iteration_[0-9]+)` EMA", "text"),

    # The ablation of the higher resolution branch input: its setup
    "b7.image_size": ("B7", r"GB10 Real `([0-9]+)×[0-9]+` `C=[0-9]+` `KeypointDetector` Ablation", "integer"),
    "b7.channels": ("B7", r"`C=([0-9]+)` `KeypointDetector` Ablation", "integer"),
    "b7.class_count": ("B7", r"\(([0-9]+)-class `synthetic_shapes`", "integer"),
    "b7.steps": ("B7", r"`synthetic_shapes`, ([0-9 ]+) cosine steps", "integer"),
    "b7.batch_size": ("B7", r"cosine steps, `B=([0-9]+)`", "integer"),
    "b7.seed": ("B7", r"identical seed ([0-9]+) &", "integer"),

    # The repository run and the run with the detached sigmoid heatmaps fed to the branch
    "b7.repository_parameters": ("B7", r"attached tags, `([0-9 ]+)` params", "integer"),
    "b7.repository_seconds": ("B7", r"`[0-9 ]+` params, `([0-9 .]+) s`\)", "number"),
    "b7.fixed_parameters": ("B7", r"`([0-9 ]+)` params = `-", "integer"),
    "b7.fixed_seconds": ("B7", r"fewer, `([0-9 .]+) s` faster", "number"),
    "b7.parameter_change": ("B7", r"params = `(-[0-9.]+) %` fewer", "percent"),
    "b7.repository_live": ("B7", r"LIVE `([0-9.]+) %` / EMA", "percent"),
    "b7.repository_ema": ("B7", r"/ EMA \*\*`([0-9.]+) %`\*\* OKS", "percent"),
    "b7.fixed_live": ("B7", r"LIVE \*\*`([0-9.]+) %` \(`\+[0-9.]+` points\)\*\*", "percent"),
    "b7.fixed_ema": ("B7", r"EMA \*\*`([0-9.]+) %` \(`\+[0-9.]+` points!\)\*\*", "percent"),
    "b7.live_gain": ("B7", r"\(`(\+[0-9.]+)` points\)\*\* / EMA", "points"),
    "b7.ema_gain": ("B7", r"EMA \*\*`[0-9.]+ %` \(`(\+[0-9.]+)` points!\)\*\*", "points"),
    "b7.repository_pull": ("B7", r"`raw_pull = ([0-9.]+)`, LIVE", "number"),
    "b7.fixed_pull": ("B7", r"\*\*`raw_pull = ([0-9.]+)` \(", "number"),
    "b7.pull_ratio": ("B7", r"`([0-9.]+)×` lower!", "number"),
    "b7.repository_intra": ("B7", r"tag `intra = ([0-9.]+)`, `inter", "number"),
    "b7.repository_inter": ("B7", r"`inter = ([0-9.]+)` \(`ratio", "number"),
    "b7.repository_ratio": ("B7", r"\(`ratio = ([0-9.]+)`\)", "number"),
    "b7.fixed_intra": ("B7", r"cut in half \(`[0-9.]+ -> ([0-9.]+)`\)", "number"),
    "b7.fixed_inter": ("B7", r"`inter = ([0-9.]+)`, \*\*`inter / intra`", "number"),
    "b7.fixed_ratio": ("B7", r"`inter / intra` jumped `[0-9.]+×` \(`[0-9.]+ -> ([0-9.]+)`\)", "number"),
    "b7.ratio_gain": ("B7", r"`inter / intra` jumped `([0-9.]+)×`", "number"),
    "b7.deconv_channels": ("B7", r"doubles deconv input channels \(`([0-9]+)` channels", "integer"),
    "b7.ema_at_half_gain": ("B7", r"`EMA @0\.5 = [0-9.]+ %` `(\+[0-9.]+)` points", "points"),
    "b7.fixed_threshold_gain": ("B7", r"`fix@0\.5 = [0-9.]+ %` \*\*`(\+[0-9.]+)` points EMA!\*\*", "points"),

    # The push and pull losses averaged over the whole batch, and the third run of the ablation
    "b2.zero_pair_share": ("B2", r"~`([0-9.]+) %` of images have zero same-class pairs", "percent"),
    "b2.dilution": ("B2", r"`tag_push_weight` by \*\*~([0-9]+)×\*\*", "integer"),
    "b2.configured_push_weight": ("B2", r"\(`([0-9.]+) -> ~[0-9.]+`\) relative", "number"),
    "b2.effective_push_weight": ("B2", r"\(`[0-9.]+ -> ~([0-9.]+)`\) relative", "number"),
    "b2.repository_push_start": ("B2", r"never decreased \(`([0-9.]+) -> [0-9.]+`\)", "number"),
    "b2.repository_push_end": ("B2", r"never decreased \(`[0-9.]+ -> ([0-9.]+)`\)", "number"),
    "b2.coco_pull_dilution": ("B2", r"pull is diluted ~([0-9]+)× and push", "integer"),
    "b2.coco_push_dilution": ("B2", r"and push ~([0-9]+)×\.", "integer"),
    "b2.probe_steps": ("B2", r"In a ([0-9]+)-step COCO-mix", "integer"),
    "b2.probe_multi_instance": ("B2", r"COCO-mix \(`([0-9.]+) %` multi-instance\)", "percent"),
    "b2.probe_inter_gain": ("B2", r"boosted inter-object separation `\+([0-9.]+) %`", "percent"),
    "b2.probe_intra_before": ("B2", r"widened intra spread \(`([0-9.]+) -> [0-9.]+`\)", "number"),
    "b2.probe_intra_after": ("B2", r"widened intra spread \(`[0-9.]+ -> ([0-9.]+)`\)", "number"),
    "b2.probe_accuracy_before": ("B2", r"accuracy \(`([0-9.]+) % -> [0-9.]+ %`\)", "percent"),
    "b2.probe_accuracy_after": ("B2", r"accuracy \(`[0-9.]+ % -> ([0-9.]+) %`\)", "percent"),
    "b2.third_run_push_weight": ("B2", r"reduced `push_w = ([0-9.]+)`", "number"),
    "b2.third_run_inter_gain": ("B2", r"rose \*\*`\+([0-9.]+) %`\*\* over `E1`", "percent"),
    "b2.third_run_inter": ("B2", r"over `E1` \(`[0-9.]+ -> ([0-9.]+)`", "number"),
    "b2.third_run_ratio": ("B2", r"`inter/intra` reached \*\*`([0-9.]+)` \(", "number"),
    "b2.third_run_live": ("B2", r"LIVE OKS mAP \(`([0-9.]+) %` vs", "percent"),
    "b2.third_run_ema": ("B2", r"EMA `([0-9.]+) %` vs `[0-9.]+ %` due to", "percent"),
    "b2.third_run_intra": ("B2", r"`intra` widening `[0-9.]+ -> ([0-9.]+)`", "number"),
    "b2.push_weight_low": ("B2", r"\(e\.g\. `([0-9.]+)`–`[0-9.]+` instead of", "number"),
    "b2.push_weight_high": ("B2", r"\(e\.g\. `[0-9.]+`–`([0-9.]+)` instead of", "number"),

    # The counterexample of the Hungarian matching keeping invalid edges
    "b1.near_candidate_tag": ("B1", r"`candidate_tags=\[([0-9.]+), [0-9.]+\]`", "number"),
    "b1.far_candidate_tag": ("B1", r"`candidate_tags=\[[0-9.]+, ([0-9.]+)\]`", "number"),
    "b1.first_object_tag": ("B1", r"`object_tags=\[\[([0-9.]+)\], \[[0-9.]+\]\]`", "number"),
    "b1.second_object_tag": ("B1", r"`object_tags=\[\[[0-9.]+\], \[([0-9.]+)\]\]`", "number"),
    "b1.tag_threshold": ("B1", r"`tag_threshold=([0-9.]+)` returns", "number"),

    # The rounded tag distance, and the continuous distance refuted on the converged checkpoint
    "b3.rounding_limit": ("B3", r"collapses every distance `< ([0-9.]+)` to", "number"),
    "b3.image_count": ("B3", r"all `([0-9 ]+)` `test_first_1024` images", "integer"),
    "b3.weights": ("B3", r"\(`w = ([0-9, ]+)`\)", "text"),
    "b3.repository_map": ("B3", r"crashed OKS mAP@\[0\.5:0\.95\] from `([0-9.]+) %`", "percent"),
    "b3.continuous_low": ("B3", r"down to `([0-9.]+) %–[0-9.]+ %` \(`-[0-9.]+` to", "percent"),
    "b3.continuous_high": ("B3", r"down to `[0-9.]+ %–([0-9.]+) %` \(`-[0-9.]+` to", "percent"),
    "b3.smallest_drop": ("B3", r"\(`(-[0-9.]+)` to `-[0-9.]+` points!\)", "points"),
    "b3.largest_drop": ("B3", r"\(`-[0-9.]+` to `(-[0-9.]+)` points!\)", "points"),
    "b3.default_threshold": ("B3", r"points!\)\*\* at `thr = ([0-9.]+)`", "number"),
    "b3.low_threshold": ("B3", r"points!\) at `thr = ([0-9.]+)`!", "number"),
    "b3.low_threshold_repository_map": ("B3", r"and from `([0-9.]+) %` down to", "percent"),
    "b3.low_threshold_continuous_low": ("B3", r"and from `[0-9.]+ %` down to `([0-9.]+) %–", "percent"),
    "b3.low_threshold_continuous_high": ("B3", r"down to `[0-9.]+ %–([0-9.]+) %` \(`-[0-9.]+` points!\) at", "percent"),
    "b3.low_threshold_drop": ("B3", r"\(`(-[0-9.]+)` points!\) at `thr", "points"),
    "b3.keypoint_threshold": ("B3", r"When `keypoint_threshold = ([0-9.]+)` admits", "number"),
    "b3.phantom_score": ("B3", r"noise objects \(`score ~([0-9.]+)`", "number"),
    "b3.repository_tag_gap": ("B3", r"tags sit only `~([0-9.]+)` apart", "number"),
    "b3.real_score": ("B3", r"steal real `([0-9.]+)` keypoints", "number"),
    "b3.closer_by": ("B3", r"happens to be `([0-9.]+)` closer", "number"),

    # The grouping order and weighted mean of the zero-retraining fix, and the deployment cutoff
    "m1.image_count": ("M1", r"converged `Iteration_6000` EMA \(`([0-9 ]+)` test images\)", "integer"),
    "m1.map_half": ("M1", r"beat repo at \*\*`([0-9.]+) %` @0\.5", "percent"),
    "m1.gain_half": ("M1", r"@0\.5 \(`(\+[0-9.]+)` points\)", "points"),
    "m1.map_three_quarters": ("M1", r"`([0-9.]+) %` @0\.75", "percent"),
    "m1.gain_three_quarters": ("M1", r"@0\.75 \(`(\+[0-9.]+)` points\)", "points"),
    "m1.map": ("M1", r"`([0-9.]+) %` @\[0\.5:0\.95\] \(`\+", "percent"),
    "m1.gain": ("M1", r"@\[0\.5:0\.95\] \(`(\+[0-9.]+)` points\)", "points"),
    "m1.weak_score": ("M1", r"weights `([0-9.]+)` peaks equally", "number"),
    "m1.strong_score": ("M1", r"equally with `([0-9.]+)` peaks", "number"),
    "m1.object_score_threshold": ("M1", r"`object_score_threshold = ([0-9.]+)` makes", "number"),
    "m1.visible_keypoints": ("M1", r"with `<= ([0-9]+)` visible keypoints", "integer"),
    "m1.keypoint_count": ("M1", r"\(`max = [0-9]+/([0-9]+) = ", "integer"),
    "m1.best_score": ("M1", r"`max = [0-9]+/[0-9]+ = ([0-9.]+) <", "number"),

    # The DARK offsets shrunk by the peak cell set to one, and the plateaus of the FP16 sigmoid
    "b4.maximum_bias": ("B4", r"up to `([0-9.]+) %` systematic shrinkage", "percent"),
    "b5.fp16_logit": ("B5", r"whenever `logit >= ([0-9.]+)`", "number"),

    # The bilinear upsampling of the tags and the nearest-cell gather revised on the converged checkpoint
    "b8.unsupervised_share": ("B8", r"mixes `([0-9.]+) %` unsupervised", "percent"),
    "b8.report_gigabytes": ("B8", r"\(`([0-9.]+) GiB` FP32 at", "number"),
    "b8.batch_size": ("B8", r"FP32 at `B=([0-9]+), C=[0-9]+`", "integer"),
    "b8.channels": ("B8", r"FP32 at `B=[0-9]+, C=([0-9]+)`", "integer"),
    "b8.candidate_count": ("B8", r"to gather `N = ([0-9]+)` peak scalars", "integer"),
    "b8.tag_shift_mean": ("B8", r"`mean\|Δtag\| = ([0-9.]+)`", "number"),
    "b8.tag_shift_high": ("B8", r"\(`p95 = ([0-9.]+)`\)", "number"),
    "b8.drop": ("B8", r"by \*\*`(-[0-9.]+)` points\*\*", "points"),
    "b8.repository_map": ("B8", r"\(`([0-9.]+) % -> [0-9.]+ %` at `thr = 1\.0`", "percent"),
    "b8.nearest_map": ("B8", r"\(`[0-9.]+ % -> ([0-9.]+) %` at `thr = 1\.0`", "percent"),
    "b8.memory_reduction_factor": ("B8", r"slashing memory `([0-9 ]+)×`", "integer"),
    "b8.peak_gigabytes": ("B8", r"-> ([0-9.]+) GiB`\)", "number"),

    # Smaller keypoint bugs: unchecked flips and stem-only receptive field summary
    "b9.flip_corrupted_share": ("B9", r"silently corrupting `([0-9.]+) %` of left/right labels", "percent"),
    "b9.flip_degrees": ("B9", r"flips/([0-9]+)° rotation", "integer"),
    "b9.stem_blocks": ("B9", r"Traces only the ([0-9]+)-block stem", "integer"),
    "b9.stem_rf": ("B9", r"\(~([0-9]+) px RF\)", "integer"),
    "b9.hrnet_branches": ("B9", r"omits all ([0-9]+) HRNet branches", "integer"),

    # The empty COCO images and the focal loss denominator
    "l1.empty_images": ("L1", r"`([0-9 ]+)` of `[0-9 ]+` \(`[0-9.]+ %`\) COCO", "integer"),
    "l1.total_images": ("L1", r"`[0-9 ]+` of `([0-9 ]+)` \(`[0-9.]+ %`\) COCO", "integer"),
    "l1.report_share": ("L1", r"\(`([0-9.]+) %`\) COCO 2017 training", "percent"),
    "l1.cell_millions": ("L1", r"summed over ([0-9.]+)M cells", "number"),
    "l1.spike": ("L1", r"instead of `~([0-9]+)`, causing", "integer"),

    # The push term without its factor of one half
    "l2.gradient_ratio": ("L2", r"weakens push gradients by \*\*([0-9.]+)×\*\*", "number"),
    "l2.distance": ("L2", r"at `\|Δh\| = ([0-9.]+)`", "number"),
    "l2.tag_threshold": ("L2", r"margin above `tag_threshold = ([0-9.]+)`", "number"),

    # The shared heatmap and tag projection
    "l3.coco_input_channels": ("L3", r"`([0-9]+) -> [0-9]+` on COCO", "integer"),
    "l3.coco_output_channels": ("L3", r"`[0-9]+ -> ([0-9]+)` on COCO", "integer"),
    "l3.stage_input_channels": ("L3", r"`([0-9]+) -> [0-9]+` on Stage 0", "integer"),
    "l3.stage_output_channels": ("L3", r"`[0-9]+ -> ([0-9]+)` on Stage 0", "integer"),
    "l3.split_branch_width": ("L3", r"\(e\.g\. `([0-9]+) -> [0-9]+` heatmaps", "integer"),
    "l3.split_branch_outputs": ("L3", r"\(e\.g\. `[0-9]+ -> ([0-9]+)` heatmaps", "integer"),

    # The flips, rotations and smaller learning hindrances
    "l4.rotation_degrees": ("overview:L4", r"hardcoded to `±([0-9]+)°`", "integer"),
    "l4.reference_rotation_degrees": ("overview:L4", r"HigherHRNet's `±([0-9]+)°`", "integer"),
    "l4.flip_gain_low": ("L4", r"\(\+([0-9]+)–[0-9]+ AP on COCO\)", "integer"),
    "l4.flip_gain_high": ("L4", r"\(\+[0-9]+–([0-9]+) AP on COCO\)", "integer"),
    "l4.prior_bias": ("L4", r"`(-[0-9.]+)` focal prior bias", "number"),

    # Time and memory of the heatmap loss at stride 2, eager and compiled
    "p1.report_tensor_gigabytes": ("P1", r"`\[64, 243, 256, 256\]` tensor is `([0-9.]+) GiB`", "number"),
    "p1.tensor_batch_size": ("P1", r"One FP32 `\[([0-9]+), [0-9]+, [0-9]+, [0-9]+\]` tensor", "integer"),
    "p1.tensor_channels": ("P1", r"One FP32 `\[[0-9]+, ([0-9]+), [0-9]+, [0-9]+\]` tensor", "integer"),
    "p1.tensor_side": ("P1", r"One FP32 `\[[0-9]+, [0-9]+, ([0-9]+), [0-9]+\]` tensor", "integer"),
    "p1.eighth_batch_size": ("P1", r"Stride-2 \(`[0-9]+×[0-9]+`\): `B=([0-9]+) ->", "integer"),
    "p1.sixteenth_batch_size": ("P1", r"\*\*`B=([0-9]+) -> [0-9.]+ ms / [0-9.]+ GiB`\*\*, \*\*`B=", "integer"),
    "p1.thirty_second_batch_size": ("P1", r"\*\*`B=([0-9]+) -> [0-9.]+ ms / [0-9.]+ GiB`\*\* \(scaling", "integer"),
    "p1.sixty_fourth_batch_size": ("P1", r"GiB`\*\* at `B=([0-9]+)` for stride-2", "integer"),
    "p1.eighth_batch_milliseconds": ("P1", r"`B=8 -> ([0-9.]+) ms", "number"),
    "p1.eighth_batch_gibibytes": ("P1", r"`B=8 -> [0-9.]+ ms / ([0-9.]+) GiB`", "number"),
    "p1.sixteenth_batch_milliseconds": ("P1", r"\*\*`B=16 -> ([0-9.]+) ms", "number"),
    "p1.sixteenth_batch_gibibytes": ("P1", r"\*\*`B=16 -> [0-9.]+ ms / ([0-9.]+) GiB`", "number"),
    "p1.thirty_second_batch_milliseconds": ("P1", r"\*\*`B=32 -> ([0-9.]+) ms", "number"),
    "p1.thirty_second_batch_gibibytes": ("P1", r"\*\*`B=32 -> [0-9.]+ ms / ([0-9.]+) GiB`", "number"),
    "p1.sixty_fourth_batch_milliseconds": ("P1", r"\*\*`~([0-9 ]+) ms` / `~[0-9.]+ GiB`\*\* at `B=64`", "number"),
    "p1.sixty_fourth_batch_gibibytes": ("P1", r"\*\*`~[0-9 ]+ ms` / `~([0-9.]+) GiB`\*\* at `B=64`", "number"),
    "p1.compile_side": ("P1", r"`C=[0-9]+, H=([0-9]+), B=[0-9]+` input", "integer"),
    "p1.compile_batch_size": ("P1", r"`C=[0-9]+, H=[0-9]+, B=([0-9]+)` input", "integer"),
    "p1.eager_milliseconds": ("P1", r"dropped runtime from \*\*`([0-9.]+) ms -> [0-9.]+ ms`", "number"),
    "p1.compiled_milliseconds": ("P1", r"dropped runtime from \*\*`[0-9.]+ ms -> ([0-9.]+) ms`", "number"),
    "p1.speedup": ("P1", r"\(`([0-9.]+)×` faster\)\*\*", "number"),
    "p1.eager_gibibytes": ("P1", r"peak VRAM from \*\*`([0-9.]+) GiB -> [0-9.]+ GiB`", "number"),
    "p1.compiled_gibibytes": ("P1", r"peak VRAM from \*\*`[0-9.]+ GiB -> ([0-9.]+) GiB`", "number"),
    "p1.memory_ratio": ("P1", r"\(`([0-9.]+)×` less VRAM", "number"),
    "p1.saving_gibibytes": ("P1", r"saving ~`([0-9]+) GiB` at `B=64`", "integer"),
    "p1.stride4_side": ("P1", r"Stride-4 \(`([0-9]+)×[0-9]+`\)", "integer"),
    "p1.stride4_b64_milliseconds": ("P1", r"\*\*`B=64 -> ([0-9.]+) ms / [0-9.]+ GiB`\*\*", "number"),
    "p1.stride4_b64_gibibytes": ("P1", r"\*\*`B=64 -> [0-9.]+ ms / ([0-9.]+) GiB`\*\*", "number"),
    "p1.unified_memory_gibibytes": ("report", r"Spark's ([0-9]+) GiB unified memory", "integer"),

    # The sigmoid heatmaps of every training step, and the synchronizations of the targets
    "p2.report_low_gigabytes": ("P2", r"\(`([0-9.]+)–[0-9.]+ GiB` wasted per launch\)", "number"),
    "p2.report_high_gigabytes": ("P2", r"\(`[0-9.]+–([0-9.]+) GiB` wasted per launch\)", "number"),
    "p3.synchronizations": ("P3", r"causes ([0-9]+) CUDA syncs per step", "integer"),

    # The grouping skipping the empty channels, with a fast path for one candidate
    "p4.seconds_before": ("P4", r"from \*\*`([0-9.]+) s` to `[0-9.]+ s`", "number"),
    "p4.seconds_after": ("P4", r"from \*\*`[0-9.]+ s` to `([0-9.]+) s`", "number"),
    "p4.speedup": ("P4", r"`[0-9.]+ s` \(`([0-9.]+)×` faster\)\*\* with", "number"),
    "p4.image_count": ("P4", r"on all `([0-9 ]+)` `Iteration_6000` test images", "integer"),
    "p4.empty_share_low": ("P4", r"channels \(~([0-9]+)–[0-9]+ % of", "percent"),
    "p4.empty_share_high": ("P4", r"channels \(~[0-9]+–([0-9]+) % of", "percent"),
    "p4.trivial_share": ("P4", r"`1×M` channels \(~([0-9]+) % of active", "percent"),
    "p4.checkpoint_images": ("P4", r"across ([0-9 ]+) images/checkpoint", "integer"),

    # The squeeze and excitation blocks, hidden convolution, and loader CPU bottlenecks
    "p5.squeeze_blocks": ("P5", r"([0-9]+) per-conv SE blocks", "integer"),
    "p5.hidden_gigaflops": ("P5", r"\(~([0-9]+) GFLOPs", "integer"),
    "p5.hidden_width": ("P5", r"`hidden_width=([0-9]+)` at", "integer"),
    "p5.hidden_side": ("P5", r"at `([0-9]+)×[0-9]+` stride 2", "integer"),
    "p5.hidden_gibibytes": ("P5", r"GFLOPs \+ ([0-9]+) GiB activations", "integer"),
    "p5.eager_kernels": ("P5", r"~([0-9]+)\+ eager NCHW kernels", "integer"),
    "p5.ignored_regions_thousands": ("P5", r"rasterizes ~([0-9]+)k COCO", "integer"),
    "p5.cv2_speedup_low": ("P5", r"is ~([0-9]+)–[0-9]+× faster", "integer"),
    "p5.cv2_speedup_high": ("P5", r"is ~[0-9]+–([0-9]+)× faster", "integer"),
}


def match_with_invalid_edges_masked(candidate_tags: np.ndarray, candidate_scores: np.ndarray,
                                    object_tags: List[List[float]], tag_threshold: float) -> List[int]:
    """
    Matches the candidates of one keypoint to the objects as the report proposes to fix match_candidates_to_objects of
    keypoint_grouping.py, so that the bug scene of the Hungarian matching shows the outcome of the fix on the same
    counterexample: the pairs whose tag distance reaches tag_threshold cost UNMATCHED_COST, like a dummy column per
    candidate, so that the solver never trades a valid match for two invalid ones.

    Args:
        candidate_tags (np.ndarray): The [n] tags of the candidates.
        candidate_scores (np.ndarray): The [n] heatmap scores of the candidates.
        object_tags (List[List[float]]): The tags of the keypoints of every object formed so far.
        tag_threshold (float): The largest tag distance between a candidate and the mean tag of its object.

    Returns:
        List[int]: The index of the object of every candidate, -1 for the candidates starting a new object.
    """
    number_candidates, number_objects = len(candidate_tags), len(object_tags)

    # The rounded costs of the repository, the invalid pairs raised to the cost of a new object
    mean_tags = np.array([np.mean(tags) for tags in object_tags], dtype=np.float64)
    tag_distances = np.abs(candidate_tags[:, None].astype(np.float64) - mean_tags[None, :])
    costs = np.round(tag_distances) * TAG_DISTANCE_COST - candidate_scores[:, None].astype(np.float64)
    costs[tag_distances >= tag_threshold] = UNMATCHED_COST

    # One dummy column per candidate, so that every invalid edge costs the same as starting a new object
    costs = np.concatenate((costs, np.full(shape=(number_candidates, number_candidates), fill_value=UNMATCHED_COST)),
                           axis=1)
    object_assignments = [-1] * number_candidates
    candidate_indices, object_indices = linear_sum_assignment(cost_matrix=costs)
    for candidate_index, object_index in zip(candidate_indices, object_indices, strict=True):
        if object_index < number_objects and tag_distances[candidate_index, object_index] < tag_threshold:
            object_assignments[candidate_index] = int(object_index)
    return object_assignments


def build_matching_example(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs the grouping of the repository (match_candidates_to_objects) on the counterexample of the report, then the
    masked matching of its fix, for the scene of the Hungarian matching: the rounded tag costs of the cost grid, the
    totals of both possible assignments, and the objects each version gives to the candidates.

    Args:
        facts (Dict[str, Any]): The facts read from the report, with the tags and threshold of its counterexample.

    Returns:
        Dict[str, Any]: The 'b1.*' facts of the cost grid, the assignment totals and both assignments.

    Raises:
        ValueError: If the repository or the fix does not give the assignments the report states.
    """
    candidate_tags = np.array([facts["b1.near_candidate_tag"], facts["b1.far_candidate_tag"]], dtype=np.float64)
    object_tags = [[facts["b1.first_object_tag"]], [facts["b1.second_object_tag"]]]

    # Equal scores for both candidates: a score is subtracted from a whole row and never changes the assignment
    candidate_scores = np.ones(shape=(len(candidate_tags),), dtype=np.float64)
    repository_assignment = match_candidates_to_objects(candidate_tags=candidate_tags, candidate_scores=candidate_scores,
                                                        object_tags=object_tags, tag_threshold=facts["b1.tag_threshold"])
    fixed_assignment = match_with_invalid_edges_masked(candidate_tags=candidate_tags, candidate_scores=candidate_scores,
                                                       object_tags=object_tags, tag_threshold=facts["b1.tag_threshold"])
    if repository_assignment != [-1, -1] or fixed_assignment != [1, -1]:
        raise ValueError(f"The counterexample of the report gives {repository_assignment} in the repository and "
                         f"{fixed_assignment} with the fix, the report says [-1, -1] and [1, -1].")

    # Rounded tag costs of the repository, without the scores, and the totals of both assignments
    mean_tags = np.array([tags[0] for tags in object_tags], dtype=np.float64)
    tag_distances = np.abs(candidate_tags[:, None] - mean_tags[None, :])
    cost_grid = (np.round(tag_distances) * TAG_DISTANCE_COST).astype(int).tolist()
    return {"b1.cost_grid": cost_grid, "b1.straight_total": cost_grid[0][0] + cost_grid[1][1],
            "b1.crossed_total": cost_grid[0][1] + cost_grid[1][0],
            "b1.valid_distance": round(float(tag_distances[0][1]), 2),
            "b1.repository_assignment": str(repository_assignment), "b1.fixed_assignment": str(fixed_assignment)}


def build_push_gradient_points(exponent_scale: float, point_count: int) -> List[List[float]]:
    """
    Computes the magnitude of the gradient of one push term exp(-scale d²) of compute_tag_losses with respect to the
    tag distance d, from 0 to 3, for the curve of the push loss scene: the repository uses a scale of 1, Associative
    Embedding and HigherHRNet a scale of one half.

    Args:
        exponent_scale (float): The factor of d² in the exponent.
        point_count (int): The number of points of the curve.

    Returns:
        List[List[float]]: The [distance, gradient magnitude] points.
    """
    # Derivative of exp(-scale d²) with respect to d, in absolute value
    distances = np.linspace(start=0.0, stop=3.0, num=point_count)
    gradients = 2.0 * exponent_scale * distances * np.exp(-exponent_scale * distances ** 2)
    return [[round(float(distance), 4), round(float(gradient), 4)] for distance, gradient in
            zip(distances, gradients, strict=True)]


def build_offset_points(peak_overwritten: bool, point_count: int) -> List[List[float]]:
    """
    Computes the offset compute_peak_offsets of keypoint_detector.py decodes from an exact target Gaussian, for the
    curve of the DARK scene: with the neighbours of the peak at exp(-(1 ∓ δ)² / 2σ²) and the peak at exp(-δ² / 2σ²),
    the parabola gives back δ; with the peak overwritten to 1 by draw_gaussian_heatmaps, it gives δ / (1 + δ²), for any
    sigma.

    Args:
        peak_overwritten (bool): True for the peak cell set to one, as in the repository.
        point_count (int): The number of points of the curve, from 0 to half a cell.

    Returns:
        List[List[float]]: The [true offset, decoded offset] points in heatmap cells.
    """
    # Vertex of the log-parabola of compute_peak_offsets, exact without the overwrite and shrunk with it
    offsets = np.linspace(start=0.0, stop=0.5, num=point_count)
    decoded = offsets / (1.0 + offsets ** 2) if peak_overwritten else offsets
    return [[round(float(offset), 4), round(float(value), 4)] for offset, value in zip(offsets, decoded, strict=True)]


def build_fp16_sigmoid_plateau(logit: float) -> Dict[str, float]:
    """
    Finds the value of the sigmoid of a logit in FP16 and the range of logits rounding to that same value, for the
    plateau scene of the candidate extraction: neighbouring cells whose logits fall in that range tie in the 3x3 maximum
    of extract_keypoint_candidates.

    Args:
        logit (float): The logit of the report from which saturated peaks tie in an FP16 export.

    Returns:
        Dict[str, float]: The FP16 'value' and the 'lowest_logit' and 'highest_logit' giving it.
    """
    value = np.float16(1.0 / (1.0 + math.exp(-logit)))

    # The FP16 values on both sides, the logits of the midpoints bounding the plateau
    lower_value = float(np.nextafter(value, np.float16(0.0)))
    upper_value = float(np.nextafter(value, np.float16(2.0)))
    lowest_probability = (lower_value + float(value)) / 2.0
    highest_probability = (upper_value + float(value)) / 2.0
    return {"value": float(value), "lowest_logit": math.log(lowest_probability / (1.0 - lowest_probability)),
            "highest_logit": math.log(highest_probability / (1.0 - highest_probability))}


def build_tick_list(values: List[float], decimals: int) -> List[Dict[str, Any]]:
    """
    Builds the ticks of a curve element of the storyboards, each with its value and its label, so that the tick labels
    come from the facts instead of being typed in a storyboard.

    Args:
        values (List[float]): The tick values.
        decimals (int): The decimals of the labels.

    Returns:
        List[Dict[str, Any]]: The {'value', 'label'} ticks.
    """
    return [{"value": value, "label": f"{value:.{decimals}f}"} for value in values]


def check_close(name: str, computed: float, reported: float, tolerance: float) -> None:
    """
    Stops the build when a number recomputed from other numbers of the report disagrees with the number the report
    writes, so that a figure or a narration never shows two numbers that contradict each other.

    Args:
        name (str): What is compared, for the message.
        computed (float): The value recomputed.
        reported (float): The value of the report.
        tolerance (float): The largest difference accepted, for the roundings of the report.

    Raises:
        ValueError: If the difference exceeds the tolerance.
    """
    if abs(computed - reported) > tolerance:
        raise ValueError(f"{name}: recomputed {computed}, the report says {reported}.")


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts and worked examples from the numbers read: the error rates of the ablation and of the
    grouping checks, the batch of images with and without same-class pairs, the matching counterexample run on the
    repository code, the curves of the push gradient and of the decoded offsets, the FP16 plateau, the bilinear weights,
    the tensor sizes in gibibytes, and the repository scores under the grouping fix, each checked against the report.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If a recomputed number disagrees with the report.
    """
    derived = {}

    # The bugs of the overview table whose status names the GB10 GPU, for the title card of the bugs chapter
    derived["scorecard.bugs_measured"] = sum(1 for name, status in facts.items()
                                             if name.startswith("B") and name.endswith(".status") and "GB10" in status)

    # The gains of the ablation, recomputed from its scores
    check_close(name="EMA gain of the branch fix", computed=facts["b7.fixed_ema"] - facts["b7.repository_ema"],
                reported=facts["b7.ema_gain"], tolerance=1e-4)
    check_close(name="Live gain of the branch fix", computed=facts["b7.fixed_live"] - facts["b7.repository_live"],
                reported=facts["b7.live_gain"], tolerance=1e-4)
    check_close(name="Pull ratio of the branch fix", computed=facts["b7.repository_pull"] / facts["b7.fixed_pull"],
                reported=facts["b7.pull_ratio"], tolerance=0.05)
    check_close(name="Separation gain of the branch fix",
                computed=facts["b7.fixed_ratio"] / facts["b7.repository_ratio"], reported=facts["b7.ratio_gain"],
                tolerance=0.01)
    check_close(name="Parameter change of the branch fix",
                computed=facts["b7.fixed_parameters"] / facts["b7.repository_parameters"] - 1.0,
                reported=facts["b7.parameter_change"], tolerance=5e-4)
    check_close(name="Separation gain of the third run",
                computed=facts["b2.third_run_inter"] / facts["b7.repository_inter"] - 1.0,
                reported=facts["b2.third_run_inter_gain"], tolerance=1e-3)
    derived.update({
        "ablation.ema_errors": [round(1.0 - facts[name], 4) for name in
                                ["b7.repository_ema", "b7.fixed_ema", "b2.third_run_ema"]],
        "ablation.ema_error_labels": [f"{(1.0 - facts[name]) * 100:.2f} %" for name in
                                      ["b7.repository_ema", "b7.fixed_ema", "b2.third_run_ema"]],
        "ablation.ratios": [facts["b7.repository_ratio"], facts["b7.fixed_ratio"], facts["b2.third_run_ratio"]],
        "ablation.ratio_labels": [f"{facts[name]:.2f}" for name in
                                  ["b7.repository_ratio", "b7.fixed_ratio", "b2.third_run_ratio"]],
        "b7.repository_ema_error": round(1.0 - facts["b7.repository_ema"], 4),
        "b7.fixed_ema_error": round(1.0 - facts["b7.fixed_ema"], 4),
        "b2.third_run_ema_error": round(1.0 - facts["b2.third_run_ema"], 4),
        "b7.seconds_saved": round(facts["b7.repository_seconds"] - facts["b7.fixed_seconds"], 1),
        "b7.parameter_reduction": round(-facts["b7.parameter_change"], 4),
    })

    # The diluted push loss: the share of images with a pair, and a batch of the ablation drawn from it
    check_close(name="Push dilution", computed=1.0 / (1.0 - facts["b2.zero_pair_share"]), reported=facts["b2.dilution"],
                tolerance=0.5)
    check_close(name="Effective push weight",
                computed=facts["b2.configured_push_weight"] * (1.0 - facts["b2.zero_pair_share"]),
                reported=facts["b2.effective_push_weight"], tolerance=5e-4)
    paired_images = round(facts["b7.batch_size"] * (1.0 - facts["b2.zero_pair_share"]))
    derived.update({"b2.paired_share": round(1.0 - facts["b2.zero_pair_share"], 4),
                    "b2.batch_paired_images": paired_images,
                    "b2.batch_grid": [[1] * paired_images + [0] * (facts["b7.batch_size"] - paired_images)]})

    # The counterexample of the Hungarian matching, run on the repository code
    derived.update(build_matching_example(facts=facts))

    # The refuted continuous distance: its drops recomputed from the scores, to the roundings of the report
    check_close(name="Smallest drop of the continuous distance",
                computed=facts["b3.continuous_high"] - facts["b3.repository_map"], reported=facts["b3.smallest_drop"],
                tolerance=6e-4)
    check_close(name="Largest drop of the continuous distance",
                computed=facts["b3.continuous_low"] - facts["b3.repository_map"], reported=facts["b3.largest_drop"],
                tolerance=1e-4)
    check_close(name="Drop of the continuous distance at the low tag threshold",
                computed=facts["b3.low_threshold_continuous_high"] - facts["b3.low_threshold_repository_map"],
                reported=facts["b3.low_threshold_drop"], tolerance=6e-4)
    check_close(name="Grouping fix against the repository", computed=facts["m1.map"] - facts["m1.gain"],
                reported=facts["b3.repository_map"], tolerance=1e-4)
    if facts["b8.repository_map"] != facts["b3.repository_map"]:
        raise ValueError("The converged checkpoint scores differently in the sections of the rounding and of the tags.")
    derived.update({
        "b3.smallest_loss_points": round(-facts["b3.smallest_drop"] * 100.0, 2),
        "b3.largest_loss_points": round(-facts["b3.largest_drop"] * 100.0, 2),
        "b8.loss_points": round(-facts["b8.drop"] * 100.0, 2),
        "b3.threshold_groups": [f"tag threshold {facts['b3.default_threshold']}",
                                f"tag threshold {facts['b3.low_threshold']}"],
        "b3.rounded_maps": [facts["b3.repository_map"], facts["b3.low_threshold_repository_map"]],
        "b3.continuous_high_maps": [facts["b3.continuous_high"], facts["b3.low_threshold_continuous_high"]],
        "b3.continuous_low_maps": [facts["b3.continuous_low"], facts["b3.low_threshold_continuous_low"]],
        "b3.rounded_labels": [f"{facts['b3.repository_map'] * 100:.2f} %",
                              f"{facts['b3.low_threshold_repository_map'] * 100:.2f} %"],
        "b3.continuous_high_labels": [f"{facts['b3.continuous_high'] * 100:.2f} %",
                                      f"{facts['b3.low_threshold_continuous_high'] * 100:.2f} %"],
        "b3.continuous_low_labels": [f"{facts['b3.continuous_low'] * 100:.2f} %",
                                     f"{facts['b3.low_threshold_continuous_low'] * 100:.2f} %"],
    })

    # The repository scores under the grouping fix, and the deployment cutoff of the objects with few keypoints
    check_close(name="Best score of a person with few keypoints",
                computed=facts["m1.visible_keypoints"] / facts["m1.keypoint_count"], reported=facts["m1.best_score"],
                tolerance=5e-4)
    derived.update({"m1.repository_map_half": round(facts["m1.map_half"] - facts["m1.gain_half"], 4),
                    "m1.repository_map_three_quarters": round(facts["m1.map_three_quarters"] -
                                                              facts["m1.gain_three_quarters"], 4)})

    # The push gradient of the repository and of Associative Embedding, and their ratio at the distance of the report
    distance = facts["l2.distance"]
    repository_gradient = 2.0 * distance * math.exp(-distance ** 2)
    official_gradient = distance * math.exp(-0.5 * distance ** 2)
    check_close(name="Push gradient ratio", computed=official_gradient / repository_gradient,
                reported=facts["l2.gradient_ratio"], tolerance=0.05)
    derived.update({"l2.repository_points": build_push_gradient_points(exponent_scale=1.0, point_count=61),
                    "l2.official_points": build_push_gradient_points(exponent_scale=0.5, point_count=61),
                    "l2.distance_ticks": build_tick_list(values=[0.0, 1.0, 2.0, 3.0], decimals=0),
                    "l2.gradient_ticks": build_tick_list(values=[0.25, 0.5, 0.75], decimals=2),
                    "l2.distance_range": [0.0, 3.0], "l2.gradient_range": [0.0, 0.9],
                    "l2.repository_gradient": round(repository_gradient, 3),
                    "l2.official_gradient": round(official_gradient, 3)})

    # The offsets decoded from an exact Gaussian with and without the peak set to one, and their largest bias
    largest_offset = 0.5
    check_close(name="Largest DARK bias", computed=1.0 - (largest_offset / (1.0 + largest_offset ** 2)) / largest_offset,
                reported=facts["b4.maximum_bias"], tolerance=1e-4)
    derived.update({"b4.exact_points": build_offset_points(peak_overwritten=False, point_count=26),
                    "b4.decoded_points": build_offset_points(peak_overwritten=True, point_count=26),
                    "b4.offset_ticks": build_tick_list(values=[0.0, 0.25, 0.5], decimals=2),
                    "b4.offset_range": [0.0, 0.5], "b4.largest_offset": largest_offset,
                    "b4.largest_decoded_offset": round(largest_offset / (1.0 + largest_offset ** 2), 4)})

    # The FP16 plateau of the saturated sigmoid
    plateau = build_fp16_sigmoid_plateau(logit=facts["b5.fp16_logit"])
    derived.update({"b5.fp16_value": round(plateau["value"], 5),
                    "b5.plateau_lowest_logit": round(plateau["lowest_logit"], 2),
                    "b5.plateau_highest_logit": round(plateau["highest_logit"], 2)})

    # The bilinear weights of a doubled tag map: the nearest quarter-resolution cell, the three others unsupervised
    bilinear_weights = [[9 / 16, 3 / 16], [3 / 16, 1 / 16]]
    check_close(name="Unsupervised share of the bilinear tags", computed=1.0 - bilinear_weights[0][0],
                reported=facts["b8.unsupervised_share"], tolerance=1e-4)
    derived.update({"b8.bilinear_weights": bilinear_weights,
                    "b8.bilinear_weight_labels": [["9/16", "3/16"], ["3/16", "1/16"]],
                    "b8.supervised_share": bilinear_weights[0][0]})

    # Tensor sizes: the report writes decimal gigabytes under the GiB unit, the video gives gibibytes
    tensor_bytes = (facts["p1.tensor_batch_size"] * facts["p1.tensor_channels"] * facts["p1.tensor_side"] ** 2 *
                    FLOAT32_BYTES)
    check_close(name="One FP32 heatmap tensor, decimal gigabytes", computed=tensor_bytes / GIGABYTE_BYTES,
                reported=facts["p1.report_tensor_gigabytes"], tolerance=5e-3)
    check_close(name="Upsampled tag map, decimal gigabytes", computed=tensor_bytes / GIGABYTE_BYTES,
                reported=facts["b8.report_gigabytes"], tolerance=5e-3)
    peak_bytes = facts["b8.batch_size"] * facts["b8.channels"] * facts["b8.candidate_count"] * FLOAT32_BYTES
    sigmoid_bytes = (facts["p1.tensor_batch_size"] * facts["p1.tensor_channels"] *
                     (facts["p1.tensor_side"] ** 2 + (facts["p1.tensor_side"] // 2) ** 2) * FLOAT32_BYTES)
    check_close(name="Sigmoid heatmaps in FP32, decimal gigabytes", computed=sigmoid_bytes / GIGABYTE_BYTES,
                reported=facts["p2.report_high_gigabytes"], tolerance=5e-3)
    check_close(name="Sigmoid heatmaps in BF16, decimal gigabytes", computed=sigmoid_bytes / 2 / GIGABYTE_BYTES,
                reported=facts["p2.report_low_gigabytes"], tolerance=5e-3)
    derived.update({"p1.tensor_gibibytes": round(tensor_bytes / GIBIBYTE_BYTES, 2),
                    "b8.full_map_gibibytes": round(tensor_bytes / GIBIBYTE_BYTES, 2),
                    "b8.peak_mebibytes": round(peak_bytes / 2 ** 20, 2),
                    "b8.cells_per_channel": facts["p1.tensor_side"] ** 2,
                    "p2.low_gibibytes": round(sigmoid_bytes / 2 / GIBIBYTE_BYTES, 2),
                    "p2.high_gibibytes": round(sigmoid_bytes / GIBIBYTE_BYTES, 2)})

    # The heatmap loss: the projection to a batch of 64, the compiled gains, and the bars of the memory chart
    check_close(name="Heatmap loss time at a batch of 64",
                computed=2.0 * facts["p1.thirty_second_batch_milliseconds"],
                reported=facts["p1.sixty_fourth_batch_milliseconds"], tolerance=1.0)
    check_close(name="Heatmap loss memory at a batch of 64", computed=2.0 * facts["p1.thirty_second_batch_gibibytes"],
                reported=facts["p1.sixty_fourth_batch_gibibytes"], tolerance=0.01)
    check_close(name="Compiled heatmap loss speedup",
                computed=facts["p1.eager_milliseconds"] / facts["p1.compiled_milliseconds"], reported=facts["p1.speedup"],
                tolerance=0.05)
    check_close(name="Compiled heatmap loss memory ratio",
                computed=facts["p1.eager_gibibytes"] / facts["p1.compiled_gibibytes"],
                reported=facts["p1.memory_ratio"], tolerance=0.05)
    memory_values = [facts["p1.eighth_batch_gibibytes"], facts["p1.sixteenth_batch_gibibytes"],
                     facts["p1.thirty_second_batch_gibibytes"], facts["p1.sixty_fourth_batch_gibibytes"]]
    derived.update({"p1.memory_bars": memory_values,
                    "p1.memory_labels": [f"{value:.2f} GiB" for value in memory_values],
                    "p1.memory_bar_labels": [f"batch {facts['p1.eighth_batch_size']}",
                                             f"batch {facts['p1.sixteenth_batch_size']}",
                                             f"batch {facts['p1.thirty_second_batch_size']}",
                                             f"batch {facts['p1.sixty_fourth_batch_size']}, projected"],
                    "p1.time_bars": [facts["p1.eager_milliseconds"], facts["p1.compiled_milliseconds"]],
                    "p1.compile_memory_bars": [facts["p1.eager_gibibytes"], facts["p1.compiled_gibibytes"]]})

    # The grouping time before and after skipping the empty channels
    check_close(name="Grouping speedup", computed=facts["p4.seconds_before"] / facts["p4.seconds_after"],
                reported=facts["p4.speedup"], tolerance=0.01)
    derived["p4.time_bars"] = [facts["p4.seconds_before"], facts["p4.seconds_after"]]

    # The empty COCO images: the share recomputed from the counts of the report and of the template comment, and the
    # cells of a batch of the template behind the focal denominator
    empty_share = facts["l1.empty_images"] / facts["l1.total_images"]
    check_close(name="Share of COCO training images without keypoints", computed=empty_share,
                reported=facts["l1.report_share"], tolerance=1e-3)
    derived.update({"l1.empty_share": round(empty_share, 4),
                    "l1.keypoint_images": facts["l1.total_images"] - facts["l1.empty_images"],
                    "l1.image_bars": [facts["l1.total_images"] - facts["l1.empty_images"], facts["l1.empty_images"]]})
    return derived


def build_navigation_facts() -> Dict[str, Any]:
    """
    Produces the chapter counts, per-chapter finding totals, and positional indices for the on-screen navigation
    headers and agendas of the keypoint detection audit video so no storyboard carries hard-coded cardinal counts.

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
        "nav.ch4_speed_total": NAVIGATION_CHAPTER_4_SPEED_TOTAL,
        "nav.ch4_total": (NAVIGATION_CHAPTER_4_METRICS_PRIORITY + NAVIGATION_CHAPTER_4_METRICS_SMALLER
                          + NAVIGATION_CHAPTER_4_SPEED_TOTAL),
        "nav.smaller_parts": NAVIGATION_CHAPTER_4_SMALLER_PARTS,
    }

    # Add numbered position tokens so agendas and top screen markers interpolate clean integer indices
    for position_index in range(1, NAVIGATION_MAXIMUM_POSITION + 1):
        navigation_facts[f"nav.pos_{position_index}"] = position_index
    return navigation_facts


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the keypoint detection audit video from its report and derives those of its charts; the video
    has no image figure, its charts being drawn by the diagram elements of the storyboards from these facts.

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
