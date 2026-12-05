"""
Facts of the three shared pipeline audit videos (audit_tutorials/storyboards/00_general, 01_general_part_2 and
02_general_part_3), read from documentation/task_audit/general.md and documentation/task_audit/audit_actions_taken.md
by the shared reader audit_reader.py: the scorecard of the report (with the numbered smaller bugs counted here), the
counts of already-implemented shared-pipeline bugs from audit_actions_taken.md, every number the three parts quote
(keypoint offset, TensorRT tolerance ceiling, pre-activation, weight decay, projection shortcut, crop, interpolation,
EMA, recall interval, GPU stalls, augmentation loop, compiler gains, memory, smaller-item details), and the navigation
counts used to label every chapter, finding and story step. Started by audit_tutorials/figures/make_figures.py, which
writes the facts to facts.json for the storyboards.
"""

import re

from pathlib import Path
from typing import Any, Dict, List

from scipy.stats import beta, norm, t

from audit_tutorials.figures.audit_reader import build_series_facts, read_report

# Reports read from the experiments folder of the audit tutorial build (documentation/task_audit)
REPORT_NAME = "general.md"
ACTIONS_TAKEN_NAME = "audit_actions_taken.md"

# Table row pattern for documentation/task_audit/audit_actions_taken.md under the Shared Pipeline section
ACTION_ROW_PATTERN = re.compile(pattern=r"^\| ([^|]+) \| (Implemented|Not implemented) \| ([^|]+) \|$",
                                flags=re.MULTILINE)

# Structural counts of the three-part video navigation (chapters per part, five story steps per priority finding,
# two parts per smaller finding, and the chapter-split counts checked against the report scorecard)
PART_COUNT = 3
CHAPTER_COUNT = 3
STORY_STEP_COUNT = 5
SMALLER_PART_COUNT = 2
PART_1_CHAPTER_2_PRIORITY_COUNT = 1
PART_1_CHAPTER_2_SMALLER_COUNT = 5
PART_2_CHAPTER_1_PRIORITY_COUNT = 3
PART_2_CHAPTER_1_SMALLER_COUNT = 3
PART_3_CHAPTER_1_PRIORITY_COUNT = 4
PART_3_CHAPTER_3_TOPIC_COUNT = 6

# Section of the medium and low-severity shared bugs, whose items are numbered ("1. **...**") instead of the bold
# bullets audit_reader.GROUPED_ITEM_PATTERN counts, and the pattern of one of its numbered items
NUMBERED_BUGS_SECTION = "B10"
NUMBERED_ITEM_PATTERN = re.compile(pattern=r"^\s+[0-9]+\. \*\*", flags=re.MULTILINE)

# Side, in cells, of the square network input drawn by the letterbox grid of the crop scene
LETTERBOX_GRID_SIDE = 12

# Confidence level of the recall intervals of the evaluation, with which the effective sample size of the report is
# recomputed from its pixel count and its two groups (the t quantile of the Korn-Graubard correction)
RECALL_CONFIDENCE_LEVEL = 0.95

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'non_issues' or
# 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates and machine of the static audit and of the GB10 measurements, from the introduction of the report
    "audit.static_date": ("report", r"\(`([0-9-]+)` static pass;", "text"),
    "audit.first_measurement_date": ("report", r"static pass; `([0-9-]+)`–`[0-9-]+` empirical", "text"),
    "audit.last_measurement_date": ("report", r"static pass; `[0-9-]+`–`([0-9-]+)` empirical", "text"),
    "audit.smallest_ablation_size": ("report", r"GPU probes and `([0-9]+)×[0-9]+`–`[0-9]+×[0-9]+` ablations", "integer"),
    "audit.largest_ablation_size": ("report", r"GPU probes and `[0-9]+×[0-9]+`–`([0-9]+)×[0-9]+` ablations", "integer"),
    "audit.pytorch_version": ("report", r"idle NVIDIA GB10, PyTorch ([0-9.]+\+cu[0-9]+), CUDA", "text"),
    "audit.cuda_version": ("report", r"\+cu[0-9]+, CUDA ([0-9.]+), [0-9]+ CPUs", "text"),
    "audit.cpu_count": ("report", r"CUDA [0-9.]+, ([0-9]+) CPUs", "integer"),
    "audit.unified_memory": ("report", r"CPUs, ([0-9]+) GiB unified memory\)", "integer"),

    # Shared setup of the accuracy ablations: the classifier, its backbone, the data, the steps, the batch and the seeds
    "setup.image_size": ("L1", r"Ablations \(`([0-9]+)×[0-9]+` real [0-9]+-class", "integer"),
    "setup.class_count": ("L1", r"`[0-9]+×[0-9]+` real ([0-9]+)-class `synthetic_shapes`", "integer"),
    "setup.steps": ("L1", r"`synthetic_shapes`, ([0-9  ]+) steps, `B=", "integer"),
    "setup.batch_size": ("L1", r"steps, `B=([0-9]+)`\):", "integer"),
    "setup.first_seed": ("L1", r"; seed ([0-9]+) `[0-9.]+ %` vs `", "integer"),
    "setup.second_seed": ("L1", r"and seed ([0-9]+) \*\*`[0-9.]+ %` vs", "integer"),
    "setup.layer_count": ("B5", r"`ImageClassifier`, ([0-9]+)-layer [0-9]+-block ResNet", "integer"),
    "setup.block_count": ("B5", r"`ImageClassifier`, [0-9]+-layer ([0-9]+)-block ResNet", "integer"),
    "setup.baseline_accuracy": ("L3", r"jumped Top-1 from \*\*`([0-9.]+) %`", "percent"),

    # The integer COCO keypoints and the keypoints of the first column
    "b9.offset": ("B9", r"lack `\+([0-9.]+)` pixel-center offset", "number"),

    # Smaller shared bugs (B10): plasma border over-scaling fraction
    "b10.border_compensation_numerator": ("B10", r"\(`([0-9]+)/[0-9]+`, meant for zero padding\)", "integer"),
    "b10.border_compensation_denominator": ("B10", r"\(`[0-9]+/([0-9]+)`, meant for zero padding\)", "integer"),

    # The tolerance the TensorRT check derives from the drift of the eager reduced precision
    "b7.difference_factor": ("B7", r"multiplies base tolerances by `([0-9]+) \* precision_scale`", "integer"),
    "b7.drift": ("B7", r"If eager FP16 drifts by `([0-9.]+)` on a", "number"),
    "b7.base_tolerance": ("B7", r"on a `([0-9e.-]+)` probability tolerance", "number"),
    "b7.derived_tolerance": ("B7", r"the derived tolerance becomes `([0-9.]+)`", "number"),
    "b7.cap_probability": ("B7", r"max probability difference `([0-9.]+)`", "number"),
    "b7.cap_box": ("B7", r"max box difference `([0-9.]+)` pixels", "number"),
    "b7.cap_share": ("B7", r"minimum equal share `([0-9.]+)`\)", "number"),

    # The double BN -> ReLU of residual_nets_v2, measured against ResNet-v1 and against the two proposed fixes
    "b5.v2_parameters": ("B5", r"`BN -> ReLU`, `([0-9  ]+)` params", "integer"),
    "b5.v2_step_milliseconds": ("B5", r"params, `([0-9.]+) ms/step`\):\*\*", "number"),
    "b5.v2_accuracy": ("B5", r"\*\*`([0-9.]+) %` Top-1 \(`val_ce = [0-9.]+`\)\*\* on seed 42", "percent"),
    "b5.v2_val_ce": ("B5", r"\*\*`[0-9.]+ %` Top-1 \(`val_ce = ([0-9.]+)`\)\*\* on seed 42", "number"),
    "b5.v1_accuracy": ("B5", r"on seed 42 \(\*\*`\+[0-9.]+` points\*\* over ResNet-v1 `([0-9.]+) %`\)", "percent"),
    "b5.v2_gain": ("B5", r"on seed 42 \(\*\*`(\+[0-9.]+)` points\*\*", "points"),
    "b5.v2_accuracy_second_seed": ("B5", r"\*\*`([0-9.]+) %` Top-1 \(`val_ce = [0-9.]+`\)\*\* on seed 101", "percent"),
    "b5.v1_accuracy_second_seed": ("B5", r"on seed 101 \(\*\*`\+[0-9.]+` points\*\* over ResNet-v1 `([0-9.]+) %`",
                                   "percent"),
    "b5.v2_gain_second_seed": ("B5", r"on seed 101 \(\*\*`(\+[0-9.]+)` points\*\*", "points"),
    "b5.strip_leading_milliseconds": ("B5", r"\(`A6`, `([0-9.]+) ms/step`\):\*\*", "number"),
    "b5.strip_leading_accuracy": ("B5", r"\(`A6`, `[0-9.]+ ms/step`\):\*\* dropped to \*\*`([0-9.]+) %`", "percent"),
    "b5.strip_leading_loss": ("B5", r"\(`A6`, .*?`(-[0-9.]+)` points WORSE than repo", "points"),
    "b5.strip_trailing_accuracy": ("B5", r"\(`A6b`, true He v2 pre-activation\):\*\* dropped to \*\*`([0-9.]+) %`",
                                   "percent"),
    "b5.strip_trailing_loss": ("B5", r"\(`A6b`, .*?`(-[0-9.]+)` points WORSE than repo", "points"),
    "b5.strip_trailing_projection_accuracy": ("B5", r"projection shortcuts \(`A7b`\) only reached `([0-9.]+) %`",
                                              "percent"),
    "b5.strip_trailing_projection_loss": ("B5", r"\(`A7b`\) only reached `[0-9.]+ %` \(`(-[0-9.]+)` points below",
                                          "points"),
    "b5.step_time_low": ("B5", r"\(`\+([0-9.]+) %`–`[0-9.]+ %` step time\)", "percent"),
    "b5.step_time_high": ("B5", r"\(`\+[0-9.]+ %`–`([0-9.]+) %` step time\)", "percent"),

    # Global weight decay on the normalization layers and biases, at high and moderate cumulative decay
    "l1.high_learning_rate": ("L1", r"\(`const LR = ([0-9e.-]+), wd = [0-9.]+`", "number"),
    "l1.high_weight_decay": ("L1", r"\(`const LR = [0-9e.-]+, wd = ([0-9.]+)`", "number"),
    "l1.high_cumulative": ("L1", r"`const LR = [^`]+`, `sum\(lr\) \* wd = ([0-9.]+)`", "number"),
    "l1.gamma_global": ("L1", r"\(`([0-9.]+)` vs `[0-9.]+`\), and excluding", "number"),
    "l1.gamma_excluded": ("L1", r"\(`[0-9.]+` vs `([0-9.]+)`\), and excluding", "number"),
    "l1.gamma_shrink": ("L1", r"by \*\*`-([0-9.]+) %`\*\* \(`", "percent"),
    "l1.early_step": ("L1", r"checkpoint: step ([0-9]+) \*\*", "integer"),
    "l1.early_excluded": ("L1", r"checkpoint: step [0-9]+ \*\*`([0-9.]+) %`", "percent"),
    "l1.early_global": ("L1", r"checkpoint: step [0-9]+ \*\*`[0-9.]+ %` vs `([0-9.]+) %`", "percent"),
    "l1.early_gain": ("L1", r"checkpoint: step [0-9]+ \*\*`[0-9.]+ %` vs `[0-9.]+ %` \(`(\+[0-9.]+)` points", "points"),
    "l1.middle_step": ("L1", r"\)\*\*, step ([0-9]+) \*\*`[0-9.]+ %` vs", "integer"),
    "l1.middle_excluded": ("L1", r"\)\*\*, step [0-9]+ \*\*`([0-9.]+) %` vs", "percent"),
    "l1.middle_global": ("L1", r"\)\*\*, step [0-9]+ \*\*`[0-9.]+ %` vs `([0-9.]+) %`", "percent"),
    "l1.middle_gain": ("L1", r"\)\*\*, step [0-9]+ \*\*`[0-9.]+ %` vs `[0-9.]+ %` \(`(\+[0-9.]+)` points", "points"),
    "l1.final_step": ("L1", r"step ([0-9]+) \*\*`[0-9.]+ %` \(`val_ce", "integer"),
    "l1.final_excluded": ("L1", r"step [0-9]+ \*\*`([0-9.]+) %` \(`val_ce", "percent"),
    "l1.final_global": ("L1", r"\(`val_ce [0-9.]+`\) vs `([0-9.]+) %` \(`val_ce", "percent"),
    "l1.final_gain": ("L1", r"`val_ce [0-9.]+`, `(\+[0-9.]+)` points\)\*\*", "points"),
    "l1.moderate_lr_start": ("L1", r"`cosine ([0-9e.-]+) -> [0-9e.-]+, wd =", "number"),
    "l1.moderate_lr_end": ("L1", r"`cosine [0-9e.-]+ -> ([0-9e.-]+), wd =", "number"),
    "l1.moderate_weight_decay": ("L1", r"`cosine [0-9e.-]+ -> [0-9e.-]+, wd = ([0-9.]+)`", "number"),
    "l1.moderate_cumulative": ("L1", r"`sum\(lr\) \* wd = ([0-9.]+)`, 2 seeds", "number"),
    "l1.first_seed_excluded": ("L1", r"; seed [0-9]+ `([0-9.]+) %` vs `", "percent"),
    "l1.first_seed_global": ("L1", r"; seed [0-9]+ `[0-9.]+ %` vs `([0-9.]+) %`", "percent"),
    "l1.first_seed_gain": ("L1", r"vs `[0-9.]+ %` \(`(-[0-9.]+)` points, single-seed variance\)", "points"),
    "l1.second_seed_excluded": ("L1", r"and seed [0-9]+ \*\*`([0-9.]+) %` vs", "percent"),
    "l1.second_seed_global": ("L1", r"and seed [0-9]+ \*\*`[0-9.]+ %` vs `([0-9.]+) %`", "percent"),
    "l1.second_seed_gain": ("L1", r"and seed [0-9]+ \*\*`[0-9.]+ %` vs `[0-9.]+ %` \(`(\+[0-9.]+)` points", "points"),
    "l1.mean_excluded": ("L1", r"2-seed mean \*\*`([0-9.]+) %` vs", "percent"),
    "l1.mean_global": ("L1", r"2-seed mean \*\*`[0-9.]+ %` vs `([0-9.]+) %`", "percent"),
    "l1.mean_gain": ("L1", r"2-seed mean \*\*`[0-9.]+ %` vs `[0-9.]+ %` \(`(\+[0-9.]+)` points", "points"),

    # The 1×1 projection shortcuts of the channel-changing blocks
    "l3.baseline_accuracy": ("L3", r"jumped Top-1 from \*\*`([0-9.]+) %`", "percent"),
    "l3.projection_accuracy": ("L3", r"\(`val_ce = [0-9.]+`\) to `([0-9.]+) %`", "percent"),
    "l3.gain": ("L3", r"— `(\+[0-9.]+)` points\*\*", "points"),
    "l3.parameter_increase": ("L3", r"\(`\+([0-9.]+) %` params:", "percent"),
    "l3.baseline_parameters": ("L3", r"params: `([0-9  ]+) -> ", "integer"),
    "l3.projection_parameters": ("L3", r"params: `[0-9  ]+ -> ([0-9  ]+)`", "integer"),
    "l3.segmentation_classes": ("L3", r"fg-mIoU in ([0-9]+)-class segmentation", "integer"),
    "l3.segmentation_gain": ("L3", r"contributed to `(\+[0-9.]+)` points fg-mIoU", "points"),
    "l3.stacked_accuracy": ("L3", r"scored `([0-9.]+) %` and did not stack", "percent"),

    # The crops drawn over the letterbox bars of the self-supervised views
    "l4.wide_ratio": ("L4", r"in SSL views at `([0-9:]+)` / `[0-9:]+` / `[0-9:]+`", "text"),
    "l4.double_ratio": ("L4", r"in SSL views at `[0-9:]+` / `([0-9:]+)` / `[0-9:]+`", "text"),
    "l4.triple_ratio": ("L4", r"in SSL views at `[0-9:]+` / `[0-9:]+` / `([0-9:]+)`", "text"),
    "l4.wide_black": ("L4", r"\*\*`([0-9.]+) %`\*\* \(`16:9`\)", "percent"),
    "l4.double_black": ("L4", r"\*\*`([0-9.]+) %`\*\* \(`2:1`\)", "percent"),
    "l4.triple_black": ("L4", r"\*\*`([0-9.]+) %`\*\* \(`3:1`\) black-bar", "percent"),
    "l4.mostly_black_share": ("L4", r"with \*\*`([0-9.]+) %`\*\* of `3:1` views", "percent"),
    "l4.view_count": ("L4", r"`([0-9]+)` views per ratio", "integer"),
    "l4.minimum_area": ("L4", r"`crop_area_range=\(([0-9.]+), [0-9.]+\)`", "number"),
    "l4.minimum_resamplings": ("L4", r"stacking up to ([0-9]+)–[0-9]+ sequential bilinear resamplings", "integer"),
    "l4.maximum_resamplings": ("L4", r"stacking up to [0-9]+–([0-9]+) sequential bilinear resamplings", "integer"),

    # Area interpolation against bilinear when the photos are shrunk
    "l5.area_accuracy": ("L5", r"\*\*`([0-9.]+) %` vs `[0-9.]+ %`\*\*, `val_top5", "percent"),
    "l5.linear_accuracy": ("L5", r"\*\*`[0-9.]+ %` vs `([0-9.]+) %`\*\*, `val_top5", "percent"),
    "l5.area_top5": ("L5", r"`val_top5 ([0-9.]+) %` vs `[0-9.]+ %`", "percent"),
    "l5.linear_top5": ("L5", r"`val_top5 [0-9.]+ %` vs `([0-9.]+) %`", "percent"),
    "l5.gain": ("L5", r"`(\+[0-9.]+)` points Top-1", "points"),
    "l5.source_size": ("L5", r"downsampled only `[0-9.]+×` from `([0-9]+) px`", "integer"),
    "l5.downsampling_factor": ("L5", r"downsampled only `([0-9.]+)×` from", "number"),

    # The running statistics of the batch normalization in the moving average of the weights
    "l6.lag_steps": ("L6", r"with a ([0-9  ]+)-step lag", "integer"),
    "l6.update_batches": ("L6", r"`update_bn` \(([0-9]+) batches\) `", "integer"),
    "l6.fix_minimum_batches": ("L6", r"`update_bn` forward pass \(([0-9]+)–[0-9]+ training batches\)", "integer"),
    "l6.fix_maximum_batches": ("L6", r"`update_bn` forward pass \([0-9]+–([0-9]+) training batches\)", "integer"),
    "l6.first_step": ("L6", r"\*\*Step ([0-9]+) \(active learning", "integer"),
    "l6.first_live": ("L6", r"\(active learning, live `([0-9.]+) %`\)", "percent"),
    "l6.first_lagged": ("L6", r"repo lagged EMA \*\*`([0-9.]+) %`\*\*", "percent"),
    "l6.first_copied": ("L6", r"\*\*copied live BN `([0-9.]+) %`", "percent"),
    "l6.first_copied_loss": ("L6", r"\*\*copied live BN `[0-9.]+ %` \(`(-[0-9.]+)` points", "points"),
    "l6.first_update": ("L6", r"`update_bn` \([0-9]+ batches\) `([0-9.]+) %`", "percent"),
    "l6.first_update_gain": ("L6", r"`update_bn` \([0-9]+ batches\) `[0-9.]+ %` \(`(\+[0-9.]+)` points", "points"),
    "l6.second_step": ("L6", r"\*\*Step ([0-9]+) \(live", "integer"),
    "l6.second_live": ("L6", r"\*\*Step [0-9]+ \(live `([0-9.]+) %`\)", "percent"),
    "l6.second_lagged": ("L6", r"\(live `[0-9.]+ %`\):\*\* repo lagged `([0-9.]+) %`", "percent"),
    "l6.second_copied": ("L6", r"\(`[0-9.]+`\), copied live BN `([0-9.]+) %` \(`-[0-9.]+` points\), \*\*", "percent"),
    "l6.second_copied_loss": ("L6", r"\(`[0-9.]+`\), copied live BN `[0-9.]+ %` \(`(-[0-9.]+)` points\), \*\*",
                              "points"),
    "l6.second_update": ("L6", r"\*\*`update_bn` `([0-9.]+) %`", "percent"),
    "l6.second_update_gain": ("L6", r"\*\*`update_bn` `[0-9.]+ %` \(`(\+[0-9.]+)` points", "points"),
    "l6.third_step": ("L6", r"\*\*Step ([0-9]+) \(converged", "integer"),
    "l6.third_live": ("L6", r"\(converged `lr = [0-9e.-]+`, live `([0-9.]+) %`\)", "percent"),
    "l6.third_lagged": ("L6", r"\(converged [^)]*\):\*\* repo lagged `([0-9.]+) %`", "percent"),
    "l6.third_copied": ("L6", r"copied live BN `([0-9.]+) %` \(`-[0-9.]+` points\), `update_bn`", "percent"),
    "l6.third_copied_loss": ("L6", r"copied live BN `[0-9.]+ %` \(`(-[0-9.]+)` points\), `update_bn`", "points"),
    "l6.third_update": ("L6", r"\), `update_bn` `([0-9.]+) %`", "percent"),

    # Smaller learning hindrances (L7)
    "l7.variance_factor": ("L7", r"gives ([0-9]+)× smaller variance than He init", "integer"),
    "l7.se_reduction": ("L7", r"`reduction_ratio=([0-9]+)`", "integer"),
    "l7.se_layers": ("L7", r"on all ([0-9]+) layers adds", "integer"),
    "l7.se_parameters_millions": ("L7", r"adds ~([0-9.]+)M parameters", "number"),
    "l7.se_gemms": ("L7", r"parameters and ([0-9]+) tiny GEMMs", "integer"),
    "l7.se_sigmoid": ("L7", r"`sigmoid ≈ ([0-9.]+)`", "number"),
    "l7.inception_extra_factor": ("L7", r"\(([0-9]+)× extra FLOPs/params\)", "integer"),
    "l7.bf16_mantissa_bits": ("L7", r"`bfloat16` \(([0-9]+)-bit mantissa\)", "integer"),

    # Shuffled test loaders (M1)
    "m1.short_sequence_frames": ("M1", r"mixes ([0-9]+)-frame and [0-9]+-frame sequences", "integer"),
    "m1.long_sequence_frames": ("M1", r"mixes [0-9]+-frame and ([0-9]+)-frame sequences", "integer"),

    # The bootstrap recall interval falling back to the pixel count
    "m2.group_count": ("M2", r"\(for example ([0-9]+) segmentation images", "integer"),
    "m2.pixels_per_image": ("M2", r"segmentation images with ([0-9  ]+) pixels each\)", "integer"),
    "m2.sample_count": ("M2", r"`independent_sizes = present_samples` \(`([0-9  ]+)` pixels instead of", "integer"),
    "m2.effective_size": ("M2", r"effective sample size of ~`([0-9]+)`", "integer"),
    "m2.half_width": ("M2", r"falsely tight ±([0-9.]+) percentage-point interval", "number"),

    # The .item() reads of every training step
    "p1.image_size": ("P1", r"\(`ImageClassifier`, `([0-9]+)×[0-9]+` BF16\)", "integer"),
    "p1.sync_count": ("P1", r"adding just ([a-z]+) `\.item\(\)` syncs per step", "text"),
    "p1.small_batch": ("P1", r"`[0-9.]+ -> [0-9.]+ ms`\)\*\* at `B=([0-9]+)` and", "integer"),
    "p1.small_added": ("P1", r"stalled training by \*\*`\+([0-9.]+) ms/step`", "number"),
    "p1.small_share": ("P1", r"stalled training by \*\*`\+[0-9.]+ ms/step` \(`\+([0-9.]+) %`", "percent"),
    "p1.small_before": ("P1", r"stalled training by [^(]*\(`\+[0-9.]+ %`, `([0-9.]+) -> ", "number"),
    "p1.small_after": ("P1", r"stalled training by [^(]*\(`\+[0-9.]+ %`, `[0-9.]+ -> ([0-9.]+) ms`", "number"),
    "p1.large_batch": ("P1", r"`[0-9.]+ -> [0-9.]+ ms`\)\*\* at `B=([0-9]+)` before", "integer"),
    "p1.large_added": ("P1", r"and \*\*`\+([0-9.]+) ms/step` \(", "number"),
    "p1.large_share": ("P1", r"and \*\*`\+[0-9.]+ ms/step` \(`\+([0-9.]+) %`", "percent"),
    "p1.large_before": ("P1", r"and \*\*`\+[0-9.]+ ms/step` \(`\+[0-9.]+ %`, `([0-9.]+) -> ", "number"),
    "p1.large_after": ("P1", r"and \*\*`\+[0-9.]+ ms/step` \(`\+[0-9.]+ %`, `[0-9.]+ -> ([0-9.]+) ms`", "number"),
    "p1.throttle_low": ("P1", r"or every ([0-9]+)–[0-9]+ steps\)", "integer"),
    "p1.throttle_high": ("P1", r"or every [0-9]+–([0-9]+) steps\)", "integer"),

    # The per-sample loop of the augmentation and of the self-supervised views
    "p2.image_size": ("P2", r"Measured on GB10 \(`([0-9]+)×[0-9]+`\)", "integer"),
    "p2.sequential_passes": ("P2", r"\(`([0-9]+)` sequential passes at", "integer"),
    "p2.kernels_low": ("P2", r"launching ~([0-9  ]+)–[0-9  ]+ `B=1` GPU kernels", "integer"),
    "p2.kernels_high": ("P2", r"launching ~[0-9  ]+–([0-9  ]+) `B=1` GPU kernels", "integer"),
    "p2.small_batch": ("P2", r"`create_views` takes \*\*`[0-9.]+ ms`\*\* \(`B=([0-9]+)`\)", "integer"),
    "p2.middle_batch": ("P2", r"\(`B=[0-9]+`\), \*\*`[0-9.]+ ms`\*\* \(`B=([0-9]+)`\), and", "integer"),
    "p2.large_batch": ("P2", r"and \*\*`[0-9.]+ ms`\*\* \(`B=([0-9]+)`\) vs", "integer"),
    "p2.views_small": ("P2", r"`create_views` takes \*\*`([0-9.]+) ms`\*\*", "number"),
    "p2.views_middle": ("P2", r"\(`B=[0-9]+`\), \*\*`([0-9.]+) ms`\*\* \(`B=[0-9]+`\), and", "number"),
    "p2.views_large": ("P2", r"and \*\*`([0-9.]+) ms`\*\* \(`B=[0-9]+`\) vs", "number"),
    "p2.batched_small": ("P2", r"vs `([0-9.]+) / [0-9.]+ / [0-9.]+ ms`", "number"),
    "p2.batched_middle": ("P2", r"vs `[0-9.]+ / ([0-9.]+) / [0-9.]+ ms`", "number"),
    "p2.batched_large": ("P2", r"vs `[0-9.]+ / [0-9.]+ / ([0-9.]+) ms`", "number"),
    "p2.views_ratio_low": ("P2", r"\(\*\*`([0-9.]+)–[0-9.]+×` slower\*\*\)", "number"),
    "p2.views_ratio_high": ("P2", r"\(\*\*`[0-9.]+–([0-9.]+)×` slower\*\*\)", "number"),
    "p2.augment_milliseconds": ("P2", r"`augment_batch` \(`p=[0-9.]+`\) takes \*\*`([0-9.]+) ms`\*\*", "number"),
    "p2.augment_batched": ("P2", r"slower\*\* than `([0-9.]+) ms` batched", "number"),
    "p2.augment_ratio": ("P2", r"\(\*\*`([0-9.]+)×` slower\*\* than", "number"),
    "p2.augment_p03_milliseconds": ("P2", r"`([0-9.]+) ms` even at `p=0\.3`\)", "number"),

    # The CUDA synchronizations of the augmentation, audited op by op
    "p3.syncing_image_ops": ("P3", r"\*\*`([0-9]+) / [0-9]+`\*\* image-only ops \(including", "integer"),
    "p3.image_op_count": ("P3", r"\*\*`[0-9]+ / ([0-9]+)`\*\* image-only ops \(including", "integer"),
    "p3.clean_syncs": ("P3", r"triggered \*\*`([0-9.]+)` blocking CUDA syncs/sample\*\*", "number"),
    "p3.geometric_extra": ("P3", r"added \*\*`\+([0-9.]+)` syncs/sample\*\*", "number"),
    "p3.geometric_total": ("P3", r"\(`([0-9.]+)` total; `random_translation`", "number"),
    "p3.translation_total": ("P3", r"`random_translation` `([0-9.]+)` total\)", "number"),
    "p3.shuffle_syncs": ("P3", r"confirmed \*\*`([0-9.]+)` blocking CUDA sync per sequence\*\*", "number"),

    # The compiler, kernel and memory-format settings of the training step
    "p4.batch_size": ("P4", r"\(`ImageClassifier`, `B=([0-9]+), [0-9]+×[0-9]+`", "integer"),
    "p4.image_size": ("P4", r"`B=[0-9]+, ([0-9]+)×[0-9]+`, baseline", "integer"),
    "p4.baseline_milliseconds": ("P4", r"baseline BF16 `([0-9.]+) ms/step`", "number"),
    "p4.baseline_memory": ("P4", r"baseline BF16 `[0-9.]+ ms/step` / `([0-9.]+) GiB` peak", "number"),
    "p4.fp32_milliseconds": ("P4", r"FP32 no-TF32 `([0-9.]+) ms`", "number"),
    "p4.fp32_memory": ("P4", r"FP32 no-TF32 `[0-9.]+ ms` / `([0-9.]+) GiB`\)", "number"),
    "p4.tf32_milliseconds": ("P4", r"\(`[0-9.]+ -> ([0-9.]+) ms`\), with modest", "number"),
    "p4.tf32_gain": ("P4", r"cut FP32 step time by \*\*`-([0-9.]+) %`\*\*", "percent"),
    "p4.benchmark_milliseconds": ("P4", r"impact in BF16 \(`([0-9.]+) ms`\)", "number"),
    "p4.fused_milliseconds": ("P4", r"trimmed BF16 step time to `([0-9.]+) ms`", "number"),
    "p4.channels_last_milliseconds": ("P4", r"cut step time to \*\*`([0-9.]+) ms` \(`-[0-9.]+ %`", "number"),
    "p4.channels_last_gain": ("P4", r"cut step time to \*\*`[0-9.]+ ms` \(`-([0-9.]+) %`", "percent"),
    "p4.channels_last_speedup": ("P4", r"cut step time to \*\*`[0-9.]+ ms` \(`-[0-9.]+ %`, `([0-9.]+)×` faster",
                                 "number"),
    "p4.compile_milliseconds": ("P4", r"delivered the best result: \*\*`([0-9.]+) ms`", "number"),
    "p4.compile_gain": ("P4", r"delivered the best result: \*\*`[0-9.]+ ms` \(`-([0-9.]+) %`", "percent"),
    "p4.compile_speedup": ("P4", r"delivered the best result: \*\*`[0-9.]+ ms` \(`-[0-9.]+ %`, `([0-9.]+)×` faster",
                           "number"),
    "p4.compile_memory": ("P4", r"cut peak VRAM to \*\*`([0-9.]+) GiB`", "number"),
    "p4.compile_memory_gain": ("P4", r"\(`-([0-9.]+) %` VRAM\)", "percent"),
    "p4.compile_channels_last_milliseconds": ("P4", r"outperformed `torch\.compile` on `channels_last` \(`([0-9.]+) ms`\)",
                                              "number"),

    # Memory and startup work of the data pipeline
    "p5.low_gibibytes": ("P5", r"retains ([0-9]+)–[0-9]+ GiB of parsed JSON", "integer"),
    "p5.high_gibibytes": ("P5", r"retains [0-9]+–([0-9]+) GiB of parsed JSON", "integer"),
    "p6.minimum_scans": ("P6", r"in `SerializedRecords` ([0-9]+) to [0-9]+ separate times", "integer"),
    "p6.maximum_scans": ("P6", r"in `SerializedRecords` [0-9]+ to ([0-9]+) separate times", "integer"),
    "p6.unpickles_millions": ("P6", r"up to ([0-9.]+) million unpickles on ImageNet-22k", "number"),
    "p7.padding_waste": ("P7", r"wasting up to `([0-9.]+) %` of GPU augmentation work", "percent"),
    "p7.minimum_copies": ("P7", r"copy the entire batch ([0-9]+)–[0-9]+ times", "integer"),
    "p7.maximum_copies": ("P7", r"copy the entire batch [0-9]+–([0-9]+) times", "integer"),
    "p8.copy_megabytes": ("P8", r"full-image copy \(`([0-9]+) MB` per batch of", "integer"),
    "p8.copy_batch_size": ("P8", r"`[0-9]+ MB` per batch of ([0-9]+) at", "integer"),
    "p8.copy_image_size": ("P8", r"per batch of [0-9]+ at ([0-9]+) px\)", "integer"),
    "p9.imagenet_classes": ("P9", r"such as ([0-9  ]+)-class ImageNet\)", "integer"),

    # Smaller speed items (P10), including SequenceBatchNormalization measured on the GB10
    "p10.fp16_mask_factor": ("P10", r"binary masks cuts another ([0-9]+)×", "integer"),
    "p10.plasma_calls": ("P10", r"replacing ([0-9]+) `filter2d` calls", "integer"),
    "p10.transfers_low": ("P10", r"issues ([0-9]+)–[0-9]+ synchronous", "integer"),
    "p10.transfers_high": ("P10", r"issues [0-9]+–([0-9]+) synchronous", "integer"),
    "p10.sequence_normalization_slowdown": ("P10", r"Measured \*\*`([0-9.]+)×` slower\*\* than `nn\.BatchNorm2d`",
                                            "number"),
    "p10.sequence_bf16_milliseconds": ("P10", r"in BF16 \(`([0-9.]+) ms` vs `[0-9.]+ ms`", "number"),
    "p10.bn2d_bf16_milliseconds": ("P10", r"in BF16 \(`[0-9.]+ ms` vs `([0-9.]+) ms`", "number"),
    "p10.sequence_frames": ("P10", r"at `N=([0-9]+), C=", "integer"),
    "p10.sequence_channels": ("P10", r"at `N=[0-9]+, C=([0-9]+),", "integer"),
    "p10.sequence_spatial": ("P10", r", ([0-9]+)×[0-9]+`, with unused", "integer"),
    "p10.unused_stats_milliseconds": ("P10", r"alone costing `([0-9.]+) ms`/layer\)", "number"),
    "p10.sequence_fp32_slowdown": ("P10", r"and `([0-9.]+)×` slower in FP32", "number"),
    "p10.sequence_fp32_milliseconds": ("P10", r"in FP32 \(`([0-9.]+)` vs `[0-9.]+ ms`\)", "number"),
    "p10.bn2d_fp32_milliseconds": ("P10", r"in FP32 \(`[0-9.]+` vs `([0-9.]+) ms`\)", "number"),
}


def build_letterbox_grid(ratio_text: str, side: int) -> List[List[int]]:
    """
    Draws the square network input of a letterboxed image for the crop scene of the accuracy chapter: one row per pixel
    row of a small square of side cells, 1 for the rows of the image resized with its aspect ratio kept and 0 for the
    black bars above and below it, placed as compute_letterbox_region centres them.

    Args:
        ratio_text (str): The aspect ratio of the image as the report writes it, e.g. "3:1".
        side (int): The side of the square grid, in cells.

    Returns:
        List[List[int]]: The rows of the grid.
    """
    # Rows of the resized image, centred between the bars as compute_letterbox_region centres them
    width_term, height_term = (int(term) for term in ratio_text.split(sep=":"))
    image_rows = max(1, round(side * height_term / width_term))
    top_rows = (side - image_rows) // 2
    return [[1 if top_rows <= row_index < top_rows + image_rows else 0] * side for row_index in range(side)]


def compute_bar_share(ratio_text: str) -> float:
    """
    Gives the share of the square network input covered by the black letterbox bars of an image of a given aspect
    ratio, 1 - height / width, the black share a crop would hold if it were drawn at random over the whole square,
    compared on screen with the black share the report measured in the views.

    Args:
        ratio_text (str): The aspect ratio as the report writes it, e.g. "16:9".

    Returns:
        float: The share of the square in the bars, between 0 and 1.
    """
    width_term, height_term = (int(term) for term in ratio_text.split(sep=":"))
    return round(1.0 - height_term / width_term, 4)


def check_difference(name: str, first: float, second: float, difference: float, tolerance: float) -> None:
    """
    Checks that a gain or a loss of the report is the difference of its two rates, so that a pattern reading the wrong
    number of a sentence stops the build instead of reaching the video.

    Args:
        name (str): The name of the difference, for the error message.
        first (float): The rate the difference is measured from.
        second (float): The rate the difference is measured to.
        difference (float): The difference written by the report, second - first.
        tolerance (float): The rounding the report allows, in the unit of the rates.

    Raises:
        ValueError: If the difference of the rates and the difference of the report disagree.
    """
    if abs((second - first) - difference) > tolerance:
        raise ValueError(f"{name}: the report gives {difference}, its rates {first} and {second} give "
                         f"{second - first}.")


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts and worked examples from the numbers read: the bar values of the ablations (and
    their error rates, plotted when the accuracies are close), of the GPU stalls and of the compiler settings, the
    letterbox grid of the crop scene and the share of the bars, the effective sample size of the recall interval
    recomputed from its pixels, and the checks that every gain, ratio and total of the report agrees with the numbers
    it was computed from.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If a gain, a ratio, a total or a worked example of the report disagrees with its numbers.
    """
    # The derived tolerance of the TensorRT check: the base tolerance times the factor times the drift ratio
    precision_scale = facts["b7.drift"] / facts["b7.base_tolerance"]
    if abs(facts["b7.base_tolerance"] * facts["b7.difference_factor"] * precision_scale -
           facts["b7.derived_tolerance"]) > 1e-9:
        raise ValueError("The derived tolerance of the TensorRT example does not follow from its drift.")

    # Gains and losses of the ablations, each the difference of its two accuracies
    check_difference(name="b5.v2_gain", first=facts["b5.v1_accuracy"], second=facts["b5.v2_accuracy"],
                     difference=facts["b5.v2_gain"], tolerance=1e-4)
    check_difference(name="b5.v2_gain_second_seed", first=facts["b5.v1_accuracy_second_seed"],
                     second=facts["b5.v2_accuracy_second_seed"], difference=facts["b5.v2_gain_second_seed"],
                     tolerance=1e-4)
    check_difference(name="b5.strip_leading_loss", first=facts["b5.v2_accuracy"],
                     second=facts["b5.strip_leading_accuracy"], difference=facts["b5.strip_leading_loss"],
                     tolerance=1e-4)
    check_difference(name="b5.strip_trailing_loss", first=facts["b5.v2_accuracy"],
                     second=facts["b5.strip_trailing_accuracy"], difference=facts["b5.strip_trailing_loss"],
                     tolerance=1e-4)
    for stage in ["early", "middle", "final"]:
        check_difference(name=f"l1.{stage}_gain", first=facts[f"l1.{stage}_global"],
                         second=facts[f"l1.{stage}_excluded"], difference=facts[f"l1.{stage}_gain"], tolerance=1e-4)
    for seed in ["first_seed", "second_seed", "mean"]:
        check_difference(name=f"l1.{seed}_gain", first=facts[f"l1.{seed}_global"],
                         second=facts[f"l1.{seed}_excluded"], difference=facts[f"l1.{seed}_gain"], tolerance=1e-4)
    if abs((facts["l1.first_seed_excluded"] + facts["l1.second_seed_excluded"]) / 2 - facts["l1.mean_excluded"]) > 1e-4:
        raise ValueError("The two-seed mean of the weight decay ablation is not the mean of its seeds.")
    if abs(1.0 - facts["l1.gamma_global"] / facts["l1.gamma_excluded"] - facts["l1.gamma_shrink"]) > 5e-4:
        raise ValueError("The shrinkage of the BN scales does not follow from their two means.")
    check_difference(name="l3.gain", first=facts["l3.baseline_accuracy"], second=facts["l3.projection_accuracy"],
                     difference=facts["l3.gain"], tolerance=1e-4)
    if abs(facts["l3.projection_parameters"] / facts["l3.baseline_parameters"] - 1.0 -
           facts["l3.parameter_increase"]) > 5e-5:
        raise ValueError("The parameter increase of the projection shortcuts does not follow from its counts.")
    check_difference(name="l5.gain", first=facts["l5.linear_accuracy"], second=facts["l5.area_accuracy"],
                     difference=facts["l5.gain"], tolerance=1e-4)
    if round(facts["l5.source_size"] / facts["setup.image_size"], 2) != facts["l5.downsampling_factor"]:
        raise ValueError("The downsampling factor of the interpolation ablation does not follow from its sizes.")
    check_difference(name="l6.first_copied_loss", first=facts["l6.first_lagged"], second=facts["l6.first_copied"],
                     difference=facts["l6.first_copied_loss"], tolerance=1e-4)
    check_difference(name="l6.first_update_gain", first=facts["l6.first_lagged"], second=facts["l6.first_update"],
                     difference=facts["l6.first_update_gain"], tolerance=1e-4)
    check_difference(name="l6.second_update_gain", first=facts["l6.second_lagged"], second=facts["l6.second_update"],
                     difference=facts["l6.second_update_gain"], tolerance=1e-4)
    check_difference(name="l6.third_copied_loss", first=facts["l6.third_lagged"], second=facts["l6.third_copied"],
                     difference=facts["l6.third_copied_loss"], tolerance=1e-4)
    if facts["setup.baseline_accuracy"] != facts["b5.v1_accuracy"] or \
            facts["setup.baseline_accuracy"] != facts["l5.area_accuracy"] or \
            facts["setup.baseline_accuracy"] != facts["l6.third_live"]:
        raise ValueError("The baseline run of the accuracy ablations no longer has one accuracy across the findings.")

    # The effective sample size of the recall interval: all the pixels, reduced by the t correction of two groups
    if facts["m2.group_count"] * facts["m2.pixels_per_image"] != facts["m2.sample_count"]:
        raise ValueError("The pixel count of the recall interval example is not its images times their pixels.")
    tail_probability = (1.0 - RECALL_CONFIDENCE_LEVEL) / 2.0
    degrees_of_freedom_factor = (norm.ppf(q=1.0 - tail_probability) /
                                 t.ppf(q=1.0 - tail_probability, df=facts["m2.group_count"] - 1)) ** 2
    exact_effective_size = facts["m2.sample_count"] * degrees_of_freedom_factor
    recomputed_size = round(exact_effective_size)
    if recomputed_size != facts["m2.effective_size"]:
        raise ValueError(f"The effective sample size recomputed from the pixels is {recomputed_size}, the report says "
                         f"{facts['m2.effective_size']}.")

    # Exact Clopper-Pearson half-width at recall 0.5 matching recall_intervals.py, for both pixel and group fallbacks
    exact_half_width = round((0.5 - float(beta.ppf(q=tail_probability, a=0.5 * exact_effective_size,
                                                   b=0.5 * exact_effective_size + 1.0))) * 100.0, 2)
    group_half_width = round((0.5 - float(beta.ppf(q=tail_probability, a=0.5 * facts["m2.group_count"],
                                                   b=0.5 * facts["m2.group_count"] + 1.0))) * 100.0, 2)

    # Check the second-step copied-BN loss and the A7b loss against their accuracies
    check_difference(name="b5.strip_trailing_projection_loss", first=facts["b5.v2_accuracy"],
                     second=facts["b5.strip_trailing_projection_accuracy"],
                     difference=facts["b5.strip_trailing_projection_loss"], tolerance=1e-4)
    check_difference(name="l6.second_copied_loss", first=facts["l6.second_lagged"], second=facts["l6.second_copied"],
                     difference=facts["l6.second_copied_loss"], tolerance=1e-4)

    # The GPU waits of the .item() reads: the added time is the difference of the step times, and its share
    for batch in ["small", "large"]:
        added = facts[f"p1.{batch}_after"] - facts[f"p1.{batch}_before"]
        if abs(added - facts[f"p1.{batch}_added"]) > 1e-6 or \
                abs(added / facts[f"p1.{batch}_before"] - facts[f"p1.{batch}_share"]) > 5e-5:
            raise ValueError(f"The .item() stall of the {batch} batch does not follow from its step times.")

    # The augmentation loop against the batched baseline, at every batch size
    view_ratios = [facts[f"p2.views_{size}"] / facts[f"p2.batched_{size}"] for size in ["small", "middle", "large"]]
    if round(min(view_ratios), 1) != facts["p2.views_ratio_low"] or \
            round(max(view_ratios), 1) != facts["p2.views_ratio_high"] or \
            round(facts["p2.augment_milliseconds"] / facts["p2.augment_batched"], 1) != facts["p2.augment_ratio"] or \
            2 * facts["p2.large_batch"] != facts["p2.sequential_passes"]:
        raise ValueError("The slowdowns of the augmentation loop do not follow from its timings.")

    # The synchronizations of the box augmentations add up
    if abs(facts["p3.clean_syncs"] + facts["p3.geometric_extra"] - facts["p3.geometric_total"]) > 1e-9:
        raise ValueError("The synchronizations of the geometric box types do not add up.")

    # The compiler and memory-format gains, each against its baseline
    for name, baseline, value in [("p4.tf32_gain", "p4.fp32_milliseconds", "p4.tf32_milliseconds"),
                                  ("p4.channels_last_gain", "p4.baseline_milliseconds",
                                   "p4.channels_last_milliseconds"),
                                  ("p4.compile_gain", "p4.baseline_milliseconds", "p4.compile_milliseconds"),
                                  ("p4.compile_memory_gain", "p4.baseline_memory", "p4.compile_memory")]:
        if abs(1.0 - facts[value] / facts[baseline] - facts[name]) > 5e-4:
            raise ValueError(f"{name} does not follow from {baseline} and {value}.")

    # The copy of the resized images: a batch of uint8 BGR images, in mebibytes
    mebibytes_per_image = facts["p8.copy_image_size"] ** 2 * 3 / 2 ** 20
    copy_mebibytes = facts["p8.copy_batch_size"] * mebibytes_per_image
    if copy_mebibytes != facts["p8.copy_megabytes"]:
        raise ValueError(f"The copied batch of the report holds {copy_mebibytes} MiB, the report says "
                         f"{facts['p8.copy_megabytes']}.")

    return {
        "b5.v1_error": round(1.0 - facts["b5.v1_accuracy"], 4),
        "b5.v2_error": round(1.0 - facts["b5.v2_accuracy"], 4),
        "b5.strip_leading_error": round(1.0 - facts["b5.strip_leading_accuracy"], 4),
        "b5.strip_trailing_error": round(1.0 - facts["b5.strip_trailing_accuracy"], 4),
        "b5.error_bars": [round(1.0 - facts[name], 4) for name in ["b5.v1_accuracy", "b5.v2_accuracy",
                                                                    "b5.strip_leading_accuracy",
                                                                    "b5.strip_trailing_accuracy"]],
        "b7.precision_scale": round(precision_scale),
        "l1.high_decay_excluded_bars": [facts["l1.early_excluded"], facts["l1.middle_excluded"],
                                        facts["l1.final_excluded"]],
        "l1.high_decay_global_bars": [facts["l1.early_global"], facts["l1.middle_global"], facts["l1.final_global"]],
        "l1.moderate_excluded_bars": [facts["l1.first_seed_excluded"], facts["l1.second_seed_excluded"],
                                      facts["l1.mean_excluded"]],
        "l1.moderate_global_bars": [facts["l1.first_seed_global"], facts["l1.second_seed_global"],
                                    facts["l1.mean_global"]],
        "l1.global_seed_spread": round((facts["l1.first_seed_global"] - facts["l1.second_seed_global"]) * 100, 2),
        "l3.baseline_error": round(1.0 - facts["l3.baseline_accuracy"], 4),
        "l3.projection_error": round(1.0 - facts["l3.projection_accuracy"], 4),
        "l3.added_parameters": facts["l3.projection_parameters"] - facts["l3.baseline_parameters"],
        "l4.letterbox_grid": build_letterbox_grid(ratio_text=facts["l4.triple_ratio"], side=LETTERBOX_GRID_SIDE),
        "l4.bar_shares": [compute_bar_share(ratio_text=facts[f"l4.{name}_ratio"]) for name in ["wide", "double",
                                                                                               "triple"]],
        "l4.black_shares": [facts["l4.wide_black"], facts["l4.double_black"], facts["l4.triple_black"]],
        "l4.triple_bar_share": compute_bar_share(ratio_text=facts["l4.triple_ratio"]),
        "l5.area_error": round(1.0 - facts["l5.area_accuracy"], 4),
        "l5.linear_error": round(1.0 - facts["l5.linear_accuracy"], 4),
        "l6.lagged_bars": [facts["l6.first_lagged"], facts["l6.second_lagged"], facts["l6.third_lagged"]],
        "l6.copied_bars": [facts["l6.first_copied"], facts["l6.second_copied"], facts["l6.third_copied"]],
        "l6.update_bars": [facts["l6.first_update"], facts["l6.second_update"], facts["l6.third_update"]],
        "l6.live_bars": [facts["l6.first_live"], facts["l6.second_live"], facts["l6.third_live"]],
        "m2.degrees_of_freedom_factor": round(degrees_of_freedom_factor, 4),
        "m2.exact_half_width": exact_half_width,
        "m2.group_half_width": group_half_width,
        "p1.small_bars": [facts["p1.small_before"], facts["p1.small_after"]],
        "p1.large_bars": [facts["p1.large_before"], facts["p1.large_after"]],
        "p2.loop_bars": [facts["p2.views_small"], facts["p2.views_middle"], facts["p2.views_large"]],
        "p2.batched_bars": [facts["p2.batched_small"], facts["p2.batched_middle"], facts["p2.batched_large"]],
        "p2.augment_bars": [facts["p2.augment_milliseconds"], facts["p2.augment_batched"]],
        "p4.step_bars": [facts["p4.baseline_milliseconds"], facts["p4.benchmark_milliseconds"],
                         facts["p4.fused_milliseconds"], facts["p4.channels_last_milliseconds"],
                         facts["p4.compile_channels_last_milliseconds"], facts["p4.compile_milliseconds"]],
        "p4.fp32_bars": [facts["p4.fp32_milliseconds"], facts["p4.tf32_milliseconds"]],
        "p4.memory_bars": [facts["p4.baseline_memory"], facts["p4.compile_memory"]],
        "p8.mebibytes_per_image": int(mebibytes_per_image),
    }


def count_numbered_bugs(report_path: Path) -> Dict[str, Any]:
    """
    Counts the numbered items of the section of the smaller shared bugs, which audit_reader.read_report reads as one
    item since they are written "1. **...**" under a "Location & Details" bullet, and gives the scorecard facts of the
    smaller items again with that count, so that the scorecard and the chapter of the smaller bugs agree with the report.

    Args:
        report_path (Path): The general audit report.

    Returns:
        Dict[str, Any]: The 'scorecard.bugs_grouped', 'scorecard.grouped_total', 'scorecard.grouped_counts' and
            'scorecard.grouped_count_labels' facts, corrected.

    Raises:
        ValueError: If the section holds no numbered item, or the reader no longer reads it as one item.
    """
    report = read_report(report_path=report_path)
    numbered_count = len(NUMBERED_ITEM_PATTERN.findall(string=report["sections"][NUMBERED_BUGS_SECTION]))
    if numbered_count == 0 or len(report["grouped"][NUMBERED_BUGS_SECTION]) != 1:
        raise ValueError(f"The section {NUMBERED_BUGS_SECTION} of {report_path} no longer holds numbered items read as "
                         f"one item: remove the correction of count_numbered_bugs.")

    # Smaller items of every category, the numbered bugs counted one by one
    grouped_counts = [numbered_count] + [sum(len(items) for identifier, items in report["grouped"].items()
                                             if identifier[0] == letter) for letter in ["L", "M", "P"]]
    return {"scorecard.bugs_grouped": numbered_count, "scorecard.grouped_total": sum(grouped_counts),
            "scorecard.grouped_counts": grouped_counts,
            "scorecard.grouped_count_labels": [str(count) for count in grouped_counts]}


def read_actions_taken_facts(actions_path: Path) -> Dict[str, Any]:
    """
    Counts how many Shared Pipeline findings have moved out of general.md into audit_actions_taken.md as either
    Implemented or Not implemented, so Part 1 and Part 3 report the exact count of already-fixed bugs.

    Args:
        actions_path (Path): Path to documentation/task_audit/audit_actions_taken.md.

    Returns:
        Dict[str, Any]: Counts of implemented, not-implemented and total shared-pipeline actions.

    Raises:
        FileNotFoundError: If audit_actions_taken.md does not exist.
        ValueError: If the Shared Pipeline section is missing or holds no action rows.
    """
    if not actions_path.is_file():
        raise FileNotFoundError(f"No audit actions file found at {actions_path}.")
    text = actions_path.read_text(encoding="utf-8")

    # Isolate the ## Shared Pipeline section up to the next ## heading or end of file
    section_match = re.search(pattern=r"^## Shared Pipeline\s*$(.*?)(?=^## |\Z)", string=text,
                              flags=re.MULTILINE | re.DOTALL)
    if section_match is None:
        raise ValueError(f"{actions_path} has no '## Shared Pipeline' section.")
    rows = ACTION_ROW_PATTERN.findall(string=section_match.group(1))
    if not rows:
        raise ValueError(f"{actions_path} has no shared-pipeline action rows.")

    implemented_count = sum(1 for _, status, _ in rows if status == "Implemented")
    not_implemented_count = sum(1 for _, status, _ in rows if status == "Not implemented")
    return {
        "actions.implemented_count": implemented_count,
        "actions.not_implemented_count": not_implemented_count,
        "actions.total_count": len(rows),
    }


def build_navigation_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes chapter agendas, per-chapter finding totals and 1-based position markers across all three shared pipeline
    audit parts directly from the report scorecard so no storyboard ever hardcodes a count.

    Args:
        facts (Dict[str, Any]): Complete report and scorecard facts including count_numbered_bugs.

    Returns:
        Dict[str, Any]: Navigation counts and position integers keyed under 'nav.*'.

    Raises:
        ValueError: If any chapter split exceeds the live scorecard counts of general.md.
    """
    part_1_chapter_3_priority = facts["scorecard.bugs"] - PART_1_CHAPTER_2_PRIORITY_COUNT
    part_1_chapter_3_smaller = facts["scorecard.bugs_grouped"] - PART_1_CHAPTER_2_SMALLER_COUNT
    part_2_chapter_2_priority = facts["scorecard.accuracy"] - PART_2_CHAPTER_1_PRIORITY_COUNT
    part_2_chapter_2_smaller = facts["scorecard.accuracy_grouped"] - PART_2_CHAPTER_1_SMALLER_COUNT
    part_2_chapter_3_priority = facts["scorecard.metrics"]
    part_2_chapter_3_smaller = facts["scorecard.metrics_grouped"]
    part_3_chapter_2_priority = facts["scorecard.speed"] - PART_3_CHAPTER_1_PRIORITY_COUNT
    part_3_chapter_2_smaller = facts["scorecard.speed_grouped"]

    if min(part_1_chapter_3_priority, part_1_chapter_3_smaller, part_2_chapter_2_priority, part_2_chapter_2_smaller,
           part_3_chapter_2_priority) < 1:
        raise ValueError("Chapter split counts no longer fit the live scorecard of documentation/task_audit/general.md.")

    part_1_chapter_2_total = PART_1_CHAPTER_2_PRIORITY_COUNT + PART_1_CHAPTER_2_SMALLER_COUNT
    part_1_chapter_3_total = part_1_chapter_3_priority + part_1_chapter_3_smaller
    part_2_chapter_1_total = PART_2_CHAPTER_1_PRIORITY_COUNT + PART_2_CHAPTER_1_SMALLER_COUNT
    part_2_chapter_2_total = part_2_chapter_2_priority + part_2_chapter_2_smaller
    part_2_chapter_3_total = part_2_chapter_3_priority + part_2_chapter_3_smaller
    part_3_chapter_2_total = part_3_chapter_2_priority + part_3_chapter_2_smaller

    navigation: Dict[str, Any] = {
        "nav.parts_total": PART_COUNT,
        "nav.chapters_total": CHAPTER_COUNT,
        "nav.story_steps": STORY_STEP_COUNT,
        "nav.smaller_parts": SMALLER_PART_COUNT,
        "nav.p1_ch2_priority": PART_1_CHAPTER_2_PRIORITY_COUNT,
        "nav.p1_ch2_smaller": PART_1_CHAPTER_2_SMALLER_COUNT,
        "nav.p1_ch2_total": part_1_chapter_2_total,
        "nav.p1_ch3_priority": part_1_chapter_3_priority,
        "nav.p1_ch3_smaller": part_1_chapter_3_smaller,
        "nav.p1_ch3_total": part_1_chapter_3_total,
        "nav.p2_ch1_priority": PART_2_CHAPTER_1_PRIORITY_COUNT,
        "nav.p2_ch1_smaller": PART_2_CHAPTER_1_SMALLER_COUNT,
        "nav.p2_ch1_total": part_2_chapter_1_total,
        "nav.p2_ch2_priority": part_2_chapter_2_priority,
        "nav.p2_ch2_smaller": part_2_chapter_2_smaller,
        "nav.p2_ch2_total": part_2_chapter_2_total,
        "nav.p2_ch3_priority": part_2_chapter_3_priority,
        "nav.p2_ch3_smaller": part_2_chapter_3_smaller,
        "nav.p2_ch3_total": part_2_chapter_3_total,
        "nav.p3_ch1_total": PART_3_CHAPTER_1_PRIORITY_COUNT,
        "nav.p3_ch2_priority": part_3_chapter_2_priority,
        "nav.p3_ch2_smaller": part_3_chapter_2_smaller,
        "nav.p3_ch2_total": part_3_chapter_2_total,
        "nav.p3_ch3_total": PART_3_CHAPTER_3_TOPIC_COUNT,
    }

    # Add 1-based position integers up to the largest chapter count so markers quote {{general.nav.pos_N}}
    maximum_position = max(PART_COUNT, CHAPTER_COUNT, STORY_STEP_COUNT, part_1_chapter_2_total, part_1_chapter_3_total,
                           part_2_chapter_1_total, part_2_chapter_2_total, part_2_chapter_3_total,
                           part_3_chapter_2_total, PART_3_CHAPTER_3_TOPIC_COUNT)
    for position in range(1, maximum_position + 1):
        navigation[f"nav.pos_{position}"] = position
    return navigation


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the three shared pipeline audit videos from general.md and audit_actions_taken.md, counting the
    numbered smaller bugs and deriving all chart values and navigation markers.

    Args:
        output_folder (Path): The figures folder of the series in the cache (facts.json is written there by the runner).
        experiments_folder (Path): The folder of the audit reports, documentation/task_audit.
        force (bool): Unused, nothing being cached.

    Returns:
        Dict[str, Any]: The facts of the series.
    """
    report_path = experiments_folder / REPORT_NAME
    facts = build_series_facts(report_path=report_path, fact_patterns=FACT_PATTERNS, derive_facts=derive_facts)
    facts.update(count_numbered_bugs(report_path=report_path))
    facts.update(read_actions_taken_facts(actions_path=experiments_folder / ACTIONS_TAKEN_NAME))
    facts.update(build_navigation_facts(facts=facts))
    return facts
