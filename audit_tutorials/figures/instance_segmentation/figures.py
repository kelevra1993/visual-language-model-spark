"""
Facts of the instance segmentation audit video (audit_tutorials/storyboards/06_instance_segmentation), read from
documentation/task_audit/instance_segmentation.md by the shared reader audit_reader.py: the scorecard of the report, the
severity and status of every finding, and every number the chapters quote (the paste leak, the GB10 ablation of the box
drop of the image branch, the template defaults, the converged-checkpoint checks of the pasting and of the empty masks,
and the speed and memory measurements), each read from the section of its finding so that a changed report changes the
video, or stops the build when a number is gone. The paste leak is also measured again here with the real
paste_instance_masks of the repository on the CPU, which draws the profile of a pasted mask across its box edge for the
pasting scenes and stops the build when the code no longer gives the numbers of the report. Started by
audit_tutorials/figures/make_figures.py, which writes the facts to facts.json for the storyboards.
"""

import ast
import math
import torch
import yaml

from pathlib import Path
from typing import Any, Dict, List

from audit_tutorials.figures.audit_reader import build_series_facts
from tutorial_builder.figure_context import find_repository_root
from vision_training.models.instance_segmentation.mask_operations import paste_instance_masks

# Report of the series, in the folder of the audit reports given as the experiments folder of the build
REPORT_NAME = "instance_segmentation.md"

# Template configuration of the task, whose mask resolution, maximum detections and batch size the paste profile and
# the checks of the evaluation and validation findings read
CONFIGURATION_PATH = Path("vision_training/configurations/instance_segmentation/configuration_example.yaml")

# Trainer of the task, whose chunk size of the mask overlaps sets how often the ground truth masks are cut again
TRAINER_PATH = Path("vision_training/trainers/instance_segmentation_trainer.py")

# Side of the network input on which the paste leak is measured again: the 512 pixel box of the report fits inside it
# with room for the leak around it
LEAK_IMAGE_SIZE = 1024

# Pixels on both sides of the left box edge drawn by the paste profile, a little more than half a mask cell of a 512
# pixel box of 28 cells
PROFILE_HALF_WIDTH = 14

# Structural navigation counts of the single-video instance segmentation audit series
NAVIGATION_CHAPTER_COUNT = 5
NAVIGATION_STORY_STEPS = 5
NAVIGATION_CHAPTER_2_PRIORITY = 3
NAVIGATION_CHAPTER_2_SMALLER = 3
NAVIGATION_CHAPTER_3_PRIORITY = 3
NAVIGATION_CHAPTER_3_SMALLER = 3
NAVIGATION_CHAPTER_4_METRICS_PRIORITY = 2
NAVIGATION_CHAPTER_4_METRICS_SMALLER = 2
NAVIGATION_CHAPTER_4_SPEED_PRIORITY = 6
NAVIGATION_CHAPTER_4_SMALLER_PARTS = 2
NAVIGATION_MAXIMUM_POSITION = 10

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'overview:<ID>',
# 'non_issues' or 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 measurements, from the introduction of the report
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.first_measurement_date": ("report", r"on NVIDIA GB10 \(`([0-9-]+)`–`[0-9-]+`\)", "text"),
    "audit.last_measurement_date": ("report", r"on NVIDIA GB10 \(`[0-9-]+`–`([0-9-]+)`\)", "text"),

    # Transfer of the mask heads: nothing to quote but the configuration, read by the storyboards

    # The empty batches into the batch normalization, refuted on the GB10
    "b2.pytorch_version": ("B2", r"Refuted as a PyTorch ([0-9]+\.[0-9]+)\.[0-9]+\+cu[0-9]+ crash", "text"),
    "b2.pytorch_build": ("B2", r"Refuted as a PyTorch ([0-9.]+\+cu[0-9]+) crash", "text"),
    "b2.channels": ("B2", r"passing `\(0, ([0-9]+), [0-9]+, [0-9]+\)`", "integer"),
    "b2.pool_size": ("B2", r"passing `\(0, [0-9]+, ([0-9]+), [0-9]+\)`", "integer"),
    "b2.empty_shape": ("B2", r"passing `(\(0, [0-9]+, [0-9]+, [0-9]+\))`", "text"),

    # The paste leak outside the boxes
    "b3.leaked_pixels": ("B3", r"\(`([0-9 ]+)` non-zero pixels outside", "integer"),
    "b3.box_size": ("B3", r"non-zero pixels outside a `([0-9]+)×[0-9]+` box", "integer"),
    "b3.pixels_above_probe": ("B3", r"box; `([0-9 ]+)` pixels `>= [0-9.]+`", "integer"),
    "b3.probe_probability": ("B3", r"pixels `>= ([0-9.]+)`; peak", "number"),
    "b3.peak": ("B3", r"peak outside probability `([0-9.]+)`\)", "number"),
    "b3.example_threshold": ("B3", r"Whenever `mask_threshold < [0-9.]+` \(such as `([0-9.]+)`\)", "number"),

    # The box drop of the image branch: the benchmark runs, then the GB10 ablation
    "l1.detector_box_strict": ("L1", r"`DET2`: `([0-9.]+) % -> [0-9.]+ %`", "percent"),
    "l1.boundary_box_gain": ("L1", r"\(`INS1` jumped `\+([0-9.]+)` points Box", "points"),
    "l1.mask_loss_ratio": ("L1", r"dropping `mask_loss` `([0-9.]+)×`", "number"),
    "l1.mask_loss_without_branch": ("L1", r"\(`([0-9.]+) -> [0-9.]+`\)", "number"),
    "l1.mask_loss_with_branch": ("L1", r"\(`[0-9.]+ -> ([0-9.]+)`\)", "number"),
    "l1.box_drop": ("L1", r"\*\*`(-[0-9.]+)` point Box mAP@\[0\.5:0\.95\] drop\*\*", "points"),
    "l1.mask_jump": ("L1", r"\*\*`\+([0-9.]+)` point Mask mAP@\[0\.5:0\.95\] jump\*\*", "points"),
    "l1.mask_strict_without_branch": ("L1", r"`@0\.95`: `([0-9.]+) % -> [0-9.]+ %`", "percent"),
    "l1.mask_strict_with_branch": ("L1", r"`@0\.95`: `[0-9.]+ % -> ([0-9.]+) %`", "percent"),
    "l1.image_size": ("L1", r"GB10 Real `([0-9]+)×[0-9]+` Ablations", "integer"),
    "l1.class_count": ("L1", r"\(([0-9]+)-class `synthetic_shapes`", "integer"),
    "l1.steps": ("L1", r"`synthetic_shapes`, ([0-9 ]+) cosine steps", "integer"),
    "l1.batch_size": ("L1", r"cosine steps, `B=([0-9]+)`", "integer"),
    "l1.seed": ("L1", r"identical seed ([0-9]+) & batch order", "integer"),
    "l1.ins1_thousand_parameters": ("L1", r"`INS1` \(`no Design A`, `([0-9]+)k` params\)", "integer"),
    "l1.loose_overlap": ("L1", r"`no Design A`[^)]*\): LIVE Box `[0-9.]+ %` @([0-9.]+) /", "number"),
    "l1.ins1_box": ("L1", r"`no Design A`[^)]*\): LIVE Box `([0-9.]+) %` @0\.5", "percent"),
    "l1.ins1_box_strict": ("L1", r"`no Design A`[^)]*\): LIVE Box `[0-9.]+ %` @0\.5 / `([0-9.]+) %`", "percent"),
    "l1.ins1_mask": ("L1", r"`no Design A`.*?\| Mask `([0-9.]+) %`", "percent"),
    "l1.ins2_thousand_parameters": ("L1", r"`Design A repo`, `([0-9 ]+)k` params", "integer"),
    "l1.ins2_box": ("L1", r"`Design A repo`[^)]*\): LIVE Box `([0-9.]+) %` @0\.5", "percent"),
    "l1.ins2_box_strict": ("L1", r"`Design A repo`[^)]*\): LIVE Box `[0-9.]+ %` @0\.5 / `([0-9.]+) %`", "percent"),
    "l1.ins2_box_ema": ("L1", r"`Design A repo`.*?\(`EMA ([0-9.]+) %`", "percent"),
    "l1.ins2_mask": ("L1", r"`Design A repo`.*?\| Mask `([0-9.]+) %`", "percent"),
    "l1.ins2_mask_ema": ("L1", r"\(`@0\.95 = [0-9.]+ %`; `EMA ([0-9.]+) %`\)", "percent"),
    "l1.h5_box_strict": ("L1", r"dropped to `[0-9.]+ %` / `([0-9.]+) %` Box", "percent"),
    "l1.h5_box_change": ("L1", r"Box \(\*\*`(-[0-9.]+)` points\*\*\)", "points"),
    "l1.h5_mask": ("L1", r"and `([0-9.]+) %` Mask \(\*\*`-", "percent"),
    "l1.h5_mask_change": ("L1", r"Mask \(\*\*`(-[0-9.]+)` points\*\*\)", "points"),
    "l1.h6_regression_weight": ("L1", r"`H6` \(`Design A \+ BN \+ reg_w=([0-9.]+)`", "number"),
    "l1.h6_box_strict": ("L1", r"dropped further to `([0-9.]+) %` Box", "percent"),
    "l1.h6_mask": ("L1", r"dropped further to `[0-9.]+ %` Box / `([0-9.]+) %` Mask", "percent"),
    "l1.ins3_box_strict": ("L1", r"and `([0-9.]+) %` Box / `[0-9.]+ %` Mask \(`INS3`\)", "percent"),
    "l1.ins3_mask": ("L1", r"`([0-9.]+) %` Mask \(`INS3`\)", "percent"),
    "l1.refuted_box_largest_drop": ("overview:L1", r"\(`-[0-9.]+` to `(-[0-9.]+)` Box\)", "points"),
    "l1.auxiliary_loss_weight": ("L1", r"`H8` \(`Design A \+ ([0-9.]+)×` auxiliary", "number"),
    "l1.auxiliary_parameters": ("L1", r"`\+([0-9 ]+)` training-only params", "integer"),
    "l1.h8_box": ("L1", r"LIVE Box \*\*`([0-9.]+) %` @0\.5", "percent"),
    "l1.h8_box_strict": ("L1", r"LIVE Box \*\*`[0-9.]+ %` @0\.5 / `([0-9.]+) %`", "percent"),
    "l1.h8_box_ema_gain": ("L1", r"EMA \*\*`[0-9.]+ %` \(`\+([0-9.]+)` points\)", "points"),
    "l1.h8_mask": ("L1", r"Mask \*\*`([0-9.]+) %` LIVE / `[0-9.]+ %` EMA \(`\+", "percent"),
    "l1.h8_mask_ema": ("L1", r"Mask \*\*`[0-9.]+ %` LIVE / `([0-9.]+) %` EMA \(`\+", "percent"),
    "l1.h8_mask_ema_gain": ("L1", r"`[0-9.]+ %` EMA \(`\+([0-9.]+)` points\)\*\*", "points"),
    "l1.recommended_beta": ("L1", r"`H7` \(`Design A \+ H4 beta=([0-9.]+), reg_w=", "number"),
    "l1.recommended_regression_weight": ("L1", r"`H7` \(`Design A \+ H4 beta=[0-9.]+, reg_w=([0-9.]+)`", "number"),
    "l1.h7_box": ("L1", r"Box @0\.5 \*\*`([0-9.]+) %` \(`\+", "percent"),
    "l1.h7_box_gain": ("L1", r"Box @0\.5 \*\*`[0-9.]+ %` \(`\+([0-9.]+)` points\)\*\*", "points"),
    "l1.h7_box_strict": ("L1", r"points\)\*\* / @\[0\.5:0\.95\] `([0-9.]+) %`", "percent"),
    "l1.h7_mask": ("L1", r"and Mask \*\*`([0-9.]+) %` LIVE \(`\+", "percent"),
    "l1.h9_mask": ("L1", r"best overall Mask mAP \(`([0-9.]+) %` LIVE", "percent"),
    "l1.h9_mask_ema": ("L1", r"best overall Mask mAP \(`[0-9.]+ %` LIVE / `([0-9.]+) %` EMA", "percent"),
    "l1.h9_mask_gain": ("L1", r"EMA, `\+([0-9.]+)` / `\+[0-9.]+` points over `INS2`\) AND", "points"),
    "l1.h9_mask_ema_gain": ("L1", r"EMA, `\+[0-9.]+` / `\+([0-9.]+)` points over `INS2`\) AND", "points"),
    "l1.h9_box": ("L1", r"best Box mAP@0\.5 \(`([0-9.]+) %` LIVE", "percent"),
    "l1.h9_box_ema": ("L1", r"best Box mAP@0\.5 \(`[0-9.]+ %` LIVE / `([0-9.]+) %` EMA", "percent"),
    "l1.h9_box_gain": ("L1", r"EMA, `\+([0-9.]+)` / `\+[0-9.]+` points over `INS2`, surpassing", "points"),
    "l1.h9_box_ema_gain": ("L1", r"EMA, `\+[0-9.]+` / `\+([0-9.]+)` points over `INS2`, surpassing", "points"),
    "l1.h9_box_strict": ("L1", r"with `([0-9.]+) %` / `[0-9.]+ %` Box @\[0\.5:0\.95\]", "percent"),

    # The defaults of the template
    "l2.ema_gain_low": ("L2", r"EMA adding `\+([0-9.]+)` to", "points"),
    "l2.ema_gain_high": ("L2", r"to `\+([0-9.]+)` Mask mAP points", "points"),
    "l2.coco_classes": ("L2", r"on ([0-9]+)-class COCO-2017", "integer"),
    "l2.first_level_stride": ("L2", r"starts `DetectionLevels` at stride-([0-9]+) block", "integer"),
    "l2.missing_level_stride": ("L2", r"missing stride-([0-9]+) block", "integer"),

    # The smaller learning hindrances: binarization, under-scaled init, per-level BN starvation
    "l4.binarization_threshold": ("L4", r"Hard `>= ([0-9.]+)` binarization", "number"),
    "l4.quantized_pixels": ("L4", r"\(~([0-9]+) px on [0-9]+ px objects\)", "integer"),
    "l4.large_object_pixels": ("L4", r"on ([0-9]+) px objects\)", "integer"),
    "l4.init_underscale": ("L4", r"\(([0-9]+)× under-scaled on unnormalized", "integer"),
    "l4.bilinear_slow_start": ("L4", r"Stage 4 bilinear's `(-[0-9.]+)`-point slow start", "points"),
    "l4.coarse_proposals_low": ("L4", r"receive only ([0-9.]+)–[0-9.]+ proposals/image", "number"),
    "l4.coarse_proposals_high": ("L4", r"receive only [0-9.]+–([0-9.]+) proposals/image", "number"),
    "l4.shared_large_gain": ("L4", r"Stage 5 `shared: True`'s `(\+[0-9.]+)` point gain on Large", "points"),

    # The border fall-off of the pasting, checked on a converged checkpoint
    "m1.edge_value": ("M1", r"decay down to `([0-9.]+)` on edges", "number"),
    "m1.corner_value": ("M1", r"and `([0-9.]+)` at corners", "number"),
    "m1.example_probability": ("M1", r"on solid squares at `p = ([0-9.]+)`\)", "number"),
    "m1.checkpoint": ("M1", r"Converged-Checkpoint Check \(`(Iteration_[0-9]+)` EMA", "text"),
    "m1.image_count": ("M1", r"EMA, `([0-9 ]+)` `test_5000` images", "integer"),
    "m1.detection_count": ("M1", r"images, `([0-9 ]+)` dets;", "integer"),
    "m1.box": ("M1", r"dets; Box `([0-9.]+) %` @0\.5", "percent"),
    "m1.box_strict": ("M1", r"dets; Box `[0-9.]+ %` @0\.5 / `([0-9.]+) %`", "percent"),
    "m1.default_threshold": ("M1", r"- `thr = ([0-9.]+)`: \*\*repo zero-padded", "number"),
    "m1.repository_at_default": ("M1", r"repo zero-padded `([0-9.]+) %` @\[0\.5:0\.95\]", "percent"),
    "m1.repository_strict_at_default": ("M1", r"repo zero-padded `[0-9.]+ %` @\[0\.5:0\.95\] / `([0-9.]+) %` @0\.95",
                                        "percent"),
    "m1.clamped_at_default": ("M1", r"BEAT border-clamped `([0-9.]+) %`", "percent"),
    "m1.clamped_strict_at_default": ("M1", r"BEAT border-clamped `[0-9.]+ %` / `([0-9.]+) %`", "percent"),
    "m1.strict_gap_at_default": ("M1", r"\(`(-[0-9.]+)` points at `@0\.95`\)", "points"),
    "m1.low_threshold": ("M1", r"- `thr = ([0-9.]+)`: repo \(", "number"),
    "m1.repository_at_low": ("M1", r"`thr = [0-9.]+`: repo \(`([0-9.]+) %`", "percent"),
    "m1.repository_strict_at_low": ("M1", r"`thr = [0-9.]+`: repo \(`[0-9.]+ %` / `([0-9.]+) %`\)", "percent"),
    "m1.clamped_at_low": ("M1", r"beat border-clamped \(`([0-9.]+) %`", "percent"),
    "m1.clamped_strict_at_low": ("M1", r"beat border-clamped \(`[0-9.]+ %` / `([0-9.]+) %`", "percent"),
    "m1.strict_gap_at_low": ("M1", r"`(-[0-9.]+)` points @0\.95\)", "points"),
    "m1.high_threshold": ("M1", r"- `thr = ([0-9.]+)`: \*\*border-clamped", "number"),
    "m1.clamped_at_high": ("M1", r"\*\*border-clamped \(`([0-9.]+) %`\) beat repo", "percent"),
    "m1.repository_at_high": ("M1", r"beat repo \(`([0-9.]+) %`", "percent"),
    "m1.gap_at_high": ("M1", r"beat repo \(`[0-9.]+ %`, `\+([0-9.]+)` points\)", "points"),

    # The empty masks binned as extra small objects
    "m2.example_box_side": ("M2", r"even if its box is `([0-9]+)×[0-9]+`", "integer"),
    "m2.empty_masks": ("M2", r"converged `Iteration_6000` \(`([0-9]+) / [0-9 ]+` =", "integer"),
    "m2.detections": ("M2", r"converged `Iteration_6000` \(`[0-9]+ / ([0-9 ]+)` =", "integer"),
    "m2.share": ("M2", r"` = `([0-9.]+) %` at `thr", "percent"),

    # The headline metric of the smaller metric items
    "m3.strict_gain": ("M3", r"Design A gained `\+([0-9.]+)` Mask mAP@\[0\.5:0\.95\]", "points"),
    "m3.very_strict_gain": ("M3", r"and `\+([0-9.]+)` Mask mAP@0\.95 while", "points"),
    "m3.loose_change": ("M3", r"slipped `(-[0-9.]+)` points", "points"),

    # The evaluation mask overlaps, and the per-box loop refuted on the GB10
    "p1.recut_factor": ("P1", r"\(`([0-9]+)×` at `[0-9]+ px`", "integer"),
    "p1.recut_image_size": ("P1", r"\(`[0-9]+×` at `([0-9]+) px`", "integer"),
    "p1.recut_factor_original": ("P1", r"\*\*`([0-9]+)×` per image\*\*", "integer"),
    "p1.wasted_gibibytes": ("P1", r"= ~([0-9]+) GiB wasted GPU traffic", "integer"),
    "p1.original_megapixels": ("P1", r"wasted GPU traffic at ([0-9]+) MP", "integer"),
    "p1.synchronizations": ("P1", r"\(`([0-9]+)` syncs per batch of [0-9]+\)", "integer"),
    "p1.synchronization_batch": ("P1", r"syncs per batch of ([0-9]+)\)", "integer"),
    "p1.benchmark_images": ("P1", r"Benchmark Warning \(`([0-9]+)` `[0-9]+ px` images", "integer"),
    "p1.benchmark_image_size": ("P1", r"Benchmark Warning \(`[0-9]+` `([0-9]+) px` images", "integer"),
    "p1.loop_slowdown": ("P1", r"ran \*\*`([0-9.]+)×` SLOWER\*\*", "number"),
    "p1.loop_seconds": ("P1", r"\(`([0-9.]+) s` vs `[0-9.]+ s`, `", "number"),
    "p1.batched_seconds": ("P1", r"\(`[0-9.]+ s` vs `([0-9.]+) s`, `", "number"),

    # The synchronizations and casts of the mask targets
    "p2.milliseconds": ("P2", r"\(`([0-9.]+) ms / [0-9.]+ GiB` for `build_mask_targets`", "number"),
    "p2.gibibytes": ("P2", r"\(`[0-9.]+ ms / ([0-9.]+) GiB` for `build_mask_targets`", "number"),
    "p2.batch_size": ("P2", r"at `B=([0-9]+), [0-9]+ px, [0-9]+ inst`; scales", "integer"),
    "p2.image_size": ("P2", r"at `B=[0-9]+, ([0-9]+) px, [0-9]+ inst`; scales", "integer"),
    "p2.instances": ("P2", r"at `B=[0-9]+, [0-9]+ px, ([0-9]+) inst`; scales", "integer"),
    "p2.total_synchronizations": ("P2", r"### P2\. ~([0-9]+) GPU-to-CPU syncs", "integer"),
    "p2.cast_gibibytes": ("P2", r"\(~`([0-9.]+) GiB`/step\)", "number"),
    "p2.static_batch_size": ("P2", r"loops over all `B = ([0-9]+)` images", "integer"),
    "p2.target_synchronizations": ("P2", r"calling `torch\.nonzero` \(`([0-9]+)` CUDA syncs\)", "integer"),
    "p2.rearrange_synchronizations": ("P2", r"on top of `([0-9]+)` syncs in `_rearrange_predictions_by_batch`", "integer"),
    "p2.level_synchronizations": ("P2", r"and `([0-9]+)` level-partition syncs", "integer"),

    # The mask predictor computing every class
    "p3.synthetic_gibibytes": ("P3", r"\(`([0-9.]+) GiB` at `C=[0-9]+`", "number"),
    "p3.synthetic_classes": ("P3", r"GiB` at `C=([0-9]+)`", "integer"),
    "p3.coco_gibibytes": ("P3", r"`([0-9.]+) GiB` on COCO", "number"),
    "p3.open_images_gibibytes": ("P3", r"`([0-9.]+) GiB` on Open Images", "number"),
    "p3.input_channels": ("P3", r"`1×1 Conv2d\(([0-9]+), C\)`", "integer"),

    # The instance index maps expanded before the geometric augmentations
    "p4.expanded_milliseconds": ("P4", r"\(`([0-9.]+) ms` expanded", "number"),
    "p4.instances": ("P4", r"expanded ([0-9]+)-instance masks", "integer"),
    "p4.index_map_milliseconds": ("P4", r"vs `([0-9.]+) ms` 1-channel index map", "number"),
    "p4.batch_size": ("P4", r"index map at `B=([0-9]+), [0-9]+ px`", "integer"),
    "p4.image_size": ("P4", r"index map at `B=[0-9]+, ([0-9]+) px`", "integer"),
    "p4.slowdown": ("P4", r"— `([0-9.]+)×` slower\)", "number"),

    # The masks of the validation-loss passes
    "p5.boxes": ("P5", r"inference on up to `([0-9 ]+)` boxes", "integer"),

    # The export padding slots and the smaller speed items
    "p6.mega_operations": ("P6", r"runs the full `([0-9]+)M MAC/box` mask branch", "integer"),
    "p6.empty_share": ("P6", r"mask branch on ~`([0-9.]+) %` empty", "percent"),
    "p6.redundancy_low": ("P6", r"\(`([0-9])–[0-9]×` identical", "integer"),
    "p6.redundancy_high": ("P6", r"\(`[0-9]–([0-9])×` identical", "integer"),
    "p6.int64_megabytes": ("P6", r"to `int64` \(`([0-9]+) MB`\) when", "integer"),
    "p6.int16_megabytes": ("P6", r"when `int16` \(`([0-9]+) MB`, max", "integer"),
    "p6.mask_head_overhead": ("P6", r"Stage 3b-A's `\+([0-9.]+) %` step-time overhead", "percent"),

    # The verified non-issues
    "non_issues.segment_limit": ("non_issues", r"`MASK_PRODUCT_SEGMENT_PIXELS = [0-9]+ <= ([0-9]+)`", "integer"),
}


def read_python_constant(file_path: Path, constant_name: str) -> Any:
    """
    Reads a literal constant of a module of the repository without importing it, for the checks of the evaluation
    findings (the chunk size of the mask overlaps of the trainer, whose import would load every trainer).

    Args:
        file_path (Path): The Python file of the repository.
        constant_name (str): The name of a constant assigned at the top of the module.

    Returns:
        Any: The value of its last assignment.

    Raises:
        ValueError: If the module assigns no literal under that name.
    """
    module = ast.parse(source=file_path.read_text(encoding="utf-8"))
    values = [ast.literal_eval(node_or_string=node.value) for node in module.body if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == constant_name for target in node.targets)]
    if not values:
        raise ValueError(f"{file_path} assigns no literal constant {constant_name}.")
    return values[-1]


def measure_paste_leak(mask_resolution: int, box_size: int, probe_probability: float) -> Dict[str, Any]:
    """
    Measures the paste leak of the bug chapter again with the real paste_instance_masks of the repository: a solid
    mask of probability 1 pasted into a square box of the size of the report, its non-zero pixels outside the box
    counted with those reaching the probe probability of the report, and the largest probability outside the box.

    Args:
        mask_resolution (int): The side M of the predicted masks (MaskHead.mask_resolution of the template).
        box_size (int): The side of the square box of the report, in pixels.
        probe_probability (float): The probability from which the report counts the pixels outside the box.

    Returns:
        Dict[str, Any]: The 'leaked_pixels', 'pixels_above_probe' and 'peak' outside the box, and the smallest
            probability inside it, 'inside_minimum'.
    """
    # A box on whole pixels in the middle of the image, the leak fitting around it
    box_start = (LEAK_IMAGE_SIZE - box_size) // 2
    boxes = torch.tensor(data=[[box_start, box_start, box_start + box_size, box_start + box_size]],
                         dtype=torch.float32)
    pasted_mask = paste_instance_masks(masks=torch.ones(size=(1, mask_resolution, mask_resolution)), boxes=boxes,
                                       image_height=LEAK_IMAGE_SIZE, image_width=LEAK_IMAGE_SIZE)[0]

    # Pixels inside the box, then the probabilities left outside it
    inside = torch.zeros(size=pasted_mask.shape, dtype=torch.bool)
    inside[box_start:box_start + box_size, box_start:box_start + box_size] = True
    outside_probabilities = pasted_mask[~inside]
    return {"leaked_pixels": int((outside_probabilities > 0).sum()),
            "pixels_above_probe": int((outside_probabilities >= probe_probability).sum()),
            "peak": round(float(outside_probabilities.max()), 4),
            "inside_minimum": round(float(pasted_mask[inside].min()), 4)}


def build_paste_profile(mask_resolution: int, box_size: int, mask_probability: float) -> List[List[float]]:
    """
    Draws the profile of a pasted mask across the left edge of its box for the pasting scenes (the leak of the bug
    chapter, the border fall-off of the metric chapter): a mask of one probability pasted by the real
    paste_instance_masks into the box of the report, read along the middle row of the box, as points of the pixel
    centre offset from the box edge (negative outside) and of the pasted probability.

    Args:
        mask_resolution (int): The side M of the predicted masks (MaskHead.mask_resolution of the template).
        box_size (int): The side of the square box, in pixels.
        mask_probability (float): The probability of every cell of the mask.

    Returns:
        List[List[float]]: The [offset, probability] points, from PROFILE_HALF_WIDTH pixels outside to as many inside.
    """
    box_start = (LEAK_IMAGE_SIZE - box_size) // 2
    boxes = torch.tensor(data=[[box_start, box_start, box_start + box_size, box_start + box_size]],
                         dtype=torch.float32)
    masks = torch.full(size=(1, mask_resolution, mask_resolution), fill_value=mask_probability)
    pasted_mask = paste_instance_masks(masks=masks, boxes=boxes, image_height=LEAK_IMAGE_SIZE,
                                       image_width=LEAK_IMAGE_SIZE)[0]

    # Middle row of the box, the pixel centres from outside the left edge to inside it
    middle_row = pasted_mask[LEAK_IMAGE_SIZE // 2]
    return [[column + 0.5 - box_start, round(float(middle_row[column]), 4)]
            for column in range(box_start - PROFILE_HALF_WIDTH, box_start + PROFILE_HALF_WIDTH)]


def check_difference(first: float, second: float, expected: float, description: str) -> None:
    """
    Checks that a difference of two rates of the report equals the difference it writes, within the rounding of its
    two decimals in percent, so that the bars and the gains of the chapters always agree.

    Args:
        first (float): The rate subtracted from, between 0 and 1.
        second (float): The rate subtracted, between 0 and 1.
        expected (float): The difference the report writes, between -1 and 1.
        description (str): What the difference is, for the error message.

    Raises:
        ValueError: If the difference of the rates is not the written one.
    """
    if abs((first - second) - expected) > 2e-4:
        raise ValueError(f"{description}: {first} - {second} is not the {expected} of the report.")


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts from the numbers read, after checking that the differences the report writes
    match its rates: the bars of the refuted and of the kept variants of the GB10 ablation, what the best variant left
    of the box drop, the winner of the pasting check at every mask threshold, and the ratios of the speed findings.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If a difference, a ratio or a sum of the report disagrees with its own numbers.
    """
    # The gains and drops the ablation writes, against the runs they are measured from
    check_difference(first=facts["l1.ins1_box_strict"], second=facts["l1.detector_box_strict"],
                     expected=facts["l1.boundary_box_gain"], description="Box gain of the mask head over the detector")
    check_difference(first=facts["l1.ins2_box_strict"], second=facts["l1.ins1_box_strict"],
                     expected=facts["l1.box_drop"], description="Box drop of the image branch")
    check_difference(first=facts["l1.ins2_mask"], second=facts["l1.ins1_mask"], expected=facts["l1.mask_jump"],
                     description="Mask jump of the image branch")
    check_difference(first=facts["l1.h5_box_strict"], second=facts["l1.ins2_box_strict"],
                     expected=facts["l1.h5_box_change"], description="Box change of the upsampling normalization")
    check_difference(first=facts["l1.h5_mask"], second=facts["l1.ins2_mask"], expected=facts["l1.h5_mask_change"],
                     description="Mask change of the upsampling normalization")
    check_difference(first=facts["l1.h6_box_strict"], second=facts["l1.ins2_box_strict"],
                     expected=facts["l1.refuted_box_largest_drop"], description="Box drop of the doubled regression")
    check_difference(first=facts["l1.h7_box"], second=facts["l1.ins2_box"], expected=facts["l1.h7_box_gain"],
                     description="Box gain of the scaled regression")
    check_difference(first=facts["l1.h8_mask_ema"], second=facts["l1.ins2_mask_ema"],
                     expected=facts["l1.h8_mask_ema_gain"], description="Mask gain of the auxiliary loss")
    check_difference(first=facts["l1.h9_mask"], second=facts["l1.ins2_mask"], expected=facts["l1.h9_mask_gain"],
                     description="Mask gain of the combined fix")
    check_difference(first=facts["l1.h9_mask_ema"], second=facts["l1.ins2_mask_ema"],
                     expected=facts["l1.h9_mask_ema_gain"], description="Averaged mask gain of the combined fix")
    check_difference(first=facts["l1.h9_box"], second=facts["l1.ins2_box"], expected=facts["l1.h9_box_gain"],
                     description="Box gain of the combined fix")
    check_difference(first=facts["l1.h9_box_ema"], second=facts["l1.ins2_box_ema"],
                     expected=facts["l1.h9_box_ema_gain"], description="Averaged box gain of the combined fix")
    if round(facts["l1.mask_loss_without_branch"] / facts["l1.mask_loss_with_branch"], 1) != facts["l1.mask_loss_ratio"]:
        raise ValueError("The mask losses of the report do not give its mask loss ratio.")

    # The pasting check at the three mask thresholds, the gaps at mask mAP@0.95 the report writes
    check_difference(first=facts["m1.clamped_strict_at_default"], second=facts["m1.repository_strict_at_default"],
                     expected=facts["m1.strict_gap_at_default"], description="Strict gap of the clamp at 0.5")
    check_difference(first=facts["m1.clamped_strict_at_low"], second=facts["m1.repository_strict_at_low"],
                     expected=facts["m1.strict_gap_at_low"], description="Strict gap of the clamp at 0.4")
    check_difference(first=facts["m1.clamped_at_high"], second=facts["m1.repository_at_high"],
                     expected=facts["m1.gap_at_high"], description="Gap of the clamp at 0.6")
    pasting_gaps = [round(facts["m1.repository_at_low"] - facts["m1.clamped_at_low"], 4),
                    round(facts["m1.repository_at_default"] - facts["m1.clamped_at_default"], 4),
                    round(facts["m1.repository_at_high"] - facts["m1.clamped_at_high"], 4)]

    # The empty masks of the converged checkpoint, their share as the report rounds it
    if abs(facts["m2.empty_masks"] / facts["m2.detections"] - facts["m2.share"]) > 5e-6:
        raise ValueError("The empty masks of the report do not give its share of the detections.")

    # The ratios and sums of the speed findings
    if round(facts["p1.loop_seconds"] / facts["p1.batched_seconds"], 1) != facts["p1.loop_slowdown"]:
        raise ValueError("The timings of the per-box loop do not give the slowdown of the report.")
    if round(facts["p4.expanded_milliseconds"] / facts["p4.index_map_milliseconds"], 2) != facts["p4.slowdown"]:
        raise ValueError("The timings of the expanded masks do not give the slowdown of the report.")
    if facts["p2.target_synchronizations"] + facts["p2.rearrange_synchronizations"] + \
            facts["p2.level_synchronizations"] != facts["p2.total_synchronizations"]:
        raise ValueError("The synchronizations of the mask targets do not add up to the total of the report.")

    return {
        "l1.refuted_box_bars": [facts["l1.ins2_box_strict"], facts["l1.h5_box_strict"], facts["l1.h6_box_strict"],
                                facts["l1.ins3_box_strict"]],
        "l1.refuted_mask_bars": [facts["l1.ins2_mask"], facts["l1.h5_mask"], facts["l1.h6_mask"],
                                 facts["l1.ins3_mask"]],
        "l1.kept_box_bars": [facts["l1.ins1_box"], facts["l1.ins2_box"], facts["l1.h8_box"], facts["l1.h7_box"],
                             facts["l1.h9_box"]],
        "l1.kept_box_strict_bars": [facts["l1.ins1_box_strict"], facts["l1.ins2_box_strict"],
                                    facts["l1.h8_box_strict"], facts["l1.h7_box_strict"], facts["l1.h9_box_strict"]],
        "l1.kept_mask_bars": [facts["l1.ins1_mask"], facts["l1.ins2_mask"], facts["l1.h8_mask"], facts["l1.h7_mask"],
                              facts["l1.h9_mask"]],
        "l1.h9_box_strict_gain": round(facts["l1.h9_box_strict"] - facts["l1.ins2_box_strict"], 4),
        "l1.h9_box_strict_left": round(facts["l1.h9_box_strict"] - facts["l1.ins1_box_strict"], 4),
        "m1.pasting_gaps": [abs(gap) for gap in pasting_gaps],
        "m1.pasting_gap_labels": [f"{gap * 100:+.2f} points" for gap in pasting_gaps],
        "p1.loop_bars": [facts["p1.batched_seconds"], facts["p1.loop_seconds"]],
        "p4.augmentation_bars": [facts["p4.index_map_milliseconds"], facts["p4.expanded_milliseconds"]],
    }


def build_navigation_facts() -> Dict[str, Any]:
    """
    Produces the chapter counts, per-chapter finding totals, and positional indices for the on-screen navigation
    headers and agendas of the instance segmentation audit video so no storyboard carries hard-coded cardinal counts.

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
        "nav.smaller_parts": NAVIGATION_CHAPTER_4_SMALLER_PARTS,
    }

    # Add numbered position tokens so agendas and top screen markers interpolate clean integer indices
    for position_index in range(1, NAVIGATION_MAXIMUM_POSITION + 1):
        navigation_facts[f"nav.pos_{position_index}"] = position_index
    return navigation_facts


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the instance segmentation audit video from its report, measures the paste leak again with the
    real paste_instance_masks and draws the paste profiles of the pasting scenes; the video has no image figure, its
    charts being drawn by the diagram elements of the storyboards from these facts.

    Args:
        output_folder (Path): The figures folder of the series in the cache (facts.json is written there by the runner).
        experiments_folder (Path): The folder of the audit reports, documentation/task_audit.
        force (bool): Unused, nothing being cached.

    Returns:
        Dict[str, Any]: The facts of the series.

    Raises:
        ValueError: If the paste leak measured with the code of the repository is not the one of the report, or the
            chunk size of the trainer, the template batch size or its maximum detections no longer give the numbers
            of the evaluation and validation findings.
    """
    facts = build_series_facts(report_path=experiments_folder / REPORT_NAME, fact_patterns=FACT_PATTERNS,
                               derive_facts=derive_facts)
    repository_root = find_repository_root()
    configuration = yaml.safe_load(stream=(repository_root / CONFIGURATION_PATH).read_text(encoding="utf-8"))
    mask_resolution = configuration["MaskHead"]["mask_resolution"]
    maximum_detections = configuration["Detector"]["inference"]["maximum_detections"]

    # The paste leak of the report, measured again on the CPU with the code of the repository
    leak = measure_paste_leak(mask_resolution=mask_resolution, box_size=facts["b3.box_size"],
                              probe_probability=facts["b3.probe_probability"])
    if (leak["leaked_pixels"], leak["pixels_above_probe"], leak["peak"]) != \
            (facts["b3.leaked_pixels"], facts["b3.pixels_above_probe"], facts["b3.peak"]):
        raise ValueError(f"paste_instance_masks now leaks {leak} around a {facts['b3.box_size']} pixel box, the report "
                         f"says {facts['b3.leaked_pixels']}, {facts['b3.pixels_above_probe']} and {facts['b3.peak']}.")

    # The ground truth cut again by every chunk of the mask overlaps of a 1024 pixel image, and the validation boxes
    # of the template, a batch of padded detections
    chunk_size = read_python_constant(file_path=repository_root / TRAINER_PATH, constant_name="MASK_OVERLAP_CHUNK_SIZE")
    if math.ceil(maximum_detections / chunk_size) != facts["p1.recut_factor"]:
        raise ValueError(f"{maximum_detections} detections in chunks of {chunk_size} no longer give the "
                         f"{facts['p1.recut_factor']} cuts of the report.")
    if configuration["ExperimentConfiguration"]["batch_size"] * maximum_detections != facts["p5.boxes"]:
        raise ValueError("The batch size and the maximum detections of the template no longer give the validation "
                         "boxes of the report.")

    # Profiles of the pasting scenes: a solid mask and the mask probability of the border fall-off of the report, the
    # mask thresholds drawn as flat lines across the same offsets
    half_cell = round(facts["b3.box_size"] / mask_resolution / 2.0, 2)
    flat_offsets = [-PROFILE_HALF_WIDTH + 0.5, PROFILE_HALF_WIDTH - 0.5]
    facts.update({
        "b3.reproduced_leaked_pixels": leak["leaked_pixels"],
        "b3.inside_minimum": leak["inside_minimum"],
        "paste.mask_resolution": mask_resolution,
        "paste.half_cell_pixels": half_cell,
        "paste.solid_profile": build_paste_profile(mask_resolution=mask_resolution, box_size=facts["b3.box_size"],
                                                   mask_probability=1.0),
        "paste.weaker_profile": build_paste_profile(mask_resolution=mask_resolution, box_size=facts["b3.box_size"],
                                                    mask_probability=facts["m1.example_probability"]),
        "paste.low_threshold_line": [[offset, facts["m1.low_threshold"]] for offset in flat_offsets],
        "paste.default_threshold_line": [[offset, facts["m1.default_threshold"]] for offset in flat_offsets],
        "paste.high_threshold_line": [[offset, facts["m1.high_threshold"]] for offset in flat_offsets],
        "paste.x_ticks": [{"value": -half_cell, "label": "half a cell outside"}, {"value": 0.0, "label": "box edge"},
                          {"value": half_cell, "label": "half a cell inside"}],
        "paste.y_ticks": [{"value": facts["m1.edge_value"], "label": str(facts["m1.edge_value"])},
                          {"value": 1.0, "label": "1.0"}],
        "p6.empty_slots": round(maximum_detections * facts["p6.empty_share"]),
    })
    facts.update(build_navigation_facts())
    return facts
