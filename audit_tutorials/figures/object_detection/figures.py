"""
Facts of the object detection audit video (audit_tutorials/storyboards/05_object_detection), read from
documentation/task_audit/object_detection.md by the shared reader audit_reader.py: the scorecard of the report, the
severity and status of every finding, and every number the chapters quote (the crash of the proposal padding, the cost
of the export postprocessing at 601 classes, the head and loss ablations of the real TwoStageDetector, the missing
negatives, the evaluation threshold, the synchronizations, the wasted decoding and the anchor sampling), each read from
the section of its finding so that a changed report changes the video, or stops the build when a number is gone.
Started by audit_tutorials/figures/make_figures.py, which writes the facts to facts.json for the storyboards.
"""

import numpy

from pathlib import Path
from typing import Any, Dict

from audit_tutorials.figures.audit_reader import build_series_facts

# Report of the series, in the folder of the audit reports given as the experiments folder of the build
REPORT_NAME = "object_detection.md"

# Bytes of one float32 value, for the size of the criterion matrix of the exported DIoU-NMS
FLOAT32_BYTES = 4

# Bytes of one gibibyte, the unit of the memory numbers of the report
GIBIBYTE_BYTES = 2 ** 30

# Structural navigation counts of the single-video object detection audit series
NAVIGATION_CHAPTER_COUNT = 5
NAVIGATION_STORY_STEPS = 5
NAVIGATION_CHAPTER_2_PRIORITY = 5
NAVIGATION_CHAPTER_2_SMALLER = 5
NAVIGATION_CHAPTER_3_PRIORITY = 5
NAVIGATION_CHAPTER_3_SMALLER = 2
NAVIGATION_CHAPTER_4_METRICS_PRIORITY = 2
NAVIGATION_CHAPTER_4_METRICS_SMALLER = 2
NAVIGATION_CHAPTER_4_SPEED_PRIORITY = 5
NAVIGATION_CHAPTER_4_SPEED_SMALLER = 1
NAVIGATION_MAXIMUM_POSITION = 10

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'overview:<ID>',
# 'non_issues' or 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 measurements, the PyTorch version and the image size of the ablations,
    # from the introduction of the report
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.first_measurement_date": ("report", r"on NVIDIA GB10 \(`([0-9-]+)`–`[0-9-]+`", "text"),
    "audit.last_measurement_date": ("report", r"on NVIDIA GB10 \(`[0-9-]+`–`([0-9-]+)`", "text"),
    "audit.pytorch_version": ("report", r"`[0-9-]+`, PyTorch ([0-9.]+\+cu[0-9]+)\)", "text"),
    "audit.image_size": ("report", r"`([0-9]+)×[0-9]+` `TwoStageDetector` ablations", "integer"),

    # The proposal padding that gathers index -1 when an image keeps no proposal
    "b1.config_count": ("B1", r"default in all ([0-9]+) DET configs", "integer"),

    # The export postprocessing at the 601 classes of Open Images
    "b2.foreground_classes": ("B2", r"at `B = 1, C - 1 = ([0-9]+)`", "integer"),
    "b2.eager_low_milliseconds": ("B2", r"\*\*`([0-9.]+)–[0-9.]+ ms`\*\*", "number"),
    "b2.eager_high_milliseconds": ("B2", r"\*\*`[0-9.]+–([0-9.]+) ms`\*\*", "number"),
    "b2.eager_high_gibibytes": ("B2", r"\*\*`[0-9.]+–([0-9.]+) GiB`\*\*", "number"),
    "b2.distance_small_milliseconds": ("B2", r"takes \*\*`([0-9.]+) ms` / `[0-9.]+ GiB`\*\* at `P=", "number"),
    "b2.distance_small_gibibytes": ("B2", r"takes \*\*`[0-9.]+ ms` / `([0-9.]+) GiB`\*\* at `P=", "number"),
    "b2.small_proposals": ("B2", r"\*\* at `P=([0-9]+)` and \*\*", "integer"),
    "b2.distance_large_milliseconds": ("B2", r"\*\*`([0-9.]+) ms` \(`[0-9]+×` slower\) / `[0-9.]+ GiB` peak", "number"),
    "b2.distance_large_slowdown": ("B2", r"\(`([0-9]+)×` slower\) / `[0-9.]+ GiB` peak", "integer"),
    "b2.distance_large_gibibytes": ("B2", r"slower\) / `([0-9.]+) GiB` peak VRAM", "number"),
    "b2.large_proposals": ("B2", r"for `B = 1`\*\* at `P=([0-9]+)`", "integer"),
    "b2.iou_small_milliseconds": ("B2", r"Export takes \*\*`([0-9 .]+) ms` \(`[0-9 ]+×` slower\) / `[0-9.]+ GiB`\*\*",
                                  "number"),
    "b2.iou_small_slowdown": ("B2", r"\(`([0-9 ]+)×` slower\) / `[0-9.]+ GiB`\*\*", "integer"),
    "b2.iou_small_gibibytes": ("B2", r"slower\) / `([0-9.]+) GiB`\*\* at `P=", "number"),
    "b2.crash_boxes": ("B2", r"\(`([0-9 ]+)` flattened boxes", "integer"),
    "b2.graph_nodes": ("B2", r"into ~([0-9 ]+)\+ ONNX/TorchScript nodes", "integer"),
    "b2.precision_class": ("B2", r"at class ([0-9]+) \(`offset", "integer"),
    "b2.precision_offset": ("B2", r"\(`offset = ([0-9 .]+)`\)", "number"),
    "b2.precision_step": ("B2", r"float32 ULP is `([0-9.]+) px`", "number"),
    "b2.top_k_low": ("B2", r"top `M = ([0-9]+)`–`[0-9]+`", "integer"),
    "b2.top_k_high": ("B2", r"top `M = [0-9]+`–`([0-9]+)`", "integer"),

    # The empty-proposal BatchNorm check, refuted on PyTorch 2.14, and its single-RoI caveat
    "b3.empty_shape": ("B3", r"passing `(\(0, [0-9]+, [0-9]+, [0-9]+\))` into standalone", "text"),
    "b3.single_roi_momentum": ("B3", r"running statistics \(`momentum = ([0-9.]+)`\)", "number"),

    # The DIoU-NMS epsilon in pixels in the eager path and in fractions of the image in the export
    "b5.epsilon": ("B5", r"`ENCLOSING_DIAGONAL_EPSILON = ([0-9e.-]+)`", "number"),
    "b5.image_size": ("B5", r"pixel coordinates \(`\[0, ([0-9]+)\]`", "integer"),
    "b5.epsilon_ratio": ("B5", r"— `([0-9 ]+)×` larger", "integer"),
    "b5.export_epsilon": ("B5", r"making `eps = ([0-9.]+) px\^2`", "number"),

    # The head ablation: per-level or shared heads, narrow or wide layers, its setup and its four runs
    "l1.class_count": ("L1", r"`TwoStageDetector`, ([0-9]+)-class `synthetic_shapes`", "integer"),
    "l1.steps": ("L1", r"`synthetic_shapes`, ([0-9 ]+) cosine steps", "integer"),
    "l1.batch_size": ("L1", r"cosine steps, `B=([0-9]+)`, identical seed", "integer"),
    "l1.seed": ("L1", r"identical seed ([0-9]+) & batch order", "integer"),
    "l1.narrow_layers": ("L1", r"`DET1` \(`per_level (\[[0-9, ]+\])`", "text"),
    "l1.wide_layers": ("L1", r"`H2` \(`per_level (\[[0-9, ]+\])`", "text"),
    "l1.default_parameters": ("L1", r"`DET1` \(`per_level \[[0-9, ]+\]`, `([0-9 ]+)` params", "integer"),
    "l1.default_map50": ("L1", r"repo default\): LIVE `([0-9.]+) %` @0\.5", "percent"),
    "l1.default_map": ("L1", r"repo default\): LIVE `[0-9.]+ %` @0\.5 / `[0-9.]+ %` @0\.75 / `([0-9.]+) %` @\[", "percent"),
    "l1.shared_narrow_parameters": ("L1", r"`H1` \(`shared \[[0-9, ]+\]`, \*\*`([0-9 ]+)` params", "integer"),
    "l1.shared_narrow_map50": ("L1", r"sharing alone\): LIVE \*\*`([0-9.]+) %` @0\.5", "percent"),
    "l1.shared_narrow_map": ("L1", r"sharing alone\): LIVE [^\n]*?`([0-9.]+) %` @\[0\.5:0\.95\]", "percent"),
    "l1.wide_parameters": ("L1", r"`H2` \(`per_level \[[0-9, ]+\]`, `([0-9 ]+)` params", "integer"),
    "l1.wide_map50": ("L1", r"widening alone\): LIVE \*\*`([0-9.]+) %` @0\.5", "percent"),
    "l1.wide_map": ("L1", r"widening alone\): LIVE [^\n]*?`([0-9.]+) %` @\[0\.5:0\.95\]", "percent"),
    "l1.shared_wide_parameters": ("L1", r"`DET2` \(`shared \[[0-9, ]+\]`, `([0-9 ]+)` params", "integer"),
    "l1.shared_wide_map50": ("L1", r"BOTH\):\*\* LIVE \*\*`([0-9.]+) %` @0\.5", "percent"),
    "l1.shared_wide_map": ("L1", r"BOTH\):\*\* LIVE [^\n]*?`([0-9.]+) %` @\[0\.5:0\.95\]", "percent"),
    "l1.gain50": ("L1", r"`(\+[0-9.]+)` points @0\.5 / `\+[0-9.]+` points @\[0\.5:0\.95\]\*\* for", "points"),
    "l1.gain": ("L1", r"`\+[0-9.]+` points @0\.5 / `(\+[0-9.]+)` points @\[0\.5:0\.95\]\*\* for", "points"),
    "l1.parameter_change": ("L1", r"\*\* for `\+([0-9.]+) %` params", "percent"),
    "l1.classes_with_background": ("L1", r"squeeze \*\*([0-9 ]+) classes and", "integer"),
    "l1.regression_outputs": ("L1", r"classes and ([0-9 ]+) box regression outputs", "integer"),
    "l1.finest_share": ("L1", r"~`([0-9.]+) %` of proposals come from the finest level", "percent"),
    "l1.coarse_proposals_low": ("L1", r"average only ~([0-9]+)–[0-9]+ proposals per image", "integer"),
    "l1.coarse_proposals_high": ("L1", r"average only ~[0-9]+–([0-9]+) proposals per image", "integer"),

    # Negatives of the region proposal network under a background minimum
    "l2.report_threshold": ("L2", r"background_iou_threshold\.min: ([0-9.]+)` starves", "number"),
    "l2.fixed_minimum": ("L2", r"Test `background_iou_threshold\.min: ([0-9.]+)`", "number"),
    "l2.finest_anchor_low": ("L2", r"Level 3 anchors \(`([0-9]+)–[0-9]+ px`", "integer"),
    "l2.finest_anchor_high": ("L2", r"Level 3 anchors \(`[0-9]+–([0-9]+) px`", "integer"),
    "l2.finest_maximum_area": ("L2", r"max area `([0-9]+) px\^2`", "integer"),
    "l2.finest_overlap": ("L2", r"have `IoU <= ([0-9.]+) < [0-9.]+`", "number"),
    "l2.large_object_side": ("L2", r"inside any `>= ([0-9]+)×[0-9]+` object", "integer"),
    "l2.coarsest_anchor_low": ("L2", r"Level 7 anchors \(`([0-9]+)–[0-9]+ px`", "integer"),
    "l2.coarsest_anchor_high": ("L2", r"Level 7 anchors \(`[0-9]+–([0-9]+) px`", "integer"),
    "l2.coarsest_minimum_area": ("L2", r"min area `([0-9 ]+) px\^2`", "integer"),
    "l2.small_object_side": ("L2", r"against all objects smaller than `([0-9]+)×[0-9]+`", "integer"),
    "l2.repository_rate": ("L2", r"\(`([0-9.]+) %` vs `[0-9.]+ %` pure-background FP rate\)", "percent"),
    "l2.fixed_rate": ("L2", r"\(`[0-9.]+ %` vs `([0-9.]+) %` pure-background FP rate\)", "percent"),

    # Pooling level of the refined proposals
    "l3.canonical_size": ("L3", r"sqrt\{wh\} / ([0-9]+)\)", "integer"),
    "l3.coarse_stride": ("L3", r"from stride-([0-9]+) maps", "integer"),

    # Initialization, warm-up and learning rates
    "l4.default_deviation": ("L4", r"default PyTorch init \(`std ~([0-9.]+)`", "number"),
    "l4.deviation_ratio": ("L4", r"`std ~[0-9.]+`, ([0-9]+)× larger", "integer"),
    "l4.second_stage_deviation": ("L4", r"`Normal\(0, ([0-9.]+)\)` for Stage-2", "number"),
    "l4.proposal_deviation": ("L4", r"for Stage-2 and `([0-9.]+)` for RPN", "number"),
    "l4.background_probability": ("L4", r"`P\(bg\) = 1/[0-9]+ = ([0-9.]+) %`", "percent"),
    "l4.initial_loss": ("L4", r"initial CE `~([0-9.]+)`", "number"),
    "l4.warmup_low": ("L4", r"linear warmup \(`([0-9 ]+)–[0-9 ]+` steps\)", "integer"),
    "l4.warmup_high": ("L4", r"linear warmup \(`[0-9 ]+–([0-9 ]+)` steps\)", "integer"),
    "l4.multiplier_fix": ("L4", r"`learning_rate_multiplier: ([0-9.]+)` for pretrained", "number"),

    # The box loss: the quadratic basin, the isolated probe and the ablation of the full detector
    "l5.basin_overlap": ("L5", r"once a box reaches `IoU ≈ ([0-9.]+)`", "number"),
    "l5.basin_loss": ("L5", r"\(`loss ≈ ([0-9.]+)`", "number"),
    "l5.basin_ratio": ("L5", r"~([0-9]+)× smaller than classification loss", "integer"),
    "l5.probe_overlap": ("L5", r"boxes reaching `IoU >= ([0-9.]+)`", "number"),
    "l5.probe_early_step": ("L5", r"stalled at `[0-9.]+ %` \(step ([0-9]+)\)", "integer"),
    "l5.probe_late_step": ("L5", r"/ `[0-9.]+ %` \(step ([0-9]+)\) boxes reaching", "integer"),
    "l5.unit_early": ("L5", r"stalled at `([0-9.]+) %` \(step", "percent"),
    "l5.unit_late": ("L5", r"/ `([0-9.]+) %` \(step [0-9]+\) boxes reaching", "percent"),
    "l5.scaled_early": ("L5", r"vs `([0-9.]+) %` / `[0-9.]+ %` for `\(10, 10, 5, 5\)`", "percent"),
    "l5.scaled_late": ("L5", r"vs `[0-9.]+ %` / `([0-9.]+) %` for `\(10, 10, 5, 5\)`", "percent"),
    "l5.converged_map75": ("L5", r"which hit `([0-9.]+) %` @0\.75", "percent"),
    "l5.converged_map95": ("L5", r"yet only `([0-9.]+) %` @0\.95", "percent"),
    "l5.naive_map50": ("L5", r"DROPPED to `([0-9.]+) %` @0\.5", "percent"),
    "l5.naive_map": ("L5", r"DROPPED to [^\n]*?`([0-9.]+) %` @\[0\.5:0\.95\]", "percent"),
    "l5.naive_drop": ("L5", r"\(`(-[0-9.]+)` points vs `DET2`!\)", "points"),
    "l5.naive_regression_loss": ("L5", r"doubled `det_reg` \(`([0-9.]+)` vs", "number"),
    "l5.repository_regression_loss": ("L5", r"doubled `det_reg` \(`[0-9.]+` vs `([0-9.]+)`\)", "number"),
    "l5.total_samples": ("L5", r"not `N_total = ([0-9]+)` like Detectron2", "integer"),
    "l5.naive_beta": ("L5", r"`DET3` \(naive pure L1 `beta = ([0-9.]+), reg_w", "number"),
    "l5.naive_weight": ("L5", r"`DET3` \(naive pure L1 `beta = [0-9.]+, reg_w = ([0-9.]+)`", "number"),
    "l5.repository_beta": ("L5", r"`DET2` \(repo `beta = ([0-9/]+), reg_w", "text"),
    "l5.repository_weight": ("L5", r"`DET2` \(repo `beta = [0-9/]+, reg_w = ([0-9.]+)`", "number"),
    "l5.scaled_offset_weights": ("L5", r"for `(\(10, 10, 5, 5\))`", "text"),
    "l5.repository_map50": ("L5", r"`DET2` \(repo `beta = 1/9, reg_w = 1\.0`\): `([0-9.]+) %` @0\.5", "percent"),
    "l5.repository_map": ("L5", r"`DET2` \(repo `beta = 1/9, reg_w = 1\.0`\): [^\n]*?`([0-9.]+) %` @\[", "percent"),
    "l5.intermediate_beta": ("L5", r"`H3` \(`beta = ([0-9.]+), reg_w", "number"),
    "l5.intermediate_weight": ("L5", r"`H3` \(`beta = [0-9.]+, reg_w = ([0-9.]+)`", "number"),
    "l5.intermediate_map50": ("L5", r"`H3` \(`beta = [0-9.]+, reg_w = [0-9.]+`\):\*\* \*\*`([0-9.]+) %` @0\.5", "percent"),
    "l5.intermediate_map": ("L5", r"`H3` \([^\n]*?`([0-9.]+) %` @\[0\.5:0\.95\]", "percent"),
    "l5.scaled_beta": ("L5", r"`H4` \(`beta = ([0-9.]+), reg_w", "number"),
    "l5.scaled_weight": ("L5", r"`H4` \(`beta = [0-9.]+, reg_w = ([0-9.]+)`", "number"),
    "l5.scaled_map50": ("L5", r"`H4` \([^\n]*?:\*\* \*\*`([0-9.]+) %` @0\.5", "percent"),
    "l5.scaled_map": ("L5", r"`H4` \([^\n]*?`([0-9.]+) %` @\[0\.5:0\.95\]", "percent"),
    "l5.scaled_gain50": ("L5", r"`H4` \([^\n]*?@0\.5 \(`(\+[0-9.]+)` points!\)", "points"),
    "l5.scaled_gain": ("L5", r"`H4` \([^\n]*?@\[0\.5:0\.95\] \(`(\+[0-9.]+)` points LIVE", "points"),

    # Medium-severity learning hindrances: FeatureNeck variance and shipped defaults
    "l6.variance_final": ("L6", r"grow variance `1 -> ([0-9]+)` from Level", "integer"),
    "l6.ema_gain": ("L6", r"despite its (\+[0-9.]+)-point benchmark gain", "points"),
    "l6.blackout_size": ("L6", r"random_black_out` \(([0-9]+)×[0-9]+ black squares", "integer"),
    "l6.rotation_degrees": ("L6", r"random_rotation` \(±([0-9]+)° inflates", "integer"),
    "l6.rotation_inflation": ("L6", r"GT boxes by ~([0-9]+) %\)", "percent"),

    # The evaluation score threshold and detections per image on the converged shapes run
    "m1.checkpoint": ("M1", r"Measured on converged `(Iteration_[0-9]+)`", "text"),
    "m1.class_count": ("overview:M1", r"on ([0-9]+)-class shapes", "integer"),
    "m1.test_images": ("M1", r"\(`([0-9 ]+)` non-hierarchical `synthetic_shapes` test images\)", "integer"),
    "m1.repository_threshold": ("M1", r"`repo \(thr=([0-9.]+), max=[0-9]+\)`", "number"),
    "m1.repository_maximum": ("M1", r"`repo \(thr=[0-9.]+, max=([0-9]+)\)`", "integer"),
    "m1.low_threshold": ("M1", r"vs `thr=([0-9.]+), max=[0-9]+` at", "number"),
    "m1.wide_maximum": ("M1", r"; `max=([0-9]+)` `[0-9.]+ %`", "integer"),
    "m1.repository_map50": ("M1", r"scored `([0-9.]+) %` @0\.5", "percent"),
    "m1.repository_map": ("M1", r"scored [^\n]*?`([0-9.]+) %` @\[0\.5:0\.95\] \(`[0-9 ]+` dets\) vs", "percent"),
    "m1.repository_detections": ("M1", r"@\[0\.5:0\.95\] \(`([0-9 ]+)` dets\) vs", "integer"),
    "m1.low_map50": ("M1", r"max=[0-9]+` at `([0-9.]+) %` @0\.5", "percent"),
    "m1.low_map": ("M1", r"/ `([0-9.]+) %` @\[0\.5:0\.95\] \(`\+[0-9.]+` points, `", "percent"),
    "m1.low_detections": ("M1", r"points, `([0-9 ]+)` dets;", "integer"),
    "m1.wide_map": ("M1", r"; `max=[0-9]+` `([0-9.]+) %`", "percent"),
    "m1.wide_detections": ("M1", r"; `max=[0-9]+` `[0-9.]+ %`, `([0-9 ]+)` dets", "integer"),
    "m1.gain50": ("M1", r"@0\.5 \(`(\+[0-9.]+)` points\) / `[0-9.]+ %` @\[0\.5:0\.95\]", "points"),
    "m1.gain": ("M1", r"@\[0\.5:0\.95\] \(`(\+[0-9.]+)` points, `", "points"),

    # Letterbox padding area shift in network-resolution size binning
    "m4.side_share_shift": ("M4", r"downward by ~`([0-9.]+) %` in `side_share`", "percent"),

    # Synchronizations of every training step under the profiler
    "p1.synchronizations": ("P1", r"`([0-9.]+)` `cudaStreamSynchronize` /", "integer"),
    "p1.nonzero_calls": ("P1", r"`([0-9.]+)` `aten::nonzero` /", "integer"),
    "p1.item_calls": ("P1", r"`([0-9.]+)` `aten::item` per step", "integer"),
    "p1.wait_milliseconds": ("P1", r"per step = `([0-9.]+) ms` out of", "number"),
    "p1.step_milliseconds": ("P1", r"out of `([0-9.]+) ms`", "number"),
    "p1.wait_share": ("P1", r"`([0-9.]+) %` of step time\)", "percent"),
    "p1.masked_tensors": ("P1", r"masks ([0-9]+) tensors with `sampled_mask`", "integer"),

    # Decoding during training and postprocessing during the validation loss
    "p2.decode_milliseconds": ("P2", r"\(`\+([0-9.]+) ms / [0-9.]+ GiB` wasted training decode", "number"),
    "p2.decode_gibibytes": ("P2", r"`\+[0-9.]+ ms / ([0-9.]+) GiB` wasted training decode", "number"),
    "p2.decode_batch": ("P2", r"wasted training decode at `B=([0-9]+), P=", "integer"),
    "p2.decode_proposals": ("P2", r"wasted training decode at `B=[0-9]+, P=([0-9]+), C=", "integer"),
    "p2.decode_classes": ("P2", r"wasted training decode at `B=[0-9]+, P=[0-9]+, C=([0-9]+)`", "integer"),
    "p2.validation_milliseconds": ("P2", r"`\+([0-9.]+) ms` wasted val NMS", "number"),
    "p2.validation_batch": ("P2", r"wasted val NMS at `B=([0-9]+), ", "integer"),
    "p2.validation_image_size": ("P2", r"wasted val NMS at `B=[0-9]+, ([0-9]+) px", "integer"),
    "p2.validation_classes": ("P2", r"px, ([0-9]+) cls`", "integer"),
    "p2.decoded_boxes": ("P2", r"\(`([0-9 ]+)` boxes, ~[0-9]+ MB per step", "integer"),
    "p2.decoded_batch": ("P2", r"MB per step at `B=([0-9]+), C=", "integer"),

    # The ground truth level scan, already compiled, and its closed-form nearest-grid alternative
    "p3.milliseconds": ("P3", r"anchors to `([0-9.]+) ms/step`", "number"),
    "p3.gibibytes": ("P3", r"ms/step` and `([0-9.]+) GiB` after warmup", "number"),
    "p3.batch": ("P3", r"reduces `B=([0-9]+), [0-9 ]+` anchors", "integer"),
    "p3.anchors": ("P3", r"reduces `B=[0-9]+, ([0-9 ]+)` anchors", "integer"),
    "p3.nearest_comparisons": ("P3", r"nearest grid cell \(`([0-9]+)` comparisons", "integer"),
    "p3.reduction_low": ("P3", r"— a `([0-9 ]+)×`–`[0-9 ]+×` reduction\)", "integer"),
    "p3.reduction_high": ("P3", r"— a `[0-9 ]+×`–`([0-9 ]+)×` reduction\)", "integer"),

    # The sort of every anchor to sample the training anchors
    "p4.current_milliseconds": ("P4", r"\(`([0-9.]+) ms / [0-9.]+ GiB` current", "number"),
    "p4.current_gibibytes": ("P4", r"\(`[0-9.]+ ms / ([0-9.]+) GiB` current", "number"),
    "p4.random_milliseconds": ("P4", r"vs `([0-9.]+) ms / [0-9.]+ GiB` random draw", "number"),
    "p4.random_gibibytes": ("P4", r"vs `[0-9.]+ ms / ([0-9.]+) GiB` random draw", "number"),
    "p4.speedup": ("P4", r"random draw — `([0-9.]+)×` faster", "number"),
    "p4.saved_milliseconds": ("P4", r"saving `([0-9.]+) ms/step`", "number"),
    "p4.batch": ("overview:P4", r"\(`B=([0-9]+) × 330k`\)", "integer"),
    "p4.anchors": ("P4", r"`B × ([0-9 ]+) = [0-9.]+M` elements", "integer"),
    "p4.samples": ("P4", r"to select ([0-9]+) anchors per image", "integer"),

    # Evaluation and export bottlenecks
    "p5.synchronizations_low": ("P5", r"\(`([0-9]+)–[0-9]+` syncs/batch\)", "integer"),
    "p5.synchronizations_high": ("P5", r"\(`[0-9]+–([0-9]+)` syncs/batch\)", "integer"),
    "p5.buckets": ("P5", r"loops over `([0-9 ]+)` `\(threshold, size, class\)` buckets", "integer"),
    "p5.head_waste": ("P5", r"\(`([0-9]+)×` wasted Stage-2 compute\)", "integer"),

    # Smaller speed item: unfused Large backbone and Python box preprocessing across Open Images
    "p6.fused_kernels": ("P6", r"fuses ([0-9]+)\+ SE/BN/ReLU/Add kernels", "integer"),
    "p6.large_layers": ("P6", r"on the ([0-9]+)-layer Large detector", "integer"),
    "p6.open_images_millions": ("P6", r"across ([0-9.]+)M Open Images training images", "number"),
    "p6.open_images_boxes_millions": ("P6", r"\(~([0-9]+)M boxes\)", "integer"),
    "p6.vectorize_speedup_low": ("P6", r"by ~([0-9]+)–[0-9]+×", "integer"),
    "p6.vectorize_speedup_high": ("P6", r"by ~[0-9]+–([0-9]+)×", "integer"),

    # The verified non-issues, read so that the chapter of what already works stops building if one is withdrawn
    "non_issues.chunking": ("non_issues", r"- `(batch_assign_targets_to_anchors)` chunking", "text"),
    "non_issues.onnx_axes": ("non_issues", r"- `(translate_stacked_group_suppression)` ONNX", "text"),
    "non_issues.rotation": ("non_issues", r"- `DataAugmenter\.(random_90_rotation)`", "text"),
    "non_issues.zoom_out": ("non_issues", r"and `(random_zoom_out)` \(", "text"),
}


def check_close(name: str, computed: float, reported: float, tolerance: float) -> None:
    """
    Stops the build when a number recomputed by derive_facts from other numbers of the report disagrees with the number
    the report writes, so that the video never quotes two numbers that contradict each other.

    Args:
        name (str): The fact checked, named in the error.
        computed (float): The value recomputed from other facts.
        reported (float): The value written in the report.
        tolerance (float): The largest absolute difference accepted, for the rounding of the report.

    Raises:
        ValueError: If the values differ by more than the tolerance.
    """
    if abs(computed - reported) > tolerance:
        raise ValueError(f"{name}: recomputed {computed}, the report writes {reported}.")


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts and worked examples from the numbers read: the bars of the head and loss ablations,
    of the export postprocessing times, of the evaluation detections, of the synchronizations and of the anchor
    sampling, the size of the criterion matrix of the exported DIoU-NMS, and the overlaps of the missing negatives,
    each checked against the numbers of the report it is computed from.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If a recomputed gain, ratio, overlap or count disagrees with the report.
    """
    # The head ablation: the gains of both changes together, and its run shared with the loss ablation
    check_close(name="l1.gain50", computed=facts["l1.shared_wide_map50"] - facts["l1.default_map50"],
                reported=facts["l1.gain50"], tolerance=1e-4)
    check_close(name="l1.gain", computed=facts["l1.shared_wide_map"] - facts["l1.default_map"],
                reported=facts["l1.gain"], tolerance=1e-4)
    check_close(name="l1.parameter_change",
                computed=facts["l1.shared_wide_parameters"] / facts["l1.default_parameters"] - 1.0,
                reported=facts["l1.parameter_change"], tolerance=5e-4)
    check_close(name="l1.regression_outputs", computed=facts["l1.classes_with_background"] * 4,
                reported=facts["l1.regression_outputs"], tolerance=0)
    check_close(name="l5.repository_map", computed=facts["l5.repository_map"], reported=facts["l1.shared_wide_map"],
                tolerance=0)
    check_close(name="l5.repository_map50", computed=facts["l5.repository_map50"],
                reported=facts["l1.shared_wide_map50"], tolerance=0)

    # The loss ablation: the drop of pure L1 alone and the gains of the scaled weight
    check_close(name="l5.naive_drop", computed=facts["l5.naive_map"] - facts["l5.repository_map"],
                reported=facts["l5.naive_drop"], tolerance=1e-4)
    check_close(name="l5.scaled_gain50", computed=facts["l5.scaled_map50"] - facts["l5.repository_map50"],
                reported=facts["l5.scaled_gain50"], tolerance=1e-4)
    check_close(name="l5.scaled_gain", computed=facts["l5.scaled_map"] - facts["l5.repository_map"],
                reported=facts["l5.scaled_gain"], tolerance=1e-4)

    # The missing negatives: a finest anchor inside a large object, and a small object under a coarsest anchor
    check_close(name="l2.finest_overlap",
                computed=facts["l2.finest_maximum_area"] / facts["l2.large_object_side"] ** 2,
                reported=facts["l2.finest_overlap"], tolerance=1e-6)
    check_close(name="l2.finest_maximum_area", computed=facts["l2.finest_anchor_high"] ** 2,
                reported=facts["l2.finest_maximum_area"], tolerance=0)
    check_close(name="l2.coarsest_minimum_area", computed=facts["l2.coarsest_anchor_low"] ** 2,
                reported=facts["l2.coarsest_minimum_area"], tolerance=0)
    small_object_overlap = facts["l2.small_object_side"] ** 2 / facts["l2.coarsest_minimum_area"]
    if small_object_overlap >= facts["l2.report_threshold"] or facts["l2.finest_overlap"] >= facts["l2.report_threshold"]:
        raise ValueError("The overlaps of the missing negatives of the report reach its background minimum.")

    # The export postprocessing: the flattened boxes of the greedy export, the criterion matrix of the DIoU export,
    # and the offset of the last classes whose float32 step the report quotes
    check_close(name="b2.crash_boxes", computed=facts["b2.foreground_classes"] * facts["b2.large_proposals"],
                reported=facts["b2.crash_boxes"], tolerance=0)
    matrix_entries = facts["b2.foreground_classes"] * facts["b2.large_proposals"] ** 2
    check_close(name="b2.precision_offset",
                computed=facts["b2.precision_class"] * (facts["b5.image_size"] + 1),
                reported=facts["b2.precision_offset"], tolerance=0)
    check_close(name="b2.precision_step",
                computed=float(numpy.spacing(numpy.float32(facts["b2.precision_offset"]))),
                reported=facts["b2.precision_step"], tolerance=0)

    # The DIoU epsilon: the ratio of the squared input size and the epsilon it gives in square pixels
    check_close(name="b5.epsilon_ratio", computed=facts["b5.image_size"] ** 2, reported=facts["b5.epsilon_ratio"],
                tolerance=0)
    check_close(name="b5.export_epsilon", computed=facts["b5.epsilon"] * facts["b5.epsilon_ratio"],
                reported=facts["b5.export_epsilon"], tolerance=5e-5)

    # The evaluation threshold: the gains of the lower threshold
    check_close(name="m1.gain50", computed=facts["m1.low_map50"] - facts["m1.repository_map50"],
                reported=facts["m1.gain50"], tolerance=1e-4)
    check_close(name="m1.gain", computed=facts["m1.low_map"] - facts["m1.repository_map"], reported=facts["m1.gain"],
                tolerance=1e-4)

    # The synchronizations: their share of the step
    check_close(name="p1.wait_share", computed=facts["p1.wait_milliseconds"] / facts["p1.step_milliseconds"],
                reported=facts["p1.wait_share"], tolerance=5e-4)

    # The decoded boxes of a training step: every sampled proposal of every image, for every class
    check_close(name="p2.decoded_boxes",
                computed=facts["p2.decoded_batch"] * facts["l5.total_samples"] * facts["p2.decode_classes"],
                reported=facts["p2.decoded_boxes"], tolerance=0)

    # The anchor sampling: the time saved and the speedup, the latter from unrounded times in the report
    check_close(name="p4.saved_milliseconds",
                computed=facts["p4.current_milliseconds"] - facts["p4.random_milliseconds"],
                reported=facts["p4.saved_milliseconds"], tolerance=1e-6)
    check_close(name="p4.speedup", computed=facts["p4.current_milliseconds"] / facts["p4.random_milliseconds"],
                reported=facts["p4.speedup"], tolerance=0.02 * facts["p4.speedup"])

    return {
        "l1.map50_bars": [facts["l1.default_map50"], facts["l1.shared_narrow_map50"], facts["l1.wide_map50"],
                          facts["l1.shared_wide_map50"]],
        "l1.map_bars": [facts["l1.default_map"], facts["l1.shared_narrow_map"], facts["l1.wide_map"],
                        facts["l1.shared_wide_map"]],
        "l2.small_object_overlap": round(small_object_overlap, 4),
        "l5.map50_bars": [facts["l5.naive_map50"], facts["l5.repository_map50"], facts["l5.intermediate_map50"],
                          facts["l5.scaled_map50"]],
        "l5.map_bars": [facts["l5.naive_map"], facts["l5.repository_map"], facts["l5.intermediate_map"],
                        facts["l5.scaled_map"]],
        "l5.probe_bars": [facts["l5.unit_early"], facts["l5.unit_late"], facts["l5.scaled_early"],
                          facts["l5.scaled_late"]],
        "b2.matrix_entries": matrix_entries,
        "b2.matrix_gibibytes": round(matrix_entries * FLOAT32_BYTES / GIBIBYTE_BYTES, 2),
        "b2.time_bars": [facts["b2.eager_high_milliseconds"], facts["b2.distance_small_milliseconds"],
                         facts["b2.distance_large_milliseconds"], facts["b2.iou_small_milliseconds"], 0.0],
        "m1.detection_bars": [facts["m1.repository_detections"], facts["m1.low_detections"],
                              facts["m1.wide_detections"]],
        "p1.time_bars": [facts["p1.step_milliseconds"], facts["p1.wait_milliseconds"]],
        "p4.time_bars": [facts["p4.current_milliseconds"], facts["p4.random_milliseconds"]],
        "p4.memory_bars": [facts["p4.current_gibibytes"], facts["p4.random_gibibytes"]],
        "p4.sorted_elements": facts["p4.batch"] * facts["p4.anchors"],
    }


def build_navigation_facts() -> Dict[str, Any]:
    """
    Produces the chapter counts, per-chapter finding totals, and positional indices for the on-screen navigation
    headers and agendas of the object detection audit video so no storyboard carries hard-coded cardinal counts.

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
        "nav.ch4_speed_priority": NAVIGATION_CHAPTER_4_SPEED_PRIORITY,
        "nav.ch4_speed_smaller": NAVIGATION_CHAPTER_4_SPEED_SMALLER,
        "nav.ch4_speed_total": NAVIGATION_CHAPTER_4_SPEED_PRIORITY + NAVIGATION_CHAPTER_4_SPEED_SMALLER,
        "nav.ch4_total": (NAVIGATION_CHAPTER_4_METRICS_PRIORITY + NAVIGATION_CHAPTER_4_METRICS_SMALLER
                          + NAVIGATION_CHAPTER_4_SPEED_PRIORITY + NAVIGATION_CHAPTER_4_SPEED_SMALLER),
    }

    # Add numbered position tokens so agendas and top screen markers interpolate clean integer indices
    for position_index in range(1, NAVIGATION_MAXIMUM_POSITION + 1):
        navigation_facts[f"nav.pos_{position_index}"] = position_index
    return navigation_facts


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the object detection audit video from its report and appends the chapter navigation counters;
    the video has no image figure, its charts being drawn by the diagram elements of the storyboards from these facts.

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
