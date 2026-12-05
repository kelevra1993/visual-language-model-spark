"""
Facts of the sequence comparison audit video (audit_tutorials/storyboards/09_sequence_comparison), read from
documentation/task_audit/sequence_comparison.md by the shared reader audit_reader.py: the scorecard of the report, the
severity and status of every finding, and every number the chapters quote (the benchmark under-report, the size of the
cross attention, the pooling ablations, the synchronizations and the memory of the padded batches), each read from the
section of its finding so that a changed report changes the video, or stops the build when a number is gone. Started
by audit_tutorials/figures/make_figures.py, which writes the facts to facts.json for the storyboards.
"""

from pathlib import Path
from typing import Any, Dict, List

from audit_tutorials.figures.audit_reader import build_series_facts, extract_fact, read_report

# Report of the series, in the folder of the audit reports given as the experiments folder of the build
REPORT_NAME = "sequence_comparison.md"

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'non_issues' or
# 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 measurements, from the introduction of the report
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.first_measurement_date": ("report", r"on NVIDIA GB10 \(`([0-9-]+)`–`[0-9-]+`\)", "text"),
    "audit.last_measurement_date": ("report", r"on NVIDIA GB10 \(`[0-9-]+`–`([0-9-]+)`\)", "text"),

    # The speed benchmark divides padded exports by real frames
    "b2.example_underreport": ("B2", r"\(e\.g\. `([0-9.]+)×` on one", "number"),
    "b2.example_long_frames": ("B2", r"on one ([0-9]+)-frame pair among", "integer"),
    "b2.example_short_frames": ("B2", r"among ([0-9]+)-frame pairs", "integer"),

    # The flattened maps under the cross attention
    "b3.image_size": ("B3", r"template backbone \(`([0-9]+) px`", "integer"),
    "b3.block_count": ("B3", r"`[0-9]+ px`, ([0-9]+) blocks →", "integer"),
    "b3.map_size": ("B3", r"blocks → `([0-9]+)×[0-9]+×[0-9]+`", "integer"),
    "b3.map_channels": ("B3", r"blocks → `[0-9]+×[0-9]+×([0-9]+)`", "integer"),
    "b3.frame_features": ("B3", r"`frame_features = ([0-9  ]+)`\)", "integer"),
    "b3.attention_parameters": ("B3", r"allocates \*\*([0-9  ]+) parameters\*\*", "integer"),
    "b3.weights_gibibytes": ("B3", r"\(~([0-9.]+) GiB FP32 weights", "number"),
    "b3.adam_gibibytes": ("B3", r"~([0-9.]+) GiB with Adam states", "number"),
    "b3.backbone_thousand_parameters": ("B3", r"on top of a ~([0-9]+)K-parameter backbone", "integer"),

    # Pooling before the fusion: the two regimes of the GB10 ablation
    "l1.average_parameters": ("L1", r"`repo lateAvgPool`, `([0-9  ]+)` params", "integer"),
    "l1.spatial_parameters": ("L1", r"AvgPool\(4×4\)`, `([0-9  ]+)` params", "integer"),
    "l1.bottleneck_input_channels": ("L1", r"`1×1 Conv\(([0-9]+)->[0-9]+\)", "integer"),
    "l1.bottleneck_channels": ("L1", r"`1×1 Conv\([0-9]+->([0-9]+)\)", "integer"),
    "l1.pool_size": ("L1", r"\+AvgPool\(([0-9]+)×[0-9]+\)`", "integer"),
    "l1.counting_image_size": ("L1", r"`synthetic_object_loss_pairs`, `([0-9]+)×[0-9]+`", "integer"),
    "l1.counting_steps": ("L1", r"`[0-9]+×[0-9]+`, ([0-9  ]+) steps\)", "integer"),
    "l1.counting_average": ("L1", r"\(`repo late avg pool`\) scored \*\*`([0-9.]+) %`\*\*", "percent"),
    "l1.counting_average_halfway": ("L1", r"scored \*\*`[0-9.]+ %`\*\* \(`([0-9.]+) %` at step", "percent"),
    "l1.counting_spatial": ("L1", r"\(`spatial 4×4 pool`\) at \*\*`([0-9.]+) %`\*\*", "percent"),
    "l1.counting_spatial_halfway": ("L1", r"at \*\*`[0-9.]+ %`\*\* \(`([0-9.]+) %` at step", "percent"),
    "l1.counting_halfway_step": ("L1", r"scored \*\*`[0-9.]+ %`\*\* \(`[0-9.]+ %` at step ([0-9]+)\)", "integer"),
    "l1.counting_gap": ("L1", r"`(-[0-9.]+)` points on viewpoint-independent counting", "points"),
    "l1.swap_image_size": ("L1", r"localized spatial swap \(`([0-9]+)×[0-9]+`", "integer"),
    "l1.swap_steps": ("L1", r"swap \(`[0-9]+×[0-9]+`, ([0-9]+) steps", "integer"),
    "l1.swap_blob_count": ("L1", r"identical ([0-9]+) colored blobs", "integer"),
    "l1.swap_swapped_count": ("L1", r"global counts with ([0-9]+) blobs swapped", "integer"),
    "l1.swap_average": ("L1", r"\(`repo late avg pool`\) stalled at `([0-9.]+) %`", "percent"),
    "l1.swap_average_halfway": ("L1", r"stalled at `[0-9.]+ %` \(`([0-9.]+) %` at step", "percent"),
    "l1.swap_spatial": ("L1", r"\(`spatial 4×4 pool`\) reached `([0-9.]+) %`", "percent"),
    "l1.swap_spatial_halfway": ("L1", r"`([0-9.]+) %` at step [0-9]+\)\*\*", "percent"),
    "l1.swap_halfway_step": ("L1", r"stalled at `[0-9.]+ %` \(`[0-9.]+ %` at step ([0-9]+)\)", "integer"),
    "l1.swap_gain": ("L1", r"reached `[0-9.]+ %` \(`(\+[0-9.]+)` points", "points"),
    "l1.swap_error_ratio": ("L1", r"cutting errors `([0-9.]+)×`", "number"),
    "l1.swap_average_error": ("L1", r"cutting errors `[0-9.]+×` from `([0-9.]+) %`", "percent"),
    "l1.swap_spatial_error": ("L1", r"cutting errors `[0-9.]+×` from `[0-9.]+ %` to `([0-9.]+) %`", "percent"),

    # Coupled augmentation and the crop of the template
    "l2.crop_area_removed": ("L2", r"removing up to `([0-9.]+) %` of image area", "percent"),

    # Synchronizations of every forward pass
    "p1.recurrent_slowdown_low": ("P1", r"`\.cpu\(\)` sync adds `\+([0-9.]+)–[0-9.]+ %`", "percent"),
    "p1.recurrent_slowdown_high": ("P1", r"`\.cpu\(\)` sync adds `\+[0-9.]+–([0-9.]+) %`", "percent"),
    "p1.mask_milliseconds": ("P1", r"mask adds `\+([0-9.]+) ms`", "number"),
    "p1.mask_slowdown": ("P1", r"mask adds `\+[0-9.]+ ms` / `\+([0-9.]+) %`", "percent"),
    "p1.sequence_normalization_slowdown": ("P1", r"`SequenceBatchNormalization` is `([0-9.]+)×` slower", "number"),
    "p1.mask_synchronizations": ("P1", r"runs ([0-9]+) CUDA boolean-mask `nonzero\(\)` syncs", "integer"),

    # Memory of the unbucketed padded batches
    "p2.unbucketed_gibibytes": ("P2", r"\(`([0-9.]+) GiB` unbucketed", "number"),
    "p2.bucketed_gibibytes": ("P2", r"vs `([0-9.]+) GiB` with micro-batch", "number"),
    "p2.memory_ratio": ("P2", r"`([0-9.]+)×` reduction", "number"),
    "p2.image_size": ("P2", r"fragmentation at `([0-9]+) px, B=[0-9]+`", "integer"),
    "p2.batch_size": ("P2", r"fragmentation at `[0-9]+ px, B=([0-9]+)`", "integer"),
    "p2.micro_batch_size": ("P2", r"with micro-batch `([0-9]+)` \+", "integer"),
    "p2.long_pair_frames": ("P2", r"One ([0-9]+)-frame pair pads", "integer"),
    "p2.shorter_pair_count": ("P2", r"pads all ([0-9]+) shorter pairs", "integer"),
    "p2.padded_batch_size": ("P2", r"in a batch of ([0-9]+) to [0-9]+ frames", "integer"),
    "p2.padded_frames": ("P2", r"in a batch of [0-9]+ to ([0-9]+) frames", "integer"),
    "p2.frames_per_batch": ("P2", r"over up to ([0-9]+) frames/batch", "integer"),
}


# Report of the sequence classification task, whose verified non-issues cover the sequence code the comparator shares
# (encode_frames, the masked temporal modules, the geometric augmentation drawn once per sequence), quoted by the
# chapter of what already works
SHARED_CORE_REPORT_NAME = "sequence_classification.md"

# The shared-core non-issues quoted, read from that report so that the chapter stops building if they are withdrawn
SHARED_CORE_PATTERNS = {
    "shared_core.encode_frames": ("non_issues", r"- `(encode_frames)` \(`frame_encoder.py", "text"),
    "shared_core.recurrent_packing": ("non_issues", r"`RecurrentTemporalModule` \(`(pack_padded_sequence)`\)", "text"),
    "shared_core.geometric_draw": ("non_issues", r"share (one parameter draw) across all frames of a sequence", "text"),
}


def build_padding_grid(long_frames: int, short_frames: int, pair_count: int) -> List[List[int]]:
    """
    Draws the padded batch of the padding scenes as a grid of the frames of one member per pair: one row per pair,
    one column per frame slot of the longest member, 1 for a real frame and 0 for a padding frame, the long pair of the
    report first and the shorter pairs after it.

    Args:
        long_frames (int): The frames of the long member of the report (its example of a long pair).
        short_frames (int): The frames of the members of the shorter pairs.
        pair_count (int): The pairs of the batch.

    Returns:
        List[List[int]]: The rows of the grid.
    """
    rows = [[1] * long_frames]
    rows += [[1] * short_frames + [0] * (long_frames - short_frames) for _ in range(pair_count - 1)]
    return rows


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts and worked examples from the numbers read: the values of the pooling ablation bars
    and their error rates, the smallest side the random crop keeps, the padding grid of the benchmark and memory
    scenes, the real and padded frame counts of that batch and the share of padding, and the parameters of the cross
    attention recomputed from its width, checked against the number of the report.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If the parameters recomputed from the frame features, the swap errors or the benchmark example
            disagree with the numbers of the report.
    """
    # The attention of nn.MultiheadAttention holds 4 E² weights and 4 E biases, its LayerNorm 2 E parameters
    width = facts["b3.frame_features"]
    recomputed_parameters = 4 * width * width + 4 * width + 2 * width
    if recomputed_parameters != facts["b3.attention_parameters"]:
        raise ValueError(f"The cross attention of width {width} has {recomputed_parameters} parameters, the report says "
                         f"{facts['b3.attention_parameters']}.")
    if facts["b3.map_size"] * facts["b3.map_size"] * facts["b3.map_channels"] != width:
        raise ValueError("The flattened map of the report does not give its frame features.")

    # The padded batch of the report: one long pair and shorter ones, both members padded to the longest member
    pair_count = facts["p2.shorter_pair_count"] + 1
    padding_grid = build_padding_grid(long_frames=facts["p2.long_pair_frames"],
                                      short_frames=facts["b2.example_short_frames"], pair_count=pair_count)
    real_frames = 2 * sum(sum(row) for row in padding_grid)
    padded_frames = 2 * pair_count * facts["p2.long_pair_frames"]
    mean_member_frames = real_frames / (2 * pair_count)
    if abs((1.0 - facts["l1.swap_average"]) - facts["l1.swap_average_error"]) > 1e-4 or \
            abs((1.0 - facts["l1.swap_spatial"]) - facts["l1.swap_spatial_error"]) > 1e-4:
        raise ValueError("The errors of the swap ablation of the report do not match its accuracies.")
    if round(facts["p2.long_pair_frames"] / mean_member_frames, 2) != facts["b2.example_underreport"]:
        raise ValueError("The padded batch of the report does not give the under-report of its benchmark example.")

    return {
        "b3.backbone_parameters": facts["b3.backbone_thousand_parameters"] * 1000,
        "b3.parameter_ratio": round(facts["b3.attention_parameters"] /
                                    (facts["b3.backbone_thousand_parameters"] * 1000)),
        "b3.attention_millions": round(facts["b3.attention_parameters"] / 1e6),
        "b3.parameter_bars": [facts["b3.backbone_thousand_parameters"] * 1000, facts["b3.attention_parameters"]],
        "l1.counting_bars": [facts["l1.counting_average"], facts["l1.counting_spatial"]],
        "l1.swap_bars": [facts["l1.swap_average"], facts["l1.swap_spatial"]],
        "l1.counting_average_error": round(1.0 - facts["l1.counting_average"], 4),
        "l1.counting_spatial_error": round(1.0 - facts["l1.counting_spatial"], 4),
        "l2.minimum_side_kept": round((1.0 - facts["l2.crop_area_removed"]) ** 0.5, 4),
        "l1.added_parameters": facts["l1.spatial_parameters"] - facts["l1.average_parameters"],
        "l1.spatial_vector_features": facts["l1.bottleneck_channels"] * facts["l1.pool_size"] ** 2,
        "p2.padding_grid": padding_grid,
        "p2.pair_count": pair_count,
        "p2.real_frames": real_frames,
        "p2.padded_batch_frames": padded_frames,
        "p2.padding_share": round(1.0 - real_frames / padded_frames, 4),
        "p2.mean_member_frames": round(mean_member_frames, 2),
        "p2.underreport": round(facts["p2.long_pair_frames"] / mean_member_frames, 2),
        "p2.memory_bars": [facts["p2.unbucketed_gibibytes"], facts["p2.bucketed_gibibytes"]],
    }


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the sequence comparison audit video from its report, and the non-issues of the shared sequence
    code from the sequence classification report; the video has no image figure, its charts being drawn by the diagram
    elements of the storyboards from these facts.

    Args:
        output_folder (Path): The figures folder of the series in the cache (facts.json is written there by the runner).
        experiments_folder (Path): The folder of the audit reports, documentation/task_audit.
        force (bool): Unused, nothing being cached.

    Returns:
        Dict[str, Any]: The facts of the series.
    """
    facts = build_series_facts(report_path=experiments_folder / REPORT_NAME, fact_patterns=FACT_PATTERNS,
                               derive_facts=derive_facts)

    # Non-issues of the sequence code shared with the sequence classification task
    shared_core_report = read_report(report_path=experiments_folder / SHARED_CORE_REPORT_NAME)
    for name, (place, pattern, kind) in SHARED_CORE_PATTERNS.items():
        facts[name] = extract_fact(report=shared_core_report, place=place, pattern=pattern, kind=kind)
    return facts
