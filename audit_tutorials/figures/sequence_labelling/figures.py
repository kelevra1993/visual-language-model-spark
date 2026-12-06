"""
Facts of the sequence labelling audit video (audit_tutorials/storyboards/10_sequence_labelling), read from
documentation/task_audit/sequence_labelling.md by the shared reader audit_reader.py: the scorecard of the report, the
severity and status of every finding, the navigation counts for agendas and screen markers, and every number the
chapters quote (the class weights of the loss, the FP16 drift, the benchmark sweep, the unpickling of the predictions
file, the error dumps, and the synchronizations of the shared sequence code), each read from the section of its finding
so that a changed report changes the video, or stops the build when a number is gone. The setups and detailed timings
of the shared GB10 probes come from the sequence classification report. Started by
audit_tutorials/figures/make_figures.py, which writes the facts to facts.json for the storyboards.
"""

from pathlib import Path
from typing import Any, Dict, List

from audit_tutorials.figures.audit_reader import build_series_facts, extract_fact, read_report

# Report of the series, in the folder of the audit reports given as the experiments folder of the build
REPORT_NAME = "sequence_labelling.md"

# Structural navigation counts of the single-video sequence labelling audit series
NAVIGATION_CHAPTER_COUNT = 5
NAVIGATION_STORY_STEPS = 5
NAVIGATION_CHAPTER_2_PRIORITY = 4
NAVIGATION_CHAPTER_2_SMALLER = 0
NAVIGATION_CHAPTER_3_PRIORITY = 1
NAVIGATION_CHAPTER_3_SMALLER = 2
NAVIGATION_CHAPTER_4_METRICS_TOTAL = 1
NAVIGATION_CHAPTER_4_SPEED_PRIORITY = 3
NAVIGATION_CHAPTER_4_SPEED_SMALLER = 1
NAVIGATION_MAXIMUM_POSITION = 5

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'overview:<ID>',
# 'non_issues' or 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 probes, from the introduction of the report
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.measurement_date": ("report", r"probes on NVIDIA GB10 \(`([0-9-]+)`\)", "text"),

    # The weighted loss of the frames: the class weights of the example and what the normalization does with them
    "b1.majority_weight": ("B1", r"`w\[0\] = ([0-9.]+)`", "number"),
    "b1.event_class_count": ("B1", r"and ([0-9]+) event classes", "integer"),
    "b1.event_weight": ("B1", r"have `w\[c\] = ([0-9.]+)`", "number"),
    "b1.mean_weight": ("B1", r"`mean\(w\) ≈ ([0-9.]+)`", "number"),
    "b1.amplification": ("B1", r"\*\*`~([0-9]+)×`\*\*", "integer"),
    "b1.batch_size": ("B1", r"at default `batch_size: ([0-9]+)`", "integer"),
    "b1.majority_gradient_boost": ("B1", r"up to ([0-9]+)× higher gradient weight", "integer"),
    "b1.tiny_float32": ("B1", r"`torch\.finfo\(torch\.float32\)\.tiny` \(`([0-9.e-]+)`\)", "text"),
    "b1.backward_multiplier": ("B1", r"creates an `([0-9.e]+)` backward multiplier", "number"),
    "b1.long_sequence_frames": ("B1", r"gives a ([0-9]+)-frame sequence", "integer"),
    "b1.short_sequence_frames": ("B1", r"than a ([0-9]+)-frame sequence", "integer"),
    "b1.sequence_gradient_ratio": ("B1", r"sequence ([0-9]+)× more gradient", "integer"),

    # The FP16 sensitivity: the drift of the probabilities, the flattened frame vectors, the overflow of the square
    "b3.drift_low": ("B3", r"drifts by `([0-9e.-]+)`–`[0-9e.-]+` in FP16", "number"),
    "b3.drift_high": ("B3", r"drifts by `[0-9e.-]+`–`([0-9e.-]+)` in FP16", "number"),
    "b3.flatten_features": ("B3", r"feeds ([0-9][0-9  ]*)\+ non-negative", "integer"),
    "b3.recurrent_steps": ("B3", r"across up to ([0-9]+) steps", "integer"),
    "b3.overflow_scale": ("B3", r"even at scale `([0-9.]+)`", "number"),
    "b3.fp16_maximum": ("B3", r"overflow \(`> ([0-9][0-9  ]*)` when", "integer"),
    "b3.overflow_deviation": ("B3", r"when `\|x - μ\| > ([0-9]+)`\)", "integer"),

    # The collapses of the benchmark sweep and the plateau of the temporal convolution
    "l1.collapse_count": ("L1", r"static code proof \(([0-9]+) collapses recorded", "integer"),
    "l1.temporal_convolution_f1": ("L1", r"TCN plateaued at `([0-9.]+) %`", "percent"),
    "l1.lstm_f1": ("L1", r"vs `([0-9.]+) %` LSTM in the sweep", "percent"),

    # Batch normalization statistics of a causal run, and the benchmark winner the template drops
    "l2.batch_size": ("L2", r"During training at `batch_size: ([0-9]+)`", "integer"),
    "l2.own_sequence_share": ("L2", r"~`([0-9.]+) %` of each frame", "percent"),
    "l2.batch_one_share": ("L2", r"up to `([0-9.]+) %` at `batch_size: 1`", "percent"),
    "l3.winner_macro_f1": ("L3", r"winner \(`([0-9.]+) %` Macro F1\)", "percent"),
    "l3.winner_head_normalization": ("L3", r"`fully_connected_normalization: \"([a-z]+)\"`, and `batch_size: [0-9]+`, "
                                           r"whereas", "text"),
    "l3.winner_batch_size": ("L3", r"and `batch_size: ([0-9]+)`, whereas", "integer"),

    # The predictions file: unpickles and scalar reads of the example of the report
    "p1.sequence_count": ("P1", r"On ([0-9][0-9  ]*) sequences ×", "integer"),
    "p1.frames_per_sequence": ("P1", r"sequences × ([0-9]+) frames ×", "integer"),
    "p1.class_count": ("P1", r"frames × ([0-9]+) classes", "integer"),
    "p1.unpickle_count": ("P1", r"\*\*([0-9][0-9  ]*) `pickle\.loads\(\)` calls\*\*", "integer"),
    "p1.scalar_millions": ("P1", r"\*\*~([0-9]+) million PyTorch scalar extractions\*\*", "integer"),

    # The shared sequence code measured on the GB10, and what the per-frame head adds
    "p2.recurrent_slowdown_low": ("P2", r"`\.cpu\(\)` sync `\+([0-9.]+)–[0-9.]+ %`", "percent"),
    "p2.recurrent_slowdown_high": ("P2", r"`\.cpu\(\)` sync `\+[0-9.]+–([0-9.]+) %`", "percent"),
    "p2.mask_milliseconds": ("P2", r"`encode_frames` mask `\+([0-9.]+) ms`", "number"),
    "p2.sequence_normalization_slowdown": ("P2", r"\(`SequenceBatchNormalization` `([0-9.]+)×` slower in BF16",
                                           "number"),
    "p2.head_synchronizations": ("P2", r"plus ([0-9]+) extra boolean-mask syncs", "integer"),
    "p2.array_ratio_low": ("P2", r"and ([0-9]+)×–[0-9]+× larger", "integer"),
    "p2.array_ratio_high": ("P2", r"and [0-9]+×–([0-9]+)× larger", "integer"),

    # The evaluation accumulator and error dumps
    "p3.argmax_count": ("P3", r"recomputed ([0-9]+) separate times", "integer"),
    "p4.syncs_per_sequence": ("P4", r"runs `([0-9]+) × B` GPU syncs", "integer"),
    "p4.max_grid_frames": ("P4", r"\(up to ([0-9]+) frames tiled at", "integer"),
    "p4.grid_frame_size": ("P4", r"tiled at ([0-9]+)×[0-9]+\)", "integer"),

    # The verified non-issues, read so that the chapter of what holds stops building if they are withdrawn
    "non_issue.encode_frames": ("non_issues", r"- `(encode_frames)` \(`frame_encoder\.py", "text"),
    "non_issue.head": ("non_issues", r"and `(ClassificationHead\.forward)` \(`classification_head\.py", "text"),
    "non_issue.temporal_modules": ("non_issues", r"All temporal modules \(.*?\) (mask padded frames properly)", "text"),
    "non_issue.recall_intervals": ("non_issues", r"use (sequence-clustered bootstrap Korn-Graubard) intervals", "text"),
}


# Report of the sequence classification task, whose GB10 probes measured the sequence code the labeller shares; the
# setups and timings of those probes are quoted next to the numbers the labelling report repeats
SHARED_CORE_REPORT_NAME = "sequence_classification.md"

# The setups and timings of the shared probes, checked against those of the labelling report
SHARED_CORE_PATTERNS = {
    "shared_core.forget_bias_frames_low": ("L3", r"in the GB10 ([0-9]+)–[0-9]+-frame BiLSTM probe", "integer"),
    "shared_core.forget_bias_frames_high": ("L3", r"in the GB10 [0-9]+–([0-9]+)-frame BiLSTM probe", "integer"),
    "shared_core.forget_bias_step": ("L3", r"accelerated step-([0-9]+) accuracy", "integer"),
    "shared_core.forget_bias_baseline": ("L3", r"accuracy from `([0-9.]+) %` to", "percent"),
    "shared_core.forget_bias_improved": ("L3", r"to \*\*`([0-9.]+) %` \(`\+[0-9.]+` points\)\*\*", "percent"),
    "shared_core.forget_bias_gain": ("L3", r"to \*\*`[0-9.]+ %` \(`\+([0-9.]+)` points\)\*\*", "points"),
    "shared_core.mask_batch_size": ("P1", r"On GB10 \(`B=([0-9]+), T=[0-9]+`\), passing", "integer"),
    "shared_core.mask_frames": ("P1", r"On GB10 \(`B=[0-9]+, T=([0-9]+)`\), passing", "integer"),
    "shared_core.mask_milliseconds": ("P1", r"adds `\+([0-9.]+) ms` \(`\+[0-9.]+ %`, `\+[0-9]+ MB`\)", "number"),
    "shared_core.mask_overhead_percent": ("P1", r"adds `\+[0-9.]+ ms` \(`\+([0-9.]+) %`, `\+[0-9]+ MB`\)", "percent"),
    "shared_core.mask_extra_megabytes": ("P1", r"adds `\+[0-9.]+ ms` \(`\+[0-9.]+ %`, `\+([0-9]+) MB`\)", "integer"),
    "shared_core.mask_masked_ms": ("P1", r"maskless path \(`([0-9.]+) ms` vs `[0-9.]+ ms`\)", "number"),
    "shared_core.mask_baseline_ms": ("P1", r"maskless path \(`[0-9.]+ ms` vs `([0-9.]+) ms`\)", "number"),
    "shared_core.recurrent_batch_size": ("P1", r"On GB10 \(`B=([0-9]+), T=[0-9]+, F=[0-9]+`", "integer"),
    "shared_core.recurrent_frames": ("P1", r"On GB10 \(`B=[0-9]+, T=([0-9]+), F=[0-9]+`", "integer"),
    "shared_core.recurrent_features": ("P1", r"On GB10 \(`B=[0-9]+, T=[0-9]+, F=([0-9]+)`", "integer"),
    "shared_core.recurrent_baseline_ms": ("P1", r"slows the RNN from `([0-9.]+) ms` \(maskless\)", "number"),
    "shared_core.recurrent_full_ms": ("P1", r"to \*\*`([0-9.]+) ms` \(`\+[0-9.]+ %`\)\*\* on full masks", "number"),
    "shared_core.recurrent_variable_ms": ("P1", r"and \*\*`([0-9.]+) ms` \(`\+[0-9.]+ %`\)\*\* on variable masks",
                                          "number"),
    "shared_core.recurrent_slowdown_low": ("P1", r"\*\*`[0-9.]+ ms` \(`\+([0-9.]+) %`\)\*\* on full masks", "percent"),
    "shared_core.recurrent_slowdown_high": ("P1", r"\*\*`[0-9.]+ ms` \(`\+([0-9.]+) %`\)\*\* on variable masks",
                                            "percent"),
    "shared_core.normalization_frames": ("P3", r"\(`N=([0-9]+), C=[0-9]+, [0-9]+×[0-9]+`\)", "integer"),
    "shared_core.normalization_channels": ("P3", r"\(`N=[0-9]+, C=([0-9]+), [0-9]+×[0-9]+`\)", "integer"),
    "shared_core.normalization_map_size": ("P3", r"\(`N=[0-9]+, C=[0-9]+, ([0-9]+)×[0-9]+`\)", "integer"),
    "shared_core.normalization_fp32_seq_ms": ("P3", r"\*\*FP32:\*\* `([0-9.]+) ms` vs `[0-9.]+ ms`", "number"),
    "shared_core.normalization_fp32_bn_ms": ("P3", r"\*\*FP32:\*\* `[0-9.]+ ms` vs `([0-9.]+) ms`", "number"),
    "shared_core.normalization_fp32_slowdown": ("P3", r"\(\*\*`([0-9.]+)×` slower\*\*", "number"),
    "shared_core.normalization_bf16_seq_ms": ("P3", r"\*\*BF16:\*\* \*\*`([0-9.]+) ms` vs `[0-9.]+ ms`", "number"),
    "shared_core.normalization_bf16_bn_ms": ("P3", r"\*\*BF16:\*\* \*\*`[0-9.]+ ms` vs `([0-9.]+) ms`", "number"),
    "shared_core.normalization_slowdown": ("P3", r"\(`([0-9.]+)×` slower — BF16", "number"),
    "shared_core.normalization_update_bf16_ms": ("P3", r"`update_running_statistics` alone costs `([0-9.]+) ms`/layer",
                                                 "number"),
}


# Made-up batch of the scene of the unlabelled sequences (marked example in its storyboard): the real frames of six
# sequences, and the one whose frames are all of unmapped categories
EXAMPLE_SEQUENCE_LENGTHS = [9, 6, 7, 5, 8, 4]
EXAMPLE_UNLABELLED_SEQUENCE = 3


def build_label_grid(sequence_lengths: List[int], unlabelled_sequence: int) -> List[List[float]]:
    """
    Draws the batch of the scene of the unlabelled sequences as a grid: one row per sequence, one column per frame
    slot of the longest sequence, 1 for a labelled frame, 0.45 for a frame of an unmapped category (label -100) and 0
    for a padding frame, the whole row of one sequence holding only unmapped frames.

    Args:
        sequence_lengths (List[int]): The real frames of every sequence of the batch, the other slots being padding.
        unlabelled_sequence (int): The index of the sequence whose frames are all of unmapped categories.

    Returns:
        List[List[float]]: The rows of the grid.
    """
    frame_slots = max(sequence_lengths)
    rows = []
    for sequence_index, sequence_length in enumerate(sequence_lengths):
        # Real frames first, then the padding of the sequence up to the longest one
        frame_value = 0.45 if sequence_index == unlabelled_sequence else 1.0
        rows.append([frame_value] * sequence_length + [0.0] * (frame_slots - sequence_length))
    return rows


def build_navigation_facts() -> Dict[str, Any]:
    """
    Produces the chapter counts, per-chapter finding totals, and positional indices for the on-screen navigation
    headers and agendas of the sequence labelling audit video so no storyboard carries hard-coded cardinal counts.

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
        "nav.ch4_metrics_total": NAVIGATION_CHAPTER_4_METRICS_TOTAL,
        "nav.ch4_speed_priority": NAVIGATION_CHAPTER_4_SPEED_PRIORITY,
        "nav.ch4_speed_smaller": NAVIGATION_CHAPTER_4_SPEED_SMALLER,
        "nav.ch4_speed_total": NAVIGATION_CHAPTER_4_SPEED_PRIORITY + NAVIGATION_CHAPTER_4_SPEED_SMALLER,
        "nav.ch4_total": (NAVIGATION_CHAPTER_4_METRICS_TOTAL + NAVIGATION_CHAPTER_4_SPEED_PRIORITY
                          + NAVIGATION_CHAPTER_4_SPEED_SMALLER),
    }

    # Add numbered position tokens so agendas and top screen markers interpolate clean integer indices
    for position_index in range(1, NAVIGATION_MAXIMUM_POSITION + 1):
        navigation_facts[f"nav.pos_{position_index}"] = position_index
    return navigation_facts


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts and worked examples from the numbers read: the mean class weight and the smoothing
    amplification recomputed from the class weights of the example, the backward multiplier of the clamped
    denominator, the unpickles and scalar reads recomputed from the size of the test split of the example, the
    shares of the batch normalization statistics, the overflow threshold of the square, and the bars of the sweep and
    of the smoothing, each checked against the number the report writes.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If a number recomputed from the others disagrees with the number of the report.
    """
    # Mean of the class weights of the example: the majority class and the event classes
    class_count = facts["b1.event_class_count"] + 1
    mean_weight = (facts["b1.majority_weight"] + facts["b1.event_class_count"] * facts["b1.event_weight"]) / class_count
    if round(mean_weight, 2) != facts["b1.mean_weight"]:
        raise ValueError(f"The class weights of the loss example average {mean_weight:.4f}, the report says "
                         f"{facts['b1.mean_weight']}.")

    # The smoothing term, weighted by the mean weight, is divided by the weight of the frame class: its share on a batch
    # of majority frames over its share on a batch of event frames is the ratio of the two weights
    amplification = facts["b1.event_weight"] / facts["b1.majority_weight"]
    if abs(amplification - facts["b1.amplification"]) / facts["b1.amplification"] > 0.02:
        raise ValueError(f"The class weights of the loss example amplify the smoothing {amplification:.1f} times, the "
                         f"report says about {facts['b1.amplification']}.")

    # A denominator clamped to the smallest normal float32 multiplies the backward pass by its inverse
    smallest_normal_float32 = 1.1754943508222875e-38
    if abs(1.0 / smallest_normal_float32 - facts["b1.backward_multiplier"]) / facts["b1.backward_multiplier"] > 0.01:
        raise ValueError("The backward multiplier of the report is not the inverse of the smallest float32.")
    if facts["b1.long_sequence_frames"] / facts["b1.short_sequence_frames"] != facts["b1.sequence_gradient_ratio"]:
        raise ValueError("The gradient ratio of the long and short sequences of the report does not match its frames.")

    # The square of a centred value overflows FP16 beyond the deviation the report gives
    deviation = facts["b3.overflow_deviation"]
    if not deviation ** 2 > facts["b3.fp16_maximum"] >= (deviation - 1) ** 2:
        raise ValueError("The deviation of the report is not where the square of a value passes the FP16 maximum.")

    # Two unpickles per labelled frame, one probability read per class and frame
    frame_count = facts["p1.sequence_count"] * facts["p1.frames_per_sequence"]
    if 2 * frame_count != facts["p1.unpickle_count"]:
        raise ValueError(f"{facts['p1.sequence_count']} sequences of {facts['p1.frames_per_sequence']} frames give "
                         f"{2 * frame_count} unpickles, the report says {facts['p1.unpickle_count']}.")
    scalar_millions = frame_count * facts["p1.class_count"] / 1e6
    if round(scalar_millions) != facts["p1.scalar_millions"]:
        raise ValueError(f"The example of the report gives {scalar_millions:.2f} million scalar reads, the report says "
                         f"about {facts['p1.scalar_millions']} million.")

    # Equal sequences of a batch each hold one share of the batch normalization statistics
    if abs(1.0 / facts["l2.batch_size"] - facts["l2.own_sequence_share"]) > 1e-4:
        raise ValueError("The share of the statistics of the report is not one sequence of its batch.")

    return {
        "b1.total_classes": class_count,
        "b1.smoothing_bars": [1.0, float(facts["b1.amplification"])],
        "b1.smoothing_bar_labels": ["1×", f"about {facts['b1.amplification']}×"],
        "b2.label_grid": build_label_grid(sequence_lengths=EXAMPLE_SEQUENCE_LENGTHS,
                                          unlabelled_sequence=EXAMPLE_UNLABELLED_SEQUENCE),
        "l1.sweep_bars": [facts["l1.temporal_convolution_f1"], facts["l1.lstm_f1"]],
        "p1.frame_count": frame_count,
        "p1.scalar_reads": facts["p1.scalar_millions"] * 1_000_000,
    }


def check_shared_core_facts(facts: Dict[str, Any]) -> None:
    """
    Checks that the numbers the labelling report repeats from the shared GB10 probes are those of the sequence
    classification report, whose setups and timings the video quotes next to them, and verifies the forget-gate gain.

    Args:
        facts (Dict[str, Any]): The facts of both reports.

    Raises:
        ValueError: If a repeated number differs between the two reports or a derived gain disagrees.
    """
    pairs = [("p2.mask_milliseconds", "shared_core.mask_milliseconds"),
             ("p2.recurrent_slowdown_low", "shared_core.recurrent_slowdown_low"),
             ("p2.recurrent_slowdown_high", "shared_core.recurrent_slowdown_high"),
             ("p2.sequence_normalization_slowdown", "shared_core.normalization_slowdown")]
    for labelling_name, shared_name in pairs:
        if abs(facts[labelling_name] - facts[shared_name]) > 1e-6:
            raise ValueError(f"{labelling_name} = {facts[labelling_name]} in the labelling report, but the sequence "
                             f"classification probe gives {facts[shared_name]}.")

    # Verify the forget-gate accuracy gain reported in the shared GB10 probe
    forget_gain = facts["shared_core.forget_bias_improved"] - facts["shared_core.forget_bias_baseline"]
    if abs(forget_gain - facts["shared_core.forget_bias_gain"]) > 2e-4:
        raise ValueError(f"Forget-gate bias gain {forget_gain:.4f} disagrees with report value "
                         f"{facts['shared_core.forget_bias_gain']:.4f}.")


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the sequence labelling audit video from its report, the setups and timings of the shared GB10
    probes from the sequence classification report, and adds derived chart series and navigation counts; the video has
    no image figure, its charts being drawn by the diagram elements of the storyboards from these facts.

    Args:
        output_folder (Path): The figures folder of the series in the cache (facts.json is written there by the runner).
        experiments_folder (Path): The folder of the audit reports, documentation/task_audit.
        force (bool): Unused, nothing being cached.

    Returns:
        Dict[str, Any]: The facts of the series.
    """
    facts = build_series_facts(report_path=experiments_folder / REPORT_NAME, fact_patterns=FACT_PATTERNS,
                               derive_facts=derive_facts)

    # Setups and timings of the probes of the sequence code shared with the sequence classification task
    shared_core_report = read_report(report_path=experiments_folder / SHARED_CORE_REPORT_NAME)
    for fact_name, (place, pattern, kind) in SHARED_CORE_PATTERNS.items():
        facts[fact_name] = extract_fact(report=shared_core_report, place=place, pattern=pattern, kind=kind)
    check_shared_core_facts(facts=facts)

    # Derived bar charts using the shared GB10 probe timings and accuracy numbers
    facts.update({
        "l1.forget_bias_bars": [facts["shared_core.forget_bias_baseline"], facts["shared_core.forget_bias_improved"]],
        "p2.recurrent_ms_bars": [facts["shared_core.recurrent_baseline_ms"], facts["shared_core.recurrent_full_ms"],
                                 facts["shared_core.recurrent_variable_ms"]],
        "p2.norm_bf16_bars": [facts["shared_core.normalization_bf16_bn_ms"],
                              facts["shared_core.normalization_bf16_seq_ms"]],
    })
    facts.update(build_navigation_facts())
    return facts
