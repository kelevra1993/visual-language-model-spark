"""
Facts of the sequence classification audit video (audit_tutorials/storyboards/09_sequence_classification), read from
documentation/task_audit/sequence_classification.md by the shared reader audit_reader.py: the scorecard of the report,
the severity and status of every finding, structural navigation counts for headers and agendas, and every number the
chapters quote (the oversized first GRU layer of the template, the recurrent probe of the final states, the forget gate
bias and the pooled outputs, the synchronizations of the forward pass, the padding copies, the timings of
SequenceBatchNormalization, and the smaller evaluation items), each read from the section of its finding so that a
changed report changes the video, or stops the build when a number is gone. The template the first recurrent layer is
computed from is read too, so that the report and the YAML excerpt shown next to it must agree. Started by
audit_tutorials/figures/make_figures.py, which writes the facts to facts.json for the storyboards.
"""

import yaml

from pathlib import Path
from typing import Any, Dict, List

from audit_tutorials.figures.audit_reader import build_series_facts
from tutorial_builder.figure_context import find_repository_root

# Report of the series, in the folder of the audit reports given as the experiments folder of the build
REPORT_NAME = "sequence_classification.md"

# Template of the task whose flattened frame maps the report sizes, shown by the accuracy chapter
TEMPLATE_PATH = "vision_training/configurations/sequence_classification/configuration_example.yaml"

# Gates of a GRU layer (reset, update, new), each holding one input weight matrix in nn.GRU
GRU_GATE_COUNT = 3

# Directions of a bidirectional recurrent layer (forward and backward)
BIDIRECTIONAL_DIRECTIONS = 2

# Bytes of a float32 value, the precision of the augmented frames copied by torch.stack
FLOAT32_BYTES = 4

# Colour channels of a frame (BGR)
FRAME_CHANNELS = 3

# Lengths of the illustrative batch of the benchmark scene, chosen so that half of its frame slots are padding, the
# padding share of the example of the report; the report gives no batch of its own for this finding
BENCHMARK_EXAMPLE_LENGTHS = [8, 4, 2, 2]

# Lengths of the illustrative batch of the serving scene: short sequences zero-padded by a client to the longest one
SERVING_EXAMPLE_LENGTHS = [8, 5, 3]

# Structural navigation counts of the single-video sequence classification audit series
NAVIGATION_CHAPTER_COUNT = 5
NAVIGATION_STORY_STEPS = 5
NAVIGATION_CHAPTER_2_PRIORITY = 3
NAVIGATION_CHAPTER_2_SMALLER = 1
NAVIGATION_CHAPTER_3_PRIORITY = 4
NAVIGATION_CHAPTER_3_SMALLER = 3
NAVIGATION_CHAPTER_4_METRICS_TOTAL = 1
NAVIGATION_CHAPTER_4_SPEED_PRIORITY = 3
NAVIGATION_CHAPTER_4_SPEED_SMALLER = 1
NAVIGATION_CHAPTER_5_TOPICS = 4
NAVIGATION_MAXIMUM_POSITION = 7

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'non_issues' or
# 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 measurements, from the introduction of the report
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.first_measurement_date": ("report", r"on NVIDIA GB10 \(`([0-9-]+)`–`[0-9-]+`\)", "text"),
    "audit.last_measurement_date": ("report", r"on NVIDIA GB10 \(`[0-9-]+`–`([0-9-]+)`\)", "text"),

    # The speed benchmark runs the exports on every padded slot
    "b1.padding_share": ("B1", r"A ([0-9]+) % padded batch", "percent"),
    "b1.work_ratio": ("B1", r"execute ([0-9]+)× more FLOPs", "integer"),

    # The lengths the checks accept and the one the fix requires
    "b3.accepted_length": ("B3", r"permits `maximum_sequence_length: ([0-9]+)`", "integer"),
    "b3.minimum_length": ("B3", r"Require `maximum_sequence_length >= ([0-9]+)`", "integer"),

    # The flattened frame maps of the template into the first GRU layer
    "l1.block_count": ("L1", r"`size: [0-9]+`, ([0-9]+) blocks with `last_max_pooling: False`", "integer"),
    "l1.channels": ("L1", r"feeds \*\*`([0-9]+) × [0-9]+ × [0-9]+ = ", "integer"),
    "l1.map_size": ("L1", r"feeds \*\*`[0-9]+ × ([0-9]+) × [0-9]+ = ", "integer"),
    "l1.frame_features": ("L1", r"feeds \*\*`[0-9]+ × [0-9]+ × [0-9]+ = ([0-9 ]+)` features\*\*", "integer"),
    "l1.layer_zero_parameters": ("L1", r"Layer-0 `W_ih` alone holds \*\*([0-9 ]+) parameters\*\*", "integer"),
    "l1.model_share": ("L1", r"\(~([0-9]+) % of the entire model", "percent"),
    "l1.backbone_thousand_parameters": ("L1", r"vs ~([0-9]+)K in the CNN backbone", "integer"),
    "l1.synthetic_million_parameters": ("L1", r"notes that a ([0-9]+)M-param flattened GRU stayed at chance",
                                        "integer"),
    "l1.projection_reduction": ("L1", r"\(~([0-9]+)× fewer parameters even with `flatten`\)", "integer"),

    # The recurrent probe of the final states against the pooled frame outputs
    "l2.layer_count": ("L2", r"([0-9]+)-layer BiLSTM", "integer"),
    "l2.minimum_frames": ("L2", r"`T = ([0-9]+)\.\.[0-9]+`", "integer"),
    "l2.maximum_frames": ("L2", r"`T = [0-9]+\.\.([0-9]+)`", "integer"),
    "l2.cue_frames": ("L2", r"([0-9]+)-frame mid-sequence cue", "integer"),
    "l2.endpoint_accuracy": ("L2", r"endpoint pooling lagged at \*\*`([0-9.]+) %`\*\*", "percent"),
    "l2.compare_step": ("L2", r"lagged at \*\*`[0-9.]+ %`\*\* at step ([0-9]+)", "integer"),
    "l2.endpoint_final_accuracy": ("L2", r"catching up to `([0-9.]+) %` at step", "percent"),
    "l2.final_step": ("L2", r"catching up to `[0-9.]+ %` at step ([0-9]+)", "integer"),
    "l2.mean_accuracy": ("L2", r"\*\*`masked_mean` reached `([0-9.]+) %`", "percent"),
    "l2.mean_gain": ("L2", r"`masked_mean` reached `[0-9.]+ %` \(`(\+[0-9.]+)` points\)", "points"),
    "l2.max_accuracy": ("L2", r"\*\*`masked_max` reached `([0-9.]+) %`", "percent"),
    "l2.max_gain": ("L2", r"`masked_max` reached `[0-9.]+ %` \(`(\+[0-9.]+)` points", "points"),
    "l2.peak_speedup": ("L2", r"matching peak `[0-9.]+ %` `([0-9]+)×` sooner", "integer"),

    # Gradient clipping and the forget gate bias, measured in the same probe
    "l3.learning_rate": ("L3", r"at `lr = (1e-[0-9]+)` Adam", "text"),
    "l3.collapse_count": ("L3", r"\(([0-9]+) separate collapses observed in the M2M sweep\)", "integer"),
    "l3.gate_decay": ("L3", r"gives `([0-9.]+)\^T` gradient decay", "number"),
    "l3.decay_value": ("L3", r"\(`~(1e-[0-9]+)` at `T = [0-9]+`\)", "text"),
    "l3.decay_frames": ("L3", r"\(`~1e-[0-9]+` at `T = ([0-9]+)`\)", "integer"),
    "l3.forget_bias": ("L3", r"setting `forget_bias = \+([0-9.]+)` in the GB10", "number"),
    "l3.baseline_accuracy": ("L3", r"accelerated step-200 accuracy from `([0-9.]+) %`", "percent"),
    "l3.forget_accuracy": ("L3", r"accuracy from `[0-9.]+ %` to \*\*`([0-9.]+) %`", "percent"),
    "l3.forget_gain": ("L3", r"`(\+[0-9.]+)` points", "points"),
    "l3.forget_final_accuracy": ("L3", r"\(reaching `([0-9.]+) %` at step", "percent"),
    "l3.clip_low": ("L3", r"`max_norm = ([0-9.]+)–[0-9.]+`", "number"),
    "l3.clip_high": ("L3", r"`max_norm = [0-9.]+–([0-9.]+)`", "number"),

    # The PyTorch version the causal Transformer mask was verified on
    "l4.pytorch_version": ("L4", r"on PyTorch ([0-9.]+\+cu[0-9]+) GB10", "text"),

    # Batch normalization over the frames of few sequences
    "l5.long_frames": ("L5", r"weighting a ([0-9]+)-frame sequence", "integer"),
    "l5.weight_ratio": ("L5", r"-frame sequence ([0-9]+)× heavier", "integer"),
    "l5.short_frames": ("L5", r"heavier than a ([0-9]+)-frame sequence", "integer"),

    # Synchronizations of the forward pass
    "p1.synchronizations_low": ("P1", r"cascade \(([0-9]+)–[0-9]+\+ syncs/step\)", "integer"),
    "p1.synchronizations_high": ("P1", r"cascade \([0-9]+–([0-9]+)\+ syncs/step\)", "integer"),
    "p1.more_mask_synchronizations": ("P1", r"trigger ([0-9]+) more boolean-mask syncs", "integer"),
    "p1.encoder_batch": ("P1", r"On GB10 \(`B=([0-9]+), T=[0-9]+`\)", "integer"),
    "p1.encoder_frames": ("P1", r"On GB10 \(`B=[0-9]+, T=([0-9]+)`\)", "integer"),
    "p1.mask_milliseconds": ("P1", r"adds `\+([0-9.]+) ms`", "number"),
    "p1.mask_slowdown": ("P1", r"`\+[0-9.]+ ms` \(`\+([0-9.]+) %`", "percent"),
    "p1.mask_megabytes": ("P1", r"`\+([0-9]+) MB`\)", "integer"),
    "p1.masked_milliseconds": ("P1", r"over the maskless path \(`([0-9.]+) ms` vs", "number"),
    "p1.maskless_milliseconds": ("P1", r"over the maskless path \(`[0-9.]+ ms` vs `([0-9.]+) ms`\)", "number"),
    "p1.recurrent_batch": ("P1", r"On GB10 \(`B=([0-9]+), T=[0-9]+, F=[0-9]+`", "integer"),
    "p1.recurrent_frames": ("P1", r"On GB10 \(`B=[0-9]+, T=([0-9]+), F=[0-9]+`", "integer"),
    "p1.recurrent_features": ("P1", r"On GB10 \(`B=[0-9]+, T=[0-9]+, F=([0-9]+)`", "integer"),
    "p1.recurrent_maskless": ("P1", r"slows the RNN from `([0-9.]+) ms`", "number"),
    "p1.recurrent_full": ("P1", r"\*\*`([0-9.]+) ms` \(`\+[0-9.]+ %`\)\*\* on full masks", "number"),
    "p1.recurrent_full_slowdown": ("P1", r"\(`\+([0-9.]+) %`\)\*\* on full masks", "percent"),
    "p1.recurrent_variable": ("P1", r"\*\*`([0-9.]+) ms` \(`\+[0-9.]+ %`\)\*\* on variable masks", "number"),
    "p1.recurrent_variable_slowdown": ("P1", r"\(`\+([0-9.]+) %`\)\*\* on variable masks", "percent"),

    # Padding, augmentation copies and collate copies
    "p2.short_frames": ("P2", r"Mixing ([0-9]+)-frame and [0-9]+-frame sequences", "integer"),
    "p2.long_frames": ("P2", r"Mixing [0-9]+-frame and ([0-9]+)-frame sequences", "integer"),
    "p2.extra_megabytes": ("P2", r"\(~([0-9]+) MB extra at", "integer"),
    "p2.batch_size": ("P2", r"MB extra at `B=([0-9]+), T=[0-9]+, [0-9]+px`", "integer"),
    "p2.frames": ("P2", r"MB extra at `B=[0-9]+, T=([0-9]+), [0-9]+px`", "integer"),
    "p2.image_size": ("P2", r"MB extra at `B=[0-9]+, T=[0-9]+, ([0-9]+)px`", "integer"),
    "p2.copy_count": ("P2", r"copies every frame ([0-9]+) times on CPU", "integer"),

    # SequenceBatchNormalization against BatchNorm2d on the GB10
    "p3.frames": ("P3", r"\(`N=([0-9]+), C=[0-9]+, [0-9]+×[0-9]+`\)", "integer"),
    "p3.channels": ("P3", r"\(`N=[0-9]+, C=([0-9]+), [0-9]+×[0-9]+`\)", "integer"),
    "p3.map_size": ("P3", r"\(`N=[0-9]+, C=[0-9]+, ([0-9]+)×[0-9]+`\)", "integer"),
    "p3.fp32_sequence_milliseconds": ("P3", r"\*\*FP32:\*\* `([0-9.]+) ms` vs", "number"),
    "p3.fp32_batch_milliseconds": ("P3", r"\*\*FP32:\*\* `[0-9.]+ ms` vs `([0-9.]+) ms`", "number"),
    "p3.fp32_ratio": ("P3", r"\(\*\*`([0-9.]+)×` slower\*\*; `update_running_statistics` adds", "number"),
    "p3.fp32_running_milliseconds": ("P3", r"`update_running_statistics` adds `([0-9.]+) ms`", "number"),
    "p3.bf16_sequence_milliseconds": ("P3", r"\*\*BF16:\*\* \*\*`([0-9.]+) ms` vs", "number"),
    "p3.bf16_batch_milliseconds": ("P3", r"\*\*BF16:\*\* \*\*`[0-9.]+ ms` vs `([0-9.]+) ms`", "number"),
    "p3.bf16_ratio": ("P3", r"in BF16 = \*\*`([0-9.]+)×` slower\*\*", "number"),
    "p3.bf16_running_milliseconds": ("P3", r"`update_running_statistics` alone costs `([0-9.]+) ms`/layer", "number"),
    "p3.copy_count": ("P3", r"materializes ([0-9]+) full FP32 activation copies per layer", "integer"),
    "p3.overflow_scale": ("P3", r"even at input scale `([0-9.]+)`", "number"),

    # Smaller speed and memory items (eval frame count range)
    "p4.frames_low": ("P4", r"\(up to ([0-9]+)–[0-9]+ images\)", "integer"),
    "p4.frames_high": ("P4", r"\(up to [0-9]+–([0-9]+) images\)", "integer"),

    # The verified non-issues of the shared sequence code, quoted by the last chapter
    "non_issues.encode_frames": ("non_issues", r"- `(encode_frames)` \(`frame_encoder.py", "text"),
    "non_issues.recurrent_packing": ("non_issues", r"`RecurrentTemporalModule` \(`(pack_padded_sequence)`\)", "text"),
    "non_issues.geometric_draw": ("non_issues", r"share (one parameter draw) across all frames of a sequence", "text"),
}


def build_length_grid(sequence_lengths: List[int], frame_slots: int) -> List[List[int]]:
    """
    Draws a padded batch of sequences for the grid elements of the padding scenes: one row per sequence, one column per
    frame slot of the batch, 1 for a real frame and 0 for a padding frame, the real frames first as
    collate_padded_sequences lays them out.

    Args:
        sequence_lengths (List[int]): The real frames of every sequence of the batch.
        frame_slots (int): The frame slots of every row, the longest sequence of the batch.

    Returns:
        List[List[int]]: The rows of the grid.
    """
    return [[1] * sequence_length + [0] * (frame_slots - sequence_length) for sequence_length in sequence_lengths]


def check_template_against_report(facts: Dict[str, Any]) -> None:
    """
    Checks that the template of the task still builds the first GRU layer the report sizes, since the accuracy chapter
    shows the YAML excerpt of the template next to the numbers of the report: the image size halved by every block but
    the last (no max pooling after it), the channels of the last block, the flattening, and the input weights of a
    bidirectional GRU layer of the template's hidden size.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Raises:
        ValueError: If the template and the report disagree.
    """
    template = yaml.safe_load(stream=(find_repository_root() / TEMPLATE_PATH).read_text(encoding="utf-8"))
    convolutions = template["Backbone"]["convolutions"]
    image_size = template["Data"]["image_settings"]["size"]
    hidden_size = template["TemporalModel"]["hidden_size"]

    # The map the report describes comes out of the template's backbone without a last max pooling
    pooled_blocks = len(convolutions) - (0 if template["Backbone"]["last_max_pooling"] else 1)
    template_map_size = image_size // 2 ** pooled_blocks
    last_channels = list(convolutions.values())[-1][1]
    if (len(convolutions), template_map_size, last_channels) != (facts["l1.block_count"], facts["l1.map_size"],
                                                                  facts["l1.channels"]):
        raise ValueError(f"The template gives {len(convolutions)} blocks and a {template_map_size}x{template_map_size}x"
                         f"{last_channels} map, the report {facts['l1.block_count']} blocks and a "
                         f"{facts['l1.map_size']}x{facts['l1.map_size']}x{facts['l1.channels']} map.")

    # The flattened map feeds a bidirectional GRU, whose first layer holds one input matrix per gate and direction
    if template["ClassificationHead"]["global_pooling"] != "flatten" or template["TemporalModel"]["type"] != "gru" or \
            not template["TemporalModel"]["bidirectional"]:
        raise ValueError("The template no longer flattens its frame maps into a bidirectional GRU.")
    recomputed_parameters = GRU_GATE_COUNT * hidden_size * facts["l1.frame_features"] * BIDIRECTIONAL_DIRECTIONS
    if recomputed_parameters != facts["l1.layer_zero_parameters"]:
        raise ValueError(f"A bidirectional GRU of {hidden_size} units on {facts['l1.frame_features']} features holds "
                         f"{recomputed_parameters} input weights in its first layer, the report says "
                         f"{facts['l1.layer_zero_parameters']}.")


def build_navigation_facts() -> Dict[str, Any]:
    """
    Produces the chapter counts, per-chapter finding totals, and positional indices for the on-screen navigation
    headers and agendas of the sequence classification audit video so no storyboard carries hard-coded cardinal counts.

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
        "nav.ch5_topics": NAVIGATION_CHAPTER_5_TOPICS,
    }

    # Add numbered position tokens so agendas and top screen markers interpolate clean integer indices
    for position_index in range(1, NAVIGATION_MAXIMUM_POSITION + 1):
        navigation_facts[f"nav.pos_{position_index}"] = position_index
    return navigation_facts


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts and worked examples from the numbers read: the bars of the parameter count of the
    template, the step-200 accuracies of the recurrent pooling and forget-gate bias probes, the recurrent timings, the
    bars of the normalization timings, the illustrative padded batches of the benchmark, serving and padding scenes,
    and the synchronizations of encode_frames, each checked against the numbers of the report it is recomputed from.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If a recomputed number disagrees with the report: the flattened width, the gains of the probe, its
            baseline, the gradient decay, the slowdowns, the copy of the augmentation or the illustrative batch.
    """
    # The flattened map and the template that builds it
    if facts["l1.channels"] * facts["l1.map_size"] ** 2 != facts["l1.frame_features"]:
        raise ValueError("The flattened map of the report does not give its frame features.")
    check_template_against_report(facts=facts)

    # The gains of the probe are differences of its accuracies, all against the same final-state baseline
    if abs(facts["l3.baseline_accuracy"] - facts["l2.endpoint_accuracy"]) > 1e-6:
        raise ValueError("The forget gate probe and the pooling probe of the report have different baselines.")
    for accuracy_name, gain_name in [("l2.mean_accuracy", "l2.mean_gain"), ("l2.max_accuracy", "l2.max_gain"),
                                     ("l3.forget_accuracy", "l3.forget_gain")]:
        if abs(facts[accuracy_name] - facts["l2.endpoint_accuracy"] - facts[gain_name]) > 1e-4:
            raise ValueError(f"{accuracy_name} minus the baseline does not give {gain_name} in the report.")

    # The gradient decay of a forget gate near one half over the frames of the report
    if not 0.5 < facts["l3.gate_decay"] ** facts["l3.decay_frames"] / float(facts["l3.decay_value"]) < 2.0:
        raise ValueError("The gradient decay of the report does not follow from its gate value and frames.")

    # The slowdowns of the synchronizations, recomputed from the rounded timings of the report
    recurrent_checks = [(facts["p1.recurrent_full"], facts["p1.recurrent_full_slowdown"]),
                        (facts["p1.recurrent_variable"], facts["p1.recurrent_variable_slowdown"])]
    for masked_time, slowdown in recurrent_checks:
        if abs(masked_time / facts["p1.recurrent_maskless"] - 1.0 - slowdown) > 0.002:
            raise ValueError("The recurrent timings of the report do not give its slowdowns.")
    if abs(facts["p1.masked_milliseconds"] - facts["p1.maskless_milliseconds"] - facts["p1.mask_milliseconds"]) > 0.02 \
            or abs(facts["p1.mask_milliseconds"] / facts["p1.maskless_milliseconds"] - facts["p1.mask_slowdown"]) > 5e-4:
        raise ValueError("The encode_frames timings of the report do not give its mask cost.")

    # The float32 copy of the augmented batch by torch.stack, in megabytes
    copy_megabytes = (facts["p2.batch_size"] * facts["p2.frames"] * FRAME_CHANNELS * facts["p2.image_size"] ** 2 *
                      FLOAT32_BYTES / 1e6)
    if round(copy_megabytes) != facts["p2.extra_megabytes"]:
        raise ValueError(f"A float32 batch of the report's shape is {copy_megabytes:.1f} MB, the report says "
                         f"{facts['p2.extra_megabytes']} MB.")

    # The normalization slowdowns, recomputed from the rounded timings of the report
    if abs(facts["p3.fp32_sequence_milliseconds"] / facts["p3.fp32_batch_milliseconds"] - facts["p3.fp32_ratio"]) > 0.05 \
            or abs(facts["p3.bf16_sequence_milliseconds"] / facts["p3.bf16_batch_milliseconds"] -
                   facts["p3.bf16_ratio"]) > 0.05:
        raise ValueError("The normalization timings of the report do not give its slowdowns.")

    # The illustrative benchmark batch must carry the padding share and the extra work of the report's example
    benchmark_slots = max(BENCHMARK_EXAMPLE_LENGTHS)
    benchmark_real_frames = sum(BENCHMARK_EXAMPLE_LENGTHS)
    benchmark_padded_frames = benchmark_slots * len(BENCHMARK_EXAMPLE_LENGTHS)
    if abs(1.0 - benchmark_real_frames / benchmark_padded_frames - facts["b1.padding_share"]) > 1e-6 or \
            benchmark_padded_frames / benchmark_real_frames != facts["b1.work_ratio"]:
        raise ValueError("The illustrative benchmark batch no longer matches the padding example of the report.")

    # The illustrative padding batch: one long sequence among short ones, at the batch size and length of the report
    padding_lengths = [facts["p2.long_frames"]] + [facts["p2.short_frames"]] * (facts["p2.batch_size"] - 1)
    serving_slots = max(SERVING_EXAMPLE_LENGTHS)

    return {
        "l1.gru_gates": GRU_GATE_COUNT,
        "l1.directions": BIDIRECTIONAL_DIRECTIONS,
        "l1.backbone_parameters": facts["l1.backbone_thousand_parameters"] * 1000,
        "l1.synthetic_parameters": facts["l1.synthetic_million_parameters"] * 1_000_000,
        "l1.parameter_bars": [facts["l1.backbone_thousand_parameters"] * 1000, facts["l1.layer_zero_parameters"]],
        "l2.pooling_bars": [facts["l2.endpoint_accuracy"], facts["l2.mean_accuracy"], facts["l2.max_accuracy"]],
        "l3.forget_bars": [facts["l3.baseline_accuracy"], facts["l3.forget_accuracy"]],
        "l2.probe_bars": [facts["l2.endpoint_accuracy"], facts["l3.forget_accuracy"], facts["l2.mean_accuracy"],
                          facts["l2.max_accuracy"]],
        "p1.encoder_mask_synchronizations": facts["p1.more_mask_synchronizations"] + 1,
        "p1.recurrent_bars": [facts["p1.recurrent_maskless"], facts["p1.recurrent_full"],
                              facts["p1.recurrent_variable"]],
        "p2.frame_channels": FRAME_CHANNELS,
        "p2.float32_bytes": FLOAT32_BYTES,
        "p2.padding_grid": build_length_grid(sequence_lengths=padding_lengths, frame_slots=max(padding_lengths)),
        "p3.batch_normalization_bars": [facts["p3.fp32_batch_milliseconds"], facts["p3.bf16_batch_milliseconds"]],
        "p3.sequence_normalization_bars": [facts["p3.fp32_sequence_milliseconds"],
                                           facts["p3.bf16_sequence_milliseconds"]],
        "b1.example_grid": build_length_grid(sequence_lengths=BENCHMARK_EXAMPLE_LENGTHS, frame_slots=benchmark_slots),
        "b1.example_sequence_count": len(BENCHMARK_EXAMPLE_LENGTHS),
        "b1.example_slot_count": benchmark_slots,
        "b1.example_real_frames": benchmark_real_frames,
        "b1.example_padded_frames": benchmark_padded_frames,
        "b3.example_grid": build_length_grid(sequence_lengths=SERVING_EXAMPLE_LENGTHS, frame_slots=serving_slots),
        "b3.example_real_frames": sum(SERVING_EXAMPLE_LENGTHS),
        "b3.example_padded_frames": serving_slots * len(SERVING_EXAMPLE_LENGTHS),
    }


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the sequence classification audit video from its report and appends the navigation counts; the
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
