"""
Facts of the frame selection audit video (audit_tutorials/storyboards/12_frame_selection), read from
documentation/task_audit/frame_selection.md by the shared reader audit_reader.py: the scorecard of the report, the
severity and status of every finding, the navigation counts of the chapters and agendas, and every number the chapters
quote (the near-zero selection loss of the worked example, the FrameSelector ablation of the selection loss and of the
class weighting, the clipping regime of the Hungarian decoder, the example of the greedy completion, the smaller metric
and Triton items, and the synchronizations of a training step and of the evaluation loop), each read from the section
of its finding so that a changed report changes the video, or stops the build when a number is gone. A few facts are
checked against the repository the report describes (the floor of the decoder, the augmentation probabilities of the
template). Started by audit_tutorials/figures/make_figures.py, which writes the facts to facts.json for the storyboards.
"""

import ast
import json
import math

from pathlib import Path
from typing import Any, Dict, List

import yaml

from audit_tutorials.figures.audit_reader import build_series_facts
from tutorial_builder.figure_context import find_repository_root

# Report of the series, in the folder of the audit reports given as the experiments folder of the build
REPORT_NAME = "frame_selection.md"

# Files of the repository whose values the facts are checked against: the template whose augmentation the
# accuracy chapter shows, and the decoding module whose probability floor the bugs chapter explains
TEMPLATE_PATH = Path("vision_training/configurations/frame_selection/configuration_example.yaml")
DECODING_MODULE_PATH = Path("vision_training/models/sequence/frame_selection_decoding.py")

# Largest difference allowed between a value recomputed here and the value the report writes with its rounding
ROUNDING_TOLERANCE = 1e-4

# Curve of the Hungarian gain of a confident frame: the step between two drawn logit margins, and between two ticks
GAIN_CURVE_MARGIN_STEP = 0.5
GAIN_CURVE_TICK_STEP = 10

# Structural navigation counts of the five-chapter frame selection audit series
NAVIGATION_CHAPTER_COUNT = 5
NAVIGATION_STORY_STEPS = 5
NAVIGATION_CHAPTER_2_PRIORITY = 4
NAVIGATION_CHAPTER_2_SMALLER = 3
NAVIGATION_CHAPTER_3_PRIORITY = 3
NAVIGATION_CHAPTER_3_SMALLER = 1
NAVIGATION_CHAPTER_4_METRICS_PRIORITY = 2
NAVIGATION_CHAPTER_4_METRICS_SMALLER = 2
NAVIGATION_CHAPTER_4_SPEED_PRIORITY = 2
NAVIGATION_CHAPTER_4_SPEED_SMALLER = 2
NAVIGATION_CHAPTER_5_TOPICS = 4
NAVIGATION_MAXIMUM_POSITION = 8

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'overview:<ID>' or
# 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 measurements, from the introduction of the report
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.first_measurement_date": ("report", r"on NVIDIA GB10 \(`([0-9-]+)`–`[0-9-]+`\)", "text"),
    "audit.last_measurement_date": ("report", r"on NVIDIA GB10 \(`[0-9-]+`–`([0-9-]+)`\)", "text"),

    # The worked example of the selection loss on raw logits: two frames, three classes
    "l1.example_logits": ("L1", r"For `z = (\[\[\[[^`]*\]\]\])`", "text"),
    "l1.example_unselected_class": ("L1", r"\(class ([0-9]+) = unselected", "integer"),
    "l1.example_wanted_class": ("L1", r"class ([0-9]+) = wanted", "integer"),
    "l1.example_true_frame": ("L1", r"true frame = ([0-9]+)\)", "integer"),
    "l1.example_true_probability": ("L1", r"frame 0 has \$p\(0, A\) = ([0-9.]+)\$", "number"),
    "l1.example_other_probability": ("L1", r"frame 1 has \$p\(1, A\) = ([0-9.]+)\$", "number"),
    "l1.example_true_gain": ("L1", r"and Hungarian gain `(-[0-9.]+)`", "number"),
    "l1.example_other_gain": ("L1", r"and gain `(\+[0-9.]+)`", "number"),
    "l1.example_loss": ("L1", r"evaluates to \*\*`([0-9.]+)`\*\*", "number"),
    "l1.example_accuracy": ("L1", r"\(`([0-9.]+) %` accuracy\)", "percent"),

    # Setup of the FrameSelector ablation on the GB10
    "l1.model": ("L1", r"Ablation \(([A-Za-z+ ]+), `[0-9]+×", "text"),
    "l1.image_size": ("L1", r"BiGRU, `([0-9]+)×[0-9]+` real", "integer"),
    "l1.data_name": ("L1", r"` real `([a-z_]+)`, ", "text"),
    "l1.train_sequences": ("L1", r"`, ([0-9][0-9 ]*) train / ", "integer"),
    "l1.test_sequences": ("L1", r" train / ([0-9][0-9 ]*) test sequences", "integer"),
    "l1.steps": ("L1", r"test sequences, ([0-9][0-9 ]*) cosine steps", "integer"),
    "l1.batch_size": ("L1", r"cosine steps, `B=([0-9]+)`", "integer"),
    "l1.seed": ("L1", r"`B=[0-9]+`, seed ([0-9]+)", "integer"),

    # The earlier, shorter probe of the same question, quoted in the status of the finding
    "l1.probe_steps": ("L1", r"earlier synthetic ([0-9]+)-step probe", "integer"),
    "l1.probe_gain": ("L1", r"-step probe `(\+[0-9.]+)` pts", "points"),
    "l1.probe_log_odds": ("L1", r"Hungarian log-odds `([0-9.]+) %` vs repo", "percent"),
    "l1.probe_repo": ("L1", r"vs repo `CE \+ raw logits` `([0-9.]+) %`", "percent"),
    "l1.probe_log_softmax": ("L1", r"refuted\*\* at `([0-9.]+) %`", "percent"),

    # The current loss (per-frame loss plus the selection loss on raw logits)
    "f1.early_step": ("L1", r"`F1` repo \(`CE \+ raw logits`\): step ([0-9]+) `", "integer"),
    "f1.step400": ("L1", r"`F1` repo \(`CE \+ raw logits`\): step [0-9]+ `([0-9.]+) %`", "percent"),
    "f1.step400_exact": ("L1", r"`F1` repo \(`CE \+ raw logits`\): step [0-9]+ `[0-9.]+ %` \(`([0-9.]+) %` exact\)",
                         "percent"),
    "f1.final_step": ("L1", r"`F1` repo[^\n]*?, step ([0-9]+) \*\*`", "integer"),
    "f1.hungarian": ("L1", r"`F1` repo[^\n]*?step [0-9]+ \*\*`([0-9.]+) %` H_acc", "percent"),
    "f1.exact": ("L1", r"`F1` repo[^\n]*?H_acc \(`([0-9.]+) %` exact seq", "percent"),
    "f1.greedy": ("L1", r"`F1` repo[^\n]*?exact seq, `([0-9.]+) %` G_acc", "percent"),

    # The refuted variant: the selection loss on a log softmax of the logits
    "f4.step400": ("L1", r"`F4`[^\n]*?REFUTED\*\*\): step [0-9]+ `([0-9.]+) %`", "percent"),
    "f4.step400_exact": ("L1", r"`F4`[^\n]*?REFUTED\*\*\): step [0-9]+ `[0-9.]+ %` \(`([0-9.]+) %` exact\)", "percent"),
    "f4.hungarian": ("L1", r"`F4`[^\n]*?step [0-9]+ \*\*`([0-9.]+) %` H_acc", "percent"),
    "f4.exact": ("L1", r"`F4`[^\n]*?H_acc \(`([0-9.]+) %` exact — worse", "percent"),

    # The per-frame loss plus the selection loss on the Hungarian log-odds
    "f2.step800": ("L1", r"`F2`[^\n]*?step 800 `([0-9.]+) %`", "percent"),
    "f2.step800_exact": ("L1", r"`F2`[^\n]*?step 800 `[0-9.]+ %` \(`([0-9.]+) %` exact\)", "percent"),
    "f2.hungarian": ("L1", r"`F2`[^\n]*?step 1200 \*\*`([0-9.]+) %` H_acc", "percent"),
    "f2.hungarian_gain": ("L1", r"`F2`[^\n]*?H_acc \(`(\+[0-9.]+)` point;", "points"),
    "f2.exact": ("L1", r"`F2`[^\n]*?point; `([0-9.]+) %` exact", "percent"),
    "f2.exact_gain": ("L1", r"`F2`[^\n]*?%` exact `(\+[0-9.]+)` points\)", "points"),

    # The selection loss on the Hungarian log-odds alone
    "f5.step400": ("L1", r"`F5`[^\n]*?\): step [0-9]+ `([0-9.]+) %`", "percent"),
    "f5.step400_gain": ("L1", r"`F5`[^\n]*?\): step [0-9]+ `[0-9.]+ %` \(`(\+[0-9.]+)` points\)", "points"),
    "f5.hungarian": ("L1", r"`F5`[^\n]*?step [0-9]+ \*\*`([0-9.]+) %` H_acc", "percent"),
    "f5.hungarian_gain": ("L1", r"`F5`[^\n]*?H_acc \(`(\+[0-9.]+)` points;", "points"),
    "f5.exact": ("L1", r"`F5`[^\n]*?points; `([0-9.]+) %` exact", "percent"),
    "f5.exact_gain": ("L1", r"`F5`[^\n]*?%` exact `(\+[0-9.]+)` points;", "points"),
    "f5.greedy": ("L1", r"`F5`[^\n]*?`([0-9.]+) %` G_acc", "percent"),

    # A balanced per-frame loss plus the selection loss on the Hungarian log-odds
    "f3.step400": ("L1", r"\*\*`F3`[^\n]*?step [0-9]+ \*\*`([0-9.]+) %`", "percent"),
    "f3.step400_gain": ("L1", r"\*\*`F3`[^\n]*?step [0-9]+ \*\*`[0-9.]+ %` \(`(\+[0-9.]+)` points;", "points"),
    "f3.step400_exact": ("L1", r"\*\*`F3`[^\n]*?points; `([0-9.]+) %` exact `\+", "percent"),
    "f3.step400_exact_gain": ("L1", r"\*\*`F3`[^\n]*?%` exact `(\+[0-9.]+)` points!", "points"),
    "f3.hungarian": ("L1", r"\*\*`F3`[^\n]*?step [0-9]+ \*\*`([0-9.]+) %` H_acc", "percent"),
    "f3.hungarian_gain": ("L1", r"\*\*`F3`[^\n]*?H_acc \(`(\+[0-9.]+)` points;", "points"),
    "f3.exact": ("L1", r"\*\*`F3`[^\n]*?`([0-9.]+) %` exact seq", "percent"),
    "f3.exact_gain": ("L1", r"\*\*`F3`[^\n]*?exact seq `(\+[0-9.]+)` points", "points"),
    "f3.repo_sequence_error": ("L1", r"in half from `([0-9.]+) %`", "percent"),
    "f3.sequence_error": ("L1", r"in half from `[0-9.]+ %` to `([0-9.]+) %`", "percent"),

    # The frames of a sequence that stay unselected, and the measured gain of the balanced loss over the log-odds alone
    "l2.sequence_frames": ("L2", r"In a ([0-9]+)-frame sequence", "integer"),
    "l2.wanted_classes": ("L2", r"sequence with ([0-9]+) wanted classes", "integer"),
    "l2.frames_per_class": ("L2", r"and `frames_per_class = ([0-9]+)`", "integer"),
    "l2.background_share": ("L2", r"`([0-9.]+) %` of frames are `unselected`", "percent"),
    "l2.weight_saving_iterations": ("L2", r"`weight_saving_iterations` \(every ([0-9 ]+) steps\)", "integer"),
    "l2.exact_gain_over_log_odds": ("L2", r"and `(\+[0-9.]+)` pts exact seq over log-odds-only", "points"),

    # The augmentation probabilities of the template, as the report writes them, and the share of each side the crop
    # can cut
    "l3.flip_probability": ("L3", r"Enables `random_left_right_flip` \(`p = ([0-9.]+)`\)", "number"),
    "l3.crop_probability": ("L3", r"enables `random_crop` \(`p = ([0-9.]+)`", "number"),
    "l3.crop_cut": ("L3", r"cutting ([0-9]+) % off borders", "percent"),

    # The clipping regime of the Hungarian decoder and the converged checkpoint where it did not trigger
    "b3.fp32_margin": ("B3", r"triggers when `\|Δz\| > ([0-9.]+)` in FP32", "number"),
    "b3.fp16_low": ("B3", r"`> ([0-9]+)–[0-9]+` in FP16", "integer"),
    "b3.fp16_high": ("B3", r"`> [0-9]+–([0-9]+)` in FP16", "integer"),
    "b3.saturated_gain": ("B3", r"saturate identically to `\+([0-9.]+)`", "number"),
    "b3.converged_iteration": ("B3", r"on converged `Iteration_([0-9]+)` synthetic", "integer"),
    "b3.maximum_logit": ("B3", r"`max\|logit\| = ([0-9.]+) <", "number"),
    "b3.hungarian_tie": ("B3", r"all Hungarian variants tied at `([0-9.]+) %`", "percent"),
    "b3.exact_tie": ("B3", r"all Hungarian variants tied at `[0-9.]+ %` / `([0-9.]+) %` exact", "percent"),

    # The example of the greedy completion, and the converged checkpoint where under-selection rarely triggered
    "b4.first_class_probability": ("B4", r"`p\(f, c0\) = ([0-9.]+)`", "number"),
    "b4.second_class_probability": ("B4", r"`p\(f, c1\) = ([0-9.]+)`", "number"),
    "b4.unselected_probability": ("B4", r"`p\(f, u\) = ([0-9.]+)`", "number"),
    "b4.greedy_tie": ("B4", r"tied at `([0-9.]+) %` / `[0-9.]+ %` exact", "percent"),
    "b4.exact_tie": ("B4", r"tied at `[0-9.]+ %` / `([0-9.]+) %` exact", "percent"),

    # The PyTorch version on which the causal Transformer with a padding mask was verified free of NaN
    "b5.pytorch_version": ("B5", r"on PyTorch ([0-9.]+\+cu[0-9]+) GB10", "text"),
    "b5.pytorch_short": ("B5", r"on PyTorch ([0-9]+\.[0-9]+)\.[0-9]+\+cu[0-9]+ GB10", "text"),

    # The precision the deployed thresholds promise, and the smaller metric distances
    "m1.target_precision": ("M1", r"production precision to drop below `([0-9.]+) %`", "percent"),
    "m3.adjacent_shift": ("M3", r"penalizes a `±([0-9]+)`-frame shift", "integer"),
    "m3.far_error": ("M3", r"identically to a ([0-9]+)-frame error", "integer"),

    # Synchronizations of a training step, and their measured cost
    "p1.maximum_synchronizations": ("P1", r"### P1\. Up to ([0-9]+) mid-forward", "integer"),
    "p1.encoder_synchronizations": ("P1", r"executes ([0-9]+) `nonzero\(\)` syncs in `encode_frames`", "integer"),
    "p1.recurrent_synchronizations": ("P1", r"([0-9]+) `\.sum\(dim=1\)\.cpu\(\)` sync in", "integer"),
    "p1.head_synchronizations": ("P1", r"and ([0-9]+) more `nonzero\(\)` syncs", "integer"),
    "p1.recurrent_slowdown_low": ("P1", r"`\.cpu\(\)` sync adds `\+([0-9.]+)–[0-9.]+ %`", "percent"),
    "p1.recurrent_slowdown_high": ("P1", r"`\.cpu\(\)` sync adds `\+[0-9.]+–([0-9.]+) %`", "percent"),
    "p1.mask_milliseconds": ("P1", r"mask adds `\+([0-9.]+) ms`", "number"),
    "p1.mask_slowdown": ("P1", r"mask adds `\+[0-9.]+ ms` / `\+([0-9.]+) %`", "percent"),

    # Synchronizations and memory of the evaluation loop, and Triton backend concurrency
    "p2.synchronizations_per_sequence": ("P2", r"doing `([0-9]+) \* B` per-sequence", "integer"),
    "p2.memory_factor": ("P2", r"\(([0-9]+)× RAM vs `float32`\)", "integer"),
    "p3.triton_cpu_count": ("P3", r"Hardcodes `KIND_CPU count: ([0-9]+)`", "integer"),
}

# The same results as the overview table writes them, checked equal to those of the finding sections
OVERVIEW_PATTERNS = {
    "overview.l1_hungarian_before": ("overview:L1", r"\*\*`([0-9.]+) % -> [0-9.]+ %` H_acc", "percent"),
    "overview.l1_hungarian_after": ("overview:L1", r"\*\*`[0-9.]+ % -> ([0-9.]+) %` H_acc", "percent"),
    "overview.l1_exact_before": ("overview:L1", r"\*\*`([0-9.]+) % -> [0-9.]+ %` exact seq", "percent"),
    "overview.l1_exact_after": ("overview:L1", r"\*\*`[0-9.]+ % -> ([0-9.]+) %` exact seq", "percent"),
    "overview.l2_step400_gain": ("overview:L2", r"step-400 H_acc \*\*`(\+[0-9.]+)` pts\*\*", "points"),
    "overview.l1_image_size": ("overview:L1", r"Real `FrameSelector` \(`([0-9]+) px`", "integer"),
}


def compute_softmax(values: List[float]) -> List[float]:
    """
    Computes the softmax of the logits of one frame, to recompute the per-frame probabilities of the worked example of
    the selection loss from its logits rather than trusting the rounded values of the report.

    Args:
        values (List[float]): The logits of one frame, one per class.

    Returns:
        List[float]: The probability of every class.
    """
    largest = max(values)
    exponentials = [math.exp(value - largest) for value in values]
    return [exponential / sum(exponentials) for exponential in exponentials]


def recompute_selection_example(logits: List[List[float]], wanted_class: int, unselected_class: int,
                                true_frame: int) -> Dict[str, Any]:
    """
    Recomputes the worked example of the selection loss on raw logits that the accuracy chapter draws: the selection
    loss of compute_frame_selection_loss (the softmax of the wanted logit over the frames, read at the true frame), the
    per-frame probability of the wanted class and the Hungarian gain (wanted logit minus unselected logit) of every
    frame, and the frame every decoder picks, the one with the largest gain.

    Args:
        logits (List[List[float]]): The [T, K] logits of the frames of the one sequence of the example.
        wanted_class (int): The class index of the wanted class.
        unselected_class (int): The class index of the unselected class.
        true_frame (int): The index of the true frame of the wanted class.

    Returns:
        Dict[str, Any]: The 'loss', the per-frame 'probabilities' and 'gains' of the wanted class, and the
            'picked_frame'.
    """
    # Softmax of the wanted logit over the frames, as the selection loss of the repository takes it
    over_frames = compute_softmax(values=[frame_logits[wanted_class] for frame_logits in logits])
    loss = -math.log(over_frames[true_frame])

    # Softmax over the classes of every frame and log-odds against the unselected class, as the decoders read them
    probabilities = [compute_softmax(values=frame_logits)[wanted_class] for frame_logits in logits]
    gains = [frame_logits[wanted_class] - frame_logits[unselected_class] for frame_logits in logits]
    picked_frame = gains.index(max(gains))
    return {"loss": loss, "probabilities": probabilities, "gains": gains, "picked_frame": picked_frame}


def compute_clipped_gain_curve(minimum_probability: float, largest_margin: float,
                               margin_step: float) -> List[List[float]]:
    """
    Computes the Hungarian gain decode_hungarian_selection gives a confident frame, for the curve of the bugs chapter:
    a frame holding only a wanted class and the unselected class, whose logit margin z_class - z_unselected grows, has
    the probabilities sigmoid(margin) and sigmoid(-margin), which the decoder clips at its floor before the logarithm,
    so that its gain follows the margin until the unselected probability falls under the floor, then stays flat.

    Args:
        minimum_probability (float): The floor of the decoder, MINIMUM_PROBABILITY of frame_selection_decoding.py.
        largest_margin (float): The largest logit margin drawn.
        margin_step (float): The step between two drawn margins.

    Returns:
        List[List[float]]: The [margin, gain] points of the curve.
    """
    points = []
    for step_index in range(int(round(largest_margin / margin_step)) + 1):
        margin = step_index * margin_step
        # Probabilities of the wanted and the unselected class, clipped at the floor as the decoder does
        wanted_probability = 1.0 / (1.0 + math.exp(-margin))
        unselected_probability = 1.0 / (1.0 + math.exp(margin))
        gain = (math.log(max(wanted_probability, minimum_probability)) -
                math.log(max(unselected_probability, minimum_probability)))
        points.append([margin, round(gain, 4)])
    return points


def read_module_constant(module_path: Path, constant_name: str) -> Any:
    """
    Reads a literal constant of a Python module of the repository without importing it, so that the figure script
    checks the value the report reasons about (the probability floor of the Hungarian decoder) against the code.

    Args:
        module_path (Path): The Python module.
        constant_name (str): The name of the constant, assigned at the top level of the module.

    Returns:
        Any: The value of its last assignment.

    Raises:
        KeyError: If the module assigns no such constant.
    """
    # Top-level assignments of the constant, read as literals in the order of the module
    module_tree = ast.parse(source=module_path.read_text(encoding="utf-8"))
    values = [ast.literal_eval(node_or_string=node.value) for node in module_tree.body
              if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == constant_name
                                                       for target in node.targets)]
    if not values:
        raise KeyError(f"{module_path} assigns no constant {constant_name}.")
    return values[-1]


def check_close(name: str, recomputed: float, reported: float, tolerance: float) -> None:
    """
    Stops the figure script when a value recomputed from other facts disagrees with the value the report writes, so
    that a chart never shows bars that contradict the text of the report.

    Args:
        name (str): What the value is, for the message.
        recomputed (float): The value recomputed here.
        reported (float): The value of the report.
        tolerance (float): The largest difference allowed, the rounding of the report.

    Raises:
        ValueError: If the values differ by more than the tolerance.
    """
    if abs(recomputed - reported) > tolerance:
        raise ValueError(f"{name}: recomputed {recomputed}, the report writes {reported}.")


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts and worked examples from the numbers read: the logits grid of the selection loss
    example with its recomputed loss, probabilities and gains, the error bars of the ablation, the step-400 bars, the
    frames of the imbalance example, and the gains recomputed from the accuracies, each checked against the numbers
    the report writes.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If a recomputed loss, probability, gain, error or count disagrees with the report.
    """
    # The worked example: the loss and the gains recomputed from its logits
    example_logits = json.loads(s=facts["l1.example_logits"])[0]
    if len(example_logits) != 2:
        raise ValueError(f"The worked example of the selection loss has {len(example_logits)} frames, the chapter "
                         f"draws a true frame and another frame.")
    example = recompute_selection_example(logits=example_logits, wanted_class=facts["l1.example_wanted_class"],
                                          unselected_class=facts["l1.example_unselected_class"],
                                          true_frame=facts["l1.example_true_frame"])
    check_close(name="Selection loss of the example", recomputed=example["loss"], reported=facts["l1.example_loss"],
                tolerance=5e-7)
    check_close(name="Gain of the true frame", recomputed=example["gains"][0], reported=facts["l1.example_true_gain"],
                tolerance=0.0)
    check_close(name="Gain of the other frame", recomputed=example["gains"][1],
                reported=facts["l1.example_other_gain"], tolerance=0.0)
    # The report writes the probabilities with three decimals; they agree with the softmax to two decimals
    for frame_index, name in enumerate(["l1.example_true_probability", "l1.example_other_probability"]):
        if round(example["probabilities"][frame_index], 2) != round(facts[name], 2):
            raise ValueError(f"The softmax of frame {frame_index} gives {example['probabilities'][frame_index]:.4f}, "
                             f"the report writes {facts[name]}.")
    if example["picked_frame"] == facts["l1.example_true_frame"] or facts["l1.example_accuracy"] != 0.0:
        raise ValueError("The decoders of the example should pick the wrong frame, at an accuracy of 0 %.")

    # The gains of the ablation, recomputed from its accuracies and checked against the gains the report writes
    gain_checks = [("f2.hungarian_gain", facts["f2.hungarian"] - facts["f1.hungarian"]),
                   ("f2.exact_gain", facts["f2.exact"] - facts["f1.exact"]),
                   ("f5.step400_gain", facts["f5.step400"] - facts["f1.step400"]),
                   ("f5.hungarian_gain", facts["f5.hungarian"] - facts["f1.hungarian"]),
                   ("f5.exact_gain", facts["f5.exact"] - facts["f1.exact"]),
                   ("f3.step400_gain", facts["f3.step400"] - facts["f1.step400"]),
                   ("f3.step400_exact_gain", facts["f3.step400_exact"] - facts["f1.step400_exact"]),
                   ("f3.hungarian_gain", facts["f3.hungarian"] - facts["f1.hungarian"]),
                   ("f3.exact_gain", facts["f3.exact"] - facts["f1.exact"]),
                   ("l2.exact_gain_over_log_odds", facts["f3.exact"] - facts["f5.exact"]),
                   ("l1.probe_gain", facts["l1.probe_log_odds"] - facts["l1.probe_repo"])]
    for name, recomputed in gain_checks:
        check_close(name=name, recomputed=recomputed, reported=facts[name], tolerance=ROUNDING_TOLERANCE)
    check_close(name="Sequence error of the current loss", recomputed=1.0 - facts["f1.exact"],
                reported=facts["f3.repo_sequence_error"], tolerance=ROUNDING_TOLERANCE)
    check_close(name="Sequence error of the balanced loss with the log-odds", recomputed=1.0 - facts["f3.exact"],
                reported=facts["f3.sequence_error"], tolerance=ROUNDING_TOLERANCE)

    # The overview table and the finding sections must quote the same results
    overview_checks = [("overview.l1_hungarian_before", "f1.hungarian"),
                       ("overview.l1_hungarian_after", "f3.hungarian"),
                       ("overview.l1_exact_before", "f1.exact"), ("overview.l1_exact_after", "f3.exact"),
                       ("overview.l2_step400_gain", "f3.step400_gain"), ("overview.l1_image_size", "l1.image_size")]
    for overview_name, section_name in overview_checks:
        check_close(name=overview_name, recomputed=facts[overview_name], reported=facts[section_name], tolerance=0.0)

    # The variants of the ablation, in the order of the chart: the current loss, the refuted one, then the fixes
    variant_hungarian = [facts["f1.hungarian"], facts["f4.hungarian"], facts["f2.hungarian"], facts["f5.hungarian"],
                         facts["f3.hungarian"]]
    variant_exact = [facts["f1.exact"], facts["f4.exact"], facts["f2.exact"], facts["f5.exact"], facts["f3.exact"]]
    hungarian_errors = [round(1.0 - accuracy, 4) for accuracy in variant_hungarian]
    sequence_errors = [round(1.0 - accuracy, 4) for accuracy in variant_exact]

    # The frames of the imbalance example: the wanted frames among the unselected ones
    wanted_frames = facts["l2.wanted_classes"] * facts["l2.frames_per_class"]
    unselected_frames = facts["l2.sequence_frames"] - wanted_frames
    check_close(name="Unselected share of the imbalance example",
                recomputed=1.0 - wanted_frames / facts["l2.sequence_frames"], reported=facts["l2.background_share"],
                tolerance=ROUNDING_TOLERANCE)
    spacing = facts["l2.sequence_frames"] // (wanted_frames + 1)
    wanted_positions = {spacing * (position_index + 1) for position_index in range(wanted_frames)}
    frame_grid = [[1 if frame_index in wanted_positions else 0 for frame_index in range(facts["l2.sequence_frames"])]]

    # The synchronizations of a training step: all of them with batch normalization in the head
    total_synchronizations = (facts["p1.encoder_synchronizations"] + facts["p1.recurrent_synchronizations"] +
                              facts["p1.head_synchronizations"])
    if total_synchronizations != facts["p1.maximum_synchronizations"]:
        raise ValueError(f"The synchronizations of P1 add up to {total_synchronizations}, the report writes "
                         f"{facts['p1.maximum_synchronizations']}.")

    return {
        "l1.example_logits_grid": example_logits,
        "l1.example_true_wanted_logit": example_logits[facts["l1.example_true_frame"]][
            facts["l1.example_wanted_class"]],
        "l1.example_true_unselected_logit": example_logits[facts["l1.example_true_frame"]][
            facts["l1.example_unselected_class"]],
        "l1.example_other_wanted_logit": example_logits[1 - facts["l1.example_true_frame"]][
            facts["l1.example_wanted_class"]],
        "l1.example_other_unselected_logit": example_logits[1 - facts["l1.example_true_frame"]][
            facts["l1.example_unselected_class"]],
        "l1.example_true_probability_rounded": round(example["probabilities"][0], 2),
        "l1.example_other_probability_rounded": round(example["probabilities"][1], 2),
        "l1.example_true_gain_rounded": round(example["gains"][0]),
        "l1.example_other_gain_rounded": round(example["gains"][1]),
        "l1.variant_count": len(variant_hungarian),
        "l1.hungarian_errors": hungarian_errors,
        "l1.sequence_errors": sequence_errors,
        "l1.hungarian_error_labels": [f"{error * 100:.2f} %" for error in hungarian_errors],
        "l1.sequence_error_labels": [f"{error * 100:.2f} %" for error in sequence_errors],
        "l1.step400_bars": [facts["f4.step400"], facts["f1.step400"], facts["f5.step400"], facts["f3.step400"]],
        "l1.step400_labels": [f"{accuracy * 100:.2f} %" for accuracy in [facts["f4.step400"], facts["f1.step400"],
                                                                          facts["f5.step400"], facts["f3.step400"]]],
        "l2.wanted_frames": wanted_frames,
        "l2.unselected_frames": unselected_frames,
        "l2.frame_grid": frame_grid,
        "b4.probability_bars": [facts["b4.first_class_probability"], facts["b4.second_class_probability"],
                                facts["b4.unselected_probability"]],
        "p2.double_synchronizations_per_sequence": 2 * facts["p2.synchronizations_per_sequence"],
    }


def check_repository_values(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Checks the facts the report states about the repository against the files themselves, and builds the facts the
    narration derives from them: the probability floor of the Hungarian decoder gives the saturated gain of the report,
    the augmentation probabilities of the template are those the report quotes, and a type only fires once its
    sequence is augmented, which gives the share of the training sequences flipped and cropped.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The flip and crop shares of the training sequences, the synchronizations of a training step
            of the template, whose head has no batch normalization unless its configuration asks for it, and the
            exact and clipped gain curves of a confident frame with their range and ticks.

    Raises:
        ValueError: If the floor, the probabilities or the test interval of the repository differ from the report,
            or if the clipped gain does not end at the saturated gain of the report.
    """
    repository_root = find_repository_root()

    # The saturated gain of the report is the logarithm of the probability floor of the decoder
    minimum_probability = read_module_constant(module_path=repository_root / DECODING_MODULE_PATH,
                                               constant_name="MINIMUM_PROBABILITY")
    check_close(name="Saturated Hungarian gain", recomputed=-math.log(minimum_probability),
                reported=facts["b3.saturated_gain"], tolerance=5e-4)
    if round(-math.log(minimum_probability), 1) != facts["b3.fp32_margin"]:
        raise ValueError(f"The floor {minimum_probability} gives a margin of {-math.log(minimum_probability):.2f}, the "
                         f"report writes {facts['b3.fp32_margin']}.")

    # The augmentation of the template: every type fires with its own probability once the sequence is augmented
    template = yaml.safe_load(stream=(repository_root / TEMPLATE_PATH).read_text(encoding="utf-8"))
    augmentation = template["Data"]["data_augmentation"]
    flip_probability = augmentation["types"]["random_left_right_flip"]["probability"]
    crop_probability = augmentation["types"]["random_crop"]["probability"]
    if (flip_probability, crop_probability) != (facts["l3.flip_probability"], facts["l3.crop_probability"]):
        raise ValueError(f"The template flips with {flip_probability} and crops with {crop_probability}, the report "
                         f"writes {facts['l3.flip_probability']} and {facts['l3.crop_probability']}.")
    if template["ExperimentConfiguration"]["weight_saving_iterations"] != facts["l2.weight_saving_iterations"]:
        raise ValueError("The test interval of the template differs from the one the report quotes.")

    # The head adds its synchronizations only with batch normalization in its hidden layer
    head_normalization = template["ClassificationHead"]["fully_connected_normalization"]
    template_synchronizations = facts["p1.encoder_synchronizations"] + facts["p1.recurrent_synchronizations"] + (
        facts["p1.head_synchronizations"] if head_normalization == "batch" else 0)

    # Gain of a confident frame against its logit margin, exact and as the decoder computes it with its floor, drawn
    # past the margin of the report so that the flat part shows, with the ticks of both axes
    largest_margin = GAIN_CURVE_TICK_STEP * math.ceil(facts["b3.fp32_margin"] / GAIN_CURVE_TICK_STEP + 1)
    clipped_curve = compute_clipped_gain_curve(minimum_probability=minimum_probability, largest_margin=largest_margin,
                                               margin_step=GAIN_CURVE_MARGIN_STEP)
    if abs(clipped_curve[-1][1] - facts["b3.saturated_gain"]) > 5e-3:
        raise ValueError(f"The clipped gain of the curve ends at {clipped_curve[-1][1]}, the report writes "
                         f"{facts['b3.saturated_gain']}.")
    tick_values = [GAIN_CURVE_TICK_STEP * tick_index
                   for tick_index in range(int(largest_margin / GAIN_CURVE_TICK_STEP) + 1)]
    gain_ticks = [{"value": value, "label": f"{value:g}"} for value in tick_values]
    return {"l3.flip_share": round(augmentation["probability"] * flip_probability, 4),
            "l3.crop_share": round(augmentation["probability"] * crop_probability, 4),
            "p1.template_synchronizations": template_synchronizations,
            "b3.clipped_gain_curve": clipped_curve,
            "b3.exact_gain_curve": [[margin, margin] for margin, _ in clipped_curve],
            "b3.gain_range": [0, largest_margin], "b3.gain_ticks": gain_ticks}


def build_navigation_facts() -> Dict[str, Any]:
    """
    Produces the chapter counts, per-chapter finding totals, and positional indices for the on-screen navigation
    headers, agendas, and top screen markers of the frame selection audit video so no storyboard carries hard-coded
    cardinal counts.

    Returns:
        Dict[str, Any]: Navigation facts keyed under 'nav.*'.
    """
    chapter_4_metrics_total = NAVIGATION_CHAPTER_4_METRICS_PRIORITY + NAVIGATION_CHAPTER_4_METRICS_SMALLER
    chapter_4_speed_total = NAVIGATION_CHAPTER_4_SPEED_PRIORITY + NAVIGATION_CHAPTER_4_SPEED_SMALLER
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
        "nav.ch4_metrics_total": chapter_4_metrics_total,
        "nav.ch4_speed_priority": NAVIGATION_CHAPTER_4_SPEED_PRIORITY,
        "nav.ch4_speed_smaller": NAVIGATION_CHAPTER_4_SPEED_SMALLER,
        "nav.ch4_speed_total": chapter_4_speed_total,
        "nav.ch4_total": chapter_4_metrics_total + chapter_4_speed_total,
        "nav.ch5_topics": NAVIGATION_CHAPTER_5_TOPICS,
    }

    # Add numbered position tokens so agendas and top screen markers interpolate clean integer indices
    for position_index in range(1, NAVIGATION_MAXIMUM_POSITION + 1):
        navigation_facts[f"nav.pos_{position_index}"] = position_index
    return navigation_facts


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the frame selection audit video from its report, checks those the report states about the
    repository against its files, validates navigation counts against the scorecard, and returns them; the video has
    no image figure, its charts being drawn by the diagram elements of the storyboards from these facts.

    Args:
        output_folder (Path): The figures folder of the series in the cache (facts.json is written there by the runner).
        experiments_folder (Path): The folder of the audit reports, documentation/task_audit.
        force (bool): Unused, nothing being cached.

    Returns:
        Dict[str, Any]: The facts of the series.

    Raises:
        ValueError: If the scorecard counts of the report drift away from the navigation counts of the chapters.
    """
    facts = build_series_facts(report_path=experiments_folder / REPORT_NAME,
                               fact_patterns={**FACT_PATTERNS, **OVERVIEW_PATTERNS}, derive_facts=derive_facts)
    facts.update(check_repository_values(facts=facts))
    navigation_facts = build_navigation_facts()

    # Confirm the storyboard navigation counts match the scorecard counts of the report
    expected_counts = [("scorecard.bugs", navigation_facts["nav.ch2_priority"]),
                       ("scorecard.bugs_grouped", navigation_facts["nav.ch2_smaller"]),
                       ("scorecard.accuracy", navigation_facts["nav.ch3_priority"]),
                       ("scorecard.accuracy_grouped", navigation_facts["nav.ch3_smaller"]),
                       ("scorecard.metrics", navigation_facts["nav.ch4_metrics_priority"]),
                       ("scorecard.metrics_grouped", navigation_facts["nav.ch4_metrics_smaller"]),
                       ("scorecard.speed", navigation_facts["nav.ch4_speed_priority"]),
                       ("scorecard.speed_grouped", navigation_facts["nav.ch4_speed_smaller"])]
    for scorecard_key, expected_count in expected_counts:
        if facts[scorecard_key] != expected_count:
            raise ValueError(f"{scorecard_key} is {facts[scorecard_key]}, expected {expected_count} for navigation.")

    facts.update(navigation_facts)
    return facts
