"""
Facts of the two image classification audit videos (audit_tutorials/storyboards/01_classification and
02_classification_part_2), read from documentation/task_audit/classification.md by the shared reader audit_reader.py:
the scorecard of the report, the
severity and status of every finding, and every number the chapters quote (the multi-label weighting ablation, the
float32 softmax limits, the decorrelation spike, the head probe, the augmentation ablation, the squeeze and excitation
benchmark, the one-image test split, the large-K evaluation memory, the training softmax timing and the syncs of the
temperature explorer and of the error images), each read from the section of its finding so that a changed report
changes the video, or stops the build when a number is gone. The settings the video shows from the classification
configurations (head widths, augmentation probabilities, convolution counts) and from the evaluation code (the
temperature grid, the decimals of the threshold labels) are read from those files and checked against the report.
Started by audit_tutorials/figures/make_figures.py, which writes the facts to facts.json for the storyboards.
"""

import ast
import math
import re
import yaml

from pathlib import Path
from typing import Any, Dict, List

from audit_tutorials.figures.audit_reader import build_series_facts, convert_value
from tutorial_builder.figure_context import find_repository_root

# Report of the series, in the folder of the audit reports given as the experiments folder of the build
REPORT_NAME = "classification.md"

# A number of the report written with its thousands grouped by a space (regular, no-break, narrow or thin)
GROUPED = r"[0-9    ]+"

# Every number the storyboards quote: its name, the place of the report it is read from (a finding, 'overview:<ID>',
# 'non_issues' or 'report'), the pattern whose first group is the value, and its kind (audit_reader.FACT_KINDS)
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 measurements, from the introduction of the report
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.first_measurement_date": ("report", r"on NVIDIA GB10 \(`([0-9-]+)`–`[0-9-]+`\)", "text"),
    "audit.last_measurement_date": ("report", r"on NVIDIA GB10 \(`[0-9-]+`–`([0-9-]+)`\)", "text"),

    # Multi-label balanced weights given as weight= instead of pos_weight=: the GB10 ablation and its setup
    "b1.image_size": ("B1", r"\(`ImageClassifier`, `([0-9]+)×[0-9]+` real", "integer"),
    "b1.class_count": ("B1", r"images, ([0-9]+) classes: ", "integer"),
    "b1.rare_count": ("B1", r"pos, ([0-9]+) rare at", "integer"),
    "b1.rare_positive_low": ("B1", r"rare at `([0-9.]+) %`–", "percent"),
    "b1.rare_positive_high": ("B1", r"rare at `[0-9.]+ %`–`([0-9.]+) %` pos", "percent"),
    "b1.steps": ("B1", r"pos, (" + GROUPED + r") cosine steps", "integer"),
    "b1.batch_size": ("B1", r"cosine steps, `B=([0-9]+)`\)", "integer"),
    "b1.unweighted_all_f1": ("B1", r"`unweighted`: `([0-9.]+) %` all-F1", "percent"),
    "b1.unweighted_rare_f1": ("B1", r"`unweighted`: `[0-9.]+ %` all-F1 \(`[0-9.]+ %` common-F1, `([0-9.]+) %` rare-F1",
                              "percent"),
    "b1.repo_all_f1": ("B1", r"\*\*`([0-9.]+) %` all-F1 / `[0-9.]+ %` common-F1", "percent"),
    "b1.repo_rare_f1": ("B1", r"common-F1 / `([0-9.]+) %` rare-F1\*\*", "percent"),
    "b1.maximum_probability": ("B1", r"`max_prob = ([0-9.]+) < 0\.5`", "number"),
    "b1.fixed_all_f1": ("B1", r"\*\*`([0-9.]+) %` all-F1 \(`\+[0-9.]+` points over unweighted", "percent"),
    "b1.fixed_gain": ("B1", r"all-F1 \(`\+([0-9.]+)` points over unweighted", "points"),
    "b1.fixed_rare_f1": ("B1", r"points over repo\), `([0-9.]+) %` rare-F1", "percent"),
    "b1.rare_f1_ratio": ("B1", r"rare-F1 \(`([0-9.]+)×` unweighted\)", "number"),
    "b1.common_count": ("B1", r"images, [0-9]+ classes: ([0-9]+) common at", "integer"),
    "b1.common_positive_low": ("B1", r"common at `([0-9.]+) %`–", "percent"),
    "b1.common_positive_high": ("B1", r"common at `[0-9.]+ %`–`([0-9.]+) %` pos", "percent"),
    "b1.repo_common_weight_low": ("B1", r"`w ≈ ([0-9.]+)\.\.[0-9.]+` common", "number"),
    "b1.repo_common_weight_high": ("B1", r"`w ≈ [0-9.]+\.\.([0-9.]+)` common", "number"),
    "b1.repo_rare_weight_low": ("B1", r"` common, `([0-9.]+)\.\.[0-9.]+` rare\)", "number"),
    "b1.repo_rare_weight_high": ("B1", r"` common, `[0-9.]+\.\.([0-9.]+)` rare\)", "number"),
    "b1.unweighted_rare_recall": ("B1", r"rare-F1, `([0-9.]+) %` rare recall\)", "percent"),
    "b1.fixed_rare_recall": ("B1", r"unweighted\), `([0-9.]+) %` rare recall\*\*", "percent"),

    # Float32 softmax: the logit gaps that underflow to 0 and saturate to 1
    "b2.underflow_gap": ("B2", r"more than `([0-9.]+)` below", "number"),
    "b2.saturation_margin": ("B2", r"margin \$> ([0-9.]+)\$ saturates", "number"),

    # format_threshold_label: the float32 round trip near 1
    "b3.round_trip_next_score": ("B3", r"vs `float32\(([0-9.]+)\)`\)", "text"),
    "b3.round_trip_label": ("B3", r"the rounded `\"([0-9.]+)\"` passes", "text"),

    # The trailing batch of the decorrelation loss
    "b4.spike": ("B4", r"by \*\*~([0-9]+)×\*\*", "integer"),
    "b4.trailing_images": ("B4", r"a trailing batch of \$N = ([0-9]+)\$ \(at", "integer"),
    "b4.units": ("B4", r"\(at \$D = ([0-9]+)\$\)", "integer"),

    # The narrow head of the 21 841 classes: the GB10 probe, the run that underfits, the flattened map
    "l1.class_count": ("L1", r"squeeze \*\*(" + GROUPED + r") fine-grained classes\*\*", "integer"),
    "l1.small_units": ("L1", r"Small \(`([0-9]+)` units\)", "integer"),
    "l1.medium_units": ("L1", r"Medium/Large \(`([0-9]+)` units\)", "integer"),
    "l1.train_accuracy": ("L1", r"underfits at `([0-9.]+) %` train", "percent"),
    "l1.validation_accuracy": ("L1", r"train vs `([0-9.]+) %` val", "percent"),
    "l1.effective_rank": ("L1", r"effective rank `([0-9]+)`\)", "integer"),
    "l1.probe_classes": ("L1", r"\(`K=(" + GROUPED + r")` separable classes", "integer"),
    "l1.probe_features": ("L1", r"separable classes in `([0-9]+)-d`", "integer"),
    "l1.probe_steps": ("L1", r"`[0-9]+-d`, ([0-9]+) steps\)", "integer"),
    "l1.probe_head": ("L1", r"steps\), `(\[[0-9]+, [0-9]+\])` \+ triple", "text"),
    "l1.probe_dropout": ("L1", r"triple `Dropout\(([0-9.]+)\)` collapsed", "number"),
    "l1.narrow_dropout": ("L1", r"collapsed to \*\*`([0-9.]+) %` Top-1\*\*", "percent"),
    "l1.narrow_no_dropout": ("L1", r"\(`([0-9.]+) %` without dropout\)", "percent"),
    "l1.direct_linear": ("L1", r"vs \*\*`([0-9.]+) %` Top-1\*\* for a direct", "percent"),
    "l1.probe_gain": ("L1", r"\(\*\*`\+([0-9.]+)` points\*\*\)", "points"),
    "l1.configuration_dropout": ("L1", r"Triple `Dropout\(([0-9.]+)\)` \(before", "number"),
    "l1.first_layer_low_millions": ("L1", r"binds ([0-9.]+)M–", "number"),
    "l1.first_layer_high_millions": ("L1", r"binds [0-9.]+M–([0-9.]+)M", "number"),
    "l1.map_size": ("L1", r"fixed \$([0-9]+) \\times [0-9]+\$ spatial", "integer"),
    "l1.fix_width": ("L1", r"penultimate width \(`>= ([0-9]+)`", "integer"),

    # The augmentation stack of the ImageNet-22k configurations and its GB10 ablation at 384 pixels
    "l2.unaugmented_share": ("L2", r"leaves `([0-9.]+) %` of training images", "percent"),
    "l2.reported_stacked_types": ("L2", r"\(~([0-9.]+) stacked distortions", "number"),
    "l2.image_size": ("L2", r"\(`ImageClassifier`, `([0-9]+)×[0-9]+` real", "integer"),
    "l2.class_count": ("L2", r"`[0-9]+×[0-9]+` real ([0-9]+)-class", "integer"),
    "l2.steps": ("L2", r"synthetic_shapes`, (" + GROUPED + r") cosine steps", "integer"),
    "l2.batch_size": ("L2", r"cosine steps, `B=([0-9]+)`, seed", "integer"),
    "l2.seed": ("L2", r"`B=[0-9]+`, seed ([0-9]+)\)", "integer"),
    "l2.shipped_probability": ("L2", r"\(`p = ([0-9.]+)`, [0-9]+ active ops\)", "number"),
    "l2.active_types": ("L2", r"`p = [0-9.]+`, ([0-9]+) active ops\)", "integer"),
    "l2.first_step": ("L2", r"active ops\):\*\* step ([0-9]+) ", "integer"),
    "l2.shipped_first": ("L2", r"active ops\):\*\* step [0-9]+ `([0-9.]+) %`", "percent"),
    "l2.second_step": ("L2", r"\(`val_ce [0-9.]+`\), step ([0-9]+) `", "integer"),
    "l2.shipped_second": ("L2", r"\(`val_ce [0-9.]+`\), step [0-9]+ `([0-9.]+) %`", "percent"),
    "l2.final_step": ("L2", r"`[0-9.]+`\), step ([0-9]+) \*\*`", "integer"),
    "l2.shipped_final": ("L2", r"`[0-9.]+`\), step [0-9]+ \*\*`([0-9.]+) %` \(`val_ce", "percent"),
    "l2.smooth_probability": ("L2", r"\(`p = ([0-9.]+)`, [0-9]+ mild ops", "number"),
    "l2.smooth_types": ("L2", r"`p = [0-9.]+`, ([0-9]+) mild ops", "integer"),
    "l2.smooth_first": ("L2", r"`random_blur`\):\*\* step [0-9]+ \*\*`([0-9.]+) %`", "percent"),
    "l2.smooth_second": ("L2", r"step [0-9]+ \*\*`([0-9.]+) %` \(`\+[0-9.]+` points, `[0-9.]+`\)\*\*", "percent"),
    "l2.smooth_final": ("L2", r"step [0-9]+ \*\*`([0-9.]+) %` \(`\+[0-9.]+` points, `val_ce [0-9.]+`\)\*\*\.",
                        "percent"),
    "l2.first_gain": ("L2", r"\(`\+([0-9.]+)` points, `val_ce [0-9.]+`\)\*\*,", "points"),
    "l2.second_gain": ("L2", r"\(`\+([0-9.]+)` points, `[0-9.]+`\)\*\*", "points"),
    "l2.final_gain": ("L2", r"\(`\+([0-9.]+)` points, `val_ce [0-9.]+`\)\*\*\.", "points"),

    # Squeeze and excitation: the repository benchmark and the GB10 step time
    "l3.module_count": ("L3", r"attach ([0-9]+) per-conv SE modules", "integer"),
    "l3.launches": ("L3", r"the ([0-9]+)-launch repeat benchmark", "integer"),
    "l3.off_last_mean": ("L3", r"\(`([0-9.]+) %` vs `[0-9.]+ %` last-4 mean", "percent"),
    "l3.on_last_mean": ("L3", r"`[0-9.]+ %` vs `([0-9.]+) %` last-4 mean", "percent"),
    "l3.faster_low": ("L3", r"\*\*([0-9]+)–[0-9]+ % faster\*\*", "percent"),
    "l3.faster_high": ("L3", r"\*\*[0-9]+–([0-9]+) % faster\*\*", "percent"),
    "l3.memory_low": ("L3", r"\*\*([0-9]+)–[0-9]+ % less memory\*\*", "percent"),
    "l3.memory_high": ("L3", r"\*\*[0-9]+–([0-9]+) % less memory\*\*", "percent"),
    "l3.step_time": ("L3", r"\(`\+([0-9.]+) %` step time on", "percent"),
    "l3.probe_blocks": ("L3", r"step time on ([0-9]+)-block ResNet", "integer"),

    # The example template: the weight ratio of its balanced weighting on ImageNet-22k
    "l5.weight_ratio": ("L5", r"\(~(" + GROUPED + r")× weight ratio between", "integer"),

    # Thresholds and temperature fitted on the test split
    "m1.few_positives": ("M1", r"fewer than ~([0-9]+) positives", "integer"),

    # The element-wise multi-label batch accuracy against the subset accuracy of the test
    "m2.batch_accuracy_low": ("M2", r"\(`([0-9.]+) %`–`[0-9.]+ %` even when predicting all zeros", "percent"),
    "m2.batch_accuracy_high": ("M2", r"\(`[0-9.]+ %`–`([0-9.]+) %` even when predicting all zeros", "percent"),
    "m2.class_count": ("M2", r"for much of training on ([0-9]+)\+ classes", "integer"),

    # The ImageNet-22k test split of one image per class
    "m3.single_image_classes": ("M3", r"With 1 test image across (" + GROUPED + r") classes", "integer"),
    "m3.absent_classes": ("M3", r"0 images across (" + GROUPED + r") classes", "integer"),
    "m3.sorts": ("M3", r"runs (" + GROUPED + r") sorts for", "integer"),

    # Large-K evaluation: the shapes of the test table, the stride, the copies (LaTeX numbers read as text)
    "p1.low_images_text": ("P1", r"\(\$N = ([0-9{},]+)\$ to", "text"),
    "p1.high_images_text": ("P1", r"\$ to \$([0-9{},]+)\$, \$K", "text"),
    "p1.class_count_text": ("P1", r"\$K = ([0-9{},]+)\$\)", "text"),
    "p1.stride_kilobytes": ("P1", r"\(`([0-9]+) KB` stride", "integer"),
    "p1.reported_table_low": ("P1", r"duplicates the ([0-9.]+)–[0-9.]+ GiB", "number"),
    "p1.reported_table_high": ("P1", r"duplicates the [0-9.]+–([0-9.]+) GiB", "number"),
    "p1.reported_mask_low_megabytes": ("P1", r"allocates an extra ([0-9]+) MiB–", "integer"),
    "p1.reported_mask_high": ("P1", r"MiB–([0-9.]+) GiB dense boolean", "number"),
    "p1.reported_peak_high": ("overview:P1", r"allocates [0-9.]+–([0-9.]+) GiB", "number"),

    # The softmax of every training step, timed on the GB10, and the severity it had before
    "p2.bf16_milliseconds": ("P2", r"\(`\+([0-9.]+) ms` BF16 /", "number"),
    "p2.fp32_milliseconds": ("P2", r"BF16 / `\+([0-9.]+) ms` FP32 per step", "number"),
    "p2.batch_size": ("P2", r"per step at `B=([0-9]+), K=", "integer"),
    "p2.class_count": ("P2", r"per step at `B=[0-9]+, K=(" + GROUPED + r")`\)", "integer"),
    "p2.fp32_head_share": ("P2", r"\(`\+([0-9.]+) %` on head\+CE, `\+[0-9.]+ MB`\)\*\* in FP32", "percent"),
    "p2.bf16_head_share": ("P2", r"\(`\+([0-9.]+) %` on head\+CE, `\+[0-9.]+ MB`\)\*\* in BF16", "percent"),
    "p2.step_share": ("P2", r"`<([0-9.]+) %` of a full", "percent"),
    "p2.previous_severity": ("P2", r"\(downgraded from ([A-Za-z]+) after GB10 timing\)", "text"),

    # The temperature explorer: its softmaxes and its sorts
    "p3.temperature_count": ("P3", r"runs softmax ([0-9]+) times before slicing", "integer"),
    "p3.shown_classes": ("P3", r"to at most `([0-9]+)` `shown_class_indices`", "integer"),
    "p3.sorts": ("overview:P3", r"and (" + GROUPED + r")\+ CPU sorts", "integer"),

    # The syncs of the error images
    "p4.syncs_low": ("P4", r"causing ([0-9]+)–[0-9]+ CUDA syncs", "integer"),
    "p4.syncs_high": ("P4", r"causing [0-9]+–([0-9]+) CUDA syncs", "integer"),
    "p4.batch_size": ("P4", r"CUDA syncs per batch of ([0-9]+)", "integer"),
    "p4.per_sample_low": ("overview:P4", r"executes ([0-9]+)–[0-9]+ GPU-to-CPU syncs per sample", "integer"),
    "p4.per_sample_high": ("overview:P4", r"executes [0-9]+–([0-9]+) GPU-to-CPU syncs per sample", "integer"),
}

# Classification configurations whose settings the video shows, relative to the repository
CONFIGURATION_FOLDER = Path("vision_training/configurations/classification")

# Documents of the repository the report cites as the source of a measurement, relative to the repository: the
# architecture benchmark behind the squeeze and excitation finding, and the suggestions holding the underfitting
# ImageNet-1k run of the narrow head finding, read so that the test cards of the video name their data and length
BENCHMARK_PLAN_PATH = Path("documentation/architecture_benchmarking/experiment_plan.md")
SUGGESTIONS_PATH = Path("documentation/suggestions.md")

# Every number the test cards quote from those documents: its name, the document, the pattern whose first group is the
# value, and its kind (audit_reader.FACT_KINDS)
DOCUMENT_PATTERNS = {
    "l3.benchmark_classes": (BENCHMARK_PLAN_PATH, r"synthetic shapes classification, ([0-9]+) classes", "integer"),
    "l3.benchmark_train_images": (BENCHMARK_PLAN_PATH, r"classification, [0-9]+ classes.*?, ([0-9,]+) train /", "integer"),
    "l3.benchmark_test_images": (BENCHMARK_PLAN_PATH, r"[0-9,]+ validation / ([0-9,]+) test images", "integer"),
    "l3.benchmark_image_size": (BENCHMARK_PLAN_PATH, r"test images, resized to ([0-9]+) pixels", "integer"),
    "l3.benchmark_batch_size": (BENCHMARK_PLAN_PATH, r"- `batch_size`: ([0-9]+)", "integer"),
    "l3.benchmark_iterations": (BENCHMARK_PLAN_PATH, r"- `number_iterations`: ([0-9]+) \(", "integer"),
    "l3.benchmark_evaluation_interval": (BENCHMARK_PLAN_PATH, r"- `weight_saving_iterations`: ([0-9]+),", "integer"),
    "l3.benchmark_last_evaluations": (BENCHMARK_PLAN_PATH, r"The mean of the last ([0-9]+) evaluations \(iterations", "integer"),
    "l3.benchmark_last_first_iteration": (BENCHMARK_PLAN_PATH, r"evaluations \(iterations ([0-9]+) to [0-9]+\) leans", "integer"),
    "l1.run_first_iteration": (SUGGESTIONS_PATH, r"The Medium run underfits \(iterations ([0-9]+) to", "integer"),
    "l1.run_last_iteration": (SUGGESTIONS_PATH, r"underfits \(iterations [0-9]+ to ([0-9]+):", "integer"),
    "l1.rank_images": (SUGGESTIONS_PATH, r"on two batches of ([0-9]+) test images", "integer"),
}

# Evaluation modules whose constants the video quotes, relative to the repository
TEMPERATURE_EXPLORER_PATH = Path("vision_training/evaluation/classification/temperature_explorer.py")
SCORE_CURVES_PATH = Path("vision_training/evaluation/classification/score_curves.py")


def read_module_constant(module_path: Path, constant_name: str) -> Any:
    """
    Reads a literal constant of a module of the repository without importing it (the figure script stays free of
    PyTorch), the way the {{constant:...}} placeholders of the builder do, so that the worked examples of the video
    follow the code they illustrate.

    Args:
        module_path (Path): The Python module, e.g. the temperature explorer.
        constant_name (str): The name of the constant, assigned at the top level of the module.

    Returns:
        Any: The value of its last assignment.

    Raises:
        KeyError: If the module assigns no such constant.
    """
    tree = ast.parse(source=module_path.read_text(encoding="utf-8"))
    values = [ast.literal_eval(node_or_string=node.value) for node in tree.body
              if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == constant_name
                                                      for target in node.targets)]
    if not values:
        raise KeyError(f"{module_path} assigns no constant {constant_name}.")
    return values[-1]


def read_document_facts(repository_root: Path) -> Dict[str, Any]:
    """
    Reads the setup of the measurements the report cites from other documents of the repository (the squeeze and
    excitation benchmark, the underfitting ImageNet-1k run), so that the test cards of the video say on which data, for
    how long and with which score they were measured, and stop the build when a document no longer says it.

    Args:
        repository_root (Path): The repository holding the documents.

    Returns:
        Dict[str, Any]: The facts of DOCUMENT_PATTERNS.

    Raises:
        ValueError: If a pattern no longer matches its document.
    """
    document_paths = {path for path, _, _ in DOCUMENT_PATTERNS.values()}
    texts = {path: (repository_root / path).read_text(encoding="utf-8") for path in document_paths}
    facts = {}
    # Read every value from its document, failing on the first pattern that no longer matches
    for name, (path, pattern, kind) in DOCUMENT_PATTERNS.items():
        match = re.search(pattern=pattern, string=texts[path])
        if match is None:
            raise ValueError(f"{path} no longer matches the pattern of {name}: {pattern}")
        facts[name] = convert_value(written=match.group(1), kind=kind)
    return facts


def count_convolution_layers(configuration: Dict[str, Any]) -> int:
    """
    Counts the convolution layers of a classification backbone, one squeeze and excitation module being attached to
    every one of them when 'Backbone.modules.squeeze_and_excite' is on (ConvolutionBlock).

    Args:
        configuration (Dict[str, Any]): A classification configuration file, read.

    Returns:
        int: The number of convolution layers of its blocks.
    """
    return sum(layer_count for layer_count, _ in configuration["Backbone"]["convolutions"].values())


def describe_augmentation_stack(configuration: Dict[str, Any]) -> Dict[str, float]:
    """
    Summarizes the augmentation of a classification configuration as the augmentation scene draws it: the active types,
    the share of the training images left untouched (DataAugmenter.augment_batch draws once per image against the
    global probability) and the mean number of types stacked on an augmented image (the sum of the probabilities of
    the active types).

    Args:
        configuration (Dict[str, Any]): A classification configuration file, read.

    Returns:
        Dict[str, float]: The 'active_types', the 'unaugmented_share' and the 'mean_stacked_types'.
    """
    augmentation = configuration["Data"]["data_augmentation"]
    active_types = [settings for settings in augmentation["types"].values() if settings["activated"]]
    return {"active_types": len(active_types), "unaugmented_share": round(1.0 - augmentation["probability"], 4),
            "mean_stacked_types": round(sum(settings["probability"] for settings in active_types), 2)}


def find_floor_drop_example(minimum_decimals: int) -> Dict[str, str]:
    """
    Finds the smallest threshold of at least one half (where the softmax thresholds of a precision target usually
    sit) written with the first decimals of format_threshold_label whose binary floor (math.floor(threshold *
    10 ** decimals) / 10 ** decimals, line 157 of score_curves.py) loses its last digit, for the scene of the threshold
    labels: the same arithmetic as the code, run on every threshold of that many decimals.

    Args:
        minimum_decimals (int): MINIMUM_THRESHOLD_DECIMALS of score_curves.py, the first decimals tried.

    Returns:
        Dict[str, str]: The 'threshold' and the 'label' it is written as, both with that many decimals.

    Raises:
        ValueError: If no threshold of that many decimals loses a digit.
    """
    scale = 10 ** minimum_decimals
    for numerator in range(scale // 2, scale):
        threshold = numerator / scale
        floored_numerator = math.floor(threshold * scale)
        if floored_numerator != numerator:
            return {"threshold": f"{threshold:.{minimum_decimals}f}",
                    "label": f"{floored_numerator / scale:.{minimum_decimals}f}"}
    raise ValueError(f"No threshold of {minimum_decimals} decimals loses a digit to the binary floor.")


def parse_latex_number(written: str) -> int:
    """
    Reads a whole number written in the LaTeX of a report, its thousands separated by '{,}' (18{,}846).

    Args:
        written (str): The number as the report writes it.

    Returns:
        int: The number.
    """
    return int(written.replace("{,}", "").replace(",", ""))


def check_shared_settings(configurations: Dict[str, Dict[str, Any]]) -> None:
    """
    Checks the claims the narration makes about every classification configuration file (squeeze and excitation on,
    layer-normalized head layers, decorrelation off, constant Adam without warmup, weight decay or label smoothing),
    about the counted shapes file (multi-label output with balanced weighting, the setting of the weighting bug) and
    about the Small, Medium and Large files the example template should follow (no class weighting, the weight average
    on, validation off), so that a changed configuration stops the build instead of leaving a false sentence.

    Args:
        configurations (Dict[str, Dict[str, Any]]): Every classification configuration file, read, by name.

    Raises:
        ValueError: If a configuration no longer holds a setting the narration states.
    """
    # Settings the narration gives to every classification file
    for name, configuration in configurations.items():
        head, optimization = configuration["ClassificationHead"], configuration["Optimization"]
        if not (configuration["Backbone"]["modules"]["squeeze_and_excite"] and
                head["fully_connected_normalization"] == "layer" and not head["decorrelation"]["activated"] and
                head["label_smoothing"] == 0 and optimization["optimizer"] == "adam" and
                optimization["weight_decay"] == 0 and optimization["learning_rate_schedule"] == "constant" and
                optimization["warmup_iterations"] == 0):
            raise ValueError(f"configuration_{name}.yaml no longer holds the settings the classification audit video "
                             f"gives to every classification file.")

    # The multi-label file with balanced weighting, where the weighting bug is active
    counted_head = configurations["synthetic_counted_shapes"]["ClassificationHead"]
    if counted_head["output_mode"] != "multi_label" or counted_head["class_weighting"] != "balanced":
        raise ValueError("configuration_synthetic_counted_shapes.yaml is no longer multi-label with balanced weighting.")

    # The defaults of the Small, Medium and Large files the example template should be aligned with
    for name in ["small_model", "medium_model", "large_model"]:
        configuration = configurations[name]
        if configuration["ClassificationHead"]["class_weighting"] != "none" or \
                not configuration["Optimization"]["exponential_moving_average"]["activated"] or \
                configuration["ExperimentConfiguration"]["validation_iteration_ratio"] != 0:
            raise ValueError(f"configuration_{name}.yaml no longer holds the defaults the example template should follow.")


def read_configuration_facts(repository_root: Path) -> Dict[str, Any]:
    """
    Reads the settings of the classification configurations the video shows next to the findings: the head widths of
    the Small, Medium and Large files, the last block channels behind the flattened map, the convolution layers
    carrying a squeeze and excitation module, the augmentation of the ImageNet-22k files, and the batch and hidden
    layer of the decorrelation, so that the drawings agree with the excerpts of the same files.

    Args:
        repository_root (Path): The repository of the configurations.

    Returns:
        Dict[str, Any]: The configuration facts, by name.
    """
    configurations = {name: yaml.safe_load(stream=(repository_root / CONFIGURATION_FOLDER /
                                                   f"configuration_{name}.yaml").read_text(encoding="utf-8"))
                      for name in ["example", "small_model", "medium_model", "large_model", "synthetic_shapes",
                                   "synthetic_counted_shapes"]}
    check_shared_settings(configurations=configurations)
    medium, large = configurations["medium_model"], configurations["large_model"]
    medium_head, large_head = medium["ClassificationHead"], large["ClassificationHead"]
    medium_last_channels = list(medium["Backbone"]["convolutions"].values())[-1][1]
    large_last_channels = list(large["Backbone"]["convolutions"].values())[-1][1]
    augmentation = describe_augmentation_stack(configuration=medium)

    # Convolution layers of every file, each carrying one squeeze and excitation module (on in every file)
    convolution_counts = {name: count_convolution_layers(configuration=configuration)
                          for name, configuration in configurations.items()}

    # Decorrelated hidden layer and batch of the Medium file, the setting of the trailing batch example
    decorrelated_units = medium_head["fully_connected"][medium_head["decorrelation"]["hidden_layer"] - 1]
    return {
        "configuration.small_units": configurations["small_model"]["ClassificationHead"]["fully_connected"][-1],
        "configuration.medium_units": medium_head["fully_connected"][-1],
        "configuration.large_units": large_head["fully_connected"][-1],
        "configuration.medium_first_units": medium_head["fully_connected"][0],
        "configuration.medium_last_channels": medium_last_channels,
        "configuration.large_last_channels": large_last_channels,
        "configuration.active_types": augmentation["active_types"],
        "configuration.unaugmented_share": augmentation["unaugmented_share"],
        "configuration.mean_stacked_types": augmentation["mean_stacked_types"],
        "configuration.imagenet_convolutions": convolution_counts["medium_model"],
        "configuration.small_convolutions": convolution_counts["small_model"],
        "configuration.large_convolutions": convolution_counts["large_model"],
        "configuration.example_convolutions": convolution_counts["example"],
        "configuration.synthetic_shapes_convolutions": convolution_counts["synthetic_shapes"],
        "configuration.decorrelated_units": decorrelated_units,
        "configuration.medium_batch_size": medium["ExperimentConfiguration"]["batch_size"],
        "configuration.medium_dropout": medium_head["dropout_rate"],
    }


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the facts of the charts and worked examples from the numbers read: the bars of the weighting ablation, the
    probe and the augmentation ablation, the float32 limits recomputed from the float format, the sizes of the large-K
    test tables recomputed from their shapes, and the sorts and syncs recomputed from their factors, each checked
    against the number the report writes.

    Args:
        facts (Dict[str, Any]): The facts read from the report.

    Returns:
        Dict[str, Any]: The derived facts, by name.

    Raises:
        ValueError: If a recomputed number disagrees with the one of the report.
    """
    # Float32 softmax: 1 for a margin above ln(2^24) (the next float below 1 is 1 - 2^-24), 0 for a gap beyond the
    # smallest subnormal, 2^-149
    saturation_margin, underflow_gap = 24 * math.log(2), 149 * math.log(2)
    if round(saturation_margin, 2) != facts["b2.saturation_margin"] or round(underflow_gap, 1) != facts["b2.underflow_gap"]:
        raise ValueError(f"The float32 softmax limits {saturation_margin:.2f} and {underflow_gap:.1f} disagree with the "
                         f"report ({facts['b2.saturation_margin']}, {facts['b2.underflow_gap']}).")

    # The weighting ablation: the fixed rare-class F1 over the unweighted one, and the gain over the unweighted F1
    rare_ratio = facts["b1.fixed_rare_f1"] / facts["b1.unweighted_rare_f1"]
    if round(rare_ratio, 1) != facts["b1.rare_f1_ratio"] or \
            abs(facts["b1.fixed_all_f1"] - facts["b1.unweighted_all_f1"] - facts["b1.fixed_gain"]) > 1e-4:
        raise ValueError("The rare-class ratio or the gain of the weighting ablation disagree with its F1 values.")

    # The head probe: the gain of the direct linear layer over the narrow head with dropout
    if abs(facts["l1.direct_linear"] - facts["l1.narrow_dropout"] - facts["l1.probe_gain"]) > 1e-4:
        raise ValueError("The gain of the head probe disagrees with its accuracies.")

    # The augmentation ablation: the gains at every step, and the last step being the length of the run
    shipped = [facts["l2.shipped_first"], facts["l2.shipped_second"], facts["l2.shipped_final"]]
    smooth = [facts["l2.smooth_first"], facts["l2.smooth_second"], facts["l2.smooth_final"]]
    gains = [facts["l2.first_gain"], facts["l2.second_gain"], facts["l2.final_gain"]]
    if any(abs(smooth_value - shipped_value - gain) > 1e-4 for shipped_value, smooth_value, gain in
           zip(shipped, smooth, gains, strict=True)) or facts["l2.final_step"] != facts["l2.steps"]:
        raise ValueError("The gains or the last step of the augmentation ablation disagree with its accuracies.")

    # The large-K test table: float32 probabilities of N images by K classes, the copy of torch.cat, the boolean
    # positives, in decimal gigabytes (the report writes GiB and MiB for these decimal values, its boolean table of
    # 411.6 megabytes truncated to 411)
    low_images = parse_latex_number(written=facts["p1.low_images_text"])
    high_images = parse_latex_number(written=facts["p1.high_images_text"])
    class_count = parse_latex_number(written=facts["p1.class_count_text"])
    table_low, table_high = low_images * class_count * 4 / 1e9, high_images * class_count * 4 / 1e9
    mask_low, mask_high = low_images * class_count / 1e9, high_images * class_count / 1e9
    peak_low, peak_high = 2 * table_low + mask_low, 2 * table_high + mask_high
    if round(table_low, 2) != facts["p1.reported_table_low"] or round(table_high, 2) != facts["p1.reported_table_high"] \
            or abs(mask_low * 1000 - facts["p1.reported_mask_low_megabytes"]) >= 1 or \
            round(mask_high, 1) != facts["p1.reported_mask_high"] or round(peak_high, 1) != facts["p1.reported_peak_high"]:
        raise ValueError("The test table sizes recomputed from N and K disagree with the report.")
    if round(class_count * 4 / 1000) != facts["p1.stride_kilobytes"]:
        raise ValueError("The column stride recomputed from K disagrees with the report.")

    # The test split of one image per class: every class has one image or none
    if facts["m3.single_image_classes"] + facts["m3.absent_classes"] != facts["m3.sorts"]:
        raise ValueError("The classes of the one-image test split do not add up to the sorts of the report.")

    # The explorer sorts and the error image syncs, from their factors
    if facts["p3.temperature_count"] * facts["p3.shown_classes"] != facts["p3.sorts"] or \
            facts["p4.per_sample_low"] * facts["p4.batch_size"] != facts["p4.syncs_low"] or \
            facts["p4.per_sample_high"] * facts["p4.batch_size"] != facts["p4.syncs_high"]:
        raise ValueError("The explorer sorts or the error image syncs disagree with their factors.")

    # Squeeze and excitation: test errors of the last evaluations, the accuracies being close to each other
    off_error, on_error = round(1.0 - facts["l3.off_last_mean"], 4), round(1.0 - facts["l3.on_last_mean"], 4)

    # The worked example of the weighting bug: one rare class in a batch of the ablation, its 'yes' images (the
    # positives) and 'no' images, the accuracy of always answering 'no', and the pos_weight of the fix
    example_positives = round(facts["b1.batch_size"] * facts["b1.rare_positive_high"])
    example_negatives = facts["b1.batch_size"] - example_positives
    yes_share = round(example_positives / facts["b1.batch_size"], 4)

    return {
        "b1.example_positives": example_positives,
        "b1.example_negatives": example_negatives,
        "b1.example_pos_weight": round(example_negatives / example_positives),
        "b1.always_no_accuracy": round(1.0 - facts["b1.rare_positive_high"], 4),
        "b1.yes_share_bars": [yes_share, yes_share, 0.5],
        "b1.yes_share": yes_share,
        "b1.batch_grid": [[1 if row * 8 + column < example_positives else 0 for column in range(8)]
                          for row in range(facts["b1.batch_size"] // 8)],
        "l3.off_error": off_error,
        "l3.on_error": on_error,
        "l3.error_bars": [on_error, off_error],
        "l1.probe_bars": [facts["l1.narrow_dropout"], facts["l1.narrow_no_dropout"], facts["l1.direct_linear"]],
        "l2.shipped_values": shipped,
        "l2.smooth_values": smooth,
        "m3.class_bars": [facts["m3.single_image_classes"], facts["m3.absent_classes"]],
        "p1.low_images": low_images,
        "p1.high_images": high_images,
        "p1.class_count": class_count,
        "p1.table_low": round(table_low, 2),
        "p1.table_high": round(table_high, 2),
        "p1.mask_low": round(mask_low, 2),
        "p1.mask_high": round(mask_high, 2),
        "p1.peak_low": round(peak_low, 1),
        "p1.peak_high": round(peak_high, 1),
        "p1.list_values": [round(table_low, 2), round(table_high, 2)],
        "p1.mask_values": [round(mask_low, 2), round(mask_high, 2)],
    }


def check_code_facts(facts: Dict[str, Any], repository_root: Path) -> Dict[str, Any]:
    """
    Checks the numbers of the report the code and the configurations also give (the head widths, the first layer of a
    flattened map, the head dropout, the augmentation stack, the convolution layers, the decorrelation batch, the
    temperature grid, the drawn classes), and builds the facts only the code gives: the decorrelation floor of the
    trailing batch example and the threshold whose label loses a digit.

    Args:
        facts (Dict[str, Any]): The facts read from the report and from the configurations.
        repository_root (Path): The repository of the code.

    Returns:
        Dict[str, Any]: The facts built from the code, by name.

    Raises:
        ValueError: If the report and the code disagree beyond the approximations the report states.
    """
    # Head widths of the Small, Medium and Large files
    if facts["configuration.small_units"] != facts["l1.small_units"] or \
            facts["configuration.medium_units"] != facts["l1.medium_units"] or \
            facts["configuration.large_units"] != facts["l1.medium_units"]:
        raise ValueError("The head widths of the report disagree with the Small, Medium and Large configurations.")
    if facts["configuration.medium_dropout"] != facts["l1.configuration_dropout"]:
        raise ValueError("The head dropout of the report disagrees with the Medium configuration.")

    # First layer of the flattened map: map cells times the last channels times the first hidden units
    map_cells = facts["l1.map_size"] ** 2
    medium_first_layer = map_cells * facts["configuration.medium_last_channels"] * facts["configuration.medium_first_units"]
    large_first_layer = map_cells * facts["configuration.large_last_channels"] * facts["configuration.medium_first_units"]
    if round(medium_first_layer / 1e6, 1) != facts["l1.first_layer_low_millions"] or \
            round(large_first_layer / 1e6, 1) != facts["l1.first_layer_high_millions"]:
        raise ValueError("The first-layer weights of the flattened map disagree with the Medium and Large files.")

    # Augmentation: the active types and the untouched share; the report rounds the stacked types by counting every
    # type at 0.25, while the left-right flip has 0.5, hence a tolerance of a quarter of a type
    if facts["configuration.active_types"] != facts["l2.active_types"] or \
            abs(facts["configuration.unaugmented_share"] - facts["l2.unaugmented_share"]) > 1e-4 or \
            abs(facts["configuration.mean_stacked_types"] - facts["l2.reported_stacked_types"]) > 0.25:
        raise ValueError("The augmentation stack of the report disagrees with the Medium configuration.")

    # Squeeze and excitation modules of the ImageNet-22k files
    if not facts["configuration.imagenet_convolutions"] == facts["configuration.small_convolutions"] == \
            facts["configuration.large_convolutions"] == facts["l3.module_count"]:
        raise ValueError("The squeeze and excitation modules of the report disagree with the ImageNet-22k files.")

    # Decorrelation floor D (D - 1) / (N - 1) of a full batch of the Medium file against the trailing batch of the
    # report (compute_decorrelation_loss), at the units of the report
    if facts["configuration.decorrelated_units"] != facts["b4.units"]:
        raise ValueError("The decorrelated units of the report disagree with the Medium configuration.")
    units, full_batch, trailing_batch = facts["b4.units"], facts["configuration.medium_batch_size"], facts["b4.trailing_images"]
    full_floor = units * (units - 1) / (full_batch - 1)
    trailing_floor = units * (units - 1) / (trailing_batch - 1)
    if round(trailing_floor / full_floor) != facts["b4.spike"]:
        raise ValueError("The decorrelation spike of the report disagrees with its floor at the Medium batch size.")

    # Temperature grid and drawn classes of the explorer
    temperature_grid: List[float] = read_module_constant(module_path=repository_root / TEMPERATURE_EXPLORER_PATH,
                                                         constant_name="TEMPERATURE_GRID")
    maximum_classes = read_module_constant(module_path=repository_root / TEMPERATURE_EXPLORER_PATH,
                                           constant_name="MAXIMUM_EXPLORER_CLASSES")
    if len(temperature_grid) != facts["p3.temperature_count"] or maximum_classes != facts["p3.shown_classes"]:
        raise ValueError("The temperatures or the drawn classes of the report disagree with temperature_explorer.py.")

    # Threshold whose label loses a digit at the first decimals of format_threshold_label
    minimum_decimals = read_module_constant(module_path=repository_root / SCORE_CURVES_PATH,
                                            constant_name="MINIMUM_THRESHOLD_DECIMALS")
    floor_drop = find_floor_drop_example(minimum_decimals=minimum_decimals)
    return {
        "configuration.medium_map_features": map_cells * facts["configuration.medium_last_channels"],
        "b4.full_batch": full_batch,
        "b4.full_floor": round(full_floor),
        "b4.trailing_floor": round(trailing_floor),
        "b4.floor_bars": [round(full_floor), round(trailing_floor)],
        "b3.floor_threshold": floor_drop["threshold"],
        "b3.floor_label": floor_drop["label"],
    }


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads the facts of the image classification audit video from its report, adds the settings of the classification
    configurations and the constants of the evaluation code it shows, and checks both against the report; the video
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

    # Settings of the configurations and constants of the code shown by the chapters, checked against the report
    repository_root = find_repository_root()
    facts.update(read_configuration_facts(repository_root=repository_root))
    facts.update(check_code_facts(facts=facts, repository_root=repository_root))

    # Setup of the measurements the report cites from other documents, for the test cards
    facts.update(read_document_facts(repository_root=repository_root))
    if facts["l3.benchmark_last_evaluations"] * facts["l3.benchmark_evaluation_interval"] != \
            facts["l3.benchmark_iterations"] - facts["l3.benchmark_last_first_iteration"] + facts["l3.benchmark_evaluation_interval"]:
        raise ValueError("The last evaluations of the benchmark do not end at its last iteration.")
    return facts
