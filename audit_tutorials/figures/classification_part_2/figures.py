"""
Facts of the second image classification audit video (audit_tutorials/storyboards/04_classification_part_2), read from
documentation/task_audit/classification.md and documentation/task_audit/audit_actions_taken.md by the shared reader
audit_reader.py: the scorecard counts of the metric and speed sections, the severity and status of every finding, the
counts of already-implemented and per-run classification items from audit_actions_taken.md, every number quoted by the
three chapters (threshold bias threshold, multi-label sparsity bounds, one-image-per-class counts, curve subsampling
points, large-K evaluation table memory, training softmax timing, temperature explorer grid, error-dump syncs and
smaller speed figures), and the navigation counts used to label every chapter, finding and story step. Kept separate
from audit_tutorials/figures/classification/figures.py so that the first classification video and its cached facts stay
untouched while Part 2 follows live main. Started by audit_tutorials/figures/make_figures.py, which writes facts.json.
"""

import ast
import re
import yaml

from pathlib import Path
from typing import Any, Dict, List

from audit_tutorials.figures.audit_reader import build_series_facts
from tutorial_builder.figure_context import find_repository_root

# Reports read from the experiments folder of the audit tutorial build (documentation/task_audit)
REPORT_NAME = "classification.md"
ACTIONS_TAKEN_NAME = "audit_actions_taken.md"

# A number of the report written with its thousands grouped by a space (regular, no-break, narrow or thin)
GROUPED = r"[0-9\u00a0\u202f\u2009 ]+"

# Every number the three chapters of classification_part_2 quote from documentation/task_audit/classification.md
FACT_PATTERNS = {
    # Dates of the static audit and of the GB10 measurements, from the introduction of the report
    "audit.static_date": ("report", r"read-only code audit \(`([0-9-]+)`\)", "text"),
    "audit.first_measurement_date": ("report", r"on NVIDIA GB10 \(`([0-9-]+)`–`[0-9-]+`\)", "text"),
    "audit.last_measurement_date": ("report", r"on NVIDIA GB10 \(`[0-9-]+`–`([0-9-]+)`\)", "text"),

    # M1: thresholds and temperature fitted on the test split
    "m1.few_positives": ("M1", r"fewer than ~([0-9]+) positives", "integer"),

    # M2: multi-label element-wise batch accuracy against test subset accuracy
    "m2.batch_accuracy_low": ("M2", r"\(`([0-9.]+) %`–`[0-9.]+ %` even when predicting all zeros", "percent"),
    "m2.batch_accuracy_high": ("M2", r"\(`[0-9.]+ %`–`([0-9.]+) %` even when predicting all zeros", "percent"),
    "m2.class_count": ("M2", r"for much of training on ([0-9]+)\+ classes", "integer"),

    # M3: one-image-per-class ImageNet-22k test split
    "m3.single_image_classes": ("M3", r"With 1 test image across (" + GROUPED + r") classes", "integer"),
    "m3.absent_classes": ("M3", r"0 images across (" + GROUPED + r") classes", "integer"),
    "m3.reported_sorts": ("M3", r"runs (" + GROUPED + r") sorts for", "integer"),

    # M4: smaller metric items (uniform PR curve subsampling)
    "m4.curve_points": ("M4", r"Taking (" + GROUPED + r") evenly spaced sorted indices", "integer"),
    "m4.knee_points_low": ("M4", r"allocates only ~([0-9]+)–[0-9]+ points", "integer"),
    "m4.knee_points_high": ("M4", r"allocates only ~[0-9]+–([0-9]+) points", "integer"),

    # P1: large-K evaluation table shapes, column stride and peak memory
    "p1.low_images_text": ("P1", r"\(\$N = ([0-9{},]+)\$ to", "text"),
    "p1.high_images_text": ("P1", r"\$ to \$([0-9{},]+)\$, \$K", "text"),
    "p1.class_count_text": ("P1", r"\$K = ([0-9{},]+)\$\)", "text"),
    "p1.stride_kilobytes": ("P1", r"\(`([0-9]+) KB` stride", "integer"),
    "p1.reported_table_low": ("P1", r"duplicates the ([0-9.]+)–[0-9.]+ GiB", "number"),
    "p1.reported_table_high": ("P1", r"duplicates the [0-9.]+–([0-9.]+) GiB", "number"),
    "p1.reported_mask_low_megabytes": ("P1", r"allocates an extra ([0-9]+) MiB–", "integer"),
    "p1.reported_mask_high": ("P1", r"MiB–([0-9.]+) GiB dense boolean", "number"),
    "p1.reported_peak_high": ("overview:P1", r"allocates [0-9.]+–([0-9.]+) GiB", "number"),

    # P2: wasted training softmax timed on the GB10 and downgraded from Critical to Medium
    "p2.bf16_milliseconds": ("P2", r"\(`\+([0-9.]+) ms` BF16 /", "number"),
    "p2.fp32_milliseconds": ("P2", r"BF16 / `\+([0-9.]+) ms` FP32 per step", "number"),
    "p2.batch_size": ("P2", r"per step at `B=([0-9]+), K=", "integer"),
    "p2.class_count": ("P2", r"per step at `B=[0-9]+, K=(" + GROUPED + r")`\)", "integer"),
    "p2.fp32_head_share": ("P2", r"\(`\+([0-9.]+) %` on head\+CE, `\+[0-9.]+ MB`\)\*\* in FP32", "percent"),
    "p2.bf16_head_share": ("P2", r"\(`\+([0-9.]+) %` on head\+CE, `\+[0-9.]+ MB`\)\*\* in BF16", "percent"),
    "p2.fp32_memory_megabytes": ("P2", r"`\+[0-9.]+ %` on head\+CE, `\+([0-9.]+) MB`\)\*\* in FP32", "number"),
    "p2.bf16_memory_megabytes": ("P2", r"`\+[0-9.]+ %` on head\+CE, `\+([0-9.]+) MB`\)\*\* in BF16", "number"),
    "p2.step_share": ("P2", r"`<([0-9.]+) %` of a full", "percent"),
    "p2.previous_severity": ("P2", r"\(downgraded from ([A-Za-z]+) after GB10 timing\)", "text"),

    # P3: temperature explorer grid, shown classes and CPU sorts
    "p3.temperature_count": ("P3", r"runs softmax ([0-9]+) times before slicing", "integer"),
    "p3.shown_classes": ("P3", r"to at most `([0-9]+)` `shown_class_indices`", "integer"),
    "p3.sorts": ("overview:P3", r"and (" + GROUPED + r")\+ CPU sorts", "integer"),

    # P4: GPU-to-CPU syncs inside dump_errors
    "p4.syncs_low": ("P4", r"causing ([0-9]+)–[0-9]+ CUDA syncs", "integer"),
    "p4.syncs_high": ("P4", r"causing [0-9]+–([0-9]+) CUDA syncs", "integer"),
    "p4.batch_size": ("P4", r"CUDA syncs per batch of ([0-9]+)", "integer"),
    "p4.per_sample_low": ("overview:P4", r"executes ([0-9]+)–[0-9]+ GPU-to-CPU syncs per sample", "integer"),
    "p4.per_sample_high": ("overview:P4", r"executes [0-9]+–([0-9]+) GPU-to-CPU syncs per sample", "integer"),

    # P5: smaller speed items (matplotlib figures per checkpoint and SerializedRecords count)
    "p5.figures_low": ("P5", r"Renders up to ([0-9]+)–[0-9]+ [0-9]+-DPI", "integer"),
    "p5.figures_high": ("P5", r"Renders up to [0-9]+–([0-9]+) [0-9]+-DPI", "integer"),
    "p5.figures_dpi": ("P5", r"Renders up to [0-9]+–[0-9]+ ([0-9]+)-DPI", "integer"),
    "p5.records_millions": ("P5", r"deserializing up to ([0-9.]+)M records", "number"),
}

# Classification configuration folder and Python modules whose live settings and constants are verified against the report
CONFIGURATION_FOLDER = Path("vision_training/configurations/classification")
CONFIGURATION_NAMES = ["example", "small_model", "medium_model", "large_model", "synthetic_shapes",
                       "synthetic_counted_shapes"]
TEMPERATURE_EXPLORER_PATH = Path("vision_training/evaluation/classification/temperature_explorer.py")
SCORE_CURVES_PATH = Path("vision_training/evaluation/classification/score_curves.py")
CONFUSION_MATRIX_PATH = Path("vision_training/evaluation/classification/confusion_matrix.py")
CLASSIFICATION_METRICS_PATH = Path("vision_training/evaluation/classification/classification_metrics.py")
CLASSIFICATION_TRAINER_PATH = Path("vision_training/trainers/classification_trainer.py")

# Structural counts of the video navigation (three chapters, five story steps per priority finding, two parts per smaller
# finding, five closing topics in chapter 3)
CHAPTER_COUNT = 3
STORY_STEP_COUNT = 5
SMALLER_PART_COUNT = 2
CLOSING_TOPIC_COUNT = 5

# Number of shared-pipeline cross-reference bullets at the end of P5 (not counted as a classification-specific finding)
SHARED_SPEED_CROSS_REFERENCE_BULLETS = 1

# Table row pattern for documentation/task_audit/audit_actions_taken.md under the Classification section
ACTION_ROW_PATTERN = re.compile(pattern=r"^\| ([^|]+) \| (Implemented|Not implemented) \| ([^|]+) \|$",
                                flags=re.MULTILINE)


def read_module_constant(module_path: Path, constant_name: str) -> Any:
    """
    Reads a literal top-level constant from a repository Python module via AST without importing PyTorch, so that
    storyboard facts stay synchronized with live evaluation constants.

    Args:
        module_path (Path): Path to the Python module to inspect.
        constant_name (str): Exact variable name assigned at module top level.

    Returns:
        Any: Evaluated literal value of the last matching top-level assignment.

    Raises:
        KeyError: If the module does not assign the requested constant.
    """
    syntax_tree = ast.parse(source=module_path.read_text(encoding="utf-8"))
    values = [ast.literal_eval(node_or_string=node.value) for node in syntax_tree.body
              if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == constant_name
                                                      for target in node.targets)]
    if not values:
        raise KeyError(f"{module_path} assigns no top-level constant {constant_name}.")
    return values[-1]


def parse_latex_number(written: str) -> int:
    """
    Parses a whole number written with LaTeX thousands separators (such as 18{,}846) into an integer for memory and
    sort-count derivations.

    Args:
        written (str): Raw LaTeX numeric text matched from the audit report.

    Returns:
        int: Parsed integer value.
    """
    return int(written.replace("{,}", "").replace(",", ""))


def read_actions_taken_facts(actions_path: Path) -> Dict[str, Any]:
    """
    Counts how many Classification findings have moved out of classification.md into audit_actions_taken.md as either
    Implemented or Not implemented, so Chapter 3 reports the exact status of Part 1 findings without stale claims.

    Args:
        actions_path (Path): Path to documentation/task_audit/audit_actions_taken.md.

    Returns:
        Dict[str, Any]: Counts of implemented, not-implemented and total classification actions.

    Raises:
        FileNotFoundError: If audit_actions_taken.md does not exist.
        ValueError: If the Classification section has no action rows.
    """
    if not actions_path.is_file():
        raise FileNotFoundError(f"No audit actions file found at {actions_path}.")
    text = actions_path.read_text(encoding="utf-8")

    # Isolate the ## Classification section up to the next ## heading or end of file
    section_match = re.search(pattern=r"^## Classification\s*$(.*?)(?=^## |\Z)", string=text,
                              flags=re.MULTILINE | re.DOTALL)
    if section_match is None:
        raise ValueError(f"{actions_path} has no '## Classification' section.")
    rows = ACTION_ROW_PATTERN.findall(string=section_match.group(1))
    if not rows:
        raise ValueError(f"{actions_path} has no classification action rows.")

    implemented_count = sum(1 for _, status, _ in rows if status == "Implemented")
    not_implemented_count = sum(1 for _, status, _ in rows if status == "Not implemented")
    return {
        "actions.implemented_count": implemented_count,
        "actions.not_implemented_count": not_implemented_count,
        "actions.total_count": len(rows),
    }


def read_code_and_configuration_facts(facts: Dict[str, Any], repository_root: Path) -> Dict[str, Any]:
    """
    Reads live settings across all six classification configuration files and live evaluation constants from repository
    modules, verifying that every count claimed by the storyboards agrees with both the audit report and live code.

    Args:
        facts (Dict[str, Any]): Facts already parsed from classification.md.
        repository_root (Path): Root directory of the repository.

    Returns:
        Dict[str, Any]: Configuration counts and verified code constants.

    Raises:
        ValueError: If a live constant or configuration setting disagrees with the audit report.
    """
    # Load all six shipped classification configurations to verify per_class_report, error_dumps, save_predictions and
    # class_weighting counts directly from disk
    configurations = {name: yaml.safe_load(stream=(repository_root / CONFIGURATION_FOLDER /
                                                   f"configuration_{name}.yaml").read_text(encoding="utf-8"))
                      for name in CONFIGURATION_NAMES}
    per_class_report_on = sum(1 for config in configurations.values()
                              if config["ExperimentConfiguration"]["evaluation"]["per_class_report"])
    error_dumps_off = sum(1 for config in configurations.values()
                          if not config["ExperimentConfiguration"]["evaluation"]["error_dumps"]["activated"])
    save_predictions_on = sum(1 for config in configurations.values()
                              if config["ExperimentConfiguration"]["evaluation"]["save_predictions"])
    balanced_weighting_on = sum(1 for config in configurations.values()
                                if config["ClassificationHead"]["class_weighting"] == "balanced")

    # Verify live evaluation constants against the numbers parsed from classification.md
    temperature_grid: List[float] = read_module_constant(module_path=repository_root / TEMPERATURE_EXPLORER_PATH,
                                                         constant_name="TEMPERATURE_GRID")
    maximum_explorer_classes = read_module_constant(module_path=repository_root / TEMPERATURE_EXPLORER_PATH,
                                                    constant_name="MAXIMUM_EXPLORER_CLASSES")
    score_bins = read_module_constant(module_path=repository_root / TEMPERATURE_EXPLORER_PATH,
                                      constant_name="NUMBER_SCORE_BINS")
    maximum_curve_points = read_module_constant(module_path=repository_root / SCORE_CURVES_PATH,
                                                constant_name="MAXIMUM_CURVE_POINTS")
    image_dpi = read_module_constant(module_path=repository_root / CONFUSION_MATRIX_PATH,
                                     constant_name="IMAGE_DOTS_PER_INCH")
    maximum_dense_classes = read_module_constant(module_path=repository_root / CLASSIFICATION_METRICS_PATH,
                                                 constant_name="MAXIMUM_DENSE_CONFUSION_CLASSES")
    multi_label_threshold = read_module_constant(module_path=repository_root / CLASSIFICATION_TRAINER_PATH,
                                                 constant_name="MULTI_LABEL_THRESHOLD")

    if len(temperature_grid) != facts["p3.temperature_count"] or maximum_explorer_classes != facts["p3.shown_classes"]:
        raise ValueError("Temperature explorer grid or drawn class cap disagrees with temperature_explorer.py.")
    if maximum_curve_points != facts["m4.curve_points"]:
        raise ValueError("Curve point cap disagrees with score_curves.py MAXIMUM_CURVE_POINTS.")
    if image_dpi != facts["p5.figures_dpi"]:
        raise ValueError("Figure DPI disagrees with confusion_matrix.py IMAGE_DOTS_PER_INCH.")

    return {
        "configuration.total_files": len(configurations),
        "configuration.per_class_report_on_count": per_class_report_on,
        "configuration.per_class_report_off_count": len(configurations) - per_class_report_on,
        "configuration.error_dumps_off_count": error_dumps_off,
        "configuration.save_predictions_on_count": save_predictions_on,
        "configuration.save_predictions_off_count": len(configurations) - save_predictions_on,
        "configuration.balanced_weighting_count": balanced_weighting_on,
        "code.score_bins": score_bins,
        "code.maximum_dense_classes": maximum_dense_classes,
        "code.multi_label_threshold": multi_label_threshold,
    }


def derive_facts(facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes derived chart data, memory sizes, sort counts and chapter navigation counters from the parsed report
    facts, checking every derived number against the audit report so stale patterns stop the build immediately.

    Args:
        facts (Dict[str, Any]): Raw facts read from classification.md.

    Returns:
        Dict[str, Any]: Derived numeric facts, chart series and navigation counters.

    Raises:
        ValueError: If any recomputed memory size, sort count or sync count disagrees with the report.
    """
    # P1: float32 probabilities table (N x K x 4 bytes), duplicate from torch.cat, and boolean positive mask (N x K)
    # in decimal gigabytes (matching the report's 1.65-4.37, 411-1.1 and 9.8 values) plus binary gibibytes for precision
    low_images = parse_latex_number(written=facts["p1.low_images_text"])
    high_images = parse_latex_number(written=facts["p1.high_images_text"])
    class_count = parse_latex_number(written=facts["p1.class_count_text"])
    table_low, table_high = low_images * class_count * 4 / 1e9, high_images * class_count * 4 / 1e9
    mask_low, mask_high = low_images * class_count / 1e9, high_images * class_count / 1e9
    peak_low, peak_high = 2 * table_low + mask_low, 2 * table_high + mask_high
    if round(table_low, 2) != facts["p1.reported_table_low"] or round(table_high, 2) != facts["p1.reported_table_high"] \
            or abs(mask_low * 1000 - facts["p1.reported_mask_low_megabytes"]) >= 1 or \
            round(mask_high, 1) != facts["p1.reported_mask_high"] or round(peak_high, 1) != facts["p1.reported_peak_high"]:
        raise ValueError("Large-K evaluation table sizes recomputed from N and K disagree with classification.md.")
    if round(class_count * 4 / 1000) != facts["p1.stride_kilobytes"]:
        raise ValueError("Column stride recomputed from K disagrees with classification.md.")

    # M3: ImageNet-22k 1-sample-per-class test split total classes (present + absent)
    total_imagenet_classes = facts["m3.single_image_classes"] + facts["m3.absent_classes"]
    if total_imagenet_classes != facts["m3.reported_sorts"]:
        raise ValueError("Present and absent ImageNet-22k classes do not add up to the report total.")

    # P3 and P4: verify sort count and per-batch sync bounds against their factors
    if facts["p3.temperature_count"] * facts["p3.shown_classes"] != facts["p3.sorts"] or \
            facts["p4.per_sample_low"] * facts["p4.batch_size"] != facts["p4.syncs_low"] or \
            facts["p4.per_sample_high"] * facts["p4.batch_size"] != facts["p4.syncs_high"]:
        raise ValueError("Temperature explorer sorts or dump_errors sync counts disagree with their factors.")

    # Navigation counts derived from the report scorecard so chapter agendas and screen markers never hardcode counts
    metric_findings_total = facts["scorecard.metrics"] + facts["scorecard.metrics_grouped"]
    speed_findings_total = facts["scorecard.speed"] + facts["scorecard.speed_grouped"] - \
        SHARED_SPEED_CROSS_REFERENCE_BULLETS
    derived: Dict[str, Any] = {
        "m3.total_classes": total_imagenet_classes,
        "m3.class_bars": [facts["m3.single_image_classes"], facts["m3.absent_classes"]],
        "p1.low_images": low_images,
        "p1.high_images": high_images,
        "p1.class_count": class_count,
        "p1.bytes_per_float32": 4,
        "p1.table_low": round(table_low, 2),
        "p1.table_high": round(table_high, 2),
        "p1.mask_low": round(mask_low, 2),
        "p1.mask_high": round(mask_high, 2),
        "p1.peak_low": round(peak_low, 1),
        "p1.peak_high": round(peak_high, 1),
        "p1.peak_high_rounded": round(peak_high),
        "p1.list_values": [round(table_low, 2), round(table_high, 2)],
        "p1.mask_values": [round(mask_low, 2), round(mask_high, 2)],
        "p2.milliseconds_bars": [facts["p2.fp32_milliseconds"], facts["p2.bf16_milliseconds"]],
        "p2.head_share_bars": [facts["p2.fp32_head_share"], facts["p2.bf16_head_share"]],
        "p5.classification_smaller_count": facts["scorecard.speed_grouped"] - SHARED_SPEED_CROSS_REFERENCE_BULLETS,
        "nav.chapters_total": CHAPTER_COUNT,
        "nav.metric_total": metric_findings_total,
        "nav.speed_total": speed_findings_total,
        "nav.closing_total": CLOSING_TOPIC_COUNT,
        "nav.story_steps": STORY_STEP_COUNT,
        "nav.smaller_parts": SMALLER_PART_COUNT,
    }

    # Add 1-based position integers up to the largest chapter count so markers quote {{classification_part_2.nav.pos_N}}
    max_position = max(CHAPTER_COUNT, STORY_STEP_COUNT, metric_findings_total, speed_findings_total,
                       CLOSING_TOPIC_COUNT)
    for position in range(1, max_position + 1):
        derived[f"nav.pos_{position}"] = position
    return derived


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Reads every fact needed by the three chapters of 04_classification_part_2 from classification.md,
    audit_actions_taken.md, live classification configurations and live evaluation modules.

    Args:
        output_folder (Path): Figures cache folder receiving facts.json.
        experiments_folder (Path): Folder holding documentation/task_audit reports.
        force (bool): Unused, since no image files are cached on disk.

    Returns:
        Dict[str, Any]: All facts of the classification_part_2 series, keyed by name.
    """
    facts = build_series_facts(report_path=experiments_folder / REPORT_NAME, fact_patterns=FACT_PATTERNS,
                               derive_facts=derive_facts)
    facts.update(read_actions_taken_facts(actions_path=experiments_folder / ACTIONS_TAKEN_NAME))
    repository_root = find_repository_root()
    facts.update(read_code_and_configuration_facts(facts=facts, repository_root=repository_root))
    return facts
