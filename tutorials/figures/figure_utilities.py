"""
Helpers shared by the figure scripts of the tutorial videos (tutorials/figures/<series>/), which make_figures.py runs
with the Python of the repository at every build: the real runs and repository files the figures are drawn from, named
in tutorials/tutorial_sources.yaml, or their committed copies in tutorials/run_snapshots (dataset paths pointed at its
datasets/ folder, outputs of the families that need a checkpoint or a file the snapshot leaves out restored from its
figure_reuse/ folder); the palette, the chart size and the Inter and Hack fonts of the video frames
(tutorial_builder/layout.py and its fonts folder, of the tutorial-video-builder package the build puts on the import
path), so that a chart sits on the card of an image scene like the text around it; the PNG files written at their exact
pixel size and the pixel boxes of their panels, which the storyboards use as highlight boxes and reveal regions through
the facts; the trained model of the classification run, read on the CPU with its input images, for the model figures
of the foundations and classification series; the header, metric and interval lines of a console summary cut from the
log of a run written again by the console formatter of the current code with their logged values, and the counts of
those lines read with or without their grouped digits, for the console summary scenes; and the
reuse of the expensive figures between builds unless forced, their facts kept in a small JSON file next to them.
"""

import functools
import json
import math
import re

import cv2
import matplotlib
import numpy
import torch
import yaml

from matplotlib import font_manager, pyplot
from pathlib import Path
from PIL import Image
from typing import Any, Dict, List, Optional, Tuple, Type

from tutorial_builder.layout import (CARD_BORDER_COLOUR, CARD_COLOUR, DIM_TEXT_COLOUR,
                                     MONOSPACE_BOLD_FONT_PATH, MONOSPACE_FONT_PATH, NAMED_COLOURS,
                                     SANS_BOLD_FONT_PATH, SANS_FONT_PATH, SANS_SEMIBOLD_FONT_PATH,
                                     TEXT_COLOUR, VIEWPORT_HEIGHT, VIEWPORT_WIDTH)
from tutorial_builder.figure_context import find_repository_root, find_sources_file, read_thread_count
from vision_training.configuration_processing.configuration_loader import load_configuration
from vision_training.data.preprocessing import preprocess_image, read_image
from vision_training.models.model_loading import load_trained_model
from vision_training.models.task_model import TaskModel
from vision_training.trainers.base_trainer import BaseTrainer
from vision_training.trainers.checkpointing import (get_checkpoint_file, get_checkpoint_path,
                                                    get_last_checkpoint_iteration)
from vision_training.trainers.metric_tracking import BEST_MARKER, MetricTracker

# Charts drawn without a window: the figure scripts run in a subprocess of the build, a display being there or not
matplotlib.use(backend="Agg")

# Size of the charts in pixels: the viewport of an image scene, so that a chart is shown without scaling, at 100 dots
# per inch, the sizes of the texts being given in pixels and converted to points
CHART_WIDTH = VIEWPORT_WIDTH
CHART_HEIGHT = VIEWPORT_HEIGHT
DOTS_PER_INCH = 100
POINTS_PER_PIXEL = 72 / DOTS_PER_INCH

# Colours of the charts in matplotlib notation, those of the video frames: the card surface the figures are shown on,
# its border for the grids and axes, the primary and secondary text greys, and the series in the order of the
# categorical palette of the frames (blue, aqua, yellow, magenta, violet), validated against the card surface
SURFACE_COLOUR = "#%02x%02x%02x" % CARD_COLOUR
GRID_COLOUR = "#%02x%02x%02x" % CARD_BORDER_COLOUR
TEXT_PRIMARY_COLOUR = "#%02x%02x%02x" % TEXT_COLOUR
TEXT_SECONDARY_COLOUR = "#%02x%02x%02x" % DIM_TEXT_COLOUR
SERIES_COLOURS = ["#%02x%02x%02x" % NAMED_COLOURS[colour_name] for colour_name in
                  ["blue", "aqua", "yellow", "magenta", "violet"]]

# Font families of the charts, registered from the fonts of the builder: Inter for the text, Hack for the file names
# and the configuration excerpts
SANS_FONT_FAMILY = "Inter"
MONOSPACE_FONT_FAMILY = "Hack"

# Pixels added on every side of the plot area of a panel to make its reveal region, wide enough for the end dots drawn
# over the edges of the axes
REVEAL_MARGIN = 14

# Test image of the model figures of the foundations and classification series, a star of the synthetic shapes test
# split read from the test folder of the classification run (a cyan star of about 140 pixels inside a flat magenta
# image, predicted star by the last checkpoint of the run), and the category find_star_image checks it holds
STAR_IMAGE_NAME = "test_007279.png"
STAR_CATEGORY_NAME = "star"

# Significant digits kept in the facts, so that a change of a fact shows in a diff of facts.json without the noise of
# the last digits of a float
FACT_SIGNIFICANT_DIGITS = 6

# Prefix of the metric lines of a console summary, and their pattern once their colours are removed, whatever code
# printed the log: the split, the display name, the value (a rate between 0 and 1 in the runs trained before
# 2026-11-12, with its percent sign since), its change since the previous summary (that of a rate between 0 and 1, then
# in "points", then with the percent sign) and the best marker
CONSOLE_METRIC_LINE_PREFIX = "Moving Average of "
CONSOLE_METRIC_LINE_PATTERN = re.compile(
    pattern=rf"^{CONSOLE_METRIC_LINE_PREFIX}(?P<split_name>Train|Valid) (?P<display_name>.+?) +: +"
            rf"(?P<value>-?\d+\.\d+)(?P<value_percent> ?%)?(?: +(?P<change>[+-]\d+\.\d+)(?P<change_unit> ?%| points)?)?"
            rf"(?: +(?P<best_marker>{BEST_MARKER}))?$")

# Colour codes of the console, removed from the metric lines the current formatter writes again
CONSOLE_COLOUR_PATTERN = re.compile(pattern=r"\x1b\[[0-9;]*m")

# A count or speed of the header and interval lines of a console summary, whatever code printed the log: plain digits
# in the runs trained before 2026-11-25 ("6656000", "1234.5"), digits grouped by three since ("6 656 000", "1 234.5"),
# read by parse_console_number
CONSOLE_NUMBER_PATTERN = r"\d+(?: \d{3})*(?:\.\d+)?"

# Header line of a console summary between its bars, its sample name ("Images", "Sequences", "Pairs") and the frame
# throughput cell of the sequence tasks, and the two interval lines closing the summary, the validation line only
# printed by a run that validates
CONSOLE_HEADER_PATTERN = re.compile(
    pattern=rf"^\| *Iteration: (?P<iterations>{CONSOLE_NUMBER_PATTERN}) *\| *Total (?P<sample_name>\w+): "
            rf"(?P<total_samples>{CONSOLE_NUMBER_PATTERN}) *\| *Interval \w+: (?P<interval_samples>"
            rf"{CONSOLE_NUMBER_PATTERN}) *\| *Throughput: (?P<samples_per_second>{CONSOLE_NUMBER_PATTERN}) \w+ Per "
            rf"Second *\|(?: *(?P<frames_per_second>{CONSOLE_NUMBER_PATTERN}) Frames Per Second *\|)?$")
CONSOLE_INTERVAL_LINE_PATTERN = re.compile(
    pattern=rf"^Interval Of (?P<interval_iterations>{CONSOLE_NUMBER_PATTERN}) Iterations Took (?P<hours>\d+):"
            rf"(?P<minutes>\d\d):(?P<seconds>\d\d)\.$")
CONSOLE_VALIDATION_LINE_PATTERN = re.compile(
    pattern=rf"^Validation Iterations In This Interval: (?P<validation_count>{CONSOLE_NUMBER_PATTERN}) \(Ratio: "
            rf"Every (?P<validation_ratio>{CONSOLE_NUMBER_PATTERN}) Training Iterations\)\.$")


def read_tutorial_sources() -> Dict[str, Any]:
    """
    Reads tutorials/tutorial_sources.yaml, the real runs and repository files the figure scripts draw from, so that a
    run trained again under another name only changes that file.

    Returns:
        Dict[str, Any]: The 'runs', 'repository_files' and 'snapshots' sections.

    Raises:
        FileNotFoundError: If the sources file is missing.
    """
    if not find_sources_file().exists():
        raise FileNotFoundError(f"No sources file {find_sources_file()}: it names the runs read by the figure scripts.")
    return yaml.safe_load(find_sources_file().read_text(encoding="utf-8"))


def find_run_folder(experiments_folder: Path, run_key: str) -> Path:
    """
    Finds the folder of a real run of tutorial_sources.yaml in the experiments folder of the build, so that a missing
    run stops the build with what it takes to make it again (its 'trained_with') rather than with a bare missing file.

    Args:
        experiments_folder (Path): The experiments folder of the build (--experiments-folder of make_figures.py).
        run_key (str): The name of the run under 'runs', e.g. "classification".

    Returns:
        Path: The run folder.

    Raises:
        KeyError: If the run is not in the sources file or has no single 'folder'.
        FileNotFoundError: If the run folder does not exist.
    """
    runs = read_tutorial_sources()["runs"]
    if run_key not in runs or "folder" not in runs[run_key]:
        raise KeyError(f"No run {run_key} with a 'folder' in {find_sources_file()}, whose runs are {sorted(runs)}.")
    run_folder = experiments_folder / runs[run_key]["folder"]
    if not run_folder.is_dir():
        raise FileNotFoundError(f"No run folder {run_folder} for the {run_key} run of {find_sources_file()}: make it "
                                f"again with {runs[run_key]['trained_with']}, then update its folder in "
                                f"{find_sources_file().name} if its run name changed.")
    return run_folder


def find_repository_file(file_key: str) -> Path:
    """
    Finds a file of the repository named under 'repository_files' of tutorial_sources.yaml (the benchmark results, the
    configuration of the learning rate schedule), relative to the repository root.

    Args:
        file_key (str): The name of the file under 'repository_files', e.g. "benchmark_results".

    Returns:
        Path: The absolute path of the file.

    Raises:
        KeyError: If the sources file does not name the file.
        FileNotFoundError: If the file does not exist.
    """
    repository_files = read_tutorial_sources()["repository_files"]
    if file_key not in repository_files:
        raise KeyError(f"No repository file {file_key} in {find_sources_file()}, whose files are "
                       f"{sorted(repository_files)}.")
    file_path = find_repository_root() / repository_files[file_key]
    if not file_path.exists():
        raise FileNotFoundError(f"No file {file_path} for the repository file {file_key} of {find_sources_file()}.")
    return file_path


def find_snapshot_root() -> Path:
    """
    Finds the folder of the committed run snapshots (folder of the 'snapshots' section of tutorial_sources.yaml), which
    mirrors the experiments folder with the small files the figure scripts read, so that a machine without the runs
    builds every series with --experiments-folder pointing at it.

    Returns:
        Path: The absolute snapshot folder.
    """
    return find_repository_root() / read_tutorial_sources()["snapshots"]["folder"]


def is_snapshot_folder(folder: Path) -> bool:
    """
    Tells whether a run folder is read from the committed snapshots rather than from the real runs, in which case its
    checkpoints are absent, its dataset files come from datasets/ of the snapshot folder and the figures that need a
    checkpoint come from figure_reuse/ of the snapshot folder.

    Args:
        folder (Path): The run folder, or any folder of the experiments folder of the build.

    Returns:
        bool: Whether the folder is inside the snapshot folder.
    """
    return folder.resolve().is_relative_to(find_snapshot_root().resolve())


def resolve_dataset_path(path: Any, snapshot_mode: bool) -> Path:
    """
    Gives the dataset file or folder a figure script reads: the path written in a configuration on the machine of the
    runs (its '${DATA_ROOT}' and '${EXPERIMENTS_ROOT}' placeholders replaced from tutorial_sources.yaml when present),
    or, for a run read from the snapshots, the same path under datasets/ of the snapshot folder when it starts with
    the recorded data root of tutorial_sources.yaml, so that the snapshot build never reads the datasets of the
    machine (and fails loudly on a dataset file the snapshot does not hold).

    Args:
        path (Any): The path, a string or a Path, as written in the configuration.
        snapshot_mode (bool): Whether the run is read from the snapshots (is_snapshot_folder of its run folder).

    Returns:
        Path: The path to read.
    """
    recorded_data_root = Path(read_tutorial_sources()["snapshots"]["recorded_data_root"])
    original_path = Path(replace_recorded_placeholders(value=str(path)))
    if not snapshot_mode or not original_path.is_relative_to(recorded_data_root):
        return original_path
    return find_snapshot_root() / "datasets" / original_path.relative_to(recorded_data_root)


def replace_recorded_placeholders(value: Any, recorded_roots: Optional[Dict[str, str]] = None) -> Any:
    """
    Replaces the '${DATA_ROOT}' and '${EXPERIMENTS_ROOT}' placeholders of a tracked configuration of
    vision_training/configurations (or of a saved run configuration written with them) by the roots of the machine of
    the runs (recorded_data_root and recorded_experiments_root of the snapshots in tutorial_sources.yaml), in every
    string of a configuration or in its text, so that a figure script compares the configuration with the saved
    configuration of a run, and reads or checks its files, as on that machine, without reading the .env of the machine
    that builds the videos.

    Args:
        value (Any): A configuration, one of its sections or values, or the text of a configuration file.
        recorded_roots (Optional[Dict[str, str]]): Optional pre-read mapping of placeholder names to roots, used by
            recursive calls so tutorial_sources.yaml is read only once when a placeholder is found.

    Returns:
        Any: The same structure with its placeholders replaced.

    Raises:
        ValueError: If a placeholder names another variable, which the runs did not record.
    """
    if isinstance(value, dict):
        return {key: replace_recorded_placeholders(value=item, recorded_roots=recorded_roots)
                for key, item in value.items()}
    if isinstance(value, list):
        return [replace_recorded_placeholders(value=item, recorded_roots=recorded_roots) for item in value]
    if not isinstance(value, str) or "${" not in value:
        return value
    if recorded_roots is None:
        snapshots = read_tutorial_sources()["snapshots"]
        recorded_roots = {"DATA_ROOT": snapshots["recorded_data_root"],
                          "EXPERIMENTS_ROOT": snapshots["recorded_experiments_root"]}
    replaced_value = value
    for name, root in recorded_roots.items():
        replaced_value = replaced_value.replace(f"${{{name}}}", root)
    if "${" in replaced_value:
        raise ValueError(f"A placeholder of '{value[:200]}' is neither of the recorded roots "
                         f"{sorted(recorded_roots)} of tutorial_sources.yaml: record its value on the machine of the "
                         f"runs.")
    return replaced_value


def remap_recorded_dataset_paths(value: Any, recorded_data_root: Optional[str] = None) -> Any:
    """
    Replaces, in a configuration read from the snapshots, every string path under the recorded data root by its copy
    under datasets/ of the snapshot folder (resolve_dataset_path), whatever section holds it (the data folders of
    ExperimentConfiguration, the mapping file of Data.label_mapping), so that the code of the repository given that
    configuration reads the committed dataset files.

    Args:
        value (Any): A configuration, or one of its sections or values.
        recorded_data_root (Optional[str]): Optional pre-read recorded data root, passed down recursive calls so
            tutorial_sources.yaml is read once per configuration.

    Returns:
        Any: The same structure with its dataset paths replaced.
    """
    if recorded_data_root is None:
        recorded_data_root = read_tutorial_sources()["snapshots"]["recorded_data_root"]
    if isinstance(value, dict):
        return {key: remap_recorded_dataset_paths(value=item, recorded_data_root=recorded_data_root)
                for key, item in value.items()}
    if isinstance(value, list):
        return [remap_recorded_dataset_paths(value=item, recorded_data_root=recorded_data_root) for item in value]
    if isinstance(value, str) and value.startswith(recorded_data_root.rstrip("/") + "/"):
        return str(resolve_dataset_path(path=value, snapshot_mode=True))
    return value


def describe_run_label(experiments_folder: Path, run_folder: Path) -> str:
    """
    Gives the label of a run drawn on the figures and written in the facts, the run folder relative to the experiments
    folder under the name of tutorial_sources.yaml (experiments_label), so that a build from the snapshots draws the
    same label as a build from the real runs.

    Args:
        experiments_folder (Path): The experiments folder of the build.
        run_folder (Path): The run folder, inside it.

    Returns:
        str: The label, e.g. "tutorial_runs/readme_screenshots/CLS_..._MC9".
    """
    experiments_label = read_tutorial_sources()["snapshots"]["experiments_label"]
    return f"{experiments_label}/{run_folder.relative_to(experiments_folder)}"


def restore_committed_figures(output_folder: Path, family_folder: str) -> bool:
    """
    Copies into the figures folder of a series the committed outputs of a family of figures that needs a checkpoint,
    or a file the snapshots leave out such as the training labels of a dataset (figure_reuse/<series>/<family folder>
    of the snapshot folder: its reuse JSON file and the figures it lists), so that a build without those inputs reuses
    them through read_reused_facts. A family calls it only when its inputs are absent; the files already in the figures
    folder are kept.

    Args:
        output_folder (Path): The figures folder of the series (its name is the series).
        family_folder (str): The folder of the family inside it, e.g. "model".

    Returns:
        bool: Whether committed outputs were found and copied.
    """
    # Find the committed outputs of the family, written by tutorials/make_run_snapshots.py
    committed_folder = find_snapshot_root() / "figure_reuse" / output_folder.name / family_folder
    if not committed_folder.is_dir():
        return False
    # Copy every committed file that the figures folder does not hold yet, keeping the folder layout of the family
    for committed_path in sorted(committed_folder.rglob("*")):
        destination_path = output_folder / family_folder / committed_path.relative_to(committed_folder)
        if committed_path.is_dir():
            destination_path.mkdir(parents=True, exist_ok=True)
        elif not destination_path.exists():
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            destination_path.write_bytes(data=committed_path.read_bytes())
    print(f"Restored the committed figures of {committed_folder} (their checkpoint or input files are not in the run "
          f"read)")
    return True


def read_run_configuration(run_folder: Path) -> Dict[str, Any]:
    """
    Reads the training configuration saved in a run folder, which gives its dataset folders, its image settings and
    the settings of its model, as the run used them: any '${DATA_ROOT}' or '${EXPERIMENTS_ROOT}' placeholders saved in
    it are replaced from tutorial_sources.yaml (replace_recorded_placeholders), and for a run read from the snapshots,
    its dataset paths point at the committed dataset files (remap_recorded_dataset_paths).

    Args:
        run_folder (Path): The run folder.

    Returns:
        Dict[str, Any]: The configuration, with its ExperimentConfiguration, Optimization, Data and model sections.
    """
    configuration = replace_recorded_placeholders(
        value=load_configuration(configuration_path=run_folder / "training_configuration.yaml"))
    if is_snapshot_folder(folder=run_folder):
        return remap_recorded_dataset_paths(value=configuration)
    return configuration


def build_console_metric_tracker(run_folder: Path, trainer_class: Type[BaseTrainer],
                                 trainer_attributes: Dict[str, Any]) -> MetricTracker:
    """
    Builds the console metric tracker of a run as its trainer builds it, with the tracked metrics and rates of the
    current code, so that the console summary scenes of the series show a summary cut from the log of an older run in
    the columns and units a run trained today prints (reformat_console_summary). The trainer is made without its
    constructor, which would build the loaders and the model; the base distillation flag ('distills') is derived from
    the saved run configuration as BaseTrainer sets it, and any task-specific attributes read by its metric lists are
    set from trainer_attributes.

    Args:
        run_folder (Path): The run, whose saved configuration gives the batch size, the validation ratio and whether
            knowledge distillation is active.
        trainer_class (Type[BaseTrainer]): The trainer of the run, e.g. DetectionTrainer.
        trainer_attributes (Dict[str, Any]): The attributes read by get_tracked_metrics and get_percent_tracked_metrics
            of the trainer, e.g. {"method": "simclr"} for the self-supervised trainer,
            {"decorrelation_activated": False} for the sequence trainers, {} for the detection trainers.

    Returns:
        MetricTracker: The tracker, without previous or best values.
    """
    # Trainer holding the base attributes read by the metric lists, plus the task-specific attributes given by caller
    run_configuration = read_run_configuration(run_folder=run_folder)
    trainer = object.__new__(trainer_class)
    distillation_configuration = run_configuration["Distillation"] if "Distillation" in run_configuration else None
    trainer.distills = (distillation_configuration is not None and
                        distillation_configuration["teacher_experiment_folder"] is not None)
    for attribute_name, attribute_value in trainer_attributes.items():
        setattr(trainer, attribute_name, attribute_value)

    # Tracker set up with the settings of the run, as BaseTrainer sets it up
    experiment_configuration = run_configuration["ExperimentConfiguration"]
    return MetricTracker(tracked_metrics_mapping=trainer.get_tracked_metrics(),
                         batch_size=int(experiment_configuration["batch_size"]),
                         validation_iteration_ratio=int(experiment_configuration["validation_iteration_ratio"]),
                         sample_name=trainer_class.SAMPLE_NAME, counts_frames=trainer_class.COUNTS_FRAMES,
                         percent_metric_keys=trainer.get_percent_tracked_metrics())


def reformat_console_metric_line(line: str, metric_tracker: MetricTracker) -> str:
    """
    Writes a metric line of a console summary read from the log of a run again with the console formatter of the
    current code (MetricTracker.format_metric_line), keeping its logged value, change and best marker, so that a scene
    shows the columns and units a run trained today prints even from a log of an older code: rates logged between 0
    and 1 or with their percent sign, their changes between 0 and 1, in "points" or with the percent sign.

    Args:
        line (str): The metric line of the log, its colours and links removed.
        metric_tracker (MetricTracker): The tracker of the run (build_console_metric_tracker), whose previous and best
            values of the metric of the line are set from the log before it writes the line.

    Returns:
        str: The line as the current formatter prints it, its colours removed.

    Raises:
        ValueError: If the line is not a metric line, names a metric the trainer does not track, writes a value the
            trainer does not track as a rate with a percent sign, writes a change in another unit than its value, or
            holds a best marker without a change.
    """
    line_match = CONSOLE_METRIC_LINE_PATTERN.match(string=line.rstrip())
    if line_match is None:
        raise ValueError(f"Expected a console summary metric line matching {CONSOLE_METRIC_LINE_PATTERN.pattern!r}, "
                         f"got {line!r}.")
    split_name, display_name = line_match.group("split_name"), line_match.group("display_name")
    metric_keys = {name: metric_key for metric_key, name in metric_tracker.tracked_metrics_mapping.items()}
    if display_name not in metric_keys:
        raise ValueError(f"Expected one of the tracked metrics {list(metric_keys)} in the console line {line!r}.")
    metric_key = metric_keys[display_name]

    # A logged percent sign only on a rate, and a change in the unit of its value
    logged_in_percent = line_match.group("value_percent") is not None
    change_text = line_match.group("change")
    if logged_in_percent and metric_key not in metric_tracker.percent_metric_keys:
        raise ValueError(f"Expected {display_name} without a percent sign, as the trainer does not track it as a rate, "
                         f"in the console line {line!r}.")
    if change_text is not None and (line_match.group("change_unit") is not None) != logged_in_percent:
        raise ValueError(f"Expected the change of {display_name} in the unit of its value in the console line "
                         f"{line!r}.")
    if change_text is None and line_match.group("best_marker") is not None:
        raise ValueError(f"Expected a change before the best marker in the console line {line!r}.")

    # The tracker receives the rates between 0 and 1, a log written in percent giving them and their changes times 100
    scale = 100.0 if logged_in_percent else 1.0
    current_value = float(line_match.group("value")) / scale

    # A logged change comes back from a previous value set that far from the value, and a logged best marker from a
    # best value any value beats, the value itself standing as the best when the log marked none
    if change_text is None:
        metric_tracker.previous_values[split_name].pop(metric_key, None)
    else:
        metric_tracker.previous_values[split_name][metric_key] = current_value - float(change_text) / scale
        unbeaten_value = math.inf if metric_tracker.is_lower_better(metric_key=metric_key) else -math.inf
        metric_tracker.best_values[split_name][metric_key] = (unbeaten_value if line_match.group("best_marker") else
                                                              current_value)
    formatted_line = metric_tracker.format_metric_line(split_name=split_name, metric_key=metric_key,
                                                       display_name=display_name, current_value=current_value)
    return CONSOLE_COLOUR_PATTERN.sub(repl="", string=formatted_line)


def parse_console_number(text: str) -> float:
    """
    Reads a count or speed of the header and interval lines of a console log (CONSOLE_NUMBER_PATTERN), with or without
    the spaces grouping its digits by three, for the figure scripts that quote the throughputs, iterations and
    interval lengths of a run.

    Args:
        text (str): The number as logged, e.g. "6656000", "6 656 000" or "1 234.5".

    Returns:
        float: The number.

    Raises:
        ValueError: If the text is not a number of the console log.
    """
    if re.fullmatch(pattern=CONSOLE_NUMBER_PATTERN, string=text) is None:
        raise ValueError(f"Expected a console number matching {CONSOLE_NUMBER_PATTERN!r}, got {text!r}.")
    return float(text.replace(" ", ""))


def read_console_header_iteration(line: str) -> Optional[int]:
    """
    Reads the iteration of a console summary header (CONSOLE_HEADER_PATTERN), with or without its grouped digits, so
    that the figure scripts find the summary of an iteration in the log of a run.

    Args:
        line (str): A line of the log, its colours removed.

    Returns:
        Optional[int]: The iteration of the summary, or None when the line is not a summary header.
    """
    header_match = CONSOLE_HEADER_PATTERN.match(string=line.rstrip())
    return None if header_match is None else int(parse_console_number(text=header_match.group("iterations")))


def reformat_console_header(line: str, metric_tracker: MetricTracker) -> str:
    """
    Writes the header line of a console summary read from the log of a run again with the console formatter of the
    current code (MetricTracker.format_summary_header), keeping its logged iteration, sample counts and throughputs,
    so that a scene shows the cells and grouped digits a run trained today prints even from a log of an older code.

    Args:
        line (str): The header line of the log, its colours removed.
        metric_tracker (MetricTracker): The tracker of the run (build_console_metric_tracker).

    Returns:
        str: The header as the current formatter prints it.

    Raises:
        ValueError: If the line is not a summary header, names other samples than the trainer of the tracker, or has
            a frame throughput cell when the trainer counts no frames, or none when it does.
    """
    header_match = CONSOLE_HEADER_PATTERN.match(string=line.rstrip())
    if header_match is None:
        raise ValueError(f"Expected a console summary header matching {CONSOLE_HEADER_PATTERN.pattern!r}, got "
                         f"{line!r}.")
    if header_match.group("sample_name") != metric_tracker.sample_name:
        raise ValueError(f"Expected {metric_tracker.sample_name} in the console summary header {line!r}.")
    logged_frames = header_match.group("frames_per_second")
    if (logged_frames is not None) != metric_tracker.counts_frames:
        raise ValueError(f"Expected {'a' if metric_tracker.counts_frames else 'no'} frame throughput cell in the "
                         f"console summary header {line!r}.")

    # Header of the logged values written by the current formatter
    return metric_tracker.format_summary_header(
        iterations=int(parse_console_number(text=header_match.group("iterations"))),
        total_samples=int(parse_console_number(text=header_match.group("total_samples"))),
        interval_samples=int(parse_console_number(text=header_match.group("interval_samples"))),
        samples_per_second=parse_console_number(text=header_match.group("samples_per_second")),
        frames_per_second=None if logged_frames is None else parse_console_number(text=logged_frames))


def reformat_console_interval_line(line: str, metric_tracker: MetricTracker) -> str:
    """
    Writes an interval line of a console summary read from the log of a run (its duration line or its validation
    line) again with the console formatter of the current code (MetricTracker.format_interval_duration_line and
    format_validation_count_line), keeping its logged values, so that a scene shows the grouped digits a run trained
    today prints.

    Args:
        line (str): The interval line of the log, its colours removed.
        metric_tracker (MetricTracker): The tracker of the run (build_console_metric_tracker), whose validation ratio
            the validation line must log.

    Returns:
        str: The line as the current formatter prints it.

    Raises:
        ValueError: If the line is neither interval line, or logs another validation ratio than the run.
    """
    duration_match = CONSOLE_INTERVAL_LINE_PATTERN.match(string=line.rstrip())
    if duration_match is not None:
        duration_seconds = (int(duration_match.group("hours")) * 3600 + int(duration_match.group("minutes")) * 60 +
                            int(duration_match.group("seconds")))
        return metric_tracker.format_interval_duration_line(
            interval_iterations=int(parse_console_number(text=duration_match.group("interval_iterations"))),
            duration_seconds=float(duration_seconds))

    # Validation line, whose ratio is the one of the run the tracker was built from
    validation_match = CONSOLE_VALIDATION_LINE_PATTERN.match(string=line.rstrip())
    if validation_match is None:
        raise ValueError(f"Expected a console interval line matching {CONSOLE_INTERVAL_LINE_PATTERN.pattern!r} or "
                         f"{CONSOLE_VALIDATION_LINE_PATTERN.pattern!r}, got {line!r}.")
    if int(parse_console_number(text=validation_match.group("validation_ratio"))) != \
            metric_tracker.validation_iteration_ratio:
        raise ValueError(f"Expected the validation ratio {metric_tracker.validation_iteration_ratio} of the run in "
                         f"the console line {line!r}.")
    return metric_tracker.format_validation_count_line(
        validation_interval_count=int(parse_console_number(text=validation_match.group("validation_count"))))


def reformat_console_summary(lines: List[str], metric_tracker: MetricTracker) -> List[str]:
    """
    Writes the header, metric and interval lines of a console summary read from the log of a run again with the
    console formatter of the current code (reformat_console_header, reformat_console_metric_line and
    reformat_console_interval_line), and its "=" and "-" rules at the width of the header written again, as the
    current code prints them, for the console summary scenes of the series.

    Args:
        lines (List[str]): The lines of the summary, their colours and links removed.
        metric_tracker (MetricTracker): The tracker of the run (build_console_metric_tracker).

    Returns:
        List[str]: The lines of the summary as the current formatter prints them, a line it does not print kept.
    """
    # Width of the rules: the header written again, or the rules as logged for lines cut without their header
    header_lines = [reformat_console_header(line=line, metric_tracker=metric_tracker) for line in lines
                    if line.startswith("|")]
    rule_width = len(header_lines[0]) if header_lines else None

    summary_lines = []
    for line in lines:
        # Every line the current formatter writes is written again, the other lines kept
        if line.startswith(CONSOLE_METRIC_LINE_PREFIX):
            summary_lines.append(reformat_console_metric_line(line=line, metric_tracker=metric_tracker))
        elif line.startswith("|"):
            summary_lines.append(reformat_console_header(line=line, metric_tracker=metric_tracker))
        elif line.startswith(("Interval Of ", "Validation Iterations In This Interval")):
            summary_lines.append(reformat_console_interval_line(line=line, metric_tracker=metric_tracker))
        elif rule_width is not None and line and set(line) in [{"="}, {"-"}]:
            summary_lines.append(line[0] * rule_width)
        else:
            summary_lines.append(line)
    return summary_lines


@functools.lru_cache(maxsize=1)
def register_fonts() -> None:
    """
    Registers the fonts of the video frames for matplotlib, once per process: Inter (regular, semibold and bold) for
    the text of the charts and Hack for their file names and configuration excerpts, read from the fonts folder of the
    builder (tutorial_builder.layout) so that every machine draws the same charts, Inter becoming the default family
    of the charts.

    Raises:
        FileNotFoundError: If a font file of the builder is missing.
    """
    for font_path in [SANS_FONT_PATH, SANS_SEMIBOLD_FONT_PATH, SANS_BOLD_FONT_PATH, MONOSPACE_FONT_PATH,
                      MONOSPACE_BOLD_FONT_PATH]:
        if not font_path.exists():
            raise FileNotFoundError(f"Missing font file {font_path}: the fonts of the videos live in "
                                    f"{font_path.parent}.")
        font_manager.fontManager.addfont(path=str(font_path))
    pyplot.rcParams["font.family"] = SANS_FONT_FAMILY


def format_thousands(value: float, position: int) -> str:
    """
    Formats an iteration tick of a chart with a thousands separator (1,500), the tick formatter of the training curves
    and benchmark panels.

    Args:
        value (float): The tick value.
        position (int): The position of the tick, given by matplotlib.

    Returns:
        str: The tick label.
    """
    return f"{value:,.0f}"


def style_chart_panel(axes: matplotlib.axes.Axes, title: str, x_label: str, y_label: Optional[str]) -> None:
    """
    Gives a chart panel the quiet anatomy of the reference charts of the videos: the card surface, a solid hairline
    grid and the left and bottom axes one step off the surface, secondary grey ticks and axis labels, and the title in
    the primary grey on the left. The limits, ticks and tick formats are set by every chart.

    Args:
        axes (matplotlib.axes.Axes): The panel.
        title (str): The title of the panel.
        x_label (str): The name of the horizontal axis.
        y_label (Optional[str]): The name of the vertical axis, or None for a panel sharing the scale of its left
            neighbour.
    """
    # Surface, hairline grid and the two axes kept, the others removed
    axes.set_facecolor(SURFACE_COLOUR)
    axes.grid(visible=True, color=GRID_COLOUR, linewidth=POINTS_PER_PIXEL, linestyle="-")
    axes.set_axisbelow(True)
    for side in ["top", "right"]:
        axes.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axes.spines[side].set_color(GRID_COLOUR)
        axes.spines[side].set_linewidth(POINTS_PER_PIXEL)

    # Ticks, axis labels and title
    axes.tick_params(axis="both", colors=TEXT_SECONDARY_COLOUR, labelsize=18 * POINTS_PER_PIXEL, length=0, pad=8)
    axes.set_xlabel(xlabel=x_label, color=TEXT_SECONDARY_COLOUR, fontsize=19 * POINTS_PER_PIXEL, labelpad=8)
    if y_label is not None:
        axes.set_ylabel(ylabel=y_label, color=TEXT_SECONDARY_COLOUR, fontsize=19 * POINTS_PER_PIXEL, labelpad=10)
    axes.set_title(label=title, color=TEXT_PRIMARY_COLOUR, fontsize=24 * POINTS_PER_PIXEL, loc="left", pad=14)


def save_figure(figure: matplotlib.figure.Figure, output_path: Path) -> None:
    """
    Writes a chart as a PNG file of its exact pixel size (its size in inches at DOTS_PER_INCH), on the card colour,
    the size the storyboards place it at and the frame of the pixel boxes of its facts, and refuses a file of another
    size, which would shift every box.

    Args:
        figure (matplotlib.figure.Figure): The chart.
        output_path (Path): The PNG file, its folder created if missing.

    Raises:
        ValueError: If the written file does not have the pixel size of the figure.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(fname=output_path, dpi=DOTS_PER_INCH, facecolor=SURFACE_COLOUR)

    # Size of the written file against the size of the figure
    expected_size = (round(figure.get_figwidth() * DOTS_PER_INCH), round(figure.get_figheight() * DOTS_PER_INCH))
    with Image.open(fp=output_path) as written_image:
        written_size = written_image.size
    if written_size != expected_size:
        raise ValueError(f"{output_path} was written at {written_size[0]}x{written_size[1]} pixels instead of the "
                         f"{expected_size[0]}x{expected_size[1]} of its figure.")


def compute_pixel_box(figure: matplotlib.figure.Figure, axes: matplotlib.axes.Axes, with_labels: bool,
                      margin: int) -> List[int]:
    """
    Gives the box of a chart panel in pixels of its PNG file from the top left corner, the box format of the
    storyboards: with its title and tick labels for a highlight box, or for a reveal region its plot area joined with
    the labels drawn on it (which may pass its edges), widened by a margin. It is measured on the figure as drawn, so
    that the boxes follow the fonts and the data.

    Args:
        figure (matplotlib.figure.Figure): The drawn figure.
        axes (matplotlib.axes.Axes): The panel.
        with_labels (bool): Whether the box holds the title and tick labels, the plot area and its labels otherwise.
        margin (int): The pixels added on every side.

    Returns:
        List[int]: The left, top, right and bottom of the box.
    """
    renderer = figure.canvas.get_renderer()
    if with_labels:
        box = axes.get_tightbbox(renderer=renderer)
    else:
        box = matplotlib.transforms.Bbox.union(bboxes=[axes.get_window_extent(renderer=renderer)] +
                                               [text.get_window_extent(renderer=renderer) for text in axes.texts])

    # Matplotlib measures from the bottom left corner, the storyboards from the top left corner
    figure_height = figure.bbox.height
    return [int(numpy.floor(box.x0)) - margin, int(numpy.floor(figure_height - box.y1)) - margin,
            int(numpy.ceil(box.x1)) + margin, int(numpy.ceil(figure_height - box.y0)) + margin]


def round_fact(value: float) -> float:
    """
    Rounds a measured value of a fact (an accuracy, a logit, a learning rate) to FACT_SIGNIFICANT_DIGITS significant
    digits, as a plain float that facts.json can hold, the storyboards formatting it further when they quote it.

    Args:
        value (float): The value, a Python, NumPy or PyTorch scalar.

    Returns:
        float: The rounded value.
    """
    return float(f"{float(value):.{FACT_SIGNIFICANT_DIGITS}g}")


def merge_facts(fact_groups: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Gathers the facts of the figure families of a series into the dictionary make_figures.py writes as facts.json,
    refusing a name given by two families, which would silently replace one of the two numbers.

    Args:
        fact_groups (List[Dict[str, Any]]): The facts of every family, keyed by their dotted names.

    Returns:
        Dict[str, Any]: Every fact of the series.

    Raises:
        ValueError: If two families give a fact of the same name.
    """
    merged_facts = {}
    for fact_group in fact_groups:
        repeated_names = sorted(set(merged_facts) & set(fact_group))
        if repeated_names:
            raise ValueError(f"The facts {repeated_names} are given by two figure families of the series.")
        merged_facts.update(fact_group)
    return merged_facts


def compute_file_fingerprint(file_paths: List[Path]) -> str:
    """
    Describes the files an expensive figure family reads (a predictions file, a checkpoint, a labels file) by their
    name, size in bytes and modification time in nanoseconds, the key a reused family is compared on, so that a run
    trained or evaluated again under the same name and the same paths makes its figures again instead of reusing those
    of the files it replaced.

    Args:
        file_paths (List[Path]): The files read by the family.

    Returns:
        str: The fingerprint, one "name:size:modification time" entry per file, joined by semicolons.

    Raises:
        FileNotFoundError: If one of the files is missing.
    """
    entries = []
    for file_path in file_paths:
        file_status = file_path.stat()
        entries.append(f"{file_path.name}:{file_status.st_size}:{file_status.st_mtime_ns}")
    return ";".join(entries)


def read_reused_facts(facts_path: Path, required_paths: List[Path], force: bool) -> Optional[Dict[str, Any]]:
    """
    Decides whether the expensive figures of a family (a checkpoint inference, the augmentation examples) are reused
    from a previous build: not when forced, nor when the JSON file of their facts is missing, nor when a figure it
    lists or a required path is missing; their facts are then read back from that file.

    Args:
        facts_path (Path): The JSON file written next to the figures by write_reused_facts.
        required_paths (List[Path]): The files that must exist besides those the JSON file lists, such as the figure
            of an augmentation type added to the repository since the last build.
        force (bool): Whether the figures are made again whatever is on disk (--force of make_figures.py).

    Returns:
        Optional[Dict[str, Any]]: The facts of the reused figures, or None when the figures must be made again.
    """
    if force or not facts_path.exists():
        return None
    record = json.loads(facts_path.read_text(encoding="utf-8"))
    listed_paths = [facts_path.parent / figure_name for figure_name in record["figures"]]
    if not all(path.exists() for path in listed_paths + required_paths):
        return None
    print(f"Reusing the figures of {facts_path.parent} listed in {facts_path.name} (--force makes them again)")
    return record["facts"]


def write_reused_facts(facts_path: Path, figure_paths: List[Path], facts: Dict[str, Any]) -> None:
    """
    Writes the JSON file that lets the next build reuse the expensive figures of a family: the figures it made,
    relative to the folder of the file, and their facts. It is written last and replaced in one step, so that a build
    stopped halfway never leaves a file naming figures that were not all written.

    Args:
        facts_path (Path): The JSON file, next to the figures.
        figure_paths (List[Path]): The figures of the family, in the folder of the file or below it.
        facts (Dict[str, Any]): The facts of the figures.
    """
    record = {"figures": sorted(str(path.relative_to(facts_path.parent)) for path in figure_paths), "facts": facts}
    temporary_path = facts_path.with_suffix(".json.tmp")
    temporary_path.write_text(data=json.dumps(obj=record, indent=2, sort_keys=True), encoding="utf-8")
    temporary_path.replace(target=facts_path)


def load_classification_model(run_folder: Path) -> Tuple[TaskModel, int]:
    """
    Rebuilds the trained model of the classification run at its last checkpoint, on the CPU and in evaluation mode,
    with the loader of the evaluation and deployment scripts of the repository, so that the model figures show what
    the trained network computes (its trained weights, not their moving average). The threads of PyTorch are limited
    to those of the build, the trainings keeping the processors.

    Args:
        run_folder (Path): The folder of the classification run.

    Returns:
        Tuple[TaskModel, int]: The model and the iteration of its checkpoint.

    Raises:
        FileNotFoundError: If the run has no checkpoint.
    """
    torch.set_num_threads(read_thread_count())
    checkpoint_iteration = get_last_checkpoint_iteration(weights_directory=run_folder / "Weights")

    # Iteration 0 means no checkpoint, for which get_checkpoint_path raises the error naming the folder
    checkpoint_path = get_checkpoint_path(experiment_folder=run_folder, iteration=checkpoint_iteration or None)
    model = load_trained_model(configuration_path=run_folder / "training_configuration.yaml",
                               checkpoint_path=checkpoint_path, device=torch.device("cpu"), use_averaged_weights=False)
    return model, checkpoint_iteration


def has_last_checkpoint(run_folder: Path) -> bool:
    """
    Tells whether the classification run holds the weight file of the last checkpoint of its registry, the one
    load_classification_model reads for the model figures of the foundations and classification series: a real run
    does, a run read from the committed run snapshots (its registry Weights/full-checkpoint copied, never its weights)
    does not, and its model families then take their outputs committed under figure_reuse/ of the snapshots.

    Args:
        run_folder (Path): The folder of the classification run.

    Returns:
        bool: Whether the weight file of the last checkpoint exists.
    """
    weights_directory = run_folder / "Weights"
    last_iteration = get_last_checkpoint_iteration(weights_directory=weights_directory)
    return last_iteration > 0 and get_checkpoint_file(weights_directory=weights_directory,
                                                      iteration=last_iteration).exists()


def find_star_image(run_configuration: Dict[str, Any]) -> Path:
    """
    Finds the test star of the model figures in the test split of the classification run, the image whose feature
    maps, gates, logits and probabilities the videos show, and checks in the labels.json of that split that it is a
    star, so that a dataset generated again (the images of the run were drawn without a seed, before --seed, the same
    file names then holding other shapes) stops the build instead of narrating another shape as the test star.

    Args:
        run_configuration (Dict[str, Any]): The saved configuration of the classification run.

    Returns:
        Path: The image file.

    Raises:
        FileNotFoundError: If the image is not in the test split of the run.
        ValueError: If the labels of the test split do not list the image, or list it under another category.
    """
    test_folder = Path(run_configuration["ExperimentConfiguration"]["test_data_folder"])
    image_path = test_folder / "data" / STAR_IMAGE_NAME
    if not image_path.exists():
        raise FileNotFoundError(f"No test star {image_path} in the test split of the classification run.")

    # Category of the image in the manifest of the test split, which must be the star
    manifest = json.loads((test_folder / "labels.json").read_text(encoding="utf-8"))
    category_names = {category["id"]: category["name"] for category in manifest["categories"]}
    image_categories = [category_names[sample["category_id"]] for sample in manifest["samples"]
                        if sample["file_name"] == STAR_IMAGE_NAME]
    if image_categories != [STAR_CATEGORY_NAME]:
        raise ValueError(f"The test star {STAR_IMAGE_NAME} is labelled {image_categories} in "
                         f"{test_folder}/labels.json, expected [{STAR_CATEGORY_NAME!r}]: pick STAR_IMAGE_NAME again "
                         f"among the stars of that split.")
    return image_path


def read_network_input(image_path: Path, image_size: int, keep_ratio: bool) -> torch.Tensor:
    """
    Reads an image the way the data loaders of the repository do (read_image and preprocess_image, BGR, resized to
    the square input of the network), as the [1, 3, H, W] float tensor in [0, 255] the model expects.

    Args:
        image_path (Path): The image file.
        image_size (int): The input size of the network, 'Data.image_settings.size' of the run.
        keep_ratio (bool): Whether the aspect ratio is kept by padding, 'Data.image_settings.keep_ratio' of the run.

    Returns:
        torch.Tensor: The input tensor of the image.
    """
    image = preprocess_image(image=read_image(image_path=image_path), image_size=image_size, keep_ratio=keep_ratio)
    return torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(dim=0)


def write_network_input(input_tensor: torch.Tensor, output_path: Path) -> None:
    """
    Writes the input of the network for an image (the first of a batch) as a PNG file, the image the model figures
    show next to what the network computes from it.

    Args:
        input_tensor (torch.Tensor): The [B, 3, H, W] float BGR input in [0, 255].
        output_path (Path): The PNG file, its folder created if missing.

    Raises:
        OSError: If the file cannot be written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(filename=str(output_path), img=input_tensor[0].permute(1, 2, 0).numpy().astype(numpy.uint8)):
        raise OSError(f"The figure {output_path} could not be written.")
