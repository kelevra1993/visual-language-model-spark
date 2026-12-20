"""
Helpers shared by the figure scripts of the sequence labelling (M2M) and frame selection (SEL) tutorials
(tutorials/figures/sequence_labelling and tutorials/figures/frame_selection), which make_figures.py runs with the Python
of the repository at every build: the test sequences of a real run read by the SequenceDataset of the repository and
batched by its collate function, its checkpoint rebuilt on the CPU, the parameter count of every component of the model,
the last evaluation block of an iteration read from Results.txt for the listings of the report scenes (its headline
metrics read back between 0 and 1, whether the report wrote them as percentages or with decimals), and the frames of a
sequence drawn as captioned thumbnails on the card colour of the videos, so that every figure shows the files and the
code of the repository as they are. The facts of the expensive figures are reused only when the previous build wrote
every fact a series needs from the same run and the same unchanged files. A run read from the committed snapshots
(tutorials/run_snapshots) reads its dataset files under datasets/ of the snapshot folder and reuses the committed facts
of those figures as they are; a real run whose dataset folder was generated again after its training (labels.json files
differing from the SHA-256 its data.json recorded) reads those committed dataset files too (reads_committed_dataset),
so that its figures show the sequences it was trained and evaluated on.
"""

import functools
import hashlib
import json
import re

import numpy
import torch

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from typing import Any, Dict, List, Optional, Tuple

from tutorial_builder.layout import (CARD_COLOUR, DIM_TEXT_COLOUR, MONOSPACE_FONT_PATH, SANS_FONT_PATH,
                                     SANS_SEMIBOLD_FONT_PATH)
from tutorial_builder.figure_context import read_thread_count
from tutorials.figures.figure_utilities import (compute_file_fingerprint, find_snapshot_root, is_snapshot_folder,
                                                read_reused_facts, read_run_configuration,
                                                remap_recorded_dataset_paths, resolve_dataset_path)
from vision_training.configuration_processing.configuration_values import convert_integral_count
from vision_training.data.label_mapping import build_label_dictionary, read_run_label_dictionary
from vision_training.data.sequence.sequence_dataset import SequenceDataset, collate_padded_sequences
from vision_training.evaluation.report_formatting import (AVERAGED_WEIGHTS_RULE_CHARACTERS, ITERATION_RULE_CHARACTERS,
                                                           PERCENT_DECIMALS, PERCENT_SIGN)
from vision_training.models.model_loading import load_trained_model
from vision_training.models.task_model import TaskModel
from vision_training.trainers.checkpointing import get_checkpoint_path

# Pattern of the first line of an evaluation block of Results.txt, "Iteration 1000 · 200 Test Sequences, ..."
RESULTS_BLOCK_HEADER_PATTERN = re.compile(pattern=r"^Iteration (\d+) · ")

# Characters of the rules opening an evaluation block in the reports written since 2026-11-29 (the header in the last
# rule), left at the end of the block before it when a block is cut out of Results.txt, and the plain rule character
# of the older reports, which open with the header line alone
REPORT_RULE_CHARACTERS = set(ITERATION_RULE_CHARACTERS + AVERAGED_WEIGHTS_RULE_CHARACTERS + "─")

# Mark of the header of the evaluation block of the moving average of the weights, "Iteration 2000 · ... · EMA Weights"
AVERAGED_WEIGHTS_HEADER = "· EMA Weights ·"

# Metric of a headline line of an evaluation block: its name, then its value after at least two spaces, followed by the
# percent sign of the reports when the value is a rate written as a percentage ("94.03 %", the reports written since
# the percentages; "0.9403" before them and for the tasks keeping their decimals)
METRIC_PATTERN = re.compile(pattern=r"([A-Za-z][\w@\- ]*?[\w@])\s{2,}(\d+\.\d+)(" + re.escape(PERCENT_SIGN) + r")?")

# Decimals of a rate read back from its percentage, the two decimals of the percentage and the two of the division
RATE_DECIMALS = PERCENT_DECIMALS + 2

# Dataset folders of the experiment section, given as paths by the loader, pointed at the committed dataset files for a
# run read from the snapshots
DATASET_FOLDER_KEYS = ["train_data_folder", "validation_data_folder", "test_data_folder"]

# Splits of data.json whose labels.json the figures read (the class balance reads the training split, the data and
# evaluation figures the test split), with the folder key of the experiment section giving each one
READ_SPLIT_FOLDER_KEYS = {"train": "train_data_folder", "test": "test_data_folder"}

# Split whose labels.json the snapshots commit, checked against the run when the committed files replace a dataset
# folder generated again (the training labels are left out of the snapshots)
COMMITTED_SPLIT_NAME = "test"


def compute_labels_digest(labels_path: Path) -> str:
    """
    Gives the SHA-256 of a labels.json file, the digest the trainers record for every split in the data.json of a run
    (labels_sha256), so that the figures can tell whether a dataset folder still holds the labels the run read.

    Args:
        labels_path (Path): The labels.json file.

    Returns:
        str: Its SHA-256, in hexadecimal.
    """
    return hashlib.sha256(labels_path.read_bytes()).hexdigest()


@functools.lru_cache(maxsize=None)
def reads_committed_dataset(run_folder: Path) -> bool:
    """
    Tells whether the figures of a sequence run read the committed dataset files (datasets/ of tutorials/run_snapshots)
    instead of its dataset folders: always for a run read from the snapshots, and for a real run whose training or
    test labels.json is missing or differs from the SHA-256 its data.json recorded (for example when its dataset folder
    was removed or generated again after the training with another seed, or with any seed for a run whose dataset was
    drawn before the generator took one), so that the figures never crash on a missing dataset or show sequences the
    run was not trained or evaluated on. Computed once per folder and build (the run and its Checkpoint_Evaluation
    folder).

    Args:
        run_folder (Path): The run folder, or its Checkpoint_Evaluation folder, holding training_configuration.yaml and
            data.json.

    Returns:
        bool: Whether the committed dataset files replace the dataset folders of the run.

    Raises:
        ValueError: If the data.json of a real run records no digest of a split the figures read, or if the committed
            test labels.json of a run whose dataset folder is missing or changed differs from the one the run recorded.
    """
    if is_snapshot_folder(folder=run_folder):
        return True

    # Digests the trainer recorded for the labels files the run read, against the labels files of its folders
    experiment_configuration = read_run_configuration(run_folder=run_folder)["ExperimentConfiguration"]
    split_records = json.loads((run_folder / "data.json").read_text(encoding="utf-8"))["splits"]
    missing_splits = [split_name for split_name in READ_SPLIT_FOLDER_KEYS
                      if split_name not in split_records or "labels_sha256" not in split_records[split_name]]
    if missing_splits:
        raise ValueError(f"The data.json of {run_folder} records no labels_sha256 for the splits {missing_splits}.")
    changed_splits = []
    for split_name, folder_key in READ_SPLIT_FOLDER_KEYS.items():
        labels_path = Path(experiment_configuration[folder_key]) / "labels.json"
        if not labels_path.is_file() or compute_labels_digest(labels_path=labels_path) != \
                split_records[split_name]["labels_sha256"]:
            changed_splits.append(split_name)
    if not changed_splits:
        return False

    # Dataset folder missing or generated again after the training: its committed test labels must match the run record
    committed_folder = resolve_dataset_path(path=experiment_configuration[READ_SPLIT_FOLDER_KEYS[COMMITTED_SPLIT_NAME]],
                                            snapshot_mode=True)
    committed_labels_path = committed_folder / "labels.json"
    recorded_digest = split_records[COMMITTED_SPLIT_NAME]["labels_sha256"]
    if not committed_labels_path.is_file() or compute_labels_digest(labels_path=committed_labels_path) != \
            recorded_digest:
        raise ValueError(f"The {', '.join(changed_splits)} labels of the dataset folders of {run_folder} are missing "
                         f"or differ from those its data.json recorded, and their committed copy "
                         f"{committed_labels_path} does not match: restore the dataset files of "
                         f"tutorials/run_snapshots/datasets from git.")
    print(f"The {', '.join(changed_splits)} labels of the dataset folders of {run_folder} are missing or differ from "
          f"those its data.json recorded: its figures read the committed dataset files of tutorials/run_snapshots "
          f"instead.")
    return True


def read_run_sections(run_folder: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Reads the saved training configuration of a sequence run via read_run_configuration (so '${DATA_ROOT}' and
    '${EXPERIMENTS_ROOT}' placeholders are replaced from tutorial_sources.yaml without needing a local '.env' file),
    applies the path, count, learning rate and label dictionary conversions of load_experiment_configuration, and
    points the dataset folders and mapping file at the committed dataset files when reading from snapshots or when a
    real run's dataset folder is missing or regenerated (reads_committed_dataset).

    Args:
        run_folder (Path): The run folder, holding training_configuration.yaml.

    Returns:
        Tuple[Dict[str, Any], Dict[str, Any]]: The experiment configuration and the model sections of the run.

    Raises:
        ValueError: If no label dictionary can be read or built for the run.
    """
    run_configuration = read_run_configuration(run_folder=run_folder)
    experiment_configuration = run_configuration.pop("ExperimentConfiguration")
    model_configuration = run_configuration

    # Dataset paths replaced by their copies under datasets/ of the snapshot folder (read_run_configuration already
    # remaps snapshot runs; this also covers a real run whose dataset folder is missing or regenerated)
    if reads_committed_dataset(run_folder=run_folder) and not is_snapshot_folder(folder=run_folder):
        for key in DATASET_FOLDER_KEYS:
            if key in experiment_configuration:
                experiment_configuration[key] = resolve_dataset_path(path=experiment_configuration[key],
                                                                     snapshot_mode=True)
        model_configuration = remap_recorded_dataset_paths(value=model_configuration)

    # Path, count and learning rate conversions matching load_experiment_configuration
    for key in ["experiment_folder"] + DATASET_FOLDER_KEYS:
        if key in experiment_configuration:
            experiment_configuration[key] = Path(experiment_configuration[key])
    for key in ["information_dump", "weight_saving_iterations", "intermediate_weight_saving_iterations",
                "number_iterations"]:
        if key in experiment_configuration:
            experiment_configuration[key] = convert_integral_count(value=experiment_configuration[key])
    if "learning_rate" in experiment_configuration:
        experiment_configuration["learning_rate"] = float(experiment_configuration["learning_rate"])

    # Label dictionary saved with the run, or built from the resolved mapping file for an older run without one
    label_mapping = model_configuration["Data"]["label_mapping"]
    model_configuration["Data"]["label_mode"] = label_mapping["mode"]
    label_dictionary = read_run_label_dictionary(run_folder=run_folder)
    if label_dictionary is None:
        label_dictionary = build_label_dictionary(label_mapping_configuration=label_mapping,
                                                  task=experiment_configuration["task"])
    if label_dictionary is None:
        raise ValueError(f"Could not read or build a label dictionary for the run {run_folder}.")
    model_configuration["Data"]["label_dictionary"] = label_dictionary
    return experiment_configuration, model_configuration


def build_test_dataset(run_folder: Path, label_type: str) -> SequenceDataset:
    """
    Builds the test split of a sequence run with the SequenceDataset of the repository, in the order of its labels file
    (no shuffle), so that the figures read the frames and frame labels the evaluation of the run read.

    Args:
        run_folder (Path): The run folder.
        label_type (str): "frame" for the sequence labelling, "selection" for the frame selection.

    Returns:
        SequenceDataset: The test sequences of the run.
    """
    experiment_configuration, model_configuration = read_run_sections(run_folder=run_folder)
    test_folder = Path(experiment_configuration["test_data_folder"])
    image_settings = model_configuration["Data"]["image_settings"]

    # Unselected category and frames per wanted class, configured by the frame selection runs alone, as the loaders
    # read them
    selection_settings = model_configuration["Selection"] if label_type == "selection" else None
    return SequenceDataset(data_directory=str(test_folder / "data"), labels_file=str(test_folder / "labels.json"),
                           image_size=image_settings["size"], keep_ratio=image_settings["keep_ratio"],
                           label_dictionary=model_configuration["Data"]["label_dictionary"],
                           sequence_settings=model_configuration["Data"]["sequence_settings"], label_type=label_type,
                           split_name="Test", selection_settings=selection_settings, shuffle=False)


def collate_named_sequences(dataset: SequenceDataset, sequence_names: List[str]) -> Dict[str, Any]:
    """
    Reads the named sequences of a split and batches them with the collate function of the loaders, in the given
    order, the batch a figure runs through the model or shows padded.

    Args:
        dataset (SequenceDataset): The split.
        sequence_names (List[str]): The names of the sequences, e.g. ["test_000004", "test_000134"].

    Returns:
        Dict[str, Any]: The padded batch: images [B, T, 3, S, S] uint8, sequence_mask [B, T], labels [B, T].

    Raises:
        KeyError: If a sequence is not in the split.
    """
    sequence_indices = {sequence["sequence_name"]: sequence_index
                        for sequence_index, sequence in enumerate(dataset.sequences)}
    missing_names = [sequence_name for sequence_name in sequence_names if sequence_name not in sequence_indices]
    if missing_names:
        raise KeyError(f"The sequences {missing_names} are not in the test split of the run.")
    return collate_padded_sequences(samples=[dataset[sequence_indices[sequence_name]]
                                             for sequence_name in sequence_names], members_per_sample=1)


def load_sequence_model(run_folder: Path, iteration: int) -> TaskModel:
    """
    Rebuilds the trained model of a sequence run at one checkpoint, on the CPU and in evaluation mode, with the loader
    of the evaluation and deployment scripts (the trained weights, not their moving average), the threads of PyTorch
    limited to those of the build so that the trainings keep the processors.

    Args:
        run_folder (Path): The run folder.
        iteration (int): The iteration of the checkpoint.

    Returns:
        TaskModel: The model.
    """
    torch.set_num_threads(read_thread_count())
    checkpoint_path = get_checkpoint_path(experiment_folder=run_folder, iteration=iteration)
    return load_trained_model(configuration_path=run_folder / "training_configuration.yaml",
                              checkpoint_path=checkpoint_path, device=torch.device("cpu"), use_averaged_weights=False)


def predict_sequences(model: TaskModel, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """
    Runs a padded batch of sequences through a sequence model as the evaluation does (float frames in [0, 255], the
    sequence mask given), without gradients.

    Args:
        model (TaskModel): The sequence model in evaluation mode.
        batch (Dict[str, Any]): The padded batch of collate_named_sequences.

    Returns:
        Dict[str, torch.Tensor]: The outputs of the model, with class_logits and class_probabilities [B, T, K].
    """
    with torch.no_grad():
        return model(input_tensor=batch["images"].float(), sequence_mask=batch["sequence_mask"])


def count_model_parameters(model: TaskModel) -> Dict[str, int]:
    """
    Counts the parameters of every component of a sequence model as listed by the model (get_size_components:
    backbone, temporal module, classification head, whole model).

    Args:
        model (TaskModel): The sequence model.

    Returns:
        Dict[str, int]: The parameters of every component, keyed backbone, temporal_module, classification_head and
            total.
    """
    component_keys = {"Backbone": "backbone", "Temporal Module": "temporal_module",
                      "Classification Head": "classification_head", "Total Model": "total"}
    return {component_keys[component_name]: sum(parameter.numel() for parameter in component.parameters())
            for component_name, component in model.get_size_components().items()}


def read_results_block(results_path: Path, iteration: int, averaged_weights: Optional[bool] = None) -> List[str]:
    """
    Reads the evaluation block of one iteration from the Results.txt of a run, from its header line to the line
    before the next block, its trailing blank lines and the rules opening the next block removed (the reports written
    since 2026-11-29 open every block with rules, the older ones with the header line alone), the text the report
    scenes list. A run keeping a moving average of its weights writes two blocks per iteration, the second one with
    "EMA Weights" in its header, and averaged_weights chooses one of them. The reports are appended to Results.txt, so
    a checkpoint evaluated again adds a second block of the same iteration while its files (class_metrics.csv,
    predictions.csv) are replaced: the last matching block is kept, the one those files belong to.

    Args:
        results_path (Path): The Results.txt file of the run.
        iteration (int): The evaluated iteration.
        averaged_weights (Optional[bool]): True for the block of the moving average of the weights, False for that of
            the trained weights, None for the last block of the iteration whatever its weights (the runs without
            moving average).

    Returns:
        List[str]: The lines of the block.

    Raises:
        ValueError: If the file holds no block of that iteration.
    """
    block_lines, inside_block = [], False
    for line in results_path.read_text(encoding="utf-8").splitlines():
        header_match = RESULTS_BLOCK_HEADER_PATTERN.match(string=line)
        if header_match is not None:
            # The block of the iteration, of the asked weights when the run writes one block per weights, a later
            # block of the same iteration and weights replacing the one read before it
            inside_block = int(header_match.group(1)) == iteration and \
                (averaged_weights is None or (AVERAGED_WEIGHTS_HEADER in line) == averaged_weights)
            if inside_block:
                block_lines = []
        if inside_block:
            block_lines.append(line.rstrip())
    # The empty line and the rules opening the next block, written before its header line, cut from the end
    while block_lines and set(block_lines[-1].strip()) <= REPORT_RULE_CHARACTERS:
        block_lines.pop()
    if not block_lines:
        raise ValueError(f"No evaluation block of iteration {iteration} in {results_path}.")
    return block_lines


def parse_block_metrics(block_lines: List[str], fact_prefix: str) -> Dict[str, float]:
    """
    Reads the headline metrics of an evaluation block of Results.txt, every "<name>   <value>" pair of its lines
    before the per-class table, as facts named after the metric ("Segment F1@10" giving <prefix>.segment_f1_10), so
    that the narration quotes the report of the run. A rate written as a percentage by the reports ("94.03 %") is read
    back between 0 and 1 (0.9403), like the "0.9403" of the reports written before the percentages, so that the facts
    keep one scale whichever code evaluated the run.

    Args:
        block_lines (List[str]): The lines of the block (read_results_block).
        fact_prefix (str): The prefix of the fact names, e.g. "evaluation".

    Returns:
        Dict[str, float]: The value of every metric, between 0 and 1 for a rate.
    """
    metrics = {}
    for line in block_lines[1:]:
        if line.strip().startswith("Per Class"):
            break
        for metric_name, metric_value, percent_sign in METRIC_PATTERN.findall(string=line):
            fact_name = re.sub(pattern=r"[^a-z0-9]+", repl="_", string=metric_name.lower()).strip("_")

            # A percentage divided back to its rate, rounded to the decimals it was written with
            value = float(metric_value)
            metrics[f"{fact_prefix}.{fact_name}"] = round(value / 100.0, RATE_DECIMALS) if percent_sign else value
    return metrics


def write_listing(lines: List[str], listing_path: Path) -> None:
    """
    Writes the lines of a listing shown by a listing element of a diagram scene, as a text file of the figures folder.

    Args:
        lines (List[str]): The lines.
        listing_path (Path): The text file, its folder created if missing.
    """
    listing_path.parent.mkdir(parents=True, exist_ok=True)
    listing_path.write_text(data="\n".join(lines) + "\n", encoding="utf-8")


def format_sequence_entry(sequence: Dict[str, Any], maximum_listed_frames: int) -> List[str]:
    """
    Writes one sequence of a labels.json file as the lines of a listing, its frames shortened to the first and last
    ones when there are more than a few, so that the listing shows the real entry within the width of a scene.

    Args:
        sequence (Dict[str, Any]): The sequence of the labels file.
        maximum_listed_frames (int): The number of frames listed in full, the others replaced by "...".

    Returns:
        List[str]: The lines of the entry.
    """
    frames = [f'"{frame}"' for frame in sequence["frames"]]
    if len(frames) > maximum_listed_frames:
        frames = frames[:2] + ["..."] + frames[-1:]

    # The frames one per line under their key, then the category of every frame on one line
    frame_lines = [f'  "frames": [{frames[0]},'] + [f"             {frame}," for frame in frames[1:-1]] + \
        [f"             {frames[-1]}],"]
    return (["{", f'  "id": {sequence["id"]},', f'  "name": "{sequence["name"]}",'] + frame_lines +
            [f'  "frame_category_ids": {json.dumps(sequence["frame_category_ids"])}', "}"])


def load_thumbnail_fonts(caption_size: int) -> Dict[str, ImageFont.FreeTypeFont]:
    """
    Loads the Inter and Hack fonts of the thumbnail figures, at the size of their captions.

    Args:
        caption_size (int): The size of the captions in pixels.

    Returns:
        Dict[str, ImageFont.FreeTypeFont]: The 'caption', 'caption_bold' and 'monospace' fonts.
    """
    return {"caption": ImageFont.truetype(font=str(SANS_FONT_PATH), size=caption_size),
            "caption_bold": ImageFont.truetype(font=str(SANS_SEMIBOLD_FONT_PATH), size=caption_size),
            "monospace": ImageFont.truetype(font=str(MONOSPACE_FONT_PATH), size=caption_size - 2)}


def convert_frame_to_image(frame: torch.Tensor, size: int) -> Image.Image:
    """
    Turns one frame of a batch (the [3, S, S] uint8 BGR network input read by the dataset) into an RGB image of a
    thumbnail size.

    Args:
        frame (torch.Tensor): The frame.
        size (int): The side of the thumbnail in pixels.

    Returns:
        Image.Image: The RGB thumbnail.
    """
    rgb_array = numpy.ascontiguousarray(frame.permute(1, 2, 0).numpy()[:, :, ::-1])
    return Image.fromarray(obj=rgb_array).resize(size=(size, size), resample=Image.Resampling.LANCZOS)


def draw_captioned_frames(frames: List[Image.Image], captions: List[List[Tuple[str, Tuple[int, int, int]]]],
                          columns: int, frame_size: int, gap: int, caption_height: int, canvas_size: Tuple[int, int],
                          top: int, outlines: List[Optional[Tuple[int, int, int]]],
                          fonts: Dict[str, ImageFont.FreeTypeFont]) -> Tuple[Image.Image, List[List[int]]]:
    """
    Draws the frames of a sequence as a grid of thumbnails on the card colour, every thumbnail with its caption lines
    under it (each line with its colour) and an optional coloured outline, centred horizontally on a canvas of the
    size it is shown at, and gives the pixel box of every thumbnail and its caption, the views of the image scenes.

    Args:
        frames (List[Image.Image]): The RGB thumbnails, all frame_size pixels wide.
        captions (List[List[Tuple[str, Tuple[int, int, int]]]]): The caption lines of every frame and their colours.
        columns (int): The number of thumbnails per row.
        frame_size (int): The side of a thumbnail in pixels.
        gap (int): The pixels between two thumbnails.
        caption_height (int): The height of the caption band under every thumbnail.
        canvas_size (Tuple[int, int]): The width and height of the figure.
        top (int): The top of the first row in pixels.
        outlines (List[Optional[Tuple[int, int, int]]]): The outline colour of every thumbnail, None for none.
        fonts (Dict[str, ImageFont.FreeTypeFont]): The fonts of load_thumbnail_fonts.

    Returns:
        Tuple[Image.Image, List[List[int]]]: The figure, and the left, top, right and bottom of every thumbnail with
            its caption.
    """
    canvas = Image.new(mode="RGB", size=canvas_size, color=CARD_COLOUR)
    draw = ImageDraw.Draw(im=canvas)
    used_columns = min(columns, len(frames))
    grid_width = used_columns * frame_size + (used_columns - 1) * gap
    left_margin = (canvas_size[0] - grid_width) // 2
    frame_boxes = []

    # Every thumbnail at its place in the grid, outlined when asked, its caption lines centred under it
    for frame_index, (frame, caption_lines, outline_colour) in enumerate(zip(frames, captions, outlines)):
        row_index, column_index = divmod(frame_index, columns)
        frame_left = left_margin + column_index * (frame_size + gap)
        frame_top = top + row_index * (frame_size + caption_height + gap)
        canvas.paste(im=frame, box=(frame_left, frame_top))
        if outline_colour is not None:
            draw.rectangle(xy=(frame_left - 5, frame_top - 5, frame_left + frame_size + 4, frame_top + frame_size + 4),
                           outline=outline_colour, width=5)
        line_top = frame_top + frame_size + 12
        for line_index, (caption_text, caption_colour) in enumerate(caption_lines):
            font = fonts["caption_bold"] if line_index == 0 else fonts["caption"]
            draw.text(xy=(frame_left + frame_size / 2, line_top), text=caption_text, fill=caption_colour, font=font,
                      anchor="ma")
            line_top += font.size + 8
        frame_boxes.append([frame_left - 10, frame_top - 10, frame_left + frame_size + 10,
                            frame_top + frame_size + caption_height])
    return canvas, frame_boxes


def draw_figure_header(canvas: Image.Image, text: str, fonts: Dict[str, ImageFont.FreeTypeFont]) -> None:
    """
    Writes the header line of a thumbnail figure (the run, the split and the sequence it shows) in the secondary grey
    of the videos, at its top left corner.

    Args:
        canvas (Image.Image): The figure.
        text (str): The header.
        fonts (Dict[str, ImageFont.FreeTypeFont]): The fonts of load_thumbnail_fonts.
    """
    ImageDraw.Draw(im=canvas).text(xy=(12, 14), text=text, fill=DIM_TEXT_COLOUR, font=fonts["monospace"])


def read_complete_reused_facts(facts_path: Path, required_paths: List[Path], required_fact_names: List[str],
                               force: bool) -> Optional[Dict[str, Any]]:
    """
    Reuses the facts of the expensive figures of a family like read_reused_facts, but only when the previous build
    wrote every fact the storyboards now quote, so that a cache made before a fact was added to the figure script is
    made again instead of leaving that fact missing from facts.json.

    Args:
        facts_path (Path): The JSON file written next to the figures by write_reused_facts.
        required_paths (List[Path]): The files that must exist besides those the JSON file lists.
        required_fact_names (List[str]): The facts the reused file must hold, e.g. ["dataset.shape_class_count"].
        force (bool): Whether the figures are made again whatever is on disk.

    Returns:
        Optional[Dict[str, Any]]: The reused facts, or None when the figures must be made again.
    """
    reused_facts = read_reused_facts(facts_path=facts_path, required_paths=required_paths, force=force)
    if reused_facts is None:
        return None
    missing_names = [fact_name for fact_name in required_fact_names if fact_name not in reused_facts]
    if missing_names:
        print(f"Making the figures of {facts_path.parent} again: {facts_path.name} lacks the facts {missing_names}")
        return None
    return reused_facts


def describe_run_source(run_folder: Path, source_name: str, source_paths: List[Path],
                        fact_prefix: str) -> Dict[str, str]:
    """
    Gives the facts naming what the expensive figures of a run were made from, written with them and compared by
    read_run_reused_facts at the next build: the run, the files read within it, and the fingerprint of those files
    (their sizes and modification times), which changes when the run is trained or evaluated again under the same
    name.

    Args:
        run_folder (Path): The folder of the run the figures are made from.
        source_name (str): The files the figures read, e.g. "Checkpoint_Evaluation/Iteration_2000/EMA".
        source_paths (List[Path]): The files whose fingerprint is kept, e.g. the predictions.csv read.
        fact_prefix (str): The prefix of the facts, e.g. "predictions".

    Returns:
        Dict[str, str]: The facts <prefix>.run_name, <prefix>.source and <prefix>.source_fingerprint.
    """
    return {f"{fact_prefix}.run_name": run_folder.name, f"{fact_prefix}.source": source_name,
            f"{fact_prefix}.source_fingerprint": compute_file_fingerprint(file_paths=source_paths)}


def read_run_reused_facts(facts_path: Path, run_folder: Path, source_name: str, source_paths: List[Path],
                          fact_prefix: str, force: bool, committed_mode: bool,
                          required_fact_names: Optional[List[str]] = None,
                          required_paths: Optional[List[Path]] = None) -> Optional[Dict[str, Any]]:
    """
    Reuses the facts of the expensive figures of a run (its predictions file, its model rebuilt on the CPU, the class
    balance of its training labels) like read_complete_reused_facts, but only when the previous build read the same
    run and the same unchanged files (describe_run_source), so that a cache made from another run of
    tutorial_sources.yaml, from another evaluation of it, or from files replaced since by a training or an evaluation
    under the same name is made again instead of showing the figures of the old files. A run without the inputs of
    the figures (read from the committed snapshots, whose files are absent or reduced, or a real run whose dataset
    folder was generated again after its training, for the figures of its training labels) reuses the committed facts
    (restored from figure_reuse/ by the caller) after checking only the run name, so that their sources and
    fingerprints stay those of the real files.

    Args:
        facts_path (Path): The JSON file written next to the figures by write_reused_facts.
        run_folder (Path): The folder of the run the figures are made from.
        source_name (str): The files the figures read, e.g. "Checkpoint_Evaluation/Iteration_2000/EMA" or
            "Weights/Iteration_2000".
        source_paths (List[Path]): The files whose fingerprint must not have changed, e.g. the predictions.csv read.
        fact_prefix (str): The prefix of the facts, e.g. "predictions".
        force (bool): Whether the figures are made again whatever is on disk.
        committed_mode (bool): Whether the run lacks the inputs of the figures, which then come from the committed
            facts (is_snapshot_folder, or reads_committed_dataset for the figures of the training labels).
        required_fact_names (Optional[List[str]]): Other facts the reused file must hold, None for none.
        required_paths (Optional[List[Path]]): Other files that must exist besides the listed figures, None for none.

    Returns:
        Optional[Dict[str, Any]]: The reused facts, or None when the figures must be made again.

    Raises:
        FileNotFoundError: If a run without the inputs of the figures has no complete committed facts.
        ValueError: If the committed facts were made from another run, or if a real run reading the committed files
            finds other facts in the figures folder than the committed ones.
    """
    # A run without the inputs of these figures cannot make them again: its committed facts are reused as they are
    if committed_mode:
        source_fact_names = [f"{fact_prefix}.{name}" for name in ["run_name", "source", "source_fingerprint"]]
        reused_facts = read_complete_reused_facts(facts_path=facts_path, required_paths=required_paths or [],
                                                  required_fact_names=source_fact_names + (required_fact_names or []),
                                                  force=False)
        if reused_facts is None:
            raise FileNotFoundError(f"No complete committed facts {facts_path} for the run {run_folder} read without "
                                    f"its inputs: refresh the figure_reuse files with tutorials/make_run_snapshots.py.")
        if reused_facts[f"{fact_prefix}.run_name"] != run_folder.name:
            raise ValueError(f"The committed facts {facts_path} were made from the run "
                             f"{reused_facts[f'{fact_prefix}.run_name']}, not from {run_folder.name}.")

        # A real run reading the committed files keeps a figures folder that may hold facts made from its dataset
        # folder before it was found generated again: only the committed facts are taken
        committed_facts_path = (find_snapshot_root() / "figure_reuse" / facts_path.parent.parent.name /
                                facts_path.parent.name / facts_path.name)
        if not is_snapshot_folder(folder=run_folder) and \
                json.loads(committed_facts_path.read_text(encoding="utf-8")) != \
                json.loads(facts_path.read_text(encoding="utf-8")):
            raise ValueError(f"{facts_path} differs from the committed {committed_facts_path}, the facts of "
                             f"{run_folder.name} being read from the committed files: build into an empty cache "
                             f"folder or delete {facts_path.parent}.")
        return reused_facts

    current_source = describe_run_source(run_folder=run_folder, source_name=source_name, source_paths=source_paths,
                                         fact_prefix=fact_prefix)
    reused_facts = read_complete_reused_facts(facts_path=facts_path, required_paths=required_paths or [],
                                              required_fact_names=list(current_source) + (required_fact_names or []),
                                              force=force)
    if reused_facts is None:
        return None

    # The cache is made again when the run, the files read or their fingerprint differ from those of the last build
    changed_names = [fact_name for fact_name, value in current_source.items() if reused_facts[fact_name] != value]
    if changed_names:
        print(f"Making the figures of {facts_path.parent} again: {facts_path.name} was made from other files "
              f"({', '.join(f'{name} {reused_facts[name]}' for name in changed_names)})")
        return None
    return reused_facts
