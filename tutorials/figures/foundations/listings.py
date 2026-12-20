"""
Text listings of the foundations tutorials, written by the figure series of tutorials/figures/foundations at every build
so that the videos show the repository as it is: the folder tree of the real classification run (its configuration
copy, records, checkpoints, logs, report and evaluation folders, one checkpoint and one evaluation expanded, without
the configuration backups left by the converter of saved runs), and the summary panels the trainer prints at launch
for that run (backbone, receptive field), with the backbone panel of the same backbone turned hybrid by
Backbone.modules.attention_starting_block, captured from the code of the repository on the CPU from the saved
configuration of the run, without any training. The storyboards show them as text excerpts (source file
figures:foundations/listings/...). A run read from the committed run snapshots, which hold no checkpoint nor large
file, gives the same tree from the listing of the real run folder committed with it (RUN_FOLDER_LISTING_NAME). It also
gives the facts of the chapter on the backbone read from that model (the receptive field, parameters and residual
pairs of every block), those of the chapter on the data pipeline read from the configuration file that chapter shows
(the augmentation types activated and the share of the training images they change), and the counts of the repository
quoted by the overview and the closing chapter (tasks, image and sequence tasks, test files), so that their narration
and drawings follow the run and the repository when they change.
"""

import contextlib
import copy
import io
import re

from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

import torch

from tutorials.figures.figure_utilities import is_snapshot_folder, round_fact
from vision_training.configuration_processing.common_checks import SEQUENCE_TASKS
from vision_training.configuration_processing.configuration_loader import (load_configuration,
                                                                          load_experiment_configuration)
from vision_training.core.task_registry import TASK_TRAINER_CLASSES
from vision_training.data.augmentations import (AUGMENTATION_TYPES, GEOMETRIC_AUGMENTATION_TYPES,
                                                PHOTOMETRIC_AUGMENTATION_TYPES)
from vision_training.evaluation.checkpoint_evaluation import CHECKPOINT_EVALUATION_FOLDER_NAME
from vision_training.models.backbones.backbone import ATTENTION_MINIMUM_STARTING_BLOCK, build_backbone
from vision_training.models.classification.image_classifier import ImageClassifier
from vision_training.models.components.attention_block import AttentionBlock

# Colour codes of the terminal removed from the captured text
TERMINAL_CODE_PATTERN = re.compile(pattern=r"\x1b\[[0-9;]*[A-Za-z]")

# Task learning its backbone without labels, the one task neither an image task nor a sequence task
SELF_SUPERVISED_TASK = "self_supervised"

# Backups of the run configuration written next to it by scripts/configuration_processing/convert_fixed_settings.py
# ('training_configuration<backup suffix>.yaml', every suffix starting with '_before_'), not by the training, so that
# the run folder scene only lists what a run writes
CONFIGURATION_BACKUP_PATTERN = re.compile(pattern=r"training_configuration_before_\w+\.yaml")

# Position of the backbone section in a run name (after the task and input sections), and its token of the layers and
# filters of every block (B1x16.2x32...), which follows the tokens of the modules and of the normalization
RUN_NAME_BACKBONE_SECTION = 2
RUN_NAME_BLOCKS_TOKEN_PATTERN = re.compile(pattern=r"B\d+x\d+(?:\.\d+x\d+)*")

# Tokens of the backbone section after its blocks token that the run name scene describes: PT, the backbone started
# from the weights of a pre-trained run, neither frozen (FRZ) nor with its normalization fixed (FBN), as the
# classification run of tutorial_sources.yaml starts from a shape pre-trained backbone (build_pretrained_tokens of
# run_name.py)
RUN_NAME_BACKBONE_TRANSFER_TOKENS = ["PT"]

# Listing of the real run folder committed in the snapshot of the run (the folder_listing entry of snapshot_files.yaml
# of this folder), read instead of the folder for a run read from the snapshots, whose checkpoints, large records and
# evaluation files are not committed
RUN_FOLDER_LISTING_NAME = "run_folder_listing.tsv"


class FolderEntry(NamedTuple):
    """
    Entry of a folder of a run drawn by the run folder scenes, read from the folder itself or from the committed
    listing of a run read from the snapshots (list_folder_entries).

    Args:
        name (str): The name of the file or folder.
        is_folder (bool): Whether it is a folder.
    """
    name: str
    is_folder: bool


def read_iteration_number(folder_name: str) -> int:
    """
    Gives the iteration of a checkpoint or evaluation folder of a run (Iteration_1500 gives 1500), to sort them.

    Args:
        folder_name (str): The name of the folder.

    Returns:
        int: Its iteration, -1 for a folder of another name.
    """
    match = re.fullmatch(pattern=r"Iteration_(\d+)", string=folder_name)
    return int(match.group(1)) if match else -1


def order_folder_entry(entry: FolderEntry) -> Tuple[bool, int, str]:
    """
    Gives the sort key of an entry of a run folder in the tree: the folders first, then the files, the iteration
    folders by their iteration and the others by name.

    Args:
        entry (FolderEntry): The name of the file or folder and whether it is a folder.

    Returns:
        Tuple[bool, int, str]: Whether it is a file, its iteration and its name.
    """
    return not entry.is_folder, read_iteration_number(folder_name=entry.name), entry.name


def read_run_folder_listing(run_folder: Path) -> Dict[str, List[FolderEntry]]:
    """
    Reads the listing of the real run folder committed with a run snapshot (RUN_FOLDER_LISTING_NAME, written by the
    folder_listing entry of snapshot_files.yaml: one "type, size in bytes, relative path" line per entry, tab
    separated), so that the run folder scenes show the checkpoints, the large records and the evaluation files the
    snapshot leaves out.

    Args:
        run_folder (Path): The folder of the run in the snapshot folder.

    Returns:
        Dict[str, List[FolderEntry]]: The entries of every folder of the run, keyed by its path relative to the run
            folder ("" for the run folder itself).

    Raises:
        FileNotFoundError: If the snapshot of the run has no listing.
        ValueError: If a line of the listing is not a folder or file entry with its size.
    """
    listing_path = run_folder / RUN_FOLDER_LISTING_NAME
    if not listing_path.is_file():
        raise FileNotFoundError(f"No listing {listing_path} in the snapshot of the run: write it with "
                                f"tutorials/make_run_snapshots.py --series foundations.")
    entries_by_folder: Dict[str, List[FolderEntry]] = {}
    for line in listing_path.read_text(encoding="utf-8").splitlines():
        entry_type, entry_size, relative_path = line.split(sep="\t")
        if entry_type not in ["folder", "file"] or not entry_size.isdigit():
            raise ValueError(f"Expected a folder or file entry with its size in {listing_path}, got {line!r}.")
        # Every entry filed under the folder holding it, the part of its path before its name
        parent_path, _, entry_name = relative_path.rpartition("/")
        entries_by_folder.setdefault(parent_path, []).append(FolderEntry(name=entry_name,
                                                                         is_folder=entry_type == "folder"))
    return entries_by_folder


def list_folder_entries(run_folder: Path, relative_folder: str) -> List[FolderEntry]:
    """
    Gives the entries of a folder of the run in the order of the tree (order_folder_entry): read from the folder itself
    for a real run, from the committed listing of the real run folder (read_run_folder_listing) for a run read from
    the snapshots, whose checkpoints and large files are not committed.

    Args:
        run_folder (Path): The folder of the run.
        relative_folder (str): The folder inside it, "" for the run folder itself, e.g. "Weights/Iteration_1500".

    Returns:
        List[FolderEntry]: The entries of the folder.

    Raises:
        FileNotFoundError: If the listing of a snapshot run does not hold the folder.
    """
    if is_snapshot_folder(folder=run_folder):
        entries_by_folder = read_run_folder_listing(run_folder=run_folder)
        if relative_folder not in entries_by_folder:
            raise FileNotFoundError(f"No folder {relative_folder!r} in the listing {RUN_FOLDER_LISTING_NAME} of "
                                    f"{run_folder}.")
        entries = entries_by_folder[relative_folder]
    else:
        entries = [FolderEntry(name=entry.name, is_folder=entry.is_dir())
                   for entry in (run_folder / relative_folder).iterdir()]
    return sorted(entries, key=order_folder_entry)


def list_run_folder_tree(run_folder: Path) -> List[str]:
    """
    Lists the folder of a run as a tree for the run folder scene: its folders then its files, without the
    configuration backups of the converter of saved runs (CONFIGURATION_BACKUP_PATTERN) and without the folders written
    afterwards by scripts/evaluation/evaluate_checkpoint.py (Checkpoint_Evaluation and its NMS variants), which the
    chapter on the tools after the training shows; in Weights and Evaluation the first and last iteration folders with
    "..." between them, the last checkpoint expanded (the last evaluation is listed apart by list_evaluation_folder); in
    Tensorboard the log folder of every split. The entries come from list_folder_entries, so that a run read from the
    snapshots gives the tree of the real run.

    Args:
        run_folder (Path): The folder of the run.

    Returns:
        List[str]: The lines of the tree.
    """
    lines = [f"{run_folder.name}/"]
    # Entries written by the training, without the configuration backups and the standalone evaluations
    top_entries = [entry for entry in list_folder_entries(run_folder=run_folder, relative_folder="")
                   if not CONFIGURATION_BACKUP_PATTERN.fullmatch(string=entry.name)
                   and not entry.name.startswith(CHECKPOINT_EVALUATION_FOLDER_NAME)]
    for top_index, top_entry in enumerate(top_entries):
        top_is_last = top_index == len(top_entries) - 1
        lines.append(f"{'└── ' if top_is_last else '├── '}{top_entry.name}{'/' if top_entry.is_folder else ''}")
        if not top_entry.is_folder:
            continue
        child_prefix = "    " if top_is_last else "│   "
        children = list_folder_entries(run_folder=run_folder, relative_folder=top_entry.name)

        # Iteration folders: the first and the last, the last expanded; other folders: every entry
        iteration_children = [child for child in children if read_iteration_number(folder_name=child.name) >= 0]
        if len(iteration_children) > 2:
            other_children = [child for child in children if child not in iteration_children]
            shown_children = [iteration_children[0], None, iteration_children[-1]] + other_children
        else:
            shown_children = children
        for child_index, child in enumerate(shown_children):
            child_is_last = child_index == len(shown_children) - 1
            branch = "└── " if child_is_last else "├── "
            if child is None:
                lines.append(f"{child_prefix}├── ...")
                continue
            lines.append(f"{child_prefix}{branch}{child.name}{'/' if child.is_folder else ''}")
            if child.is_folder and iteration_children and child == iteration_children[-1] and \
                    top_entry.name != "Evaluation":
                # Last checkpoint expanded with its files
                grandchildren = list_folder_entries(run_folder=run_folder,
                                                    relative_folder=f"{top_entry.name}/{child.name}")
                for grandchild_index, grandchild in enumerate(grandchildren):
                    grandchild_branch = "└── " if grandchild_index == len(grandchildren) - 1 else "├── "
                    lines.append(f"{child_prefix}{'    ' if child_is_last else '│   '}{grandchild_branch}"
                                 f"{grandchild.name}{'/' if grandchild.is_folder else ''}")
    return lines


def list_evaluation_folder(run_folder: Path, evaluation_name: str) -> List[str]:
    """
    Lists the files of one evaluation folder of a run, written for every evaluated checkpoint, as a tree under its
    name, its entries coming from list_folder_entries (the committed listing for a run read from the snapshots).

    Args:
        run_folder (Path): The folder of the run.
        evaluation_name (str): The evaluation folder of one checkpoint in its Evaluation folder, e.g. "Iteration_1500".

    Returns:
        List[str]: The lines of the tree.
    """
    entries = list_folder_entries(run_folder=run_folder, relative_folder=f"Evaluation/{evaluation_name}")
    return [f"Evaluation/{evaluation_name}/"] + [
        f"{'└── ' if entry_index == len(entries) - 1 else '├── '}{entry.name}{'/' if entry.is_folder else ''}"
        for entry_index, entry in enumerate(entries)]


def capture_printed_text(printing_function: Any) -> str:
    """
    Runs a printing function of the repository (a summary panel) and gives what it printed, without the colour codes.

    Args:
        printing_function (Any): The function, called without arguments.

    Returns:
        str: The printed text.
    """
    captured_output = io.StringIO()
    with contextlib.redirect_stdout(new_target=captured_output):
        printing_function()
    return TERMINAL_CODE_PATTERN.sub(repl="", string=captured_output.getvalue())


def describe_hybrid_backbone(model_configuration: Dict[str, Any], listings_folder: Path) -> Dict[str, Any]:
    """
    Builds the backbone of the classification run again with its blocks from ATTENTION_MINIMUM_STARTING_BLOCK turned
    into attention blocks (Backbone.modules.attention_starting_block), the earliest start the backbone accepts, and
    writes the Backbone Architecture panel it prints at launch into hybrid_backbone_summary.txt, so that the attention
    scene of the backbone chapter shows the Type column of a hybrid backbone with the blocks of the run. Nothing is
    trained: the panel only depends on the configuration.

    Args:
        model_configuration (Dict[str, Any]): The model configuration of the run, from load_experiment_configuration.
        listings_folder (Path): The listings folder of the foundations figures.

    Returns:
        Dict[str, Any]: The facts: the first attention block, the convolution and attention blocks, and the side, the
            tokens, the channels and the heads of the input map of the first attention block.

    Raises:
        ValueError: If the hybrid backbone holds no attention block from the first attention block on.
    """
    # Backbone section of the run with the attention blocks starting at the earliest block allowed
    backbone_configuration = copy.deepcopy(model_configuration["Backbone"])
    backbone_configuration["modules"]["attention_starting_block"] = ATTENTION_MINIMUM_STARTING_BLOCK
    input_image_size = int(model_configuration["Data"]["image_settings"]["size"])
    backbone = build_backbone(backbone_configuration=backbone_configuration, input_image_size=input_image_size,
                              device=torch.device(device="cpu"), dtype=torch.float32)
    (listings_folder / "hybrid_backbone_summary.txt").write_text(
        data=capture_printed_text(printing_function=backbone.print_summary), encoding="utf-8")

    # Blocks of each kind, checked against the setting, and the input map of the first attention block, halved by
    # the max pooling of every block before it
    blocks = list(backbone.convolution_blocks)
    attention_blocks = [block_number for block_number, block in enumerate(blocks, start=1)
                        if isinstance(block, AttentionBlock)]
    expected_blocks = list(range(ATTENTION_MINIMUM_STARTING_BLOCK, len(blocks) + 1))
    if attention_blocks != expected_blocks:
        raise ValueError(f"The hybrid backbone has attention blocks {attention_blocks}, expected {expected_blocks}.")
    first_attention_block = blocks[ATTENTION_MINIMUM_STARTING_BLOCK - 1]
    first_attention_input_size = input_image_size // 2 ** (ATTENTION_MINIMUM_STARTING_BLOCK - 1)
    return {"listings.hybrid.attention_starting_block": ATTENTION_MINIMUM_STARTING_BLOCK,
            "listings.hybrid.convolution_blocks": join_numbers(
                values=list(range(1, ATTENTION_MINIMUM_STARTING_BLOCK))),
            "listings.hybrid.attention_blocks": join_numbers(values=attention_blocks),
            "listings.hybrid.first_attention_input_size": first_attention_input_size,
            "listings.hybrid.first_attention_token_count": first_attention_input_size ** 2,
            "listings.hybrid.first_attention_channels": int(first_attention_block.output_channels),
            "listings.hybrid.first_attention_head_count": int(first_attention_block.number_heads)}


def join_numbers(values: List[int]) -> str:
    """
    Writes a list of numbers as the narration says it ("3 and 5", "2, 4 and 6"), for the facts quoted in a sentence.

    Args:
        values (List[int]): The numbers.

    Returns:
        str: The numbers joined with commas and a last "and", or "none" for an empty list.
    """
    if not values:
        return "none"
    if len(values) == 1:
        return str(values[0])
    return f"{', '.join(str(value) for value in values[:-1])} and {values[-1]}"


def describe_repository(repository_folder: Path) -> Dict[str, Any]:
    """
    Gives the facts of the overview and of the foundations series read from the repository itself, so that their
    narration follows the repository: the number of tasks of the task registry, of its sequence tasks (SEQUENCE_TASKS
    of the configuration checks), of its image tasks (the others but the self-supervised task) and of its tasks
    trained with labels, and the number of test files of the tests folder.

    Args:
        repository_folder (Path): The root folder of the repository.

    Returns:
        Dict[str, Any]: The facts, under the repository prefix.

    Raises:
        FileNotFoundError: If the repository has no tests folder.
    """
    tests_folder = repository_folder / "tests"
    if not tests_folder.is_dir():
        raise FileNotFoundError(f"No tests folder {tests_folder} in the repository.")
    # Tasks of the registry split into the sequence tasks, the image tasks and the self-supervised task
    sequence_tasks = [task for task in TASK_TRAINER_CLASSES if task in SEQUENCE_TASKS]
    image_tasks = [task for task in TASK_TRAINER_CLASSES if task not in SEQUENCE_TASKS and task != SELF_SUPERVISED_TASK]
    return {"repository.task_count": len(TASK_TRAINER_CLASSES),
            "repository.sequence_task_count": len(sequence_tasks), "repository.image_task_count": len(image_tasks),
            "repository.labelled_task_count": len(sequence_tasks) + len(image_tasks),
            "repository.test_file_count": len(list(tests_folder.rglob("test_*.py")))}


def describe_data_pipeline(data_configuration: Dict[str, Any]) -> Dict[str, Any]:
    """
    Gives the facts of the data pipeline chapter of the foundations series from the Data section of the classification
    configuration that chapter shows (repository file data_pipeline_configuration of tutorial_sources.yaml), so that the
    probabilities drawn in the chapter are those of its configuration excerpt: its image settings, the probability of
    augmenting a training image, the activated augmentation types in their order of application with their
    probabilities, and the expected share of the training images changed by at least one type
    (DataAugmenter.augment_batch draws the sample, then DataAugmenter.should_apply every activated type).

    Args:
        data_configuration (Dict[str, Any]): The Data section of the configuration file.

    Returns:
        Dict[str, Any]: The facts, under the data prefix.
    """
    augmentation = data_configuration["data_augmentation"]
    probability = float(augmentation["probability"]) if augmentation["activated"] else 0.0

    # Activated types in their order of application, the geometric types first
    activated_types = []
    for type_name in AUGMENTATION_TYPES:
        type_settings = augmentation["types"][type_name]
        if type_settings["activated"]:
            activated_types.append({"name": type_name, "probability": float(type_settings["probability"]),
                                    "geometric": type_name in GEOMETRIC_AUGMENTATION_TYPES})

    # Share of the training images changed: augmented at all, then drawing at least one activated type
    unchanged_by_types = 1.0
    for activated_type in activated_types:
        unchanged_by_types *= 1.0 - activated_type["probability"]
    return {"data.image_size": int(data_configuration["image_settings"]["size"]),
            "data.keep_ratio": bool(data_configuration["image_settings"]["keep_ratio"]),
            "data.augmentation_probability": probability, "data.unaugmented_probability": 1.0 - probability,
            "data.activated_types": activated_types, "data.activated_type_count": len(activated_types),
            "data.changed_share": probability * (1.0 - unchanged_by_types),
            "data.type_count": len(AUGMENTATION_TYPES),
            "data.geometric_type_count": len(GEOMETRIC_AUGMENTATION_TYPES),
            "data.photometric_type_count": len(PHOTOMETRIC_AUGMENTATION_TYPES)}


def describe_backbone_blocks(model: ImageClassifier, example_block_number: int) -> Dict[str, Any]:
    """
    Gives the facts of the backbone chapter of the foundations series, read from the model of the classification run
    so that the narration follows the configuration when the run is trained again: the receptive field and stride
    after the last convolution of every block, the parameters of every block and of the Squeeze-and-Excitation modules
    with the reduction of their channels, the share of the backbone parameters held by its last block (between 0 and 1,
    written as a percentage by the storyboard), the blocks adding a residual shortcut, the shapes of the block drawn
    layer by layer, the input channels of the backbone, and the side of the convolution kernels and of the max pooling
    of its blocks.

    Args:
        model (ImageClassifier): The model of the classification run, built on the CPU.
        example_block_number (int): The block drawn layer by layer, counted from 1.

    Returns:
        Dict[str, Any]: The facts, under the listings prefix.
    """
    backbone = model.backbone
    blocks = list(backbone.convolution_blocks)
    receptive_field_layers = backbone.compute_receptive_field_information()

    # Receptive field and stride after the last convolution of every block, and the output size of every block
    receptive_fields, block_output_sizes = [], []
    for block_number in range(1, len(blocks) + 1):
        block_layers = [layer for layer in receptive_field_layers if layer["block_number"] == block_number]
        convolution_layers = [layer for layer in block_layers if not layer["name"].startswith("Max Pooling")]
        if not convolution_layers:
            raise ValueError(f"Block {block_number} of the backbone has no convolution in its receptive field layers.")
        receptive_fields.append(int(convolution_layers[-1]["receptive_field"]))
        block_output_sizes.append(int(block_layers[-1]["output_size"]))

    # Parameters of every block, of the Squeeze-and-Excitation modules and of the head
    block_parameter_counts = [sum(parameter.numel() for parameter in block.parameters()) for block in blocks]
    backbone_parameter_count = sum(parameter.numel() for parameter in backbone.parameters())
    model_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    squeeze_excitation_parameter_count = sum(parameter.numel() for block in blocks
                                             for parameter in block.squeeze_and_excitation_layers.parameters())

    # Reduction of the channels between the two linear layers of every Squeeze-and-Excitation module, the same in
    # every layer of the backbone
    reduction_ratios = {layer.first_adaptive_recalibrator.in_features // layer.first_adaptive_recalibrator.out_features
                        for block in blocks for layer in block.squeeze_and_excitation_layers}
    if len(reduction_ratios) != 1:
        raise ValueError(f"The Squeeze-and-Excitation modules of the backbone reduce their channels by "
                         f"{reduction_ratios} instead of one ratio.")

    # Blocks adding at least one residual shortcut, from the residual pairs of every block, and the blocks after the
    # first that add none because their pairs are shifted by a change of channels
    residual_blocks = [block_number for block_number, block in enumerate(blocks, start=1)
                       if block.count_residual_additions() > 0]
    non_residual_blocks = [block_number for block_number, block in enumerate(blocks, start=1)
                           if block.residual and block.count_residual_additions() == 0]

    # Layers and residual pairs of every block for the drawing of the pairs: a pair closes at a layer of the parity
    # of ConvolutionBlock.compute_layers and starts one layer before it (the input of that layer being the shortcut)
    block_table = []
    for block_number, block in enumerate(blocks, start=1):
        closing_layers = [layer_index for layer_index in range(block.number_layers)
                          if block.residual and layer_index % 2 == (1 - block.residual_parity) and layer_index != 0]
        block_table.append({"number": block_number, "layer_count": block.number_layers,
                            "input_channels": block.input_channels, "output_channels": block.output_channels,
                            "pairs": [[closing_layer - 1, closing_layer] for closing_layer in closing_layers]})

    # Side of the convolution kernels of the blocks and of the max pooling closing the first block
    kernel_sizes = {int(block.kernel_size) for block in blocks}
    if len(kernel_sizes) != 1:
        raise ValueError(f"The blocks of the backbone have convolution kernels of several sizes {kernel_sizes}.")
    kernel_size = kernel_sizes.pop()
    if blocks[0].pooling_index is None:
        raise ValueError("The first block of the backbone has no max pooling.")
    pooling_size = int(blocks[0].block[blocks[0].pooling_index].kernel_size)

    # Shapes of the block drawn layer by layer: its input is the output of the previous block
    example_block = blocks[example_block_number - 1]
    example_input_size = block_output_sizes[example_block_number - 2] if example_block_number > 1 else \
        int(backbone.input_image_size)
    return {"listings.block_count": len(blocks), "listings.receptive_fields": receptive_fields,
            "listings.receptive_field_labels": [str(value) for value in receptive_fields],
            "listings.final_receptive_field": receptive_fields[-1],
            "listings.final_stride": int(receptive_field_layers[-1]["stride"]),
            "listings.input_size": int(backbone.input_image_size),
            "listings.input_channels": int(backbone.input_channels),
            "listings.kernel_size": kernel_size, "listings.pooling_size": pooling_size,
            # Parameters of every block, of the head and of the Squeeze-and-Excitation modules, and the block labels
            "listings.block_parameter_counts": block_parameter_counts,
            "listings.backbone_parameter_count": backbone_parameter_count,
            "listings.head_parameter_count": model_parameter_count - backbone_parameter_count,
            "listings.last_block_parameter_count": block_parameter_counts[-1],
            "listings.last_block_parameter_share": round_fact(value=block_parameter_counts[-1] /
                                                              backbone_parameter_count),
            "listings.squeeze_excitation_parameter_count": squeeze_excitation_parameter_count,
            "listings.squeeze_excitation_reduction_ratio": reduction_ratios.pop(),
            "listings.block_parameter_labels": [f"{count:,}" for count in block_parameter_counts],
            "listings.block_labels": [f"block {block_number}" for block_number in range(1, len(blocks) + 1)],
            "listings.block_table": block_table,
            # Blocks with and without a residual shortcut, then the block drawn layer by layer
            "listings.residual_blocks": join_numbers(values=residual_blocks),
            "listings.residual_block_count": len(residual_blocks),
            "listings.non_residual_blocks": join_numbers(values=non_residual_blocks),
            "listings.example_block.number": example_block_number,
            "listings.example_block.layer_count": example_block.number_layers,
            "listings.example_block.input_channels": example_block.input_channels,
            "listings.example_block.output_channels": example_block.output_channels,
            "listings.example_block.input_size": example_input_size,
            "listings.example_block.output_size": block_output_sizes[example_block_number - 1],
            "listings.example_block.layer_weight_count": kernel_size ** 2 * example_block.output_channels ** 2,
            "listings.example_block.residual_additions": example_block.count_residual_additions()}


def make_listings(output_folder: Path, run_folder: Path, data_configuration_path: Path) -> Dict[str, Any]:
    """
    Writes the folder tree of the classification run and the summary panels of its model (and of its backbone with
    attention blocks) into the listings folder of the foundations figures, and gives the facts the storyboards quote
    from them.

    Args:
        output_folder (Path): The figures folder of the foundations series.
        run_folder (Path): The folder of the classification run of tutorial_sources.yaml.
        data_configuration_path (Path): The configuration file whose Data section gives the facts of the data
            pipeline chapter (describe_data_pipeline).

    Returns:
        Dict[str, Any]: The facts: the number of checkpoints and evaluations of the run, the parameters of its model,
            the schedule of its training (batch size, summaries, checkpoints, evaluations, validation, iterations),
            the hidden units and classes of its head, the sections of its run name (with the module and transfer tokens
            of its backbone section), the facts of its backbone blocks, of their hybrid version and of its data
            pipeline (describe_backbone_blocks, describe_hybrid_backbone, describe_data_pipeline) and those of the
            repository (describe_repository).
    """
    listings_folder = output_folder / "listings"
    listings_folder.mkdir(parents=True, exist_ok=True)

    # Tree of the run folder, its checkpoints and evaluations counted for the narration
    checkpoint_names = sorted((entry.name for entry in list_folder_entries(run_folder=run_folder,
                                                                          relative_folder="Weights")
                               if entry.is_folder), key=read_iteration_number)
    evaluation_names = sorted((entry.name for entry in list_folder_entries(run_folder=run_folder,
                                                                          relative_folder="Evaluation")
                               if entry.is_folder), key=read_iteration_number)
    tree_lines = list_run_folder_tree(run_folder=run_folder)
    (listings_folder / "run_folder_tree.txt").write_text(data="\n".join(tree_lines) + "\n", encoding="utf-8")
    evaluation_lines = list_evaluation_folder(run_folder=run_folder, evaluation_name=evaluation_names[-1])
    (listings_folder / "evaluation_folder_tree.txt").write_text(data="\n".join(evaluation_lines) + "\n",
                                                                encoding="utf-8")

    # Summary panels of the model of the run, built on the CPU from its saved configuration
    experiment_configuration, model_configuration = load_experiment_configuration(
        configuration_path=run_folder / "training_configuration.yaml")
    model = ImageClassifier(configuration=model_configuration, device=torch.device(device="cpu"), dtype=torch.float32)
    (listings_folder / "backbone_summary.txt").write_text(
        data=capture_printed_text(printing_function=model.backbone.print_summary), encoding="utf-8")
    (listings_folder / "receptive_field_summary.txt").write_text(
        data=capture_printed_text(printing_function=model.print_receptive_field_summary), encoding="utf-8")
    hybrid_facts = describe_hybrid_backbone(model_configuration=model_configuration, listings_folder=listings_folder)

    # Facts of the backbone chapter, the third block being the one drawn layer by layer
    backbone_facts = describe_backbone_blocks(model=model, example_block_number=3)
    # Facts of the data pipeline chapter, from the configuration file its excerpts show rather than from the run, whose
    # augmentation probabilities may predate those of the file
    data_facts = describe_data_pipeline(
        data_configuration=load_configuration(configuration_path=data_configuration_path)["Data"])
    repository_facts = describe_repository(repository_folder=Path(__file__).absolute().parents[3])

    # Units of the first hidden layer of the head and classes of the run, read by the run name scene
    head_linear_layers = [layer for layer in model.classification_head.fully_connected_block
                          if isinstance(layer, torch.nn.Linear)]
    if not head_linear_layers:
        raise ValueError(f"The classification head of {run_folder} has no hidden layer.")

    # Sections of the run name ("_" separated) drawn one by one by the run name scene, and the module and normalization
    # tokens of the backbone section, those before its B<layers>x<filters> token
    run_name_sections = run_folder.name.split(sep="_")
    backbone_tokens = run_name_sections[RUN_NAME_BACKBONE_SECTION].split(sep="-")
    block_token_indices = [index for index, token in enumerate(backbone_tokens)
                           if RUN_NAME_BLOCKS_TOKEN_PATTERN.fullmatch(string=token)]
    if not block_token_indices:
        raise ValueError(f"The section {run_name_sections[RUN_NAME_BACKBONE_SECTION]} of the run name of {run_folder} "
                         f"has no B<layers>x<filters> token.")

    # Transfer tokens after the blocks token, those the run name scene and its narration describe
    transfer_tokens = backbone_tokens[block_token_indices[0] + 1:]
    if transfer_tokens != RUN_NAME_BACKBONE_TRANSFER_TOKENS:
        raise ValueError(f"The backbone section of the run name of {run_folder} ends with the tokens {transfer_tokens} "
                         f"after its blocks, while the run name scene of the first foundations chapter describes "
                         f"{RUN_NAME_BACKBONE_TRANSFER_TOKENS} (a backbone started from pre-trained weights, neither "
                         f"frozen nor with its normalization fixed): update the scene and this constant.")

    # Facts of the chapters, then the folder tree, run name and model of the run, and the schedule of its training
    return {**backbone_facts, **hybrid_facts, **data_facts, **repository_facts,
            "listings.checkpoint_count": len(checkpoint_names), "listings.evaluation_count": len(evaluation_names),
            "listings.run_name": run_folder.name, "listings.run_name_sections": run_name_sections,
            "listings.run_name_backbone_modules": "-".join(backbone_tokens[:block_token_indices[0]]),
            "listings.run_name_backbone_transfer": "-".join(transfer_tokens),
            "listings.last_evaluation": evaluation_names[-1],
            "listings.last_checkpoint": checkpoint_names[-1] if checkpoint_names else None,
            "listings.parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "run.batch_size": int(experiment_configuration["batch_size"]),
            "run.information_dump": int(experiment_configuration["information_dump"]),
            "run.intermediate_weight_saving_iterations": int(
                experiment_configuration["intermediate_weight_saving_iterations"]),
            "run.weight_saving_iterations": int(experiment_configuration["weight_saving_iterations"]),
            "run.validation_iteration_ratio": int(experiment_configuration["validation_iteration_ratio"]),
            "run.number_iterations": int(experiment_configuration["number_iterations"]),
            "run.learning_rate": float(experiment_configuration["learning_rate"]),
            "run.hidden_units": int(head_linear_layers[0].out_features), "run.class_count": int(model.number_classes)}
