"""
When run, writes a smaller copy of a classification dataset (the splits read by ClassificationDataset of
vision_training/data/classification/classification_dataset.py, each a 'data/' folder of images and a 'labels.json'
manifest, next to the 'label_mapping.json' of the 'multi_class' label mapping mode) holding only the classes named in a
file, a fixed random share of the images of every class, or both, without copying any image: the 'data' of every
written split is a symbolic link to the images of the source split. Used to write ImageNet-100 from ImageNet-1k for the
comparison of the self-supervised methods (documentation/architecture_benchmarking/self_supervised_experiment_plan.md),
and its training splits with 1 % and 10 % of the labels. The source dataset and the folder of the subset are required
arguments, the class file, the splits, the share and the seed optional (DEFAULT_SUBSET_SETTINGS), the help being
printed when no argument is given.
"""

import argparse
import json
import random
import sys

from pathlib import Path
from typing import Any, Dict, List, Optional

from vision_training.data.label_mapping import write_label_mapping
from vision_training.utilities.console_tables import format_grouped_number
from vision_training.utilities.os_utilities import format_path_link, link_folder, print_color, read_json

# Settings of a subset by default: the three splits, every image of the kept classes, and the seed 0 for the draw of a
# share of the images, the same seed giving the same images
DEFAULT_SUBSET_SETTINGS = {"split_names": ["train", "validation", "test"], "sample_fraction": 1.0, "seed": 0}


def read_class_names(class_names_file: Path) -> List[str]:
    """
    Reads the names of the classes a subset keeps (the 100 WordNet identifiers of ImageNet-100 for the comparison of the
    self-supervised methods) from a text file of one name per line, the empty lines and the lines starting with '#'
    being left out.

    Args:
        class_names_file (Path): The text file naming one category of the source manifests per line.

    Returns:
        List[str]: The class names, in the order of the file.

    Raises:
        ValueError: If the file names no class, or the same class twice.
    """
    lines = [line.strip() for line in class_names_file.read_text(encoding="utf-8").splitlines()]
    class_names = [line for line in lines if line and not line.startswith("#")]
    if not class_names:
        raise ValueError(f"The class file {format_path_link(path=class_names_file)} names no class: one category name "
                         f"per line was expected")

    # A class named twice is a mistake of the list, not a class to keep twice
    repeated_names = sorted({class_name for class_name in class_names if class_names.count(class_name) > 1})
    if repeated_names:
        raise ValueError(f"The class file {format_path_link(path=class_names_file)} names {repeated_names} more than "
                         f"once")
    return class_names


def select_manifest_subset(source_labels: Dict[str, Any], class_names: Optional[List[str]], sample_fraction: float,
                           seed: int) -> Dict[str, Any]:
    """
    Builds the manifest of one split of a subset from the manifest of the source split: the kept categories, numbered
    again from 1 in the order of the source so that write_label_mapping maps them to the class indices 0 to K-1, and
    their samples, in the order of the source with their identifiers, so that an image of the subset is found again in
    the source. With a share below 1, every class keeps that share of its own images, at least one, drawn once with
    the seed, so that the classes keep their proportions.

    Args:
        source_labels (Dict[str, Any]): The manifest of the source split, with its 'categories' ('id', 'name') and its
            'samples' ('id', 'file_name', 'category_id').
        class_names (Optional[List[str]]): The names of the categories to keep, None keeping every category.
        sample_fraction (float): The share of the images kept in every class, above 0 and at most 1.
        seed (int): The seed of the draw of a share below 1, the same seed giving the same images.

    Returns:
        Dict[str, Any]: The manifest of the subset, the other keys of the source manifest being kept as they are.

    Raises:
        ValueError: If a named class is not a category of the source, if the share is out of range, or if a sample
            gives no single 'category_id' (multi-label manifest).
    """
    if not 0.0 < sample_fraction <= 1.0:
        raise ValueError(f"The share of the images kept in every class must be above 0 and at most 1, got "
                         f"{sample_fraction}")

    # Categories kept, in the order of the source, every named class having to be one of them
    source_categories = source_labels["categories"]
    if class_names is not None:
        missing_names = sorted(set(class_names) - {category["name"] for category in source_categories})
        if missing_names:
            raise ValueError(f"{len(missing_names)} named classes are not categories of the source manifest: "
                             f"{missing_names[:10]}")
    kept_names = None if class_names is None else set(class_names)
    kept_categories = [category for category in source_categories
                       if kept_names is None or category["name"] in kept_names]

    # New identifier of every kept category, numbered from 1 in the order of the source
    new_identifiers = {category["id"]: index + 1 for index, category in enumerate(kept_categories)}
    subset_categories = [{**category, "id": new_identifiers[category["id"]]} for category in kept_categories]

    # Samples of the kept categories with their new category identifier, grouped by class for the draw of a share
    subset_samples = []
    sample_indices_per_class = {identifier: [] for identifier in new_identifiers.values()}
    for sample in source_labels["samples"]:
        if "category_id" not in sample:
            raise ValueError(f"The sample {sample['id']} gives no 'category_id': this script reads the manifests "
                             f"of one category per image, not the multi-label ones ('category_ids')")
        if sample["category_id"] in new_identifiers:
            new_identifier = new_identifiers[sample["category_id"]]
            sample_indices_per_class[new_identifier].append(len(subset_samples))
            subset_samples.append({**sample, "category_id": new_identifier})

    # Share of the images of every class, drawn once class after class and kept in the order of the source
    if sample_fraction < 1.0:
        generator = random.Random(seed)
        drawn_indices = []
        for sample_indices in sample_indices_per_class.values():
            if sample_indices:
                number_drawn = max(1, round(len(sample_indices) * sample_fraction))
                drawn_indices += generator.sample(population=sample_indices, k=number_drawn)
        subset_samples = [subset_samples[index] for index in sorted(drawn_indices)]
    return {**source_labels, "categories": subset_categories, "samples": subset_samples}


def create_classification_dataset_subset(source_dataset_folder: Path, output_dataset_folder: Path,
                                         class_names: Optional[List[str]], split_names: List[str],
                                         sample_fraction: float, seed: int) -> Dict[str, Dict[str, Any]]:
    """
    Writes the subset of a classification dataset as a new dataset a launch file reads like any other: for every split,
    '<output_dataset_folder>/<split>/labels.json' and a 'data' link to the images of the source split, then
    'label_mapping.json' for 'Data.label_mapping.mapping_file_path'. Every manifest is built before anything is
    written, so that a refused subset leaves no half-written dataset, and nothing is ever written in the source dataset.

    Args:
        source_dataset_folder (Path): The dataset to cut, holding one folder per split with 'data/' and 'labels.json'.
        output_dataset_folder (Path): The folder of the subset, created if missing, outside the source dataset.
        class_names (Optional[List[str]]): The names of the categories to keep, None keeping every category.
        split_names (List[str]): The splits to write, e.g. ["train", "validation", "test"].
        sample_fraction (float): The share of the images kept in every class, above 0 and at most 1.
        seed (int): The seed of the draw of a share below 1.

    Returns:
        Dict[str, Dict[str, Any]]: The manifest written for every split, by split name.

    Raises:
        ValueError: If the subset would be written inside the source dataset, if the splits do not keep the same
            categories, or for the reasons of select_manifest_subset.
        FileExistsError: If the 'data' of a written split exists and is not a symbolic link.
    """
    # Never write in the dataset being cut: its manifests would be replaced by those of the subset
    source_folder, output_folder = source_dataset_folder.resolve(), output_dataset_folder.resolve()
    if output_folder == source_folder or source_folder in output_folder.parents:
        raise ValueError(f"The subset folder {format_path_link(path=output_dataset_folder)} is inside the source "
                         f"dataset {format_path_link(path=source_dataset_folder)}: give a folder outside it")

    # Manifest of every split, built before the first file is written
    subset_manifests = {}
    for split_name in split_names:
        source_labels = read_json(path=str(source_dataset_folder / split_name / "labels.json"))
        subset_manifests[split_name] = select_manifest_subset(source_labels=source_labels, class_names=class_names,
                                                             sample_fraction=sample_fraction, seed=seed)
        print_color(color="green", output=(
            f"{split_name} : {format_grouped_number(value=len(subset_manifests[split_name]['samples']))} of "
            f"{format_grouped_number(value=len(source_labels['samples']))} images, "
            f"{format_grouped_number(value=len(subset_manifests[split_name]['categories']))} classes"))

    # One label mapping serves every split, so the splits must keep the same categories under the same identifiers
    categories = subset_manifests[split_names[0]]["categories"]
    for split_name, manifest in subset_manifests.items():
        if manifest["categories"] != categories:
            raise ValueError(f"The split '{split_name}' does not keep the categories of the split '{split_names[0]}': "
                             f"one label mapping cannot serve both")

    # Link the images of the source split and write the manifest of every split, then the label mapping
    for split_name, manifest in subset_manifests.items():
        output_split_folder = output_dataset_folder / split_name
        output_split_folder.mkdir(parents=True, exist_ok=True)
        link_folder(link_path=output_split_folder / "data", target_folder=source_dataset_folder / split_name / "data")
        (output_split_folder / "labels.json").write_text(json.dumps(manifest), encoding="utf-8")
    write_label_mapping(categories=categories, output_folder=output_dataset_folder)
    return subset_manifests


def parse_dataset_subset_arguments(arguments: List[str]) -> argparse.Namespace:
    """
    Reads the settings of a dataset subset from the command line of the script, so that a subset is written without
    editing the file: the source dataset and the folder of the subset are required, the class file is optional (every
    class kept without it) and the splits, the share and the seed default to DEFAULT_SUBSET_SETTINGS. Launched without
    any argument, the script prints the help of every argument and stops. A '~' left by the shell at the start of a
    path ('--source_dataset_folder=~/Data/...') is expanded to the home folder.

    Args:
        arguments (List[str]): The command line arguments, without the script name.

    Returns:
        argparse.Namespace: The folders, the class file and the settings of the subset.

    Raises:
        SystemExit: After printing the help when no argument is given, or the usage and the error when a folder is
            missing or a number is malformed.
    """
    # The description and the example keep their line breaks, argparse wrapping the help of every argument
    parser = argparse.ArgumentParser(
        prog="uv run python -m scripts.data.create_classification_dataset_subset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Writes a classification dataset holding only the classes named in a file, a fixed random share\n"
                    "of the images of every class, or both. No image is copied: the 'data' of every written split\n"
                    "is a link to the images of the source split.",
        epilog="Example, ImageNet-100 from ImageNet-1k, then its training split with 10 % of the labels:\n"
               "  uv run python -m scripts.data.create_classification_dataset_subset \\\n"
               "      --source_dataset_folder ~/Data/classifier_data/imagenet-1k/manifests \\\n"
               "      --output_dataset_folder ~/Data/classifier_data/imagenet-100 \\\n"
               "      --class_names_file documentation/architecture_benchmarking/"
               "self_supervised_imagenet_100_classes.txt\n"
               "  uv run python -m scripts.data.create_classification_dataset_subset \\\n"
               "      --source_dataset_folder ~/Data/classifier_data/imagenet-100 \\\n"
               "      --output_dataset_folder ~/Data/classifier_data/imagenet-100-labels-10-percent \\\n"
               "      --splits train --sample_fraction 0.1")
    # The dataset cut and the folder of the subset
    parser.add_argument("--source_dataset_folder", type=Path, required=True,
                        help="Dataset to cut, one folder per split holding 'data/' and 'labels.json' (required).")
    parser.add_argument("--output_dataset_folder", type=Path, required=True,
                        help="Folder of the subset, outside the source dataset, created if missing, its "
                             "'labels.json' and 'label_mapping.json' replaced (required).")
    # The classes, the splits and the share of the images kept
    parser.add_argument("--class_names_file", type=Path, default=None,
                        help="Text file naming one category to keep per line, '#' lines left out (default: every "
                             "class is kept).")
    parser.add_argument("--splits", dest="split_names", nargs="+", default=DEFAULT_SUBSET_SETTINGS["split_names"],
                        help="Splits to write (default: %(default)s).")
    parser.add_argument("--sample_fraction", type=float, default=DEFAULT_SUBSET_SETTINGS["sample_fraction"],
                        help="Share of the images kept in every class, above 0 and at most 1, at least one image per "
                             "class (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SUBSET_SETTINGS["seed"],
                        help="Seed of the draw of a share below 1, the same seed giving the same images (default: "
                             "%(default)s).")

    # Without any argument, the script describes its arguments instead of failing on the missing folders
    if not arguments:
        parser.print_help()
        parser.exit(status=0)
    parsed_arguments = parser.parse_args(args=arguments)

    # A '~' the shell leaves after '=' points to the home folder, as in the other scripts of the repository
    for path_name in ["source_dataset_folder", "output_dataset_folder", "class_names_file"]:
        if getattr(parsed_arguments, path_name) is not None:
            setattr(parsed_arguments, path_name, getattr(parsed_arguments, path_name).expanduser())
    return parsed_arguments


if __name__ == "__main__":
    # Folders, class file, splits, share and seed read from the command line, the help printed when none is given
    subset_arguments = parse_dataset_subset_arguments(arguments=sys.argv[1:])

    # Classes kept, every class of the source when no file names them
    kept_class_names = None
    if subset_arguments.class_names_file is not None:
        kept_class_names = read_class_names(class_names_file=subset_arguments.class_names_file)

    create_classification_dataset_subset(source_dataset_folder=subset_arguments.source_dataset_folder,
                                         output_dataset_folder=subset_arguments.output_dataset_folder,
                                         class_names=kept_class_names, split_names=subset_arguments.split_names,
                                         sample_fraction=subset_arguments.sample_fraction, seed=subset_arguments.seed)
    print_color(color="green", output=f"Dataset written to "
                                      f"{format_path_link(path=subset_arguments.output_dataset_folder)}")
