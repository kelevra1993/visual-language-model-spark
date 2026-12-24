"""
Tests of scripts/data/create_classification_dataset_subset.py, which writes ImageNet-100 from ImageNet-1k for the
comparison of the self-supervised methods and its training splits with few labels: the classes kept and numbered again,
the share of the images drawn in every class, the dataset written without touching its source and read by
ClassificationDataset, the refused subsets, and the command line of the script.
"""

import json

import cv2
import numpy as np
import pytest

from pathlib import Path
from typing import Any, Dict, List

from scripts.data.create_classification_dataset_subset import (DEFAULT_SUBSET_SETTINGS,
                                                               create_classification_dataset_subset,
                                                               parse_dataset_subset_arguments, read_class_names,
                                                               select_manifest_subset)
from vision_training.data.classification.classification_dataset import ClassificationDataset
from vision_training.data.label_mapping import build_label_dictionary

# Arguments of the command line of the script, every one described by its help
SUBSET_SCRIPT_ARGUMENTS = ["--source_dataset_folder", "--output_dataset_folder", "--class_names_file", "--splits",
                           "--sample_fraction", "--seed"]

# Categories of the small source dataset with their number of training images, every other split holding two images
# per category
SOURCE_CLASS_COUNTS = {"cat": 20, "dog": 10, "parcel": 4, "square": 1, "circle": 7}


def build_source_manifest(images_per_class: Dict[str, int]) -> Dict[str, Any]:
    """
    Builds the manifest of one split of the small source dataset, its categories numbered from 1 in the order of
    SOURCE_CLASS_COUNTS and its samples listed class after class, each with a 'groups' key no reader needs, to check
    that a subset keeps the keys it does not read.

    Args:
        images_per_class (Dict[str, int]): The number of images of every category, by category name.

    Returns:
        Dict[str, Any]: The manifest, with its 'categories' and 'samples'.
    """
    categories = [{"id": index + 1, "name": name} for index, name in enumerate(images_per_class)]
    samples = []
    for category in categories:
        for image_index in range(images_per_class[category["name"]]):
            samples.append({"id": len(samples) + 1, "file_name": f"{category['name']}/{image_index:03d}.png",
                            "category_id": category["id"], "groups": ["camera_1"]})
    return {"categories": categories, "samples": samples}


def write_source_dataset(dataset_folder: Path) -> Dict[str, Dict[str, Any]]:
    """
    Writes the small source dataset the subsets are cut from: the train, validation and test splits, each with its
    manifest and one small image per sample in its 'data' folder.

    Args:
        dataset_folder (Path): The folder of the source dataset.

    Returns:
        Dict[str, Dict[str, Any]]: The manifest of every split, by split name.
    """
    manifests = {"train": build_source_manifest(images_per_class=SOURCE_CLASS_COUNTS),
                 "validation": build_source_manifest(images_per_class={name: 2 for name in SOURCE_CLASS_COUNTS}),
                 "test": build_source_manifest(images_per_class={name: 2 for name in SOURCE_CLASS_COUNTS})}
    for split_name, manifest in manifests.items():
        (dataset_folder / split_name).mkdir(parents=True)
        (dataset_folder / split_name / "labels.json").write_text(json.dumps(manifest), encoding="utf-8")

        # One small image per sample, in the class folder its file name gives
        for sample in manifest["samples"]:
            image_path = dataset_folder / split_name / "data" / sample["file_name"]
            image_path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(filename=str(image_path), img=np.full(shape=(8, 8, 3), fill_value=90, dtype=np.uint8))
    return manifests


def list_files(folder: Path) -> Dict[str, bytes]:
    """
    Reads every file of a folder, to check that writing a subset leaves its source dataset exactly as it was.

    Args:
        folder (Path): The folder read with its subfolders.

    Returns:
        Dict[str, bytes]: The content of every file, by its path inside the folder.
    """
    return {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


def test_class_subset_keeps_the_named_classes_numbered_from_one() -> None:
    """
    Verifies that a subset of classes keeps the named categories in the order of the source, whatever the order of the
    names, numbered again from 1, and their samples in the order of the source with their identifiers, their file names
    and the keys the script does not read, only the category identifier changing.
    """
    source_labels = build_source_manifest(images_per_class=SOURCE_CLASS_COUNTS)
    subset = select_manifest_subset(source_labels=source_labels, class_names=["circle", "dog"], sample_fraction=1.0,
                                    seed=0)

    assert subset["categories"] == [{"id": 1, "name": "dog"}, {"id": 2, "name": "circle"}]
    expected_samples = [{**sample, "category_id": {2: 1, 5: 2}[sample["category_id"]]}
                        for sample in source_labels["samples"] if sample["category_id"] in (2, 5)]
    assert subset["samples"] == expected_samples
    assert len(subset["samples"]) == SOURCE_CLASS_COUNTS["dog"] + SOURCE_CLASS_COUNTS["circle"]

    # The source manifest is read, never modified
    assert source_labels == build_source_manifest(images_per_class=SOURCE_CLASS_COUNTS)


def test_subset_without_class_names_keeps_every_class() -> None:
    """
    Verifies that a subset given no class name and the whole share is the source manifest itself, so that the two
    filters only act when they are asked for.
    """
    source_labels = build_source_manifest(images_per_class=SOURCE_CLASS_COUNTS)
    assert select_manifest_subset(source_labels=source_labels, class_names=None, sample_fraction=1.0,
                                  seed=0) == source_labels


def test_sample_share_is_drawn_in_every_class_with_the_seed() -> None:
    """
    Verifies that a share of the images keeps that share of every class, at least one image for a class too small for
    it, in the order of the source, that the same seed draws the same images and another seed other ones.
    """
    source_labels = build_source_manifest(images_per_class=SOURCE_CLASS_COUNTS)
    subset = select_manifest_subset(source_labels=source_labels, class_names=None, sample_fraction=0.25, seed=0)

    # A quarter of 20, 10, 4, 1 and 7 images, rounded, with at least one image per class
    kept_counts = {category["name"]: sum(sample["category_id"] == category["id"] for sample in subset["samples"])
                   for category in subset["categories"]}
    assert kept_counts == {"cat": 5, "dog": 2, "parcel": 1, "square": 1, "circle": 2}

    # Samples of the source, in its order, drawn again by the same seed and not by another one
    kept_identifiers = [sample["id"] for sample in subset["samples"]]
    assert kept_identifiers == sorted(kept_identifiers)
    assert all(sample in source_labels["samples"] for sample in subset["samples"])
    assert subset == select_manifest_subset(source_labels=source_labels, class_names=None, sample_fraction=0.25,
                                            seed=0)
    other_draw = select_manifest_subset(source_labels=source_labels, class_names=None, sample_fraction=0.25, seed=1)
    assert [sample["id"] for sample in other_draw["samples"]] != kept_identifiers


@pytest.mark.parametrize(argnames="class_names, sample_fraction, message",
                         argvalues=[(["dog", "zebra"], 1.0, "not categories of the source manifest"),
                                    (None, 0.0, "above 0 and at most 1"), (None, 1.5, "above 0 and at most 1")])
def test_invalid_subset_settings_are_refused(class_names: List[str], sample_fraction: float, message: str) -> None:
    """
    Verifies that a class missing from the source and a share out of range raise an error naming the problem, instead
    of writing a dataset with fewer classes or images than asked.

    Args:
        class_names (List[str]): The names of the categories to keep, None for every category.
        sample_fraction (float): The share of the images kept in every class.
        message (str): The part of the error message expected.
    """
    source_labels = build_source_manifest(images_per_class=SOURCE_CLASS_COUNTS)
    with pytest.raises(expected_exception=ValueError, match=message):
        select_manifest_subset(source_labels=source_labels, class_names=class_names, sample_fraction=sample_fraction,
                               seed=0)


def test_multi_label_manifest_is_refused() -> None:
    """
    Verifies that a manifest whose samples list several categories ('category_ids') is refused with a message naming
    the key, the script keeping one class per image.
    """
    source_labels = {"categories": [{"id": 1, "name": "cat"}],
                     "samples": [{"id": 1, "file_name": "cat/000.png", "category_ids": [1]}]}
    with pytest.raises(expected_exception=ValueError, match="category_id"):
        select_manifest_subset(source_labels=source_labels, class_names=None, sample_fraction=1.0, seed=0)


def test_class_names_file_is_read_without_comments(tmp_path: Path) -> None:
    """
    Verifies that the class file gives one name per line in its order, without its empty lines and '#' lines, and that
    a file naming no class or the same class twice is refused.

    Args:
        tmp_path (Path): The temporary folder of the test.
    """
    class_names_file = tmp_path / "classes.txt"
    class_names_file.write_text("# Classes kept\n\ndog\n  circle  \n", encoding="utf-8")
    assert read_class_names(class_names_file=class_names_file) == ["dog", "circle"]

    class_names_file.write_text("# Nothing\n\n", encoding="utf-8")
    with pytest.raises(expected_exception=ValueError, match="names no class"):
        read_class_names(class_names_file=class_names_file)

    class_names_file.write_text("dog\ncircle\ndog\n", encoding="utf-8")
    with pytest.raises(expected_exception=ValueError, match="more than once"):
        read_class_names(class_names_file=class_names_file)


def test_written_subset_is_read_by_the_classification_dataset(tmp_path: Path) -> None:
    """
    Verifies the dataset written for a subset of classes: every split with its manifest and a 'data' link to the images
    of the source split, one label mapping giving the class indices 0 to K-1, the source dataset left exactly as it
    was, and the training split read by ClassificationDataset with its label mapping, images included.

    Args:
        tmp_path (Path): The temporary folder of the test.
    """
    source_folder, output_folder = tmp_path / "source_dataset", tmp_path / "subset_dataset"
    write_source_dataset(dataset_folder=source_folder)
    source_files = list_files(folder=source_folder)

    manifests = create_classification_dataset_subset(
        source_dataset_folder=source_folder, output_dataset_folder=output_folder, class_names=["parcel", "cat"],
        split_names=["train", "validation", "test"], sample_fraction=1.0, seed=0)

    # Every split written with its manifest and a link to the images of the source, the source untouched
    assert {name: len(manifest["samples"]) for name, manifest in manifests.items()} == {"train": 24, "validation": 4,
                                                                                         "test": 4}
    for split_name, manifest in manifests.items():
        assert json.loads((output_folder / split_name / "labels.json").read_text(encoding="utf-8")) == manifest
        assert (output_folder / split_name / "data").is_symlink()
        assert (output_folder / split_name / "data").resolve() == (source_folder / split_name / "data").resolve()
    assert list_files(folder=source_folder) == source_files

    # One label mapping for the two kept classes, in the order of the source
    assert json.loads((output_folder / "label_mapping.json").read_text(encoding="utf-8")) == {"1": 0, "2": 1}

    # The training split read as a launch reads it: the label mapping, the manifest and an image through the link
    label_dictionary = build_label_dictionary(
        label_mapping_configuration={"mode": "multi_class",
                                     "mapping_file_path": str(output_folder / "label_mapping.json")},
        task="classification")
    dataset = ClassificationDataset(data_directory=str(output_folder / "train" / "data"),
                                    labels_file=str(output_folder / "train" / "labels.json"), image_size=8,
                                    keep_ratio=True, label_dictionary=label_dictionary, output_mode="multi_class",
                                    shuffle=False)
    assert len(dataset) == 24 and dataset.class_names == {0: "cat", 1: "parcel"}
    assert dataset.get_class_counts() == [20, 4]
    assert tuple(dataset[0]["images"].shape) == (3, 8, 8)


def test_training_split_with_few_labels_is_written_alone(tmp_path: Path) -> None:
    """
    Verifies the second use of the script, a training split with a share of the labels: only the asked split is
    written, with the share of every class, and writing it again replaces the link and the manifest of the first time
    by the same ones.

    Args:
        tmp_path (Path): The temporary folder of the test.
    """
    source_folder, output_folder = tmp_path / "source_dataset", tmp_path / "few_labels_dataset"
    write_source_dataset(dataset_folder=source_folder)

    first_manifests = create_classification_dataset_subset(
        source_dataset_folder=source_folder, output_dataset_folder=output_folder, class_names=None,
        split_names=["train"], sample_fraction=0.5, seed=0)
    assert sorted(path.name for path in output_folder.iterdir()) == ["label_mapping.json", "train"]
    assert len(first_manifests["train"]["samples"]) == 10 + 5 + 2 + 1 + 4

    second_manifests = create_classification_dataset_subset(
        source_dataset_folder=source_folder, output_dataset_folder=output_folder, class_names=None,
        split_names=["train"], sample_fraction=0.5, seed=0)
    assert second_manifests == first_manifests


def test_subset_inside_its_source_is_refused(tmp_path: Path) -> None:
    """
    Verifies that a subset whose folder is the source dataset or a folder inside it is refused before anything is
    written, so that the manifests of the source are never replaced by those of the subset.

    Args:
        tmp_path (Path): The temporary folder of the test.
    """
    source_folder = tmp_path / "source_dataset"
    write_source_dataset(dataset_folder=source_folder)
    source_files = list_files(folder=source_folder)

    for output_folder in [source_folder, source_folder / "subset"]:
        with pytest.raises(expected_exception=ValueError, match="inside the source"):
            create_classification_dataset_subset(
                source_dataset_folder=source_folder, output_dataset_folder=output_folder, class_names=["cat"],
                split_names=["train"], sample_fraction=1.0, seed=0)
    assert list_files(folder=source_folder) == source_files


def test_refused_subset_writes_nothing(tmp_path: Path) -> None:
    """
    Verifies that a subset refused for one of its splits writes no file at all: every manifest is built before the
    first one is written, so that a class missing from a later split leaves no half-written dataset.

    Args:
        tmp_path (Path): The temporary folder of the test.
    """
    source_folder, output_folder = tmp_path / "source_dataset", tmp_path / "subset_dataset"
    write_source_dataset(dataset_folder=source_folder)

    # The test split loses the category 'cat', which the subset keeps
    test_manifest = build_source_manifest(images_per_class={"dog": 2, "parcel": 2})
    (source_folder / "test" / "labels.json").write_text(json.dumps(test_manifest), encoding="utf-8")

    with pytest.raises(expected_exception=ValueError, match="not categories of the source manifest"):
        create_classification_dataset_subset(
            source_dataset_folder=source_folder, output_dataset_folder=output_folder, class_names=["cat", "dog"],
            split_names=["train", "validation", "test"], sample_fraction=1.0, seed=0)
    assert not output_folder.exists()


def test_subset_script_without_arguments_prints_its_help(capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the subset script launched without any argument prints the help of every one of its arguments and
    stops without writing anything, instead of failing on the missing folders.

    Args:
        capsys (pytest.CaptureFixture): The captured console output.
    """
    with pytest.raises(expected_exception=SystemExit) as exit_information:
        parse_dataset_subset_arguments(arguments=[])
    assert exit_information.value.code == 0
    help_text = capsys.readouterr().out
    assert [argument for argument in SUBSET_SCRIPT_ARGUMENTS if argument not in help_text] == []


def test_subset_arguments_default_to_the_subset_settings() -> None:
    """
    Verifies that the subset script given only its two folders keeps every class and writes DEFAULT_SUBSET_SETTINGS:
    the three splits with every image, the seed 0 for a later share.
    """
    parsed_arguments = parse_dataset_subset_arguments(arguments=["--source_dataset_folder", "source",
                                                                 "--output_dataset_folder", "subset"])
    assert vars(parsed_arguments) == {"source_dataset_folder": Path("source"), "output_dataset_folder": Path("subset"),
                                      "class_names_file": None, **DEFAULT_SUBSET_SETTINGS}


def test_subset_arguments_reach_every_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that every argument of the command line reaches its setting, a '~' left by the shell after '=' being
    expanded to the home folder, and that a share that is not a number is refused with the usage.

    Args:
        monkeypatch (pytest.MonkeyPatch): The fixture setting the home folder of the test.
    """
    monkeypatch.setenv(name="HOME", value="/home/tester")
    parsed_arguments = parse_dataset_subset_arguments(arguments=[
        "--source_dataset_folder=~/Data/source", "--output_dataset_folder=~/Data/subset",
        "--class_names_file=~/classes.txt", "--splits", "train", "test", "--sample_fraction", "0.1", "--seed", "3"])
    assert vars(parsed_arguments) == {"source_dataset_folder": Path("/home/tester/Data/source"),
                                      "output_dataset_folder": Path("/home/tester/Data/subset"),
                                      "class_names_file": Path("/home/tester/classes.txt"),
                                      "split_names": ["train", "test"], "sample_fraction": 0.1, "seed": 3}

    with pytest.raises(expected_exception=SystemExit) as exit_information:
        parse_dataset_subset_arguments(arguments=["--source_dataset_folder", "source", "--output_dataset_folder",
                                                  "subset", "--sample_fraction", "half"])
    assert exit_information.value.code == 2
