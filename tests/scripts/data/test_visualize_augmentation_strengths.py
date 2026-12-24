"""
Tests of scripts/data/visualize_augmentation_strengths.py, the figures showing every augmentation type of DataAugmenter
alone at the supervised and the self-supervised strengths: the files written for every type, followed by the figures of
the crop aspect ratio and of the noise levels, each a readable image of the expected width, and the example images
chosen among different sources, the group of a sample named by the group key. Its command line takes the split and the
output folder, and optionally the configuration, the number of images, the seed and the group key, and prints its help
without arguments.
"""

import inspect
import json

import cv2
import numpy as np
import pytest
import yaml

from pathlib import Path
from typing import Any, Dict, List

from scripts.data.visualize_augmentation_strengths import (CELL_GAP, DEFAULT_CONFIGURATION_PATH,
                                                           DEFAULT_EXAMPLE_SETTINGS, EXPLAINED_NOISE_LEVELS,
                                                           parse_augmentation_strengths_arguments,
                                                           select_example_images, visualize_augmentation_strengths)
from vision_training.data.augmentations import AUGMENTATION_TYPES

# Self-supervised configuration whose data augmentation section builds the augmenters of the tests
CONFIGURATION_PATH = (Path(__file__).parents[3] / "vision_training" / "configurations" / "self_supervised" /
                      "configuration_synthetic_shapes.yaml")

# Arguments of the command line of the script, every one described by its help
FIGURE_SCRIPT_ARGUMENTS = ["--split_folder", "--output_folder", "--configuration_path", "--number_images", "--seed",
                           "--group_key"]

# Side of the test images, large enough for the captions of the crop on two lines
IMAGE_SIZE = 64


def write_fake_split(split_folder: Path, samples: List[Dict[str, Any]]) -> None:
    """
    Writes a split in the format of the self-supervised layouts holding groups, a 'labels.json' of two categories whose
    samples hold their camera in their groups, with a random image file for every sample.

    Args:
        split_folder (Path): The split folder, receiving 'data/' and 'labels.json'.
        samples (List[Dict[str, Any]]): The samples of the manifest, each with its 'file_name'.
    """
    categories = [{"id": 1, "name": "circle"}, {"id": 2, "name": "square"}]
    (split_folder / "data").mkdir(parents=True)
    random_generator = np.random.default_rng(seed=0)
    for sample in samples:
        image_path = split_folder / "data" / sample["file_name"]
        image_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(filename=str(image_path), img=random_generator.integers(low=0, high=256, size=(36, 48, 3),
                                                                            dtype=np.uint8))
    (split_folder / "labels.json").write_text(json.dumps({"categories": categories, "samples": samples}),
                                              encoding="utf-8")


def build_sample(sample_identifier: int, camera: str, category_identifier: int | None) -> Dict[str, Any]:
    """
    Builds a sample of a fake manifest, of the given camera and category, or without category when it is None.

    Args:
        sample_identifier (int): The identifier of the sample, giving its file name.
        camera (str): The camera of its groups.
        category_identifier (int | None): Its category identifier, or None for an image without category.

    Returns:
        Dict[str, Any]: The sample.
    """
    sample = {"id": sample_identifier, "file_name": f"{camera}/{sample_identifier}.png", "groups": {"camera": camera}}
    if category_identifier is not None:
        sample["category_id"] = category_identifier
    return sample


def test_figures_are_written_for_every_type(tmp_path: Path) -> None:
    """
    Verifies visualize_augmentation_strengths on a fake split: one figure named after every augmentation type, then the
    explanations of the crop aspect ratio and of the noise levels, each a readable image of the expected width at the
    input size of the configuration.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    samples = [build_sample(sample_identifier=1, camera="c1", category_identifier=1),
               build_sample(sample_identifier=2, camera="c2", category_identifier=2)]
    write_fake_split(split_folder=tmp_path / "validation", samples=samples)

    # The configuration of the tests at the size of the test images
    configuration = yaml.safe_load(CONFIGURATION_PATH.read_text(encoding="utf-8"))
    configuration["Data"]["image_settings"]["size"] = IMAGE_SIZE
    configuration_path = tmp_path / "configuration.yaml"
    configuration_path.write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")

    written_paths = visualize_augmentation_strengths(configuration_path=configuration_path,
                                                     split_folder=tmp_path / "validation",
                                                     output_folder=tmp_path / "figures", number_images=2, seed=0,
                                                     group_key="camera")
    # Three columns per type, the image and the regions of the three ratios, the image and every noise level
    explanation_columns = {"random_crop_aspect_ratio_explained.png": 4,
                           "random_noise_levels_explained.png": 1 + len(EXPLAINED_NOISE_LEVELS)}
    assert [path.name for path in written_paths] == ([f"{name}.png" for name in AUGMENTATION_TYPES] +
                                                     list(explanation_columns))
    for figure_path in written_paths:
        figure = cv2.imread(filename=str(figure_path))
        number_columns = explanation_columns.get(figure_path.name, 3)
        assert figure is not None and figure.shape[1] == number_columns * IMAGE_SIZE + (number_columns + 1) * CELL_GAP


def test_example_images_come_from_different_sources(tmp_path: Path) -> None:
    """
    Verifies select_example_images on a split whose first camera holds four of its six images: with the group key of
    the cameras, the two chosen images come from the two cameras whatever the seed and a third image is refused, the
    split holding two cameras only; without a group key every image is its own source, named after its file, so that
    three images are chosen; a group key no sample holds behaves like no key.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    samples = ([build_sample(sample_identifier=identifier, camera="c1", category_identifier=1 + identifier % 2)
                for identifier in range(1, 5)] +
               [build_sample(sample_identifier=identifier, camera="c2", category_identifier=1 + identifier % 2)
                for identifier in range(5, 7)])
    write_fake_split(split_folder=tmp_path / "validation", samples=samples)

    # One image per camera whatever the seed, each with its camera as source and its category name
    for seed in range(10):
        examples = select_example_images(split_folder=tmp_path / "validation", number_images=2, seed=seed,
                                         group_key="camera")
        assert sorted(example["source"] for example in examples) == ["c1", "c2"]
        assert all(example["path"].is_file() and example["category"] in ("circle", "square") for example in examples)
    with pytest.raises(expected_exception=ValueError, match="2 different sources"):
        select_example_images(split_folder=tmp_path / "validation", number_images=3, seed=0, group_key="camera")

    # Without a group key, or with one no sample holds, every image is a source named after its file
    for group_key in [None, "robot"]:
        examples = select_example_images(split_folder=tmp_path / "validation", number_images=3, seed=0,
                                         group_key=group_key)
        assert len({example["source"] for example in examples}) == 3
        assert all(example["source"] == example["path"].stem for example in examples)


def test_figure_script_without_arguments_prints_its_help(capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the figure script launched without any argument prints the help of every one of its arguments and
    stops without drawing anything, instead of failing on the missing folders.

    Args:
        capsys (pytest.CaptureFixture): The captured console output.
    """
    with pytest.raises(expected_exception=SystemExit) as exit_information:
        parse_augmentation_strengths_arguments(arguments=[])
    assert exit_information.value.code == 0
    help_text = capsys.readouterr().out
    assert [argument for argument in FIGURE_SCRIPT_ARGUMENTS if argument not in help_text] == []


def test_figure_arguments_default_to_the_synthetic_shapes_classifier() -> None:
    """
    Verifies that the figure script given only its two folders resizes the images to the synthetic shapes classifier
    of the repository, an existing configuration, with DEFAULT_EXAMPLE_SETTINGS, and that the parsed arguments are
    exactly the parameters of visualize_augmentation_strengths, so that the main block passes them all.
    """
    parsed_arguments = parse_augmentation_strengths_arguments(arguments=["--split_folder", "validation",
                                                                         "--output_folder", "figures"])
    assert vars(parsed_arguments) == {"split_folder": Path("validation"), "output_folder": Path("figures"),
                                      "configuration_path": DEFAULT_CONFIGURATION_PATH, **DEFAULT_EXAMPLE_SETTINGS}
    assert DEFAULT_CONFIGURATION_PATH.is_file()
    assert DEFAULT_CONFIGURATION_PATH.parts[-2:] == ("classification", "configuration_synthetic_shapes.yaml")
    assert set(vars(parsed_arguments)) == set(inspect.signature(visualize_augmentation_strengths).parameters)


def test_figure_arguments_reach_every_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that every setting of visualize_augmentation_strengths can be given on the command line of the figure
    script, the paths starting with a '~' the shell leaves after '=' expanded to the home folder.

    Args:
        tmp_path (Path): The pytest temporary directory, standing for the home folder.
        monkeypatch (pytest.MonkeyPatch): Sets the home folder.
    """
    monkeypatch.setenv(name="HOME", value=str(tmp_path))
    parsed_arguments = parse_augmentation_strengths_arguments(arguments=[
        "--split_folder=~/dataset/validation", "--output_folder=~/figures", "--configuration_path=~/configuration.yaml",
        "--number_images", "2", "--seed", "5", "--group_key", "camera"])
    assert vars(parsed_arguments) == {"split_folder": tmp_path / "dataset" / "validation",
                                      "output_folder": tmp_path / "figures",
                                      "configuration_path": tmp_path / "configuration.yaml", "number_images": 2,
                                      "seed": 5, "group_key": "camera"}


@pytest.mark.parametrize(argnames="arguments", argvalues=[
    ["--output_folder", "figures"],
    ["--split_folder", "validation"],
    ["--split_folder", "validation", "--output_folder", "figures", "--number_images", "four"],
    ["--split_folder", "validation", "--output_folder", "figures", "--seed", "zero"]])
def test_figure_script_refuses_missing_folders_or_malformed_numbers(arguments: List[str],
                                                                    capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the figure script stops with its usage and the error, before any configuration is read, when a
    folder is missing or the number of images or the seed is not a whole number.

    Args:
        arguments (List[str]): The command line arguments.
        capsys (pytest.CaptureFixture): The captured console output.
    """
    with pytest.raises(expected_exception=SystemExit) as exit_information:
        parse_augmentation_strengths_arguments(arguments=arguments)
    assert exit_information.value.code == 2
    assert "error:" in capsys.readouterr().err
