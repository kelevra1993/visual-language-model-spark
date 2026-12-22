"""
Sources of the figures of the self-supervised series of the tutorial videos (tutorials/figures/self_supervised/): the
launch file of the task named in tutorial_sources.yaml (repository file self_supervised_configuration), whose settings
the chapters show and whose model, views, checks and run name the figures build on the CPU, no run of a real size
existing yet for the task, and the star of the series, a test image of the synthetic shapes committed with its reduced
manifest in the dataset files of the run snapshots (tutorials/run_snapshots/datasets) and read from there in every
build. The two random views of an image are drawn by the DataAugmenter of the launch file exactly as the sample images
of an evaluation draw them (SAMPLE_VIEWS_SEED plus the sample identifier). The figure families of this folder (views,
configuration checks, DINO figures) all read their sources through these helpers.
"""

import json
import random

import torch

from pathlib import Path
from typing import Any, Dict, Tuple

from tutorials.figures.figure_utilities import find_repository_file, find_snapshot_root, read_network_input
from vision_training.configuration_processing.configuration_loader import load_configuration
from vision_training.configuration_processing.run_name import (TASK_CODES, build_backbone_tokens, build_input_tokens,
                                                               build_optimizer_tokens, build_run_name,
                                                               build_self_supervised_sections)
from vision_training.data.augmentations import AugmentationReport, DataAugmenter
from vision_training.trainers.self_supervised_trainer import SAMPLE_VIEWS_SEED

# Name of the launch file of the task under 'repository_files' of tutorial_sources.yaml
LAUNCH_CONFIGURATION_KEY = "self_supervised_configuration"

# Test split of the synthetic shapes committed in the dataset files of the run snapshots, relative to its datasets/
# folder, and the image of that split the figures draw: the star of the series, with the category its manifest must
# give it. The split comes from the 9-class dataset generated on 2026-10-11, which the machine of the runs no longer
# holds, so that the image is read from the committed files in every build
STAR_SPLIT_FOLDER = Path("classifier_data") / "synthetic_shapes" / "test"
STAR_SAMPLE_NAME = "test_000000.png"
STAR_CATEGORY_NAME = "star"


def read_launch_configuration() -> Dict[str, Any]:
    """
    Reads the launch file of the self-supervised task, whose settings the chapters show and whose model, views and
    checks the figures build, as it is written (its '${DATA_ROOT}' paths are not read: the star comes from the
    committed dataset files, see read_star_sample).

    Returns:
        Dict[str, Any]: The configuration, with its ExperimentConfiguration, Optimization, Data and model sections.
    """
    return load_configuration(configuration_path=find_repository_file(file_key=LAUNCH_CONFIGURATION_KEY))


def read_star_sample() -> Dict[str, Any]:
    """
    Finds the star of the series in the test split committed in the dataset files of the run snapshots, and checks in
    the manifest of that split that it is a star, so that committed files replaced by those of another dataset (the
    same file name then holding another shape) stop the build instead of narrating another shape as the star.

    Returns:
        Dict[str, Any]: The sample, with its 'identifier' in the manifest, the 'path' of its image and its
            'class_name'.

    Raises:
        FileNotFoundError: If the image is not in the committed split.
        ValueError: If the manifest of the split does not list the image, or lists it under another category.
    """
    split_folder = find_snapshot_root() / "datasets" / STAR_SPLIT_FOLDER
    image_path = split_folder / "data" / STAR_SAMPLE_NAME
    if not image_path.exists():
        raise FileNotFoundError(f"No star {image_path} in the dataset files of the run snapshots: restore it from "
                                f"git.")

    # Category of the image in the committed manifest, which must be the star
    manifest = json.loads((split_folder / "labels.json").read_text(encoding="utf-8"))
    category_names = {category["id"]: category["name"] for category in manifest["categories"]}
    star_samples = [sample for sample in manifest["samples"] if sample["file_name"] == STAR_SAMPLE_NAME]
    if [category_names[sample["category_id"]] for sample in star_samples] != [STAR_CATEGORY_NAME]:
        raise ValueError(f"The star {STAR_SAMPLE_NAME} is not listed once as a {STAR_CATEGORY_NAME!r} in "
                         f"{split_folder}/labels.json: restore the dataset files of the run snapshots from git.")
    return {"identifier": int(star_samples[0]["id"]), "path": image_path, "class_name": STAR_CATEGORY_NAME}


def read_sample_image(sample: Dict[str, Any], configuration: Dict[str, Any]) -> torch.Tensor:
    """
    Reads a sample image the way the loaders of a run of the launch file would, at its input size and with its aspect
    ratio setting, as one [1, 3, H, W] float BGR batch in [0, 255].

    Args:
        sample (Dict[str, Any]): The sample, from read_star_sample.
        configuration (Dict[str, Any]): The configuration of the launch file.

    Returns:
        torch.Tensor: The image.
    """
    image_settings = configuration["Data"]["image_settings"]
    return read_network_input(image_path=sample["path"], image_size=int(image_settings["size"]),
                              keep_ratio=bool(image_settings["keep_ratio"]))


def build_view_augmenter(configuration: Dict[str, Any]) -> DataAugmenter:
    """
    Builds the DataAugmenter of the launch file with the self-supervised strengths, from its augmentation section, the
    augmenter that draws the views of a training step and of the sample images of an evaluation.

    Args:
        configuration (Dict[str, Any]): The configuration of the launch file.

    Returns:
        DataAugmenter: The augmenter of the views.
    """
    return DataAugmenter(augmentation_configuration=configuration["Data"]["data_augmentation"], self_supervised=True)


def draw_sample_views(augmenter: DataAugmenter, image: torch.Tensor, sample_identifier: int) -> Tuple[
                      torch.Tensor, torch.Tensor, AugmentationReport, AugmentationReport]:
    """
    Draws the two global views of a test image as SelfSupervisedTrainer.build_sample_image draws them for the sample
    images of every evaluation: Python's random module and PyTorch seeded with SAMPLE_VIEWS_SEED plus the sample
    identifier, the random state of the caller restored afterwards. The parameters drawn with Python's random module
    match those of a run; the noise and plasma maps drawn by PyTorch differ from a GPU run, its generator being another
    one.

    Args:
        augmenter (DataAugmenter): The augmenter of the views.
        image (torch.Tensor): The [1, 3, H, W] float BGR image in [0, 255].
        sample_identifier (int): The identifier of the image in the test manifest.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, AugmentationReport, AugmentationReport]: The first and second [1, 3, H, W]
            views, and the report of the augmentations drawn for each.
    """
    views_seed = SAMPLE_VIEWS_SEED + sample_identifier
    caller_random_state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed=views_seed)
            random.seed(views_seed)
            first_view, second_view, first_reports, second_reports = augmenter.create_views(
                images=image, image_windows=torch.tensor(data=[[0.0, 0.0, image.shape[-1], image.shape[-2]]] *
                                                         image.shape[0], dtype=torch.float32))
    finally:
        random.setstate(caller_random_state)
    return first_view, second_view, first_reports[0], second_reports[0]


def describe_launch_settings(configuration: Dict[str, Any]) -> Dict[str, Any]:
    """
    Gives the facts of the launch file no placeholder of a storyboard can read from its keys: how many augmentation
    types it activates for the views, and the name a run of the file gets with the sections of that name (the task
    code, the input and backbone tokens of every task, the tokens of the prototype heads, those of the method and
    those of the optimizer), built by the run name functions of the repository so that the run name scene of the first
    chapter shows the name a launch would print.

    Args:
        configuration (Dict[str, Any]): The configuration of the launch file.

    Returns:
        Dict[str, Any]: The facts, named launch.*.
    """
    augmentation_types = configuration["Data"]["data_augmentation"]["types"]
    model_configuration = {section_name: section for section_name, section in configuration.items()
                           if section_name != "ExperimentConfiguration"}
    head_tokens, method_tokens = build_self_supervised_sections(model_configuration=model_configuration)
    return {"launch.activated_type_count": sum(bool(settings["activated"]) for settings in augmentation_types.values()),
            "launch.type_count": len(augmentation_types),
            "launch.run_name": build_run_name(experiment_configuration=configuration["ExperimentConfiguration"],
                                              model_configuration=model_configuration),
            "launch.name.task": TASK_CODES[configuration["ExperimentConfiguration"]["task"]],
            "launch.name.input": "-".join(build_input_tokens(model_configuration=model_configuration)),
            "launch.name.backbone": "-".join(build_backbone_tokens(model_configuration=model_configuration)),
            "launch.name.heads": "-".join(head_tokens), "launch.name.method": "-".join(method_tokens),
            "launch.name.optimizer": "-".join(build_optimizer_tokens(model_configuration=model_configuration))}
