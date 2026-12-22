"""
View figures of the self-supervised series of the tutorial videos (chapter 1, the two global views), made by
tutorials/figures/self_supervised/figures.py without any trained run: the star of the series (a test image of the
synthetic shapes committed in the run snapshots) written with the two views the DataAugmenter of the launch file draws
for it from the seed of its sample image, as the sample images of an evaluation draw them, and the augmentations drawn
for both views as the input viewer lists them (describe_report), the listings of the views scene. The area and aspect
ratio ranges of the crop of the views, which the narration quotes, are read from the self-supervised strengths of the
code.
"""

import cv2
import numpy
import torch

from pathlib import Path
from typing import Any, Dict

from tutorials.figures.self_supervised.ssl_sources import (build_view_augmenter, draw_sample_views,
                                                          read_sample_image, read_star_sample)
from vision_training.data.augmentations import SELF_SUPERVISED_AUGMENTATION_STRENGTHS


def write_image(image: torch.Tensor, output_path: Path) -> None:
    """
    Writes a [1, 3, H, W] float BGR image in [0, 255] as a PNG file, a thumbnail of the views scenes.

    Args:
        image (torch.Tensor): The image or view.
        output_path (Path): The PNG file, its folder created if missing.

    Raises:
        OSError: If the file cannot be written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    array = image[0].permute(1, 2, 0).numpy().clip(min=0, max=255).astype(numpy.uint8)
    if not cv2.imwrite(filename=str(output_path), img=array):
        raise OSError(f"The figure {output_path} could not be written.")


def describe_crop_ranges() -> Dict[str, Any]:
    """
    Gives the ranges of the random crop of the two global views, the share of the image area it keeps and its aspect
    ratio, read from SELF_SUPERVISED_AUGMENTATION_STRENGTHS of the code, so that the views scenes of the first chapter
    quote the strengths the views are drawn with (the ratio 1.0 / 2.0 of the constant is not a literal the storyboards
    can read).

    Returns:
        Dict[str, Any]: The facts, named views.crop_*.
    """
    minimum_area, maximum_area = SELF_SUPERVISED_AUGMENTATION_STRENGTHS["crop_area_range"]
    minimum_aspect_ratio, maximum_aspect_ratio = SELF_SUPERVISED_AUGMENTATION_STRENGTHS["crop_aspect_ratio_range"]
    return {"views.crop_minimum_area": float(minimum_area), "views.crop_maximum_area": float(maximum_area),
            "views.crop_minimum_aspect_ratio": float(minimum_aspect_ratio),
            "views.crop_maximum_aspect_ratio": float(maximum_aspect_ratio)}


def make_view_figures(output_folder: Path, configuration: Dict[str, Any]) -> Dict[str, Any]:
    """
    Writes the star and its two global views into views/, the listings of the augmentations drawn for both views into
    listings/, and gives the facts the views scenes quote, the ranges of the crop of the views among them.

    Args:
        output_folder (Path): The figures folder of the series.
        configuration (Dict[str, Any]): The configuration of the launch file, whose augmentation draws the views.

    Returns:
        Dict[str, Any]: The facts, named views.*.
    """
    star = read_star_sample()
    image = read_sample_image(sample=star, configuration=configuration)
    augmenter = build_view_augmenter(configuration=configuration)
    first_view, second_view, first_report, second_report = draw_sample_views(
        augmenter=augmenter, image=image, sample_identifier=star["identifier"])

    # The star with its two views, as the sample image of an evaluation draws them
    stem = star["path"].stem
    for suffix, picture in [("image", image), ("view_1", first_view), ("view_2", second_view)]:
        write_image(image=picture, output_path=output_folder / "views" / f"{stem}_{suffix}.png")

    # The augmentations drawn for every view, as the input viewer lists them
    for view_name, report in [("view_1", first_report), ("view_2", second_report)]:
        listing_path = output_folder / "listings" / f"{stem}_{view_name}_augmentations.txt"
        listing_path.parent.mkdir(parents=True, exist_ok=True)
        listing_path.write_text(data="\n".join(augmenter.describe_report(report=report)) + "\n", encoding="utf-8")
    return {"views.image_size": int(image.shape[-1]), "views.star.name": stem,
            "views.star.class": star["class_name"].replace("_", " "), **describe_crop_ranges()}
