"""
Tests of the images without labels of the knowledge distillation: UnlabelledImageDataset of
vision_training/data/unlabelled_dataset.py lists the images of a folder and of its subfolders, other files left out,
and reads them as the labelled splits are read, with their window in the network input, and get_unlabelled_dataloader
of vision_training/data/loaders.py gives full batches of them, refusing a folder holding fewer images than a batch.
"""

import cv2
import numpy as np
import pytest
import torch

from pathlib import Path
from typing import List

from vision_training.data.loaders import get_unlabelled_dataloader
from vision_training.data.preprocessing import compute_image_window, preprocess_image
from vision_training.data.unlabelled_dataset import UnlabelledImageDataset

# Size of the square network input of the tests
TEST_IMAGE_SIZE = 32


def write_unlabelled_folder(folder: Path) -> List[Path]:
    """
    Writes a folder of images without labels as a camera export may hold them: images of different sizes at its top
    and in nested subfolders, next to a labels file and a text file, which are not images.

    Args:
        folder (Path): The folder to write.

    Returns:
        List[Path]: The written images, in the sorted order of their paths.
    """
    image_sizes = {folder / "camera_b" / "day_2" / "frame_2.png": (40, 80),
                   folder / "camera_a" / "frame_1.jpg": (64, 48),
                   folder / "frame_0.png": (30, 30)}
    for image_index, (image_path, (height, width)) in enumerate(image_sizes.items()):
        image_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(filename=str(image_path), img=np.full(shape=(height, width, 3), fill_value=50 * (image_index + 1),
                                                          dtype=np.uint8))
    (folder / "labels.json").write_text(data="{}")
    (folder / "camera_a" / "notes.txt").write_text(data="not an image")
    return sorted(image_sizes)


def test_dataset_reads_every_image_of_the_folder_and_its_subfolders(tmp_path: Path) -> None:
    """
    Verifies that the dataset lists the images of the folder and of every subfolder in the sorted order of their
    paths, the other files left out, and gives every image resized as the labelled splits are, with its window in the
    network input and its position in the list as identifier.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    image_paths = write_unlabelled_folder(folder=tmp_path / "unlabelled")
    dataset = UnlabelledImageDataset(image_folder=tmp_path / "unlabelled", image_size=TEST_IMAGE_SIZE, keep_ratio=True)
    assert len(dataset) == 3
    for image_index, image_path in enumerate(image_paths):
        sample = dataset[image_index]
        original_image = cv2.imread(filename=str(image_path))
        expected_image = preprocess_image(image=original_image, image_size=TEST_IMAGE_SIZE, keep_ratio=True)
        assert sample["images"].dtype == torch.uint8 and tuple(sample["images"].shape) == (3, TEST_IMAGE_SIZE,
                                                                                          TEST_IMAGE_SIZE)
        assert torch.equal(sample["images"], torch.from_numpy(expected_image).permute(dims=(2, 0, 1)))
        expected_window = compute_image_window(image_height=original_image.shape[0],
                                               image_width=original_image.shape[1], image_size=TEST_IMAGE_SIZE,
                                               keep_ratio=True)
        assert np.array_equal(sample["image_windows"].numpy(), expected_window)
        assert sample["sample_identifiers"].item() == image_index


def test_loader_gives_full_batches_and_refuses_a_small_folder(tmp_path: Path) -> None:
    """
    Verifies that the loader of the unlabelled images reads them with the image settings of the run in full batches
    only, the last incomplete batch of every pass left out, and that a folder holding fewer images than a batch or no
    image at all is refused.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    write_unlabelled_folder(folder=tmp_path / "unlabelled")
    model_configuration = {"Data": {"image_settings": {"size": TEST_IMAGE_SIZE, "keep_ratio": False}}}
    dataloader = get_unlabelled_dataloader(image_folder=tmp_path / "unlabelled",
                                           model_configuration=model_configuration, batch_size=2)
    batches = list(dataloader)
    assert len(batches) == 1
    assert tuple(batches[0]["images"].shape) == (2, 3, TEST_IMAGE_SIZE, TEST_IMAGE_SIZE)
    assert torch.equal(batches[0]["image_windows"], torch.tensor(data=[[0.0, 0.0, TEST_IMAGE_SIZE,
                                                                        TEST_IMAGE_SIZE]] * 2))

    # A batch larger than the folder, and a folder without any image
    with pytest.raises(expected_exception=ValueError, match="holds 3 images, fewer than "
                                                            "'Distillation.unlabelled_batch_size' 4"):
        get_unlabelled_dataloader(image_folder=tmp_path / "unlabelled", model_configuration=model_configuration,
                                  batch_size=4)
    (tmp_path / "empty").mkdir()
    with pytest.raises(expected_exception=FileNotFoundError, match="No image found"):
        get_unlabelled_dataloader(image_folder=tmp_path / "empty", model_configuration=model_configuration,
                                  batch_size=1)
