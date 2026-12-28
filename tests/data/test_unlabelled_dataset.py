"""
Tests of the samples without labels of the knowledge distillation: UnlabelledImageDataset of
vision_training/data/unlabelled_dataset.py lists the images of a folder and of its subfolders, other files left out,
and reads them as the labelled splits are read, with their window in the network input, or cuts one random tile out
of each for a semantic segmentation run trained on tiles, UnlabelledSequenceDataset
gives every folder holding images as one sequence, its frames in the order of their file names, the sequences longer
than the maximum sequence length left out with red warnings, and get_unlabelled_dataloader of
vision_training/data/loaders.py gives full batches of them, the sequences padded to the longest one of their batch,
refusing a folder holding fewer images, or sequences, than a batch.
"""

import cv2
import numpy as np
import pytest
import torch

from pathlib import Path
from typing import Dict, List

from vision_training.data.loaders import get_unlabelled_dataloader
from vision_training.data.preprocessing import compute_image_window, preprocess_image
from vision_training.data.unlabelled_dataset import UnlabelledImageDataset, UnlabelledSequenceDataset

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


def test_dataset_cuts_one_random_tile_per_image_of_a_run_trained_on_tiles(tmp_path: Path) -> None:
    """
    Verifies that, for a semantic segmentation run trained on tiles ('Data.tiling'), the dataset cuts one tile of the
    network size out of every image, at another place from one read to the next, an image scaled below a tile being
    padded with black on its bottom and right sides with its window on the image alone, and that the loader gives the
    tiling scale of the run to the dataset, or none for a run trained on whole images.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    # Image larger than a tile whose pixels hold their own column and row, and a plain image smaller than a tile
    image_height, image_width = 96, 128
    columns, rows = np.meshgrid(np.arange(image_width), np.arange(image_height))
    large_image = np.stack(arrays=[columns, rows, np.full_like(columns, fill_value=7)], axis=-1).astype(np.uint8)
    (tmp_path / "tiles").mkdir()
    cv2.imwrite(filename=str(tmp_path / "tiles" / "image_0.png"), img=large_image)
    cv2.imwrite(filename=str(tmp_path / "tiles" / "image_1.png"),
                img=np.full(shape=(30, 30, 3), fill_value=150, dtype=np.uint8))

    # Tiles at the full resolution: a part of the image, its columns and rows following each other from its corner
    dataset = UnlabelledImageDataset(image_folder=tmp_path / "tiles", image_size=TEST_IMAGE_SIZE, keep_ratio=True,
                                     tiling_scale=1.0)
    tile_corners = set()
    for _ in range(20):
        sample = dataset[0]
        tile = sample["images"]
        tile_left, tile_top = int(tile[0, 0, 0]), int(tile[1, 0, 0])
        tile_corners.add((tile_left, tile_top))
        assert tile.dtype == torch.uint8 and tuple(tile.shape) == (3, TEST_IMAGE_SIZE, TEST_IMAGE_SIZE)
        assert torch.equal(tile[0], torch.arange(tile_left, tile_left + TEST_IMAGE_SIZE,
                                                 dtype=torch.uint8).expand(TEST_IMAGE_SIZE, TEST_IMAGE_SIZE))
        assert torch.equal(tile[1], torch.arange(tile_top, tile_top + TEST_IMAGE_SIZE,
                                                 dtype=torch.uint8)[:, None].expand(TEST_IMAGE_SIZE, TEST_IMAGE_SIZE))
        assert sample["image_windows"].tolist() == [0.0, 0.0, TEST_IMAGE_SIZE, TEST_IMAGE_SIZE]
    assert len(tile_corners) > 1

    # Image scaled to half its sides, smaller than a tile: black padding on its bottom and right, window on the image
    half_scale_dataset = UnlabelledImageDataset(image_folder=tmp_path / "tiles", image_size=TEST_IMAGE_SIZE,
                                                keep_ratio=True, tiling_scale=0.5)
    small_sample = half_scale_dataset[1]
    assert tuple(small_sample["images"].shape) == (3, TEST_IMAGE_SIZE, TEST_IMAGE_SIZE)
    assert torch.all(small_sample["images"][:, :15, :15] == 150)
    assert torch.all(small_sample["images"][:, 15:] == 0) and torch.all(small_sample["images"][:, :, 15:] == 0)
    assert small_sample["image_windows"].tolist() == [0.0, 0.0, 15.0, 15.0]
    assert small_sample["sample_identifiers"].item() == 1

    # The loader reads the tiling of the run: its scale when the run trains on tiles, whole images otherwise
    for tiling_activated, expected_tiling_scale in [(True, 0.5), (False, None)]:
        model_configuration = {"Data": {"image_settings": {"size": TEST_IMAGE_SIZE, "keep_ratio": True},
                                        "tiling": {"activated": tiling_activated, "scale": 0.5, "overlap": 8}}}
        dataloader = get_unlabelled_dataloader(image_folder=tmp_path / "tiles",
                                               model_configuration=model_configuration, batch_size=2, sequences=False)
        assert dataloader.dataset.tiling_scale == expected_tiling_scale
        assert tuple(next(iter(dataloader))["images"].shape) == (2, 3, TEST_IMAGE_SIZE, TEST_IMAGE_SIZE)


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
                                           model_configuration=model_configuration, batch_size=2, sequences=False)
    batches = list(dataloader)
    assert len(batches) == 1
    assert tuple(batches[0]["images"].shape) == (2, 3, TEST_IMAGE_SIZE, TEST_IMAGE_SIZE)
    assert torch.equal(batches[0]["image_windows"], torch.tensor(data=[[0.0, 0.0, TEST_IMAGE_SIZE,
                                                                        TEST_IMAGE_SIZE]] * 2))

    # A batch larger than the folder, and a folder without any image
    with pytest.raises(expected_exception=ValueError, match="holds 3 images, fewer than "
                                                            "'Distillation.unlabelled_batch_size' 4"):
        get_unlabelled_dataloader(image_folder=tmp_path / "unlabelled", model_configuration=model_configuration,
                                  batch_size=4, sequences=False)
    (tmp_path / "empty").mkdir()
    with pytest.raises(expected_exception=FileNotFoundError, match="No image found"):
        get_unlabelled_dataloader(image_folder=tmp_path / "empty", model_configuration=model_configuration,
                                  batch_size=1, sequences=False)


def write_unlabelled_sequences(folder: Path) -> Dict[str, List[Path]]:
    """
    Writes a folder of sequences without labels: a sequence of three frames whose file names sort by their numbers
    ('frame_2' before 'frame_10'), a nested sequence of two frames named like those of a sequence split, and a
    sequence of five frames, every frame filled with its own grey level, next to a labels file, which is not a frame.

    Args:
        folder (Path): The folder to write.

    Returns:
        Dict[str, List[Path]]: The frames of every sequence in their reading order, by the folder of the sequence
            relative to the written folder.
    """
    sequence_frames = {"clips/parcel_a": ["000000.png", "000001.png"],
                       "long_clip": [f"{frame_index:06d}.png" for frame_index in range(5)],
                       "parcel_b": ["frame_1.png", "frame_2.png", "frame_10.png"]}
    frame_paths: Dict[str, List[Path]] = {}
    grey_level = 0
    for sequence_name, frame_names in sequence_frames.items():
        (folder / sequence_name).mkdir(parents=True)
        frame_paths[sequence_name] = [folder / sequence_name / frame_name for frame_name in frame_names]
        for frame_path in frame_paths[sequence_name]:
            grey_level += 20
            cv2.imwrite(filename=str(frame_path), img=np.full(shape=(40, 60, 3), fill_value=grey_level, dtype=np.uint8))
    (folder / "labels.json").write_text(data="{}")
    return frame_paths


def test_sequence_dataset_reads_every_folder_of_frames_in_file_name_order(tmp_path: Path,
                                                                          capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the dataset of the sequences without labels gives every folder holding images as one sequence, in
    the order of the folder paths, its frames in the order of their file names with their numbers compared as
    numbers, read as the frames of the labelled splits with a sequence mask of real frames only and without labels,
    and that a sequence longer than the maximum sequence length is left out with a red warning and the total.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the warnings.
    """
    frame_paths = write_unlabelled_sequences(folder=tmp_path / "unlabelled")
    dataset = UnlabelledSequenceDataset(sequence_folder=tmp_path / "unlabelled", image_size=TEST_IMAGE_SIZE,
                                        keep_ratio=True, maximum_sequence_length=4)

    # The sequence of five frames is left out, the two others kept in the order of their folders
    printed_output = capsys.readouterr().out
    assert "Sequence 'long_clip' Of The Unlabelled Data Split Has 5 Frames" in printed_output
    assert "1 Sequences Of The Unlabelled Data Split Are Longer Than The Maximum Sequence Length (4)" in printed_output
    assert len(dataset) == 2
    for sequence_index, sequence_name in enumerate(["clips/parcel_a", "parcel_b"]):
        sample = dataset[sequence_index]
        assert set(sample) == {"images", "sequence_mask", "sample_identifiers"}
        expected_frames = torch.stack(tensors=[torch.from_numpy(preprocess_image(
            image=cv2.imread(filename=str(frame_path)), image_size=TEST_IMAGE_SIZE, keep_ratio=True)).permute(
            dims=(2, 0, 1)) for frame_path in frame_paths[sequence_name]])
        assert sample["images"].dtype == torch.uint8 and torch.equal(sample["images"], expected_frames)
        assert sample["sequence_mask"].tolist() == [True] * len(frame_paths[sequence_name])
        assert sample["sample_identifiers"].item() == sequence_index

    # A folder without any image holds no sequence
    (tmp_path / "empty").mkdir()
    with pytest.raises(expected_exception=FileNotFoundError, match="No image found"):
        UnlabelledSequenceDataset(sequence_folder=tmp_path / "empty", image_size=TEST_IMAGE_SIZE, keep_ratio=True,
                                  maximum_sequence_length=4)


def test_loader_pads_the_sequences_and_refuses_a_small_folder(tmp_path: Path) -> None:
    """
    Verifies that the loader of the sequences without labels reads them with the image and sequence settings of the
    run in full batches padded to their longest sequence, black frames out of the sequence mask following the real
    ones, without labels, and that a folder holding fewer sequences than a batch is refused.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    write_unlabelled_sequences(folder=tmp_path / "unlabelled")
    model_configuration = {"Data": {"image_settings": {"size": TEST_IMAGE_SIZE, "keep_ratio": False},
                                    "sequence_settings": {"maximum_sequence_length": 4}}}
    dataloader = get_unlabelled_dataloader(image_folder=tmp_path / "unlabelled",
                                           model_configuration=model_configuration, batch_size=2, sequences=True)
    batches = list(dataloader)
    assert len(batches) == 1
    assert set(batches[0]) == {"images", "sequence_mask", "sample_identifiers"}
    assert tuple(batches[0]["images"].shape) == (2, 3, 3, TEST_IMAGE_SIZE, TEST_IMAGE_SIZE)

    # The sequence of two frames ends with a black padding frame, whichever place the shuffling gives it
    short_index = batches[0]["sample_identifiers"].tolist().index(0)
    assert batches[0]["sequence_mask"][short_index].tolist() == [True, True, False]
    assert batches[0]["sequence_mask"][1 - short_index].tolist() == [True, True, True]
    assert batches[0]["images"][short_index, 2].sum().item() == 0
    assert batches[0]["images"][short_index, :2].amin().item() > 0

    # A batch larger than the kept sequences of the folder
    with pytest.raises(expected_exception=ValueError, match="holds 2 sequences, fewer than "
                                                            "'Distillation.unlabelled_batch_size' 3"):
        get_unlabelled_dataloader(image_folder=tmp_path / "unlabelled", model_configuration=model_configuration,
                                  batch_size=3, sequences=True)
