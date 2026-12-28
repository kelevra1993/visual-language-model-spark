"""
Samples without labels of the knowledge distillation ('Distillation.unlabelled_data_folder'). For the image tasks,
every image of a folder, searched with its subfolders, read and resized exactly like the images of the labelled
splits, with the window of the image in the network input, or cut into a random tile like the training images of a
semantic segmentation run trained on tiles ('Data.tiling'). For the sequence tasks, every folder holding images is one
sequence, its frames read in the order of their file names like the frames of the labelled sequences. The trainers of
the tasks holding the 'Distillation' section add a batch of them to every training batch
(BaseTrainer.add_unlabelled_images), the teacher run giving them their targets: the probabilities the classifiers
and the segmenter learn, the boxes and the probabilities of the proposals the detector learns. Built by
get_unlabelled_dataloader of data/loaders.py.
"""

import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset
from typing import Any, Dict, List, Optional

from vision_training.data.preprocessing import compute_image_window, preprocess_image, read_image
from vision_training.data.segmentation.segmentation_dataset import cut_image_tile, scale_tiled_image
from vision_training.data.sequence.sequence_dataset import (read_sequence_frames, warn_long_sequence,
                                                            warn_long_sequence_total)
from vision_training.data.serialized_records import SerializedRecords
from vision_training.utilities.os_utilities import get_image_paths, natural_sort_key


class UnlabelledImageDataset(Dataset):
    """
    Dataset of the images of a folder without any label file, read with OpenCV on the CPU workers. The folder is
    searched with its subfolders (get_image_paths), so that a split folder with its images in 'data/' or a folder of
    camera subfolders can be given as it is; a 'labels.json' or any other file than an image is left out. The relative
    paths of the images are packed into one read-only buffer (SerializedRecords), the million images of a large
    unlabelled folder being read by the loader workers without copying the Python objects of the main process. For a
    semantic segmentation run trained on tiles, every image is scaled and cut into one random tile at every read,
    like the images of the training split.
    """

    def __init__(self, image_folder: Path, image_size: int, keep_ratio: bool,
                 tiling_scale: Optional[float] = None) -> None:
        """
        Lists the images of the folder, in the sorted order of their paths.

        Args:
            image_folder (Path): The folder of the images, searched with its subfolders.
            image_size (int): The size of the square network input, 'Data.image_settings.size' of the student.
            keep_ratio (bool): Whether the images keep their aspect ratio, padded to the square input
                ('Data.image_settings.keep_ratio'), unused with tiles.
            tiling_scale (Optional[float]): The scale of the images before a random tile of the network size is cut
                out of each ('Data.tiling.scale' of a semantic segmentation run trained on tiles), or None to resize
                the whole images to the network input.

        Raises:
            FileNotFoundError: If the folder holds no image.
        """
        self.image_folder = Path(image_folder)
        self.image_size = image_size
        self.keep_ratio = keep_ratio
        self.tiling_scale = tiling_scale

        # Relative path of every image, its identifier being its position in the sorted list
        image_paths = get_image_paths(folder=self.image_folder, search_subfolders=True)
        self.samples = SerializedRecords(records=({"identifier": image_index,
                                                   "file_name": str(image_path.relative_to(self.image_folder))}
                                                  for image_index, image_path in enumerate(image_paths)),
                                         identifier_key="identifier")

    def __len__(self) -> int:
        """
        Gives the number of images of the folder.

        Returns:
            int: The number of images.
        """
        return len(self.samples)

    def __getitem__(self, sample_index: int) -> Dict[str, Any]:
        """
        Reads and preprocesses one image as the labelled splits are, with the window of the image in the network
        input, which the teacher detector clips its detections to. With tiles, the image is scaled and one random
        tile of the network size is cut out of it, its window being the part of the tile the image covers.

        Args:
            sample_index (int): The index of the image.

        Returns:
            Dict[str, Any]: The uint8 [3, image_size, image_size] BGR 'images', the float32 [4] 'image_windows'
                [left, top, right, bottom] in network input pixels, and the int64 'sample_identifiers'.
        """
        sample = self.samples[sample_index]
        image = read_image(image_path=self.image_folder / sample["file_name"])
        if self.tiling_scale is None:
            resized_image = preprocess_image(image=image, image_size=self.image_size, keep_ratio=self.keep_ratio)
            image_window = compute_image_window(image_height=image.shape[0], image_width=image.shape[1],
                                                image_size=self.image_size, keep_ratio=self.keep_ratio)
        else:
            # Random tile of the scaled image, an image smaller than a tile being padded on its bottom and right
            scaled_image, _ = scale_tiled_image(image=image, mask=None, tiling_scale=self.tiling_scale)
            resized_image, _ = cut_image_tile(image=scaled_image, mask=None, tile_size=self.image_size,
                                              tile_sampling="random", sample_identifier=sample["identifier"])
            image_window = np.array(object=[0.0, 0.0, min(self.image_size, scaled_image.shape[1]),
                                            min(self.image_size, scaled_image.shape[0])], dtype=np.float32)
        return {"images": torch.from_numpy(np.ascontiguousarray(a=resized_image)).permute(dims=(2, 0, 1)),
                "image_windows": torch.from_numpy(image_window),
                "sample_identifiers": torch.tensor(data=sample["identifier"], dtype=torch.int64)}


class UnlabelledSequenceDataset(Dataset):
    """
    Dataset of the sequences of a folder without any label file, for the distillation of the sequence tasks: every
    folder holding images, the given folder or any of its subfolders (get_image_paths), is one sequence, whose frames
    are its images in the order of their file names, the numbers of the names compared as numbers ('frame_2' before
    'frame_10'), so that the 'data' folder of a sequence split, with one folder of frames per sequence, can be given
    as it is. The sequences longer than 'maximum_sequence_length' frames are left out with a red warning, like those
    of the labelled splits. Every sequence is given whole, and the collate of the loader pads the sequences of a batch
    to its longest one (collate_padded_sequences).
    """

    def __init__(self, sequence_folder: Path, image_size: int, keep_ratio: bool, maximum_sequence_length: int) -> None:
        """
        Lists the sequences of the folder, in the order of their folder paths, and keeps those of at most
        'maximum_sequence_length' frames.

        Args:
            sequence_folder (Path): The folder of the sequences, searched with its subfolders.
            image_size (int): The size of the square network input, 'Data.image_settings.size' of the student.
            keep_ratio (bool): Whether the frames keep their aspect ratio, padded to the square input
                ('Data.image_settings.keep_ratio').
            maximum_sequence_length (int): The largest number of frames of a sequence,
                'Data.sequence_settings.maximum_sequence_length' of the student.

        Raises:
            FileNotFoundError: If the folder holds no image.
        """
        self.sequence_folder = Path(sequence_folder)
        self.image_size = image_size
        self.keep_ratio = keep_ratio

        # Frames of every folder holding images, relative to the given folder
        folder_frames: Dict[str, List[str]] = {}
        for image_path in get_image_paths(folder=self.sequence_folder, search_subfolders=True):
            relative_path = image_path.relative_to(self.sequence_folder)
            folder_frames.setdefault(str(relative_path.parent), []).append(str(relative_path))

        # One sequence per folder, its frames in the order of their file names, the long sequences left out
        sequences = []
        number_long_sequences = 0
        for folder_name in sorted(folder_frames, key=natural_sort_key):
            frames = sorted(folder_frames[folder_name], key=natural_sort_key)
            if len(frames) > maximum_sequence_length:
                warn_long_sequence(sample_kind="Sequence", sample_name=folder_name, split_name="Unlabelled Data",
                                   number_frames=len(frames), maximum_sequence_length=maximum_sequence_length)
                number_long_sequences += 1
                continue
            sequences.append({"identifier": len(sequences), "frames": frames})
        warn_long_sequence_total(sample_kind="Sequence", number_long_samples=number_long_sequences,
                                 split_name="Unlabelled Data", maximum_sequence_length=maximum_sequence_length)
        self.samples = SerializedRecords(records=sequences, identifier_key="identifier")

    def __len__(self) -> int:
        """
        Gives the number of kept sequences of the folder.

        Returns:
            int: The number of sequences.
        """
        return len(self.samples)

    def __getitem__(self, sample_index: int) -> Dict[str, Any]:
        """
        Reads and preprocesses the frames of one sequence as the labelled splits are.

        Args:
            sample_index (int): The index of the sequence.

        Returns:
            Dict[str, Any]: The uint8 [T, 3, image_size, image_size] BGR 'images' of the T frames of the sequence, the
                [T] boolean 'sequence_mask' (all True, the collate padding it) and the int64 'sample_identifiers'.
        """
        sample = self.samples[sample_index]
        frames, sequence_mask = read_sequence_frames(data_directory=str(self.sequence_folder),
                                                     frame_files=sample["frames"],
                                                     number_frames=len(sample["frames"]), image_size=self.image_size,
                                                     keep_ratio=self.keep_ratio)
        return {"images": frames, "sequence_mask": sequence_mask,
                "sample_identifiers": torch.tensor(data=sample["identifier"], dtype=torch.int64)}
