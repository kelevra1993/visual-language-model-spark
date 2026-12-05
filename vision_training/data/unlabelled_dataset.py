"""
Images without labels of the knowledge distillation ('Distillation.unlabelled_data_folder'): every image of a folder,
searched with its subfolders, read and resized exactly like the images of the labelled splits, with the window of the
image in the network input. The trainers of the classification and object detection tasks add a batch of them to every
training batch (BaseTrainer.add_unlabelled_images), the teacher run giving them their targets: the probabilities the
classifier learns, the boxes and the probabilities of the proposals the detector learns. Built by
get_unlabelled_dataloader of data/loaders.py.
"""

import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset
from typing import Any, Dict

from vision_training.data.preprocessing import compute_image_window, preprocess_image, read_image
from vision_training.data.serialized_records import SerializedRecords
from vision_training.utilities.os_utilities import get_image_paths


class UnlabelledImageDataset(Dataset):
    """
    Dataset of the images of a folder without any label file, read with OpenCV on the CPU workers. The folder is
    searched with its subfolders (get_image_paths), so that a split folder with its images in 'data/' or a folder of
    camera subfolders can be given as it is; a 'labels.json' or any other file than an image is left out. The relative
    paths of the images are packed into one read-only buffer (SerializedRecords), the million images of a large
    unlabelled folder being read by the loader workers without copying the Python objects of the main process.
    """

    def __init__(self, image_folder: Path, image_size: int, keep_ratio: bool) -> None:
        """
        Lists the images of the folder, in the sorted order of their paths.

        Args:
            image_folder (Path): The folder of the images, searched with its subfolders.
            image_size (int): The size of the square network input, 'Data.image_settings.size' of the student.
            keep_ratio (bool): Whether the images keep their aspect ratio, padded to the square input
                ('Data.image_settings.keep_ratio').

        Raises:
            FileNotFoundError: If the folder holds no image.
        """
        self.image_folder = Path(image_folder)
        self.image_size = image_size
        self.keep_ratio = keep_ratio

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
        input, which the teacher detector clips its detections to.

        Args:
            sample_index (int): The index of the image.

        Returns:
            Dict[str, Any]: The uint8 [3, image_size, image_size] BGR 'images', the float32 [4] 'image_windows'
                [left, top, right, bottom] in network input pixels, and the int64 'sample_identifiers'.
        """
        sample = self.samples[sample_index]
        image = read_image(image_path=self.image_folder / sample["file_name"])
        resized_image = preprocess_image(image=image, image_size=self.image_size, keep_ratio=self.keep_ratio)
        image_window = compute_image_window(image_height=image.shape[0], image_width=image.shape[1],
                                            image_size=self.image_size, keep_ratio=self.keep_ratio)
        return {"images": torch.from_numpy(np.ascontiguousarray(a=resized_image)).permute(dims=(2, 0, 1)),
                "image_windows": torch.from_numpy(image_window),
                "sample_identifiers": torch.tensor(data=sample["identifier"], dtype=torch.int64)}
