"""
ClassificationDataset, the Native (OpenCV, CPU) dataset of the classification task, reading the images and the
multi-class or multi-label categories of a split from its 'labels.json' manifest, with the label dictionary of the
configuration. It also reads the splits of the self-supervised task, which keeps the images without mapped category,
their labels only serving its k-nearest neighbour evaluation, whose reference images are a subset of the training
split (select_samples). The kept samples are packed into SerializedRecords (data/serialized_records.py), which the
forked loader workers read without copying the Python objects of the main process. Instantiated by
get_classification_dataloaders of data/loaders.py.
"""

import copy
import os
import random
import numpy as np
import torch

from torch.utils.data import Dataset
from pathlib import PurePosixPath
from typing import Any, Dict, List, Tuple

from vision_training.core.contracts import IGNORED_LABEL_INDEX
from vision_training.data.label_mapping import get_class_names
from vision_training.data.manifest_cache import read_manifest
from vision_training.data.preprocessing import compute_image_window, preprocess_image, read_image
from vision_training.data.serialized_records import SerializedRecords


class ClassificationDataset(Dataset):
    """
    Dataset of the classification task, read with OpenCV on the CPU (Native loader).

    A split is a folder holding its images in 'data/' and a 'labels.json' manifest listing the 'categories' and the
    'samples', each sample giving its 'file_name' and its 'category_id' (multi-class) or 'category_ids' (multi-label),
    and optionally its 'groups', a dictionary of named attributes (e.g. {"camera": "c042"}) kept in its sample record
    for the grouped batches of the self-supervised task.
    The images are resized and padded exactly like the detection loaders, and the raw categories are converted to the
    class indices of the label dictionary; samples whose category is not mapped are left out, unless the unlabelled
    samples are kept (self-supervised task), the label of a multi-class sample without a single mapped category (none,
    or several in the 'category_ids' of a multi-label manifest) being then IGNORED_LABEL_INDEX. A multi-label sample
    keeps each class of its mapped categories once (merged categories giving one class), its unmapped categories being
    ignored, and is left out when none of its categories is mapped, while a sample listing no category at all is kept
    as a negative of every class. The number of the samples without mapped category, left out or kept, is reported by
    get_classification_dataloaders with the other splits.
    """

    def __init__(self, data_directory: str, labels_file: str, image_size: int, keep_ratio: bool,
                 label_dictionary: Dict[Any, int], output_mode: str, shuffle: bool = True,
                 keep_unlabelled_samples: bool = False) -> None:
        """
        Reads the manifest of the split and keeps the samples of the mapped categories, or every sample when the
        unlabelled samples are kept.

        Args:
            data_directory (str): The folder holding the image files.
            labels_file (str): The 'labels.json' manifest of the split.
            image_size (int): The size of the square network input.
            keep_ratio (bool): Whether to keep the aspect ratio of the images, padding them.
            label_dictionary (Dict[Any, int]): The class index of every raw category identifier.
            output_mode (str): "multi_class" (one category per sample) or "multi_label" (any number of categories).
            shuffle (bool): Whether to shuffle the samples once at creation. Defaults to True.
            keep_unlabelled_samples (bool): Whether to keep the samples without a single mapped category (no category,
                a category missing from the label dictionary, or several mapped categories in the 'category_ids' of a
                multi-label manifest) without class, for the self-supervised task that trains on every image and
                evaluates on single classes. Defaults to False.
        """
        self.data_directory = data_directory
        self.image_size = image_size
        self.keep_ratio = keep_ratio
        self.output_mode = output_mode
        self.number_classes = len(set(label_dictionary.values()))

        # The manifest of the split, parsed once per launch and shared with its other readers, never modified
        manifest = read_manifest(labels_path=labels_file)

        # Keep the samples of the mapped categories with their class indices, and the others without class when the
        # unlabelled samples are kept, which also reads the categories of a multi-label manifest, counting the samples
        # without a single mapped category for the report of the loaders
        samples = []
        self.number_unlabelled_samples = 0
        for sample in manifest["samples"]:
            if output_mode == "multi_label" or (keep_unlabelled_samples and "category_ids" in sample):
                raw_categories = sample["category_ids"]
            elif "category_id" in sample or not keep_unlabelled_samples:
                raw_categories = [sample["category_id"]]
            else:
                raw_categories = []
            class_indices = [label_dictionary[category] for category in raw_categories if category in label_dictionary]
            if output_mode == "multi_class" and len(class_indices) != 1:
                self.number_unlabelled_samples += 1
                if not keep_unlabelled_samples:
                    continue
                class_indices = []

            # A multi-label sample keeps each of its classes once, merged categories giving the same class, and is left
            # out when none of its categories is mapped, instead of becoming a negative of every class, a sample listing
            # no category at all staying a negative of every class
            if output_mode == "multi_label":
                class_indices = sorted(set(class_indices))
                if raw_categories and not class_indices:
                    self.number_unlabelled_samples += 1
                    if not keep_unlabelled_samples:
                        continue

            # Optional named attributes of the sample (camera, scene, device...), which the grouped batches of the
            # self-supervised task read, empty for a sample without them
            groups = sample["groups"] if "groups" in sample else {}
            if not isinstance(groups, dict):
                raise ValueError(f"The 'groups' of the sample {sample['id']} of {labels_file} must be a dictionary of "
                                 f"named attributes, got {groups!r}.")
            samples.append({"identifier": sample["id"], "file_name": sample["file_name"],
                            "class_indices": class_indices, "groups": groups})

        if shuffle:
            random.shuffle(x=samples)

        # The kept samples packed in their order into one read-only buffer, which the loader workers read without
        # copying Python objects of the main process, every sample found by its identifier to name the evaluated
        # samples in the evaluation outputs
        self.samples = SerializedRecords(records=samples, identifier_key="identifier")

        # Name of every class, taken from the categories of the manifest, which are kept for the trainers naming the
        # classes from the categories of every split
        self.categories = manifest["categories"]
        self.class_names = get_class_names(categories=self.categories, label_dictionary=label_dictionary)

    def __len__(self) -> int:
        """
        Gives the number of kept samples.

        Returns:
            int: The number of samples.
        """
        return len(self.samples)

    def __getitem__(self, sample_index: int) -> Dict[str, Any]:
        """
        Reads and preprocesses one image, with its target.

        Args:
            sample_index (int): The index of the sample.

        Returns:
            Dict[str, Any]: The uint8 [3, image_size, image_size] BGR image, its label (an int64 class index,
                IGNORED_LABEL_INDEX for a kept sample without mapped category, or a float32 multi-hot vector of the
                classes in multi-label mode), its sample identifier and the float32 [4] window [left, top, right,
                bottom] of the image in the network input (compute_image_window), inside which the self-supervised
                views crop.
        """
        sample = self.samples[sample_index]
        image = read_image(image_path=os.path.join(self.data_directory, sample["file_name"]))
        resized_image = preprocess_image(image=image, image_size=self.image_size, keep_ratio=self.keep_ratio)
        image_window = compute_image_window(image_height=image.shape[0], image_width=image.shape[1],
                                            image_size=self.image_size, keep_ratio=self.keep_ratio)
        image_tensor = torch.from_numpy(np.ascontiguousarray(a=resized_image)).permute(dims=(2, 0, 1))

        # One class index per sample (the ignored label without class), or a multi-hot vector of its classes
        if self.output_mode == "multi_label":
            label = torch.zeros(size=(self.number_classes,), dtype=torch.float32)
            label[sample["class_indices"]] = 1.0
        else:
            class_index = sample["class_indices"][0] if sample["class_indices"] else IGNORED_LABEL_INDEX
            label = torch.tensor(data=class_index, dtype=torch.int64)

        return {"images": image_tensor, "labels": label, "sample_identifiers": sample["identifier"],
                "image_windows": torch.from_numpy(image_window)}

    def select_samples(self, samples: List[Dict[str, Any]]) -> "ClassificationDataset":
        """
        Gives a dataset of some samples of this one, with its image settings, labels and categories, for the reference
        images of the k-nearest neighbour evaluation of the self-supervised task, chosen among the training images and
        encoded at every evaluation. Only the selected sample records are held, packed like those of the split, so
        that a loader worker receiving the dataset does not receive the records of the whole training split.

        Args:
            samples (List[Dict[str, Any]]): The sample records kept, taken from 'samples', in the order the new
                dataset reads them.

        Returns:
            ClassificationDataset: The dataset of the selected samples, read in that order.
        """
        selected_dataset = copy.copy(self)
        selected_dataset.samples = SerializedRecords(records=samples, identifier_key="identifier")
        return selected_dataset

    def describe_sample(self, sample_identifier: int) -> Dict[str, str]:
        """
        Names an evaluated sample in the predictions file written at every evaluation, from its identifier in the
        batches.

        Args:
            sample_identifier (int): The identifier of the sample, as given in the 'sample_identifiers' of a batch.

        Returns:
            Dict[str, str]: The 'sample' column, the file name of the image relative to the 'data' folder.
        """
        return {"sample": self.samples.find_record(identifier=sample_identifier)["file_name"]}

    def get_sample_name(self, sample_identifier: int) -> str:
        """
        Gives the short name of an evaluated sample used in the file names of the error images of the evaluation: its
        file name without extension, its folders joined with underscores.

        Args:
            sample_identifier (int): The identifier of the sample, as given in the 'sample_identifiers' of a batch.

        Returns:
            str: The name of the sample, e.g. 'circle_image_000012' for 'circle/image_000012.png'.
        """
        file_name = self.samples.find_record(identifier=sample_identifier)["file_name"]
        return str(PurePosixPath(file_name).with_suffix("")).replace("/", "_")

    def list_first_samples(self, number_samples: int) -> List[Tuple[int, int]]:
        """
        Lists the samples of the smallest identifiers, the input samples of the split written at the start of
        every training launch (trainers/input_samples.py), the same at every launch whatever the shuffled order.

        Args:
            number_samples (int): The number of samples listed, all of them when the split holds fewer.

        Returns:
            List[Tuple[int, int]]: The index in the dataset and the identifier of every listed sample.
        """
        return self.samples.list_first_records(number_records=number_samples)

    def get_sample_class_indices(self) -> Dict[int, List[int]]:
        """
        Lists the classes of every sample, from which the classification and self-supervised trainers spread the
        fixed test samples drawn at every evaluation over the classes, the samples without class forming their own
        group.

        Returns:
            Dict[int, List[int]]: The class indices of every sample keyed by its identifier, one per sample in
                multi-class mode (none for a kept sample without mapped category), any number in multi-label mode.
        """
        return {sample["identifier"]: list(sample["class_indices"]) for sample in self.samples}

    def get_class_counts(self) -> List[int]:
        """
        Counts the samples of every class, used to weight the classes of the loss inversely to their frequency.

        Returns:
            List[int]: The number of samples of every class index.
        """
        class_counts = [0] * self.number_classes
        for sample in self.samples:
            for class_index in sample["class_indices"]:
                class_counts[class_index] += 1
        return class_counts
