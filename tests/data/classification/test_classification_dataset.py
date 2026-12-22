"""
Tests of the classification data of vision_training/data/classification: ClassificationDataset loading multi-class and
multi-label manifests, keeping the unlabelled samples for the self-supervised task, whose loaders keep full training
and validation batches, as the training loader of a classifier needing batch statistics does, the "groups" of the
samples of a manifest left unread, the validation loader left out of a training without validation, the console report
of the samples without mapped category of the three splits, and the label mapping without background class.
"""

import json
import random
import cv2
import numpy as np
import pytest
import torch

from pathlib import Path
from typing import Any, Dict, List

from vision_training.core.contracts import IGNORED_LABEL_INDEX, SAMPLE_IDENTIFIERS_KEY
from vision_training.data.classification.classification_dataset import ClassificationDataset
from vision_training.data.label_mapping import build_label_dictionary
from vision_training.data.loaders import get_classification_dataloaders
from vision_training.data.preprocessing import compute_image_window
from vision_training.utilities.os_utilities import INVISIBLE_SEQUENCE_PATTERN


def write_split(split_folder: Path, categories: List[Dict[str, Any]], samples: List[Dict[str, Any]]) -> None:
    """
    Writes a classification split in the layout read by the classification loader: one 32 pixel image per sample in
    'data/' and the 'labels.json' manifest listing the categories and the samples.

    Args:
        split_folder (Path): The folder of the split.
        categories (List[Dict[str, Any]]): The 'id' and 'name' of every category of the manifest.
        samples (List[Dict[str, Any]]): The samples of the manifest, with their 'id', 'file_name' and categories.
    """
    (split_folder / "data").mkdir(parents=True)
    for sample in samples:
        cv2.imwrite(filename=str(split_folder / "data" / sample["file_name"]),
                    img=np.full(shape=(32, 48, 3), fill_value=sample["id"], dtype=np.uint8))
    (split_folder / "labels.json").write_text(data=json.dumps(obj={"categories": categories, "samples": samples}))


def test_multi_class_manifest_loading(tmp_path: Path) -> None:
    """
    Verifies that the dataset reads a multi-class manifest: the images are resized to the network input with their
    window in it, the raw categories become class indices, the samples of unmapped categories are left out and counted
    for the report of the loaders, the class names come from the categories (joined when the label dictionary merges
    two categories), the class counts and the class of every sample match, and a sample is named by its file name
    from its identifier.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    categories = [{"id": 1, "name": "circle"}, {"id": 2, "name": "square"}, {"id": 3, "name": "box"},
                  {"id": 4, "name": "star"}]
    samples = [{"id": 1, "file_name": "a.png", "category_id": 1}, {"id": 2, "file_name": "b.png", "category_id": 2},
               {"id": 3, "file_name": "c.png", "category_id": 3}, {"id": 4, "file_name": "d.png", "category_id": 4}]
    write_split(split_folder=tmp_path, categories=categories, samples=samples)

    # Squares and boxes are merged into class 1, stars are not mapped
    dataset = ClassificationDataset(data_directory=str(tmp_path / "data"), labels_file=str(tmp_path / "labels.json"),
                                    image_size=64, keep_ratio=True, label_dictionary={1: 0, 2: 1, 3: 1},
                                    output_mode="multi_class", shuffle=False)
    assert len(dataset) == 3 and dataset.number_unlabelled_samples == 1
    assert dataset.class_names == {0: "circle", 1: "square+box"}
    assert dataset.get_class_counts() == [1, 2]
    assert dataset.get_sample_class_indices() == {1: [0], 2: [1], 3: [1]}

    sample = dataset[1]
    assert sample["images"].shape == (3, 64, 64) and sample["images"].dtype == torch.uint8
    assert sample["labels"].dtype == torch.int64 and int(sample["labels"]) == 1
    assert sample["sample_identifiers"] == 2
    assert dataset.describe_sample(sample_identifier=sample["sample_identifiers"]) == {"sample": "b.png"}

    # The window of the 48 x 32 image in the letterboxed input, inside which the self-supervised views crop
    assert sample["image_windows"].dtype == torch.float32
    assert sample["image_windows"].tolist() == compute_image_window(image_height=32, image_width=48, image_size=64,
                                                                    keep_ratio=True).tolist()
    assert sample["image_windows"].tolist()[1] > 0


def test_multi_label_manifest_loading(tmp_path: Path) -> None:
    """
    Verifies that the dataset reads a multi-label manifest: every sample gets the multi-hot vector of its mapped
    categories, its unmapped ones being ignored, two categories merged into one class giving that class once, in the
    class counts too, a sample whose categories are all unmapped being left out and counted for the report of the
    loaders, and a sample listing no category being kept as a negative of every class.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    categories = [{"id": 1, "name": "red"}, {"id": 2, "name": "round"}, {"id": 3, "name": "large"},
                  {"id": 4, "name": "circular"}]
    samples = [{"id": 1, "file_name": "a.png", "category_ids": [1, 2]},
               {"id": 2, "file_name": "b.png", "category_ids": [3]},
               {"id": 3, "file_name": "c.png", "category_ids": [2, 4, 3]},
               {"id": 4, "file_name": "d.png", "category_ids": []}]
    write_split(split_folder=tmp_path, categories=categories, samples=samples)

    # Round and circular are merged into class 1, large is not mapped
    dataset = ClassificationDataset(data_directory=str(tmp_path / "data"), labels_file=str(tmp_path / "labels.json"),
                                    image_size=32, keep_ratio=False, label_dictionary={1: 0, 2: 1, 4: 1},
                                    output_mode="multi_label", shuffle=False)
    assert len(dataset) == 3 and dataset.number_unlabelled_samples == 1
    assert dataset[0]["labels"].tolist() == [1.0, 1.0] and dataset[0]["labels"].dtype == torch.float32
    assert dataset[1]["labels"].tolist() == [0.0, 1.0]
    assert dataset[2]["labels"].tolist() == [0.0, 0.0]
    assert dataset.get_class_counts() == [1, 2]
    assert dataset.get_sample_class_indices() == {1: [0, 1], 3: [1], 4: []}


def test_unlabelled_samples_are_kept_for_the_self_supervised_task(tmp_path: Path) -> None:
    """
    Verifies that the self-supervised task, which trains on every image, keeps the samples without category, those of
    unmapped categories and the multi-label samples of several mapped categories with the ignored label and no class,
    counted for the report of the loaders, while the samples of a single mapped category, given by 'category_id' or by
    the 'category_ids' of a multi-label manifest, keep their class for the k-nearest neighbour evaluation.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    categories = [{"id": 1, "name": "circle"}, {"id": 4, "name": "star"}, {"id": 5, "name": "triangle"}]
    samples = [{"id": 1, "file_name": "a.png", "category_id": 1}, {"id": 2, "file_name": "b.png", "category_id": 4},
               {"id": 3, "file_name": "c.png"}, {"id": 4, "file_name": "d.png", "category_ids": [5, 4]},
               {"id": 5, "file_name": "e.png", "category_ids": [1, 5]}]
    write_split(split_folder=tmp_path, categories=categories, samples=samples)

    dataset = ClassificationDataset(data_directory=str(tmp_path / "data"), labels_file=str(tmp_path / "labels.json"),
                                    image_size=32, keep_ratio=True, label_dictionary={1: 0, 5: 1},
                                    output_mode="multi_class", shuffle=False, keep_unlabelled_samples=True)
    assert len(dataset) == 5 and dataset.number_unlabelled_samples == 3
    assert dataset.get_sample_class_indices() == {1: [0], 2: [], 3: [], 4: [1], 5: []}
    assert [int(dataset[sample_index]["labels"]) for sample_index in range(5)] == [
        0, IGNORED_LABEL_INDEX, IGNORED_LABEL_INDEX, 1, IGNORED_LABEL_INDEX]
    assert dataset.categories == categories


def test_self_supervised_loaders_keep_full_batches(tmp_path: Path) -> None:
    """
    Verifies the loaders of the self-supervised task: every image is kept, the training and validation loaders leave
    out their last incomplete batch (the losses comparing the views of a batch with each other, a lone image would give
    a loss without gradient) while the test loader encodes every image, and a training or validation split smaller
    than a batch stops the launch instead of looping forever without batch.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    categories = [{"id": 1, "name": "circle"}]
    split_sizes = {"train": 5, "validation": 3, "test": 3}
    for split_name, number_samples in split_sizes.items():
        write_split(split_folder=tmp_path / split_name, categories=categories,
                    samples=[{"id": sample_identifier, "file_name": f"{sample_identifier}.png"}
                             for sample_identifier in range(1, number_samples + 1)])
    experiment_configuration = {f"{split_name}_data_folder": str(tmp_path / split_name) for split_name in split_sizes}
    model_configuration = {"Data": {"image_settings": {"size": 32, "keep_ratio": True}, "label_dictionary": {1: 0}}}

    # Batches of 2 images: 2 full training batches, 1 full validation batch, and the 3 test images in 2 batches
    training_loader, validation_loader, test_loader = get_classification_dataloaders(
        experiment_configuration=experiment_configuration, model_configuration=model_configuration, batch_size=2,
        self_supervised=True)
    assert [len(loader.dataset) for loader in [training_loader, validation_loader, test_loader]] == [5, 3, 3]
    assert [loader.drop_last for loader in [training_loader, validation_loader, test_loader]] == [True, True, False]
    assert [batch["images"].shape[0] for batch in training_loader] == [2, 2]
    assert [batch["images"].shape[0] for batch in test_loader] == [2, 1]

    # Batches of 4 images, more than the validation split holds
    with pytest.raises(expected_exception=ValueError, match="'validation_data_folder' split holds 3 images, fewer "
                                                            "than the batch size 4"):
        get_classification_dataloaders(experiment_configuration=experiment_configuration,
                                       model_configuration=model_configuration, batch_size=4, self_supervised=True)


def test_groups_of_the_samples_are_left_unread(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the splits written for the grouped batches, removed from the self-supervised task, still load: the
    "groups" of their samples, a dictionary of attributes or anything else, are left unread, the records of the samples
    holding their identifier, file name and classes only, and the self-supervised loaders draw their batches at random,
    the batches of a seed being those of the same splits written without groups, with no console block about them.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    # The same splits written twice: with the groups of two cameras, the last sample holding groups that are not a
    # dictionary, and without groups
    categories = [{"id": 1, "name": "circle"}]
    split_sizes = {"train": 8, "validation": 4, "test": 4}
    for dataset_name, with_groups in [("grouped", True), ("plain", False)]:
        for split_name, number_samples in split_sizes.items():
            samples = [{"id": sample_identifier, "file_name": f"{sample_identifier}.png", "category_id": 1}
                       for sample_identifier in range(1, number_samples + 1)]
            if with_groups:
                for sample in samples:
                    sample["groups"] = {"camera": f"c{sample['id'] % 2}", "site": "s0"}
                samples[-1]["groups"] = "c0"
            write_split(split_folder=tmp_path / dataset_name / split_name, categories=categories, samples=samples)

    # Records of the samples without their groups
    dataset = ClassificationDataset(data_directory=str(tmp_path / "grouped" / "train" / "data"),
                                    labels_file=str(tmp_path / "grouped" / "train" / "labels.json"), image_size=32,
                                    keep_ratio=True, label_dictionary={1: 0}, output_mode="multi_class", shuffle=False,
                                    keep_unlabelled_samples=True)
    assert list(dataset.samples) == [
        {"identifier": sample_identifier, "file_name": f"{sample_identifier}.png", "class_indices": [0]}
        for sample_identifier in range(1, 9)]

    # Batches of the three loaders for one seed, with and without the groups in the manifests
    model_configuration = {"Data": {"image_settings": {"size": 32, "keep_ratio": True}, "label_dictionary": {1: 0}}}
    batch_identifiers = {}
    for dataset_name in ["grouped", "plain"]:
        random.seed(a=7)
        torch.manual_seed(seed=7)
        loaders = get_classification_dataloaders(
            experiment_configuration={f"{split_name}_data_folder": str(tmp_path / dataset_name / split_name)
                                      for split_name in split_sizes},
            model_configuration=model_configuration, batch_size=4, self_supervised=True)
        assert [loader.batch_size for loader in loaders] == [4, 4, 4]
        batch_identifiers[dataset_name] = [[batch[SAMPLE_IDENTIFIERS_KEY].tolist() for batch in loader]
                                           for loader in loaders]
    assert batch_identifiers["grouped"] == batch_identifiers["plain"]
    assert sorted(sum(batch_identifiers["grouped"][0], [])) == list(range(1, 9))
    assert "Grouped Batches" not in capsys.readouterr().out


def test_validation_loader_is_left_out_without_validation(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the loaders of a training without validation (build_validation_loader False, given by
    BaseTrainer.builds_validation_loader): None is given in place of the validation loader, whose split is neither
    checked nor reported, while the training and test loaders are the ones built with validation. A validation split
    too small for the full self-supervised batches, refused when its loader is built, no longer stops the launch.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed report of the unmapped samples.
    """
    # Splits of 5, 3 and 3 images, of which 1 training and 1 validation image are of the unmapped category 2
    categories = [{"id": 1, "name": "circle"}, {"id": 2, "name": "square"}]
    split_sizes = {"train": 5, "validation": 3, "test": 3}
    for split_name, number_samples in split_sizes.items():
        write_split(split_folder=tmp_path / split_name, categories=categories,
                    samples=[{"id": sample_identifier, "file_name": f"{sample_identifier}.png",
                              "category_id": 2 if sample_identifier == 1 and split_name != "test" else 1}
                             for sample_identifier in range(1, number_samples + 1)])
    experiment_configuration = {f"{split_name}_data_folder": str(tmp_path / split_name) for split_name in split_sizes}
    model_configuration = {"Data": {"image_settings": {"size": 32, "keep_ratio": True}, "label_dictionary": {1: 0}}}

    # Batches of 4 images, more than the 3 validation images, with and without the validation loader
    with pytest.raises(expected_exception=ValueError, match="'validation_data_folder' split holds 3 images"):
        get_classification_dataloaders(experiment_configuration=experiment_configuration,
                                       model_configuration=model_configuration, batch_size=4, self_supervised=True)
    capsys.readouterr()
    training_loader, validation_loader, test_loader = get_classification_dataloaders(
        experiment_configuration=experiment_configuration, model_configuration=model_configuration, batch_size=4,
        self_supervised=True, build_validation_loader=False)
    assert validation_loader is None
    assert [len(loader.dataset) for loader in [training_loader, test_loader]] == [5, 3]
    assert [batch["images"].shape[0] for batch in training_loader] == [4]

    # The unmapped samples are reported for the built splits only
    printed_output = INVISIBLE_SEQUENCE_PATTERN.sub(repl="", string=capsys.readouterr().out)
    assert printed_output == ("Samples Without A Single Mapped Category, Kept Without Class :\n"
                              "  - Train : 1 samples (labels.json)\n")


def test_loaders_report_the_samples_without_mapped_category(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the console report of the classification loaders: once the three splits are built, the samples without a
    single mapped category are counted in one block, one line per split holding some, titled as left out for the
    classifier and as kept without class for the self-supervised task, a split without them having no line.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed report.
    """
    # Splits of 4 images, of which 2 training images and 1 validation image are of the unmapped category 2
    categories = [{"id": 1, "name": "circle"}, {"id": 2, "name": "square"}]
    for split_name, number_unmapped_samples in [("train", 2), ("validation", 1), ("test", 0)]:
        write_split(split_folder=tmp_path / split_name, categories=categories,
                    samples=[{"id": sample_identifier, "file_name": f"{sample_identifier}.png",
                              "category_id": 2 if sample_identifier <= number_unmapped_samples else 1}
                             for sample_identifier in range(1, 5)])
    experiment_configuration = {f"{split_name}_data_folder": str(tmp_path / split_name)
                                for split_name in ["train", "validation", "test"]}
    model_configuration = {"Data": {"image_settings": {"size": 32, "keep_ratio": True}, "label_dictionary": {1: 0}},
                           "ClassificationHead": {"output_mode": "multi_class"}}

    # The classifier leaves the samples out, the self-supervised task keeps them, both reporting them in one block
    titles = {False: "Samples Of Unmapped Categories, Left Out",
              True: "Samples Without A Single Mapped Category, Kept Without Class"}
    for self_supervised, expected_sizes in [(False, [2, 3, 4]), (True, [4, 4, 4])]:
        loaders = get_classification_dataloaders(experiment_configuration=experiment_configuration,
                                                 model_configuration=model_configuration, batch_size=2,
                                                 self_supervised=self_supervised)
        assert [len(loader.dataset) for loader in loaders] == expected_sizes
        printed_output = INVISIBLE_SEQUENCE_PATTERN.sub(repl="", string=capsys.readouterr().out)
        assert printed_output == (f"{titles[self_supervised]} :\n  - Train : 2 samples (labels.json)\n"
                                  f"  - Validation : 1 samples (labels.json)\n")


def test_classifier_needing_batch_statistics_drops_its_last_training_batch(tmp_path: Path) -> None:
    """
    Verifies the loaders of a classifier whose training needs batch statistics (a batch normalized head or the view
    losses, drop_last_training_batch): the training loader leaves out its last incomplete batch, which a single image
    would fill and break, while the validation and test loaders keep every image, and the training loader of the other
    classifiers keeps it too.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    categories = [{"id": 1, "name": "circle"}]
    split_sizes = {"train": 5, "validation": 3, "test": 3}
    for split_name, number_samples in split_sizes.items():
        write_split(split_folder=tmp_path / split_name, categories=categories,
                    samples=[{"id": sample_identifier, "file_name": f"{sample_identifier}.png", "category_id": 1}
                             for sample_identifier in range(1, number_samples + 1)])
    experiment_configuration = {f"{split_name}_data_folder": str(tmp_path / split_name) for split_name in split_sizes}
    model_configuration = {"Data": {"image_settings": {"size": 32, "keep_ratio": True}, "label_dictionary": {1: 0}},
                           "ClassificationHead": {"output_mode": "multi_class"}}

    # Batches of 2 images: the fifth training image is left out only for the training needing batch statistics
    for drop_last_training_batch, expected_training_batches in [(True, [2, 2]), (False, [2, 2, 1])]:
        training_loader, validation_loader, test_loader = get_classification_dataloaders(
            experiment_configuration=experiment_configuration, model_configuration=model_configuration, batch_size=2,
            drop_last_training_batch=drop_last_training_batch)
        assert [loader.drop_last for loader in [training_loader, validation_loader, test_loader]] == [
            drop_last_training_batch, False, False]
        assert [batch["images"].shape[0] for batch in training_loader] == expected_training_batches
        assert [batch["images"].shape[0] for batch in validation_loader] == [2, 1]


def test_label_mapping_without_background_class(tmp_path: Path) -> None:
    """
    Verifies that the label dictionary of the classification task keeps the class indices of the mapping file without
    adding the background class of the object detector, which names its class 0 'background' even when the mapping
    file maps a category to 0 to leave it out, and that the binary mode, which only makes sense next to a background
    class, gives no dictionary for it.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    mapping_path = tmp_path / "label_mapping.json"
    mapping_path.write_text(data=json.dumps(obj={"1": 0, "2": 1}))
    label_mapping_configuration = {"mode": "multi_class", "mapping_file_path": str(mapping_path)}

    assert build_label_dictionary(label_mapping_configuration=label_mapping_configuration,
                                  task="classification") == {1: 0, 2: 1}
    assert build_label_dictionary(label_mapping_configuration=label_mapping_configuration,
                                  task="object_detection") == {1: 0, 2: 1, "background": 0}
    assert build_label_dictionary(label_mapping_configuration={"mode": "binary", "mapping_file_path": None},
                                  task="classification") is None
