"""
Smoke tests of SelfSupervisedTrainer of vision_training/trainers/self_supervised_trainer.py on a synthetic dataset: a
Barlow Twins training saves, evaluates and resumes, with the tracked metrics of the method, the k-nearest neighbour
report of the labelled test images, its per-class metrics file and the sample images of two views checked, a dataset
mixing labelled and unlabelled images is trained on every image and evaluated on the labelled ones, the classes of
the evaluation are named after the categories of the three manifests (the validation one read without its loader in
a training without validation), the labelled test images are classified by the reference training images and not by
each other, the evaluation encodes its images and the views of its sample images without the projection head, the
k-NN metrics above MAXIMUM_DENSE_CONFUSION_CLASSES classes come from the sparse confusion matrix and
equal those of the dense one, the reference images are the same for every trainer of a run and bounded per class, the
k-NN rates of the report and the positive pair accuracy of the SimCLR console summary are written as percentages, and
the input viewer of the grouped batches finds the groups of every image of a batch by its identifier. A DINO training
on a small hybrid backbone saves, evaluates its trained and averaged weights and resumes with its teacher, and its
step follows its schedules: the weights of its losses, the teacher temperature, the clipped gradients, the prototype
layers left unchanged during the first iterations, and its global and local views in the input viewer. Its Gram
anchoring measures the Gram loss against the teacher before its start, builds the Gram teacher at its start (after
a skipped iteration too), refreshes it, saves it and restores it when the run resumes, stops a run resumed without
the Gram teacher it needs, and gives the Gram teacher enlarged views when asked to.
"""

import copy
import csv
import json
import pytest
import re
import torch
import yaml

from collections import Counter
from functools import partial
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch import nn
from types import MethodType, SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

from vision_training.configuration_processing.configuration_loader import load_experiment_configuration
from vision_training.core.contracts import IGNORED_LABEL_INDEX, SAMPLE_IDENTIFIERS_KEY
from vision_training.data.classification.classification_dataset import ClassificationDataset
from vision_training.data.grouped_batch_sampler import build_grouped_batch_sampler
from vision_training.data.synthetic.create_synthetic_dataset import SHAPE_CATEGORIES, create_synthetic_dataset
from vision_training.evaluation.classification.classification_metrics import compute_confusion_matrix
from vision_training.evaluation.report_formatting import build_report_renderables, render_report_text
from vision_training.models.self_supervised.self_supervised_model import SelfSupervisedModel
from vision_training.tracking.tensorboard_tags import build_training_tag
from vision_training.trainers import self_supervised_trainer
from vision_training.trainers.base_trainer import TrainingStopError
from vision_training.trainers.checkpointing import GRAM_TEACHER_STATE_KEY
from vision_training.trainers.dino_schedules import (GRADIENT_CLIPPING_NORM, TEACHER_TEMPERATURE_RANGE,
                                                     compute_dino_loss_weights, compute_ramped_weight)
from vision_training.trainers.self_supervised_trainer import (GRAM_LOSS_DISPLAY_NAME, METHOD_PERCENT_TRACKED_METRICS,
                                                              METHOD_TRACKED_METRICS, SelfSupervisedTrainer)
from vision_training.utilities.visualization import CAPTION_BAR_HEIGHT
from tests.data.classification.test_classification_dataset import write_split
from tests.fixtures.configuration_fixtures import (get_gram_anchoring_settings,
                                                   get_self_supervised_model_configuration)
from tests.fixtures.evaluation_checks import check_sample_images, read_results_blocks

SYNTHETIC_CONFIGURATION_PATH = (Path(__file__).parents[2] / "vision_training" / "configurations" / "self_supervised" /
                                "configuration_synthetic_shapes.yaml")

# Image size of the smoke test, small enough for a few quick iterations
SMOKE_IMAGE_SIZE = 64

# Metrics of the evaluation of a test split with labels, in the order of the report, the k-NN rates first
LABELLED_EVALUATION_METRICS = ["k-NN Accuracy", "k-NN Balanced Accuracy", "k-NN Macro F1", "Effective Rank",
                               "Representation Standard Deviation"]
NEAREST_NEIGHBOUR_RATES = LABELLED_EVALUATION_METRICS[:3]

# 'ProjectionHead' settings of the DINO smoke tests: heads without normalization, 32 prototypes, 2 local views of 32
# pixels, a teacher temperature warmed up over 4 iterations, prototype layers left unchanged for 2 and no Gram
# anchoring
DINO_HEAD_SETTINGS = {"method": "dino", "fully_connected_normalization": "none",
                      "dino": {"number_prototypes": 32, "number_local_views": 2, "local_view_size": 32,
                               "teacher_temperature_warmup_iterations": 4, "prototype_freeze_iterations": 2,
                               "gram_anchoring": get_gram_anchoring_settings()}}


def write_smoke_configuration(temporary_directory: Path, dataset_folder: Path, number_iterations: int,
                              head_settings: Dict[str, Any], moving_average_activated: bool = False,
                              grouped_batches_activated: bool = False, run_name_suffix: Optional[str] = None,
                              attention_backbone: bool = False) -> Path:
    """
    Writes a copy of the synthetic shapes self-supervised configuration adapted to a quick training smoke test: the
    generated dataset, 64 pixel images, batches of 4 images, a small projection head and a saving schedule that
    triggers an intermediate save, a save with test evaluation and a validation pass within a handful of iterations.

    Args:
        temporary_directory (Path): The pytest temporary directory receiving the configuration and the experiments.
        dataset_folder (Path): The root folder of the generated synthetic dataset.
        number_iterations (int): The number of training iterations of the run.
        head_settings (Dict[str, Any]): The 'ProjectionHead' settings replaced for the test.
        moving_average_activated (bool): Whether the run keeps a moving average of its weights, evaluated next to the
            trained weights. Defaults to False.
        grouped_batches_activated (bool): Whether the batches gather blocks of 2 images of the same camera, from the
            "groups" of the samples. Defaults to False.
        run_name_suffix (Optional[str]): The suffix ending the run name, None for none. Defaults to None.
        attention_backbone (bool): Whether the backbone is the small hybrid one of the DINO tests: 4 blocks, the last
            an attention block of 64 channels, giving an 8x8 final feature map at 64 pixels. Defaults to False.

    Returns:
        Path: The path of the written configuration file.
    """
    configuration = yaml.safe_load(stream=SYNTHETIC_CONFIGURATION_PATH.read_text())

    # Small hybrid backbone, its last block an attention block
    if attention_backbone:
        configuration["Backbone"]["convolutions"] = {"1": [1, 16], "2": [1, 32], "3": [1, 32], "4": [1, 64]}
        configuration["Backbone"]["modules"]["attention_starting_block"] = 4

    # Run in the temporary directory, on the generated splits, with a saving schedule fitting a few iterations
    experiment_configuration = configuration["ExperimentConfiguration"]
    experiment_configuration.update({"experiment_folder": str(temporary_directory / "experiments"),
                                     "train_data_folder": str(dataset_folder / "train"),
                                     "validation_data_folder": str(dataset_folder / "validation"),
                                     "test_data_folder": str(dataset_folder / "test"), "batch_size": 4,
                                     "information_dump": 2, "weight_saving_iterations": 4,
                                     "intermediate_weight_saving_iterations": 2, "number_iterations": number_iterations,
                                     "validation_iteration_ratio": 2,
                                     "run_name_suffix": run_name_suffix})

    # Small images, the label mapping of the generated dataset and a small head
    configuration["Data"]["image_settings"]["size"] = SMOKE_IMAGE_SIZE
    configuration["Data"]["label_mapping"]["mapping_file_path"] = str(dataset_folder / "label_mapping.json")
    configuration["ProjectionHead"].update({"fully_connected": [32, 16], **head_settings})
    configuration["Optimization"]["exponential_moving_average"]["activated"] = moving_average_activated

    # Grouped batches of two blocks of 2 images of one camera when asked for
    configuration["Data"]["grouped_batches"].update({"activated": grouped_batches_activated, "block_key": "camera",
                                                     "images_per_block": 2, "batch_key": None})

    configuration_path = temporary_directory / f"configuration_{number_iterations}_iterations.yaml"
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))
    return configuration_path


def build_trainer(configuration_path: Path) -> SelfSupervisedTrainer:
    """
    Loads a configuration file and builds the SelfSupervisedTrainer from it, exactly like main.py does.

    Args:
        configuration_path (Path): The configuration file of the run.

    Returns:
        SelfSupervisedTrainer: The trainer, resumed from the last checkpoint of its run folder when there is one.
    """
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    return SelfSupervisedTrainer(experiment_configuration=experiment_configuration,
                                 model_configuration=model_configuration, configuration_path=configuration_path)


@pytest.mark.parametrize(argnames=("method", "run_name_ending"), argvalues=[("barlow_twins", "_BT-OD0.005")])
def test_self_supervised_training_saves_evaluates_and_resumes(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                              method: str, run_name_ending: str) -> None:
    """
    Verifies the self-supervised training pipeline of each method on a generated synthetic dataset: 5 iterations save
    the intermediate, evaluated and final checkpoints with the loss and batch metrics of the method in TensorBoard,
    the evaluation of the test split is reported (Results.txt block with the k-NN metrics written as percentages,
    effective rank and representation standard deviation with 4 decimals, the k-NN accuracy as headline metric) with
    its per-class metrics file and the sample images of two views of every test image, and a second run with the same
    settings resumes from the last checkpoint with exactly its weights. No training step may fail silently.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainer.
        method (str): The self-supervised method, 'ProjectionHead.method'.
        run_name_ending (str): The end of the run name of the method.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=SMOKE_IMAGE_SIZE,
                             split_sizes={"train": 8, "validation": 4, "test": 6}, maximum_objects=1,
                             minimum_frames=1, maximum_frames=1, number_workers=2, task="classification")

    # First run: saves at iterations 2 (intermediate), 4 (with test evaluation) and 5 (end of the run)
    trainer = build_trainer(configuration_path=write_smoke_configuration(
        temporary_directory=tmp_path, dataset_folder=dataset_folder, number_iterations=5,
        head_settings={"method": method}))
    assert trainer.run_name.startswith("SSL_") and trainer.run_name.endswith(run_name_ending)
    assert trainer.class_names == list(SHAPE_CATEGORIES)
    assert trainer.metric_tracker.percent_metric_keys == METHOD_PERCENT_TRACKED_METRICS[method]
    data_record = json.loads(s=(trainer.experiment_folder / "data.json").read_text())
    assert [class_record["class_name"] for class_record in data_record["classes"]] == list(SHAPE_CATEGORIES)
    with patch.object(target=trainer, attribute="report_evaluation", wraps=trainer.report_evaluation) as report_mock:
        trainer.run_training_loop()
    results = report_mock.call_args.kwargs["results"]

    weights_directory = trainer.weights_directory
    assert sorted(path.name for path in weights_directory.glob("Iteration_*")) == ["Iteration_2", "Iteration_4",
                                                                                 "Iteration_5"]

    # Loss and batch metrics of the method tracked in training and validation, the losses in the 'Loss' section
    for split_name in ["Train", "Validation"]:
        split_events = EventAccumulator(path=str(trainer.tensorboard_directory / split_name))
        split_events.Reload()
        assert {build_training_tag(metric_key=metric_key, display_name=display_name)
                for metric_key, display_name in METHOD_TRACKED_METRICS[method].items()} <= set(
            split_events.Tags()["scalars"]), split_name

    # Report of the evaluated checkpoint: the k-NN metrics of the 6 labelled test images first, then the collapse
    # metrics of the representations, all finite
    results_blocks = read_results_blocks(results_path=trainer.experiment_folder / "Results.txt")
    assert [(block["iteration"], block["evaluated_samples"]) for block in results_blocks] == [(4, "6 Test Images")]
    assert list(results["metrics"]) == LABELLED_EVALUATION_METRICS and results["headline_metric"] == "k-NN Accuracy"
    assert all(torch.isfinite(input=torch.tensor(data=value)) for value in results["metrics"].values())
    assert 1.0 <= results["metrics"]["Effective Rank"] <= 6.0
    assert "Labelled Test Images : 6 of 6" in results["notes"]
    assert "Per Class k-NN Metrics" in results_blocks[0]["text"]
    assert len(results["class_scalars"]) == 3 * len(trainer.class_names)

    # The k-NN rates and the columns of both k-NN tables written as percentages, the collapse metrics with 4 decimals
    assert results["percent_metrics"] == NEAREST_NEIGHBOUR_RATES
    first_grid_line = results_blocks[0]["text"].splitlines()[0]
    assert f"{100.0 * results['metrics']['k-NN Accuracy']:.2f} %" in first_grid_line
    assert f"{results['metrics']['Effective Rank']:.4f}" in results_blocks[0]["text"]
    assert [table["percent_columns"] for table in results["tables"]] == [["Precision", "Recall", "F1"],
                                                                        ["Recall", "95 %\nLower", "95 %\nUpper"]]

    # Files of the evaluated checkpoint: the per-class k-NN metrics of every class, and the sample images
    evaluation_folder = trainer.experiment_folder / "Evaluation" / "Iteration_4"
    assert sorted(path.name for path in evaluation_folder.iterdir()) == ["Samples", "class_metrics.csv"]
    with open(file=evaluation_folder / "class_metrics.csv", mode="r", newline="") as class_metrics_file:
        class_rows = list(csv.DictReader(f=class_metrics_file))
    assert [row["class"] for row in class_rows] == trainer.class_names
    assert list(class_rows[0]) == ["class_index", "class", "samples", "precision", "recall", "recall_lower",
                                   "recall_upper", "f1"]
    assert sum(int(row["samples"]) for row in class_rows) == 6

    # Every test image is a sample image (8 asked for 6 images), next to its two views below the caption bar, a long
    # caption widening the image
    check_sample_images(evaluation_folder=evaluation_folder, results=results, number_sample_images=6,
                        sample_kind="images", correct_predictions=None)
    for sample_image in results["sample_images"].values():
        assert sample_image.shape[0] == CAPTION_BAR_HEIGHT + SMOKE_IMAGE_SIZE
        assert sample_image.shape[1] >= 3 * SMOKE_IMAGE_SIZE

    # Second run with the same settings: same run folder, resumed from iteration 5 with exactly its weights
    resumed_trainer = build_trainer(configuration_path=write_smoke_configuration(
        temporary_directory=tmp_path, dataset_folder=dataset_folder, number_iterations=2,
        head_settings={"method": method}))
    assert resumed_trainer.experiment_folder == trainer.experiment_folder
    assert resumed_trainer.start_iteration == 6
    saved_model_state = torch.load(f=weights_directory / "Iteration_5" / "model_000005.pt", map_location="cpu",
                                   weights_only=True)["model_state"]
    for parameter_name, parameter_value in resumed_trainer.model.state_dict().items():
        assert torch.equal(input=parameter_value.cpu(), other=saved_model_state[parameter_name])
    resumed_trainer.run_training_loop()

    # The training loop catches errors and keeps going, so make sure that no iteration failed along the way
    console_output = capsys.readouterr().out
    assert "Error encountered during iteration" not in console_output
    assert "Critical Error" not in console_output


def test_dataset_mixing_labelled_and_unlabelled_images_is_trained_and_evaluated(tmp_path: Path,
                                                                                 capsys: pytest.CaptureFixture) -> None:
    """
    Verifies a self-supervised run on manifests mixing labelled images and images without 'category_id', like the
    hidden collections of the ficha pretraining layouts: every image is trained on, the record of the data counts the
    labelled images of every split only, and the k-nearest neighbour evaluation scores the labelled test images while
    the report covers every test image.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainer.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=SMOKE_IMAGE_SIZE,
                             split_sizes={"train": 8, "validation": 4, "test": 6}, maximum_objects=1,
                             minimum_frames=1, maximum_frames=1, number_workers=2, task="classification")

    # Remove the category of every other sample of every split, which leaves 4, 2 and 3 labelled images
    for split_name in ["train", "validation", "test"]:
        labels_path = dataset_folder / split_name / "labels.json"
        labels = json.loads(s=labels_path.read_text())
        labels["samples"] = [sample if sample_index % 2 == 0 else {"id": sample["id"], "file_name": sample["file_name"]}
                             for sample_index, sample in enumerate(labels["samples"])]
        labels_path.write_text(data=json.dumps(obj=labels))

    # Every training image kept, the record of the data counting the labelled images of every split only
    trainer = build_trainer(configuration_path=write_smoke_configuration(
        temporary_directory=tmp_path, dataset_folder=dataset_folder, number_iterations=4, head_settings={}))
    assert len(trainer.train_dataloader.dataset) == 8
    class_records = json.loads(s=(trainer.experiment_folder / "data.json").read_text())["classes"]
    assert {split_name: sum(class_record["images"][split_name] for class_record in class_records)
            for split_name in ["train", "validation", "test"]} == {"train": 4, "validation": 2, "test": 3}
    with patch.object(target=trainer, attribute="report_evaluation", wraps=trainer.report_evaluation) as report_mock:
        trainer.run_training_loop()
    results = report_mock.call_args.kwargs["results"]

    # k-NN metrics of the 3 labelled test images first, the report covering the 6 test images
    assert list(results["metrics"]) == LABELLED_EVALUATION_METRICS and results["headline_metric"] == "k-NN Accuracy"
    assert "Labelled Test Images : 3 of 6" in results["notes"]
    results_blocks = read_results_blocks(results_path=trainer.experiment_folder / "Results.txt")
    assert [(block["iteration"], block["evaluated_samples"]) for block in results_blocks] == [(4, "6 Test Images")]
    with open(file=trainer.experiment_folder / "Evaluation" / "Iteration_4" / "class_metrics.csv", mode="r",
              newline="") as class_metrics_file:
        assert sum(int(row["samples"]) for row in csv.DictReader(f=class_metrics_file)) == 3

    # The training loop catches errors and keeps going, so make sure that no iteration failed along the way
    console_output = capsys.readouterr().out
    assert "Error encountered during iteration" not in console_output
    assert "Critical Error" not in console_output


@pytest.mark.parametrize(argnames="builds_validation_loader", argvalues=[True, False])
def test_class_names_come_from_the_categories_of_every_split(tmp_path: Path, builds_validation_loader: bool) -> None:
    """
    Verifies that the classes of the k-nearest neighbour evaluation are named after the categories of the three
    manifests, so that a class named in the training or validation manifest only keeps its category name instead of
    its index, the validation manifest being read for its categories when its loader is not built (a training without
    validation), so that the class names never depend on the validation of the run.

    Args:
        tmp_path (Path): The pytest temporary directory.
        builds_validation_loader (bool): Whether the validation loader is built, as BaseTrainer decides it.
    """
    # Training manifest naming the first two classes, validation manifest the first and third, test manifest the
    # first one only
    split_categories = {"train": [{"id": 1, "name": "circle"}, {"id": 5, "name": "triangle"}],
                        "validation": [{"id": 1, "name": "circle"}, {"id": 3, "name": "square"}],
                        "test": [{"id": 1, "name": "circle"}]}
    for split_name, categories in split_categories.items():
        write_split(split_folder=tmp_path / split_name, categories=categories,
                    samples=[{"id": sample_identifier, "file_name": f"{sample_identifier}.png", "category_id": 1}
                             for sample_identifier in range(1, 3)])

    # Only the attributes read by build_dataloaders, without building the model of the trainer
    trainer = SimpleNamespace(
        experiment_configuration={f"{split_name}_data_folder": str(tmp_path / split_name)
                                  for split_name in split_categories},
        model_configuration={"Data": {"image_settings": {"size": 32, "keep_ratio": True},
                                      "label_dictionary": {1: 0, 5: 1, 3: 2},
                                      "grouped_batches": {"activated": False, "block_key": "camera",
                                                          "images_per_block": 2, "batch_key": None}}}, batch_size=2,
        builds_validation_loader=builds_validation_loader)
    loaders = SelfSupervisedTrainer.build_dataloaders(self=trainer)
    assert (loaders[1] is not None) == builds_validation_loader
    assert trainer.class_names == ["circle", "triangle", "square"]


def test_test_images_are_classified_by_the_reference_training_images(tmp_path: Path) -> None:
    """
    Verifies that the k-nearest neighbour evaluation classifies every labelled test image by the reference training
    images encoded with the evaluated weights, never by the other test images: with one test image per class, as in
    the held-out images of ImageNet-22k, two test images closer to each other than to the reference images of their
    classes are both classified correctly, where a vote among the test images would swap their classes.

    Args:
        tmp_path (Path): The pytest temporary directory, receiving class_metrics.csv.
    """
    # Two test images of classes 0 and 1, and one reference image of each class, encoded by the stub of the trainer
    reference_representations = torch.tensor(data=[[1.0, -0.5], [0.7, 0.7]])
    reference_labels = torch.tensor(data=[0, 1])
    trainer = SimpleNamespace(class_names=["circle", "square"], number_neighbours=1,
                              encode_reference_images=lambda: (reference_representations, reference_labels))
    global_metrics, _ = SelfSupervisedTrainer.compute_nearest_neighbour_results(
        self=trainer, representations=torch.tensor(data=[[1.0, 0.0], [0.95, 0.31]]), labels=torch.tensor(data=[0, 1]),
        evaluation_folder=tmp_path)
    assert global_metrics["k-NN Accuracy"] == 1.0


def draw_mirrored_views(images: torch.Tensor, image_windows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List,
                                                                                    List]:
    """
    Stand-in of DataAugmenter.create_views for the sample image of the evaluation test: the image itself and its
    horizontal mirror as the two views, without reports.

    Args:
        images (torch.Tensor): The [B, 3, H, W] images.
        image_windows (torch.Tensor): The [B, 4] windows of the images, unused.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, List, List]: The first and second views and their empty reports.
    """
    return images, images.flip(dims=[3]), [], []


def record_module_call(module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor,
                       calls: List[nn.Module]) -> None:
    """
    Forward hook recording every call of a module, so that the evaluation test sees whether the projection head runs.

    Args:
        module (nn.Module): The called module.
        inputs (Tuple[torch.Tensor, ...]): The inputs of the call.
        output (torch.Tensor): The output of the call.
        calls (List[nn.Module]): The list receiving the called module.
    """
    calls.append(module)


def test_evaluation_encodes_the_images_without_the_projection_head() -> None:
    """
    Verifies that the evaluation encodes the test and reference images (predict_batch) and the two views of a sample
    image (build_sample_image) with the backbone and the pooling only: the projection head, which the evaluation never
    reads, does not run, and the predictions are the representations of the model alone.
    """
    configuration, device, dtype = get_self_supervised_model_configuration(method="barlow_twins",
                                                                           global_pooling="average")
    torch.manual_seed(seed=0)
    model = SelfSupervisedModel(configuration=configuration, device=device, dtype=dtype).eval()
    projection_head_calls = []
    model.projection_head.register_forward_hook(hook=partial(record_module_call, calls=projection_head_calls))
    trainer = SimpleNamespace(model=model, dtype=dtype, device=device, class_names=["circle", "square"],
                              method="barlow_twins", data_augmenter=SimpleNamespace(create_views=draw_mirrored_views))
    trainer.get_label_caption = MethodType(SelfSupervisedTrainer.get_label_caption, trainer)
    batch = {"images": torch.rand(size=(2, 3, 64, 64)) * 255.0, "labels": torch.tensor(data=[0, 1]),
             SAMPLE_IDENTIFIERS_KEY: torch.tensor(data=[3, 7]),
             "image_windows": torch.tensor(data=[[0.0, 0.0, 64.0, 64.0]] * 2)}

    # The predictions are the representations only, those of the model
    with torch.no_grad():
        predictions = SelfSupervisedTrainer.predict_batch(self=trainer, batch=batch)
        sample_image = SelfSupervisedTrainer.build_sample_image(self=trainer, batch=batch, predictions=predictions,
                                                                sample_index=0)
        expected_representations = model.represent(images=batch["images"])
    assert set(predictions) == {"representations"}
    assert torch.equal(input=predictions["representations"], other=expected_representations)
    assert sample_image.shape == (CAPTION_BAR_HEIGHT + 64, 3 * 64, 3)

    # The projection head never ran
    assert projection_head_calls == []


def test_nearest_neighbour_metrics_above_the_dense_class_limit_match_the_dense_matrix(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that the k-nearest neighbour evaluation of a test split over more classes than
    MAXIMUM_DENSE_CONFUSION_CLASSES (the 21,841 classes of ImageNet-22k) asks for the sparse confusion matrix, and that
    its global metrics, per-class tables and scalars and class_metrics.csv are those of the dense matrix: 200 random
    test images of 9 of 12 classes voted by 48 reference images of all 12 classes, scored dense, then with the limit
    lowered to 5 classes.

    Args:
        tmp_path (Path): The pytest temporary directory, receiving both class_metrics.csv files.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture lowering the limit of the trainer module.
    """
    # Random representations, four reference images per class
    generator = torch.Generator().manual_seed(5)
    trainer = SimpleNamespace(class_names=[f"class_{class_index}" for class_index in range(12)], number_neighbours=3,
                              encode_reference_images=MagicMock(return_value=(
                                  torch.randn(size=(48, 8), generator=generator), torch.arange(end=48) % 12)))
    representations = torch.randn(size=(200, 8), generator=generator)
    labels = torch.randint(low=0, high=9, size=(200,), generator=generator)

    # Dense scoring, then sparse scoring with the limit lowered below the 12 classes
    with patch(target="vision_training.trainers.self_supervised_trainer.compute_confusion_matrix",
               wraps=compute_confusion_matrix) as confusion_matrix_mock:
        dense_metrics, dense_outputs = SelfSupervisedTrainer.compute_nearest_neighbour_results(
            self=trainer, representations=representations, labels=labels, evaluation_folder=tmp_path / "dense")
        monkeypatch.setattr(target=self_supervised_trainer, name="MAXIMUM_DENSE_CONFUSION_CLASSES", value=5)
        sparse_metrics, sparse_outputs = SelfSupervisedTrainer.compute_nearest_neighbour_results(
            self=trainer, representations=representations, labels=labels, evaluation_folder=tmp_path / "sparse")
    assert [call.kwargs["sparse"] for call in confusion_matrix_mock.call_args_list] == [False, True]

    # Same metrics, tables, scalars and class metrics file, to the last bit
    assert sparse_metrics == dense_metrics and 0.0 < dense_metrics["k-NN Accuracy"] < 1.0
    assert (sparse_outputs["tables"], sparse_outputs["class_scalars"]) == (dense_outputs["tables"],
                                                                         dense_outputs["class_scalars"])
    assert sparse_outputs["class_metrics_path"].read_bytes() == dense_outputs["class_metrics_path"].read_bytes()


@pytest.mark.parametrize(argnames=("test_labels", "expected_percent_metrics", "expected_grid_pattern",
                                   "expected_circle_rows"),
                         argvalues=[([0, 1], NEAREST_NEIGHBOUR_RATES,
                                     r"k-NN Accuracy +100\.00 % +k-NN Balanced Accuracy +100\.00 %",
                                     ["circle 1 100.00 % 100.00 % 100.00 %", "circle 1 100.00 % 2.50 % 100.00 %"]),
                                    ([IGNORED_LABEL_INDEX, IGNORED_LABEL_INDEX], [],
                                     r"Effective Rank +\d\.\d{4} +Representation Standard Deviation +\d\.\d{4}", [])])
def test_report_writes_the_nearest_neighbour_rates_as_percentages(tmp_path: Path, test_labels: List[int],
                                                                  expected_percent_metrics: List[str],
                                                                  expected_grid_pattern: str,
                                                                  expected_circle_rows: List[str]) -> None:
    """
    Verifies the report of the evaluation of the representations: with labelled test images, the k-NN accuracy,
    balanced accuracy and macro F1 and the columns of the per-class k-NN table and of the k-NN recall table are written
    as percentages ("100.00 %", the exact interval of a single image "2.50 %"), the effective rank and the standard
    deviation keeping 4 decimals; without labelled test image, the k-NN metrics are skipped, no value is a percentage
    and the report is still rendered, the report refusing a percent metric missing from the metrics.

    Args:
        tmp_path (Path): The pytest temporary directory, receiving class_metrics.csv.
        test_labels (List[int]): The class indices of the two test images, IGNORED_LABEL_INDEX without category.
        expected_percent_metrics (List[str]): The metrics expected as percentages.
        expected_grid_pattern (str): The pattern of the first line of the metrics grid.
        expected_circle_rows (List[str]): The rows of the class circle in the k-NN tables, spaces collapsed.
    """
    # Trainer reduced to the attributes of the evaluation, its two reference images voting for the test images
    trainer = SimpleNamespace(class_names=["circle", "square"], number_neighbours=1, SAMPLE_NAME="Images",
                              encode_reference_images=MagicMock(return_value=(torch.tensor(data=[[1.0, -0.5],
                                                                                                 [0.7, 0.7]]),
                                                                              torch.tensor(data=[0, 1]))),
                              reference_dataloader=MagicMock(), reference_notes=[],
                              get_evaluation_folder=MagicMock(return_value=tmp_path))
    trainer.compute_nearest_neighbour_results = MethodType(SelfSupervisedTrainer.compute_nearest_neighbour_results,
                                                           trainer)
    accumulator = {"representations": [torch.tensor(data=[[1.0, 0.0], [0.95, 0.31]])],
                   "labels": [torch.tensor(data=test_labels)], "sample_identifiers": [torch.tensor(data=[1, 2])]}
    results = SelfSupervisedTrainer.compute_evaluation_results(self=trainer, accumulator=accumulator, iteration=4)
    assert results["percent_metrics"] == expected_percent_metrics

    # Block of Results.txt: the grid, the rows of both k-NN tables, the collapse metrics with 4 decimals
    lines = render_report_text(renderables=build_report_renderables(results=results, iteration=4,
                                                                    timestamp="2026-11-15 12:00",
                                                                    per_class_report=True)).splitlines()
    text = "\n".join(lines)
    assert re.search(pattern=expected_grid_pattern, string=lines[4]) is not None
    assert [" ".join(line.split()) for line in lines if line.strip().startswith("circle")] == expected_circle_rows
    assert f"{results['metrics']['Effective Rank']:.4f}" in text and ("%" in text) == bool(expected_percent_metrics)


@pytest.mark.parametrize(argnames=("method", "expected_percent_keys"),
                         argvalues=[("simclr", ["positive_pair_accuracy"]), ("barlow_twins", [])])
def test_console_summary_writes_the_rates_of_the_method_as_percentages(method: str,
                                                                       expected_percent_keys: List[str]) -> None:
    """
    Verifies the tracked metrics written as percentages in the console summary of every method: the positive pair
    accuracy of SimCLR, none for Barlow Twins, whose correlations are not rates any more than the embedding standard
    deviation, every percent key being one of the tracked keys of the method, which the metric tracker requires.

    Args:
        method (str): The self-supervised method, 'ProjectionHead.method'.
        expected_percent_keys (List[str]): The tracked keys expected as percentages.
    """
    trainer = SimpleNamespace(method=method)
    percent_keys = SelfSupervisedTrainer.get_percent_tracked_metrics(self=trainer)
    assert percent_keys == expected_percent_keys
    assert set(percent_keys) <= set(SelfSupervisedTrainer.get_tracked_metrics(self=trainer))


def test_reference_images_are_fixed_and_bounded_per_class(tmp_path: Path) -> None:
    """
    Verifies the reference images of the k-nearest neighbour evaluation of a run: two trainers of the same
    configuration, whose datasets are shuffled differently, choose the same training images, at most
    'evaluation.number_reference_images_per_class' per class and every image of a smaller class, and the evaluation
    reports them in its notes.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=SMOKE_IMAGE_SIZE,
                             split_sizes={"train": 40, "validation": 4, "test": 6}, maximum_objects=1,
                             minimum_frames=1, maximum_frames=1, number_workers=2, task="classification")

    # Two reference images per class at most
    configuration_path = write_smoke_configuration(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                                   number_iterations=4, head_settings={})
    configuration = yaml.safe_load(stream=configuration_path.read_text())
    configuration["ExperimentConfiguration"]["evaluation"]["number_reference_images_per_class"] = 2
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))

    # Reference images of two trainers, the same images in the same order
    reference_identifiers = []
    for _ in range(2):
        trainer = build_trainer(configuration_path=configuration_path)
        reference_samples = trainer.reference_dataloader.dataset.samples
        reference_identifiers.append([sample["identifier"] for sample in reference_samples])
        trainer.shutdown_loader_workers()
    assert reference_identifiers[0] == reference_identifiers[1]

    # At most two images of every class, every image of a class of fewer training images
    training_counts = Counter(sample["class_indices"][0] for sample in trainer.train_dataloader.dataset.samples)
    reference_counts = Counter(sample["class_indices"][0] for sample in reference_samples)
    assert reference_counts == {class_index: min(count, 2) for class_index, count in training_counts.items()}
    assert (f"k-NN : {trainer.number_neighbours} neighbours among {len(reference_samples)} labelled training images "
            f"of {len(reference_counts)} classes (2 per class at most)") in trainer.reference_notes


def test_input_viewer_finds_the_groups_of_the_batch_images(tmp_path: Path) -> None:
    """
    Verifies that the input viewer of the grouped batches finds every image of a training batch among the shuffled
    samples of the training split by its identifier, and describes the batch from the groups of its images, in the
    order of the batch, every image having groups of its own.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    # Eight images of two cameras, shuffled by the dataset, grouped in batches of two blocks of two images of a camera
    write_split(split_folder=tmp_path, categories=[{"id": 1, "name": "circle"}],
                samples=[{"id": sample_identifier, "file_name": f"{sample_identifier}.png", "category_id": 1,
                          "groups": {"camera": f"c{sample_identifier % 2}", "image": f"i{sample_identifier}"}}
                         for sample_identifier in range(1, 9)])
    dataset = ClassificationDataset(data_directory=str(tmp_path / "data"), labels_file=str(tmp_path / "labels.json"),
                                    image_size=32, keep_ratio=True, label_dictionary={1: 0}, output_mode="multi_class",
                                    keep_unlabelled_samples=True)
    batch_sampler, _ = build_grouped_batch_sampler(
        samples=dataset.samples, grouped_batches_configuration={"activated": True, "block_key": "camera",
                                                                "images_per_block": 2, "batch_key": None},
        batch_size=4, split_name="train_data_folder")

    # The first batch of a pass as the loader gives it, its images named by their identifiers
    batch_indices = next(iter(batch_sampler))
    training_batch = {"images": torch.zeros(size=(4, 3, 32, 32), dtype=torch.uint8),
                      SAMPLE_IDENTIFIERS_KEY: torch.tensor(data=[dataset.samples[sample_index]["identifier"]
                                                                 for sample_index in batch_indices])}

    # The viewer of a trainer reduced to its training loader, without window
    trainer = SimpleNamespace(train_dataloader=SimpleNamespace(batch_sampler=batch_sampler, dataset=dataset),
                              describe_input_batch=MagicMock(return_value=("Training Batch", [], ["c0", "c1"], None)))
    with (patch(target="vision_training.trainers.self_supervised_trainer.build_batch_mosaic"),
          patch(target="vision_training.trainers.self_supervised_trainer.show_viewer_windows", return_value=False)):
        assert SelfSupervisedTrainer.show_input_batch(self=trainer, training_batch=training_batch,
                                                      batch_index=0) is False
    assert trainer.describe_input_batch.call_args.kwargs["image_groups"] == [
        dataset.samples[sample_index]["groups"] for sample_index in batch_indices]


def build_dino_trainer(temporary_directory: Path, number_iterations: int,
                       gram_anchoring_settings: Optional[Dict[str, Any]] = None) -> SelfSupervisedTrainer:
    """
    Builds the trainer of a DINO smoke run on a generated synthetic dataset, created at the first call: the small
    hybrid backbone, the heads and schedules of DINO_HEAD_SETTINGS, and the moving average of the weights, its teacher.

    Args:
        temporary_directory (Path): The pytest temporary directory.
        number_iterations (int): The number of training iterations of the run.
        gram_anchoring_settings (Optional[Dict[str, Any]]): The 'gram_anchoring' block replacing the one of
            DINO_HEAD_SETTINGS, which is off, or None to keep it. Defaults to None. It gives no run name token, so
            the trainers of one temporary directory share their run folder.

    Returns:
        SelfSupervisedTrainer: The trainer, resumed from the last checkpoint of its run folder when there is one.
    """
    dataset_folder = temporary_directory / "synthetic_shapes"
    if not dataset_folder.exists():
        create_synthetic_dataset(output_folder=str(dataset_folder), image_size=SMOKE_IMAGE_SIZE,
                                 split_sizes={"train": 8, "validation": 4, "test": 6}, maximum_objects=1,
                                 minimum_frames=1, maximum_frames=1, number_workers=2, task="classification")
    head_settings = copy.deepcopy(DINO_HEAD_SETTINGS)
    if gram_anchoring_settings is not None:
        head_settings["dino"]["gram_anchoring"] = gram_anchoring_settings
    return build_trainer(configuration_path=write_smoke_configuration(
        temporary_directory=temporary_directory, dataset_folder=dataset_folder, number_iterations=number_iterations,
        head_settings=head_settings, moving_average_activated=True, attention_backbone=True))


def test_dino_training_saves_evaluates_and_resumes(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the training pipeline of the DINO method on a generated synthetic dataset: 5 iterations save the
    intermediate, evaluated and final checkpoints with the four losses of the method and the image token standard
    deviation in TensorBoard for the training and the validation batches, the test split is evaluated with the trained
    weights and with the averaged ones, the teacher, each sample image holding the patch similarities of its image
    under its two views, and a second run resumes from the last checkpoint with exactly its weights and its teacher.
    No training step may fail silently.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainer.
    """
    trainer = build_dino_trainer(temporary_directory=tmp_path, number_iterations=5)
    assert trainer.run_name.startswith("SSL_") and trainer.run_name.endswith("_PAVG.32.16_DINO-K32-L2x32")
    assert "-ATT4" in trainer.run_name
    assert list(trainer.tracked_metrics_mapping) == list(METHOD_TRACKED_METRICS["dino"])
    assert trainer.model.projection_head is None and trainer.model.token_grid_size == 8
    with patch.object(target=trainer, attribute="report_evaluation", wraps=trainer.report_evaluation) as report_mock:
        trainer.run_training_loop()

    weights_directory = trainer.weights_directory
    assert sorted(path.name for path in weights_directory.glob("Iteration_*")) == ["Iteration_2", "Iteration_4",
                                                                                 "Iteration_5"]

    # Losses and batch metric of the method tracked in training and validation, all finite
    for split_name in ["Train", "Validation"]:
        split_events = EventAccumulator(path=str(trainer.tensorboard_directory / split_name))
        split_events.Reload()
        for metric_key, display_name in METHOD_TRACKED_METRICS["dino"].items():
            scalar_events = split_events.Scalars(tag=build_training_tag(metric_key=metric_key,
                                                                        display_name=display_name))
            assert scalar_events, (split_name, metric_key)
            assert all(torch.isfinite(input=torch.tensor(data=event.value)) for event in scalar_events), metric_key

    # The checkpoint of iteration 4 is evaluated with the trained weights, then with the averaged ones, the teacher
    evaluated_results = [call.kwargs["results"] for call in report_mock.call_args_list]
    assert len(evaluated_results) == 2
    assert all(list(results["metrics"]) == LABELLED_EVALUATION_METRICS for results in evaluated_results)
    assert (trainer.experiment_folder / "Evaluation" / "Iteration_4" / "class_metrics.csv").exists()

    # Sample images of a DINO run: the image and its two views, then the three patch similarity panels below
    for results in evaluated_results:
        assert len(results["sample_images"]) == 6
        for sample_image in results["sample_images"].values():
            assert sample_image.shape[0] == CAPTION_BAR_HEIGHT + 2 * SMOKE_IMAGE_SIZE
            assert sample_image.shape[1] >= 3 * SMOKE_IMAGE_SIZE

    # A run without Gram anchoring keeps no Gram teacher and saves none
    assert trainer.gram_teacher is None and "gram_loss" not in trainer.loss_weights

    # Second run with the same settings: same run folder, resumed from iteration 5 with its weights and its teacher
    resumed_trainer = build_dino_trainer(temporary_directory=tmp_path, number_iterations=7)
    assert resumed_trainer.experiment_folder == trainer.experiment_folder
    assert resumed_trainer.start_iteration == 6
    checkpoint = torch.load(f=weights_directory / "Iteration_5" / "model_000005.pt", map_location="cpu",
                            weights_only=True)
    for parameter_name, parameter_value in resumed_trainer.model.state_dict().items():
        assert torch.equal(input=parameter_value.cpu(), other=checkpoint["model_state"][parameter_name])
    teacher_state = resumed_trainer.exponential_moving_average.averaged_model.state_dict()
    for parameter_name, parameter_value in checkpoint["exponential_moving_average_state"]["model_state"].items():
        assert torch.equal(input=teacher_state[parameter_name].cpu(), other=parameter_value)
    assert resumed_trainer.exponential_moving_average.number_updates == 5
    assert GRAM_TEACHER_STATE_KEY not in checkpoint
    resumed_trainer.run_training_loop()
    assert (weights_directory / "Iteration_7" / "model_000007.pt").exists()

    # The training loop catches errors and keeps going, so make sure that no iteration failed along the way
    console_output = capsys.readouterr().out
    assert "Error encountered during iteration" not in console_output
    assert "Critical Error" not in console_output


def test_dino_step_follows_its_schedules(tmp_path: Path) -> None:
    """
    Verifies one DINO training step after another on the same batch: the total loss is the sum of the losses weighted
    by compute_dino_loss_weights, the teacher is asked for its targets at the temperature of the iteration (0.04 at
    the first one, 0.07 once the 4 warm-up iterations are over), the gradients of the backbone and of each head are
    clipped on their own to GRADIENT_CLIPPING_NORM, the prototypes (the weights of the prototype layers and their
    scales) keep their starting values during the 2 first iterations while the rest of the heads learns, then follow
    their gradients, and the teacher, which never holds gradients and stays in evaluation mode, moves towards the
    student after every step.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    trainer = build_dino_trainer(temporary_directory=tmp_path, number_iterations=4)
    teacher = trainer.exponential_moving_average.averaged_model
    batch = next(iter(trainer.train_dataloader))
    expected_weights = compute_dino_loss_weights(number_local_views=2)
    assert trainer.loss_weights == expected_weights

    # Total loss of a batch: the weighted sum of the four losses
    trainer.set_training_mode()
    total_loss, model_outputs, metric_dictionary = trainer.run_model_iteration(batch=batch, apply_augmentation=True)
    assert set(expected_weights) == {metric_key for metric_key in metric_dictionary if metric_key.endswith("_loss")
                                     and metric_key != "total_loss"}
    assert float(total_loss) == pytest.approx(expected=sum(
        weight * float(model_outputs[loss_key]) for loss_key, weight in expected_weights.items()), rel=1e-4)
    assert "image_token_standard_deviation" in metric_dictionary

    # Three steps, the teacher targets and the gradient clipping being watched
    starting_prototypes = [parameter.detach().clone() for parameter in trainer.model.list_prototype_parameters()]
    assert len(starting_prototypes) == 4
    starting_bottleneck = trainer.model.dino_head.bottleneck_layer.weight.detach().clone()
    starting_teacher_bottleneck = teacher.dino_head.bottleneck_layer.weight.detach().clone()
    with patch.object(target=teacher, attribute="compute_teacher_targets",
                      wraps=teacher.compute_teacher_targets) as targets_mock, \
            patch.object(target=torch.nn.utils, attribute="clip_grad_norm_",
                         wraps=torch.nn.utils.clip_grad_norm_) as clipping_mock:
        for iteration in [1, 2]:
            trainer.run_training_step(batch=batch, iteration=iteration, tracker_dictionary=None)

        # Prototypes unchanged during the 2 first iterations, the bottleneck of the head learning meanwhile
        for parameter, starting_value in zip(trainer.model.list_prototype_parameters(), starting_prototypes):
            assert torch.equal(input=parameter, other=starting_value)
        assert not torch.equal(input=trainer.model.dino_head.bottleneck_layer.weight, other=starting_bottleneck)
        trainer.run_training_step(batch=batch, iteration=3, tracker_dictionary=None)
        for parameter, starting_value in zip(trainer.model.list_prototype_parameters(), starting_prototypes):
            assert not torch.equal(input=parameter, other=starting_value)
        assert trainer.frozen_prototype_weights is None
        trainer.run_training_step(batch=batch, iteration=5, tracker_dictionary=None)

    # Teacher temperature of every step: the linear warm-up over 4 iterations, then the final temperature
    starting_temperature, final_temperature = TEACHER_TEMPERATURE_RANGE
    temperatures = [call.kwargs["temperature"] for call in targets_mock.call_args_list]
    assert temperatures == pytest.approx(expected=[
        starting_temperature, starting_temperature + (final_temperature - starting_temperature) / 4,
        starting_temperature + (final_temperature - starting_temperature) / 2, final_temperature])

    # Gradients of the backbone, the DINO head and the iBOT head clipped on their own at every step
    assert clipping_mock.call_count == 4 * 3
    assert all(call.kwargs["max_norm"] == GRADIENT_CLIPPING_NORM for call in clipping_mock.call_args_list)
    clipped_parameter_counts = [len(call.kwargs["parameters"]) for call in clipping_mock.call_args_list[:3]]
    assert sum(clipped_parameter_counts) == len(list(trainer.model.parameters()))

    # The teacher followed the student, without gradients and in evaluation mode
    assert not torch.equal(input=teacher.dino_head.bottleneck_layer.weight, other=starting_teacher_bottleneck)
    assert not teacher.training and all(not parameter.requires_grad for parameter in teacher.parameters())
    assert trainer.exponential_moving_average.number_updates == 4
    trainer.shutdown_loader_workers()


def test_dino_input_viewer_shows_the_global_and_local_views(tmp_path: Path) -> None:
    """
    Verifies the views of a DINO run in the input viewer and the input samples of a launch: the two global views of
    an image at the input size, then its two local views at 'local_view_size', each in a window named after its kind
    and shown at its own size, with the augmentations drawn for it.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    trainer = build_dino_trainer(temporary_directory=tmp_path, number_iterations=4)
    batch = trainer.augment_input_batch(batch=trainer.prepare_batch(batch=next(iter(trainer.train_dataloader))))

    assert [tuple(views.shape) for views in batch["views"]] == [(4, 3, 64, 64), (4, 3, 64, 64), (4, 3, 32, 32),
                                                               (4, 3, 32, 32)]
    assert [len(view_reports) for view_reports in batch["view_reports"]] == [4, 4, 4, 4]
    windows = trainer.build_input_windows(batch=batch, sample_index=1, split_name="Training")
    assert [window.title for window in windows] == ["Global View 1", "Global View 2", "Local View 1 Of 2",
                                                    "Local View 2 Of 2"]
    assert [window.display_input_size for window in windows] == [64, 64, 32, 32]
    assert all("View augmentations" in window.augmentation_lines for window in windows)
    trainer.shutdown_loader_workers()


def check_backbone_states(first_state: Dict[str, torch.Tensor], second_state: Dict[str, torch.Tensor],
                          expected_equal: bool) -> None:
    """
    Verifies that two states of a backbone, the Gram teacher of a DINO run and the backbone of a teacher or of a
    checkpoint, hold the same tensors, or that at least one of them differs.

    Args:
        first_state (Dict[str, torch.Tensor]): The first state.
        second_state (Dict[str, torch.Tensor]): The second state, with the same tensor names.
        expected_equal (bool): True when every tensor must be equal, False when at least one must differ.
    """
    assert set(first_state) == set(second_state)
    equal_tensors = [torch.equal(input=tensor.cpu(), other=second_state[tensor_name].cpu())
                     for tensor_name, tensor in first_state.items()]
    assert all(equal_tensors) if expected_equal else not all(equal_tensors)


def clone_backbone_state(backbone: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Copies the state of a backbone at one moment of a test, the teacher of a DINO run moving after every step.

    Args:
        backbone (nn.Module): The backbone of the teacher or of the Gram teacher.

    Returns:
        Dict[str, torch.Tensor]: A copy of every tensor of its state.
    """
    return {tensor_name: tensor.detach().clone() for tensor_name, tensor in backbone.state_dict().items()}


def test_gram_anchoring_starts_refreshes_and_resumes(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the Gram anchoring of a DINO run starting after iteration 2, refreshed every 2 iterations at most once:
    the Gram loss is tracked after the KoLeo loss; up to iteration 2 there is no Gram teacher, the Gram loss weighs 0,
    is measured against the patch tokens of the teacher without training the student and nothing is added to the
    checkpoints; at iteration 3 the Gram teacher is the backbone of the teacher as iteration 2 left it, frozen and in
    evaluation mode, the Gram loss and the DINO loss of the local views take their ramped weights and the student is
    trained on the Gram loss; after iteration 4 the Gram teacher is refreshed from the teacher, and not again after
    iteration 5; the checkpoint holds the Gram teacher and its number of refreshes, which a resumed run restores
    before training on with the Gram loss in TensorBoard. A run resumed without the anchoring, or with an
    anchoring starting after its last checkpoint, leaves the saved Gram teacher out and says so.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainer.
    """
    gram_anchoring_settings = get_gram_anchoring_settings(activated=True, start_iteration=2, weight=2.0,
                                                          local_loss_weight=0.5, update_interval=2, maximum_updates=1)
    trainer = build_dino_trainer(temporary_directory=tmp_path, number_iterations=5,
                                 gram_anchoring_settings=gram_anchoring_settings)
    teacher = trainer.exponential_moving_average.averaged_model
    assert list(trainer.tracked_metrics_mapping) == ["total_loss", "dino_global_loss", "dino_local_loss", "ibot_loss",
                                                     "koleo_loss", "gram_loss", "image_token_standard_deviation"]
    assert trainer.tracked_metrics_mapping["gram_loss"] == GRAM_LOSS_DISPLAY_NAME
    assert trainer.run_name.endswith("_PAVG.32.16_DINO-K32-L2x32")
    batch = next(iter(trainer.train_dataloader))

    with patch.object(target=trainer.model, attribute="compute_dino_losses",
                      wraps=trainer.model.compute_dino_losses) as losses_mock, \
            patch.object(target=teacher, attribute="compute_teacher_targets",
                         wraps=teacher.compute_teacher_targets) as targets_mock:
        # Up to the start: no Gram teacher, a Gram loss of weight 0 measured against the teacher of the step
        for iteration in [1, 2]:
            trainer.run_training_step(batch=batch, iteration=iteration, tracker_dictionary=None)
            assert trainer.loss_weights == compute_dino_loss_weights(number_local_views=2, local_loss_weight=1.0,
                                                                     gram_loss_weight=0.0)
            assert trainer.gram_teacher is None and trainer.get_extra_checkpoint_state() == {}
            assert losses_mock.call_args.kwargs["train_gram_loss"] is False
            assert losses_mock.call_args.kwargs["gram_patch_tokens"].shape == (8, 64, 64)
        teacher_state_at_start = clone_backbone_state(backbone=teacher.backbone)

        # First step of the anchoring: the Gram teacher is the teacher as the start iteration left it
        trainer.run_training_step(batch=batch, iteration=3, tracker_dictionary=None)
        gram_weight = compute_ramped_weight(iteration=3, start_iteration=2, starting_weight=0.0, final_weight=2.0)
        local_weight = compute_ramped_weight(iteration=3, start_iteration=2, starting_weight=1.0, final_weight=0.5)
        assert 0.0 < gram_weight < 2.0 and 0.5 < local_weight < 1.0
        assert trainer.loss_weights == compute_dino_loss_weights(number_local_views=2, local_loss_weight=local_weight,
                                                                 gram_loss_weight=gram_weight)
        assert losses_mock.call_args.kwargs["train_gram_loss"] is True
        assert losses_mock.call_args.kwargs["gram_patch_tokens"].shape == (8, 64, 64)
        assert not losses_mock.call_args.kwargs["gram_patch_tokens"].requires_grad
        assert targets_mock.call_count == 3
    gram_teacher = trainer.gram_teacher
    assert not gram_teacher.training and all(not parameter.requires_grad for parameter in gram_teacher.parameters())
    check_backbone_states(first_state=gram_teacher.state_dict(), second_state=teacher_state_at_start,
                          expected_equal=True)
    check_backbone_states(first_state=gram_teacher.state_dict(), second_state=teacher.backbone.state_dict(),
                          expected_equal=False)
    assert trainer.gram_teacher_updates == 0

    # One update interval after the start: the Gram teacher becomes the teacher of the moment, once
    trainer.run_training_step(batch=batch, iteration=4, tracker_dictionary=None)
    assert trainer.gram_teacher_updates == 1
    check_backbone_states(first_state=trainer.gram_teacher.state_dict(), second_state=teacher.backbone.state_dict(),
                          expected_equal=True)
    refreshed_state = clone_backbone_state(backbone=trainer.gram_teacher)
    trainer.run_training_step(batch=batch, iteration=5, tracker_dictionary=None)
    assert trainer.gram_teacher_updates == 1
    check_backbone_states(first_state=trainer.gram_teacher.state_dict(), second_state=refreshed_state,
                          expected_equal=True)
    check_backbone_states(first_state=trainer.gram_teacher.state_dict(), second_state=teacher.backbone.state_dict(),
                          expected_equal=False)

    # The checkpoint holds the Gram teacher and its number of refreshes
    trainer.save_model(iteration=5)
    weights_directory = trainer.weights_directory
    checkpoint = torch.load(f=weights_directory / "Iteration_5" / "model_000005.pt", map_location="cpu",
                            weights_only=True)
    assert checkpoint[GRAM_TEACHER_STATE_KEY]["number_updates"] == 1
    check_backbone_states(first_state=checkpoint[GRAM_TEACHER_STATE_KEY]["backbone_state"],
                          second_state=refreshed_state, expected_equal=True)
    trainer.shutdown_loader_workers()

    # A resumed run restores it, then trains on with the Gram loss tracked for its training and validation batches
    resumed_trainer = build_dino_trainer(temporary_directory=tmp_path, number_iterations=7,
                                         gram_anchoring_settings=gram_anchoring_settings)
    assert resumed_trainer.experiment_folder == trainer.experiment_folder and resumed_trainer.start_iteration == 6
    assert resumed_trainer.gram_teacher_updates == 1 and not resumed_trainer.gram_teacher.training
    check_backbone_states(first_state=resumed_trainer.gram_teacher.state_dict(), second_state=refreshed_state,
                          expected_equal=True)
    resumed_trainer.run_training_loop()
    assert (weights_directory / "Iteration_7" / "model_000007.pt").exists()
    for split_name in ["Train", "Validation"]:
        split_events = EventAccumulator(path=str(resumed_trainer.tensorboard_directory / split_name))
        split_events.Reload()
        gram_events = split_events.Scalars(tag=build_training_tag(metric_key="gram_loss",
                                                                  display_name=GRAM_LOSS_DISPLAY_NAME))
        assert gram_events and all(0.0 <= event.value < float("inf") for event in gram_events), split_name

    # The training loop catches errors and keeps going, so make sure that no iteration failed along the way
    console_output = capsys.readouterr().out
    assert "Gram Anchoring Starts : The Gram Teacher Is The Teacher Of Iteration 2." in console_output
    assert "Gram Teacher Refreshed From The Teacher Of Iteration 4 (Refresh 1 Of 1)." in console_output
    assert "Error encountered during iteration" not in console_output
    assert "Critical Error" not in console_output
    assert "Left Out" not in console_output

    # Saved Gram teacher left out: by a run resumed without the anchoring, and by one starting it later
    left_out_cases = [(get_gram_anchoring_settings(), "Left Out : The Gram Anchoring Is Not Activated."),
                      (get_gram_anchoring_settings(activated=True, start_iteration=7),
                       "Left Out : The Gram Anchoring Now Starts After Iteration 7.")]
    for left_out_settings, expected_note in left_out_cases:
        other_trainer = build_dino_trainer(temporary_directory=tmp_path, number_iterations=8,
                                           gram_anchoring_settings=left_out_settings)
        assert other_trainer.start_iteration == 8 and other_trainer.gram_teacher is None
        assert other_trainer.gram_teacher_updates == 0
        assert f"The Checkpoint Of Iteration 7 Holds A Gram Teacher, {expected_note}" in capsys.readouterr().out
        other_trainer.shutdown_loader_workers()


def test_gram_anchoring_of_a_resumed_run_needs_its_gram_teacher(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the Gram anchoring turned on when a DINO run trained without it resumes from its checkpoint of iteration
    4: an anchoring said to start after iteration 1 stops the training, the checkpoint holding no Gram teacher, with
    the start iteration to set; one starting after iteration 4 with the checkpoint of iteration 2 as first Gram
    teacher takes the backbone of the teacher saved there, not the one of iteration 4, and with a weight of 0 only
    measures the Gram loss; and a first Gram teacher named at an iteration the run did not save stops the training.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainer.
    """
    trainer = build_dino_trainer(temporary_directory=tmp_path, number_iterations=4)
    trainer.run_training_loop()
    weights_directory = trainer.weights_directory
    assert sorted(path.name for path in weights_directory.glob("Iteration_*")) == ["Iteration_2", "Iteration_4"]
    saved_teacher_states = {}
    for iteration in [2, 4]:
        checkpoint = torch.load(f=weights_directory / f"Iteration_{iteration}" / f"model_{iteration:06}.pt",
                                map_location="cpu", weights_only=True)
        assert GRAM_TEACHER_STATE_KEY not in checkpoint
        saved_teacher_states[iteration] = {
            tensor_name.removeprefix("backbone."): tensor for tensor_name, tensor in
            checkpoint["exponential_moving_average_state"]["model_state"].items()
            if tensor_name.startswith("backbone.")}

    # Anchoring started before the checkpoint, which holds no Gram teacher: the training stops at once
    late_trainer = build_dino_trainer(temporary_directory=tmp_path, number_iterations=6,
                                      gram_anchoring_settings=get_gram_anchoring_settings(activated=True,
                                                                                          start_iteration=1))
    assert late_trainer.start_iteration == 5 and late_trainer.gram_teacher is None
    batch = next(iter(late_trainer.train_dataloader))
    assert late_trainer.last_stepped_iteration == 4
    with pytest.raises(expected_exception=TrainingStopError,
                       match=r"checkpoint of iteration 4, which holds no Gram teacher.*set 'start_iteration' to "
                             r"4\.$"):
        late_trainer.run_training_step(batch=batch, iteration=5, tracker_dictionary=None)
    late_trainer.shutdown_loader_workers()

    # Anchoring starting at the checkpoint, its first Gram teacher the teacher saved at iteration 2, measured only
    measuring_trainer = build_dino_trainer(
        temporary_directory=tmp_path, number_iterations=6, gram_anchoring_settings=get_gram_anchoring_settings(
            activated=True, start_iteration=4, teacher_iteration=2, weight=0.0, local_loss_weight=1.0))
    with patch.object(target=measuring_trainer.model, attribute="compute_dino_losses",
                      wraps=measuring_trainer.model.compute_dino_losses) as losses_mock:
        total_loss = measuring_trainer.run_training_step(batch=batch, iteration=5, tracker_dictionary=None)
    check_backbone_states(first_state=measuring_trainer.gram_teacher.state_dict(),
                          second_state=saved_teacher_states[2], expected_equal=True)
    check_backbone_states(first_state=measuring_trainer.gram_teacher.state_dict(),
                          second_state=saved_teacher_states[4], expected_equal=False)
    assert measuring_trainer.loss_weights == compute_dino_loss_weights(number_local_views=2, local_loss_weight=1.0,
                                                                       gram_loss_weight=0.0)
    assert losses_mock.call_args.kwargs["train_gram_loss"] is False
    assert bool(torch.isfinite(input=total_loss))
    measuring_trainer.shutdown_loader_workers()

    # First Gram teacher named at an iteration the run did not save
    missing_trainer = build_dino_trainer(
        temporary_directory=tmp_path, number_iterations=6, gram_anchoring_settings=get_gram_anchoring_settings(
            activated=True, start_iteration=4, teacher_iteration=3))
    with pytest.raises(expected_exception=TrainingStopError, match=r"teacher_iteration' \(3\) names no checkpoint"):
        missing_trainer.run_training_step(batch=batch, iteration=5, tracker_dictionary=None)
    missing_trainer.shutdown_loader_workers()
    assert "Gram Anchoring Starts : The Gram Teacher Is The Teacher Of Iteration 2." in capsys.readouterr().out


def test_gram_teacher_sees_enlarged_views_when_asked_to(tmp_path: Path) -> None:
    """
    Verifies 'gram_anchoring.teacher_resolution_factor' on an anchoring starting at the first iteration: with a
    factor of 2 the Gram teacher is given the 64 pixel global views enlarged to 128 pixels, and its 16x16 final
    feature map comes back as the 64 patch tokens of the 8x8 grid of the student; with a factor of 1 it sees the
    views at their size.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    for resolution_factor, expected_view_size in [(2, 128), (1, 64)]:
        trainer = build_dino_trainer(
            temporary_directory=tmp_path / f"factor_{resolution_factor}", number_iterations=2,
            gram_anchoring_settings=get_gram_anchoring_settings(activated=True, start_iteration=0,
                                                                teacher_resolution_factor=resolution_factor))
        batch = next(iter(trainer.train_dataloader))
        trainer.run_training_step(batch=batch, iteration=1, tracker_dictionary=None)
        global_views = torch.rand(size=(8, 3, SMOKE_IMAGE_SIZE, SMOKE_IMAGE_SIZE), device=trainer.device) * 255.0
        with patch.object(target=trainer.gram_teacher, attribute="forward",
                          wraps=trainer.gram_teacher.forward) as forward_mock:
            gram_patch_tokens = trainer.compute_gram_patch_tokens(
                global_views=global_views, teacher_patch_tokens=torch.zeros(size=(8, 64, 64)))
        assert forward_mock.call_args.kwargs["input_tensor"].shape == (8, 3, expected_view_size, expected_view_size)
        assert gram_patch_tokens.shape == (8, 64, 64) and not gram_patch_tokens.requires_grad
        assert bool(torch.isfinite(input=gram_patch_tokens).all()) and float(gram_patch_tokens.abs().sum()) > 0.0
        trainer.shutdown_loader_workers()


def test_gram_teacher_is_built_after_a_skipped_iteration(tmp_path: Path) -> None:
    """
    Verifies the start of the Gram anchoring when the training loop skips the first iteration after
    'start_iteration', as it does for a step whose batch could not be read: no step having moved the teacher
    since iteration 1, the Gram teacher is still built at iteration 3, from the teacher as iteration 1 left it.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    trainer = build_dino_trainer(temporary_directory=tmp_path, number_iterations=3,
                                 gram_anchoring_settings=get_gram_anchoring_settings(activated=True,
                                                                                     start_iteration=1))
    batch = next(iter(trainer.train_dataloader))
    assert trainer.last_stepped_iteration == 0
    trainer.run_training_step(batch=batch, iteration=1, tracker_dictionary=None)
    teacher_state = clone_backbone_state(backbone=trainer.exponential_moving_average.averaged_model.backbone)
    assert trainer.last_stepped_iteration == 1 and trainer.gram_teacher is None

    # Iteration 2 never reaches its training step
    trainer.run_training_step(batch=batch, iteration=3, tracker_dictionary=None)
    check_backbone_states(first_state=trainer.gram_teacher.state_dict(), second_state=teacher_state,
                          expected_equal=True)
    assert trainer.last_stepped_iteration == 3
    trainer.shutdown_loader_workers()
