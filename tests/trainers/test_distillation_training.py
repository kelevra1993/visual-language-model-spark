"""
Smoke tests of the knowledge distillation of the classification, object detection, sequence classification, sequence
labelling and semantic segmentation trainers ('Distillation' section) on synthetic datasets: a tiny teacher run is
trained, then a
student at another image size learns from it with a folder of images, or of sequences, without labels. The student
run gets the 'KD' run name section, the teacher is loaded frozen in evaluation mode at its own input size, sees the
augmented images of the student resized to it, and keeps its weights; the unlabelled samples join every training
batch, and the distillation loss is finite on every batch. The classifier learns the softened probabilities of every
image of its training batches, or of its unlabelled images only with 'Distillation.unlabelled_images_only', the
sequence classifier those of its sequences, of other lengths than the labelled ones, the sequence labeller those of
their real frames, the segmenter those of every pixel of its images, the logits of the teacher being brought back
to its size, and the detector those of its sampled proposals, the teacher boxes of the unlabelled images
becoming their ground truth. A teacher of another task, other classes or
another way of resizing the images, a folder without run, a run written before the 'Distillation' section, a
transformer teacher that learnt the positions of fewer frames than the sequences of the student hold and a
segmentation teacher cutting other tiles than its student are refused.
"""

import pytest
import shutil
import torch
import yaml

from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

from vision_training.core.contracts import IGNORED_LABEL_INDEX
from vision_training.data.augmentations import MINIMUM_BOX_SIDE
from vision_training.data.data_record import DATA_RECORD_FILE_NAME
from vision_training.data.synthetic.create_synthetic_dataset import SHAPE_CATEGORIES, create_synthetic_dataset
from vision_training.evaluation.sequence.sequence_metrics import compute_frame_accuracy
from vision_training.losses import distillation_losses
from vision_training.models.model_loading import RUN_CONFIGURATION_FILE_NAME, load_distillation_teacher
from vision_training.trainers import base_trainer, detection_trainer
from tests.trainers import (test_classification_trainer, test_detection_trainer, test_segmentation_trainer,
                            test_sequence_classification_trainer, test_sequence_labelling_trainer)

# Image size of the classification teacher, twice the one of the smoke student, of the detection teacher, twice
# the one of the detection smoke student, and of the teachers of the sequence classification and of the sequence
# labelling, twice the one of their smoke students, so that the student images are resized to the teacher input
CLASSIFICATION_TEACHER_IMAGE_SIZE = 2 * test_classification_trainer.SMOKE_IMAGE_SIZE
DETECTION_TEACHER_IMAGE_SIZE = 2 * test_detection_trainer.SMOKE_IMAGE_SIZE
SEQUENCE_TEACHER_IMAGE_SIZE = 2 * test_sequence_classification_trainer.SMOKE_IMAGE_SIZE

# Image size of the segmentation teacher, twice the one of the smoke student, so that the student images are resized
# to the teacher input and the pixel logits of the teacher back to the size of the student
SEGMENTATION_TEACHER_IMAGE_SIZE = 2 * test_segmentation_trainer.SMOKE_IMAGE_SIZE

# Images without labels added to every training batch of the students, and sequences without labels added to those
# of the sequence students, another number than their batch of 2 labelled sequences
UNLABELLED_BATCH_SIZE = 2
UNLABELLED_SEQUENCE_BATCH_SIZE = 3


def update_configuration(configuration_path: Path, image_size: int, distillation_settings: Dict[str, Any],
                         temporal_settings: Optional[Dict[str, Any]] = None) -> Path:
    """
    Changes the image size and the 'Distillation' settings of a smoke test configuration file, in place, and the
    temporal module of a sequence run whose teacher and student differ by it.

    Args:
        configuration_path (Path): The configuration file written by a smoke test helper.
        image_size (int): The 'Data.image_settings.size' of the run.
        distillation_settings (Dict[str, Any]): The 'Distillation' settings replaced.
        temporal_settings (Optional[Dict[str, Any]]): The 'TemporalModel' settings replaced, None to keep them.

    Returns:
        Path: The configuration file.
    """
    configuration = yaml.safe_load(stream=configuration_path.read_text())
    configuration["Data"]["image_settings"]["size"] = image_size
    configuration["Distillation"].update(distillation_settings)
    if temporal_settings is not None:
        configuration["TemporalModel"].update(temporal_settings)
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))
    return configuration_path


def read_state_dictionary(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """
    Copies the parameters and buffers of a model to the CPU, to compare them after a training.

    Args:
        model (torch.nn.Module): The model.

    Returns:
        Dict[str, torch.Tensor]: The copied state dictionary.
    """
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def record_teacher_input(input_tensor: torch.Tensor, teacher_forward: Callable[..., Dict[str, Any]],
                         input_shapes: List[Tuple[int, ...]], sequence_mask: Optional[torch.Tensor] = None,
                         real_frame_counts: Optional[List[int]] = None) -> Dict[str, Any]:
    """
    Stands for the forward pass of the classification teacher, or of the teacher of a sequence task: records the
    shape of the images or frames it classifies, then classifies them, the sequences with their sequence mask, which
    must cover their frames and whose number of real frames is recorded when asked.

    Args:
        input_tensor (torch.Tensor): The images, or the frames of the sequences, given to the teacher.
        teacher_forward (Callable[..., Dict[str, Any]]): The forward pass of the teacher.
        input_shapes (List[Tuple[int, ...]]): The recorded shapes, appended to.
        sequence_mask (Optional[torch.Tensor]): The sequence mask given to a sequence teacher, None for images.
        real_frame_counts (Optional[List[int]]): The recorded numbers of real frames of the sequences given to a
            sequence teacher, appended to, or None to record none.

    Returns:
        Dict[str, Any]: The outputs of the teacher.
    """
    input_shapes.append(tuple(input_tensor.shape))
    if sequence_mask is None:
        return teacher_forward(input_tensor=input_tensor)
    assert sequence_mask.dtype == torch.bool and tuple(sequence_mask.shape) == tuple(input_tensor.shape[:2])
    if real_frame_counts is not None:
        real_frame_counts.append(int(sequence_mask.sum()))
    return teacher_forward(input_tensor=input_tensor, sequence_mask=sequence_mask)


def record_distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float,
                             output_mode: str, records: List[Tuple[int, float]]) -> torch.Tensor:
    """
    Stands for the distillation loss of the trainers: computes it, checks that the teacher predicts the classes of the
    student, and records the number of compared samples (images, sequences, frames or sampled proposals) with the
    loss.

    Args:
        student_logits (torch.Tensor): The logits of the student.
        teacher_logits (torch.Tensor): The logits of the teacher.
        temperature (float): The temperature.
        output_mode (str): The output mode.
        records (List[Tuple[int, float]]): The recorded sample counts and losses, appended to.

    Returns:
        torch.Tensor: The loss.
    """
    assert student_logits.shape == teacher_logits.shape
    loss = distillation_losses.compute_distillation_loss(student_logits=student_logits, teacher_logits=teacher_logits,
                                                         temperature=temperature, output_mode=output_mode)
    records.append((student_logits.shape[0], float(loss.detach())))
    return loss


def record_student_ground_truth(input_tensor: torch.Tensor, stages_function: Callable[..., Dict[str, Any]],
                                records: List[Tuple[int, List[torch.Tensor]]],
                                image_windows: Optional[torch.Tensor] = None,
                                ground_truth_bounding_boxes: Optional[List[torch.Tensor]] = None,
                                ground_truth_labels: Optional[List[torch.Tensor]] = None) -> Dict[str, Any]:
    """
    Stands for the detection stages of the detection student: records the number of images and the boxes it is
    trained on, then runs its stages.

    Args:
        input_tensor (torch.Tensor): The images of the batch.
        stages_function (Callable[..., Dict[str, Any]]): The detection stages of the student.
        records (List[Tuple[int, List[torch.Tensor]]]): The recorded image counts and boxes, appended to.
        image_windows (Optional[torch.Tensor]): The windows of the images.
        ground_truth_bounding_boxes (Optional[List[torch.Tensor]]): The boxes of every image, None without targets.
        ground_truth_labels (Optional[List[torch.Tensor]]): The labels of every image, None without targets.

    Returns:
        Dict[str, Any]: The detection stages of the student.
    """
    if ground_truth_bounding_boxes is not None:
        records.append((input_tensor.shape[0], [boxes.detach().cpu() for boxes in ground_truth_bounding_boxes]))
    return stages_function(input_tensor=input_tensor, image_windows=image_windows,
                           ground_truth_bounding_boxes=ground_truth_bounding_boxes,
                           ground_truth_labels=ground_truth_labels)


def check_teacher_refusals(teacher_folder: Path, task: str, class_names: List[str],
                           data_configuration: Dict[str, Any], temporary_directory: Path) -> None:
    """
    Verifies that load_distillation_teacher refuses the trained teacher for a student of another task, other classes
    or another way of resizing the images, a folder without saved configuration, and a copy of the teacher written
    before the 'Distillation' section, naming the conversion script.

    Args:
        teacher_folder (Path): The run folder of the trained teacher.
        task (str): The task of the teacher.
        class_names (List[str]): The class names of the teacher.
        data_configuration (Dict[str, Any]): The 'Data' section of a student the teacher can teach, with the
            'image_settings.keep_ratio' of the teacher.
        temporary_directory (Path): The pytest temporary directory, receiving the folder copies.
    """
    distillation_configuration = {"teacher_experiment_folder": str(teacher_folder), "teacher_iteration": None,
                                  "teacher_averaged_weights": False}
    device = torch.device("cpu")
    other_task = "object_detection" if task == "classification" else "classification"
    keep_ratio = data_configuration["image_settings"]["keep_ratio"]
    other_ratio_configuration = {**data_configuration, "image_settings": {**data_configuration["image_settings"],
                                                                          "keep_ratio": not keep_ratio}}
    for refused_arguments, expected_message in [
            ({"task": other_task}, f"the teacher is a run of the task '{task}', the student of the task "
                                   f"'{other_task}'"),
            ({"class_names": list(reversed(class_names))}, "both must hold the same classes in the same order"),
            ({"data_configuration": other_ratio_configuration},
             f"the teacher has 'Data.image_settings.keep_ratio' {keep_ratio}")]:
        arguments = {"task": task, "class_names": class_names, "data_configuration": data_configuration,
                     **refused_arguments}
        with pytest.raises(expected_exception=ValueError, match=expected_message):
            load_distillation_teacher(distillation_configuration=distillation_configuration, device=device,
                                      **arguments)

    # A folder without run, and a run written before the section
    with pytest.raises(expected_exception=FileNotFoundError, match=f"has no {RUN_CONFIGURATION_FILE_NAME}"):
        load_distillation_teacher(distillation_configuration={**distillation_configuration,
                                                              "teacher_experiment_folder": str(temporary_directory)},
                                  task=task, class_names=class_names, data_configuration=data_configuration,
                                  device=device)
    old_folder = temporary_directory / "unconverted_teacher"
    old_folder.mkdir()
    old_configuration = yaml.safe_load(stream=(teacher_folder / RUN_CONFIGURATION_FILE_NAME).read_text())
    del old_configuration["Distillation"]
    (old_folder / RUN_CONFIGURATION_FILE_NAME).write_text(data=yaml.safe_dump(data=old_configuration))
    with pytest.raises(expected_exception=ValueError, match="convert_fixed_settings.py"):
        load_distillation_teacher(distillation_configuration={**distillation_configuration,
                                                              "teacher_experiment_folder": str(old_folder)},
                                  task=task, class_names=class_names, data_configuration=data_configuration,
                                  device=device)
    shutil.rmtree(path=old_folder)


def check_sequence_teacher_refusals(teacher_folder: Path, task: str, class_names: List[str],
                                    data_configuration: Dict[str, Any], temporary_directory: Path) -> None:
    """
    Verifies the sequence lengths load_distillation_teacher accepts: the trained teacher, whose recurrent module
    takes any number of frames, teaches a student reading longer sequences than its own, while a copy of its run
    whose temporal module is a transformer with one learnt position per frame is refused for that student, and
    accepted again once the transformer learns no position.

    Args:
        teacher_folder (Path): The run folder of the trained teacher, of a sequence task.
        task (str): The task of the teacher.
        class_names (List[str]): The class names of the teacher.
        data_configuration (Dict[str, Any]): The 'Data' section of a student the teacher can teach.
        temporary_directory (Path): The pytest temporary directory, receiving the folder copy.
    """
    device = torch.device("cpu")
    teacher_configuration = yaml.safe_load(stream=(teacher_folder / RUN_CONFIGURATION_FILE_NAME).read_text())
    assert teacher_configuration["TemporalModel"]["type"] == "gru"
    teacher_sequence_length = teacher_configuration["Data"]["sequence_settings"]["maximum_sequence_length"]
    longer_configuration = {**data_configuration, "sequence_settings": {
        **data_configuration["sequence_settings"], "maximum_sequence_length": teacher_sequence_length + 2}}

    # The recurrent teacher takes the longer sequences of that student
    teacher, _, _ = load_distillation_teacher(
        distillation_configuration={"teacher_experiment_folder": str(teacher_folder), "teacher_iteration": None,
                                    "teacher_averaged_weights": False},
        task=task, class_names=class_names, data_configuration=longer_configuration, device=device)
    assert not teacher.training

    # The same run with a transformer holding one learnt position per frame of its own longest sequence
    transformer_folder = temporary_directory / "transformer_teacher"
    transformer_folder.mkdir()
    shutil.copy2(src=teacher_folder / DATA_RECORD_FILE_NAME, dst=transformer_folder / DATA_RECORD_FILE_NAME)
    teacher_configuration["TemporalModel"].update({"type": "transformer", "positional_embedding": True})
    (transformer_folder / RUN_CONFIGURATION_FILE_NAME).write_text(data=yaml.safe_dump(data=teacher_configuration))
    transformer_distillation_configuration = {"teacher_experiment_folder": str(transformer_folder),
                                              "teacher_iteration": None, "teacher_averaged_weights": False}
    with pytest.raises(expected_exception=ValueError,
                       match=f"the transformer of the teacher learnt the positions of {teacher_sequence_length} "
                             f"frames .* the student reads sequences of up to {teacher_sequence_length + 2} frames"):
        load_distillation_teacher(distillation_configuration=transformer_distillation_configuration, task=task,
                                  class_names=class_names, data_configuration=longer_configuration, device=device)

    # Without learnt positions the lengths are accepted, the loading then failing on the missing checkpoint only
    teacher_configuration["TemporalModel"]["positional_embedding"] = False
    (transformer_folder / RUN_CONFIGURATION_FILE_NAME).write_text(data=yaml.safe_dump(data=teacher_configuration))
    with pytest.raises(expected_exception=FileNotFoundError, match="No checkpoint found"):
        load_distillation_teacher(distillation_configuration=transformer_distillation_configuration, task=task,
                                  class_names=class_names, data_configuration=longer_configuration, device=device)
    shutil.rmtree(path=transformer_folder)


def test_classification_student_learns_from_its_teacher(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the distillation of a classifier: a teacher trained at twice the image size of the student teaches it
    with the validation images as images without labels. The student run name ends with the 'KD' section, the
    experiment information names the teacher, its input size, the unlabelled folder and the images it classifies,
    every training batch holds the labelled images then the unlabelled ones, the teacher classifying every one of them
    at its own input size, or the unlabelled ones only with 'Distillation.unlabelled_images_only' (every image of a
    validation batch, which holds none), the distillation loss and the agreement with the teacher
    are tracked and finite on the training and validation batches, the loss
    weights follow 'Distillation.weight', and the teacher keeps its weights, frozen in evaluation mode. The speed
    benchmark adds the unlabelled batch it keeps in memory instead of reading the loader.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainers.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=test_classification_trainer.SMOKE_IMAGE_SIZE,
                             split_sizes={"train": 8, "validation": 4, "test": 4}, maximum_objects=1,
                             minimum_frames=1, maximum_frames=1, number_workers=2, task="classification")

    # Teacher run, at twice the image size, trained for one iteration
    (tmp_path / "teacher").mkdir()
    teacher_configuration_path = update_configuration(
        configuration_path=test_classification_trainer.write_smoke_configuration(
            temporary_directory=tmp_path / "teacher", dataset_folder=dataset_folder, number_iterations=1,
            head_settings={}, evaluation_settings={}),
        image_size=CLASSIFICATION_TEACHER_IMAGE_SIZE, distillation_settings={})
    teacher_trainer = test_classification_trainer.build_trainer(configuration_path=teacher_configuration_path)
    assert teacher_trainer.teacher_model is None and not teacher_trainer.run_name.endswith("_KD")
    teacher_trainer.run_training_loop()
    teacher_folder = teacher_trainer.experiment_folder

    # Student at the smoke image size, taught with the validation images as images without labels
    (tmp_path / "student").mkdir()
    student_configuration_path = update_configuration(
        configuration_path=test_classification_trainer.write_smoke_configuration(
            temporary_directory=tmp_path / "student", dataset_folder=dataset_folder, number_iterations=3,
            head_settings={}, evaluation_settings={}),
        image_size=test_classification_trainer.SMOKE_IMAGE_SIZE,
        distillation_settings={"teacher_experiment_folder": str(teacher_folder), "temperature": 2.0, "weight": 0.7,
                               "unlabelled_data_folder": str(dataset_folder / "validation"),
                               "unlabelled_batch_size": UNLABELLED_BATCH_SIZE})
    trainer = test_classification_trainer.build_trainer(configuration_path=student_configuration_path)
    assert trainer.run_name.endswith("_KD")
    assert trainer.teacher_image_size == CLASSIFICATION_TEACHER_IMAGE_SIZE
    assert not trainer.teacher_model.training
    assert not any(parameter.requires_grad for parameter in trainer.teacher_model.parameters())
    assert trainer.get_loss_weights() == pytest.approx(expected={"classification_loss": 0.3, "distillation_loss": 0.7,
                                                                 "decorrelation_loss": 1.0})
    assert {"distillation_loss", "teacher_agreement"} <= set(trainer.get_tracked_metrics())
    teacher_state = read_state_dictionary(model=trainer.teacher_model)

    # Training with every distillation loss and every teacher input recorded
    teacher_inputs, distillation_records = [], []
    with patch.object(target=trainer.teacher_model, attribute="forward",
                      side_effect=partial(record_teacher_input, teacher_forward=trainer.teacher_model.forward,
                                          input_shapes=teacher_inputs)), \
            patch.object(target=base_trainer, attribute="compute_distillation_loss",
                         side_effect=partial(record_distillation_loss, records=distillation_records)):
        trainer.run_training_loop()

    # Training batches of 4 labelled and 2 unlabelled images, every one classified by the teacher, and validation
    # batches of 4 labelled images it classifies wholly, every image at its own size
    batch_size = trainer.experiment_configuration["batch_size"]
    student_batch_sizes = [sample_count for sample_count, _ in distillation_records]
    distillation_losses_values = [loss for _, loss in distillation_records]
    assert batch_size != UNLABELLED_BATCH_SIZE
    assert set(student_batch_sizes) == {batch_size + UNLABELLED_BATCH_SIZE, batch_size}
    assert student_batch_sizes.count(batch_size + UNLABELLED_BATCH_SIZE) == 3
    assert [shape[0] for shape in teacher_inputs] == student_batch_sizes
    assert {shape[1:] for shape in teacher_inputs} == {(3, CLASSIFICATION_TEACHER_IMAGE_SIZE,
                                                        CLASSIFICATION_TEACHER_IMAGE_SIZE)}
    assert all(torch.isfinite(input=torch.tensor(data=value)) and value >= 0.0 for value in distillation_losses_values)
    assert any(value > 0.0 for value in distillation_losses_values)

    # The teacher keeps its weights, and the console names it with the unlabelled folder
    assert all(torch.equal(teacher_state[key], value.cpu())
               for key, value in trainer.teacher_model.state_dict().items())
    printed_output = capsys.readouterr().out
    assert "Distillation Teacher" in printed_output and "Unlabelled Data Folder" in printed_output
    assert "Distilled Images        : every image" in printed_output
    assert f"{CLASSIFICATION_TEACHER_IMAGE_SIZE} pixels" in printed_output

    # The speed benchmark adds the unlabelled batch it keeps in memory to every timed step, without the loader
    trainer.benchmark_unlabelled_batch = next(iter(trainer.unlabelled_dataloader))
    trainer.unlabelled_dataloader_iterator = None
    merged_batch = trainer.add_unlabelled_images(batch=next(iter(trainer.train_dataloader)))
    trainer.shutdown_loader_workers()
    assert merged_batch["labelled_mask"].tolist() == [True] * batch_size + [False] * UNLABELLED_BATCH_SIZE
    assert torch.equal(merged_batch["images"][batch_size:], trainer.benchmark_unlabelled_batch["images"])

    # On that batch the teacher classifies every image, then the unlabelled images only with
    # 'Distillation.unlabelled_images_only', the agreement being measured on the images it classified
    prepared_batch = trainer.prepare_batch(batch=merged_batch)
    for unlabelled_images_only, teacher_image_count in [(False, batch_size + UNLABELLED_BATCH_SIZE),
                                                        (True, UNLABELLED_BATCH_SIZE)]:
        trainer.distillation_configuration["unlabelled_images_only"] = unlabelled_images_only
        with torch.no_grad():
            model_outputs = trainer.forward_pass(batch=prepared_batch)
        batch_metrics = trainer.compute_batch_metrics(batch=prepared_batch, model_outputs=model_outputs)
        assert model_outputs["teacher_class_logits"].shape[0] == teacher_image_count
        assert model_outputs["class_logits"].shape[0] == batch_size + UNLABELLED_BATCH_SIZE
        assert 0.0 <= batch_metrics["teacher_agreement"].item() <= 1.0

    # Refusals of a teacher that cannot teach the student
    check_teacher_refusals(teacher_folder=teacher_folder, task="classification", class_names=list(SHAPE_CATEGORIES),
                           data_configuration=trainer.data_configuration, temporary_directory=tmp_path)


def test_detection_student_learns_from_its_teacher(tmp_path: Path) -> None:
    """
    Verifies the distillation of a detector: a teacher trained at twice the image size of the student teaches it
    with the validation images as images without labels. The student run name ends with the 'KD' section, the
    teacher detections at or above the pseudo-label score, scaled back to the student input and at least
    MINIMUM_BOX_SIDE pixels wide and high, become the boxes of the unlabelled images, the teacher classifies the
    proposals sampled by the student on its own feature maps, the distillation loss is finite on every batch, the
    detection classification loss is weighted by 1 - 'Distillation.weight', and the teacher keeps its weights.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=test_detection_trainer.SMOKE_IMAGE_SIZE,
                             split_sizes={"train": 4, "validation": 4, "test": 2}, maximum_objects=3,
                             minimum_frames=1, maximum_frames=1, number_workers=2, task="object_detection")

    # Teacher run, at twice the image size, trained for one iteration
    (tmp_path / "teacher").mkdir()
    teacher_configuration_path = update_configuration(
        configuration_path=test_detection_trainer.write_smoke_configuration(
            temporary_directory=tmp_path / "teacher", dataset_folder=dataset_folder, number_iterations=1),
        image_size=DETECTION_TEACHER_IMAGE_SIZE, distillation_settings={})
    teacher_trainer = test_detection_trainer.build_trainer(configuration_path=teacher_configuration_path)
    teacher_trainer.run_training_loop()
    teacher_folder = teacher_trainer.experiment_folder

    # Student at the smoke image size, with a low pseudo-label score so that the barely trained teacher gives boxes
    (tmp_path / "student").mkdir()
    student_configuration_path = update_configuration(
        configuration_path=test_detection_trainer.write_smoke_configuration(
            temporary_directory=tmp_path / "student", dataset_folder=dataset_folder, number_iterations=3),
        image_size=test_detection_trainer.SMOKE_IMAGE_SIZE,
        distillation_settings={"teacher_experiment_folder": str(teacher_folder), "weight": 0.25,
                               "unlabelled_data_folder": str(dataset_folder / "validation"),
                               "unlabelled_batch_size": UNLABELLED_BATCH_SIZE, "pseudo_label_score_threshold": 0.01})
    trainer = test_detection_trainer.build_trainer(configuration_path=student_configuration_path)
    assert trainer.run_name.endswith("_KD")
    assert trainer.teacher_image_size == DETECTION_TEACHER_IMAGE_SIZE
    assert trainer.teacher_model.detection_score_threshold == 0.01 and not trainer.teacher_model.training
    configured_weights = trainer.optimization_configuration["loss_weights"]
    loss_weights = trainer.get_loss_weights()
    assert loss_weights["detection_classification_loss"] == pytest.approx(
        expected=0.75 * configured_weights["detection_classification_loss"])
    assert loss_weights["distillation_loss"] == 0.25 and "distillation_loss" in trainer.get_tracked_metrics()
    teacher_state = read_state_dictionary(model=trainer.teacher_model)

    # Training with the ground truth given to the student and every distillation loss recorded
    student_ground_truths, distillation_records = [], []
    with patch.object(target=trainer.model, attribute="forward_detection_stages",
                      side_effect=partial(record_student_ground_truth,
                                          stages_function=trainer.model.forward_detection_stages,
                                          records=student_ground_truths)), \
            patch.object(target=detection_trainer, attribute="compute_distillation_loss",
                         side_effect=partial(record_distillation_loss, records=distillation_records)):
        trainer.run_training_loop()
    distillation_losses_values = [loss for _, loss in distillation_records]

    # Training batches of 2 labelled and 2 unlabelled images, whose teacher boxes fit the student input
    batch_size = trainer.experiment_configuration["batch_size"]
    training_ground_truths = [boxes for image_count, boxes in student_ground_truths
                              if image_count == batch_size + UNLABELLED_BATCH_SIZE]
    assert len(training_ground_truths) == 3
    teacher_boxes = torch.cat(tensors=[boxes for batch_boxes in training_ground_truths
                                       for boxes in batch_boxes[batch_size:]], dim=0).to(dtype=torch.float32)
    assert teacher_boxes.shape[0] > 0
    assert bool(((teacher_boxes[:, 2] - teacher_boxes[:, 0]) >= MINIMUM_BOX_SIDE).all())
    assert bool(((teacher_boxes[:, 3] - teacher_boxes[:, 1]) >= MINIMUM_BOX_SIDE).all())
    assert float(teacher_boxes.min()) >= 0.0 and float(teacher_boxes.max()) <= test_detection_trainer.SMOKE_IMAGE_SIZE
    assert distillation_losses_values and all(torch.isfinite(input=torch.tensor(data=value)) and value >= 0.0
                                              for value in distillation_losses_values)

    # The teacher keeps its weights
    assert all(torch.equal(teacher_state[key], value.cpu())
               for key, value in trainer.teacher_model.state_dict().items())


def test_sequence_classification_student_learns_from_its_teacher(tmp_path: Path,
                                                                 capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the distillation of a sequence classifier: a teacher trained at twice the image size of the student
    teaches it with the validation sequences, read from their folders of frames, as sequences without labels. The
    student run name ends with the 'KD' section, the experiment information names the teacher and the sequences it
    classifies, every training batch holds the labelled sequences then the unlabelled ones, both padded to the
    longest sequence of the two, the teacher classifying every one of them at its own input size with their sequence
    mask, or the unlabelled ones only with 'Distillation.unlabelled_images_only', the distillation loss and the
    agreement with the teacher are tracked and finite, the loss weights follow 'Distillation.weight', and the teacher
    keeps its weights. A teacher that cannot teach the student is refused.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainers.
    """
    smoke_image_size = test_sequence_classification_trainer.SMOKE_IMAGE_SIZE
    smoke_number_frames = test_sequence_classification_trainer.SMOKE_NUMBER_FRAMES
    dataset_folder = tmp_path / "synthetic_moving_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=smoke_image_size,
                             split_sizes={"train": 8, "validation": 4, "test": 4}, maximum_objects=1,
                             minimum_frames=2, maximum_frames=smoke_number_frames, number_workers=2,
                             task="sequence_classification")

    # Teacher run, at twice the image size, trained for one iteration
    (tmp_path / "teacher").mkdir()
    teacher_configuration_path = update_configuration(
        configuration_path=test_sequence_classification_trainer.write_smoke_configuration(
            temporary_directory=tmp_path / "teacher", dataset_folder=dataset_folder, number_iterations=1),
        image_size=SEQUENCE_TEACHER_IMAGE_SIZE, distillation_settings={})
    teacher_trainer = test_sequence_classification_trainer.build_trainer(configuration_path=teacher_configuration_path)
    assert teacher_trainer.teacher_model is None and not teacher_trainer.run_name.endswith("_KD")
    teacher_trainer.run_training_loop()
    teacher_folder = teacher_trainer.experiment_folder

    # Student at the smoke image size, taught with the validation sequences as sequences without labels
    (tmp_path / "student").mkdir()
    student_configuration_path = update_configuration(
        configuration_path=test_sequence_classification_trainer.write_smoke_configuration(
            temporary_directory=tmp_path / "student", dataset_folder=dataset_folder, number_iterations=3),
        image_size=smoke_image_size,
        distillation_settings={"teacher_experiment_folder": str(teacher_folder), "temperature": 2.0, "weight": 0.7,
                               "unlabelled_data_folder": str(dataset_folder / "validation"),
                               "unlabelled_batch_size": UNLABELLED_SEQUENCE_BATCH_SIZE})
    trainer = test_sequence_classification_trainer.build_trainer(configuration_path=student_configuration_path)
    assert trainer.run_name.startswith("M2O_") and trainer.run_name.endswith("_KD")
    assert trainer.teacher_image_size == SEQUENCE_TEACHER_IMAGE_SIZE
    assert not trainer.teacher_model.training
    assert not any(parameter.requires_grad for parameter in trainer.teacher_model.parameters())
    assert trainer.get_loss_weights() == pytest.approx(expected={"classification_loss": 0.3, "distillation_loss": 0.7,
                                                                 "decorrelation_loss": 1.0})
    assert {"distillation_loss", "teacher_agreement"} <= set(trainer.get_tracked_metrics())
    assert len(trainer.unlabelled_dataloader.dataset) == 4
    teacher_state = read_state_dictionary(model=trainer.teacher_model)

    # Training with every distillation loss and every teacher input recorded
    teacher_inputs, distillation_records = [], []
    with patch.object(target=trainer.teacher_model, attribute="forward",
                      side_effect=partial(record_teacher_input, teacher_forward=trainer.teacher_model.forward,
                                          input_shapes=teacher_inputs)), \
            patch.object(target=base_trainer, attribute="compute_distillation_loss",
                         side_effect=partial(record_distillation_loss, records=distillation_records)):
        trainer.run_training_loop()

    # Training batches of 2 labelled and 3 unlabelled sequences, every one classified by the teacher, and validation
    # batches of 2 labelled sequences it classifies wholly, every frame at its own size
    batch_size = trainer.experiment_configuration["batch_size"]
    student_batch_sizes = [sample_count for sample_count, _ in distillation_records]
    distillation_losses_values = [loss for _, loss in distillation_records]
    assert batch_size != UNLABELLED_SEQUENCE_BATCH_SIZE
    assert set(student_batch_sizes) == {batch_size + UNLABELLED_SEQUENCE_BATCH_SIZE, batch_size}
    assert student_batch_sizes.count(batch_size + UNLABELLED_SEQUENCE_BATCH_SIZE) == 3
    assert [shape[0] for shape in teacher_inputs] == student_batch_sizes
    assert all(2 <= shape[1] <= smoke_number_frames for shape in teacher_inputs)
    assert {shape[2:] for shape in teacher_inputs} == {(3, SEQUENCE_TEACHER_IMAGE_SIZE, SEQUENCE_TEACHER_IMAGE_SIZE)}
    assert all(torch.isfinite(input=torch.tensor(data=value)) and value >= 0.0 for value in distillation_losses_values)
    assert any(value > 0.0 for value in distillation_losses_values)

    # The teacher keeps its weights, and the console names it with the unlabelled folder and its sequences
    assert all(torch.equal(teacher_state[key], value.cpu())
               for key, value in trainer.teacher_model.state_dict().items())
    printed_output = capsys.readouterr().out
    assert "Distillation Teacher" in printed_output
    assert f"(4 sequences, {UNLABELLED_SEQUENCE_BATCH_SIZE} per training batch)" in printed_output
    assert "Distilled Sequences     : every sequence" in printed_output

    # A labelled batch of sequences of 2 frames merged with unlabelled sequences of up to 4 frames: both are padded
    # to the longest sequence, the padding frames black and out of the sequence mask, the labels unchanged
    labelled_batch = next(iter(trainer.train_dataloader))
    short_batch = {**labelled_batch, "images": labelled_batch["images"][:, :2],
                   "sequence_mask": torch.ones(size=(batch_size, 2), dtype=torch.bool)}
    unlabelled_batch = next(iter(trainer.unlabelled_dataloader))
    trainer.shutdown_loader_workers()
    unlabelled_frames = unlabelled_batch["sequence_mask"].shape[1]
    assert unlabelled_frames > 2
    merged_batch = trainer.merge_unlabelled_batch(batch=short_batch, unlabelled_batch=unlabelled_batch)
    number_sequences = batch_size + UNLABELLED_SEQUENCE_BATCH_SIZE
    assert merged_batch["labelled_mask"].tolist() == [True] * batch_size + [False] * UNLABELLED_SEQUENCE_BATCH_SIZE
    assert tuple(merged_batch["images"].shape) == (number_sequences, unlabelled_frames, 3, smoke_image_size,
                                                   smoke_image_size)
    assert merged_batch["sequence_mask"][:batch_size].tolist() == [[True] * 2 + [False] * (unlabelled_frames - 2)
                                                                   ] * batch_size
    assert torch.equal(merged_batch["sequence_mask"][batch_size:], unlabelled_batch["sequence_mask"])
    assert merged_batch["images"][:batch_size, 2:].sum().item() == 0
    assert torch.equal(merged_batch["images"][batch_size:], unlabelled_batch["images"])
    assert torch.equal(merged_batch["labels"], labelled_batch["labels"])
    assert merged_batch["sample_identifiers"].shape[0] == number_sequences

    # On that batch the teacher classifies every sequence, then the unlabelled sequences only with
    # 'Distillation.unlabelled_images_only', the agreement being measured on the sequences it classified
    prepared_batch = trainer.prepare_batch(batch=merged_batch)
    for unlabelled_images_only, teacher_sequence_count in [(False, number_sequences),
                                                           (True, UNLABELLED_SEQUENCE_BATCH_SIZE)]:
        trainer.distillation_configuration["unlabelled_images_only"] = unlabelled_images_only
        with torch.no_grad():
            model_outputs = trainer.forward_pass(batch=prepared_batch)
        batch_metrics = trainer.compute_batch_metrics(batch=prepared_batch, model_outputs=model_outputs)
        assert model_outputs["teacher_class_logits"].shape[0] == teacher_sequence_count
        assert model_outputs["distilled_class_logits"].shape == model_outputs["teacher_class_logits"].shape
        assert model_outputs["class_logits"].shape[0] == number_sequences
        assert torch.isfinite(input=model_outputs["classification_loss"]).item()
        assert 0.0 <= batch_metrics["teacher_agreement"].item() <= 1.0
        assert 0.0 <= batch_metrics["accuracy"].item() <= 1.0

    # Refusals of a teacher that cannot teach the student, and the sequence lengths a teacher accepts
    class_names = trainer.list_class_names()
    check_teacher_refusals(teacher_folder=teacher_folder, task="sequence_classification", class_names=class_names,
                           data_configuration=trainer.data_configuration, temporary_directory=tmp_path)
    check_sequence_teacher_refusals(teacher_folder=teacher_folder, task="sequence_classification",
                                    class_names=class_names, data_configuration=trainer.data_configuration,
                                    temporary_directory=tmp_path)


def test_sequence_labelling_student_learns_from_its_teacher(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the distillation of a sequence labeller: a teacher reading the sequences in both directions, trained at
    twice the image size of the student, teaches a causal student with the validation sequences, read from their
    folders of frames, as sequences without labels. The student run name ends with the 'KD' section, the teacher
    classifies every sequence of the training batches with their sequence mask, the distillation loss comparing the
    two models on every real frame of these sequences and on none of their padding frames, or on those of the
    unlabelled sequences only with 'Distillation.unlabelled_images_only', the classification loss and the accuracy
    count the frames of the labelled sequences only, the frame classes follow their shuffled frames, the distillation
    loss and the agreement with the teacher are tracked and finite, and the teacher keeps its weights. A teacher that
    cannot teach the student is refused.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainers.
    """
    smoke_image_size = test_sequence_labelling_trainer.SMOKE_IMAGE_SIZE
    dataset_folder = tmp_path / "synthetic_changing_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=smoke_image_size,
                             split_sizes={"train": 8, "validation": 4, "test": 3},
                             maximum_objects=test_sequence_labelling_trainer.SMOKE_MAXIMUM_OBJECTS,
                             minimum_frames=test_sequence_labelling_trainer.SMOKE_MINIMUM_FRAMES,
                             maximum_frames=test_sequence_labelling_trainer.SMOKE_MAXIMUM_FRAMES, number_workers=2,
                             task="sequence_labelling")

    # Teacher run, at twice the image size, its recurrent module reading the frames in both directions
    (tmp_path / "teacher").mkdir()
    teacher_configuration_path = update_configuration(
        configuration_path=test_sequence_labelling_trainer.write_smoke_configuration(
            temporary_directory=tmp_path / "teacher", dataset_folder=dataset_folder, number_iterations=1),
        image_size=SEQUENCE_TEACHER_IMAGE_SIZE, distillation_settings={},
        temporal_settings={"type": "gru", "causal": False, "bidirectional": True})
    teacher_trainer = test_sequence_labelling_trainer.build_trainer(configuration_path=teacher_configuration_path)
    assert teacher_trainer.teacher_model is None and not teacher_trainer.run_name.endswith("_KD")
    teacher_trainer.run_training_loop()
    teacher_folder = teacher_trainer.experiment_folder

    # Causal student at the smoke image size, taught with the validation sequences as sequences without labels
    (tmp_path / "student").mkdir()
    student_configuration_path = update_configuration(
        configuration_path=test_sequence_labelling_trainer.write_smoke_configuration(
            temporary_directory=tmp_path / "student", dataset_folder=dataset_folder, number_iterations=3),
        image_size=smoke_image_size,
        distillation_settings={"teacher_experiment_folder": str(teacher_folder), "temperature": 2.0, "weight": 0.7,
                               "unlabelled_data_folder": str(dataset_folder / "validation"),
                               "unlabelled_batch_size": UNLABELLED_SEQUENCE_BATCH_SIZE})
    trainer = test_sequence_labelling_trainer.build_trainer(configuration_path=student_configuration_path)
    assert trainer.run_name.startswith("M2M_") and "-CAU_" in trainer.run_name and trainer.run_name.endswith("_KD")
    assert trainer.teacher_image_size == SEQUENCE_TEACHER_IMAGE_SIZE
    assert not trainer.teacher_model.training
    assert not any(parameter.requires_grad for parameter in trainer.teacher_model.parameters())
    assert trainer.get_loss_weights() == pytest.approx(expected={"classification_loss": 0.3, "distillation_loss": 0.7,
                                                                 "decorrelation_loss": 1.0})
    assert {"distillation_loss", "teacher_agreement"} <= set(trainer.get_tracked_metrics())
    assert len(trainer.unlabelled_dataloader.dataset) == 4
    teacher_state = read_state_dictionary(model=trainer.teacher_model)

    # Training with every distillation loss and every teacher input recorded
    teacher_inputs, real_frame_counts, distillation_records = [], [], []
    with patch.object(target=trainer.teacher_model, attribute="forward",
                      side_effect=partial(record_teacher_input, teacher_forward=trainer.teacher_model.forward,
                                          input_shapes=teacher_inputs, real_frame_counts=real_frame_counts)), \
            patch.object(target=base_trainer, attribute="compute_distillation_loss",
                         side_effect=partial(record_distillation_loss, records=distillation_records)):
        trainer.run_training_loop()

    # Training batches of 2 labelled and 3 unlabelled sequences and validation batches of 2 labelled sequences, the
    # teacher classifying every one of them at its own size, the loss comparing every real frame it was given
    batch_size = trainer.experiment_configuration["batch_size"]
    teacher_sequence_counts = [shape[0] for shape in teacher_inputs]
    distillation_losses_values = [loss for _, loss in distillation_records]
    assert batch_size != UNLABELLED_SEQUENCE_BATCH_SIZE
    assert set(teacher_sequence_counts) == {batch_size + UNLABELLED_SEQUENCE_BATCH_SIZE, batch_size}
    assert teacher_sequence_counts.count(batch_size + UNLABELLED_SEQUENCE_BATCH_SIZE) == 3
    assert [frame_count for frame_count, _ in distillation_records] == real_frame_counts
    assert any(frame_count < shape[0] * shape[1] for frame_count, shape in zip(real_frame_counts, teacher_inputs))
    assert {shape[2:] for shape in teacher_inputs} == {(3, SEQUENCE_TEACHER_IMAGE_SIZE, SEQUENCE_TEACHER_IMAGE_SIZE)}
    assert all(torch.isfinite(input=torch.tensor(data=value)) and value >= 0.0 for value in distillation_losses_values)
    assert any(value > 0.0 for value in distillation_losses_values)

    # The teacher keeps its weights, and the console names it with the unlabelled folder and its sequences
    assert all(torch.equal(teacher_state[key], value.cpu())
               for key, value in trainer.teacher_model.state_dict().items())
    printed_output = capsys.readouterr().out
    assert "Distillation Teacher" in printed_output
    assert f"(4 sequences, {UNLABELLED_SEQUENCE_BATCH_SIZE} per training batch)" in printed_output
    assert "Distilled Sequences     : every sequence" in printed_output

    # A labelled batch cut to 3 frames merged with unlabelled sequences of at least 4 frames: both are padded to the
    # longest sequence, the frame classes of the labelled sequences with the ignored class on their padding frames
    labelled_batch = next(iter(trainer.train_dataloader))
    short_batch = {**labelled_batch, "images": labelled_batch["images"][:, :3],
                   "sequence_mask": torch.ones(size=(batch_size, 3), dtype=torch.bool),
                   "labels": labelled_batch["labels"][:, :3]}
    unlabelled_batch = next(iter(trainer.unlabelled_dataloader))
    trainer.shutdown_loader_workers()
    unlabelled_frames = unlabelled_batch["sequence_mask"].shape[1]
    assert unlabelled_frames > 3
    merged_batch = trainer.merge_unlabelled_batch(batch=short_batch, unlabelled_batch=unlabelled_batch)
    number_sequences = batch_size + UNLABELLED_SEQUENCE_BATCH_SIZE
    assert merged_batch["labelled_mask"].tolist() == [True] * batch_size + [False] * UNLABELLED_SEQUENCE_BATCH_SIZE
    assert tuple(merged_batch["images"].shape) == (number_sequences, unlabelled_frames, 3, smoke_image_size,
                                                   smoke_image_size)
    assert tuple(merged_batch["labels"].shape) == (batch_size, unlabelled_frames)
    assert torch.equal(merged_batch["labels"][:, :3], short_batch["labels"])
    assert (merged_batch["labels"][:, 3:] == IGNORED_LABEL_INDEX).all().item()
    assert torch.equal(merged_batch["sequence_mask"][batch_size:], unlabelled_batch["sequence_mask"])

    # On that batch the teacher classifies every sequence, then the unlabelled sequences only with
    # 'Distillation.unlabelled_images_only': the compared logits are those of the real frames of these sequences
    trainer.model.eval()
    prepared_batch = trainer.prepare_batch(batch=merged_batch)
    number_classes = len(trainer.list_class_names())
    for unlabelled_images_only, first_distilled_sequence in [(False, 0), (True, batch_size)]:
        trainer.distillation_configuration["unlabelled_images_only"] = unlabelled_images_only
        with torch.no_grad():
            model_outputs = trainer.forward_pass(batch=prepared_batch)
        batch_metrics = trainer.compute_batch_metrics(batch=prepared_batch, model_outputs=model_outputs)
        distilled_frames = prepared_batch["sequence_mask"][first_distilled_sequence:]
        assert not distilled_frames.all().item()
        assert tuple(model_outputs["class_logits"].shape) == (number_sequences, unlabelled_frames, number_classes)
        assert tuple(model_outputs["teacher_class_logits"].shape) == (int(distilled_frames.sum()), number_classes)
        assert torch.equal(model_outputs["distilled_class_logits"],
                           model_outputs["class_logits"][first_distilled_sequence:][distilled_frames])
        assert torch.isfinite(input=model_outputs["distillation_loss"]).item()
        assert 0.0 <= batch_metrics["teacher_agreement"].item() <= 1.0
        assert 0.0 <= batch_metrics["accuracy"].item() <= 1.0

    # The classification loss and the accuracy of the merged batch are those of its labelled sequences alone
    labelled_batch_alone = trainer.prepare_batch(batch=short_batch)
    with torch.no_grad():
        labelled_outputs = trainer.training_model(input_tensor=labelled_batch_alone["images"],
                                                  sequence_mask=labelled_batch_alone["sequence_mask"],
                                                  labels=labelled_batch_alone["labels"])
    labelled_accuracy = compute_frame_accuracy(predicted_labels=labelled_outputs["class_logits"].argmax(dim=-1),
                                               labels=labelled_batch_alone["labels"])
    assert model_outputs["classification_loss"].item() == pytest.approx(
        expected=labelled_outputs["classification_loss"].item(), abs=1e-4)
    assert batch_metrics["accuracy"].item() == pytest.approx(expected=labelled_accuracy.item())

    # Shuffled frames: the frame classes of the labelled sequences follow the frame order of their own sequences
    reversed_orders = torch.arange(end=unlabelled_frames, device=trainer.device).flip(dims=[0]).repeat(
        number_sequences, 1)
    with patch.object(target=trainer.data_augmenter, attribute="shuffle_frames",
                      return_value=(prepared_batch["images"], reversed_orders)):
        augmented_batch = trainer.augment_batch(batch=prepared_batch)
    assert torch.equal(augmented_batch["labels"], prepared_batch["labels"].flip(dims=[1]))
    assert torch.equal(augmented_batch["frame_orders"], reversed_orders)

    # Refusals of a teacher that cannot teach the student, and the sequence lengths a teacher accepts
    class_names = trainer.list_class_names()
    check_teacher_refusals(teacher_folder=teacher_folder, task="sequence_labelling", class_names=class_names,
                           data_configuration=trainer.data_configuration, temporary_directory=tmp_path)
    check_sequence_teacher_refusals(teacher_folder=teacher_folder, task="sequence_labelling",
                                    class_names=class_names, data_configuration=trainer.data_configuration,
                                    temporary_directory=tmp_path)


def check_tiling_teacher_refusals(teacher_folder: Path, class_names: List[str], data_configuration: Dict[str, Any],
                                  temporary_directory: Path) -> None:
    """
    Verifies the tiles a segmentation teacher may teach (load_distillation_teacher): a teacher trained on whole images
    is refused for a student trained on tiles, and a copy of it trained on tiles for a student trained on whole
    images, on tiles of another scale or on tiles of another size, while it teaches a student cutting its very tiles.

    Args:
        teacher_folder (Path): The run folder of the trained teacher, trained on whole images.
        class_names (List[str]): The class names of the teacher.
        data_configuration (Dict[str, Any]): The 'Data' section of a student trained on whole images the teacher can
            teach.
        temporary_directory (Path): The pytest temporary directory, receiving the copy of the teacher.
    """
    device = torch.device("cpu")
    teacher_configuration = yaml.safe_load(stream=(teacher_folder / RUN_CONFIGURATION_FILE_NAME).read_text())
    teacher_image_size = teacher_configuration["Data"]["image_settings"]["size"]
    student_image_size = data_configuration["image_settings"]["size"]
    assert teacher_image_size != student_image_size and not data_configuration["tiling"]["activated"]

    # Copy of the teacher saved as a run trained on tiles of half the scale
    tiled_teacher_folder = temporary_directory / "tiled_teacher"
    shutil.copytree(src=teacher_folder, dst=tiled_teacher_folder)
    teacher_configuration["Data"]["tiling"].update({"activated": True, "scale": 0.5, "overlap": 16})
    (tiled_teacher_folder / RUN_CONFIGURATION_FILE_NAME).write_text(data=yaml.safe_dump(data=teacher_configuration))

    # Students on whole images or on tiles, of the scale and of the size of the teacher tiles or of others
    student_data_configurations = {
        (tiling_activated, tiling_scale, image_size): {
            **data_configuration, "image_settings": {**data_configuration["image_settings"], "size": image_size},
            "tiling": {"activated": tiling_activated, "scale": tiling_scale, "overlap": 16}}
        for tiling_activated, tiling_scale, image_size in [
            (True, 1.0, student_image_size), (False, 1.0, student_image_size), (True, 1.0, teacher_image_size),
            (True, 0.5, student_image_size), (True, 0.5, teacher_image_size)]}
    for refused_folder, student_key, expected_message in [
            (teacher_folder, (True, 1.0, student_image_size), "both train on whole images, or both on tiles"),
            (tiled_teacher_folder, (False, 1.0, student_image_size), "both train on whole images, or both on tiles"),
            (tiled_teacher_folder, (True, 1.0, teacher_image_size), "with 'Data.tiling' both cut the same tiles"),
            (tiled_teacher_folder, (True, 0.5, student_image_size), "with 'Data.tiling' both cut the same tiles")]:
        with pytest.raises(expected_exception=ValueError, match=expected_message):
            load_distillation_teacher(
                distillation_configuration={"teacher_experiment_folder": str(refused_folder),
                                            "teacher_iteration": None, "teacher_averaged_weights": False},
                task="semantic_segmentation", class_names=class_names,
                data_configuration=student_data_configurations[student_key], device=device)

    # The same tiles: the teacher is loaded
    teacher_model, _, _ = load_distillation_teacher(
        distillation_configuration={"teacher_experiment_folder": str(tiled_teacher_folder), "teacher_iteration": None,
                                    "teacher_averaged_weights": False},
        task="semantic_segmentation", class_names=class_names,
        data_configuration=student_data_configurations[(True, 0.5, teacher_image_size)], device=device)
    assert not teacher_model.training
    shutil.rmtree(path=tiled_teacher_folder)


def test_segmentation_student_learns_from_its_teacher(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the distillation of a semantic segmenter: a teacher trained at twice the image size of the student
    teaches it with the validation images as images without labels. The student run name ends with the 'KD' section,
    every training batch holds the labelled images then the unlabelled ones, whose masks are wholly ignored, the
    teacher segments every one of them at its own input size, or the unlabelled ones only with
    'Distillation.unlabelled_images_only', the distillation loss compares the two models on every pixel of these
    images, the row of a pixel holding its class logits and those of the teacher brought back to the size of the
    student, the losses and the batch metrics of the labelled pixels are those of the labelled images alone, the
    distillation loss and the agreement with the teacher are tracked and finite, the loss weights follow
    'Distillation.weight', and the teacher keeps its weights. A teacher that cannot teach the student is refused, one
    cutting other tiles included.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainers.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    test_segmentation_trainer.create_smoke_dataset(dataset_folder=dataset_folder)
    image_size = test_segmentation_trainer.SMOKE_IMAGE_SIZE

    # Teacher run, at twice the image size, trained for one iteration
    (tmp_path / "teacher").mkdir()
    teacher_configuration_path = update_configuration(
        configuration_path=test_segmentation_trainer.write_smoke_configuration(
            temporary_directory=tmp_path / "teacher", dataset_folder=dataset_folder, number_iterations=1,
            section_settings={}, evaluation_settings={}),
        image_size=SEGMENTATION_TEACHER_IMAGE_SIZE, distillation_settings={})
    teacher_trainer = test_segmentation_trainer.build_trainer(configuration_path=teacher_configuration_path)
    assert teacher_trainer.teacher_model is None and not teacher_trainer.run_name.endswith("_KD")
    assert teacher_trainer.get_loss_weights() is None
    assert "teacher_agreement" not in teacher_trainer.get_tracked_metrics()
    teacher_trainer.run_training_loop()
    teacher_folder = teacher_trainer.experiment_folder

    # Student at the smoke image size, taught with the validation images, without their masks, as unlabelled images
    (tmp_path / "student").mkdir()
    student_configuration_path = update_configuration(
        configuration_path=test_segmentation_trainer.write_smoke_configuration(
            temporary_directory=tmp_path / "student", dataset_folder=dataset_folder, number_iterations=3,
            section_settings={}, evaluation_settings={}),
        image_size=image_size,
        distillation_settings={"teacher_experiment_folder": str(teacher_folder), "temperature": 2.0, "weight": 0.7,
                               "unlabelled_data_folder": str(dataset_folder / "validation" / "data"),
                               "unlabelled_batch_size": UNLABELLED_BATCH_SIZE})
    trainer = test_segmentation_trainer.build_trainer(configuration_path=student_configuration_path)
    assert trainer.run_name.endswith("_KD")
    assert trainer.teacher_image_size == SEGMENTATION_TEACHER_IMAGE_SIZE
    assert not trainer.teacher_model.training
    assert not any(parameter.requires_grad for parameter in trainer.teacher_model.parameters())
    assert trainer.get_loss_weights() == pytest.approx(expected={
        "segmentation_loss": 0.3, "distillation_loss": 0.7, "dice_loss": 1.0, "lovasz_loss": 1.0,
        "boundary_loss": 1.0, "deep_supervision_loss": 1.0})
    assert {"distillation_loss", "teacher_agreement"} <= set(trainer.get_tracked_metrics())
    teacher_state = read_state_dictionary(model=trainer.teacher_model)

    # Training with every distillation loss and every teacher input recorded
    teacher_inputs, distillation_records = [], []
    with patch.object(target=trainer.teacher_model, attribute="forward",
                      side_effect=partial(record_teacher_input, teacher_forward=trainer.teacher_model.forward,
                                          input_shapes=teacher_inputs)), \
            patch.object(target=base_trainer, attribute="compute_distillation_loss",
                         side_effect=partial(record_distillation_loss, records=distillation_records)):
        trainer.run_training_loop()

    # Training batches of 4 labelled and 2 unlabelled images, every pixel of which is compared with the teacher, and
    # validation batches of 4 labelled images, the teacher seeing every image at its own size
    batch_size = trainer.experiment_configuration["batch_size"]
    image_pixels = image_size * image_size
    distilled_pixel_counts = [pixel_count for pixel_count, _ in distillation_records]
    distillation_losses_values = [loss for _, loss in distillation_records]
    assert batch_size != UNLABELLED_BATCH_SIZE
    assert set(distilled_pixel_counts) == {(batch_size + UNLABELLED_BATCH_SIZE) * image_pixels,
                                           batch_size * image_pixels}
    assert distilled_pixel_counts.count((batch_size + UNLABELLED_BATCH_SIZE) * image_pixels) == 3
    assert [shape[0] * image_pixels for shape in teacher_inputs] == distilled_pixel_counts
    assert {shape[1:] for shape in teacher_inputs} == {(3, SEGMENTATION_TEACHER_IMAGE_SIZE,
                                                        SEGMENTATION_TEACHER_IMAGE_SIZE)}
    assert all(torch.isfinite(input=torch.tensor(data=value)) and value >= 0.0 for value in distillation_losses_values)
    assert any(value > 0.0 for value in distillation_losses_values)

    # The teacher keeps its weights, and the console names it with the unlabelled folder and the loss it weighs
    assert all(torch.equal(teacher_state[key], value.cpu())
               for key, value in trainer.teacher_model.state_dict().items())
    printed_output = capsys.readouterr().out
    assert "Distillation Teacher" in printed_output and "Unlabelled Data Folder" in printed_output
    assert "Distilled Images        : every image" in printed_output
    assert "distillation 0.7, ground truth cross entropy x 0.3" in printed_output
    assert f"{SEGMENTATION_TEACHER_IMAGE_SIZE} pixels" in printed_output

    # A merged batch: the labelled images first with their masks, then the unlabelled ones, every pixel ignored
    labelled_batch = next(iter(trainer.train_dataloader))
    merged_batch = trainer.merge_unlabelled_batch(batch=labelled_batch,
                                                  unlabelled_batch=next(iter(trainer.unlabelled_dataloader)))
    trainer.shutdown_loader_workers()
    number_images = batch_size + UNLABELLED_BATCH_SIZE
    assert merged_batch["labelled_mask"].tolist() == [True] * batch_size + [False] * UNLABELLED_BATCH_SIZE
    assert tuple(merged_batch["images"].shape) == (number_images, 3, image_size, image_size)
    assert merged_batch["masks"].dtype == labelled_batch["masks"].dtype
    assert torch.equal(merged_batch["masks"][:batch_size], labelled_batch["masks"])
    assert torch.all(merged_batch["masks"][batch_size:] == IGNORED_LABEL_INDEX)
    assert merged_batch["sample_identifiers"].shape[0] == number_images

    # On that batch the teacher segments every image, then the unlabelled images only with
    # 'Distillation.unlabelled_images_only': the row of a pixel holds its class logits, those of the teacher resized
    # to the size of the student. The augmentation keeps the mask telling the labelled images apart
    prepared_batch = trainer.prepare_batch(batch=merged_batch)
    augmented_batch = trainer.augment_batch(batch=prepared_batch)
    assert torch.equal(augmented_batch["labelled_mask"], prepared_batch["labelled_mask"])
    assert augmented_batch["masks"].shape == prepared_batch["masks"].shape
    assert torch.all(augmented_batch["masks"][batch_size:] == IGNORED_LABEL_INDEX)
    trainer.model.eval()
    for unlabelled_images_only, first_teacher_image in [(False, 0), (True, batch_size)]:
        trainer.distillation_configuration["unlabelled_images_only"] = unlabelled_images_only
        teacher_image_count = number_images - first_teacher_image
        with torch.no_grad():
            model_outputs = trainer.forward_pass(batch=prepared_batch)
            teacher_maps = trainer.teacher_model(input_tensor=trainer.resize_teacher_images(
                images=prepared_batch["images"][first_teacher_image:]))["class_logits"]
        batch_metrics = trainer.compute_batch_metrics(batch=prepared_batch, model_outputs=model_outputs)
        assert tuple(teacher_maps.shape[-2:]) == (SEGMENTATION_TEACHER_IMAGE_SIZE, SEGMENTATION_TEACHER_IMAGE_SIZE)
        resized_teacher_maps = torch.nn.functional.interpolate(
            input=teacher_maps.to(dtype=torch.float32), size=(image_size, image_size), mode="bilinear",
            align_corners=False, antialias=True)
        number_classes = model_outputs["class_logits"].shape[1]
        assert tuple(model_outputs["class_logits"].shape) == (number_images, number_classes, image_size, image_size)
        assert tuple(model_outputs["teacher_class_logits"].shape) == (teacher_image_count * image_pixels,
                                                                      number_classes)
        assert model_outputs["distilled_class_logits"].shape == model_outputs["teacher_class_logits"].shape
        student_rows = model_outputs["distilled_class_logits"].unflatten(
            dim=0, sizes=(teacher_image_count, image_size, image_size))
        teacher_rows = model_outputs["teacher_class_logits"].unflatten(
            dim=0, sizes=(teacher_image_count, image_size, image_size))
        for image_index, row_index, column_index in [(0, 0, 0), (teacher_image_count - 1, image_size - 1, 3),
                                                     (1, 5, image_size - 2)]:
            assert torch.equal(
                student_rows[image_index, row_index, column_index],
                model_outputs["class_logits"][first_teacher_image + image_index, :, row_index, column_index])
            assert torch.allclose(input=teacher_rows[image_index, row_index, column_index],
                                  other=resized_teacher_maps[image_index, :, row_index, column_index], atol=1e-5)
        assert 0.0 <= batch_metrics["teacher_agreement"].item() <= 1.0
        assert torch.isfinite(input=model_outputs["distillation_loss"])

    # The losses and the metrics of the labelled pixels are those of the labelled images alone, the model being in
    # evaluation mode so that the images of a batch do not change the features of the others
    with torch.no_grad():
        labelled_outputs = trainer.training_model(input_tensor=prepared_batch["images"][:batch_size],
                                                  masks=prepared_batch["masks"][:batch_size])
    labelled_metrics = trainer.compute_batch_metrics(
        batch={**prepared_batch, "masks": prepared_batch["masks"][:batch_size]},
        model_outputs={"class_logits": labelled_outputs["class_logits"]})
    ground_truth_loss_keys = [key for key in labelled_outputs if key.endswith("_loss")]
    assert "segmentation_loss" in ground_truth_loss_keys and "distillation_loss" not in ground_truth_loss_keys
    for loss_key in ground_truth_loss_keys:
        assert model_outputs[loss_key].item() == pytest.approx(expected=labelled_outputs[loss_key].item(), abs=1e-4)
    for metric_key in ["pixel_accuracy", "mean_iou"]:
        assert batch_metrics[metric_key].item() == pytest.approx(expected=labelled_metrics[metric_key].item())

    # Refusals of a teacher that cannot teach the student, and the tiles a teacher accepts
    class_names = trainer.list_class_names()
    check_teacher_refusals(teacher_folder=teacher_folder, task="semantic_segmentation", class_names=class_names,
                           data_configuration=trainer.data_configuration, temporary_directory=tmp_path)
    check_tiling_teacher_refusals(teacher_folder=teacher_folder, class_names=class_names,
                                  data_configuration=trainer.data_configuration, temporary_directory=tmp_path)
