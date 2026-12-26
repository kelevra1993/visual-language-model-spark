"""
Rebuilds a trained task model in evaluation mode from the configuration and checkpoint saved in its run folder,
choosing the model class from the task through model_registry.py. Used by the deployment exports and the evaluation
and inference scripts, and by the trainers of a knowledge distillation, which load the teacher run frozen
(load_distillation_teacher).
"""

import torch

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vision_training.configuration_processing.configuration_loader import (load_experiment_configuration,
                                                                           prepare_experiment_configuration)
from vision_training.configuration_processing.configuration_values import ConfigurationError
from vision_training.models.model_registry import MODEL_DTYPE, TASK_MODEL_CLASSES
from vision_training.models.model_transfer import read_source_class_names
from vision_training.models.task_model import TaskModel
from vision_training.trainers.checkpointing import EXPONENTIAL_MOVING_AVERAGE_STATE_KEY, get_checkpoint_path
from vision_training.trainers.weight_averaging import AVERAGED_MODEL_STATE_KEY
from vision_training.utilities.os_utilities import format_path_link

# Configuration file saved in every run folder, which rebuilds its model
RUN_CONFIGURATION_FILE_NAME = "training_configuration.yaml"


def load_trained_model(configuration_path: Path, checkpoint_path: Path, device: torch.device,
                       use_averaged_weights: bool) -> TaskModel:
    """
    Rebuilds a trained model from its saved training configuration and checkpoint, in evaluation mode, as the starting
    point of every evaluation, deployment and inference script. The model class is the one of the task saved in the
    configuration ('ExperimentConfiguration.task').

    Args:
        configuration_path (Path): The 'training_configuration.yaml' saved in the run folder.
        checkpoint_path (Path): The checkpoint file written by the trainer.
        device (torch.device): The device on which to load the model.
        use_averaged_weights (bool): True to load the moving average of the weights stored in the checkpoint
            (Optimization.exponential_moving_average) instead of the trained weights, e.g. to export them.

    Returns:
        TaskModel: The trained model in evaluation mode.

    Raises:
        ValueError: If the averaged weights are asked for a checkpoint saved without a moving average.
    """
    experiment_configuration, model_configuration = load_experiment_configuration(
        configuration_path=configuration_path)

    # Build the model of the task of the run, then load its trained weights
    model_class = TASK_MODEL_CLASSES[experiment_configuration["task"]]
    model = model_class(configuration=model_configuration, device=device, dtype=MODEL_DTYPE)
    checkpoint = torch.load(f=checkpoint_path, map_location=device, weights_only=True)
    if not use_averaged_weights:
        model.load_state_dict(state_dict=checkpoint["model_state"])
        return model.to(device=device).eval()

    # Averaged weights, stored only by the runs keeping a moving average of their weights
    if EXPONENTIAL_MOVING_AVERAGE_STATE_KEY not in checkpoint:
        raise ValueError(f"The checkpoint {checkpoint_path} has no moving average of the weights: it was saved by a "
                         f"run with Optimization.exponential_moving_average.activated False.")
    model.load_state_dict(state_dict=checkpoint[EXPONENTIAL_MOVING_AVERAGE_STATE_KEY][AVERAGED_MODEL_STATE_KEY])

    return model.to(device=device).eval()


def load_distillation_teacher(distillation_configuration: Dict[str, Any], task: str, class_names: Optional[List[str]],
                              data_configuration: Dict[str, Any],
                              device: torch.device) -> Tuple[TaskModel, Dict[str, Any], Path]:
    """
    Loads the teacher run of a knowledge distillation ('Distillation.teacher_experiment_folder'), whose predictions on
    the training samples the trainers of the tasks holding the 'Distillation' section make their student learn: the
    model of its saved configuration with the weights of its checkpoint, in evaluation mode (running batch statistics,
    no dropout) and frozen, so that it never changes during the training of the student. The teacher may have any
    architecture and image size, but it must be a run of the same task, predicting the same classes at the same
    indices (the class names recorded in its data.json), on images resized the same way
    ('Data.image_settings.keep_ratio'), so that the trainer can resize the augmented images of the student to its
    size. A teacher of the sequence tasks classifies the whole sequences of the student: one whose transformer
    learnt a position per frame ('TemporalModel.positional_embedding') must have been trained with sequences at least
    as long ('Data.sequence_settings.maximum_sequence_length'), the other temporal modules taking any length. A
    teacher of the semantic segmentation segments the images or the tiles of the student: both must train on whole
    images, or both on tiles ('Data.tiling.activated') of the same scale and size, a tile resized to another size
    showing the teacher its objects at another scale than the one it learnt.

    Args:
        distillation_configuration (Dict[str, Any]): The 'Distillation' section of the student, with its
            'teacher_experiment_folder', 'teacher_iteration' and 'teacher_averaged_weights'.
        task (str): The task of the student, 'ExperimentConfiguration.task'.
        class_names (Optional[List[str]]): The class names of the student in class index order
            (BaseTrainer.list_class_names), the background first for the detector.
        data_configuration (Dict[str, Any]): The 'Data' section of the student, with its image settings, for the
            sequence tasks its sequence settings and for the semantic segmentation its tiling settings.
        device (torch.device): The device of the student, on which the teacher runs.

    Returns:
        Tuple[TaskModel, Dict[str, Any], Path]: The frozen teacher in evaluation mode, its model configuration (its
            image settings giving the size of its input) and the checkpoint file it was loaded from.

    Raises:
        FileNotFoundError: If the teacher folder holds no saved configuration, or no checkpoint of the iteration.
        ValueError: If the configuration of the teacher cannot be loaded (a run written before a section it now
            needs, converted by scripts/configuration_processing/convert_fixed_settings.py), or if the teacher is a
            run of another task, predicts other classes, resizes its images another way, learnt the positions of
            fewer frames than the sequences of the student hold or cuts other tiles than the student.
    """
    teacher_folder = Path(distillation_configuration["teacher_experiment_folder"])
    configuration_path = teacher_folder / RUN_CONFIGURATION_FILE_NAME
    if not configuration_path.is_file():
        raise FileNotFoundError(f"The teacher run has no {RUN_CONFIGURATION_FILE_NAME}: "
                                f"'Distillation.teacher_experiment_folder' must be the folder of a trained run. "
                                f"{format_path_link(path=teacher_folder)}")

    # The saved configuration of the teacher, its problems named with the conversion of the runs written before a
    # section their task now requires
    try:
        teacher_experiment_configuration, teacher_model_configuration = prepare_experiment_configuration(
            configuration_path=configuration_path)
    except ConfigurationError as configuration_error:
        configuration_problems = " ".join(configuration_error.errors)
        raise ValueError(f"The configuration of the teacher run cannot be loaded ({configuration_problems}). "
                         f"A run written before a section its task now requires is converted by "
                         f"scripts/configuration_processing/convert_fixed_settings.py --run_roots <its parent folder> "
                         f"--write_files. {format_path_link(path=configuration_path)}") from configuration_error

    # The teacher predicts the classes of the student, at the same indices, on images resized the same way
    problems = []
    teacher_task = teacher_experiment_configuration["task"]
    if teacher_task != task:
        problems.append(f"the teacher is a run of the task {teacher_task!r}, the student of the task {task!r}")
    teacher_class_names = read_source_class_names(source_folder=teacher_folder)
    if teacher_class_names is None:
        problems.append("the teacher run has no class names in its data.json, so its classes cannot be compared")
    elif teacher_class_names != class_names:
        problems.append(f"the teacher predicts the classes {teacher_class_names}, the student {class_names}: both "
                        f"must hold the same classes in the same order")
    keep_ratio = data_configuration["image_settings"]["keep_ratio"]
    teacher_keep_ratio = teacher_model_configuration["Data"]["image_settings"]["keep_ratio"]
    if teacher_keep_ratio != keep_ratio:
        problems.append(f"the teacher has 'Data.image_settings.keep_ratio' {teacher_keep_ratio}, the student "
                        f"{keep_ratio}: the augmented images of the student are resized to the teacher input")

    # A teacher of the sequence tasks classifies the whole sequences of the student: its transformer with one
    # learnt position per frame places no frame beyond its own longest sequence, the other modules taking any length
    if teacher_task == task and "sequence_settings" in data_configuration:
        maximum_sequence_length = data_configuration["sequence_settings"]["maximum_sequence_length"]
        teacher_maximum_sequence_length = teacher_model_configuration["Data"]["sequence_settings"][
            "maximum_sequence_length"]
        teacher_temporal_configuration = teacher_model_configuration["TemporalModel"]
        if (teacher_temporal_configuration["type"] == "transformer" and
                teacher_temporal_configuration["positional_embedding"] and
                teacher_maximum_sequence_length < maximum_sequence_length):
            problems.append(f"the transformer of the teacher learnt the positions of {teacher_maximum_sequence_length} "
                            f"frames ('Data.sequence_settings.maximum_sequence_length' with "
                            f"'TemporalModel.positional_embedding'), the student reads sequences of up to "
                            f"{maximum_sequence_length} frames")

    # A teacher of the semantic segmentation sees the images of the student resized to its input, or its very tiles:
    # both train on whole images, or both on tiles of the same scale and size
    if teacher_task == task and "tiling" in data_configuration:
        tiling_configuration = data_configuration["tiling"]
        teacher_tiling_configuration = teacher_model_configuration["Data"]["tiling"]
        tile_size = data_configuration["image_settings"]["size"]
        teacher_tile_size = teacher_model_configuration["Data"]["image_settings"]["size"]
        if teacher_tiling_configuration["activated"] != tiling_configuration["activated"]:
            problems.append(f"the teacher has 'Data.tiling.activated' {teacher_tiling_configuration['activated']}, "
                            f"the student {tiling_configuration['activated']}: both train on whole images, or both "
                            f"on tiles")
        elif tiling_configuration["activated"] and (
                teacher_tiling_configuration["scale"] != tiling_configuration["scale"] or
                teacher_tile_size != tile_size):
            problems.append(f"the teacher cuts tiles of {teacher_tile_size} pixels at the scale "
                            f"{teacher_tiling_configuration['scale']:g} ('Data.image_settings.size' and "
                            f"'Data.tiling.scale'), the student tiles of {tile_size} pixels at the scale "
                            f"{tiling_configuration['scale']:g}: with 'Data.tiling' both cut the same tiles")
    if problems:
        raise ValueError(f"The teacher run cannot teach this run: {'; '.join(problems)}. "
                         f"{format_path_link(path=teacher_folder)}")

    # The weights of its checkpoint, frozen in evaluation mode
    checkpoint_path = get_checkpoint_path(experiment_folder=teacher_folder,
                                          iteration=distillation_configuration["teacher_iteration"])
    teacher = load_trained_model(configuration_path=configuration_path, checkpoint_path=checkpoint_path, device=device,
                                 use_averaged_weights=distillation_configuration["teacher_averaged_weights"])
    teacher.requires_grad_(requires_grad=False)
    return teacher, teacher_model_configuration, checkpoint_path
