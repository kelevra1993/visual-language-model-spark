"""
Checks of the 'Distillation' section of the tasks taught by a trained teacher run (DISTILLATION_TASKS), the knowledge
distillation of that run into the trained student: the teacher run and its checkpoint, the temperature and the weight
of the distillation loss, the folder and batch size of the samples without labels (images, or sequences of frames for
the sequence tasks), for the tasks whose teacher only classifies (UNLABELLED_ONLY_TASKS) the flag keeping the teacher
on the samples without labels only, and for the object detection the score from which a teacher detection becomes a
box of an unlabelled image. Run by the checks of every task holding the section (classification_checks.py,
detection_checks.py, sequence_checks.py, segmentation_checks.py); the teacher run itself is only read when a training
starts (load_distillation_teacher), so that a trained student can still be evaluated and exported once its teacher is
gone.
"""

from typing import Any, Dict, List

from vision_training.configuration_processing.configuration_values import (check_boolean_flags,
                                                                           check_positive_integers,
                                                                           check_probability_value,
                                                                           get_configuration_value, is_number)

# Tasks holding the 'Distillation' section, the instance segmentation (which shares the detection checks) having none
DISTILLATION_TASKS = ("classification", "object_detection", "sequence_classification", "sequence_labelling",
                      "semantic_segmentation")

# Tasks whose teacher also gives the samples without labels their targets, the boxes of the object detection: they hold
# the score of these targets, and their teacher may teach through them alone, with a distillation weight of 0
PSEUDO_LABEL_TASKS = ("object_detection",)

# Tasks whose teacher only classifies, every sample of a training batch or its samples without labels only
# ('unlabelled_images_only'), and so teaches nothing with a distillation weight of 0
UNLABELLED_ONLY_TASKS = tuple(task for task in DISTILLATION_TASKS if task not in PSEUDO_LABEL_TASKS)


def check_distillation_configuration(model_configuration: Dict[str, Any], task: str) -> List[str]:
    """
    Verifies the 'Distillation' section of a configuration of one of the DISTILLATION_TASKS: the teacher run folder
    or null, its checkpoint iteration or null for the last one, the flag of its averaged weights, a temperature above
    0, a distillation weight within [0, 1] (above 0 for the tasks whose teacher only classifies, which would otherwise
    teach nothing), the folder of the samples without labels or null, which needs a teacher to label them, and their
    positive batch size, for the tasks whose teacher only classifies the boolean 'unlabelled_images_only', which needs
    the folder (the teacher then classifies the samples without labels only), and for the object detection the score
    within (0, 1] from which a teacher detection becomes a box of an unlabelled image.

    Args:
        model_configuration (Dict[str, Any]): The processed model sections, with the 'Distillation' section.
        task (str): The task of the configuration, one of DISTILLATION_TASKS.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []

    # Teacher run, read when the training starts, and its checkpoint
    teacher_folder = get_configuration_value(configuration=model_configuration,
                                             key_path="Distillation.teacher_experiment_folder")
    if teacher_folder is not None and not isinstance(teacher_folder, str):
        errors.append(f"'Distillation.teacher_experiment_folder' must be null or the path of a run folder, got "
                      f"{teacher_folder!r}.")
    teacher_iteration = get_configuration_value(configuration=model_configuration,
                                                key_path="Distillation.teacher_iteration")
    if teacher_iteration is not None:
        errors += check_positive_integers(configuration=model_configuration,
                                          key_paths=["Distillation.teacher_iteration"], allow_zero=False)
    errors += check_boolean_flags(configuration=model_configuration,
                                  key_paths=["Distillation.teacher_averaged_weights"])

    # Temperature softening both logits, and weight of the distillation loss against the ground truth loss
    temperature = get_configuration_value(configuration=model_configuration, key_path="Distillation.temperature")
    if not is_number(value=temperature) or temperature <= 0:
        errors.append(f"'Distillation.temperature' must be a number above 0, got {temperature!r}.")
    weight = get_configuration_value(configuration=model_configuration, key_path="Distillation.weight")
    weight_errors = check_probability_value(value=weight, key_path="Distillation.weight")
    errors += weight_errors
    if not weight_errors and task in UNLABELLED_ONLY_TASKS and teacher_folder is not None and weight == 0:
        errors.append("'Distillation.weight' must be above 0 when 'Distillation.teacher_experiment_folder' is set: the "
                      "student learns from its teacher through the distillation loss only.")

    # Samples without labels, labelled by the teacher, and their number in every training batch
    unlabelled_folder = get_configuration_value(configuration=model_configuration,
                                                key_path="Distillation.unlabelled_data_folder")
    if unlabelled_folder is not None and not isinstance(unlabelled_folder, str):
        errors.append(f"'Distillation.unlabelled_data_folder' must be null or the path of a folder of images, got "
                      f"{unlabelled_folder!r}.")
    elif unlabelled_folder is not None and teacher_folder is None:
        errors.append("'Distillation.unlabelled_data_folder' must be null when "
                      "'Distillation.teacher_experiment_folder' is null: the teacher gives the unlabelled images their "
                      "targets.")
    errors += check_positive_integers(configuration=model_configuration,
                                      key_paths=["Distillation.unlabelled_batch_size"], allow_zero=False)

    # Teacher on the samples without labels only, which then needs their folder
    if task in UNLABELLED_ONLY_TASKS:
        flag_errors = check_boolean_flags(configuration=model_configuration,
                                          key_paths=["Distillation.unlabelled_images_only"])
        errors += flag_errors
        unlabelled_images_only = get_configuration_value(configuration=model_configuration,
                                                         key_path="Distillation.unlabelled_images_only")
        if not flag_errors and unlabelled_images_only and teacher_folder is not None and unlabelled_folder is None:
            errors.append("'Distillation.unlabelled_data_folder' must be set when "
                          "'Distillation.unlabelled_images_only' is True: the teacher then only classifies the images "
                          "without labels.")

    # Score of the teacher detections kept as the boxes of the unlabelled images, object detection only
    if task in PSEUDO_LABEL_TASKS:
        pseudo_label_score_threshold = get_configuration_value(
            configuration=model_configuration, key_path="Distillation.pseudo_label_score_threshold")
        if not is_number(value=pseudo_label_score_threshold) or not 0 < pseudo_label_score_threshold <= 1:
            errors.append(f"'Distillation.pseudo_label_score_threshold' must be a number within (0, 1], got "
                          f"{pseudo_label_score_threshold!r}.")
    return errors
