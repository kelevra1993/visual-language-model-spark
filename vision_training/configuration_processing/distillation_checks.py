"""
Checks of the 'Distillation' section of the tasks taught by a trained teacher run (DISTILLATION_TASKS), the knowledge
distillation of that run into the trained student: the teacher run and its checkpoint, the temperature and the weight
of the distillation loss, the folder and batch size of the samples without labels (images, or sequences of frames for
the sequence tasks), the flag keeping the teacher on the samples without labels only, and for the object detection
and the instance segmentation (PSEUDO_LABEL_TASKS) the score from which a teacher detection becomes a box of an
unlabelled image, the lower score from which it is ignored, and the weights of the distillation of the boxes, of the
feature maps, of the region proposals and, for the instance segmentation, of the masks
(check_detection_distillation_settings). Run by the checks of every task holding the section
(classification_checks.py, detection_checks.py, sequence_checks.py, segmentation_checks.py); the teacher run itself is
only read when a training starts (load_distillation_teacher), so that a trained student can still be evaluated and
exported once its teacher is gone.
"""

from typing import Any, Dict, List

from vision_training.configuration_processing.configuration_values import (check_boolean_flags,
                                                                           check_positive_integers,
                                                                           check_probability_value,
                                                                           get_configuration_value, is_number)

# Tasks holding the 'Distillation' section
DISTILLATION_TASKS = ("classification", "object_detection", "instance_segmentation", "sequence_classification",
                      "sequence_labelling", "semantic_segmentation")

# Tasks whose teacher also gives the samples without labels their targets, the boxes of the object detection and the
# boxes and masks of the instance segmentation: they hold the scores of these targets and the weights of the box,
# feature and region proposal distillation (DETECTION_DISTILLATION_WEIGHT_KEYS), and their teacher may teach through
# them alone, with a distillation weight of 0; the teacher of the other tasks only classifies, and so teaches nothing
# with a distillation weight of 0
PSEUDO_LABEL_TASKS = ("object_detection", "instance_segmentation")

# Weights of the distillation losses the detection adds to the one of the sampled proposals, each 0 or more, 0 for
# none: the bounded regression of the boxes, the attention transfer of the feature maps and the objectness of the
# region proposals (DetectionTrainer.compute_distillation_outputs)
DETECTION_DISTILLATION_WEIGHT_KEYS = ("box_weight", "feature_weight", "proposal_weight")

# Tasks also distilling the masks of their positive proposals, with the weight of that loss, 0 or more, 0 for none
# (InstanceSegmentationTrainer.compute_distillation_outputs)
MASK_DISTILLATION_TASKS = ("instance_segmentation",)
MASK_DISTILLATION_WEIGHT_KEY = "mask_weight"


def check_distillation_configuration(model_configuration: Dict[str, Any], task: str) -> List[str]:
    """
    Verifies the 'Distillation' section of a configuration of one of the DISTILLATION_TASKS: the teacher run folder
    or null, its checkpoint iteration or null for the last one, the flag of its averaged weights, a temperature above
    0, a distillation weight within [0, 1] (above 0 for the tasks whose teacher only classifies, which would otherwise
    teach nothing), the folder of the samples without labels or null, which needs a teacher to label them, and their
    positive batch size, the boolean 'unlabelled_images_only', which needs the folder (the teacher then runs on the
    samples without labels only), and for the object detection and the instance segmentation their own settings
    (check_detection_distillation_settings).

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
    if not weight_errors and task not in PSEUDO_LABEL_TASKS and teacher_folder is not None and weight == 0:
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
    flag_errors = check_boolean_flags(configuration=model_configuration,
                                      key_paths=["Distillation.unlabelled_images_only"])
    errors += flag_errors
    unlabelled_images_only = get_configuration_value(configuration=model_configuration,
                                                     key_path="Distillation.unlabelled_images_only")
    if not flag_errors and unlabelled_images_only and teacher_folder is not None and unlabelled_folder is None:
        errors.append("'Distillation.unlabelled_data_folder' must be set when "
                      "'Distillation.unlabelled_images_only' is True: the teacher then only classifies the images "
                      "without labels.")

    # Scores of the teacher boxes and weights of the other distillation losses, the tasks with boxes only
    if task in PSEUDO_LABEL_TASKS:
        errors += check_detection_distillation_settings(model_configuration=model_configuration, task=task)
    return errors


def check_detection_distillation_settings(model_configuration: Dict[str, Any], task: str) -> List[str]:
    """
    Verifies the settings of the 'Distillation' section held by the object detection and the instance segmentation
    alone, after those shared by every task (check_distillation_configuration): the score within (0, 1] from which a
    teacher detection becomes a box of an unlabelled image, the lower score from which it is ignored instead of
    trained as background, null or above 0 and below the first one, and the weights of the box, feature and region
    proposal distillation, with the one of the mask distillation for the instance segmentation, each 0 or more. The
    box distillation compares the two detectors on the ground truth boxes of the labelled images, so it is refused
    with a teacher kept on the images without labels ('unlabelled_images_only'). A teacher without unlabelled images
    and with every weight at 0 is refused too, since it would teach nothing.

    Args:
        model_configuration (Dict[str, Any]): The processed model sections, with the 'Distillation' section.
        task (str): The task of the configuration, one of PSEUDO_LABEL_TASKS.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []

    # Score of the teacher detections kept as the boxes of the unlabelled images
    pseudo_label_score_threshold = get_configuration_value(
        configuration=model_configuration, key_path="Distillation.pseudo_label_score_threshold")
    score_is_valid = is_number(value=pseudo_label_score_threshold) and 0 < pseudo_label_score_threshold <= 1
    if not score_is_valid:
        errors.append(f"'Distillation.pseudo_label_score_threshold' must be a number within (0, 1], got "
                      f"{pseudo_label_score_threshold!r}.")

    # Lower score from which a teacher detection is ignored, below the score of the boxes
    ignore_score_threshold = get_configuration_value(
        configuration=model_configuration, key_path="Distillation.pseudo_label_ignore_score_threshold")
    if ignore_score_threshold is not None and (
            not is_number(value=ignore_score_threshold) or ignore_score_threshold <= 0 or
            (score_is_valid and ignore_score_threshold >= pseudo_label_score_threshold)):
        errors.append(f"'Distillation.pseudo_label_ignore_score_threshold' must be null or a number above 0 and below "
                      f"'Distillation.pseudo_label_score_threshold', got {ignore_score_threshold!r}.")

    # Weights of the distillation losses of the boxes, of the feature maps and of the region proposals, with the
    # one of the masks for the instance segmentation
    weight_keys = DETECTION_DISTILLATION_WEIGHT_KEYS + (
        (MASK_DISTILLATION_WEIGHT_KEY,) if task in MASK_DISTILLATION_TASKS else ())
    loss_weights = {weight_key: get_configuration_value(configuration=model_configuration,
                                                        key_path=f"Distillation.{weight_key}")
                    for weight_key in weight_keys}
    weight_errors = [f"'Distillation.{weight_key}' must be a number at or above 0, got {weight_value!r}."
                     for weight_key, weight_value in loss_weights.items()
                     if not is_number(value=weight_value) or weight_value < 0]
    errors += weight_errors
    if weight_errors:
        return errors

    # The box distillation needs the teacher on the labelled images, whose boxes are ground truth
    distillation_configuration = model_configuration["Distillation"]
    if loss_weights["box_weight"] > 0 and distillation_configuration["unlabelled_images_only"] is True:
        errors.append("'Distillation.box_weight' must be 0 when 'Distillation.unlabelled_images_only' is True: the box "
                      "distillation compares the two detectors on the ground truth boxes of the labelled images, "
                      "which the teacher then does not see.")

    # A teacher without unlabelled images and without any distillation loss teaches nothing
    if distillation_configuration["teacher_experiment_folder"] is not None and \
            distillation_configuration["unlabelled_data_folder"] is None and \
            distillation_configuration["weight"] == 0 and not any(loss_weights.values()):
        weight_names = [f"'Distillation.{weight_key}'" for weight_key in ("weight", *weight_keys)]
        errors.append(f"One of {', '.join(weight_names[:-1])} and {weight_names[-1]} must be above 0 when "
                      f"'Distillation.teacher_experiment_folder' is set without "
                      f"'Distillation.unlabelled_data_folder': the teacher would teach nothing.")
    return errors
