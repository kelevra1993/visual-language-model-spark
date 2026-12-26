"""
Tests of the configuration checks of vision_training/configuration_processing/configuration_checker.py, run through
load_experiment_configuration: the configurations shipped for every task are accepted, while inconsistent settings
(detection, classification, sequence, comparison, segmentation, self-supervised, keypoint detection, normalization,
pretrained transfers with the initialisation of their new classes, optimization) and missing keys are rejected with
errors naming their path, the run name suffix being accepted null or made of letters, digits, '-' and '.' only, the
intermediate weight saving smaller than the evaluated weight saving, and the iteration counts converted by the loader
taken as integers when written in an integral scientific notation but refused when not integral (instead of being
truncated). The 'Distillation' section of the tasks holding it (the classification, the object detection, the
instance segmentation, the sequence classification, the sequence labelling and the semantic segmentation) is checked
(teacher, temperature, weight, unlabelled images and their batch size, teacher of the classifier on the unlabelled
images only, which needs their folder, or on every image, which does not, score of the teacher boxes, weight of the
mask distillation of the instance segmentation) and refused for the other tasks. The
augmentation types moving the image only are refused for the tasks with boxes, masks or keypoints, the
jigsaw refuses an image size that is not a multiple of its grid size, a setting removed from the repository is refused
alone, before the other checks, and so are the keys no code of the task reads (misspelled keys, a reverted setting, the
sections of other tasks), the sections keyed by names staying free. The keypoint definitions injected by the loader
from the training labels are checked too, and so is the label dictionary saved with a run, taken by the configuration
of its folder.
"""

import copy
import functools
import json
import pytest
import yaml

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from tests.fixtures.configuration_fixtures import get_gram_anchoring_settings
from vision_training.configuration_processing.common_checks import (PRETRAINED_COMPONENT_NAMES, REMOVED_SETTINGS,
                                                                    check_removed_settings)
from vision_training.configuration_processing.configuration_checker import TASK_CONFIGURATION_CHECKS
from vision_training.configuration_processing.configuration_keys import (ALL_TASKS, PRETRAINED_SECTION_TASKS,
                                                                         check_unknown_keys)
from vision_training.configuration_processing.configuration_loader import load_experiment_configuration
from vision_training.configuration_processing.detection_checks import check_detection_levels
from vision_training.configuration_processing.instance_segmentation_checks import (compute_level_stride,
                                                                                 compute_skip_stride)
from vision_training.configuration_processing.run_name import build_run_name
from vision_training.data.augmentations import SELF_SUPERVISED_AUGMENTATION_STRENGTHS, SUPERVISED_AUGMENTATION_STRENGTHS
from vision_training.data.label_mapping import write_run_label_dictionary
from vision_training.data.synthetic.create_synthetic_dataset import (KEYPOINT_CATEGORIES, build_keypoint_label_mapping,
                                                                     build_keypoint_labels)

EXAMPLE_CONFIGURATION_PATH = (Path(__file__).parents[2] / "vision_training" / "configurations" / "object_detection" /
                              "configuration_example.yaml")

# Folder of the configurations of every task, checked with a label mapping file written by the tests for the tasks
# whose mapping file only exists once their dataset is created
CONFIGURATIONS_FOLDER = Path(__file__).parents[2] / "vision_training" / "configurations"

# Label mapping file written by the tests: the categories 1 to 4 give the classes 0 to 3 of the classification and
# sequence tasks, or the classes 1 to 4 of the semantic segmentation, next to its background class 0
CLASSIFICATION_LABEL_MAPPING = {"1": 0, "2": 1, "3": 2, "4": 3}
SEGMENTATION_LABEL_MAPPING = {"1": 1, "2": 2, "3": 3, "4": 4}

# COCO person category written in the training labels of the keypoint example configuration: its 17 keypoint names and
# its 1-based skeleton, as in the COCO keypoint annotation files
COCO_PERSON_KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
                         "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
                         "right_knee", "left_ankle", "right_ankle"]
COCO_PERSON_SKELETON = [[16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
                        [8, 10], [9, 11], [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]


def write_modified_configuration(temporary_directory: Path, modify_function: Callable[[Dict[str, Any]], None]) -> Path:
    """
    Writes a copy of the example configuration, altered by the given function, so that each test can check how
    load_experiment_configuration reacts to one specific inconsistency.

    Args:
        temporary_directory (Path): The pytest temporary directory in which the configuration file is written.
        modify_function (Callable[[Dict[str, Any]], None]): Function altering the raw configuration in place.

    Returns:
        Path: The path of the written configuration file.
    """
    with open(EXAMPLE_CONFIGURATION_PATH, "r", encoding="utf-8") as file:
        configuration = yaml.safe_load(file)

    modified_configuration = copy.deepcopy(configuration)
    modify_function(configuration=modified_configuration)

    configuration_path = temporary_directory / "configuration.yaml"
    with open(configuration_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(modified_configuration, file)

    return configuration_path


def set_image_size(configuration: Dict[str, Any]) -> None:
    """
    Sets an image size that is not a multiple of 64, the 6 pooling layers of the detection backbone halving it.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Data"]["image_settings"]["size"] = 1000


def set_overlapping_thresholds(configuration: Dict[str, Any]) -> None:
    """
    Makes the background IoU range overlap the foreground IoU range.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["RegionProposal"]["background_iou_threshold"]["max"] = 0.6


def set_invalid_neck_settings(configuration: Dict[str, Any]) -> None:
    """
    Gives the neck an unknown type, no output channel and an unknown normalization, its 'pretrained' settings kept.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Neck"].update({"type": "bidirectional_pyramid", "output_channels": 0,
                                  "normalization": {"feature_map_normalization": "group"}})


def set_unknown_box_loss(configuration: Dict[str, Any]) -> None:
    """
    Gives the detector section a box loss the code does not compute.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Detector"]["box_loss"] = "iou"


def set_invalid_final_nms_settings(configuration: Dict[str, Any]) -> None:
    """
    Gives the final non-maximum suppression of the detector a criterion the code does not compute and a distance
    exponent of zero.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Detector"]["nms_criterion"] = "soft_nms"
    configuration["Detector"]["nms_distance_exponent"] = 0


def set_unknown_proposal_selection(configuration: Dict[str, Any]) -> None:
    """
    Gives the region proposal filter a selection the code does not run, per image instead of over all the levels or
    level by level.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["RegionProposal"]["proposal_selection"] = "per_image"


def set_infinite_nms_distance_exponent(configuration: Dict[str, Any]) -> None:
    """
    Turns DIoU-NMS on with an infinite exponent of its distance term, which would reduce it to the greedy NMS.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Detector"]["nms_criterion"] = "distance_iou"
    configuration["Detector"]["nms_distance_exponent"] = float("inf")


def set_invalid_detection_level_settings(configuration: Dict[str, Any]) -> None:
    """
    Gives the fifth detection level an anchor scale of zero, a negative aspect ratio, region proposal convolutions
    without channels, a pool size of zero and no fully connected layer, and the sixth level detection convolutions of
    60 channels with inception modules in the detection heads.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    level_configuration = configuration["DetectionLevels"]["5"]
    level_configuration["anchors"] = {"scales": [0, 64], "aspect_ratios": [-1.0]}
    level_configuration["region_proposal"]["convolutions"] = [2]
    level_configuration["detector"].update({"roi_align_pool_size": 0, "fully_connected": []})
    configuration["Detector"]["modules"]["inception"] = True
    configuration["DetectionLevels"]["6"]["detector"]["convolutions"] = [2, 60]


def remove_task_key(configuration: Dict[str, Any]) -> None:
    """
    Removes the task of the configuration, as in the configurations written before the task-aware configuration.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    del configuration["ExperimentConfiguration"]["task"]


def set_multiple_errors(configuration: Dict[str, Any]) -> None:
    """
    Introduces two unrelated inconsistencies at once.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Data"]["image_settings"]["size"] = 1000
    configuration["Detector"]["number_training_positives"] = 500


def remove_module_key(configuration: Dict[str, Any]) -> None:
    """
    Removes a required module flag from the Detector section.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    del configuration["Detector"]["modules"]["residual_nets"]


def lower_background_minimum(configuration: Dict[str, Any]) -> None:
    """
    Starts the background IoU range of the region proposals at 0.0, every anchor overlapping no object being sampled
    as background too.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["RegionProposal"]["background_iou_threshold"]["min"] = 0.0


def test_background_minimum_loads_without_warning(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the background IoU range of the shipped example, starting at 0.1 (kept by stage 2 of the detection
    benchmark, only the hard negatives being sampled), loads without error or warning, and so does a range starting at
    0.0.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    # The shipped configuration ignores the anchors overlapping no object, silently
    _, model_configuration = load_experiment_configuration(configuration_path=EXAMPLE_CONFIGURATION_PATH)
    assert model_configuration["RegionProposal"]["background_iou_threshold"]["min"] == 0.1
    assert "background_iou_threshold.min" not in capsys.readouterr().out

    # A minimum of 0.0, sampling every anchor overlapping no object as background, is accepted silently as well
    configuration_path = write_modified_configuration(temporary_directory=tmp_path,
                                                      modify_function=lower_background_minimum)
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["RegionProposal"]["background_iou_threshold"]["min"] == 0.0
    assert "background_iou_threshold.min" not in capsys.readouterr().out


def set_invalid_benchmark_speed(configuration: Dict[str, Any]) -> None:
    """
    Writes the switch of the speed benchmark diagnosis mode as text instead of a boolean.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["ExperimentConfiguration"]["diagnosis_modes"]["benchmark_speed"] = "yes"


def remove_benchmark_speed(configuration: Dict[str, Any]) -> None:
    """
    Removes the switch of the speed benchmark diagnosis mode, as in a configuration written before it.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    del configuration["ExperimentConfiguration"]["diagnosis_modes"]["benchmark_speed"]


def set_unknown_weight_initialization(configuration: Dict[str, Any]) -> None:
    """
    Asks for a weight initialisation the trainer does not know, the Xavier initialisation.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["Optimization"]["weight_initialization"] = "xavier"


def remove_weight_initialization(configuration: Dict[str, Any]) -> None:
    """
    Removes the weight initialisation, as in a configuration written before it.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    del configuration["Optimization"]["weight_initialization"]


def set_invalid_view_training_targets(configuration: Dict[str, Any]) -> None:
    """
    Writes the switch of the training target viewer of the detection tasks as text instead of a boolean.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["ExperimentConfiguration"]["diagnosis_modes"]["view_training_targets"] = "False"


def remove_view_training_targets(configuration: Dict[str, Any]) -> None:
    """
    Removes the switch of the training target viewer, as in a detection configuration written before it.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    del configuration["ExperimentConfiguration"]["diagnosis_modes"]["view_training_targets"]


def set_invalid_save_predictions(configuration: Dict[str, Any]) -> None:
    """
    Writes the switch of the predictions file of the object detection evaluation as text instead of a boolean.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["ExperimentConfiguration"]["evaluation"]["save_predictions"] = "True"


def remove_save_predictions(configuration: Dict[str, Any]) -> None:
    """
    Removes the switch of the predictions file, as in an object detection configuration written before it.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    del configuration["ExperimentConfiguration"]["evaluation"]["save_predictions"]


def share_the_detection_heads(configuration: Dict[str, Any]) -> None:
    """
    Shares one region proposal head and one detection head between the levels of the example configuration, which
    hold the same heads and 9 anchors per position each and read the 64 channels of the feature pyramid.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["RegionProposal"]["shared"] = True
    configuration["Detector"]["shared"] = True


def test_shared_detection_heads_are_accepted(tmp_path: Path) -> None:
    """
    Verifies that one region proposal head and one detection head shared by the levels pass the checks when every
    level holds the same heads and the same number of anchors per position and the neck gives every level the same
    channels.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path,
                                                      modify_function=share_the_detection_heads)
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["RegionProposal"]["shared"] is True and model_configuration["Detector"]["shared"] is True


def share_the_detection_heads_of_different_levels(configuration: Dict[str, Any]) -> None:
    """
    Shares the region proposal and detection heads between levels that cannot share them: level 7 with 6 anchors
    per position where levels 5 and 6 have 9, with a region proposal head and a detection head of one convolution
    where levels 5 and 6 have two, and, without the feature pyramid, block 5 of 64 channels where blocks 6 and 7 have
    128.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    share_the_detection_heads(configuration=configuration)
    level_configuration = configuration["DetectionLevels"]["7"]
    level_configuration["anchors"]["scales"] = [128, 256]
    level_configuration["region_proposal"]["convolutions"] = [1, 64]
    level_configuration["detector"]["convolutions"] = [1, 64]
    configuration["Neck"]["type"] = "none"
    configuration["Neck"]["pretrained"]["experiment_folder"] = None


def set_invalid_shared_detection_heads(configuration: Dict[str, Any]) -> None:
    """
    Sets the sharing of the region proposal and detection heads to strings instead of booleans.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["RegionProposal"]["shared"] = "yes"
    configuration["Detector"]["shared"] = "no"


def remove_shared_detection_head(configuration: Dict[str, Any]) -> None:
    """
    Removes the sharing of the detection heads, as in the detection files written before it.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    del configuration["Detector"]["shared"]


def set_invalid_loss_weights(configuration: Dict[str, Any]) -> None:
    """
    Sets a negative weight of the classification loss of the region proposals and writes the weight of the box loss of
    the detection heads as text.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["Optimization"]["loss_weights"].update({"region_proposal_classification_loss": -1.0,
                                                          "detection_regression_loss": "high"})


def activate_image_only_augmentation_types(configuration: Dict[str, Any]) -> None:
    """
    Turns on the perspective and the jigsaw of the data augmentation, which move the image only.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    for augmentation_type in ["random_perspective", "random_jigsaw"]:
        configuration["Data"]["data_augmentation"]["types"][augmentation_type]["activated"] = True


def set_invalid_distillation_settings(configuration: Dict[str, Any]) -> None:
    """
    Writes a number as the teacher folder, a teacher iteration 0, the teacher weights flag as text, a temperature 0, a
    distillation weight above 1, an unlabelled batch size 0 and a teacher box score 0.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["Distillation"].update({"teacher_experiment_folder": 5, "teacher_iteration": 0,
                                          "teacher_averaged_weights": "no", "temperature": 0, "weight": 1.5,
                                          "unlabelled_batch_size": 0, "pseudo_label_score_threshold": 0})


def give_unlabelled_images_without_teacher(configuration: Dict[str, Any]) -> None:
    """
    Gives a folder of images without labels to a run without teacher, which nothing would label.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["Distillation"].update({"teacher_experiment_folder": None, "unlabelled_data_folder": "/data/parcels"})


def set_invalid_detection_distillation_settings(configuration: Dict[str, Any]) -> None:
    """
    Writes, in the settings of the 'Distillation' section held by the object detection alone, a negative box
    distillation weight, a feature distillation weight as text, a region proposal distillation weight as a boolean,
    an ignore score above the score of the teacher boxes, and the flag of the teacher on the unlabelled images as text.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["Distillation"].update({"box_weight": -1, "feature_weight": "high", "proposal_weight": True,
                                          "pseudo_label_score_threshold": 0.7,
                                          "pseudo_label_ignore_score_threshold": 0.9,
                                          "unlabelled_images_only": "yes"})


def distil_boxes_without_teacher_on_labelled_images(configuration: Dict[str, Any]) -> None:
    """
    Asks for the box distillation, computed on the ground truth boxes of the labelled images, with a teacher kept on
    the images without labels.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["Distillation"].update({"teacher_experiment_folder": "/runs/teacher", "box_weight": 0.5,
                                          "unlabelled_data_folder": "/data/parcels", "unlabelled_images_only": True})


def keep_teacher_on_missing_unlabelled_images(configuration: Dict[str, Any]) -> None:
    """
    Keeps the teacher on the images without labels of a run that gives no folder of them.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["Distillation"].update({"teacher_experiment_folder": "/runs/teacher",
                                          "unlabelled_data_folder": None, "unlabelled_images_only": True})


def set_teacher_teaching_nothing(configuration: Dict[str, Any]) -> None:
    """
    Sets a teacher without images to label and with every distillation weight at 0, which would teach nothing.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["Distillation"].update({"teacher_experiment_folder": "/runs/teacher", "weight": 0, "box_weight": 0,
                                          "feature_weight": 0, "proposal_weight": 0, "unlabelled_data_folder": None})


def remove_box_distillation_weight(configuration: Dict[str, Any]) -> None:
    """
    Removes the box distillation weight, as in the detection files written before it and not converted.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    del configuration["Distillation"]["box_weight"]


def remove_distillation_section(configuration: Dict[str, Any]) -> None:
    """
    Removes the 'Distillation' section, as in the files written before the knowledge distillation and not converted.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    del configuration["Distillation"]


# Refusals of the perspective and the jigsaw by the tasks whose boxes, masks or keypoints cannot follow them
IMAGE_ONLY_TYPE_REFUSALS = [f"'Data.data_augmentation.types.{augmentation_type}.activated' must be False for this "
                            f"task: {augmentation_type} moves the image only, and its bounding boxes, masks or "
                            f"keypoints cannot follow it." for augmentation_type in ["random_perspective",
                                                                                     "random_jigsaw"]]


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (set_image_size, ["'Data.image_settings.size' (1000) must be a multiple of 64, 2 to the power of the 6 Backbone "
                      "pooling layers"]),
    (set_overlapping_thresholds, ["'RegionProposal.background_iou_threshold.max' (0.6) must be <="]),
    (set_invalid_neck_settings, ["'Neck.type' must be one of ['none', 'feature_pyramid', 'path_aggregation'], got "
                                 "'bidirectional_pyramid'.", "'Neck.output_channels'",
                                 "'Neck.normalization.feature_map_normalization' must be one of ['batch', 'layer', "
                                 "'none'], got 'group'."]),
    (set_unknown_box_loss, ["'Detector.box_loss' must be one of ['smooth_l1', 'complete_iou', 'l1'], got 'iou'."]),
    (set_invalid_final_nms_settings, ["'Detector.nms_criterion' must be one of ['iou', 'distance_iou'], got "
                                      "'soft_nms'.",
                                      "'Detector.nms_distance_exponent' must be a finite positive number, got 0."]),
    (set_infinite_nms_distance_exponent, ["'Detector.nms_distance_exponent' must be a finite positive number, got "
                                          "inf."]),
    (set_unknown_proposal_selection, ["'RegionProposal.proposal_selection' must be one of ['joint', 'per_level'], "
                                      "got 'per_image'."]),
    (set_invalid_detection_level_settings, ["'DetectionLevels.5.anchors.scales' must be integers within [1, 1024], "
                                            "got [0, 64].",
                                            "'DetectionLevels.5.anchors.aspect_ratios' must be positive numbers, "
                                            "got [-1.0].",
                                            "'DetectionLevels.5.region_proposal.convolutions' must be "
                                            "[number_layers, output_channels] with positive integers, got [2].",
                                            "'DetectionLevels.5.detector.roi_align_pool_size' must be an integer "
                                            ">= 1, got 0.",
                                            "'DetectionLevels.5.detector.fully_connected' must be a non-empty list "
                                            "of positive integers, got [].",
                                            "'DetectionLevels.6.detector.convolutions' has 60 output channels, "
                                            "inception modules require a multiple of 8."]),
    (set_multiple_errors, ["'Data.image_settings.size' (1000) must be a multiple of 64",
                           "'Detector.number_training_positives' (500) must be <="]),
    (set_invalid_loss_weights, ["'Optimization.loss_weights.region_proposal_classification_loss' must be a number "
                                ">= 0, got -1.0.",
                                "'Optimization.loss_weights.detection_regression_loss' must be a number >= 0, got "
                                "'high'."]),
    (activate_image_only_augmentation_types, IMAGE_ONLY_TYPE_REFUSALS),
    (set_invalid_benchmark_speed, ["'ExperimentConfiguration.diagnosis_modes.benchmark_speed' must be True or False, "
                                   "got 'yes'."]),
    (remove_benchmark_speed, ["Missing configuration key 'ExperimentConfiguration.diagnosis_modes.benchmark_speed'."]),
    (set_unknown_weight_initialization, ["'Optimization.weight_initialization' must be one of ['pytorch', 'he'], got "
                                         "'xavier'."]),
    (remove_weight_initialization, ["Missing configuration key 'Optimization.weight_initialization'."]),
    (set_invalid_view_training_targets, ["'ExperimentConfiguration.diagnosis_modes.view_training_targets' must be True "
                                         "or False, got 'False'."]),
    (remove_view_training_targets, ["Missing configuration key "
                                    "'ExperimentConfiguration.diagnosis_modes.view_training_targets'."]),
    (set_invalid_save_predictions, ["'ExperimentConfiguration.evaluation.save_predictions' must be True or False, "
                                    "got 'True'."]),
    (remove_save_predictions, ["Missing configuration key 'ExperimentConfiguration.evaluation.save_predictions'."]),
    (share_the_detection_heads_of_different_levels, [
        "'RegionProposal.shared' needs the same 'region_proposal' on every detection level, one head reading them all, "
        "got {'5': {'convolutions': [2, 64]}, '6': {'convolutions': [2, 64]}, '7': {'convolutions': [1, 64]}}.",
        "'RegionProposal.shared' needs the same channel count on every detection level, the backbone blocks read "
        "without a neck having {'5': 64, '6': 128, '7': 128} channels: set 'Neck.type' or give the blocks of the "
        "levels the same channels.",
        "'RegionProposal.shared' needs the same number of anchors per position (scales x aspect ratios) on every "
        "detection level, the outputs of the head, got {'5': 9, '6': 9, '7': 6}.",
        "'Detector.shared' needs the same 'detector' on every detection level, one head reading them all, got",
        "'Detector.shared' needs the same channel count on every detection level, the backbone blocks read without a "
        "neck having {'5': 64, '6': 128, '7': 128} channels"]),
    (set_invalid_shared_detection_heads, ["'RegionProposal.shared' must be True or False, got 'yes'.",
                                          "'Detector.shared' must be True or False, got 'no'."]),
    (remove_shared_detection_head, ["Missing configuration key 'Detector.shared'."]),
    (set_invalid_distillation_settings, [
        "'Distillation.teacher_experiment_folder' must be null or the path of a run folder, got 5.",
        "'Distillation.teacher_iteration' must be an integer >= 1, got 0.",
        "'Distillation.teacher_averaged_weights' must be True or False, got 'no'.",
        "'Distillation.temperature' must be a number above 0, got 0.",
        "'Distillation.weight' must be a probability within [0, 1], got 1.5.",
        "'Distillation.unlabelled_batch_size' must be an integer >= 1, got 0.",
        "'Distillation.pseudo_label_score_threshold' must be a number within (0, 1], got 0."]),
    (give_unlabelled_images_without_teacher, ["'Distillation.unlabelled_data_folder' must be null when "
                                              "'Distillation.teacher_experiment_folder' is null: the teacher gives "
                                              "the unlabelled images their targets."]),
    (set_invalid_detection_distillation_settings, [
        "'Distillation.unlabelled_images_only' must be True or False, got 'yes'.",
        "'Distillation.pseudo_label_ignore_score_threshold' must be null or a number above 0 and below "
        "'Distillation.pseudo_label_score_threshold', got 0.9.",
        "'Distillation.box_weight' must be a number at or above 0, got -1.",
        "'Distillation.feature_weight' must be a number at or above 0, got 'high'.",
        "'Distillation.proposal_weight' must be a number at or above 0, got True."]),
    (distil_boxes_without_teacher_on_labelled_images, [
        "'Distillation.box_weight' must be 0 when 'Distillation.unlabelled_images_only' is True: the box distillation "
        "compares the two detectors on the ground truth boxes of the labelled images, which the teacher then does "
        "not see."]),
    (keep_teacher_on_missing_unlabelled_images, [
        "'Distillation.unlabelled_data_folder' must be set when 'Distillation.unlabelled_images_only' is True: the "
        "teacher then only classifies the images without labels."]),
    (set_teacher_teaching_nothing, [
        "One of 'Distillation.weight', 'Distillation.box_weight', 'Distillation.feature_weight' and "
        "'Distillation.proposal_weight' must be above 0 when 'Distillation.teacher_experiment_folder' is set without "
        "'Distillation.unlabelled_data_folder': the teacher would teach nothing."]),
    (remove_box_distillation_weight, ["Missing configuration key 'Distillation.box_weight'."]),
    (remove_distillation_section, ["Missing configuration key 'Distillation.teacher_experiment_folder'."])])
def test_inconsistent_configuration_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                modify_function: Callable[[Dict[str, Any]], None],
                                                expected_messages: List[str]) -> None:
    """
    Verifies that each inconsistency stops the loading with a short message naming the faulty key, and that
    several inconsistencies are all printed at once.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path, modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    # Every expected problem must be printed, without any traceback
    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


def test_missing_configuration_key_is_reported_with_its_path(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that a key missing from the configuration is reported with its full dotted path.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path, modify_function=remove_module_key)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    assert "Missing configuration key 'Detector.modules.residual_nets'." in capsys.readouterr().out


@pytest.mark.parametrize(argnames=("run_name_suffix", "accepted"), argvalues=[(None, True), ("runs/v1", False)])
def test_run_name_suffix_is_checked(tmp_path: Path, capsys: pytest.CaptureFixture, run_name_suffix: Any,
                                    accepted: bool) -> None:
    """
    Verifies that the run name suffix is null or a non-empty string of letters, digits, '-' and '.', any other value
    being refused with its key, so that the suffix always stays one section of the run name ('_' separating the
    sections) and inside the experiment folder.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        run_name_suffix (Any): The run name suffix written in the configuration.
        accepted (bool): Whether the configuration must be accepted.
    """
    configuration = yaml.safe_load(stream=EXAMPLE_CONFIGURATION_PATH.read_text())
    configuration["ExperimentConfiguration"]["run_name_suffix"] = run_name_suffix
    configuration_path = tmp_path / "configuration.yaml"
    configuration_path.write_text(yaml.safe_dump(configuration))

    # An accepted suffix is loaded as written, a refused one stops the loading with the message of its key
    if accepted:
        experiment_configuration, _ = load_experiment_configuration(configuration_path=configuration_path)
        assert experiment_configuration["run_name_suffix"] == run_name_suffix
    else:
        with pytest.raises(expected_exception=SystemExit):
            load_experiment_configuration(configuration_path=configuration_path)
        assert (f"'ExperimentConfiguration.run_name_suffix' must be null or a non-empty string of letters, digits, "
                f"'-' and '.', got {run_name_suffix!r}.") in capsys.readouterr().out


@pytest.mark.parametrize(argnames=("intermediate_weight_saving_iterations", "expected_message"),
                         argvalues=[(5000, "'ExperimentConfiguration.intermediate_weight_saving_iterations' (5000) "
                                           "must be smaller than 'ExperimentConfiguration.weight_saving_iterations' "
                                           "(5000).")])
def test_intermediate_weight_saving_iterations_is_checked(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                          intermediate_weight_saving_iterations: int,
                                                          expected_message: Optional[str]) -> None:
    """
    Verifies that an intermediate weight saving not smaller than weight_saving_iterations (5000 here), so not more
    frequent than the evaluated checkpoints, is refused with its key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        intermediate_weight_saving_iterations (int): The value written in the configuration.
        expected_message (Optional[str]): The refusal message, None when the value must be accepted.
    """
    configuration = yaml.safe_load(stream=EXAMPLE_CONFIGURATION_PATH.read_text())
    configuration["ExperimentConfiguration"]["weight_saving_iterations"] = 5000
    configuration["ExperimentConfiguration"]["intermediate_weight_saving_iterations"] = \
        intermediate_weight_saving_iterations
    configuration_path = tmp_path / "configuration.yaml"
    configuration_path.write_text(yaml.safe_dump(configuration))

    # An accepted value is loaded as written, a refused one stops the loading with the message of its key
    if expected_message is None:
        experiment_configuration, _ = load_experiment_configuration(configuration_path=configuration_path)
        assert experiment_configuration["intermediate_weight_saving_iterations"] == \
            intermediate_weight_saving_iterations
    else:
        with pytest.raises(expected_exception=SystemExit):
            load_experiment_configuration(configuration_path=configuration_path)
        assert expected_message in capsys.readouterr().out


@pytest.mark.parametrize(argnames=("section_name", "key_name", "written_value", "expected_message"),
                         argvalues=[("ExperimentConfiguration", "number_iterations", 1000.7,
                                     "'ExperimentConfiguration.number_iterations' must be an integer >= 1, got "
                                     "1000.7."),
                                    ("Optimization", "warmup_iterations", "2.55e1",
                                     "'Optimization.warmup_iterations' must be an integer >= 0, got 25.5."),
                                    ("ExperimentConfiguration", "information_dump", True,
                                     "'ExperimentConfiguration.information_dump' must be an integer >= 1, got True.")])
def test_non_integer_count_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture, section_name: str,
                                      key_name: str, written_value: Any, expected_message: str) -> None:
    """
    Verifies that a count converted by the loader (the iteration counts of the experiment and of the schedule) that is
    not an integral number is refused with its key and value, instead of being truncated (1000.7 trained 1000
    iterations, the text 2.55e1 warmed up for 25) or turned into 1 (True).

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        section_name (str): The section holding the count.
        key_name (str): The key of the count in its section.
        written_value (Any): The value written in the configuration.
        expected_message (str): The refusal message naming the key and the value.
    """
    configuration = yaml.safe_load(stream=EXAMPLE_CONFIGURATION_PATH.read_text())
    configuration[section_name][key_name] = written_value
    configuration_path = tmp_path / "configuration.yaml"
    configuration_path.write_text(yaml.safe_dump(configuration))

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)
    assert expected_message in capsys.readouterr().out


def test_integral_scientific_notation_counts_are_accepted(tmp_path: Path) -> None:
    """
    Verifies that the counts written in scientific notation, as the configurations write their iteration totals, are
    loaded as the integers they denote: 1e10, which YAML reads as a text, and 4.0e3, which it reads as a float.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration = yaml.safe_load(stream=EXAMPLE_CONFIGURATION_PATH.read_text())
    configuration["ExperimentConfiguration"]["number_iterations"] = "1e10"
    configuration["Optimization"]["decay_iterations"] = 4.0e3
    configuration_path = tmp_path / "configuration.yaml"
    configuration_path.write_text(yaml.safe_dump(configuration))

    # Both counts reach the trainer as integers of the same value
    experiment_configuration, model_configuration = load_experiment_configuration(
        configuration_path=configuration_path)
    assert type(experiment_configuration["number_iterations"]) is int
    assert experiment_configuration["number_iterations"] == 10 ** 10
    assert type(model_configuration["Optimization"]["decay_iterations"]) is int
    assert model_configuration["Optimization"]["decay_iterations"] == 4000


@pytest.mark.parametrize(argnames=("evaluation_score_threshold", "inference_score_threshold", "expected_message"),
                         argvalues=[(0.3, 0.3, None),
                                    (0.5, 0.3, "'ExperimentConfiguration.evaluation.score_threshold' (0.5) must not "
                                               "exceed 'Detector.inference.score_threshold' (0.3)")])
def test_evaluation_score_threshold_above_the_deployment_one_is_refused(
        tmp_path: Path, capsys: pytest.CaptureFixture, evaluation_score_threshold: float,
        inference_score_threshold: float, expected_message: Optional[str]) -> None:
    """
    Verifies that the object detection refuses an evaluation score threshold above the deployment one, with both keys:
    the confusion matrix, error images and sample images keep the detections from the deployment threshold among those
    of the evaluation, so the detections between both thresholds, returned by the deployed detector, would be counted
    as missed objects; an evaluation threshold equal to the deployment one is accepted.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        evaluation_score_threshold (float): The 'ExperimentConfiguration.evaluation.score_threshold' written.
        inference_score_threshold (float): The 'Detector.inference.score_threshold' written.
        expected_message (Optional[str]): The start of the refusal message, None when the values must be accepted.
    """
    configuration = yaml.safe_load(stream=EXAMPLE_CONFIGURATION_PATH.read_text())
    configuration["ExperimentConfiguration"]["evaluation"]["score_threshold"] = evaluation_score_threshold
    configuration["Detector"]["inference"]["score_threshold"] = inference_score_threshold
    configuration_path = tmp_path / "configuration.yaml"
    configuration_path.write_text(yaml.safe_dump(configuration))

    # Accepted thresholds are loaded as written, refused ones stop the loading with the message naming both keys
    if expected_message is None:
        experiment_configuration, model_configuration = load_experiment_configuration(
            configuration_path=configuration_path)
        assert experiment_configuration["evaluation"]["score_threshold"] == evaluation_score_threshold
        assert model_configuration["Detector"]["inference"]["score_threshold"] == inference_score_threshold
    else:
        with pytest.raises(expected_exception=SystemExit):
            load_experiment_configuration(configuration_path=configuration_path)
        assert expected_message in capsys.readouterr().out


@pytest.mark.parametrize(argnames=("target_precision", "expected_message"), argvalues=[
    (None, None), (0.95, None), (1.5, "'ExperimentConfiguration.evaluation.target_precision' must be")])
def test_detection_target_precision_may_be_null(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                target_precision: Optional[float],
                                                expected_message: Optional[str]) -> None:
    """
    Verifies the target precision of the class thresholds of the object detection: null is accepted, for an evaluation
    without class thresholds where every class keeps 'Detector.inference.score_threshold', a probability is accepted
    and a value above 1 is refused.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        target_precision (Optional[float]): The 'ExperimentConfiguration.evaluation.target_precision' written.
        expected_message (Optional[str]): The start of the refusal message, None when the value must be accepted.
    """
    configuration = yaml.safe_load(stream=EXAMPLE_CONFIGURATION_PATH.read_text())
    configuration["ExperimentConfiguration"]["evaluation"]["target_precision"] = target_precision
    configuration_path = tmp_path / "configuration.yaml"
    configuration_path.write_text(yaml.safe_dump(configuration))

    # Accepted values are loaded as written, a refused one stops the loading with the message naming the key
    if expected_message is None:
        experiment_configuration, _ = load_experiment_configuration(configuration_path=configuration_path)
        assert experiment_configuration["evaluation"]["target_precision"] == target_precision
    else:
        with pytest.raises(expected_exception=SystemExit):
            load_experiment_configuration(configuration_path=configuration_path)
        assert expected_message in capsys.readouterr().out


def empty_detection_levels(configuration: Dict[str, Any]) -> None:
    """
    Removes every detection level.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["DetectionLevels"] = {}


def reverse_detection_levels(configuration: Dict[str, Any]) -> None:
    """
    Lists the detection levels from the coarsest to the finest one.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["DetectionLevels"] = dict(reversed(list(configuration["DetectionLevels"].items())))


@pytest.mark.parametrize(argnames=("modify_function", "expected_errors"), argvalues=[
    (empty_detection_levels, ["'DetectionLevels' must map at least one backbone block number to the settings of its "
                              "level, got {}."]),
    (reverse_detection_levels, ["'DetectionLevels' keys must be in increasing order, got ['7', '6', '5']."])])
def test_inconsistent_detection_levels_are_rejected(modify_function: Callable[[Dict[str, Any]], None],
                                                    expected_errors: List[str]) -> None:
    """
    Verifies the keys of the detection levels on the example configuration itself, since writing it back to a YAML
    file would sort its keys: at least one level must be given, the levels being in increasing order.

    Args:
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_errors (List[str]): The exact errors of the detection level checks.
    """
    configuration = yaml.safe_load(stream=EXAMPLE_CONFIGURATION_PATH.read_text())
    modify_function(configuration=configuration)
    assert check_detection_levels(model_configuration=configuration) == expected_errors


def test_missing_task_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that a configuration without task, written before the task-aware configuration, is rejected with the
    path of the missing key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path, modify_function=remove_task_key)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    assert "Missing configuration key 'ExperimentConfiguration.task'." in capsys.readouterr().out


def write_task_configuration(temporary_directory: Path, task_folder: str, configuration_name: str,
                             modify_function: Callable[[Dict[str, Any]], None] | None) -> Path:
    """
    Writes a copy of a configuration of a classification, sequence, semantic or instance segmentation task whose label
    mapping file (giving the classes 0 to 3, or 1 to 4 next to the background of the segmentations) is written in the
    temporary directory, the mapping files of the shipped configurations only existing once their datasets are
    created, then altered by the given function.

    Args:
        temporary_directory (Path): The pytest temporary directory receiving the configuration and the mapping file.
        task_folder (str): The folder of the configurations of the task, e.g. "classification", also selecting its
            label mapping.
        configuration_name (str): The file name of the configuration.
        modify_function (Callable[[Dict[str, Any]], None] | None): Function altering the raw configuration in place,
            or None to keep it.

    Returns:
        Path: The path of the written configuration file.
    """
    configuration = yaml.safe_load(stream=(CONFIGURATIONS_FOLDER / task_folder / configuration_name).read_text())
    mapping_path = temporary_directory / "label_mapping.json"
    label_mapping = SEGMENTATION_LABEL_MAPPING if task_folder in ["semantic_segmentation", "instance_segmentation"] \
        else CLASSIFICATION_LABEL_MAPPING
    mapping_path.write_text(data=json.dumps(obj=label_mapping))
    configuration["Data"]["label_mapping"]["mapping_file_path"] = str(mapping_path)
    if modify_function is not None:
        modify_function(configuration=configuration)

    configuration_path = temporary_directory / f"{task_folder}_configuration.yaml"
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))
    return configuration_path


def use_binary_labels(configuration: Dict[str, Any]) -> None:
    """
    Uses the binary label mapping, which only makes sense next to the background class of the object detector.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["Data"]["label_mapping"]["mode"] = "binary"


def set_invalid_head(configuration: Dict[str, Any]) -> None:
    """
    Sets an unknown pooling, a hidden layer without unit, a dropout of 1, and unknown output mode and class weighting.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["ClassificationHead"].update({"global_pooling": "median", "fully_connected": [0], "dropout_rate": 1.0,
                                                "output_mode": "multi", "class_weighting": "inverse"})


def list_invalid_target_precisions(configuration: Dict[str, Any]) -> None:
    """
    Gives a list of target precisions holding a precision above 1.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["ExperimentConfiguration"]["evaluation"]["target_precision"] = [0.99, 1.5]


def set_invalid_decorrelation(configuration: Dict[str, Any]) -> None:
    """
    Writes the decorrelation flag as a quoted string, with a weight of 0 and a hidden layer 0.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["ClassificationHead"]["decorrelation"] = {"activated": "yes", "weight": 0, "hidden_layer": 0}


def normalize_the_head_of_single_image_batches(configuration: Dict[str, Any]) -> None:
    """
    Normalizes the hidden layer of the head with the batch normalization, with batches of a single image.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["ExperimentConfiguration"]["batch_size"] = 1
    configuration["ClassificationHead"].update({"fully_connected": [64], "fully_connected_normalization": "batch"})


def decorrelate_single_image_batches(configuration: Dict[str, Any]) -> None:
    """
    Turns the decorrelation loss of the hidden features on, with batches of a single image and a layer-normalized head.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["ExperimentConfiguration"]["batch_size"] = 1
    configuration["ClassificationHead"].update({"fully_connected": [64], "fully_connected_normalization": "layer"})
    configuration["ClassificationHead"]["decorrelation"].update({"activated": True, "hidden_layer": 1})


@pytest.mark.parametrize(argnames="configuration_name", argvalues=["configuration_example.yaml"])
def test_classification_configurations_are_consistent(tmp_path: Path, configuration_name: str) -> None:
    """
    Verifies that the classification configurations shipped with the repository pass every consistency check, and
    that their label dictionary has no background class.

    Args:
        tmp_path (Path): The pytest temporary directory.
        configuration_name (str): The file name of the classification configuration.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="classification",
                                                  configuration_name=configuration_name, modify_function=None)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert experiment_configuration["task"] == "classification"
    assert model_configuration["Data"]["label_dictionary"] == {1: 0, 2: 1, 3: 2, 4: 3}


@pytest.mark.parametrize(argnames=("jigsaw_grid_size", "image_size", "jigsaw_activated", "refused_by_jigsaw", "loads"),
                         argvalues=[(3, 256, True, True, False)])
def test_jigsaw_image_size_is_checked(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch,
                                      jigsaw_grid_size: int, image_size: int, jigsaw_activated: bool,
                                      refused_by_jigsaw: bool, loads: bool) -> None:
    """
    Verifies that an activated random_jigsaw refuses a side of the network input that is not a multiple of its grid
    size, which would stop the training at its first batch, a grid of 3x3 pieces in both strength sets standing for a
    change of the hard-coded grid size.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture setting the grid size of both strength sets.
        jigsaw_grid_size (int): The grid size of random_jigsaw in both strength sets.
        image_size (int): The side of the network input, 'Data.image_settings.size'.
        jigsaw_activated (bool): Whether random_jigsaw is activated.
        refused_by_jigsaw (bool): Whether the jigsaw check must refuse the image size.
        loads (bool): Whether the configuration must load, an image of 1 pixel being refused by the size checks too.
    """
    monkeypatch.setitem(SUPERVISED_AUGMENTATION_STRENGTHS, "jigsaw_grid_size", jigsaw_grid_size)
    monkeypatch.setitem(SELF_SUPERVISED_AUGMENTATION_STRENGTHS, "jigsaw_grid_size", jigsaw_grid_size)
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="self_supervised",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=None)
    configuration = yaml.safe_load(stream=configuration_path.read_text())
    configuration["Data"]["image_settings"]["size"] = image_size
    configuration["Data"]["data_augmentation"]["types"]["random_jigsaw"]["activated"] = jigsaw_activated
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))

    # The configuration loads or stops, the message of the jigsaw being printed only for its refusal
    if loads:
        load_experiment_configuration(configuration_path=configuration_path)
    else:
        with pytest.raises(expected_exception=SystemExit):
            load_experiment_configuration(configuration_path=configuration_path)
    jigsaw_message = (f"'Data.image_settings.size' must be a multiple of {jigsaw_grid_size} when "
                      f"'Data.data_augmentation.types.random_jigsaw.activated' is True, the jigsaw cutting the image "
                      f"into {jigsaw_grid_size}x{jigsaw_grid_size} pieces of whole pixels, got {image_size}.")
    assert (jigsaw_message in capsys.readouterr().out) == refused_by_jigsaw


# Message of the image size check for the synthetic classification backbone of 6 blocks, 5 pooling layers without
# the last max pooling and 6 with it
POOLING_SIZE_MESSAGE = ("'Data.image_settings.size' ({image_size}) must be a multiple of {required_multiple}, 2 to the "
                        "power of the {number_pooling_layers} Backbone pooling layers, so that every feature map "
                        "entering a pooling is even, e.g. {nearest_sizes}.")


@pytest.mark.parametrize(argnames=("image_size", "last_max_pooling", "expected_messages"), argvalues=[
    (224, True, [POOLING_SIZE_MESSAGE.format(image_size=224, required_multiple=64, number_pooling_layers=6,
                                             nearest_sizes="192 or 256")])])
def test_image_size_must_keep_every_pooled_feature_map_even(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                            image_size: int, last_max_pooling: bool,
                                                            expected_messages: List[str]) -> None:
    """
    Verifies that the image size is refused, with the nearest valid sizes, when a feature map entering a max pooling of
    the Backbone is odd: the last max pooling adds a halving, which refuses the odd 7x7 map that 224 gives after the 5
    other poolings.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        image_size (int): The side of the network input, 'Data.image_settings.size'.
        last_max_pooling (bool): Whether the last block of the backbone of 6 blocks ends with a max pooling.
        expected_messages (List[str]): The messages of the size checks, empty when the configuration must load.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="classification",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=None)
    configuration = yaml.safe_load(stream=configuration_path.read_text())
    configuration["Data"]["image_settings"]["size"] = image_size
    configuration["Backbone"]["last_max_pooling"] = last_max_pooling
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))

    # An accepted size loads, a refused one stops the loading with every message of the size checks
    if not expected_messages:
        load_experiment_configuration(configuration_path=configuration_path)
        return
    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)
    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output


def keep_the_fixed_settings(configuration: Dict[str, Any]) -> None:
    """
    Keeps every setting removed from the configuration files for its fixed value (top-k, artifacts, resumption,
    diagnosis modes, mixed precision, gradient clipping norm, loaders, inception start, ConvNeXt blocks, batch
    normalization momentums), next to an unknown pooling of the classification head.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    experiment_configuration = configuration["ExperimentConfiguration"]
    experiment_configuration["evaluation"]["top_k"] = 5
    experiment_configuration["tracking"]["log_artifacts"] = True
    experiment_configuration["resume_training"] = True
    experiment_configuration["diagnosis_modes"].update({"verbose": False, "compute_model_size": True})
    configuration["Optimization"]["mixed_precision"] = True
    configuration["Optimization"]["gradient_clipping_norm"] = None
    configuration["Data"]["loading"] = {"number_workers": 4, "prefetch_batches": 2}
    configuration["Backbone"]["modules"].update({"inception_starting_block": 3, "convnext": False,
                                                 "drop_path_rate": 0.0})
    configuration["Backbone"]["normalization"]["batch_normalization_momentum"] = 0.1
    configuration["ClassificationHead"]["batch_normalization_momentum"] = 0.1
    configuration["ClassificationHead"]["global_pooling"] = "median"


def keep_the_fixed_head_settings(configuration: Dict[str, Any]) -> None:
    """
    Keeps the settings of the task heads removed from the configuration files for their fixed value, the batch
    normalization momentum of every head the configuration holds, and for the detection tasks the strict fallback
    assignment, the localisation loss betas, the box loss of the region proposal network and the anchors centred on
    the cell corners, and for the instance segmentation the mask scoring section turned off, next to an unknown
    optimizer.

    Args:
        configuration (Dict[str, Any]): The raw configuration of a task with heads, modified in place.
    """
    # Momentums written in a 'normalization' section or in the section of the head itself
    for section_name in ["RegionProposal", "Detector", "MaskHead", "HRNet"]:
        if section_name in configuration:
            configuration[section_name]["normalization"]["batch_normalization_momentum"] = 0.1
    for section_name in ["SegmentationDecoder", "ProjectionHead"]:
        if section_name in configuration:
            configuration[section_name]["batch_normalization_momentum"] = 0.1

    # Settings of the anchor assignment and of the box losses of the detection tasks
    if "RegionProposal" in configuration:
        configuration["RegionProposal"]["strict_fallback_assignment"] = False
        configuration["RegionProposal"]["localisation_loss_beta"] = "1/9"
        configuration["Detector"]["localisation_loss_beta"] = "1/9"
        configuration["RegionProposal"]["box_loss"] = "smooth_l1"
        configuration["RegionProposal"]["anchor_centres"] = "cell_corners"

    # Mask scoring section of the instance segmentation, removed with stage 8 of its benchmark
    if "MaskHead" in configuration:
        configuration["MaskHead"]["mask_scoring"] = {"activated": False, "convolutions": [4, 64],
                                                     "fully_connected": [256, 256]}
    configuration["Optimization"]["optimizer"] = "lion"


def keep_the_former_class_layers_name(configuration: Dict[str, Any]) -> None:
    """
    Writes the class layer flag of the segmentation decoder under its former name 'load_class_layers', as the files
    written before its renaming, next to an unknown optimizer.

    Args:
        configuration (Dict[str, Any]): The raw semantic segmentation configuration, modified in place.
    """
    pretrained_configuration = configuration["SegmentationDecoder"]["pretrained"]
    pretrained_configuration["load_class_layers"] = pretrained_configuration.pop("class_layers")
    configuration["Optimization"]["optimizer"] = "lion"


def keep_the_removed_methods(configuration: Dict[str, Any]) -> None:
    """
    Gives the projection head the blocks of a file written for SimCLR and Barlow Twins, next to those of the kept
    methods, with the SimCLR method, and an unknown optimizer.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"].update({"method": "simclr", "simclr": {"temperature": 0.2},
                                            "barlow_twins": {"off_diagonal_weight": 0.005}})
    configuration["Optimization"]["optimizer"] = "lion"


def keep_the_grouped_batches(configuration: Dict[str, Any]) -> None:
    """
    Gives the data section the grouped batches block of a file written before its removal, turned off, and an unknown
    optimizer.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["Data"]["grouped_batches"] = {"activated": False, "block_key": "camera", "images_per_block": 32,
                                                "batch_key": None}
    configuration["Optimization"]["optimizer"] = "lion"


@pytest.mark.parametrize(argnames=("task_folder", "modify_function", "removed_settings", "hidden_message"), argvalues=[
    ("classification", keep_the_fixed_settings,
     ["ExperimentConfiguration.evaluation.top_k", "ExperimentConfiguration.tracking.log_artifacts",
      "ExperimentConfiguration.resume_training", "ExperimentConfiguration.diagnosis_modes.compute_model_size",
      "ExperimentConfiguration.diagnosis_modes.verbose", "Optimization.mixed_precision",
      "Optimization.gradient_clipping_norm", "Data.loading", "Backbone.modules.inception_starting_block",
      "Backbone.modules.convnext", "Backbone.modules.drop_path_rate",
      "Backbone.normalization.batch_normalization_momentum",
      "ClassificationHead.batch_normalization_momentum"], "'ClassificationHead.global_pooling' must be one of"),
    ("instance_segmentation", keep_the_fixed_head_settings,
     ["RegionProposal.normalization.batch_normalization_momentum",
      "Detector.normalization.batch_normalization_momentum", "MaskHead.normalization.batch_normalization_momentum",
      "RegionProposal.strict_fallback_assignment", "RegionProposal.localisation_loss_beta",
      "Detector.localisation_loss_beta", "RegionProposal.box_loss", "RegionProposal.anchor_centres",
      "MaskHead.mask_scoring"],
     "'Optimization.optimizer' must be one of"),
    ("semantic_segmentation", keep_the_fixed_head_settings, ["SegmentationDecoder.batch_normalization_momentum"],
     "'Optimization.optimizer' must be one of"),
    ("semantic_segmentation", keep_the_former_class_layers_name, ["SegmentationDecoder.pretrained.load_class_layers"],
     "'Optimization.optimizer' must be one of"),
    ("self_supervised", keep_the_fixed_head_settings, ["ProjectionHead.batch_normalization_momentum"],
     "'Optimization.optimizer' must be one of"),
    ("self_supervised", keep_the_removed_methods,
     ["ProjectionHead.simclr", "ProjectionHead.barlow_twins"], "'Optimization.optimizer' must be one of"),
    ("self_supervised", keep_the_grouped_batches, ["Data.grouped_batches"],
     "'Optimization.optimizer' must be one of")])
def test_removed_settings_are_refused_alone(tmp_path: Path, capsys: pytest.CaptureFixture, task_folder: str,
                                            modify_function: Callable[[Dict[str, Any]], None],
                                            removed_settings: List[str], hidden_message: str) -> None:
    """
    Verifies that a configuration still holding settings removed from the repository (here the settings fixed in the
    code) is refused with a message naming every removed setting, what replaced it and that it must be deleted, and
    alone: the other checks do not run, so that the reason of the refusal is never hidden behind the keys the removed
    setting leaves missing.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        task_folder (str): The folder of the configurations of the task.
        modify_function (Callable[[Dict[str, Any]], None]): Function keeping the removed settings.
        removed_settings (List[str]): The key paths of the removed settings.
        hidden_message (str): A message of another check, which must not be printed.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder=task_folder,
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for removed_setting in removed_settings:
        replacement, _ = REMOVED_SETTINGS[removed_setting]
        assert (f"'{removed_setting}' was removed: {replacement}. Delete it from the configuration file."
                in printed_output)
    assert hidden_message not in printed_output and "Traceback" not in printed_output


def test_high_resolution_network_momentum_is_refused() -> None:
    """
    Verifies that the batch normalization momentum of the high resolution network of the keypoint detection, removed
    from the configuration files, is refused with what replaced it, checked on the sections directly since the
    synthetic keypoint configuration reads its labels before the checks.
    """
    errors = check_removed_settings(experiment_configuration={"task": "keypoint_detection"},
                                    model_configuration={"HRNet": {"normalization": {
                                        "feature_map_normalization": "batch", "batch_normalization_momentum": 0.1}}})
    replacement, _ = REMOVED_SETTINGS["HRNet.normalization.batch_normalization_momentum"]
    assert errors == [f"'HRNet.normalization.batch_normalization_momentum' was removed: {replacement}. Delete it from "
                      f"the configuration file."]


def misspell_and_add_unknown_keys(configuration: Dict[str, Any]) -> None:
    """
    Misspells the batch size and the pre-NMS count of the training proposals, and keeps the share of easy negatives of
    the region proposal network, a setting reverted from the code after stage 2b of the detection benchmark, next to
    an unknown optimizer.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    experiment_configuration = configuration["ExperimentConfiguration"]
    experiment_configuration["bach_size"] = experiment_configuration.pop("batch_size")
    training_proposals = configuration["RegionProposal"]["training"]
    training_proposals["pre_nms_proposal"] = training_proposals.pop("pre_nms_proposals")
    configuration["RegionProposal"]["easy_negative_fraction"] = 0.25
    configuration["Optimization"]["optimizer"] = "lion"


def test_unknown_keys_are_refused_alone_with_their_path(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the keys no code reads, two misspelled keys and a setting reverted from the code, are all refused in
    one error naming their paths, with the key a misspelled one was meant to be, instead of their values being silently
    ignored, and alone: neither the keys the misspellings leave missing nor the other checks are reported.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path,
                                                      modify_function=misspell_and_add_unknown_keys)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for key_path, suggestion in [("ExperimentConfiguration.bach_size", " (did you mean 'batch_size'?)"),
                                 ("RegionProposal.training.pre_nms_proposal", " (did you mean 'pre_nms_proposals'?)"),
                                 ("RegionProposal.easy_negative_fraction", "")]:
        assert (f"'{key_path}' is not a configuration key{suggestion}: no code reads it, so its value would be "
                f"ignored. Correct it or delete it from the configuration file.") in printed_output
    assert "Missing configuration key" not in printed_output
    assert "'Optimization.optimizer' must be one of" not in printed_output and "Traceback" not in printed_output


def add_sections_of_other_tasks(configuration: Dict[str, Any]) -> None:
    """
    Copies into the object detection configuration the classification head of the classifier, the tiles of the
    semantic segmentation and the mask head of a level of the instance segmentation.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    classification_configuration = yaml.safe_load(stream=(CONFIGURATIONS_FOLDER / "classification" /
                                                          "configuration_synthetic_shapes.yaml").read_text())
    configuration["ClassificationHead"] = classification_configuration["ClassificationHead"]
    configuration["Data"]["tiling"] = {"activated": False, "scale": 1.0, "overlap": 0.25}
    configuration["DetectionLevels"]["5"]["mask_head"] = {"roi_align_pool_size": 14, "convolutions": [4, 64]}


def test_keys_of_other_tasks_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that sections and keys read by other tasks only, copied into an object detection configuration, are
    refused with the tasks reading them, a whole section being named once rather than key by key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path,
                                                      modify_function=add_sections_of_other_tasks)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for key_path, reading_tasks in [("ClassificationHead", ["classification", "frame_selection",
                                                            "sequence_classification", "sequence_comparison",
                                                            "sequence_labelling"]),
                                    ("Data.tiling", ["semantic_segmentation"]),
                                    ("DetectionLevels.5.mask_head", ["instance_segmentation"])]:
        assert (f"'{key_path}' is not read by the task 'object_detection', only by {reading_tasks}: its value would "
                f"be ignored. Delete it from the configuration file.") in printed_output
    assert "'ClassificationHead.global_pooling'" not in printed_output and "Traceback" not in printed_output


def name_triangle_keypoint_sigmas(configuration: Dict[str, Any]) -> None:
    """
    Gives the evaluation sigmas of two keypoints of the triangle, a category and keypoints named by the training labels
    of the synthetic shapes.

    Args:
        configuration (Dict[str, Any]): The raw keypoint detection configuration, modified in place.
    """
    configuration["ExperimentConfiguration"]["evaluation"]["keypoint_sigmas"] = {"triangle": {"top": 0.03,
                                                                                              "bottom_left": 0.04}}


def test_sections_keyed_by_names_are_left_to_their_checks(tmp_path: Path) -> None:
    """
    Verifies that the sections whose keys are names checked by their task are not refused by the check of the unknown
    keys: the categories and keypoints of the keypoint sigmas, loaded as written, and the blocks of the backbone, the
    levels of the detector, the losses of the loss weights and the levels of the deep supervision of the decoder,
    while the keys inside a detection level are still checked.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    # Keypoint sigmas named after the categories and keypoints of the training labels
    configuration_path = write_keypoint_configuration(temporary_directory=tmp_path,
                                                      configuration_name="configuration_synthetic_shapes.yaml",
                                                      modify_function=name_triangle_keypoint_sigmas)
    experiment_configuration, _ = load_experiment_configuration(configuration_path=configuration_path)
    assert experiment_configuration["evaluation"]["keypoint_sigmas"] == {"triangle": {"top": 0.03,
                                                                                      "bottom_left": 0.04}}

    # Another block, level and loss name, the anchors of the new level misspelled
    detection_configuration = yaml.safe_load(stream=EXAMPLE_CONFIGURATION_PATH.read_text())
    detection_configuration["Backbone"]["convolutions"]["8"] = [2, 128]
    detection_configuration["DetectionLevels"]["4"] = copy.deepcopy(detection_configuration["DetectionLevels"]["5"])
    detection_configuration["DetectionLevels"]["4"]["anchor"] = detection_configuration["DetectionLevels"]["4"].pop(
        "anchors")
    detection_configuration["Optimization"]["loss_weights"]["any_loss_name"] = 1.0
    detection_experiment_configuration = detection_configuration.pop("ExperimentConfiguration")
    assert check_unknown_keys(experiment_configuration=detection_experiment_configuration,
                              model_configuration=detection_configuration) == [
        "'DetectionLevels.4.anchor' is not a configuration key (did you mean 'anchors'?): no code reads it, so its "
        "value would be ignored. Correct it or delete it from the configuration file."]

    # Decoder levels of the semantic segmentation keyed by their block numbers
    segmentation_configuration = yaml.safe_load(stream=(CONFIGURATIONS_FOLDER / "semantic_segmentation" /
                                                        "configuration_synthetic_shapes.yaml").read_text())
    segmentation_configuration["SegmentationDecoder"]["deep_supervision_weights"] = {"2": 0.5, "3": 0.25}
    segmentation_experiment_configuration = segmentation_configuration.pop("ExperimentConfiguration")
    assert check_unknown_keys(experiment_configuration=segmentation_experiment_configuration,
                              model_configuration=segmentation_configuration) == []


def test_known_keys_cover_every_task_and_transferable_section() -> None:
    """
    Verifies that the known keys of configuration_keys.py name exactly the tasks that can be trained and the sections
    whose 'pretrained' settings transfer a component, so that a task or a transferable section added to the checks is
    added to the known keys too.
    """
    assert sorted(ALL_TASKS) == sorted(TASK_CONFIGURATION_CHECKS)
    assert sorted(PRETRAINED_SECTION_TASKS) == sorted(PRETRAINED_COMPONENT_NAMES)


@pytest.mark.parametrize(argnames=("task_folder", "configuration_name"), argvalues=[
    ("sequence_classification", "configuration_synthetic_sequences.yaml")])
def test_sequence_tasks_keep_their_settings(tmp_path: Path, task_folder: str, configuration_name: str) -> None:
    """
    Verifies that the settings removed from the other tasks but still held by the sequence tasks, the sequence
    augmentation settings, load in their configurations, the number of candidate frames 'evaluation.top_k' being held
    by the frame selection only.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task_folder (str): The folder of the configurations of the task.
        configuration_name (str): The synthetic configuration of the task.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder=task_folder,
                                                  configuration_name=configuration_name, modify_function=None)

    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)

    augmentation_configuration = model_configuration["Data"]["data_augmentation"]
    assert "independent_frames" in augmentation_configuration and "shuffle_frames" in augmentation_configuration
    assert ("top_k" in experiment_configuration["evaluation"]) == (task_folder == "frame_selection")


def teach_without_distillation_weight(configuration: Dict[str, Any]) -> None:
    """
    Gives a teacher run to a classifier with a distillation weight of 0, which would learn nothing from it.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["Distillation"].update({"teacher_experiment_folder": "/runs/teacher", "weight": 0.0})


def teach_without_unlabelled_images(configuration: Dict[str, Any]) -> None:
    """
    Gives a teacher run on the images without labels only to a classifier without folder of such images, so that its
    teacher would teach nothing.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["Distillation"].update({"teacher_experiment_folder": "/runs/teacher", "weight": 0.5,
                                          "unlabelled_data_folder": None, "unlabelled_images_only": True})


def quote_unlabelled_images_only(configuration: Dict[str, Any]) -> None:
    """
    Writes the flag of the teacher on the images without labels only as a text, which Python would read as True.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["Distillation"]["unlabelled_images_only"] = "yes"


def teach_every_image_without_unlabelled_images(configuration: Dict[str, Any]) -> None:
    """
    Gives a teacher run on every image to a classifier without folder of images without labels, the teacher then
    classifying the labelled images.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["Distillation"].update({"teacher_experiment_folder": "/runs/teacher", "weight": 0.5,
                                          "unlabelled_data_folder": None, "unlabelled_images_only": False})


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (use_binary_labels, ["'Data.label_mapping.mode' must be 'multi_class' for the classification tasks"]),
    (set_invalid_head, ["'ClassificationHead.global_pooling' must be one of ['average', 'max', 'flatten'], got "
                        "'median'.",
                        "'ClassificationHead.fully_connected' must be a list of positive integers, got [0].",
                        "'ClassificationHead.dropout_rate' must be a number within [0, 1), got 1.0.",
                        "'ClassificationHead.output_mode' must be one of ['multi_class', 'multi_label']",
                        "'ClassificationHead.class_weighting' must be one of ['none', 'balanced']"]),
    (list_invalid_target_precisions, ["'ExperimentConfiguration.evaluation.target_precision[1]' must be a "
                                      "probability within [0, 1], got 1.5."]),
    (set_invalid_decorrelation, ["'ClassificationHead.decorrelation.activated' must be True or False, got 'yes'.",
                                 "'ClassificationHead.decorrelation.weight' must be a number > 0, got 0.",
                                 "'ClassificationHead.decorrelation.hidden_layer' must be an integer >= 1, got 0."]),
    (normalize_the_head_of_single_image_batches, ["'ExperimentConfiguration.batch_size' must be at least 2 with "
                                                  "'ClassificationHead.fully_connected_normalization' 'batch': the "
                                                  "batch normalization of the hidden layers needs the statistics of "
                                                  "several samples."]),
    (decorrelate_single_image_batches, ["'ExperimentConfiguration.batch_size' must be at least 2 when "
                                        "'ClassificationHead.decorrelation.activated' is True: the correlations of the "
                                        "decorrelated features are measured over the images of a batch."]),
    (teach_without_distillation_weight, ["'Distillation.weight' must be above 0 when "
                                         "'Distillation.teacher_experiment_folder' is set: the student learns from "
                                         "its teacher through the distillation loss only."]),
    (teach_without_unlabelled_images, ["'Distillation.unlabelled_data_folder' must be set when "
                                       "'Distillation.unlabelled_images_only' is True: the teacher then only "
                                       "classifies the images without labels."]),
    (quote_unlabelled_images_only, ["'Distillation.unlabelled_images_only' must be True or False, got 'yes'."])])
def test_inconsistent_classification_configuration_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                               modify_function: Callable[[Dict[str, Any]], None],
                                                               expected_messages: List[str]) -> None:
    """
    Verifies that every inconsistency of the classification sections stops the loading with a short message naming
    the faulty key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="classification",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


def flatten_final_feature_map(configuration: Dict[str, Any]) -> None:
    """
    Gives the classification head all the values of the final feature map instead of their average.

    Args:
        configuration (Dict[str, Any]): The raw configuration, modified in place.
    """
    configuration["ClassificationHead"]["global_pooling"] = "flatten"


def test_flattened_feature_map_is_accepted_for_classification(tmp_path: Path) -> None:
    """
    Verifies that the classification task accepts a head reading the flattened final feature map.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="classification",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=flatten_final_feature_map)
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["ClassificationHead"]["global_pooling"] == "flatten"


def test_teacher_on_every_image_is_accepted_without_unlabelled_images(tmp_path: Path) -> None:
    """
    Verifies that a classifier whose teacher classifies every image ('Distillation.unlabelled_images_only' False)
    needs no folder of images without labels, the teacher then classifying the labelled images.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="classification",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=teach_every_image_without_unlabelled_images)
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["Distillation"]["unlabelled_data_folder"] is None
    assert model_configuration["Distillation"]["unlabelled_images_only"] is False


def test_classification_classes_must_be_contiguous(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that a label mapping file whose class indices have a gap is rejected, the classifiers predicting the
    classes 0 to K-1.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="classification",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=None)
    (tmp_path / "label_mapping.json").write_text(data=json.dumps(obj={"1": 0, "2": 2}))

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    assert "indexed 0 to K-1 without gaps, got [0, 2]." in capsys.readouterr().out


def set_invalid_transformer_and_settings(configuration: Dict[str, Any]) -> None:
    """
    Uses a transformer whose model size is not a multiple of its heads, empty sequences and several classes per
    sequence.

    Args:
        configuration (Dict[str, Any]): The raw sequence configuration, modified in place.
    """
    configuration["TemporalModel"].update({"type": "transformer", "hidden_size": 100, "number_heads": 8})
    configuration["Data"]["sequence_settings"]["maximum_sequence_length"] = 0
    configuration["ClassificationHead"]["output_mode"] = "multi_label"


@pytest.mark.parametrize(argnames="configuration_name", argvalues=["configuration_example.yaml"])
def test_sequence_classification_configurations_are_consistent(tmp_path: Path, configuration_name: str) -> None:
    """
    Verifies that the sequence classification configurations shipped with the repository pass every consistency
    check.

    Args:
        tmp_path (Path): The pytest temporary directory.
        configuration_name (str): The file name of the sequence classification configuration.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="sequence_classification",
                                                  configuration_name=configuration_name, modify_function=None)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert experiment_configuration["task"] == "sequence_classification"
    assert model_configuration["Data"]["label_dictionary"] == {1: 0, 2: 1, 3: 2, 4: 3}


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (set_invalid_transformer_and_settings, ["'TemporalModel.hidden_size' (100) must be a multiple of "
                                            "'TemporalModel.number_heads' (8) for the transformer.",
                                            "'Data.sequence_settings.maximum_sequence_length' must be an integer >= "
                                            "1",
                                            "'ClassificationHead.output_mode' must be 'multi_class' for the sequence "
                                            "tasks"]),
    (teach_without_distillation_weight, ["'Distillation.weight' must be above 0 when "
                                         "'Distillation.teacher_experiment_folder' is set: the student learns from "
                                         "its teacher through the distillation loss only."]),
    (teach_without_unlabelled_images, ["'Distillation.unlabelled_data_folder' must be set when "
                                       "'Distillation.unlabelled_images_only' is True: the teacher then only "
                                       "classifies the images without labels."]),
    (quote_unlabelled_images_only, ["'Distillation.unlabelled_images_only' must be True or False, got 'yes'."])])
def test_inconsistent_sequence_classification_configuration_is_rejected(
        tmp_path: Path, capsys: pytest.CaptureFixture, modify_function: Callable[[Dict[str, Any]], None],
        expected_messages: List[str]) -> None:
    """
    Verifies that every inconsistency of the sequence sections, and of the 'Distillation' section of the sequence
    classification, stops the loading with a short message naming the faulty key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="sequence_classification",
                                                  configuration_name="configuration_synthetic_sequences.yaml",
                                                  modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


def use_pooling_for_labelling(configuration: Dict[str, Any]) -> None:
    """
    Uses an order-blind pooling, which summarises a whole sequence, for the sequence labelling task.

    Args:
        configuration (Dict[str, Any]): The raw sequence labelling configuration, modified in place.
    """
    configuration["TemporalModel"]["type"] = "mean_pooling"


@pytest.mark.parametrize(argnames="configuration_name", argvalues=["configuration_example.yaml"])
def test_sequence_labelling_configurations_are_consistent(tmp_path: Path, configuration_name: str) -> None:
    """
    Verifies that the sequence labelling configurations shipped with the repository pass every consistency check,
    the example one with a bidirectional LSTM.

    Args:
        tmp_path (Path): The pytest temporary directory.
        configuration_name (str): The file name of the sequence labelling configuration.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="sequence_labelling",
                                                  configuration_name=configuration_name, modify_function=None)
    experiment_configuration, _ = load_experiment_configuration(configuration_path=configuration_path)
    assert experiment_configuration["task"] == "sequence_labelling"


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (use_pooling_for_labelling, ["'TemporalModel.type' must be one of ['gru', 'lstm', 'transformer', "
                                 "'temporal_convolution'] for this task, got 'mean_pooling'."]),
    (teach_without_distillation_weight, ["'Distillation.weight' must be above 0 when "
                                         "'Distillation.teacher_experiment_folder' is set: the student learns from "
                                         "its teacher through the distillation loss only."]),
    (teach_without_unlabelled_images, ["'Distillation.unlabelled_data_folder' must be set when "
                                       "'Distillation.unlabelled_images_only' is True: the teacher then only "
                                       "classifies the images without labels."]),
    (quote_unlabelled_images_only, ["'Distillation.unlabelled_images_only' must be True or False, got 'yes'."])])
def test_inconsistent_sequence_labelling_configuration_is_rejected(
        tmp_path: Path, capsys: pytest.CaptureFixture, modify_function: Callable[[Dict[str, Any]], None],
        expected_messages: List[str]) -> None:
    """
    Verifies that the temporal modules unable to keep one vector per frame are rejected for the sequence labelling
    task, without rejecting the causal flag itself, and that every inconsistency of its 'Distillation' section stops
    the loading with a short message naming the faulty key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="sequence_labelling",
                                                  configuration_name="configuration_synthetic_sequences.yaml",
                                                  modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "'TemporalModel.causal' must be False" not in printed_output


def use_causal_transformer(configuration: Dict[str, Any]) -> None:
    """
    Turns the temporal module into a causal transformer reading the frames forwards only, the online setting of the
    sequence labelling task in which every frame only sees the earlier frames, which no shipped sequence labelling
    configuration holds since the example one uses a bidirectional LSTM.

    Args:
        configuration (Dict[str, Any]): The raw sequence labelling configuration, modified in place.
    """
    configuration["TemporalModel"].update({"type": "transformer", "causal": True, "bidirectional": False})


def test_causal_transformer_is_accepted_for_sequence_labelling(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that a sequence labelling (M2M) configuration with a causal, unidirectional transformer passes the loader
    and every consistency check, the many to many task being the only one allowed causal modules, and that the same
    configuration made bidirectional is refused, a causal module never reading the sequence backwards.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    # The causal transformer built from the example configuration is loaded without any consistency error
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="sequence_labelling",
                                                  configuration_name="configuration_example.yaml",
                                                  modify_function=use_causal_transformer)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert experiment_configuration["task"] == "sequence_labelling"
    assert {key: model_configuration["TemporalModel"][key] for key in ["type", "causal", "bidirectional"]} == \
        {"type": "transformer", "causal": True, "bidirectional": False}
    assert "'TemporalModel." not in capsys.readouterr().out

    # The same configuration reading the sequence both ways is refused with the message of the causal flag
    configuration = yaml.safe_load(stream=configuration_path.read_text())
    configuration["TemporalModel"]["bidirectional"] = True
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))
    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)
    assert ("'TemporalModel.bidirectional' must be False when 'TemporalModel.causal' is True"
            in capsys.readouterr().out)


@pytest.mark.parametrize(argnames=("task_folder", "temporal_settings", "refused"), argvalues=[
    ("sequence_labelling", {"type": "transformer", "causal": True, "bidirectional": False}, True),
    ("sequence_labelling", {"type": "gru", "causal": False, "bidirectional": False}, True),
    ("frame_selection", {"type": "temporal_convolution", "causal": True, "bidirectional": False}, True),
    ("frame_selection", {"type": "lstm", "causal": False, "bidirectional": False}, True),
    ("sequence_labelling", {"type": "lstm", "causal": False, "bidirectional": True}, False),
    ("frame_selection", {"type": "transformer", "causal": False, "bidirectional": False}, False),
    ("sequence_classification", {"type": "gru", "causal": False, "bidirectional": False}, False)])
def test_causal_temporal_module_refuses_the_sequence_normalization(
        tmp_path: Path, capsys: pytest.CaptureFixture, task_folder: str, temporal_settings: Dict[str, Any],
        refused: bool) -> None:
    """
    Verifies that the sequence labelling and frame selection refuse a causal temporal module (the causal flag, or a GRU
    or LSTM reading the frames forwards only) with the sequence normalization of the backbone, whose statistics come
    from every frame of the sequence, so that a model meant for live streams never sees the frames after a frame,
    while the modules seeing the whole sequence, and the sequence classification summarising it, keep this
    normalization.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        task_folder (str): The folder of the configurations of the task.
        temporal_settings (Dict[str, Any]): The type and direction flags given to the temporal module.
        refused (bool): Whether the configuration must be refused.
    """
    # The example configuration of the task with the temporal module of the case and the sequence normalization
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder=task_folder,
                                                  configuration_name="configuration_example.yaml",
                                                  modify_function=None)
    configuration = yaml.safe_load(stream=configuration_path.read_text())
    configuration["TemporalModel"].update(temporal_settings)
    configuration["Backbone"]["normalization"]["feature_map_normalization"] = "sequence"
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))
    expected_message = ("'Backbone.normalization.feature_map_normalization' cannot be 'sequence' with a causal "
                        "temporal module")

    # A causal module stops the loading with the message of the normalization, the others load without it
    if refused:
        with pytest.raises(expected_exception=SystemExit):
            load_experiment_configuration(configuration_path=configuration_path)
        assert expected_message in capsys.readouterr().out
    else:
        _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
        assert model_configuration["Backbone"]["normalization"]["feature_map_normalization"] == "sequence"
        assert expected_message not in capsys.readouterr().out


@pytest.mark.parametrize(argnames="configuration_name", argvalues=["configuration_example.yaml"])
def test_frame_selection_configurations_are_consistent(tmp_path: Path, configuration_name: str) -> None:
    """
    Verifies that the frame selection configurations shipped with the repository pass every consistency check, their
    sequence settings holding the maximum sequence length only.

    Args:
        tmp_path (Path): The pytest temporary directory.
        configuration_name (str): The file name of the frame selection configuration.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="frame_selection",
                                                  configuration_name=configuration_name, modify_function=None)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert experiment_configuration["task"] == "frame_selection"
    assert sorted(model_configuration["Data"]["sequence_settings"]) == ["maximum_sequence_length"]


def set_invalid_selection(configuration: Dict[str, Any]) -> None:
    """
    Gives every setting of the 'Selection' section an invalid value.

    Args:
        configuration (Dict[str, Any]): The raw frame selection configuration, modified in place.
    """
    configuration["Selection"] = {"unselected_category": " ", "decoding": "beam", "frames_per_class": 0,
                                  "selection_loss_weight": -1.0}


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (set_invalid_selection, ["'Selection.unselected_category' must be the non-empty name of a manifest category, "
                             "got ' '.", "'Selection.decoding' must be one of ['hungarian', 'greedy'], got 'beam'.",
                             "'Selection.frames_per_class' must be", "'Selection.selection_loss_weight' must be a "
                             "number >= 0, got -1.0."])])
def test_inconsistent_frame_selection_configuration_is_rejected(
        tmp_path: Path, capsys: pytest.CaptureFixture, modify_function: Callable[[Dict[str, Any]], None],
        expected_messages: List[str]) -> None:
    """
    Verifies that an invalid 'Selection' section stops the loading of a frame selection configuration with a short
    message naming every faulty key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="frame_selection",
                                                  configuration_name="configuration_synthetic_sequences.yaml",
                                                  modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


def set_unknown_fusion(configuration: Dict[str, Any]) -> None:
    """
    Uses a fusion of the members that does not exist, with a dropout of 1.

    Args:
        configuration (Dict[str, Any]): The raw sequence comparison configuration, modified in place.
    """
    configuration["Fusion"].update({"type": "sum", "dropout_rate": 1.0})


def remove_maximum_sequence_length(configuration: Dict[str, Any]) -> None:
    """
    Removes the maximum sequence length from the sequence settings.

    Args:
        configuration (Dict[str, Any]): The raw sequence configuration, modified in place.
    """
    del configuration["Data"]["sequence_settings"]["maximum_sequence_length"]


@pytest.mark.parametrize(argnames="configuration_name", argvalues=["configuration_example.yaml"])
def test_sequence_comparison_configurations_are_consistent(tmp_path: Path, configuration_name: str) -> None:
    """
    Verifies that the sequence comparison configurations shipped with the repository pass every consistency check,
    their sequence settings holding the maximum sequence length only.

    Args:
        tmp_path (Path): The pytest temporary directory.
        configuration_name (str): The file name of the sequence comparison configuration.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="sequence_comparison",
                                                  configuration_name=configuration_name, modify_function=None)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert experiment_configuration["task"] == "sequence_comparison"
    assert sorted(model_configuration["Data"]["sequence_settings"]) == ["maximum_sequence_length"]


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (set_unknown_fusion, ["'Fusion.type' must be one of ['concatenation', 'difference', 'cross_attention'], got "
                          "'sum'.", "'Fusion.dropout_rate' must be a number within [0, 1), got 1.0."])])
def test_inconsistent_sequence_comparison_configuration_is_rejected(
        tmp_path: Path, capsys: pytest.CaptureFixture, modify_function: Callable[[Dict[str, Any]], None],
        expected_messages: List[str]) -> None:
    """
    Verifies that an inconsistent fusion of the members stops the loading of a sequence comparison configuration with
    a short message naming the faulty key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="sequence_comparison",
                                                  configuration_name="configuration_synthetic_pairs.yaml",
                                                  modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


@pytest.mark.parametrize(argnames=("task_folder", "configuration_name"),
                         argvalues=[("sequence_classification", "configuration_synthetic_sequences.yaml")])
def test_sequence_tasks_require_the_maximum_sequence_length(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                            task_folder: str, configuration_name: str) -> None:
    """
    Verifies that a sequence task requires the maximum sequence length, which leaves the longer sequences out of
    the splits and sizes the positional embedding of the transformer.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        task_folder (str): The folder of the configurations of the sequence task.
        configuration_name (str): The file name of the synthetic configuration of the task.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder=task_folder,
                                                  configuration_name=configuration_name,
                                                  modify_function=remove_maximum_sequence_length)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    assert ("Missing configuration key 'Data.sequence_settings.maximum_sequence_length'." in
            capsys.readouterr().out)


def freeze_random_backbone(configuration: Dict[str, Any]) -> None:
    """
    Freezes the backbone without loading one from another run, and multiplies its learning rate by zero.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Backbone"]["pretrained"].update({"freeze": True, "learning_rate_multiplier": 0})


def set_invalid_pretrained_run(configuration: Dict[str, Any]) -> None:
    """
    Gives the pretrained backbone a number instead of a run folder path, and a checkpoint iteration of zero.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Backbone"]["pretrained"].update({"experiment_folder": 5, "iteration": 0})


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (freeze_random_backbone, ["'Backbone.pretrained.freeze' must be False when 'Backbone.pretrained.experiment_folder' "
                              "is null: only a transferred backbone can be frozen.",
                              "'Backbone.pretrained.learning_rate_multiplier' must be > 0, got 0."]),
    (set_invalid_pretrained_run, ["'Backbone.pretrained.experiment_folder' must be null or the path of a run "
                                  "folder, got 5.",
                                  "'Backbone.pretrained.iteration' must be an integer >= 1, got 0."])])
def test_inconsistent_pretrained_backbone_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                      modify_function: Callable[[Dict[str, Any]], None],
                                                      expected_messages: List[str]) -> None:
    """
    Verifies that inconsistent pretrained backbone settings stop the loading with a short message naming the faulty
    key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path, modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output


def set_invalid_temporal_and_head_transfers(configuration: Dict[str, Any]) -> None:
    """
    Freezes the temporal module without loading one from another run and multiplies its learning rate by zero, and
    gives the classification head a number instead of a run folder path and a checkpoint iteration of zero.

    Args:
        configuration (Dict[str, Any]): The raw sequence configuration, modified in place.
    """
    configuration["TemporalModel"]["pretrained"].update({"freeze": True, "learning_rate_multiplier": 0})
    configuration["ClassificationHead"]["pretrained"].update({"experiment_folder": 5, "iteration": 0})


def set_class_layer_without_source_run(configuration: Dict[str, Any]) -> None:
    """
    Asks for the class layer of a classification head that is not transferred, there being no source run to load it
    from.

    Args:
        configuration (Dict[str, Any]): The raw sequence configuration, modified in place.
    """
    configuration["ClassificationHead"]["pretrained"].update({"experiment_folder": None, "class_layer": True})


def set_head_without_hidden_layer_loaded_without_class_layer(configuration: Dict[str, Any]) -> None:
    """
    Transfers a classification head without hidden layer without its class layer, which leaves nothing to load.

    Args:
        configuration (Dict[str, Any]): The raw sequence configuration, modified in place.
    """
    configuration["ClassificationHead"].update({"fully_connected": [], "fully_connected_normalization": "none"})
    configuration["ClassificationHead"]["pretrained"].update({"experiment_folder": "/runs/source",
                                                              "class_layer": False})


def set_non_boolean_class_layer(configuration: Dict[str, Any]) -> None:
    """
    Writes the class layer flag of a transferred classification head as a text instead of a boolean.

    Args:
        configuration (Dict[str, Any]): The raw sequence configuration, modified in place.
    """
    configuration["ClassificationHead"]["pretrained"].update({"experiment_folder": "/runs/source",
                                                              "class_layer": "no"})


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (set_invalid_temporal_and_head_transfers, [
        "'TemporalModel.pretrained.freeze' must be False when 'TemporalModel.pretrained.experiment_folder' is null: "
        "only a transferred temporal module can be frozen.",
        "'TemporalModel.pretrained.learning_rate_multiplier' must be > 0, got 0.",
        "'ClassificationHead.pretrained.experiment_folder' must be null or the path of a run folder, got 5.",
        "'ClassificationHead.pretrained.iteration' must be an integer >= 1, got 0."]),
    (set_class_layer_without_source_run, [
        "'ClassificationHead.pretrained.class_layer' must be False when "
        "'ClassificationHead.pretrained.experiment_folder' is null: the class layer is loaded from the source run of "
        "the classification head."]),
    (set_head_without_hidden_layer_loaded_without_class_layer, [
        "'ClassificationHead.pretrained.class_layer' must be True when 'ClassificationHead.fully_connected' is []: a "
        "head without hidden layer has nothing to load but its class layer."]),
    (set_non_boolean_class_layer, ["'ClassificationHead.pretrained.class_layer' must be True or False, got 'no'."])])
def test_inconsistent_temporal_and_head_transfers_are_rejected(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                               modify_function: Callable[[Dict[str, Any]], None],
                                                               expected_messages: List[str]) -> None:
    """
    Verifies that inconsistent pretrained settings of the temporal module or of the classification head stop the
    loading with a short message naming the faulty key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="sequence_classification",
                                                  configuration_name="configuration_synthetic_sequences.yaml",
                                                  modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


def set_invalid_optimization(configuration: Dict[str, Any]) -> None:
    """
    Sets an unknown optimizer and schedule, a negative weight decay, an empty decay, a minimum learning rate above
    the learning rate, and a moving average switch that is not a boolean with a decay of 1, which would never move.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Optimization"].update({"optimizer": "rmsprop", "learning_rate_schedule": "step",
                                          "weight_decay": -0.1, "decay_iterations": 0,
                                          "minimum_learning_rate_ratio": 1.5,
                                          "exponential_moving_average": {"activated": "yes", "decay": 1.0}})


def test_inconsistent_optimization_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that every inconsistency of the 'Optimization' section is reported with the faulty key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path,
                                                      modify_function=set_invalid_optimization)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in ["'Optimization.optimizer' must be one of ['adam', 'adamw', 'sgd'], got 'rmsprop'.",
                             "'Optimization.learning_rate_schedule' must be one of ['constant', 'cosine'], "
                             "got 'step'.",
                             "'Optimization.weight_decay' must be >= 0, got -0.1.",
                             "'Optimization.decay_iterations' must be an integer >= 1, got 0.",
                             "'Optimization.minimum_learning_rate_ratio' must be a probability within [0, 1], got 1.5.",
                             "'Optimization.exponential_moving_average.activated' must be True or False, got 'yes'.",
                             "'Optimization.exponential_moving_average.decay' must be strictly between 0 and 1, "
                             "got 1.0."]:
        assert expected_message in printed_output


@pytest.mark.parametrize(argnames="configuration_name", argvalues=["configuration_example.yaml"])
def test_segmentation_configurations_are_consistent(tmp_path: Path, configuration_name: str) -> None:
    """
    Verifies that the semantic segmentation configurations shipped with the repository pass every consistency check,
    and that their label dictionary holds the background class 0 next to the mapped categories.

    Args:
        tmp_path (Path): The pytest temporary directory.
        configuration_name (str): The file name of the semantic segmentation configuration.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="semantic_segmentation",
                                                  configuration_name=configuration_name, modify_function=None)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert experiment_configuration["task"] == "semantic_segmentation"
    assert model_configuration["Data"]["label_dictionary"] == {1: 1, 2: 2, 3: 3, 4: 4, "background": 0}


def remove_decoder_level(configuration: Dict[str, Any]) -> None:
    """
    Removes the decoder level of the skip connection of the first backbone block.

    Args:
        configuration (Dict[str, Any]): The raw segmentation configuration, modified in place.
    """
    del configuration["SegmentationDecoder"]["convolutions"]["1"]


def set_invalid_decoder(configuration: Dict[str, Any]) -> None:
    """
    Sets an unknown upsampling and normalization, a decoder level without layer, a module flag written as a string and
    a dropout of 1.

    Args:
        configuration (Dict[str, Any]): The raw segmentation configuration, modified in place.
    """
    configuration["SegmentationDecoder"].update({"upsampling": "nearest", "feature_map_normalization": "group",
                                                 "dropout_rate": 1.0})
    configuration["SegmentationDecoder"]["convolutions"]["3"] = [0, 32]
    configuration["SegmentationDecoder"]["modules"]["squeeze_and_excite"] = "yes"


def remove_both_losses(configuration: Dict[str, Any]) -> None:
    """
    Gives every loss of the regions a weight of 0 with a boundary loss alone, and sets a negative focusing parameter,
    a label smoothing of 1, an unknown class weighting, a boundary weight given as a boolean and a negative boundary
    distance.

    Args:
        configuration (Dict[str, Any]): The raw segmentation configuration, modified in place.
    """
    configuration["SegmentationLoss"].update({"cross_entropy_weight": 0, "dice_weight": 0.0, "lovasz_weight": 0.0,
                                              "boundary_weight": True, "boundary_distance": -1, "focal_gamma": -1.0,
                                              "label_smoothing": 1.0, "class_weighting": "inverse"})


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (remove_decoder_level, ["'SegmentationDecoder.convolutions' keys must be the backbone blocks of its skip "
                            "connections ['5', '4', '3', '2', '1']", "missing ['1'], unexpected []."]),
    (set_invalid_decoder, ["'SegmentationDecoder.upsampling' must be one of ['transposed', 'bilinear'], got "
                           "'nearest'.",
                           "'SegmentationDecoder.convolutions.3' must be [number_layers, output_channels] with "
                           "positive integers, got [0, 32].",
                           "'SegmentationDecoder.modules.squeeze_and_excite' must be True or False, got 'yes'.",
                           "'SegmentationDecoder.feature_map_normalization' must be one of ['batch', 'layer', "
                           "'none'], got 'group'.",
                           "'SegmentationDecoder.dropout_rate' must be a number within [0, 1), got 1.0."]),
    (remove_both_losses, ["'SegmentationLoss.cross_entropy_weight', 'SegmentationLoss.dice_weight' and "
                          "'SegmentationLoss.lovasz_weight' cannot all be 0, the regions would have no loss.",
                          "'SegmentationLoss.boundary_weight' must be a number >= 0, got True.",
                          "'SegmentationLoss.boundary_distance' must be an integer >= 0, got -1.",
                          "'SegmentationLoss.focal_gamma' must be a number >= 0, got -1.0.",
                          "'SegmentationLoss.label_smoothing' must be a number within [0, 1), got 1.0.",
                          "'SegmentationLoss.class_weighting' must be one of ['none', 'balanced'], got 'inverse'."]),
    (teach_without_distillation_weight, ["'Distillation.weight' must be above 0 when "
                                         "'Distillation.teacher_experiment_folder' is set: the student learns from "
                                         "its teacher through the distillation loss only."]),
    (teach_without_unlabelled_images, ["'Distillation.unlabelled_data_folder' must be set when "
                                       "'Distillation.unlabelled_images_only' is True: the teacher then only "
                                       "classifies the images without labels."]),
    (quote_unlabelled_images_only, ["'Distillation.unlabelled_images_only' must be True or False, got 'yes'."]),
    (remove_distillation_section, ["Missing configuration key 'Distillation.teacher_experiment_folder'."])])
def test_inconsistent_segmentation_configuration_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                             modify_function: Callable[[Dict[str, Any]], None],
                                                             expected_messages: List[str]) -> None:
    """
    Verifies that every inconsistency of the semantic segmentation sections, its 'Distillation' section included,
    stops the loading with a short message naming the faulty key, the decoder levels being checked against the
    backbone blocks.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="semantic_segmentation",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


@pytest.mark.parametrize(argnames=("label_mapping", "expected_message"), argvalues=[
    ({"1": 1, "2": 3}, "indexed 0 (background) to K-1 without gaps, got [0, 1, 3].")])
def test_segmentation_label_mapping_gives_mask_values(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                      label_mapping: Dict[str, int],
                                                      expected_message: str | None) -> None:
    """
    Verifies that the label mapping file of the semantic segmentation maps its mask values to classes indexed from the
    background 0 without gaps.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        label_mapping (Dict[str, int]): The content of the label mapping file.
        expected_message (str | None): The message fragment printed for the mapping, None when it is accepted.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="semantic_segmentation",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=None)
    (tmp_path / "label_mapping.json").write_text(data=json.dumps(obj=label_mapping))

    # An accepted mapping keeps its background category next to the background class, a rejected one is reported
    # without traceback
    if expected_message is None:
        _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
        assert model_configuration["Data"]["label_dictionary"] == {0: 0, 1: 1, 2: 2, "background": 0}
        return
    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)
    printed_output = capsys.readouterr().out
    assert expected_message in printed_output
    assert "Traceback" not in printed_output


@pytest.mark.parametrize(argnames=("label_mapping", "expected_error", "expected_warning"), argvalues=[
    ({"1": 1, "3": 3}, "indexed 0 (background) to K-1 without gaps, got [0, 1, 3].", None)])
def test_detection_label_mapping_indexes_its_classes_from_the_background(
        tmp_path: Path, capsys: pytest.CaptureFixture, label_mapping: Dict[str, int], expected_error: str | None,
        expected_warning: str | None) -> None:
    """
    Verifies that the label mapping of the object detection, whose classes are indexed from the background 0, refuses
    classes with gaps (original COCO identifiers kept).

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        label_mapping (Dict[str, int]): The content of the label mapping file.
        expected_error (str | None): The error printed for the mapping, None when it is accepted.
        expected_warning (str | None): The warning printed for an accepted mapping, None for none.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="object_detection",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=None)
    (tmp_path / "label_mapping.json").write_text(data=json.dumps(obj=label_mapping))

    # An accepted mapping gives the background class 0 and counts every class once
    if expected_error is None:
        _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
        label_dictionary = model_configuration["Data"]["label_dictionary"]
        assert label_dictionary["background"] == 0 and len(set(label_dictionary.values())) == 3
        printed_output = capsys.readouterr().out
        assert (expected_warning in printed_output) if expected_warning is not None else (
            "mapped to the background class 0" not in printed_output)
        return
    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)
    printed_output = capsys.readouterr().out
    assert expected_error in printed_output
    assert "Traceback" not in printed_output


def test_run_folder_configuration_takes_its_saved_label_dictionary(tmp_path: Path) -> None:
    """
    Verifies that the configuration of a run folder (evaluation, export, model loading) takes the label dictionary
    saved with the run ('label_dictionary.json') rather than the mapping file edited since, the classes of its
    checkpoints keeping their meaning, and that a configuration without saved dictionary takes the mapping file.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="object_detection",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=None)
    (tmp_path / "label_mapping.json").write_text(data=json.dumps(obj={"1": 1, "2": 2}))
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["Data"]["label_dictionary"] == {"background": 0, 1: 1, 2: 2}

    # The run saved its classes before the mapping file swapped them: the saved classes are kept
    write_run_label_dictionary(label_dictionary={"background": 0, 1: 2, 2: 1}, run_folder=tmp_path)
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["Data"]["label_dictionary"] == {"background": 0, 1: 2, 2: 1}


@pytest.mark.parametrize(argnames="configuration_name", argvalues=["configuration_example.yaml"])
def test_instance_segmentation_configurations_are_consistent(tmp_path: Path, configuration_name: str) -> None:
    """
    Verifies that the instance segmentation configurations shipped with the repository pass every consistency check,
    those of the object detection sections and of the mask heads.

    Args:
        tmp_path (Path): The pytest temporary directory.
        configuration_name (str): The file name of the instance segmentation configuration.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="instance_segmentation",
                                                  configuration_name=configuration_name, modify_function=None)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert experiment_configuration["task"] == "instance_segmentation"
    assert model_configuration["Data"]["label_dictionary"]["background"] == 0
    assert model_configuration["MaskHead"]["mask_resolution"] == 28
    assert model_configuration["DetectionLevels"]["5"]["mask_head"]["roi_align_pool_size"] == 14
    assert model_configuration["Data"]["instance_index_maps"] is False


def transfer_classification_head_with_class_layer(configuration: Dict[str, Any]) -> None:
    """
    Initialises the classification head of a classifier with the one of another run, its class layer included.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["ClassificationHead"]["pretrained"].update({"experiment_folder": "/runs/source", "class_layer": True})


def transfer_classification_head_without_class_layer(configuration: Dict[str, Any]) -> None:
    """
    Initialises the hidden layers of the classification head of a classifier with those of another run, frozen, its
    class layer staying random.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["ClassificationHead"]["pretrained"].update({"experiment_folder": "/runs/source",
                                                              "class_layer": False, "freeze": True})


@pytest.mark.parametrize(argnames=("modify_function", "expected_class_layer"),
                         argvalues=[(transfer_classification_head_with_class_layer, True),
                                    (transfer_classification_head_without_class_layer, False)])
def test_transferred_classification_head_is_accepted_with_or_without_its_class_layer(
        tmp_path: Path, modify_function: Callable[[Dict[str, Any]], None], expected_class_layer: bool) -> None:
    """
    Verifies that a classification head with hidden layers transferred from another run passes the checks with its
    class layer or without it (frozen), the source run being only read when the training starts.

    Args:
        tmp_path (Path): The pytest temporary directory.
        modify_function (Callable[[Dict[str, Any]], None]): Function setting the transfer of the head.
        expected_class_layer (bool): The class layer flag the loaded configuration must hold.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="classification",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=modify_function)
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["ClassificationHead"]["pretrained"]["class_layer"] is expected_class_layer


def transfer_mask_heads_and_class_layers(configuration: Dict[str, Any]) -> None:
    """
    Initialises the frozen mask heads of an instance segmenter with those of another run, with their class layers, and
    its detection heads without their class layers, or the decoder of a semantic segmenter and its class layers,
    depending on the sections of the configuration.

    Args:
        configuration (Dict[str, Any]): The raw instance or semantic segmentation configuration, modified in place.
    """
    if "MaskHead" in configuration:
        configuration["MaskHead"]["pretrained"].update({"experiment_folder": "/runs/source", "freeze": True,
                                                        "class_layers": True})
        configuration["Detector"]["pretrained"].update({"experiment_folder": "/runs/source", "class_layers": False})
    else:
        configuration["SegmentationDecoder"]["pretrained"].update({"experiment_folder": "/runs/source",
                                                                   "class_layers": True})


@pytest.mark.parametrize(argnames="task_folder", argvalues=["instance_segmentation", "semantic_segmentation"])
def test_transferred_mask_heads_and_class_layers_are_accepted(tmp_path: Path, task_folder: str) -> None:
    """
    Verifies that consistent pretrained settings of the mask heads and detection heads of an instance segmenter, with
    and without their class layers, and of the decoder of a semantic segmenter with its class layers pass the checks,
    the source run being only read when the training starts.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task_folder (str): The folder of the configurations of the task.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder=task_folder,
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=transfer_mask_heads_and_class_layers)
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    if task_folder == "instance_segmentation":
        assert model_configuration["MaskHead"]["pretrained"]["freeze"] is True
        assert model_configuration["MaskHead"]["pretrained"]["class_layers"] is True
        assert model_configuration["Detector"]["pretrained"]["class_layers"] is False
    else:
        assert model_configuration["SegmentationDecoder"]["pretrained"]["class_layers"] is True


def set_head_class_layers_without_source_run(configuration: Dict[str, Any]) -> None:
    """
    Asks for the class layers of the detection heads and of the mask heads of an instance segmenter while neither is
    transferred, there being no source run to load them from, and writes the flag of the mask heads as a text.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["Detector"]["pretrained"].update({"experiment_folder": None, "class_layers": True})
    configuration["MaskHead"]["pretrained"].update({"experiment_folder": "/runs/source", "class_layers": "no"})


def test_head_class_layers_need_a_source_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the class layer flag of the detection heads, True without a source run, and that of the mask heads,
    not a boolean, stop the loading with a short message naming the faulty key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="instance_segmentation",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=set_head_class_layers_without_source_run)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    assert ("'Detector.pretrained.class_layers' must be False when 'Detector.pretrained.experiment_folder' is null: "
            "the class layers are loaded from the source run of the detection heads.") in printed_output
    assert "'MaskHead.pretrained.class_layers' must be True or False, got 'no'." in printed_output
    assert "Traceback" not in printed_output


def transfer_frozen_neck(configuration: Dict[str, Any]) -> None:
    """
    Initialises the feature pyramid neck of the example detection configuration with the neck of another run, frozen.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Neck"]["pretrained"].update({"experiment_folder": "/runs/source", "freeze": True,
                                                "learning_rate_multiplier": 0.5})


def test_transferred_neck_is_accepted(tmp_path: Path) -> None:
    """
    Verifies that a feature pyramid neck initialised by the neck of another run and frozen passes the checks, the source
    run being only read when the training starts.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path,
                                                      modify_function=transfer_frozen_neck)
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["Neck"]["type"] == "feature_pyramid"
    assert model_configuration["Neck"]["pretrained"] == {"experiment_folder": "/runs/source", "iteration": None,
                                                         "freeze": True, "learning_rate_multiplier": 0.5}


def transfer_missing_neck(configuration: Dict[str, Any]) -> None:
    """
    Initialises the neck of the example detection configuration with the neck of another run while the run has no
    neck, which has no layer to load.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Neck"]["type"] = "none"
    configuration["Neck"]["pretrained"]["experiment_folder"] = "/runs/source"


def freeze_random_neck(configuration: Dict[str, Any]) -> None:
    """
    Freezes the neck of the example detection configuration without a source run, and gives it a learning rate
    multiplier of 0.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Neck"]["pretrained"].update({"freeze": True, "learning_rate_multiplier": 0})


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (transfer_missing_neck, ["'Neck.pretrained.experiment_folder' must be null when 'Neck.type' is \"none\": a run "
                             "without neck has no layer to load."]),
    (freeze_random_neck, ["'Neck.pretrained.freeze' must be False when 'Neck.pretrained.experiment_folder' is null: "
                          "only a transferred neck can be frozen.",
                          "'Neck.pretrained.learning_rate_multiplier' must be > 0, got 0."])])
def test_inconsistent_neck_transfers_are_rejected(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                  modify_function: Callable[[Dict[str, Any]], None],
                                                  expected_messages: List[str]) -> None:
    """
    Verifies that the 'pretrained' settings of the neck are checked as those of the other components, and that a run
    without neck refuses a source run for it, the loading stopping with a short message naming the faulty key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function altering the raw example configuration.
        expected_messages (List[str]): The messages the check must print.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path, modify_function=modify_function)
    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


def remove_level_mask_head(configuration: Dict[str, Any]) -> None:
    """
    Removes the mask head of the seventh detection level, whose boxes would then have no mask.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    del configuration["DetectionLevels"]["7"]["mask_head"]


def set_invalid_mask_head(configuration: Dict[str, Any]) -> None:
    """
    Sets an invalid mask resolution, upsampling, pool size, convolutions, normalization, module flag and mask
    threshold, and inception modules with a channel count that is not a multiple of 8.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    mask_head_configuration = configuration["MaskHead"]
    mask_head_configuration["mask_resolution"] = 0
    mask_head_configuration["upsampling"] = "nearest"
    configuration["DetectionLevels"]["5"]["mask_head"] = {"roi_align_pool_size": 0, "convolutions": [4]}
    configuration["DetectionLevels"]["6"]["mask_head"]["convolutions"] = [4, 60]
    mask_head_configuration["normalization"]["feature_map_normalization"] = "group"
    mask_head_configuration["modules"].update({"inception": True, "residual_nets": "yes"})
    mask_head_configuration["inference"]["mask_threshold"] = 1.5


def set_invalid_instance_index_maps(configuration: Dict[str, Any]) -> None:
    """
    Sets the instance index maps of the loaders to a string instead of a boolean.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["Data"]["instance_index_maps"] = "yes"


def remove_instance_index_maps(configuration: Dict[str, Any]) -> None:
    """
    Removes the instance index maps of the loaders, as in the files written before the setting.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    del configuration["Data"]["instance_index_maps"]


def use_every_mask_head_fine_input(configuration: Dict[str, Any]) -> None:
    """
    Turns on every finer input of the mask heads, the backbone skips including the normalized input image (block 0)
    and block 5 before its pooling (stride 16), the coarsest skip finer than the finest detection level 5 (stride 32).

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["MaskHead"].update({"skip_blocks_at_pool_size": [4, 5], "image_branch_convolutions": [5, 32],
                                      "skip_blocks_at_mask_resolution": [0, 3], "fusion_convolutions": [1, 64]})


def test_mask_head_fine_inputs_are_accepted(tmp_path: Path) -> None:
    """
    Verifies that the finer inputs of the mask heads and their fusion convolutions pass the checks when consistent.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="instance_segmentation",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=use_every_mask_head_fine_input)
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["MaskHead"]["image_branch_convolutions"] == [5, 32]
    assert model_configuration["MaskHead"]["skip_blocks_at_mask_resolution"] == [0, 3]


def set_invalid_mask_head_fine_inputs(configuration: Dict[str, Any]) -> None:
    """
    Sets fusion convolutions with layers but no channel, an image branch without channel count, a skip block listed
    twice at the pool size and a skip block beyond the 7 blocks of the backbone at the mask resolution.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["MaskHead"].update({"fusion_convolutions": [1, 0], "image_branch_convolutions": [2],
                                      "skip_blocks_at_pool_size": [4, 4], "skip_blocks_at_mask_resolution": [8]})


def use_skip_blocks_as_coarse_as_the_levels(configuration: Dict[str, Any]) -> None:
    """
    Reads block 6 before its pooling (stride 32, as coarse as the finest detection level 5) at the pool size and the
    last block of the backbone, block 7 (stride 64), at the mask resolution, neither finer than the levels.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["MaskHead"].update({"skip_blocks_at_pool_size": [4, 6], "skip_blocks_at_mask_resolution": [7]})


def use_skip_blocks_coarser_at_the_mask_resolution(configuration: Dict[str, Any]) -> None:
    """
    Reads block 4 (stride 8) at the mask resolution while block 3 (stride 4) is read at the pool size, the finer map
    joining the coarser stage, with block 3 read at both sizes.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["MaskHead"].update({"skip_blocks_at_pool_size": [3], "skip_blocks_at_mask_resolution": [0, 3, 4]})


def transfer_mask_heads_with_an_image_branch(configuration: Dict[str, Any]) -> None:
    """
    Initialises the mask heads with those of another run while turning the image branch on, which the transfer does
    not load.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["MaskHead"]["pretrained"]["experiment_folder"] = "/runs/source"
    configuration["MaskHead"]["image_branch_convolutions"] = [5, 32]


def remove_mask_head_fusion_convolutions(configuration: Dict[str, Any]) -> None:
    """
    Removes the fusion convolutions of the mask heads, as in the files written before the finer inputs.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    del configuration["MaskHead"]["fusion_convolutions"]


def share_the_mask_head(configuration: Dict[str, Any]) -> None:
    """
    Shares one mask head between the levels, which hold the same mask head and read the 32 channels of the feature
    pyramid.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["MaskHead"]["shared"] = True


def test_shared_mask_head_is_accepted(tmp_path: Path) -> None:
    """
    Verifies that one mask head shared by the levels passes the checks when every level holds the same mask head and
    the feature pyramid gives every level the same channels.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="instance_segmentation",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=share_the_mask_head)
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["MaskHead"]["shared"] is True


def share_the_mask_head_of_different_levels(configuration: Dict[str, Any]) -> None:
    """
    Shares one mask head between levels that cannot share it: level 7 with a pool of 7 where levels 5 and 6 pool
    at 14, and, without the feature pyramid, block 7 of 64 channels where blocks 5 and 6 have 32.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["MaskHead"]["shared"] = True
    configuration["DetectionLevels"]["7"]["mask_head"] = {"roi_align_pool_size": 7, "convolutions": [3, 32]}
    configuration["Neck"]["type"] = "none"
    configuration["Backbone"]["convolutions"]["7"] = [5, 64]


def set_invalid_shared_mask_head(configuration: Dict[str, Any]) -> None:
    """
    Sets the sharing of the mask head to a string instead of a boolean.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["MaskHead"]["shared"] = "yes"


def remove_shared_mask_head(configuration: Dict[str, Any]) -> None:
    """
    Removes the sharing of the mask head, as in the files written before it.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    del configuration["MaskHead"]["shared"]


def set_invalid_mask_distillation_settings(configuration: Dict[str, Any]) -> None:
    """
    Writes a negative mask distillation weight and a score of the teacher boxes above 1 in the 'Distillation'
    section of the instance segmentation.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["Distillation"].update({"teacher_experiment_folder": "/runs/teacher", "mask_weight": -0.5,
                                          "pseudo_label_score_threshold": 1.5})


def set_segmenter_teacher_teaching_nothing(configuration: Dict[str, Any]) -> None:
    """
    Sets a teacher of the instance segmentation without images to label and with every distillation weight at 0,
    the one of the masks included, which would teach nothing.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    configuration["Distillation"].update({"teacher_experiment_folder": "/runs/teacher", "weight": 0, "box_weight": 0,
                                          "feature_weight": 0, "proposal_weight": 0, "mask_weight": 0,
                                          "unlabelled_data_folder": None})


def remove_mask_distillation_weight(configuration: Dict[str, Any]) -> None:
    """
    Removes the mask distillation weight from the 'Distillation' section of the instance segmentation.

    Args:
        configuration (Dict[str, Any]): The raw instance segmentation configuration, modified in place.
    """
    del configuration["Distillation"]["mask_weight"]


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (remove_level_mask_head, ["'DetectionLevels.7' must hold exactly ['anchors', 'region_proposal', 'detector', "
                              "'mask_head'], got ['anchors', 'detector', 'region_proposal']."]),
    (set_invalid_instance_index_maps, ["'Data.instance_index_maps' must be True or False, got 'yes'."]),
    (remove_instance_index_maps, ["Missing configuration key 'Data.instance_index_maps'."]),
    (set_invalid_mask_head_fine_inputs, [
        "'MaskHead.fusion_convolutions' must be [number_layers, output_channels] with positive integers, or [0, 0] "
        "when unused, got [1, 0].",
        "'MaskHead.image_branch_convolutions' must be [number_layers, output_channels] with positive integers, or "
        "[0, 0] when unused, got [2].",
        "'MaskHead.skip_blocks_at_pool_size' must be a list of distinct backbone blocks between 0 (the normalized "
        "input image) and 7, empty when unused, got [4, 4].",
        "'MaskHead.skip_blocks_at_mask_resolution' must be a list of distinct backbone blocks between 0 (the "
        "normalized input image) and 7, empty when unused, got [8]."]),
    (use_skip_blocks_as_coarse_as_the_levels, [
        "'MaskHead.skip_blocks_at_pool_size' must only hold blocks finer than the finest detection level 5 (stride "
        "32), a block before its pooling being at stride 2 ** (block - 1), got [6].",
        "'MaskHead.skip_blocks_at_mask_resolution' must only hold blocks finer than the finest detection level 5 "
        "(stride 32), a block before its pooling being at stride 2 ** (block - 1), got [7]."]),
    (use_skip_blocks_coarser_at_the_mask_resolution, [
        "'MaskHead.skip_blocks_at_pool_size' and 'MaskHead.skip_blocks_at_mask_resolution' must not share a block, "
        "the same features being then read twice, got [3].",
        "'MaskHead.skip_blocks_at_mask_resolution' must only hold blocks finer than every block of "
        "'MaskHead.skip_blocks_at_pool_size' [3] (finest stride 4), got [4]."]),
    (transfer_mask_heads_with_an_image_branch, [
        "'MaskHead.image_branch_convolutions' must be [0, 0] when 'MaskHead.pretrained.experiment_folder' is set: the "
        "image branch is not transferred with the mask heads, got [5, 32]."]),
    (remove_mask_head_fusion_convolutions, ["Missing configuration key 'MaskHead.fusion_convolutions'."]),
    (share_the_mask_head_of_different_levels, [
        "'MaskHead.shared' needs the same 'mask_head' on every detection level, one head reading them all, got "
        "{'5': {'convolutions': [3, 32], 'roi_align_pool_size': 14}",
        "'7': {'convolutions': [3, 32], 'roi_align_pool_size': 7}}.",
        "'MaskHead.shared' needs the same channel count on every detection level, the backbone blocks read without a "
        "neck having {'5': 32, '6': 32, '7': 64} channels: set 'Neck.type' or give the blocks of the levels the same "
        "channels."]),
    (set_invalid_shared_mask_head, ["'MaskHead.shared' must be True or False, got 'yes'."]),
    (remove_shared_mask_head, ["Missing configuration key 'MaskHead.shared'."]),
    (set_invalid_mask_distillation_settings, [
        "'Distillation.mask_weight' must be a number at or above 0, got -0.5.",
        "'Distillation.pseudo_label_score_threshold' must be a number within (0, 1], got 1.5."]),
    (set_segmenter_teacher_teaching_nothing, [
        "One of 'Distillation.weight', 'Distillation.box_weight', 'Distillation.feature_weight', "
        "'Distillation.proposal_weight' and 'Distillation.mask_weight' must be above 0 when "
        "'Distillation.teacher_experiment_folder' is set without 'Distillation.unlabelled_data_folder': the teacher "
        "would teach nothing."]),
    (remove_mask_distillation_weight, ["Missing configuration key 'Distillation.mask_weight'."]),
    (remove_distillation_section, ["Missing configuration key 'Distillation.teacher_experiment_folder'."]),
    (set_invalid_mask_head, ["'MaskHead.mask_resolution' must be an integer >= 1, got 0.",
                             "'MaskHead.upsampling' must be one of ['transposed', 'bilinear'], got 'nearest'.",
                             "'DetectionLevels.5.mask_head.roi_align_pool_size' must be an integer >= 1, got 0.",
                             "'DetectionLevels.5.mask_head.convolutions' must be [number_layers, output_channels] "
                             "with positive integers, got [4].",
                             "'DetectionLevels.6.mask_head.convolutions' has 60 output channels, inception "
                             "modules require a multiple of 8.",
                             "'MaskHead.normalization.feature_map_normalization' must be one of",
                             "'MaskHead.modules.residual_nets' must be True or False, got 'yes'.",
                             "'MaskHead.inference.mask_threshold' must be a probability within [0, 1], got 1.5."])])
def test_inconsistent_instance_segmentation_configuration_is_rejected(
        tmp_path: Path, capsys: pytest.CaptureFixture, modify_function: Callable[[Dict[str, Any]], None],
        expected_messages: List[str]) -> None:
    """
    Verifies that every inconsistency of the mask head section, of the instance index maps and of the 'Distillation'
    section of the instance segmentation stops the loading with a short message naming the faulty key, the mask head
    of every detection level included.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="instance_segmentation",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


def test_skip_and_level_strides() -> None:
    """
    Verifies the strides the skip rules of the mask heads compare: the normalized input image and block 1 before its
    pooling at stride 1, block b before its pooling at 2 ** (b - 1), a detection level at 2 ** level after its pooling,
    and the last block of the backbone at 2 ** (level - 1) unless 'Backbone.last_max_pooling' pools it.
    """
    assert [compute_skip_stride(block=block) for block in [0, 1, 3, 4, 7]] == [1, 1, 4, 8, 64]
    assert compute_level_stride(level=5, number_blocks=7, last_max_pooling=False) == 32
    assert compute_level_stride(level=7, number_blocks=7, last_max_pooling=False) == 64
    assert compute_level_stride(level=7, number_blocks=7, last_max_pooling=True) == 128


@pytest.mark.parametrize(argnames="configuration_name", argvalues=["configuration_example.yaml"])
def test_self_supervised_configurations_are_consistent(tmp_path: Path, configuration_name: str) -> None:
    """
    Verifies that the self-supervised configurations shipped with the repository pass every consistency check, with
    the classes of the label mapping file for the k-nearest neighbour evaluation.

    Args:
        tmp_path (Path): The pytest temporary directory.
        configuration_name (str): The file name of the self-supervised configuration.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="self_supervised",
                                                  configuration_name=configuration_name, modify_function=None)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert experiment_configuration["task"] == "self_supervised"
    assert model_configuration["Data"]["label_dictionary"] == {1: 0, 2: 1, 3: 2, 4: 3}


def set_invalid_projection_head(configuration: Dict[str, Any]) -> None:
    """
    Sets the flattened pooling, an empty list of layers and the batch normalization, which the DINO and iBOT heads do
    not take, in the projection head.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"].update({"global_pooling": "flatten", "fully_connected": [],
                                            "fully_connected_normalization": "batch"})


def set_invalid_dino_settings(configuration: Dict[str, Any]) -> None:
    """
    Gives the settings of the DINO method invalid values: one prototype, a negative number of local views, local views
    of 0 pixels, a warm-up that is not a whole number of iterations and a freeze given as a boolean.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"]["dino"].update({"number_prototypes": 1, "number_local_views": -1,
                                                    "local_view_size": 0,
                                                    "teacher_temperature_warmup_iterations": 1.5,
                                                    "prototype_freeze_iterations": True})


def set_invalid_gram_anchoring_settings(configuration: Dict[str, Any]) -> None:
    """
    Gives the Gram anchoring settings of the DINO method invalid values: a switch given as text, a negative start,
    a first Gram teacher of iteration 0, a negative weight of the Gram loss, a weight of the local views given as
    text, an interval of 0 iterations, a number of refreshes that is not whole and a factor of 3.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"]["dino"]["gram_anchoring"].update({
        "activated": "yes", "start_iteration": -1, "teacher_iteration": 0, "weight": -2.0,
        "local_loss_weight": "half", "update_interval": 0, "maximum_updates": 1.5,
        "teacher_resolution_factor": 3})


def set_gram_teacher_after_the_start(configuration: Dict[str, Any]) -> None:
    """
    Names a checkpoint saved after the start of the Gram anchoring as its first Gram teacher, which the anchoring
    could not have started from.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"]["dino"]["gram_anchoring"].update({"start_iteration": 1000,
                                                                    "teacher_iteration": 1500})


def set_removed_method(configuration: Dict[str, Any]) -> None:
    """
    Names SimCLR, a method removed from the code, as the method of the run, without its block.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"]["method"] = "simclr"


def set_invalid_lejepa_settings(configuration: Dict[str, Any]) -> None:
    """
    Gives the settings of the LeJEPA method invalid values in a file trained with DINO, the block of every method
    being checked whatever the method: a SIGReg weight above 1, a negative number of local views and local views of 0
    pixels.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"]["lejepa"].update({"regularization_weight": 1.5, "number_local_views": -1,
                                                      "local_view_size": 0})


def set_lejepa_method_with_what_it_refuses(configuration: Dict[str, Any]) -> None:
    """
    Trains with LeJEPA a file whose Gram anchoring, a phase of DINO, is on, with a SIGReg weight given as a boolean
    and local views of 100 pixels, which the 5 poolings of the backbone cannot halve.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"]["method"] = "lejepa"
    configuration["ProjectionHead"]["lejepa"].update({"regularization_weight": True, "local_view_size": 100})
    configuration["ProjectionHead"]["dino"]["gram_anchoring"]["activated"] = True


def set_lejepa_local_views_larger_than_the_images(configuration: Dict[str, Any]) -> None:
    """
    Trains with LeJEPA with local views of 512 pixels, larger than the 256 pixel global views.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"]["method"] = "lejepa"
    configuration["ProjectionHead"]["lejepa"]["local_view_size"] = 512


def remove_what_the_dino_method_needs(configuration: Dict[str, Any]) -> None:
    """
    Takes out of the other sections what the DINO method needs from them: no moving average of the weights, no
    attention block, a random resized crop drawn for half of the views, and local views of 100 pixels, which the 5
    poolings of the backbone cannot halve.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["Optimization"]["exponential_moving_average"]["activated"] = False
    configuration["Backbone"]["modules"]["attention_starting_block"] = None
    configuration["ProjectionHead"]["dino"]["local_view_size"] = 100
    configuration["Data"]["data_augmentation"]["types"]["random_crop"]["probability"] = 0.5


def set_local_views_larger_than_the_images_without_crop(configuration: Dict[str, Any]) -> None:
    """
    Asks for local views of 512 pixels, larger than the 256 pixel global views, and turns the random resized crop
    cutting the views off.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"]["dino"]["local_view_size"] = 512
    configuration["Data"]["data_augmentation"]["types"]["random_crop"]["activated"] = False


def set_invalid_reference_images(configuration: Dict[str, Any]) -> None:
    """
    Asks for no reference training image per class in the k-nearest neighbour evaluation, which would leave the
    labelled test images without neighbours.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ExperimentConfiguration"]["evaluation"]["number_reference_images_per_class"] = 0


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (set_invalid_projection_head, ["'ProjectionHead.global_pooling' must be one of ['average', 'max'], got 'flatten'",
                                   "'ProjectionHead.fully_connected' must be a non-empty list of positive integers, "
                                   "the last one being the bottleneck size, got [].",
                                   "'ProjectionHead.fully_connected_normalization' must be one of ['layer', 'none'], "
                                   "got 'batch'"]),
    (set_invalid_dino_settings, ["'ProjectionHead.dino.local_view_size' must be an integer >= 1, got 0.",
                                 "'ProjectionHead.dino.number_local_views' must be an integer >= 0, got -1.",
                                 "'ProjectionHead.dino.teacher_temperature_warmup_iterations' must be an integer "
                                 ">= 0, got 1.5.",
                                 "'ProjectionHead.dino.prototype_freeze_iterations' must be an integer >= 0, got "
                                 "True.",
                                 "'ProjectionHead.dino.number_prototypes' must be an integer >= 2, got 1."]),
    (set_invalid_gram_anchoring_settings, [
        "'ProjectionHead.dino.gram_anchoring.activated' must be True or False, got 'yes'.",
        "'ProjectionHead.dino.gram_anchoring.start_iteration' must be an integer >= 0, got -1.",
        "'ProjectionHead.dino.gram_anchoring.maximum_updates' must be an integer >= 0, got 1.5.",
        "'ProjectionHead.dino.gram_anchoring.update_interval' must be an integer >= 1, got 0.",
        "'ProjectionHead.dino.gram_anchoring.teacher_iteration' must be null or an integer >= 1, the iteration of "
        "a checkpoint of the run, got 0.",
        "'ProjectionHead.dino.gram_anchoring.weight' must be a number >= 0, got -2.0.",
        "'ProjectionHead.dino.gram_anchoring.local_loss_weight' must be a number >= 0, got 'half'.",
        "'ProjectionHead.dino.gram_anchoring.teacher_resolution_factor' must be one of [1, 2], got 3."]),
    (set_gram_teacher_after_the_start, [
        "'ProjectionHead.dino.gram_anchoring.teacher_iteration' (1500) must be at most "
        "'ProjectionHead.dino.gram_anchoring.start_iteration' (1000): the first Gram teacher is a checkpoint saved "
        "before the anchoring starts."]),
    (set_removed_method, ["'ProjectionHead.method' must be one of ['dino', 'lejepa'], got 'simclr': SimCLR was "
                          "removed from the code."]),
    (set_invalid_lejepa_settings, [
        "'ProjectionHead.lejepa.regularization_weight' must be a number between 0 and 1, got 1.5.",
        "'ProjectionHead.lejepa.number_local_views' must be an integer >= 0, got -1.",
        "'ProjectionHead.lejepa.local_view_size' must be an integer >= 1, got 0."]),
    (set_lejepa_method_with_what_it_refuses, [
        "'ProjectionHead.lejepa.regularization_weight' must be a number between 0 and 1, got True.",
        "'ProjectionHead.dino.gram_anchoring.activated' must be False when 'ProjectionHead.method' is \"lejepa\"",
        "'ProjectionHead.lejepa.local_view_size' (100) must be a multiple of 32"]),
    (set_lejepa_local_views_larger_than_the_images, [
        "'ProjectionHead.lejepa.local_view_size' (512) must be at most 'Data.image_settings.size' (256)"]),
    (remove_what_the_dino_method_needs, [
        "'Optimization.exponential_moving_average.activated' must be True for the DINO method of the self-supervised "
        "task",
        "'Backbone.modules.attention_starting_block' must be set for the DINO method of the self-supervised task",
        "'Data.data_augmentation.types.random_crop.probability' must be 1.0 for the self-supervised task, got 0.5",
        "'ProjectionHead.dino.local_view_size' (100) must be a multiple of 32"]),
    (set_local_views_larger_than_the_images_without_crop, [
        "'Data.data_augmentation.types.random_crop.activated' must be True for the self-supervised task",
        "'ProjectionHead.dino.local_view_size' (512) must be at most 'Data.image_settings.size' (256)"]),
    (set_invalid_reference_images, ["'ExperimentConfiguration.evaluation.number_reference_images_per_class' must be "
                                    "an integer >= 1, got 0."])])
def test_inconsistent_self_supervised_configuration_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                                modify_function: Callable[[Dict[str, Any]], None],
                                                                expected_messages: List[str]) -> None:
    """
    Verifies that every inconsistency of the self-supervised sections (method, heads, settings of the DINO and of the
    LeJEPA method and what the method of the run needs from the other sections, reference images of the k-NN
    evaluation) stops the loading with a short message naming the faulty key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="self_supervised",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


def test_layer_normalized_heads_are_accepted_and_the_run_is_named_after_its_prototypes(tmp_path: Path) -> None:
    """
    Verifies that the shipped self-supervised file, whose heads have no normalization, names its run after its
    prototypes and local views, and that layer normalized heads load too.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="self_supervised",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=None)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["ProjectionHead"]["method"] == "dino"
    assert model_configuration["ProjectionHead"]["dino"] == {"number_prototypes": 4096, "number_local_views": 8,
                                                             "local_view_size": 96,
                                                             "teacher_temperature_warmup_iterations": 30000,
                                                             "prototype_freeze_iterations": 1000,
                                                             "gram_anchoring": get_gram_anchoring_settings()}
    assert model_configuration["Optimization"]["exponential_moving_average"]["activated"] is True
    assert build_run_name(experiment_configuration=experiment_configuration,
                          model_configuration=model_configuration) == (
        "SSL_IN-KAR-256_SE-RES-ATT4-BN-B1x16.2x32.2x32.2x64.2x64.2x128_PAVG.1024.1024.256_DINO-K4096-L8x96"
        "_ADAMW-WD4e-2")

    # Same file with layer normalized heads
    configuration = yaml.safe_load(stream=configuration_path.read_text())
    configuration["ProjectionHead"]["fully_connected_normalization"] = "layer"
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))
    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["ProjectionHead"]["fully_connected_normalization"] == "layer"


def set_lejepa_method_on_a_convolution_backbone(configuration: Dict[str, Any]) -> None:
    """
    Trains the shipped file with LeJEPA as its paper does, with a batch normalized head of 128 values, on a backbone
    of convolution blocks only and without the moving average of the weights, neither of which the method needs, and
    leaves the DINO block with local views of 100 pixels, which a LeJEPA run never draws.

    Args:
        configuration (Dict[str, Any]): The raw self-supervised configuration, modified in place.
    """
    configuration["ProjectionHead"].update({"method": "lejepa", "fully_connected": [2048, 2048, 128],
                                            "fully_connected_normalization": "batch"})
    configuration["ProjectionHead"]["dino"]["local_view_size"] = 100
    configuration["Backbone"]["modules"]["attention_starting_block"] = None
    configuration["Optimization"]["exponential_moving_average"]["activated"] = False


def test_lejepa_method_is_accepted_without_teacher_nor_attention_blocks(tmp_path: Path) -> None:
    """
    Verifies that a LeJEPA file loads without what DINO needs (set_lejepa_method_on_a_convolution_backbone), the
    requirements of DINO and the local views of its block not being checked for it, and that its run is named after
    its batch normalized head, the weight of its SIGReg loss and its own local views.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder="self_supervised",
                                                  configuration_name="configuration_synthetic_shapes.yaml",
                                                  modify_function=set_lejepa_method_on_a_convolution_backbone)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["ProjectionHead"]["method"] == "lejepa"
    assert model_configuration["ProjectionHead"]["lejepa"] == {"regularization_weight": 0.05,
                                                               "number_local_views": 8, "local_view_size": 96}
    assert build_run_name(experiment_configuration=experiment_configuration,
                          model_configuration=model_configuration) == (
        "SSL_IN-KAR-256_SE-RES-BN-B1x16.2x32.2x32.2x64.2x64.2x128_PAVG.2048.2048.128-PBN_LEJEPA-W0.05-L8x96"
        "_ADAMW-WD4e-2")


def write_keypoint_configuration(temporary_directory: Path, configuration_name: str,
                                 modify_function: Callable[[Dict[str, Any]], None] | None,
                                 label_mapping: Dict[str, int] | None = None) -> Path:
    """
    Writes a copy of a keypoint detection configuration with the two files the configuration loader reads before the
    checks, both written in the temporary directory since the shipped ones only exist once the datasets are created:
    the 'labels.json' of the training split, whose categories give the keypoint definitions injected into
    'Data.keypoint_categories' (the 37 synthetic categories, or the COCO person of the example configuration), and the
    label mapping file (the mapping written by the synthetic dataset, which leaves out the hollow distractors, or the
    person to class 1, unless a mapping is given), then alters it by the given function.

    Args:
        temporary_directory (Path): The pytest temporary directory receiving the configuration and its files.
        configuration_name (str): The file name of the keypoint detection configuration.
        modify_function (Callable[[Dict[str, Any]], None] | None): Function altering the raw configuration in place,
            or None to keep it.
        label_mapping (Dict[str, int] | None): The class of every raw category identifier. Defaults to None, in which
            case the synthetic categories with keypoints get the classes 1 to 33 and the COCO person the class 1.

    Returns:
        Path: The path of the written configuration file.
    """
    configuration = yaml.safe_load(stream=(CONFIGURATIONS_FOLDER / "keypoint_detection" /
                                           configuration_name).read_text())

    # Categories of the training split: the synthetic shapes, or the COCO person with its 1-based skeleton
    if configuration_name == "configuration_synthetic_shapes.yaml":
        categories = build_keypoint_labels(image_records=[], image_size=512, split_name="train")[0]["categories"]
    else:
        categories = [{"id": 1, "name": "person", "supercategory": "person", "keypoints": COCO_PERSON_KEYPOINTS,
                       "skeleton": COCO_PERSON_SKELETON}]
    train_folder = temporary_directory / "train"
    train_folder.mkdir(exist_ok=True)
    (train_folder / "labels.json").write_text(data=json.dumps(obj={"images": [], "annotations": [],
                                                                   "categories": categories}))
    configuration["ExperimentConfiguration"]["train_data_folder"] = str(train_folder)

    # Label mapping of the categories: the one of the synthetic dataset, or the person to its own class by default
    if label_mapping is None and configuration_name == "configuration_synthetic_shapes.yaml":
        label_mapping = build_keypoint_label_mapping()
    elif label_mapping is None:
        label_mapping = {str(category["id"]): category["id"] for category in categories}
    mapping_path = temporary_directory / "label_mapping.json"
    mapping_path.write_text(data=json.dumps(obj=label_mapping))
    configuration["Data"]["label_mapping"]["mapping_file_path"] = str(mapping_path)
    if modify_function is not None:
        modify_function(configuration=configuration)

    configuration_path = temporary_directory / "keypoint_detection_configuration.yaml"
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))
    return configuration_path


def test_keypoint_configurations_are_consistent_with_their_injected_categories(tmp_path: Path) -> None:
    """
    Verifies that both keypoint detection configurations shipped with the repository pass every consistency check, and
    that the configuration loader injects the keypoint definition of every class from the training labels: the
    keypoint names and the skeleton turned 0-based, without any other field (the keypoints keeping their names whatever
    the geometric augmentation).

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    # Example configuration: the COCO person
    example_path = write_keypoint_configuration(temporary_directory=tmp_path,
                                                configuration_name="configuration_example.yaml", modify_function=None)
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=example_path)
    assert experiment_configuration["task"] == "keypoint_detection"
    assert model_configuration["Data"]["label_dictionary"] == {"background": 0, 1: 1}
    person = model_configuration["Data"]["keypoint_categories"][1]
    assert person == {"name": "person", "keypoints": COCO_PERSON_KEYPOINTS,
                      "skeleton": [[start - 1, end - 1] for start, end in COCO_PERSON_SKELETON]}

    # Synthetic configuration: the 33 classes with keypoints
    synthetic_path = write_keypoint_configuration(
        temporary_directory=tmp_path, configuration_name="configuration_synthetic_shapes.yaml", modify_function=None)
    _, model_configuration = load_experiment_configuration(configuration_path=synthetic_path)
    keypoint_categories = model_configuration["Data"]["keypoint_categories"]
    label_dictionary = model_configuration["Data"]["label_dictionary"]
    assert sorted(keypoint_categories) == list(range(1, 34))
    assert all(KEYPOINT_CATEGORIES[name] not in label_dictionary
               for name in ["circle", "ellipse", "annulus", "hollow_ellipse"])
    triangle = keypoint_categories[label_dictionary[KEYPOINT_CATEGORIES["triangle"]]]
    assert triangle == {"name": "triangle", "keypoints": ["top", "bottom_left", "bottom_right"],
                        "skeleton": [[0, 2], [2, 1], [1, 0]]}
    stick_figure = keypoint_categories[label_dictionary[KEYPOINT_CATEGORIES["stick_figure"]]]
    assert stick_figure["skeleton"][0] == [0, 1]


def set_image_size_not_matching_the_branches(configuration: Dict[str, Any]) -> None:
    """
    Sets an image size that is not a multiple of the stride of the lowest resolution branch of the high resolution
    network, whose upsampled feature maps would then not add up cell by cell with the higher resolution ones.

    Args:
        configuration (Dict[str, Any]): The raw keypoint detection configuration, modified in place.
    """
    configuration["Data"]["image_settings"]["size"] = 500


def set_unknown_keypoint_sigmas(configuration: Dict[str, Any]) -> None:
    """
    Sets a zero default keypoint sigma, and keypoint sigmas naming an unknown keypoint of a learnt category and an
    unknown category.

    Args:
        configuration (Dict[str, Any]): The raw keypoint detection configuration, modified in place.
    """
    configuration["ExperimentConfiguration"]["evaluation"]["default_keypoint_sigma"] = 0
    configuration["ExperimentConfiguration"]["evaluation"]["keypoint_sigmas"] = {"stick_figure": {"left_wing": 0.05},
                                                                                 "dragon": {"tail": 0.1}}


def set_keypoint_head_without_other_layers_loaded_without_channels(configuration: Dict[str, Any]) -> None:
    """
    Transfers a keypoint head without hidden convolution nor higher resolution branch without its keypoint channel
    layers, which leaves nothing to load.

    Args:
        configuration (Dict[str, Any]): The raw keypoint detection configuration, modified in place.
    """
    configuration["KeypointHead"].update({"hidden_width": 0, "higher_resolution": False})
    configuration["KeypointHead"]["pretrained"].update({"experiment_folder": "/runs/source", "class_layers": False})


@pytest.mark.parametrize(argnames=("modify_function", "expected_messages"), argvalues=[
    (set_keypoint_head_without_other_layers_loaded_without_channels, [
        "'KeypointHead.pretrained.class_layers' must be True when 'KeypointHead.hidden_width' is 0 and "
        "'KeypointHead.higher_resolution' is False: the head has nothing to load but its keypoint channel layers."]),
    (set_image_size_not_matching_the_branches, ["'Data.image_settings.size' (500) must be a multiple of 32, the "
                                                "stride of the lowest resolution branch of the 3 stages of "
                                                "'HRNet.modules_per_stage'."]),
    (set_unknown_keypoint_sigmas, ["'ExperimentConfiguration.evaluation.default_keypoint_sigma' must be a positive "
                                   "number, got 0.",
                                   "'ExperimentConfiguration.evaluation.keypoint_sigmas.dragon' names a category that "
                                   "is not learnt from the training split",
                                   "'ExperimentConfiguration.evaluation.keypoint_sigmas.stick_figure' names unknown "
                                   "keypoints ['left_wing'], the keypoints of the category being ['head', 'neck', "
                                   "'left_elbow', 'right_elbow', 'left_hand', 'right_hand', 'pelvis', 'left_knee', "
                                   "'right_knee', 'left_foot', 'right_foot']."])])
def test_inconsistent_keypoint_configuration_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                         modify_function: Callable[[Dict[str, Any]], None],
                                                         expected_messages: List[str]) -> None:
    """
    Verifies that every inconsistency of the keypoint detection sections (image size against the branches of the high
    resolution network, keypoint sigmas of the evaluation) stops the loading with a short message naming the faulty
    key.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function introducing the inconsistency.
        expected_messages (List[str]): Message fragments that must all appear in the printed output.
    """
    configuration_path = write_keypoint_configuration(temporary_directory=tmp_path,
                                                      configuration_name="configuration_synthetic_shapes.yaml",
                                                      modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    for expected_message in expected_messages:
        assert expected_message in printed_output
    assert "Traceback" not in printed_output


def give_merged_categories_different_sigmas(configuration: Dict[str, Any]) -> None:
    """
    Gives two different sigmas to the top left corner of the square and of the rectangle, merged into one class by the
    label mapping of the test.

    Args:
        configuration (Dict[str, Any]): The raw keypoint detection configuration, modified in place.
    """
    configuration["ExperimentConfiguration"]["evaluation"]["keypoint_sigmas"] = {"square": {"top_left": 0.03},
                                                                                 "rectangle": {"top_left": 0.05}}


def test_merged_keypoint_categories_cannot_give_different_sigmas(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the categories merged into one class, which share its heatmap channels and its sigmas, cannot give
    different sigmas to one keypoint: the square and the rectangle, both made of the same four corners, are learnt as
    the class 'square+rectangle', so their conflicting top left sigmas stop the loading.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = write_keypoint_configuration(
        temporary_directory=tmp_path, configuration_name="configuration_synthetic_shapes.yaml",
        modify_function=give_merged_categories_different_sigmas,
        label_mapping={str(KEYPOINT_CATEGORIES["square"]): 1, str(KEYPOINT_CATEGORIES["rectangle"]): 1})

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    assert ("The categories merged into the class 'square+rectangle' give different sigmas [0.03, 0.05] to the "
            "keypoint 'top_left' in 'evaluation.keypoint_sigmas'.") in printed_output
    assert "Traceback" not in printed_output


def test_keypoint_label_mapping_with_a_gap_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that a keypoint label mapping whose classes leave a gap stops the loading: with the triangle in class 1
    and the stick figure in class 3, the class names of the run would cover the classes 0 to 2 only, leaving the stick
    figure unnamed and outside the per-class metrics of the evaluation.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = write_keypoint_configuration(
        temporary_directory=tmp_path, configuration_name="configuration_synthetic_shapes.yaml", modify_function=None,
        label_mapping={str(KEYPOINT_CATEGORIES["triangle"]): 1, str(KEYPOINT_CATEGORIES["stick_figure"]): 3})

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)

    printed_output = capsys.readouterr().out
    assert ("The classes of the label mapping must be at least two, indexed 0 (background) to K-1 without gaps, got "
            "[0, 1, 3].") in printed_output
    assert "Traceback" not in printed_output


def add_teacher_box_score(configuration: Dict[str, Any]) -> None:
    """
    Adds the score of the teacher boxes of the object detection to the 'Distillation' section of a classifier, of
    images, of sequences, of their frames or of pixels, which has no boxes.

    Args:
        configuration (Dict[str, Any]): The raw configuration of the classification, of the sequence classification,
            of the sequence labelling or of the semantic segmentation, modified in place.
    """
    configuration["Distillation"]["pseudo_label_score_threshold"] = 0.7


def add_box_distillation_weight(configuration: Dict[str, Any]) -> None:
    """
    Adds the box distillation weight of the object detection to the 'Distillation' section of a classifier, which has
    no boxes.

    Args:
        configuration (Dict[str, Any]): The raw classification configuration, modified in place.
    """
    configuration["Distillation"]["box_weight"] = 0.5


def add_mask_distillation_weight(configuration: Dict[str, Any]) -> None:
    """
    Adds the mask distillation weight of the instance segmentation to the 'Distillation' section of a detector,
    which has no masks.

    Args:
        configuration (Dict[str, Any]): The raw object detection configuration, modified in place.
    """
    configuration["Distillation"]["mask_weight"] = 0.5


def add_distillation_section(configuration: Dict[str, Any]) -> None:
    """
    Copies the 'Distillation' section of the object detection example into a configuration of a task without
    knowledge distillation: the sequence comparison or the frame selection.

    Args:
        configuration (Dict[str, Any]): The raw configuration of the task, modified in place.
    """
    configuration["Distillation"] = yaml.safe_load(stream=EXAMPLE_CONFIGURATION_PATH.read_text())["Distillation"]


@pytest.mark.parametrize(argnames=("task_folder", "configuration_name", "modify_function", "key_path",
                                   "reading_tasks"), argvalues=[
    ("classification", "configuration_synthetic_shapes.yaml", add_teacher_box_score,
     "Distillation.pseudo_label_score_threshold", ["instance_segmentation", "object_detection"]),
    ("sequence_classification", "configuration_synthetic_sequences.yaml", add_teacher_box_score,
     "Distillation.pseudo_label_score_threshold", ["instance_segmentation", "object_detection"]),
    ("sequence_labelling", "configuration_synthetic_sequences.yaml", add_teacher_box_score,
     "Distillation.pseudo_label_score_threshold", ["instance_segmentation", "object_detection"]),
    ("semantic_segmentation", "configuration_synthetic_shapes.yaml", add_teacher_box_score,
     "Distillation.pseudo_label_score_threshold", ["instance_segmentation", "object_detection"]),
    ("classification", "configuration_synthetic_shapes.yaml", add_box_distillation_weight,
     "Distillation.box_weight", ["instance_segmentation", "object_detection"]),
    ("object_detection", "configuration_synthetic_shapes.yaml", add_mask_distillation_weight,
     "Distillation.mask_weight", ["instance_segmentation"]),
    ("sequence_comparison", "configuration_synthetic_pairs.yaml", add_distillation_section, "Distillation",
     ["classification", "instance_segmentation", "object_detection", "semantic_segmentation",
      "sequence_classification", "sequence_labelling"]),
    ("frame_selection", "configuration_synthetic_sequences.yaml", add_distillation_section, "Distillation",
     ["classification", "instance_segmentation", "object_detection", "semantic_segmentation",
      "sequence_classification", "sequence_labelling"])])
def test_distillation_keys_of_other_tasks_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture, task_folder: str,
                                                      configuration_name: str,
                                                      modify_function: Callable[[Dict[str, Any]], None], key_path: str,
                                                      reading_tasks: List[str]) -> None:
    """
    Verifies that the 'Distillation' section is read by the classification, the object detection, the instance
    segmentation, the sequence classification, the sequence labelling and the semantic segmentation only, the
    sequence comparison and the frame selection refusing it, that the score of the teacher boxes and the box
    distillation weight are read by the object detection and the instance segmentation only, and the mask
    distillation weight by the instance segmentation only.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        task_folder (str): The folder of the configurations of the task, named after the task.
        configuration_name (str): The file name of the configuration.
        modify_function (Callable[[Dict[str, Any]], None]): Function adding the key of another task.
        key_path (str): The dotted path of the refused key.
        reading_tasks (List[str]): The tasks reading the key.
    """
    configuration_path = write_task_configuration(temporary_directory=tmp_path, task_folder=task_folder,
                                                  configuration_name=configuration_name,
                                                  modify_function=modify_function)
    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)
    assert (f"'{key_path}' is not read by the task '{task_folder}', only by {reading_tasks}: its value would be "
            f"ignored. Delete it from the configuration file.") in capsys.readouterr().out


def set_projections_without_residual_shortcuts(configuration: Dict[str, Any]) -> None:
    """
    Turns on the projection shortcuts of the backbone without its residual shortcuts.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Backbone"]["modules"].update({"residual_nets": False, "residual_nets_v2": False,
                                                 "residual_projections": True})


def set_projections_with_pre_activation(configuration: Dict[str, Any]) -> None:
    """
    Turns on the projection shortcuts of the backbone with the pre-activation placement of its residual shortcuts.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Backbone"]["modules"].update({"residual_nets": True, "residual_nets_v2": True,
                                                 "residual_projections": True})


@pytest.mark.parametrize(argnames="modify_function", argvalues=[set_projections_without_residual_shortcuts,
                                                                 set_projections_with_pre_activation])
def test_projection_shortcuts_need_the_original_residual_placement(
        tmp_path: Path, capsys: pytest.CaptureFixture, modify_function: Callable[[Dict[str, Any]], None]) -> None:
    """
    Verifies that 'Backbone.modules.residual_projections' is refused without the residual shortcuts and with their
    pre-activation placement, the projection being made for the shortcuts of the original placement.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        modify_function (Callable[[Dict[str, Any]], None]): Function setting the refused modules.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path, modify_function=modify_function)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)
    assert "'Backbone.modules.residual_projections' must be False when" in " ".join(capsys.readouterr().out.split())


def set_attention_starting_block(configuration: Dict[str, Any], attention_starting_block: Any) -> None:
    """
    Sets the first attention block of the backbone of the detection example, bound to a value by functools.partial.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
        attention_starting_block (Any): The value of 'Backbone.modules.attention_starting_block'.
    """
    configuration["Backbone"]["modules"]["attention_starting_block"] = attention_starting_block


# Attention starting blocks refused by the check of the 7-block backbone of the detection example on 1024-pixel images,
# with the message of each: a block before ATTENTION_MINIMUM_STARTING_BLOCK, past the last block, a flag, then block 4,
# whose 128x128 map holds more than MAXIMUM_GLOBAL_ATTENTION_TOKENS tokens
ATTENTION_STARTING_BLOCK_REFUSALS = [
    (3, "'Backbone.modules.attention_starting_block' must be null or a block from 4 to the last block 7, got 3"),
    (8, "'Backbone.modules.attention_starting_block' must be null or a block from 4 to the last block 7, got 8"),
    (True, "'Backbone.modules.attention_starting_block' must be null or a block from 4 to the last block 7, got True"),
    (4, "'Backbone.modules.attention_starting_block' (4) gives the first attention block a 128x128 map at 1024 pixels, "
        "16384 tokens, more than the 4096 of global attention: start at block 5 or later.")]


@pytest.mark.parametrize(argnames=("attention_starting_block", "expected_message"),
                         argvalues=ATTENTION_STARTING_BLOCK_REFUSALS)
def test_attention_starting_block_is_refused_outside_its_blocks(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                                attention_starting_block: Any,
                                                                expected_message: str) -> None:
    """
    Verifies that 'Backbone.modules.attention_starting_block' is refused before block 4, past the last block, as a
    flag, and on a block whose map holds more tokens than global attention takes at the image size, before the backbone
    is built.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        attention_starting_block (Any): The refused starting block.
        expected_message (str): The message of the refusal.
    """
    configuration_path = write_modified_configuration(
        temporary_directory=tmp_path, modify_function=functools.partial(
            set_attention_starting_block, attention_starting_block=attention_starting_block))

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)
    assert expected_message in " ".join(capsys.readouterr().out.split())


def set_attention_blocks_of_uneven_heads(configuration: Dict[str, Any]) -> None:
    """
    Starts the attention blocks at block 5 of the detection example, block 6 having 112 channels, not a multiple of the
    32 channels of an attention head.

    Args:
        configuration (Dict[str, Any]): The raw example configuration, modified in place.
    """
    configuration["Backbone"]["modules"]["attention_starting_block"] = 5
    configuration["Backbone"]["convolutions"]["6"] = [6, 112]


def test_attention_blocks_need_channels_in_whole_heads(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that every block from 'Backbone.modules.attention_starting_block' must have a channel count that is a
    multiple of the 32 channels of an attention head, the blocks before it being free.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = write_modified_configuration(temporary_directory=tmp_path,
                                                      modify_function=set_attention_blocks_of_uneven_heads)

    with pytest.raises(expected_exception=SystemExit):
        load_experiment_configuration(configuration_path=configuration_path)
    printed_text = " ".join(capsys.readouterr().out.split())
    assert ("'Backbone.convolutions.6' has 112 output channels, the attention blocks from "
            "'Backbone.modules.attention_starting_block' (5) require a multiple of 32") in printed_text
    assert "'Backbone.convolutions.1'" not in printed_text


def test_attention_blocks_from_block_5_load_on_1024_pixel_images(tmp_path: Path) -> None:
    """
    Verifies that the detection example loads with attention blocks from block 5, whose 64x64 map is the largest one
    global attention takes, the value reaching the model configuration.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = write_modified_configuration(
        temporary_directory=tmp_path, modify_function=functools.partial(set_attention_starting_block,
                                                                        attention_starting_block=5))

    _, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    assert model_configuration["Backbone"]["modules"]["attention_starting_block"] == 5
