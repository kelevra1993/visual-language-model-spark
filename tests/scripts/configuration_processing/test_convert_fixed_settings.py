"""
Tests of scripts/configuration_processing/convert_fixed_settings.py, the conversion of the configuration files written
before the fixed settings and the added sections and settings: the values changed by a conversion, the neck section
added to the detection files, the 'Distillation' section without teacher added to the classification, object
detection, instance segmentation, sequence classification, sequence labelling and semantic segmentation files, with the
'unlabelled_images_only' setting of the classification and of the object detection and the ignore score of the object
detection, the box, feature and region proposal distillation weights of the detection tasks and the mask distillation
weight of the instance segmentation removed (a file distilling with one of them left as it is), the box loss added to
their detector
section, the box loss of their region proposal section removed (a CIoU one leaving the file as it is), the turned off
gradient clipping norm removed (a clipping file left as it is), the final NMS settings added to their detector section,
the proposal selection added to their region proposal section, the anchors centred on the cell corners removed (a file
centring them on the cell centres left as it is), the instance index maps (one mask per object) added to the data
section of the instance segmentation files, the finer inputs of the mask heads (none) added to their mask heads section,
the region proposal and detection heads shared by the levels (one head per level) added to their sections, the speed
benchmark diagnosis mode (off) added to the diagnosis modes of every task (a partial draft without them left as it is),
the training target viewer (off) added to the diagnosis modes of the detection tasks only, the class layer flag added to
the classification heads and to the detection, mask and keypoint heads (True for heads transferred from another run,
False otherwise), the class layer flag of the segmentation decoder renamed, and the refusals of a conversion changing
another setting or the backbone. The self-supervised files trained with the DINO method lose the blocks of SimCLR and
Barlow Twins, keep or get their 'method' key, "dino", and get the Gram anchoring, off, and the 'lejepa' block with
the local views of their 'dino' block, those trained with SimCLR or Barlow Twins being left as they are, and the
self-supervised files lose their grouped batches block, off, a file trained with grouped batches being left as it
is. The script prints its help when launched without arguments, reads every setting of
convert_fixed_settings from its command line, only listing the files and taking DEFAULT_BACKUP_SUFFIX unless told
otherwise, refuses a command line without any folder or with a missing one, and converts the folders its arguments name.
"""

import inspect
import pytest
import runpy
import sys
import yaml

from pathlib import Path
from typing import List

from scripts.configuration_processing import convert_fixed_settings as conversion_script
from scripts.configuration_processing.convert_fixed_settings import (
    BACKBONE_ATTENTION_STARTING_BLOCK_LINES, BACKBONE_RESIDUAL_PROJECTIONS_LINES,
    DISTILLATION_CLASSIFICATION_UNLABELLED_IMAGES_ONLY_LINES, DISTILLATION_DETECTION_IGNORE_SCORE_LINES,
    DISTILLATION_DETECTION_WEIGHT_LINES, PROJECTION_HEAD_DINO_GRAM_ANCHORING_LINES, PROJECTION_HEAD_LEJEPA_LINES,
    PROJECTION_HEAD_METHOD_LINES)
from scripts.configuration_processing.convert_fixed_settings import (DEFAULT_BACKUP_SUFFIX, DETECTOR_SHARED_LINES,
                                                                      DISTILLATION_SECTION_TEXTS,
                                                                      EVALUATION_SAVE_PREDICTIONS_LINES,
                                                                      EVALUATION_SIZE_REPORT_LINES,
                                                                      NECK_PRETRAINED_LINES, NECK_SECTION_TEXT,
                                                                      OPTIMIZATION_WEIGHT_INITIALIZATION_LINES,
                                                                      REGION_PROPOSAL_SHARED_LINES,
                                                                      add_required_sections, add_required_settings,
                                                                      check_conversion, convert_fixed_settings,
                                                                      parse_conversion_arguments,
                                                                      remove_fixed_settings, rename_settings)
from vision_training.configuration_processing.common_checks import REMOVED_DISTILLATION_WEIGHTS
from vision_training.data.loaders import NUMBER_LOADER_WORKERS
from vision_training.evaluation.classification.classification_metrics import TOP_K_ACCURACY_CLASSES

# Every argument of the conversion script, which its help must describe
CONVERSION_SCRIPT_ARGUMENTS = ["--run_roots", "--configuration_folders", "--write_files", "--backup_suffix"]

# Configuration of a task given by its placeholder, written before the fixed settings, with their comments
CONFIGURATION_TEXT = """ExperimentConfiguration:
  task: {task}
  # Resumes the run from its last checkpoint
  resume_training: True
  evaluation:
    # Classes counted by the top-k accuracy
    top_k: 2
    target_precision: 0.99
Data:
  # Loader settings
  loading:
    # Worker processes of every loader
    number_workers: 8
    prefetch_batches: 2
  data_augmentation:
    activated: True
    independent_frames: False
    shuffle_frames:
      activated: False
      probability: 0.0
Backbone:
  modules:
    residual_projections: False
    inception: False

    # Block from which inception modules replace the plain convolutions
    inception_starting_block: 3

    squeeze_and_excite: True
    attention_starting_block: null
"""

# 'Distillation' sections without teacher the conversion writes before the data section of the classification,
# object detection and instance segmentation files, followed by a blank line
CLASSIFICATION_DISTILLATION_TEXT = f"{DISTILLATION_SECTION_TEXTS['classification']}\n"
DETECTION_DISTILLATION_TEXT = f"{DISTILLATION_SECTION_TEXTS['object_detection']}\n"
INSTANCE_SEGMENTATION_DISTILLATION_TEXT = f"{DISTILLATION_SECTION_TEXTS['instance_segmentation']}\n"

# The configuration of an image task once converted, the block removed between two blank lines leaving a single one,
# its 'Distillation' section written before the data section
CONVERTED_CLASSIFICATION_TEXT = """ExperimentConfiguration:
  task: classification
  evaluation:
    target_precision: 0.99
""" + CLASSIFICATION_DISTILLATION_TEXT + """Data:
  data_augmentation:
    activated: True
Backbone:
  modules:
    residual_projections: False
    inception: False

    squeeze_and_excite: True
    attention_starting_block: null
"""


def add_distillation_section(configuration_text: str, task: str) -> str:
    """
    Appends to a partial draft of a file of a task holding the 'Distillation' section (the classification and the
    object detection since 2026-12-05, the sequence classification, the sequence labelling and the semantic
    segmentation since 2026-12-26) its section without teacher, so
    that a test of another conversion step expects no section to be added, as the neck section appended to the
    detection drafts; the drafts of the other tasks are left as they are.

    Args:
        configuration_text (str): The text of the draft.
        task (str): The 'ExperimentConfiguration.task' of the draft.

    Returns:
        str: The text ending with the 'Distillation' section of its task, when its task holds one.
    """
    if task not in DISTILLATION_SECTION_TEXTS:
        return configuration_text
    return configuration_text + DISTILLATION_SECTION_TEXTS[task]


def test_conversion_lists_the_changed_values_and_refuses_other_changes(tmp_path: Path) -> None:
    """
    Verifies the check of a conversion: the text without the fixed settings is accepted with the list of the values
    its runs change to, a converted text whose other settings changed is refused, and so is a backbone whose inception
    modules start at another block than the fixed one, whose layers the code no longer builds.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    original_text = CONFIGURATION_TEXT.format(task="classification")
    changed_values = check_conversion(original_text=original_text, converted_text=CONVERTED_CLASSIFICATION_TEXT,
                                      task="classification", configuration_path=tmp_path / "configuration.yaml")
    assert changed_values == [f"ExperimentConfiguration.evaluation.top_k 2 -> {TOP_K_ACCURACY_CLASSES}",
                              f"Data.loading.number_workers 8 -> {NUMBER_LOADER_WORKERS}"]
    with pytest.raises(expected_exception=ValueError, match="ExperimentConfiguration.evaluation.target_precision"):
        check_conversion(original_text=original_text, task="classification",
                         converted_text=CONVERTED_CLASSIFICATION_TEXT.replace("0.99", "0.95"),
                         configuration_path=tmp_path / "configuration.yaml")

    # Inception modules from block 2, refused, while a starting block without inception changes no layer
    inception_text = original_text.replace("inception: False", "inception: True").replace(
        "inception_starting_block: 3", "inception_starting_block: 2")
    with pytest.raises(expected_exception=ValueError, match="starts its inception modules at block 2"):
        check_conversion(original_text=inception_text, task="classification",
                         converted_text=remove_fixed_settings(configuration_text=inception_text, task="classification"),
                         configuration_path=tmp_path / "configuration.yaml")
    unused_block_text = original_text.replace("inception_starting_block: 3", "inception_starting_block: 2")
    assert "Backbone.modules.inception_starting_block 2 -> 3" in check_conversion(
        original_text=unused_block_text, task="classification", configuration_path=tmp_path / "configuration.yaml",
        converted_text=add_required_sections(configuration_text=remove_fixed_settings(
            configuration_text=unused_block_text, task="classification"), task="classification",
            configuration_path=tmp_path / "configuration.yaml"))


@pytest.mark.parametrize(argnames=("task", "taught_samples", "unlabelled_samples"), argvalues=[
    ("sequence_classification", "probabilities of its training sequences", "one per folder holding images"),
    ("sequence_labelling", "probabilities of every frame of its training sequences", "one per folder holding images"),
    ("semantic_segmentation", "probabilities of every pixel of its training images",
     "Folder of images without labels")])
def test_conversion_adds_the_distillation_section_to_the_sequence_and_segmentation_files(
        tmp_path: Path, task: str, taught_samples: str, unlabelled_samples: str) -> None:
    """
    Verifies that the conversion writes the 'Distillation' section without teacher of the sequence classification,
    whose teacher classifies whole sequences, of the sequence labelling, whose teacher classifies every frame, and of
    the semantic segmentation, whose teacher classifies every pixel, before the data section of a file written before
    it, that the added section changes no value of the file, that a file already holding it is left as it is, and
    that the files of the sequence comparison and of the frame selection, tasks without distillation, get no section.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task (str): The task of the converted file.
        taught_samples (str): The words of the section description naming what the student learns from its teacher.
        unlabelled_samples (str): The words of the section naming its samples without labels, sequences or images.
    """
    configuration_path = tmp_path / "configuration.yaml"
    section_text = DISTILLATION_SECTION_TEXTS[task]
    original_text = remove_fixed_settings(configuration_text=CONFIGURATION_TEXT.format(task=task), task=task)

    # The section is written once, before the data section, with the settings of a run without teacher
    converted_text = add_required_sections(configuration_text=original_text, task=task,
                                           configuration_path=configuration_path)
    assert converted_text == original_text.replace("Data:\n", f"{section_text}\nData:\n")
    assert yaml.safe_load(stream=converted_text)["Distillation"] == {
        "teacher_experiment_folder": None, "teacher_iteration": None, "teacher_averaged_weights": False,
        "temperature": 2.0, "weight": 0.5, "unlabelled_data_folder": None, "unlabelled_batch_size": 4,
        "unlabelled_images_only": False}
    assert taught_samples in section_text and unlabelled_samples in section_text
    assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                            configuration_path=configuration_path) == []

    # A file holding the section is left as it is, and a task without distillation gets none
    assert add_required_sections(configuration_text=converted_text, task=task,
                                 configuration_path=configuration_path) == converted_text
    for untaught_task in ["sequence_comparison", "frame_selection"]:
        untaught_text = remove_fixed_settings(configuration_text=CONFIGURATION_TEXT.format(task=untaught_task),
                                              task=untaught_task)
        assert add_required_sections(configuration_text=untaught_text, task=untaught_task,
                                     configuration_path=configuration_path) == untaught_text


# Detection sections written before the head settings were fixed, with a strict fallback assignment turned on
DETECTION_CONFIGURATION_TEXT = """ExperimentConfiguration:
  task: object_detection
Data:
  image_settings:
    size: 512
RegionProposal:
  normalization:
    feature_map_normalization: "batch"
    # Momentum of the batch normalization running statistics
    batch_normalization_momentum: 0.1
  # Assigns the best-overlapping anchors as foreground even below the minimum threshold.
  strict_fallback_assignment: True
  number_training_positives: 128
  total_training_samples: 256
  # Smooth L1 beta of the box regression loss.
  localisation_loss_beta: 1/9
Detector:
  normalization:
    feature_map_normalization: "batch"
    batch_normalization_momentum: 0.1
  nms_iou_threshold: 0.5
  total_training_samples: 128
  localisation_loss_beta: 1/9
"""

# The detection sections once converted
CONVERTED_DETECTION_TEXT = """ExperimentConfiguration:
  task: object_detection
Data:
  image_settings:
    size: 512
RegionProposal:
  normalization:
    feature_map_normalization: "batch"
  number_training_positives: 128
  total_training_samples: 256
Detector:
  normalization:
    feature_map_normalization: "batch"
  nms_iou_threshold: 0.5
  total_training_samples: 128
"""


def test_conversion_removes_the_fixed_head_settings(tmp_path: Path) -> None:
    """
    Verifies that the conversion removes the batch normalization momentums of the detection heads, the strict fallback
    assignment and the localisation loss betas with their comments, the check of the whole conversion listing the
    strict assignment turned on as a value its runs change to, the momentums of 0.1 and the betas of 1/9 being those
    of the code.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    converted_text = remove_fixed_settings(configuration_text=DETECTION_CONFIGURATION_TEXT, task="object_detection")
    assert converted_text == CONVERTED_DETECTION_TEXT
    converted_text = add_required_sections(configuration_text=converted_text, task="object_detection",
                                           configuration_path=tmp_path / "configuration.yaml")
    converted_text = add_required_settings(configuration_text=converted_text, task="object_detection",
                                           configuration_path=tmp_path / "configuration.yaml")
    changed_values = check_conversion(original_text=DETECTION_CONFIGURATION_TEXT, converted_text=converted_text,
                                      task="object_detection", configuration_path=tmp_path / "configuration.yaml")
    assert changed_values == ["RegionProposal.strict_fallback_assignment True -> False"]


# The converted detection sections with the 'Distillation' section added before the data section, and the neck section
# added before the region proposal, and its comment
CONVERTED_DETECTION_TEXT_WITH_NECK = CONVERTED_DETECTION_TEXT.replace(
    "Data:\n", f"{DETECTION_DISTILLATION_TEXT}Data:\n").replace(
    "RegionProposal:\n", f"{NECK_SECTION_TEXT}\n# Region proposal heads\nRegionProposal:\n")


def test_conversion_adds_the_neck_to_the_detection_files(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the 'Neck' section without neck before the region proposal section and its
    comment in the detection files written before the neck, and only there: a classification file and a detection file
    holding a neck are left as they are, a detection file without region proposal section is refused, and the check
    refuses a converted file lacking the section or holding other values than those reproducing its runs.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    original_text = CONVERTED_DETECTION_TEXT.replace("RegionProposal:\n", "# Region proposal heads\nRegionProposal:\n")
    converted_text = add_required_sections(configuration_text=original_text, task="object_detection",
                                           configuration_path=configuration_path)
    assert converted_text == CONVERTED_DETECTION_TEXT_WITH_NECK
    converted_text = add_required_settings(configuration_text=converted_text, task="object_detection",
                                           configuration_path=configuration_path)
    assert check_conversion(original_text=original_text, converted_text=converted_text, task="object_detection",
                            configuration_path=configuration_path) == []

    # Files of another task or already holding the section are left as they are
    classification_text = CONVERTED_CLASSIFICATION_TEXT
    assert add_required_sections(configuration_text=classification_text, task="classification",
                                 configuration_path=configuration_path) == classification_text
    assert add_required_sections(configuration_text=converted_text, task="object_detection",
                                 configuration_path=configuration_path) == converted_text

    # A detection file without region proposal section, and conversions without the section or with another neck
    with pytest.raises(expected_exception=ValueError, match="has no 'RegionProposal' section"):
        add_required_sections(configuration_text="ExperimentConfiguration:\n  task: object_detection\n",
                              task="object_detection", configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError, match="Neck.type"):
        check_conversion(original_text=original_text, task="object_detection", configuration_path=configuration_path,
                         converted_text=add_required_settings(configuration_text=original_text, task="object_detection",
                                                              configuration_path=configuration_path))
    with pytest.raises(expected_exception=ValueError, match="Neck.type"):
        check_conversion(original_text=original_text, task="object_detection", configuration_path=configuration_path,
                         converted_text=converted_text.replace('type: "none"', 'type: "feature_pyramid"'))


# Lines the conversion of 2026-11-08 wrote after the sampling budget of the region proposal section, removed since the
# region proposal network always uses the smooth L1, and the lines it writes after that of the detector section
REGION_PROPOSAL_BOX_LOSS_TEXT = (
    '  # Box loss of the positive anchors: "smooth_l1" on the offsets, or "complete_iou" (1 - CIoU of the\n'
    '  # decoded boxes, https://arxiv.org/abs/2005.03572).\n'
    '  box_loss: "smooth_l1"\n')
DETECTOR_BOX_LOSS_TEXT = REGION_PROPOSAL_BOX_LOSS_TEXT.replace("positive anchors", "positive proposals")

# The converted detection sections with the neck, once the box loss is added after the sampling budget of the
# detector, before the final NMS settings
CONVERTED_DETECTION_TEXT_WITH_BOX_LOSS = CONVERTED_DETECTION_TEXT_WITH_NECK.replace(
    "  total_training_samples: 128\n", f"  total_training_samples: 128\n{DETECTOR_BOX_LOSS_TEXT}")

# Lines the conversion writes after the IoU threshold of the final NMS of the detector section
DETECTOR_NMS_TEXT = (
    '  # Criterion of the final NMS: "iou", or "distance_iou" (the IoU minus the normalized distance of the centres,\n'
    '  # https://arxiv.org/abs/1911.08287), compared with nms_iou_threshold.\n'
    '  nms_criterion: "iou"\n'
    '  # Exponent of the distance term of "distance_iou": 1.0 as in the paper, 0.6 in YOLOv4 (more boxes kept).\n'
    '  nms_distance_exponent: 1.0\n')

# The converted detection sections with the neck and the final NMS settings, without and with the box loss, the
# latter holding every added setting
CONVERTED_DETECTION_TEXT_WITH_NECK_AND_NMS = CONVERTED_DETECTION_TEXT_WITH_NECK.replace(
    "  nms_iou_threshold: 0.5\n", f"  nms_iou_threshold: 0.5\n{DETECTOR_NMS_TEXT}")
CONVERTED_DETECTION_TEXT_WITH_NMS = CONVERTED_DETECTION_TEXT_WITH_BOX_LOSS.replace(
    "  nms_iou_threshold: 0.5\n", f"  nms_iou_threshold: 0.5\n{DETECTOR_NMS_TEXT}")

# Lines the conversion writes after the normalization of the region proposal section, the selection of the proposals
# over all the levels at once, and the region proposal section the text of every file starts with
REGION_PROPOSAL_SELECTION_TEXT = (
    '  # "joint" (one top-k and NMS over all the levels) or "per_level" (top-k and NMS of every level, then the best\n'
    '  # over all the levels, as torchvision, empty proposals dropped), which makes pre_nms_proposals a count per '
    'level.\n'
    '  proposal_selection: "joint"\n')
REGION_PROPOSAL_START_TEXT = 'RegionProposal:\n  normalization:\n    feature_map_normalization: "batch"\n'


def add_proposal_selection_text(configuration_text: str) -> str:
    """
    Writes the lines of the proposal selection after the normalization of the region proposal section of a detection
    text, as the conversion does, for the texts of the files converted after 2026-11-11.

    Args:
        configuration_text (str): The detection text, holding the region proposal section of the texts above.

    Returns:
        str: The text with the proposal selection.
    """
    return configuration_text.replace(REGION_PROPOSAL_START_TEXT,
                                      f"{REGION_PROPOSAL_START_TEXT}{REGION_PROPOSAL_SELECTION_TEXT}")


# Lines the conversion writes after the proposal selection of the region proposal section and after the box loss of
# the detector section in the files written before the sharing of these heads, whose heads are one per level
REGION_PROPOSAL_SHARED_TEXT = "".join(f"  {line}\n" for line in REGION_PROPOSAL_SHARED_LINES)
DETECTOR_SHARED_TEXT = "".join(f"  {line}\n" for line in DETECTOR_SHARED_LINES)


def add_shared_heads_text(configuration_text: str) -> str:
    """
    Writes the lines of the sharing of the region proposal heads after the proposal selection of a detection text, and
    those of the sharing of the detection heads after its box loss, as the conversion does, for the texts of the files
    converted after 2026-11-28.

    Args:
        configuration_text (str): The detection text, holding the proposal selection and the box loss of the texts
            above.

    Returns:
        str: The text with the sharing of both heads.
    """
    return configuration_text.replace(REGION_PROPOSAL_SELECTION_TEXT,
                                      f"{REGION_PROPOSAL_SELECTION_TEXT}{REGION_PROPOSAL_SHARED_TEXT}").replace(
        DETECTOR_BOX_LOSS_TEXT, f"{DETECTOR_BOX_LOSS_TEXT}{DETECTOR_SHARED_TEXT}")


# The converted detection sections holding every added setting: the neck, the box loss, the final NMS settings, the
# proposal selection and the sharing of the region proposal and detection heads
CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS = add_shared_heads_text(configuration_text=add_proposal_selection_text(
    configuration_text=CONVERTED_DETECTION_TEXT_WITH_NMS))

# Data section the detection texts start with, and the lines the conversion writes after its image settings in the
# instance segmentation files, which loaded one mask per object
DATA_START_TEXT = "Data:\n  image_settings:\n    size: 512\n"
INSTANCE_INDEX_MAPS_TEXT = (
    '  # One uint8 map numbering the objects of an image instead of one mask per object (faster loader, expanded on '
    'the\n'
    '  # GPU); needs run length encodings whose masks never overlap (synthetic datasets), False for COCO (polygons).\n'
    '  instance_index_maps: False\n')

# Mask heads section ending the instance segmentation texts, and the lines the conversion writes after its upsampling
# in the files written before the finer inputs of the mask heads, whose heads read the map of their level alone
MASK_HEAD_UPSAMPLING_TEXT = '  upsampling: "transposed"\n'
MASK_HEAD_TEXT = (f'MaskHead:\n  mask_resolution: 28\n{MASK_HEAD_UPSAMPLING_TEXT}  normalization:\n'
                  f'    feature_map_normalization: "batch"\n')
MASK_HEAD_FINE_INPUTS_TEXT = (
    '  # Backbone blocks (before their pooling, 0 the normalized input image) pooled at the pool size of every level '
    'and\n'
    '  # concatenated to its pooled features (U-Net skips), e.g. [4] (stride 8); [] for none.\n'
    '  skip_blocks_at_pool_size: []\n'
    '  # Image branch: [layers, channels] of plain 3x3 convolutions on the box crop of the normalized input image at '
    'M,\n'
    '  # shared by the levels and concatenated after the doublings, e.g. [5, 32]; [0, 0] for none.\n'
    '  image_branch_convolutions: [0, 0]\n'
    '  # Backbone blocks (before their pooling) pooled at M and concatenated after the doublings, e.g. [3] (stride '
    '4);\n'
    '  # [] for none.\n'
    '  skip_blocks_at_mask_resolution: []\n'
    '  # [layers, channels] of plain 3x3 convolutions at M before the predictor, mixing the concatenated features, '
    'e.g.\n'
    '  # [1, 64]; [0, 0] for none, the predictor following the doublings as in Mask R-CNN.\n'
    '  fusion_convolutions: [0, 0]\n')

# Lines the conversion writes after the fusion convolutions of the mask heads section in the files written before the
# sharing of the mask head, whose mask heads are one per level
MASK_HEAD_SHARED_TEXT = (
    '  # True: one mask head read by every level (Mask R-CNN), trained on all the positives; needs the same mask_head\n'
    '  # on every level and equal level channels (a neck). False: one mask head per level.\n'
    '  shared: False\n')


def write_original_task_text(configuration_text: str, task: str) -> str:
    """
    Writes a detection text for a task as the files written before the instance index maps hold it: its task name,
    and for the instance segmentation its mask heads section, without their finer inputs, and its own 'Distillation'
    section in place of the one of the object detection.

    Args:
        configuration_text (str): The detection text.
        task (str): "object_detection" or "instance_segmentation".

    Returns:
        str: The text of the task.
    """
    task_text = configuration_text.replace("task: object_detection", f"task: {task}")
    if task == "instance_segmentation":
        task_text = task_text.replace(DETECTION_DISTILLATION_TEXT,
                                      INSTANCE_SEGMENTATION_DISTILLATION_TEXT) + MASK_HEAD_TEXT
    return task_text


def write_task_text(configuration_text: str, task: str) -> str:
    """
    Writes a detection text for a task: its task name, and for the instance segmentation the instance index maps after
    the image settings and its mask heads section with their finer inputs after the upsampling, then their sharing
    after the fusion convolutions, as the conversion writes them, for the instance segmentation texts converted after
    2026-11-20, with its own 'Distillation' section in place of the one of the object detection.

    Args:
        configuration_text (str): The detection text, holding the data section of the texts above.
        task (str): "object_detection" or "instance_segmentation".

    Returns:
        str: The text of the task.
    """
    task_text = configuration_text.replace("task: object_detection", f"task: {task}")
    if task == "instance_segmentation":
        task_text = task_text.replace(DETECTION_DISTILLATION_TEXT, INSTANCE_SEGMENTATION_DISTILLATION_TEXT)
        task_text = task_text.replace(DATA_START_TEXT, f"{DATA_START_TEXT}{INSTANCE_INDEX_MAPS_TEXT}")
        task_text += MASK_HEAD_TEXT.replace(
            MASK_HEAD_UPSAMPLING_TEXT, f"{MASK_HEAD_UPSAMPLING_TEXT}{MASK_HEAD_FINE_INPUTS_TEXT}{MASK_HEAD_SHARED_TEXT}")
    return task_text


def test_conversion_adds_the_distillation_section_to_the_instance_segmentation_files(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the 'Distillation' section without teacher of the instance segmentation, the
    one of the object detection with its own description and without the removed mask distillation weight, before
    the data section of a file written before it, that the added section changes no value of the file, that a file
    holding it is left as it is, and that the check refuses a converted file lacking the section or holding another
    distillation weight, which would change its runs.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    expected_text = write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                    task="instance_segmentation")
    assert expected_text.count(INSTANCE_SEGMENTATION_DISTILLATION_TEXT) == 1
    original_text = expected_text.replace(INSTANCE_SEGMENTATION_DISTILLATION_TEXT, "")

    # The section is written once, before the data section, with the settings of a run without teacher
    converted_text = add_required_sections(configuration_text=original_text, task="instance_segmentation",
                                           configuration_path=configuration_path)
    assert converted_text == expected_text
    section = yaml.safe_load(stream=converted_text)["Distillation"]
    assert section == yaml.safe_load(stream=DETECTION_DISTILLATION_TEXT)["Distillation"]
    assert not any(weight_name in section for weight_name in REMOVED_DISTILLATION_WEIGHTS)
    assert "gives the boxes and masks of the unlabelled images" in INSTANCE_SEGMENTATION_DISTILLATION_TEXT
    assert check_conversion(original_text=original_text, converted_text=converted_text, task="instance_segmentation",
                            configuration_path=configuration_path) == []
    assert add_required_sections(configuration_text=converted_text, task="instance_segmentation",
                                 configuration_path=configuration_path) == converted_text

    # Conversions without the section, or with another distillation weight, are refused
    with pytest.raises(expected_exception=ValueError, match=r"Distillation\.weight"):
        check_conversion(original_text=original_text, converted_text=original_text, task="instance_segmentation",
                         configuration_path=configuration_path)
    other_weight_text = INSTANCE_SEGMENTATION_DISTILLATION_TEXT.replace("  weight: 0.5\n", "  weight: 0.25\n")
    assert other_weight_text != INSTANCE_SEGMENTATION_DISTILLATION_TEXT
    with pytest.raises(expected_exception=ValueError, match=r"than the fixed ones: Distillation\.weight\.$"):
        check_conversion(original_text=original_text, task="instance_segmentation",
                         converted_text=converted_text.replace(INSTANCE_SEGMENTATION_DISTILLATION_TEXT,
                                                               other_weight_text),
                         configuration_path=configuration_path)


# The detection sections of the files converted between 2026-11-08 and 2026-11-10, holding the box loss of the region
# proposal section as well
DETECTION_TEXT_WITH_REGION_PROPOSAL_BOX_LOSS = CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace(
    "  total_training_samples: 256\n", f"  total_training_samples: 256\n{REGION_PROPOSAL_BOX_LOSS_TEXT}")


def test_conversion_adds_the_box_loss_to_the_detection_files(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the smooth L1 box loss of the runs written before the CIoU loss, with its
    comment lines, right after the sampling budget of the detector section of the detection and instance segmentation
    files holding the final NMS settings, and only there, the region proposal section getting none: a classification
    file and a file holding the box loss are left as they are, a file without sampling budget is refused, and the check
    refuses a converted file lacking the box loss or holding the CIoU loss, which would change its runs.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    for task in ["object_detection", "instance_segmentation"]:
        original_text = write_original_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_NECK_AND_NMS,
                                                 task=task)
        converted_text = add_required_settings(configuration_text=original_text, task=task,
                                               configuration_path=configuration_path)
        assert converted_text == write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                                 task=task)
        assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                configuration_path=configuration_path) == []

    # Files of another task or already holding the box loss are left as they are
    assert add_required_settings(configuration_text=CONVERTED_CLASSIFICATION_TEXT, task="classification",
                                 configuration_path=configuration_path) == CONVERTED_CLASSIFICATION_TEXT
    assert add_required_settings(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                 task="object_detection", configuration_path=configuration_path) == \
        CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS

    # A detector section without sampling budget, and conversions without the box loss or with the CIoU loss
    with pytest.raises(expected_exception=ValueError, match="has no 'Detector.total_training_samples' setting"):
        add_required_settings(configuration_text=CONVERTED_DETECTION_TEXT_WITH_NECK_AND_NMS.replace(
            "  total_training_samples: 128\n", ""), task="object_detection", configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError, match=r"than the fixed ones: Detector\.box_loss\.$"):
        check_conversion(original_text=CONVERTED_DETECTION_TEXT_WITH_NECK_AND_NMS, task="object_detection",
                         converted_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace(
                             DETECTOR_BOX_LOSS_TEXT, ""), configuration_path=configuration_path)
    complete_iou_text = CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace(
        DETECTOR_BOX_LOSS_TEXT, DETECTOR_BOX_LOSS_TEXT.replace('box_loss: "smooth_l1"', 'box_loss: "complete_iou"'))
    with pytest.raises(expected_exception=ValueError, match=r"than the fixed ones: Detector\.box_loss\.$"):
        check_conversion(original_text=CONVERTED_DETECTION_TEXT_WITH_NECK_AND_NMS, converted_text=complete_iou_text,
                         task="object_detection", configuration_path=configuration_path)


def test_conversion_removes_the_box_loss_of_the_region_proposal_section(tmp_path: Path,
                                                                        capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the conversion removes the smooth L1 box loss of the region proposal section, with its comment lines,
    from the detection and instance segmentation files written between the CIoU loss and its removal from the region
    proposal network, the detector keeping its box loss, and that convert_fixed_settings converts such a launch file
    with its backup while it reports and leaves untouched a file whose region proposal section holds the CIoU loss, its
    runs staying as records, without stopping on it.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = tmp_path / "configuration.yaml"
    for task in ["object_detection", "instance_segmentation"]:
        original_text = write_task_text(configuration_text=DETECTION_TEXT_WITH_REGION_PROPOSAL_BOX_LOSS, task=task)
        converted_text = remove_fixed_settings(configuration_text=original_text, task=task)
        assert converted_text == write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                                 task=task)
        assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                configuration_path=configuration_path) == []

    # A launch folder holding a file of each region proposal box loss, the CIoU one listed first
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    complete_iou_text = DETECTION_TEXT_WITH_REGION_PROPOSAL_BOX_LOSS.replace(
        REGION_PROPOSAL_BOX_LOSS_TEXT, REGION_PROPOSAL_BOX_LOSS_TEXT.replace('"smooth_l1"', '"complete_iou"'))
    (configuration_folder / "run-1.yaml").write_text(data=complete_iou_text, encoding="utf-8")
    (configuration_folder / "run-2.yaml").write_text(data=DETECTION_TEXT_WITH_REGION_PROPOSAL_BOX_LOSS,
                                                     encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix="_before_region_proposal_box_loss")

    # The smooth L1 file converted with its backup, the CIoU file reported and left as it was
    assert converted_paths == [configuration_folder / "run-2.yaml"]
    assert (configuration_folder / "run-2.yaml").read_text(encoding="utf-8") == \
        CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS
    assert (configuration_folder / "previous_configurations" / "run-2_before_region_proposal_box_loss.yaml").read_text(
        encoding="utf-8") == DETECTION_TEXT_WITH_REGION_PROPOSAL_BOX_LOSS
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == complete_iou_text
    backup_folder = configuration_folder / "previous_configurations"
    assert not (backup_folder / "run-1_before_region_proposal_box_loss.yaml").exists()
    printed_output = capsys.readouterr().out
    assert "Not converted, its runs staying as records" in printed_output
    assert "RegionProposal.box_loss 'complete_iou'" in printed_output


# Configuration of a task given by its placeholder, written before the removal of the gradient clipping, its turned
# off norm and comment line between the weight initialization and the moving average of the weights
CLIPPING_CONFIGURATION_TEXT = """ExperimentConfiguration:
  task: {task}
Optimization:
  # Final cosine learning rate, as a fraction of the learning rate (cosine only).
  minimum_learning_rate_ratio: 0.01
  weight_initialization: "pytorch"
  # Maximum global gradient norm, clipped before every step, null to disable.
  gradient_clipping_norm: null
  # Exponential moving average of the weights.
  exponential_moving_average:
    activated: False
    decay: 0.9998
"""

# The same configuration once converted, the moving average directly after the weight initialization
CONVERTED_CLIPPING_CONFIGURATION_TEXT = """ExperimentConfiguration:
  task: {task}
Optimization:
  # Final cosine learning rate, as a fraction of the learning rate (cosine only).
  minimum_learning_rate_ratio: 0.01
  weight_initialization: "pytorch"
  # Exponential moving average of the weights.
  exponential_moving_average:
    activated: False
    decay: 0.9998
"""


def test_conversion_removes_the_gradient_clipping_norm(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the conversion removes the turned off gradient clipping norm, with its comment line, from the files of
    the tasks written before its removal, and that convert_fixed_settings converts such a launch file with its backup
    while it reports and leaves untouched a file clipping its gradients, its runs staying as records, without stopping
    on it.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = tmp_path / "configuration.yaml"
    for task in ["classification", "sequence_labelling", "self_supervised"]:
        original_text = add_distillation_section(configuration_text=CLIPPING_CONFIGURATION_TEXT.format(task=task),
                                                 task=task)
        converted_text = remove_fixed_settings(configuration_text=original_text, task=task)
        assert converted_text == add_distillation_section(
            configuration_text=CONVERTED_CLIPPING_CONFIGURATION_TEXT.format(task=task), task=task)
        assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                configuration_path=configuration_path) == []

    # A launch folder holding a file clipping its gradients, listed first, and a file without clipping
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    original_text = add_distillation_section(configuration_text=CLIPPING_CONFIGURATION_TEXT.format(
        task="classification"), task="classification")
    clipping_text = original_text.replace("gradient_clipping_norm: null", "gradient_clipping_norm: 1.0")
    (configuration_folder / "run-1.yaml").write_text(data=clipping_text, encoding="utf-8")
    (configuration_folder / "run-2.yaml").write_text(data=original_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix="_before_gradient_clipping_norm")

    # The file without clipping converted with its backup, the clipping file reported and left as it was
    backup_folder = configuration_folder / "previous_configurations"
    assert converted_paths == [configuration_folder / "run-2.yaml"]
    assert (configuration_folder / "run-2.yaml").read_text(encoding="utf-8") == add_distillation_section(
        configuration_text=CONVERTED_CLIPPING_CONFIGURATION_TEXT.format(task="classification"), task="classification")
    assert (backup_folder / "run-2_before_gradient_clipping_norm.yaml").read_text(encoding="utf-8") == original_text
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == clipping_text
    assert not (backup_folder / "run-1_before_gradient_clipping_norm.yaml").exists()
    printed_output = capsys.readouterr().out
    assert "Not converted, its runs staying as records" in printed_output
    assert "Optimization.gradient_clipping_norm 1.0" in printed_output


def test_conversion_adds_the_final_nms_settings_to_the_detection_files(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the greedy final NMS of the runs written before DIoU-NMS, the criterion "iou"
    and the exponent 1.0 with their comment lines, right after the IoU threshold of the final NMS of the detector
    section of the detection and instance segmentation files converted for the box loss, and only there: a
    classification file and a file holding the settings are left as they are, a detector section without IoU threshold
    is refused, and the check refuses a converted file lacking the settings or holding DIoU-NMS, which would change the
    evaluations of its runs.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    for task in ["object_detection", "instance_segmentation"]:
        original_text = write_original_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_BOX_LOSS, task=task)
        converted_text = add_required_settings(configuration_text=original_text, task=task,
                                               configuration_path=configuration_path)
        assert converted_text == write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                                 task=task)
        assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                configuration_path=configuration_path) == []

    # Files of another task or already holding the settings are left as they are
    assert add_required_settings(configuration_text=CONVERTED_CLASSIFICATION_TEXT, task="classification",
                                 configuration_path=configuration_path) == CONVERTED_CLASSIFICATION_TEXT
    instance_segmentation_text = write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                                 task="instance_segmentation")
    assert add_required_settings(configuration_text=instance_segmentation_text, task="instance_segmentation",
                                 configuration_path=configuration_path) == instance_segmentation_text

    # A detector section without IoU threshold, and conversions without the settings or with DIoU-NMS
    with pytest.raises(expected_exception=ValueError, match="has no 'Detector.nms_iou_threshold' setting"):
        add_required_settings(configuration_text=CONVERTED_DETECTION_TEXT_WITH_BOX_LOSS.replace(
            "  nms_iou_threshold: 0.5\n", ""), task="object_detection", configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: Detector\.nms_criterion, Detector\.nms_distance_exponent\.$"):
        check_conversion(original_text=CONVERTED_DETECTION_TEXT_WITH_BOX_LOSS, task="object_detection",
                         converted_text=add_shared_heads_text(configuration_text=add_proposal_selection_text(
                             configuration_text=CONVERTED_DETECTION_TEXT_WITH_BOX_LOSS)),
                         configuration_path=configuration_path)
    distance_text = CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace('nms_criterion: "iou"',
                                                                         'nms_criterion: "distance_iou"')
    with pytest.raises(expected_exception=ValueError, match=r"than the fixed ones: Detector\.nms_criterion\.$"):
        check_conversion(original_text=CONVERTED_DETECTION_TEXT_WITH_BOX_LOSS, converted_text=distance_text,
                         task="object_detection", configuration_path=configuration_path)


def test_conversion_adds_the_proposal_selection_to_the_detection_files(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the selection of the proposals over all the levels at once of the runs written
    before the selection level by level, "joint" with its comment lines, right after the normalization of the region
    proposal section of the detection and instance segmentation files, and only there: a classification file and a
    file holding the selection are left as they are, a region proposal section without normalization is refused, the
    check refuses a converted file lacking the selection or selecting level by level, which would change its runs, and
    convert_fixed_settings converts a launch file with its backup.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    for task in ["object_detection", "instance_segmentation"]:
        original_text = write_original_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_NMS, task=task)
        converted_text = add_required_settings(configuration_text=original_text, task=task,
                                               configuration_path=configuration_path)
        assert converted_text == write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                                 task=task)
        assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                configuration_path=configuration_path) == []

    # Files of another task or already holding the selection are left as they are
    assert add_required_settings(configuration_text=CONVERTED_CLASSIFICATION_TEXT, task="classification",
                                 configuration_path=configuration_path) == CONVERTED_CLASSIFICATION_TEXT
    per_level_text = CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace('proposal_selection: "joint"',
                                                                          'proposal_selection: "per_level"')
    assert add_required_settings(configuration_text=per_level_text, task="object_detection",
                                 configuration_path=configuration_path) == per_level_text

    # A region proposal section without normalization, and conversions without the selection or level by level
    with pytest.raises(expected_exception=ValueError, match="has no 'RegionProposal.normalization' setting"):
        add_required_settings(configuration_text=CONVERTED_DETECTION_TEXT_WITH_NMS.replace(
            REGION_PROPOSAL_START_TEXT, "RegionProposal:\n"), task="object_detection",
            configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: RegionProposal\.proposal_selection\.$"):
        check_conversion(original_text=CONVERTED_DETECTION_TEXT_WITH_NMS, task="object_detection",
                         converted_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace(
                             REGION_PROPOSAL_SELECTION_TEXT, ""), configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: RegionProposal\.proposal_selection\.$"):
        check_conversion(original_text=CONVERTED_DETECTION_TEXT_WITH_NMS, converted_text=per_level_text,
                         task="object_detection", configuration_path=configuration_path)

    # A launch file converted with its backup, the original kept in it
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    (configuration_folder / "run-1.yaml").write_text(data=CONVERTED_DETECTION_TEXT_WITH_NMS, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix="_before_proposal_selection")
    assert converted_paths == [configuration_folder / "run-1.yaml"]
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == \
        CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS
    assert (configuration_folder / "previous_configurations" / "run-1_before_proposal_selection.yaml").read_text(
        encoding="utf-8") == CONVERTED_DETECTION_TEXT_WITH_NMS


# Lines the conversion of 2026-11-12 wrote after the proposal selection of the region proposal section, removed since
# the anchors are always centred on the cell corners
REGION_PROPOSAL_ANCHOR_CENTRES_TEXT = (
    '  # "cell_corners" (anchor centres at column x stride, as torchvision) or "cell_centres" ((column + 0.5) x '
    'stride,\n'
    '  # where RoIAlign and the convolutions place the cells, the offset 0.5 of Detectron2).\n'
    '  anchor_centres: "cell_corners"\n')

# The detection sections of the files converted between 2026-11-12 and 2026-11-13, holding the anchor centres after
# the proposal selection
DETECTION_TEXT_WITH_ANCHOR_CENTRES = CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace(
    REGION_PROPOSAL_SELECTION_TEXT, f"{REGION_PROPOSAL_SELECTION_TEXT}{REGION_PROPOSAL_ANCHOR_CENTRES_TEXT}")


def test_conversion_removes_the_anchor_centres(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the conversion removes the anchors centred on the cell corners, "cell_corners" with its comment lines,
    from the region proposal section of the detection and instance segmentation files written between the anchors
    centred on the cell centres and their removal, whichever the proposal selection, and that convert_fixed_settings
    converts such a launch file with its backup while it reports and leaves untouched a file centring its anchors on
    the cell centres, its runs staying as records, without stopping on it.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = tmp_path / "configuration.yaml"
    for task in ["object_detection", "instance_segmentation"]:
        for proposal_selection in ["joint", "per_level"]:
            original_text = write_task_text(configuration_text=DETECTION_TEXT_WITH_ANCHOR_CENTRES,
                                            task=task).replace('proposal_selection: "joint"',
                                                               f'proposal_selection: "{proposal_selection}"')
            converted_text = remove_fixed_settings(configuration_text=original_text, task=task)
            assert converted_text == write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                                     task=task).replace('proposal_selection: "joint"',
                                                                        f'proposal_selection: "{proposal_selection}"')
            assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                    configuration_path=configuration_path) == []

    # A launch folder holding a file of each anchor centring, the cell centres one listed first
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    cell_centres_text = DETECTION_TEXT_WITH_ANCHOR_CENTRES.replace('anchor_centres: "cell_corners"',
                                                                   'anchor_centres: "cell_centres"')
    (configuration_folder / "run-1.yaml").write_text(data=cell_centres_text, encoding="utf-8")
    (configuration_folder / "run-2.yaml").write_text(data=DETECTION_TEXT_WITH_ANCHOR_CENTRES, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix="_before_anchor_centres_removal")

    # The cell corners file converted with its backup, the cell centres file reported and left as it was
    backup_folder = configuration_folder / "previous_configurations"
    assert converted_paths == [configuration_folder / "run-2.yaml"]
    assert (configuration_folder / "run-2.yaml").read_text(encoding="utf-8") == \
        CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS
    assert (backup_folder / "run-2_before_anchor_centres_removal.yaml").read_text(encoding="utf-8") == \
        DETECTION_TEXT_WITH_ANCHOR_CENTRES
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == cell_centres_text
    assert not (backup_folder / "run-1_before_anchor_centres_removal.yaml").exists()
    printed_output = capsys.readouterr().out
    assert "Not converted, its runs staying as records" in printed_output
    assert "RegionProposal.anchor_centres 'cell_centres'" in printed_output


def test_conversion_adds_the_instance_index_maps_to_the_instance_segmentation_files(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the one mask per object of the runs written before the instance index maps,
    'instance_index_maps: False' with its comment lines, right after the image settings of the data section of the
    instance segmentation files, and only there: an object detection file and an instance segmentation file holding
    the maps are left as they are, a data section without image settings is refused, the check refuses a converted
    file lacking the setting or turning the maps on, and convert_fixed_settings converts a launch file with its backup.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    expected_text = write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                    task="instance_segmentation")
    original_text = expected_text.replace(INSTANCE_INDEX_MAPS_TEXT, "")
    converted_text = add_required_settings(configuration_text=original_text, task="instance_segmentation",
                                           configuration_path=configuration_path)
    assert converted_text == expected_text and INSTANCE_INDEX_MAPS_TEXT in converted_text
    assert check_conversion(original_text=original_text, converted_text=converted_text, task="instance_segmentation",
                            configuration_path=configuration_path) == []

    # An object detection file, and an instance segmentation file holding the maps turned on, are left as they are
    assert add_required_settings(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                 task="object_detection", configuration_path=configuration_path) == \
        CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS
    maps_text = expected_text.replace("instance_index_maps: False", "instance_index_maps: True")
    assert add_required_settings(configuration_text=maps_text, task="instance_segmentation",
                                 configuration_path=configuration_path) == maps_text

    # A data section without image settings, and conversions without the setting or turning the maps on
    with pytest.raises(expected_exception=ValueError, match="has no 'Data.image_settings' setting"):
        add_required_settings(configuration_text=original_text.replace(DATA_START_TEXT, "Data:\n  other: 1\n"),
                              task="instance_segmentation", configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError, match=r"than the fixed ones: Data\.instance_index_maps\.$"):
        check_conversion(original_text=original_text, converted_text=original_text, task="instance_segmentation",
                         configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError, match=r"than the fixed ones: Data\.instance_index_maps\.$"):
        check_conversion(original_text=original_text, converted_text=maps_text, task="instance_segmentation",
                         configuration_path=configuration_path)

    # A launch file converted with its backup, the original kept in it
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    (configuration_folder / "run-1.yaml").write_text(data=original_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix="_before_instance_index_maps")
    assert converted_paths == [configuration_folder / "run-1.yaml"]
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == expected_text
    assert (configuration_folder / "previous_configurations" / "run-1_before_instance_index_maps.yaml").read_text(
        encoding="utf-8") == original_text


def test_conversion_adds_the_mask_head_fine_inputs_to_the_instance_segmentation_files(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the finer inputs of the mask heads turned off, no backbone skip, no image branch
    and no fusion convolution with their comment lines, right after the upsampling of the mask heads section of the
    instance segmentation files written before them, in the order of their data flow, and only there: an object
    detection file and an instance segmentation file holding an image branch are left as they are, a mask heads section
    without upsampling is refused, the check refuses a converted file lacking the settings or turning one on, and
    convert_fixed_settings converts a launch file with its backup.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    expected_text = write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                    task="instance_segmentation")
    original_text = expected_text.replace(MASK_HEAD_FINE_INPUTS_TEXT, "")
    converted_text = add_required_settings(configuration_text=original_text, task="instance_segmentation",
                                           configuration_path=configuration_path)
    assert converted_text == expected_text and MASK_HEAD_FINE_INPUTS_TEXT in converted_text
    assert check_conversion(original_text=original_text, converted_text=converted_text, task="instance_segmentation",
                            configuration_path=configuration_path) == []

    # An object detection file, and an instance segmentation file holding an image branch, are left as they are
    assert add_required_settings(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                 task="object_detection", configuration_path=configuration_path) == \
        CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS
    image_branch_text = expected_text.replace("image_branch_convolutions: [0, 0]", "image_branch_convolutions: [5, 32]")
    assert add_required_settings(configuration_text=image_branch_text, task="instance_segmentation",
                                 configuration_path=configuration_path) == image_branch_text

    # A mask heads section without upsampling, and conversions without the settings or turning the image branch on
    with pytest.raises(expected_exception=ValueError, match="has no 'MaskHead.upsampling' setting"):
        add_required_settings(configuration_text=original_text.replace(MASK_HEAD_UPSAMPLING_TEXT, ""),
                              task="instance_segmentation", configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: MaskHead\.fusion_convolutions, "
                             r"MaskHead\.image_branch_convolutions, MaskHead\.skip_blocks_at_mask_resolution, "
                             r"MaskHead\.skip_blocks_at_pool_size\.$"):
        check_conversion(original_text=original_text, converted_text=original_text, task="instance_segmentation",
                         configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: MaskHead\.image_branch_convolutions\.$"):
        check_conversion(original_text=original_text, converted_text=image_branch_text, task="instance_segmentation",
                         configuration_path=configuration_path)

    # A launch file converted with its backup, the original kept in it
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    (configuration_folder / "run-1.yaml").write_text(data=original_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix="_before_mask_fine_inputs")
    assert converted_paths == [configuration_folder / "run-1.yaml"]
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == expected_text
    assert (configuration_folder / "previous_configurations" / "run-1_before_mask_fine_inputs.yaml").read_text(
        encoding="utf-8") == original_text


def test_conversion_adds_the_mask_head_sharing_to_the_instance_segmentation_files(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the one mask head per level of the runs written before the sharing of the mask
    head, 'shared: False' with its comment lines, right after the fusion convolutions of the mask heads section of the
    instance segmentation files, and only there: an object detection file and an instance segmentation file sharing
    its head are left as they are, the check refuses a converted file lacking the setting or sharing the head, and
    convert_fixed_settings converts a launch file with its backup.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    expected_text = write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                    task="instance_segmentation")
    original_text = expected_text.replace(MASK_HEAD_SHARED_TEXT, "")
    converted_text = add_required_settings(configuration_text=original_text, task="instance_segmentation",
                                           configuration_path=configuration_path)
    assert converted_text == expected_text and "  fusion_convolutions: [0, 0]\n" + MASK_HEAD_SHARED_TEXT in \
        converted_text
    assert check_conversion(original_text=original_text, converted_text=converted_text, task="instance_segmentation",
                            configuration_path=configuration_path) == []

    # An object detection file, and an instance segmentation file sharing its head, are left as they are
    assert add_required_settings(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                 task="object_detection", configuration_path=configuration_path) == \
        CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS
    shared_text = expected_text.replace(MASK_HEAD_SHARED_TEXT, MASK_HEAD_SHARED_TEXT.replace("shared: False",
                                                                                         "shared: True"))
    assert add_required_settings(configuration_text=shared_text, task="instance_segmentation",
                                 configuration_path=configuration_path) == shared_text

    # Conversions without the setting or sharing the head are refused
    for refused_text in [original_text, shared_text]:
        with pytest.raises(expected_exception=ValueError, match=r"than the fixed ones: MaskHead\.shared\.$"):
            check_conversion(original_text=original_text, converted_text=refused_text, task="instance_segmentation",
                             configuration_path=configuration_path)

    # A launch file converted with its backup, the original kept in it
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    (configuration_folder / "run-1.yaml").write_text(data=original_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix="_before_shared_mask_head")
    assert converted_paths == [configuration_folder / "run-1.yaml"]
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == expected_text
    assert (configuration_folder / "previous_configurations" / "run-1_before_shared_mask_head.yaml").read_text(
        encoding="utf-8") == original_text


def test_conversion_adds_the_sharing_of_the_region_proposal_and_detection_heads(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the one head per level of the runs written before the sharing of the region
    proposal and detection heads, 'shared: False' with its comment lines, right after the proposal selection of the
    region proposal section and right after the box loss of the detector section of the detection and instance
    segmentation files, and only there: a classification file and a file sharing its heads are left as they are, the
    check refuses a converted file lacking a setting or sharing a head, and convert_fixed_settings converts a launch
    file with a backup of the latest suffix.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    for task in ["object_detection", "instance_segmentation"]:
        expected_text = write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS, task=task)
        original_text = expected_text.replace(REGION_PROPOSAL_SHARED_TEXT, "").replace(DETECTOR_SHARED_TEXT, "")
        converted_text = add_required_settings(configuration_text=original_text, task=task,
                                               configuration_path=configuration_path)
        assert converted_text == expected_text, task
        assert REGION_PROPOSAL_SELECTION_TEXT + REGION_PROPOSAL_SHARED_TEXT in converted_text
        assert DETECTOR_BOX_LOSS_TEXT + DETECTOR_SHARED_TEXT in converted_text
        assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                configuration_path=configuration_path) == []

    # A classification file, and a detection file sharing its heads, are left as they are
    assert add_required_settings(configuration_text=CONVERTED_CLASSIFICATION_TEXT, task="classification",
                                 configuration_path=configuration_path) == CONVERTED_CLASSIFICATION_TEXT
    shared_text = CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace("shared: False", "shared: True")
    assert add_required_settings(configuration_text=shared_text, task="object_detection",
                                 configuration_path=configuration_path) == shared_text

    # Conversions without a setting or sharing a head are refused
    original_text = CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace(REGION_PROPOSAL_SHARED_TEXT, "").replace(
        DETECTOR_SHARED_TEXT, "")
    detector_sharing_missing_text = CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace(DETECTOR_SHARED_TEXT, "")
    refused_texts = {r"Detector\.shared": detector_sharing_missing_text,
                     r"Detector\.shared, RegionProposal\.shared": shared_text}
    for refused_settings, refused_text in refused_texts.items():
        with pytest.raises(expected_exception=ValueError, match=rf"than the fixed ones: {refused_settings}\.$"):
            check_conversion(original_text=original_text, converted_text=refused_text, task="object_detection",
                             configuration_path=configuration_path)

    # A launch file converted with its backup, the original kept in it
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    (configuration_folder / "run-1.yaml").write_text(data=original_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix=DEFAULT_BACKUP_SUFFIX)
    assert converted_paths == [configuration_folder / "run-1.yaml"]
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == \
        CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS
    assert (configuration_folder / "previous_configurations" / f"run-1{DEFAULT_BACKUP_SUFFIX}.yaml").read_text(
        encoding="utf-8") == original_text


# Lines the conversion of 2026-11-21 wrote after the sharing of the mask heads, removed with the mask scoring on
# 2026-11-27: the comment lines, then the section, off, and its settings
MASK_HEAD_MASK_SCORING_TEXT = (
    '  # Mask Scoring R-CNN (arxiv.org/abs/1903.00241): a mask IoU head per mask head predicts the IoU of every mask, '
    'its\n'
    '  # mask score being the class score times it (mask AP ranking, mask_scores export output).\n'
    '  mask_scoring:\n'
    '    # True to score the masks, with mask_iou_loss in Optimization.loss_weights (1.0 in the paper); needs M a\n'
    '    # multiple of the pool sizes.\n'
    '    activated: False\n'
    '    # [layers, channels] of its 3x3 convolutions on the box features and the pooled mask, the last of stride 2;\n'
    '    # [4, 256] in the paper.\n'
    '    convolutions: [4, 64]\n'
    '    # Sizes of its hidden fully connected layers, then one IoU per class; [1024, 1024] in the paper.\n'
    '    fully_connected: [256, 256]\n')


def test_conversion_removes_the_mask_scoring(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the conversion removes the mask scoring section, off, with its settings and comment lines, from the
    mask heads section of the instance segmentation files written between its addition and its removal, and that
    convert_fixed_settings converts such a launch file with its backup while it reports and leaves untouched a file
    scoring its masks, its runs staying as records, without stopping on it.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = tmp_path / "configuration.yaml"
    expected_text = write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                    task="instance_segmentation")
    original_text = expected_text.replace(MASK_HEAD_SHARED_TEXT,
                                          f"{MASK_HEAD_SHARED_TEXT}{MASK_HEAD_MASK_SCORING_TEXT}")
    assert original_text != expected_text and original_text.count("    activated: False\n") == 1
    converted_text = remove_fixed_settings(configuration_text=original_text, task="instance_segmentation")
    assert converted_text == expected_text
    assert check_conversion(original_text=original_text, converted_text=converted_text, task="instance_segmentation",
                            configuration_path=configuration_path) == []

    # A launch folder holding a file scoring its masks, listed first, and a file of unscored masks
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    scored_text = original_text.replace("    activated: False\n", "    activated: True\n")
    (configuration_folder / "run-1.yaml").write_text(data=scored_text, encoding="utf-8")
    (configuration_folder / "run-2.yaml").write_text(data=original_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix="_before_mask_scoring_removal")

    # The unscored file converted with its backup, the scored file reported and left as it was
    backup_folder = configuration_folder / "previous_configurations"
    assert converted_paths == [configuration_folder / "run-2.yaml"]
    assert (configuration_folder / "run-2.yaml").read_text(encoding="utf-8") == expected_text
    assert (backup_folder / "run-2_before_mask_scoring_removal.yaml").read_text(encoding="utf-8") == original_text
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == scored_text
    assert not (backup_folder / "run-1_before_mask_scoring_removal.yaml").exists()
    printed_output = capsys.readouterr().out
    assert "Not converted, its runs staying as records" in printed_output
    assert "MaskHead.mask_scoring.activated True" in printed_output


# Box, feature and region proposal distillation weights with their comment lines, as the 'Distillation' section of the
# detection tasks held them after its distillation weight between their addition and their removal, and the mask
# distillation weight the section of the instance segmentation held after them, removed after them
REMOVED_DISTILLATION_WEIGHTS_TEXT = (
    "  # Weight of the box distillation, 0 or more (0: none).\n  box_weight: 0.0\n"
    "  # Weight of the feature distillation, 0 or more (0: none), the attention transfer of the feature maps of\n"
    "  # every level, whatever their channels.\n  feature_weight: 0.0\n"
    "  # Weight of the region proposal distillation, 0 or more (0: none).\n  proposal_weight: 0.0\n")
REMOVED_MASK_DISTILLATION_WEIGHT_TEXT = (
    "  # Weight of the mask distillation, 0 or more (0: none): the mask of every positive proposal learns the mask\n"
    "  # probabilities of the teacher for its class, softened by the temperature.\n  mask_weight: 0.0\n")


@pytest.mark.parametrize(argnames=("task", "removed_weights_text", "distilling_weight"), argvalues=[
    ("object_detection", REMOVED_DISTILLATION_WEIGHTS_TEXT, "feature_weight"),
    ("instance_segmentation", f"{REMOVED_DISTILLATION_WEIGHTS_TEXT}{REMOVED_MASK_DISTILLATION_WEIGHT_TEXT}",
     "feature_weight"),
    ("instance_segmentation", REMOVED_MASK_DISTILLATION_WEIGHT_TEXT, "mask_weight")])
def test_conversion_removes_the_removed_distillation_weights(tmp_path: Path, capsys: pytest.CaptureFixture, task: str,
                                                             removed_weights_text: str,
                                                             distilling_weight: str) -> None:
    """
    Verifies that the conversion removes the box, feature and region proposal distillation weights, and the mask one
    of the instance segmentation, at 0, with their comment lines, from the 'Distillation' section of the object
    detection and instance segmentation files written between their addition and their removal, the other settings
    of the section keeping their values, and that convert_fixed_settings converts such a launch file with its backup
    while it reports and leaves untouched a file distilling with one of these losses, its runs staying as records,
    without stopping on it.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
        task (str): The task of the converted file.
        removed_weights_text (str): The lines of the removed weights the file holds, at 0, with their comments.
        distilling_weight (str): The removed weight the file left as a record holds above 0.
    """
    configuration_path = tmp_path / "configuration.yaml"
    expected_text = write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS, task=task)
    weight_text = "".join(f"  {line}\n" for line in DISTILLATION_DETECTION_WEIGHT_LINES)
    assert expected_text.count(weight_text) == 1
    assert not any(f"{weight_name}:" in expected_text for weight_name in REMOVED_DISTILLATION_WEIGHTS)
    original_text = expected_text.replace(weight_text, f"{weight_text}{removed_weights_text}")
    converted_text = remove_fixed_settings(configuration_text=original_text, task=task)
    assert converted_text == expected_text
    assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                            configuration_path=configuration_path) == []

    # A launch folder holding a file distilling with a removed loss, listed first, and a file with every weight at 0
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    distilling_text = original_text.replace(f"  {distilling_weight}: 0.0\n", f"  {distilling_weight}: 1.0\n")
    assert distilling_text != original_text
    (configuration_folder / "run-1.yaml").write_text(data=distilling_text, encoding="utf-8")
    (configuration_folder / "run-2.yaml").write_text(data=original_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix=DEFAULT_BACKUP_SUFFIX)

    # The file at 0 converted with its backup, the distilling file reported and left as it was
    backup_folder = configuration_folder / "previous_configurations"
    assert converted_paths == [configuration_folder / "run-2.yaml"]
    assert (configuration_folder / "run-2.yaml").read_text(encoding="utf-8") == expected_text
    assert (backup_folder / f"run-2{DEFAULT_BACKUP_SUFFIX}.yaml").read_text(encoding="utf-8") == original_text
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == distilling_text
    assert not (backup_folder / f"run-1{DEFAULT_BACKUP_SUFFIX}.yaml").exists()
    printed_output = capsys.readouterr().out
    assert "Not converted, its runs staying as records" in printed_output
    assert f"Distillation.{distilling_weight} 1.0" in printed_output


# Classification run written before the speed benchmark, its diagnosis modes indented deeper than their section as in
# the configurations of the repository, followed by a blank line and the next section
DIAGNOSIS_MODES_TEXT = """ExperimentConfiguration:
  task: classification
  diagnosis_modes:
      # Computes the receptive field
      compute_receptive_field: True
      # Shows the network input
      view_input_images: False

Optimization:
  optimizer: "adam"
  weight_initialization: "pytorch"
"""
BENCHMARK_SPEED_TEXT = (
    "      # Times the training step and the inference (PyTorch, TorchScript, ONNX Runtime, TensorRT) on one training"
    " batch,\n      # at the configured and largest batch sizes that fit, then exits without training; no run folder is"
    " created.\n      benchmark_speed: False\n")
CONVERTED_DIAGNOSIS_MODES_TEXT = DIAGNOSIS_MODES_TEXT.replace("view_input_images: False\n",
                                                              f"view_input_images: False\n{BENCHMARK_SPEED_TEXT}")


def test_conversion_adds_the_speed_benchmark_to_the_diagnosis_modes(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the speed benchmark diagnosis mode turned off, with its comment lines, right
    after 'view_input_images' at its indentation, for every task, and only in the files holding 'diagnosis_modes': a
    partial draft without the section is left as it is, diagnosis modes without 'view_input_images' are refused, the
    check refuses a converted file lacking the setting or turning it on, and convert_fixed_settings converts a launch
    file with its backup.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"

    # The setting written after the viewer, before the blank line closing the section, for an image and a sequence task
    for task in ["classification", "sequence_comparison"]:
        original_text = add_distillation_section(
            configuration_text=DIAGNOSIS_MODES_TEXT.replace("task: classification", f"task: {task}"), task=task)
        expected_text = add_distillation_section(
            configuration_text=CONVERTED_DIAGNOSIS_MODES_TEXT.replace("task: classification", f"task: {task}"),
            task=task)
        converted_text = add_required_settings(configuration_text=original_text, task=task,
                                               configuration_path=configuration_path)
        assert converted_text == expected_text
        assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                configuration_path=configuration_path) == []

    # A partial draft without diagnosis modes is left as it is, and the check expects nothing to be added to it
    draft_text = add_distillation_section(
        configuration_text='ExperimentConfiguration:\n  task: classification\nOptimization:\n  optimizer: "adam"\n'
                           '  weight_initialization: "pytorch"\n',
        task="classification")
    assert add_required_settings(configuration_text=draft_text, task="classification",
                                 configuration_path=configuration_path) == draft_text
    assert check_conversion(original_text=draft_text, converted_text=draft_text, task="classification",
                            configuration_path=configuration_path) == []

    # Diagnosis modes without the viewer, and conversions without the setting or turning the benchmark on
    with pytest.raises(expected_exception=ValueError,
                       match="has no 'ExperimentConfiguration.diagnosis_modes.view_input_images' setting"):
        add_required_settings(configuration_text=DIAGNOSIS_MODES_TEXT.replace("      view_input_images: False\n", ""),
                              task="classification", configuration_path=configuration_path)
    classification_text = add_distillation_section(configuration_text=DIAGNOSIS_MODES_TEXT, task="classification")
    converted_classification_text = add_distillation_section(configuration_text=CONVERTED_DIAGNOSIS_MODES_TEXT,
                                                             task="classification")
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: ExperimentConfiguration\.diagnosis_modes\.benchmark_speed\.$"):
        check_conversion(original_text=classification_text, converted_text=classification_text,
                         task="classification", configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: ExperimentConfiguration\.diagnosis_modes\.benchmark_speed\.$"):
        check_conversion(original_text=classification_text, task="classification",
                         converted_text=converted_classification_text.replace("benchmark_speed: False",
                                                                              "benchmark_speed: True"),
                         configuration_path=configuration_path)

    # A launch file converted with its backup, the original kept in it
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    (configuration_folder / "run-1.yaml").write_text(data=classification_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix="_before_benchmark_speed")
    assert converted_paths == [configuration_folder / "run-1.yaml"]
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == converted_classification_text
    assert (configuration_folder / "previous_configurations" / "run-1_before_benchmark_speed.yaml").read_text(
        encoding="utf-8") == classification_text


# Lines of the training target viewer the conversion writes after the input viewer of the detection runs written
# before it, at the indentation of the diagnosis modes of the repository
VIEW_TRAINING_TARGETS_TEXT = (
    "      # Draws the anchors, proposals and sampled RoIs the losses use on every training image (with the mask targets"
    " in\n      # instance segmentation) with the last checkpoint if any. SPACE: next, ENTER: exit, no training nor run"
    " folder.\n      view_training_targets: False\n")


def test_conversion_adds_the_training_target_viewer_to_the_detection_diagnosis_modes(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the training target viewer diagnosis mode turned off, with its comment lines,
    right after 'view_input_images' and before the speed benchmark, for the object detection and the instance
    segmentation only, the classification file getting the speed benchmark alone, and that the check refuses a
    converted detection file lacking the setting or turning it on.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"

    # The viewer written after the input viewer, before the speed benchmark added in the same conversion, in files
    # already holding the neck section of the detection tasks and the 'Distillation' section of the object detection
    for task in ["object_detection", "instance_segmentation"]:
        original_text = add_distillation_section(configuration_text=DIAGNOSIS_MODES_TEXT.replace(
            "task: classification", f"task: {task}") + NECK_SECTION_TEXT, task=task)
        expected_text = original_text.replace("view_input_images: False\n", "view_input_images: False\n" +
                                              VIEW_TRAINING_TARGETS_TEXT + BENCHMARK_SPEED_TEXT)
        converted_text = add_required_settings(configuration_text=original_text, task=task,
                                               configuration_path=configuration_path)
        assert converted_text == expected_text
        assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                configuration_path=configuration_path) == []

        # Conversions without the setting, or turning the viewer on, are refused
        for wrong_text in [expected_text.replace(VIEW_TRAINING_TARGETS_TEXT, ""),
                           expected_text.replace("view_training_targets: False", "view_training_targets: True")]:
            with pytest.raises(expected_exception=ValueError, match=r"ExperimentConfiguration\.diagnosis_modes\."
                                                                    r"view_training_targets\.$"):
                check_conversion(original_text=original_text, converted_text=wrong_text, task=task,
                                 configuration_path=configuration_path)

    # The other tasks never get it
    assert "view_training_targets" not in add_required_settings(
        configuration_text=DIAGNOSIS_MODES_TEXT, task="classification", configuration_path=configuration_path)


# Classification head of a task given by its placeholder, written before the class layer flag, trained from random
# weights (experiment folder null) or transferred from another run, and the lines of the flag the conversion adds
CLASSIFICATION_HEAD_TEXT = """ExperimentConfiguration:
  task: {task}
ClassificationHead:
  fully_connected: [128]
  pretrained:
    experiment_folder: {experiment_folder}
    iteration: null
    freeze: False
    learning_rate_multiplier: 1.0
"""
CLASS_LAYER_TEXT = (
    "    # True also loads the class layer: source classes (its data.json) first in order or by name, others random;"
    " needs\n    # experiment_folder. False loads the hidden layers only, the class layer random for any classes (HRCL"
    " token).\n    class_layer: {class_layer}\n")


def write_class_layer_text(configuration_text: str, class_layer: str) -> str:
    """
    Writes the class layer flag into a classification head text as the conversion does, right after 'freeze'.

    Args:
        configuration_text (str): A text of CLASSIFICATION_HEAD_TEXT.
        class_layer (str): "True" or "False".

    Returns:
        str: The text holding the flag.
    """
    return configuration_text.replace("    freeze: False\n",
                                      "    freeze: False\n" + CLASS_LAYER_TEXT.format(class_layer=class_layer))


def test_conversion_adds_the_class_layer_flag_to_the_classification_heads(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the class layer flag of the classification head, with its comment lines, right
    after 'freeze' in its 'pretrained' block, for the classification-like tasks: False for a head trained from random
    weights, True for a head transferred from another run, which loaded its class layer, so that the run names and the
    parameter groups of the saved runs stay; the check refuses a transferred head written False, the files of the
    other tasks are left as they are, and convert_fixed_settings converts a run configuration with its backup.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"

    # The flag of every head, False without source run and True with one
    for task in ["classification", "sequence_labelling", "frame_selection"]:
        for experiment_folder, class_layer in [("null", "False"), ('"/runs/source"', "True")]:
            original_text = add_distillation_section(configuration_text=CLASSIFICATION_HEAD_TEXT.format(
                task=task, experiment_folder=experiment_folder), task=task)
            converted_text = add_required_settings(configuration_text=original_text, task=task,
                                                   configuration_path=configuration_path)
            assert converted_text == write_class_layer_text(configuration_text=original_text, class_layer=class_layer)
            assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                    configuration_path=configuration_path) == []

    # A transferred head written False would change its runs, and a task without classification head gets nothing
    transferred_text = add_distillation_section(configuration_text=CLASSIFICATION_HEAD_TEXT.format(
        task="classification", experiment_folder='"/runs/source"'), task="classification")
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: ClassificationHead\.pretrained\.class_layer\.$"):
        check_conversion(original_text=transferred_text, task="classification", configuration_path=configuration_path,
                         converted_text=write_class_layer_text(configuration_text=transferred_text, class_layer="False"))
    detection_text = CLASSIFICATION_HEAD_TEXT.format(task="object_detection", experiment_folder="null")
    assert add_required_settings(configuration_text=detection_text, task="object_detection",
                                 configuration_path=configuration_path) == detection_text

    # A run configuration converted with its backup next to it
    run_folder = tmp_path / "runs" / "CLS_run"
    run_folder.mkdir(parents=True)
    (run_folder / "training_configuration.yaml").write_text(data=transferred_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[tmp_path / "runs"], configuration_folders=[], write_files=True,
                                             backup_suffix="_before_class_layer")
    assert converted_paths == [run_folder / "training_configuration.yaml"]
    assert (run_folder / "training_configuration.yaml").read_text(encoding="utf-8") == write_class_layer_text(
        configuration_text=transferred_text, class_layer="True")
    assert (run_folder / "training_configuration_before_class_layer.yaml").read_text(
        encoding="utf-8") == transferred_text


def test_conversion_adds_the_unlabelled_images_only_setting_to_the_classification_files(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes 'unlabelled_images_only: False', with its comment lines, right after
    'unlabelled_batch_size' in the 'Distillation' section of a classification file written before it, the teacher of
    its runs classifying every image, and that the 'Distillation' section of an object detection file written before
    2026-12-26 gets it at the same place, with its ignore score at null after the score of its teacher boxes, the
    values of the runs trained before these settings.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    setting_text = "".join(f"  {line}\n" for line in DISTILLATION_CLASSIFICATION_UNLABELLED_IMAGES_ONLY_LINES)

    # A classification section without the setting gets it after the unlabelled batch size
    converted_classification_text = write_class_layer_text(configuration_text=add_distillation_section(
        configuration_text=CLASSIFICATION_HEAD_TEXT.format(task="classification", experiment_folder="null"),
        task="classification"), class_layer="False")
    assert converted_classification_text.count(setting_text) == 1
    original_text = converted_classification_text.replace(setting_text, "")
    converted_text = add_required_settings(configuration_text=original_text, task="classification",
                                           configuration_path=configuration_path)
    assert converted_text == converted_classification_text
    assert check_conversion(original_text=original_text, converted_text=converted_text, task="classification",
                            configuration_path=configuration_path) == []

    # An object detection section written before its new settings gets them all, each at its place, the draft
    # holding the neck section of the detection files
    converted_detection_text = add_distillation_section(configuration_text=CLASSIFICATION_HEAD_TEXT.format(
        task="object_detection", experiment_folder="null") + NECK_SECTION_TEXT, task="object_detection")
    original_detection_text = converted_detection_text
    for added_lines in [DISTILLATION_CLASSIFICATION_UNLABELLED_IMAGES_ONLY_LINES,
                        DISTILLATION_DETECTION_IGNORE_SCORE_LINES]:
        added_text = "".join(f"  {line}\n" for line in added_lines)
        assert original_detection_text.count(added_text) == 1
        original_detection_text = original_detection_text.replace(added_text, "")
    original_settings = yaml.safe_load(stream=original_detection_text)["Distillation"]
    assert list(original_settings) == ["teacher_experiment_folder", "teacher_iteration", "teacher_averaged_weights",
                                       "temperature", "weight", "unlabelled_data_folder", "unlabelled_batch_size",
                                       "pseudo_label_score_threshold"]
    converted_text = add_required_settings(configuration_text=original_detection_text, task="object_detection",
                                           configuration_path=configuration_path)
    assert converted_text == converted_detection_text
    assert check_conversion(original_text=original_detection_text, converted_text=converted_text,
                            task="object_detection", configuration_path=configuration_path) == []
    converted_settings = yaml.safe_load(stream=converted_text)["Distillation"]
    assert {key: converted_settings[key] for key in converted_settings if key not in original_settings} == {
        "unlabelled_images_only": False, "pseudo_label_ignore_score_threshold": None}


# Optimization section written before the weight initialization, the lines of the setting the conversion adds after
# the cosine minimum, and the same section once converted
WEIGHT_INITIALIZATION_OPTIMIZATION_TEXT = """Optimization:
  # Final cosine learning rate, as a fraction of the learning rate (cosine only).
  minimum_learning_rate_ratio: 0.01
  exponential_moving_average:
    activated: False
"""
WEIGHT_INITIALIZATION_TEXT = "".join(f"  {line}\n" for line in OPTIMIZATION_WEIGHT_INITIALIZATION_LINES)
CONVERTED_WEIGHT_INITIALIZATION_OPTIMIZATION_TEXT = WEIGHT_INITIALIZATION_OPTIMIZATION_TEXT.replace(
    "  minimum_learning_rate_ratio: 0.01\n", "  minimum_learning_rate_ratio: 0.01\n" + WEIGHT_INITIALIZATION_TEXT)


@pytest.mark.parametrize(argnames="task", argvalues=["classification", "object_detection", "keypoint_detection",
                                                     "sequence_labelling", "self_supervised"])
def test_conversion_adds_the_pytorch_weight_initialization_to_every_task(tmp_path: Path, task: str) -> None:
    """
    Verifies that the conversion writes 'weight_initialization: "pytorch"', with its comment lines, right after
    'minimum_learning_rate_ratio' in the 'Optimization' section of the files of every task written before it, whose
    runs started from the PyTorch default weights, and that the check refuses a converted file lacking the setting or
    choosing the He initialisation, which would change its runs.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task (str): The task of the converted file.
    """
    # A file of the task, the object detection holding its neck section
    configuration_path = tmp_path / "configuration.yaml"
    neck_text = NECK_SECTION_TEXT if task == "object_detection" else ""
    original_text = add_distillation_section(configuration_text=f"ExperimentConfiguration:\n  task: {task}\n"
                                                                f"{WEIGHT_INITIALIZATION_OPTIMIZATION_TEXT}{neck_text}",
                                             task=task)
    expected_text = original_text.replace(WEIGHT_INITIALIZATION_OPTIMIZATION_TEXT,
                                          CONVERTED_WEIGHT_INITIALIZATION_OPTIMIZATION_TEXT)
    converted_text = add_required_settings(configuration_text=original_text, task=task,
                                           configuration_path=configuration_path)
    assert converted_text == expected_text
    assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                            configuration_path=configuration_path) == []

    # Conversions without the setting, or choosing the He initialisation, are refused
    for wrong_text in [original_text, expected_text.replace('"pytorch"', '"he"')]:
        with pytest.raises(expected_exception=ValueError,
                           match=r"than the fixed ones: Optimization\.weight_initialization\.$"):
            check_conversion(original_text=original_text, converted_text=wrong_text, task=task,
                             configuration_path=configuration_path)


# Transferable heads of the detection tasks and of the keypoint detection written before their class layer flag, with
# the settings and the neck (with its transfer, last) added before it, the detection and keypoint heads trained from
# random weights or transferred (placeholder), the mask heads transferred, then the texts of the flags the conversion
# adds after 'freeze'
HEADS_TEXT = """ExperimentConfiguration:
  task: {task}
Detector:
  total_training_samples: 256
  box_loss: "smooth_l1"
  shared: False
  nms_iou_threshold: 0.5
  nms_criterion: "iou"
  nms_distance_exponent: 1.0
  pretrained:
    experiment_folder: {experiment_folder}
    iteration: null
    freeze: False
    learning_rate_multiplier: 1.0
MaskHead:
  upsampling: "transposed"
  skip_blocks_at_pool_size: []
  image_branch_convolutions: [0, 0]
  skip_blocks_at_mask_resolution: []
  fusion_convolutions: [0, 0]
  shared: False
  pretrained:
    experiment_folder: "/runs/source"
    iteration: null
    freeze: True
    learning_rate_multiplier: 1.0
KeypointHead:
  pretrained:
    experiment_folder: {experiment_folder}
    iteration: null
    freeze: False
    learning_rate_multiplier: 1.0
Neck:
  type: "none"
  pretrained:
    experiment_folder: null
    iteration: null
    freeze: False
    learning_rate_multiplier: 1.0
"""
DETECTOR_CLASS_LAYERS_TEXT = (
    "    # True also loads the class layers (classifier, box regressor): source classes (its data.json) first in order"
    " or by\n    # name, others random; needs experiment_folder. False leaves them random for any classes (DRCL"
    " token).\n    class_layers: {class_layers}\n")
MASK_HEAD_CLASS_LAYERS_TEXT = (
    "    # True also loads the class layer (mask predictor): source classes (its data.json) first in order or by "
    "name,\n"
    "    # others random; needs experiment_folder. False leaves it random for any classes (MRCL token).\n"
    "    class_layers: True\n")
KEYPOINT_HEAD_CLASS_LAYERS_TEXT = (
    "    # True also loads the heatmap and tag convolutions: same classes and keypoints in the same order (its"
    " data.json);\n    # needs experiment_folder. False leaves them random for any keypoints, as their HH branch inputs"
    " (KHRCL token).\n    class_layers: {class_layers}\n")


def test_conversion_adds_the_class_layers_flag_to_the_detection_mask_and_keypoint_heads(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the class layer flag of the detection heads (object detection and instance
    segmentation), of the mask heads (instance segmentation) and of the keypoint head (keypoint detection), with its
    comment lines, right after 'freeze' in their 'pretrained' block: False for heads trained from random weights, True
    for heads transferred from another run, which loaded their class layers, so that the run names and the parameter
    groups of the saved runs stay; the heads of the other tasks are left as they are, and the check refuses transferred
    heads written False.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    for experiment_folder, class_layers in [("null", "False"), ('"/runs/source"', "True")]:
        # Flags of the sections of every task, the mask heads being transferred in every text
        expected_insertions = {"object_detection": [("Detector", DETECTOR_CLASS_LAYERS_TEXT)],
                               "instance_segmentation": [("Detector", DETECTOR_CLASS_LAYERS_TEXT),
                                                         ("MaskHead", MASK_HEAD_CLASS_LAYERS_TEXT)],
                               "keypoint_detection": [("KeypointHead", KEYPOINT_HEAD_CLASS_LAYERS_TEXT)]}
        for task, insertions in expected_insertions.items():
            original_text = add_distillation_section(configuration_text=HEADS_TEXT.format(
                task=task, experiment_folder=experiment_folder), task=task)
            expected_text = original_text
            for section_name, flag_text in insertions:
                freeze_line = "    freeze: True\n" if section_name == "MaskHead" else "    freeze: False\n"
                section_start = expected_text.index(f"{section_name}:\n")
                freeze_index = expected_text.index(freeze_line, section_start) + len(freeze_line)
                expected_text = (expected_text[:freeze_index] + flag_text.format(class_layers=class_layers) +
                                 expected_text[freeze_index:])
            converted_text = add_required_settings(configuration_text=original_text, task=task,
                                                   configuration_path=configuration_path)
            assert converted_text == expected_text, task
            assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                    configuration_path=configuration_path) == []

    # Heads of another task left as they are, and transferred detection heads written False refused
    classification_text = HEADS_TEXT.format(task="classification", experiment_folder="null")
    assert add_required_settings(configuration_text=classification_text, task="classification",
                                 configuration_path=configuration_path) == classification_text
    transferred_text = add_distillation_section(configuration_text=HEADS_TEXT.format(
        task="object_detection", experiment_folder='"/runs/source"'), task="object_detection")
    written_false_text = transferred_text.replace(
        "    freeze: False\n", "    freeze: False\n" + DETECTOR_CLASS_LAYERS_TEXT.format(class_layers="False"), 1)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: Detector\.pretrained\.class_layers\.$"):
        check_conversion(original_text=transferred_text, converted_text=written_false_text, task="object_detection",
                         configuration_path=configuration_path)


# Lines the conversion writes after the normalization of the neck section, its 'pretrained' block without source run,
# the normalization of the neck section the detection texts hold, and the detection sections of the files converted
# between the neck and its transfer, holding every other added setting
NECK_PRETRAINED_TEXT = "".join(f"  {line}\n" for line in NECK_PRETRAINED_LINES)
NECK_NORMALIZATION_TEXT = ('  normalization:\n    # "batch", "layer" (over channels) or "none"\n'
                           '    feature_map_normalization: "batch"\n')
DETECTION_TEXT_WITHOUT_NECK_TRANSFER = CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace(NECK_PRETRAINED_TEXT, "")


def test_conversion_adds_the_neck_transfer_to_the_detection_files(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes the 'pretrained' block of the neck without source run, with its comment lines,
    right after the normalization of the neck section of the detection and instance segmentation files written between
    the neck and its transfer, whose necks started from random weights, and only there: a classification file and a
    file holding the block, a loaded neck included, are left as they are, a neck section without normalization is
    refused, the check refuses a converted file lacking the block or loading a neck, which would change its runs, and
    convert_fixed_settings converts a launch file with a backup of the latest suffix.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    assert CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.count(NECK_PRETRAINED_TEXT) == 1
    assert DETECTION_TEXT_WITHOUT_NECK_TRANSFER.count(NECK_NORMALIZATION_TEXT) == 1
    for task in ["object_detection", "instance_segmentation"]:
        original_text = write_task_text(configuration_text=DETECTION_TEXT_WITHOUT_NECK_TRANSFER, task=task)
        converted_text = add_required_settings(configuration_text=original_text, task=task,
                                               configuration_path=configuration_path)
        assert converted_text == write_task_text(configuration_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS,
                                                 task=task)
        assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                                configuration_path=configuration_path) == []

    # Files of another task or already holding the block, a neck loaded from another run included, left as they are
    assert add_required_settings(configuration_text=CONVERTED_CLASSIFICATION_TEXT, task="classification",
                                 configuration_path=configuration_path) == CONVERTED_CLASSIFICATION_TEXT
    loaded_neck_text = CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace(
        'type: "none"', 'type: "feature_pyramid"').replace("    experiment_folder: null\n",
                                                          '    experiment_folder: "/runs/source"\n')
    assert add_required_settings(configuration_text=loaded_neck_text, task="object_detection",
                                 configuration_path=configuration_path) == loaded_neck_text
    assert check_conversion(original_text=loaded_neck_text, converted_text=loaded_neck_text, task="object_detection",
                            configuration_path=configuration_path) == []

    # A neck section without normalization, and conversions without the block or loading a neck
    with pytest.raises(expected_exception=ValueError, match="has no 'Neck.normalization' setting"):
        add_required_settings(configuration_text=DETECTION_TEXT_WITHOUT_NECK_TRANSFER.replace(
            NECK_NORMALIZATION_TEXT, ""), task="object_detection", configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: Neck\.pretrained\.experiment_folder, Neck\.pretrained\.freeze, "
                             r"Neck\.pretrained\.iteration, Neck\.pretrained\.learning_rate_multiplier\.$"):
        check_conversion(original_text=DETECTION_TEXT_WITHOUT_NECK_TRANSFER,
                         converted_text=DETECTION_TEXT_WITHOUT_NECK_TRANSFER, task="object_detection",
                         configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: Neck\.pretrained\.experiment_folder\.$"):
        check_conversion(original_text=DETECTION_TEXT_WITHOUT_NECK_TRANSFER,
                         converted_text=CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS.replace(
                             "    experiment_folder: null\n", '    experiment_folder: "/runs/source"\n'),
                         task="object_detection", configuration_path=configuration_path)

    # A launch file converted with its backup, the original kept in it
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    (configuration_folder / "run-1.yaml").write_text(data=DETECTION_TEXT_WITHOUT_NECK_TRANSFER, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix=DEFAULT_BACKUP_SUFFIX)
    # The default names the latest conversion, the removal of the mask distillation weight of the instance
    # segmentation
    assert DEFAULT_BACKUP_SUFFIX == "_before_mask_distillation_removal"
    assert converted_paths == [configuration_folder / "run-1.yaml"]
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == \
        CONVERTED_DETECTION_TEXT_WITH_ADDED_SETTINGS
    assert (configuration_folder / "previous_configurations" / f"run-1{DEFAULT_BACKUP_SUFFIX}.yaml").read_text(
        encoding="utf-8") == DETECTION_TEXT_WITHOUT_NECK_TRANSFER


# Segmentation decoder written before the renaming of its class layer flag, its section comment naming it
SEGMENTATION_DECODER_TEXT = """ExperimentConfiguration:
  task: {task}
  # Keeps load_class_layers of the decoder as written.
  run_name_suffix: ""
SegmentationDecoder:
  # Decoder of another run; its class convolution and supervision heads need load_class_layers.
  pretrained:
    experiment_folder: "/runs/source"
    freeze: False
    # Also loads the segmentation head and deep supervision heads.
    load_class_layers: True # loaded
    learning_rate_multiplier: 1.0
"""


def test_conversion_renames_the_class_layers_flag_of_the_segmentation_decoder(tmp_path: Path) -> None:
    """
    Verifies that the conversion renames 'SegmentationDecoder.pretrained.load_class_layers' to 'class_layers' in the
    files of the semantic segmentation, keeping its value, its place and its comment, and names it under its new name
    in the comments of the 'SegmentationDecoder' section only; the check refuses a file still holding the former name,
    a file of another task is left as it is, and convert_fixed_settings converts a run configuration with its backup.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    original_text = add_distillation_section(
        configuration_text=SEGMENTATION_DECODER_TEXT.format(task="semantic_segmentation"),
        task="semantic_segmentation")
    expected_text = original_text.replace(
        "    load_class_layers: True # loaded", "    class_layers: True # loaded").replace(
        "supervision heads need load_class_layers.", "supervision heads need class_layers.")
    converted_text = rename_settings(configuration_text=original_text, task="semantic_segmentation")
    assert converted_text == expected_text
    assert "  # Keeps load_class_layers of the decoder as written." in converted_text
    assert check_conversion(original_text=original_text, converted_text=converted_text, task="semantic_segmentation",
                            configuration_path=configuration_path) == []

    # The former name kept refused, and another task left as it is
    with pytest.raises(expected_exception=ValueError, match="SegmentationDecoder.pretrained.class_layers"):
        check_conversion(original_text=original_text, converted_text=original_text, task="semantic_segmentation",
                         configuration_path=configuration_path)
    other_text = SEGMENTATION_DECODER_TEXT.format(task="classification")
    assert rename_settings(configuration_text=other_text, task="classification") == other_text

    # A run configuration converted with its backup next to it
    run_folder = tmp_path / "runs" / "SEG_run"
    run_folder.mkdir(parents=True)
    (run_folder / "training_configuration.yaml").write_text(data=original_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[tmp_path / "runs"], configuration_folders=[], write_files=True,
                                             backup_suffix="_before_class_layers")
    assert converted_paths == [run_folder / "training_configuration.yaml"]
    assert (run_folder / "training_configuration.yaml").read_text(encoding="utf-8") == expected_text
    assert (run_folder / "training_configuration_before_class_layers.yaml").read_text(
        encoding="utf-8") == original_text


def test_conversion_script_without_arguments_prints_its_help(capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the conversion script launched without any argument prints the help of every one of its arguments
    and stops without searching any folder, the folders of every machine being its own.

    Args:
        capsys (pytest.CaptureFixture): The captured console output.
    """
    with pytest.raises(expected_exception=SystemExit) as exit_information:
        parse_conversion_arguments(arguments=[])
    assert exit_information.value.code == 0
    help_text = capsys.readouterr().out
    assert [argument for argument in CONVERSION_SCRIPT_ARGUMENTS if argument not in help_text] == []


def test_conversion_arguments_only_list_by_default(tmp_path: Path) -> None:
    """
    Verifies that the conversion script given a single folder searches no other folder, only lists the files to
    convert and names the backups with DEFAULT_BACKUP_SUFFIX, and that its arguments are the parameters of
    convert_fixed_settings, so that the main block passes them all.

    Args:
        tmp_path (Path): The pytest temporary directory, standing for a launch folder.
    """
    parsed_arguments = parse_conversion_arguments(arguments=["--configuration_folders", str(tmp_path)])
    assert vars(parsed_arguments) == {"run_roots": [], "configuration_folders": [tmp_path], "write_files": False,
                                      "backup_suffix": DEFAULT_BACKUP_SUFFIX}
    assert set(vars(parsed_arguments)) == set(inspect.signature(convert_fixed_settings).parameters)
    assert DEFAULT_BACKUP_SUFFIX.startswith("_before_")


def test_conversion_arguments_reach_every_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that every setting of convert_fixed_settings can be given on the command line, several folders of each
    kind, paths starting with a '~' the shell leaves after '=' being expanded to the home folder.

    Args:
        tmp_path (Path): The pytest temporary directory, standing for the home folder.
        monkeypatch (pytest.MonkeyPatch): Sets the home folder.
    """
    monkeypatch.setenv(name="HOME", value=str(tmp_path))
    for folder_name in ["runs", "other_runs", "launch_files"]:
        (tmp_path / folder_name).mkdir()
    parsed_arguments = parse_conversion_arguments(arguments=[
        "--run_roots", "~/runs", str(tmp_path / "other_runs"), "--configuration_folders=~/launch_files",
        "--write_files", "--backup_suffix", "_before_test"])
    assert vars(parsed_arguments) == {"run_roots": [tmp_path / "runs", tmp_path / "other_runs"],
                                      "configuration_folders": [tmp_path / "launch_files"], "write_files": True,
                                      "backup_suffix": "_before_test"}


@pytest.mark.parametrize(argnames="arguments", argvalues=[
    ["--write_files"],
    ["--backup_suffix", "_before_test"],
    ["--run_roots"],
    ["--configuration_folders", "missing_launch_files"]])
def test_conversion_script_refuses_a_command_line_without_an_existing_folder(arguments: List[str],
                                                                            capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the conversion script stops with its usage and the error, before any file is read, when no folder is
    given or a given folder does not exist, which would otherwise list no file.

    Args:
        arguments (List[str]): The command line arguments.
        capsys (pytest.CaptureFixture): The captured console output.
    """
    with pytest.raises(expected_exception=SystemExit) as exit_information:
        parse_conversion_arguments(arguments=arguments)
    assert exit_information.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_conversion_script_converts_the_folders_of_its_arguments(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that the main block of the conversion script passes every argument to convert_fixed_settings: a launch
    file holding fixed settings is only listed without --write_files, then converted with --write_files, its backup
    named with the given suffix.

    Args:
        tmp_path (Path): The pytest temporary directory, holding the launch folder.
        monkeypatch (pytest.MonkeyPatch): Sets the command line of the script.
    """
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    original_text = CONFIGURATION_TEXT.format(task="classification")
    (configuration_folder / "run-1.yaml").write_text(data=original_text, encoding="utf-8")

    # Listed only, then converted with its backup, as the script run as a module would do
    for extra_arguments in [[], ["--write_files"]]:
        monkeypatch.setattr(target=sys, name="argv", value=[
            conversion_script.__file__, "--configuration_folders", str(configuration_folder), "--backup_suffix",
            "_before_test", *extra_arguments])
        runpy.run_path(path_name=conversion_script.__file__, run_name="__main__")
        if not extra_arguments:
            assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == original_text
            assert not (configuration_folder / "previous_configurations").exists()
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == CONVERTED_CLASSIFICATION_TEXT
    assert (configuration_folder / "previous_configurations" / "run-1_before_test.yaml").read_text(
        encoding="utf-8") == original_text


# Evaluation section of a run of a task given by its placeholder, written before the predictions file setting, with
# the size report, the neck section of the detection tasks and the 'Distillation' section (add_distillation_section)
# so that only the setting is added
EVALUATION_SECTION_TEXT = """ExperimentConfiguration:
  task: {task}
  evaluation:
    per_class_report: True
    size_report: False
    score_threshold: 0.05
    target_precision: 0.9
    error_dumps:
      activated: False
      maximum_per_class_pair: 20
"""


def test_conversion_adds_the_predictions_file_setting_to_the_object_detection_evaluation(tmp_path: Path) -> None:
    """
    Verifies that the conversion writes 'save_predictions: False' with its comment lines right after the target
    precision of the evaluation of the object detection runs written before it, the instance segmentation, which has
    no predictions file, getting nothing, and that the check refuses a converted file lacking the setting or turning
    it on.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    original_text = add_distillation_section(
        configuration_text=EVALUATION_SECTION_TEXT.format(task="object_detection") + NECK_SECTION_TEXT,
        task="object_detection")
    added_text = "".join(f"    {line}\n" for line in EVALUATION_SAVE_PREDICTIONS_LINES)
    expected_text = original_text.replace("target_precision: 0.9\n", "target_precision: 0.9\n" + added_text)
    converted_text = add_required_settings(configuration_text=original_text, task="object_detection",
                                           configuration_path=configuration_path)
    assert converted_text == expected_text
    assert check_conversion(original_text=original_text, converted_text=converted_text, task="object_detection",
                            configuration_path=configuration_path) == []

    # Conversions without the setting, or turning the predictions file on, are refused
    for wrong_text in [original_text, expected_text.replace("save_predictions: False", "save_predictions: True")]:
        with pytest.raises(expected_exception=ValueError,
                           match=r"ExperimentConfiguration\.evaluation\.save_predictions\.$"):
            check_conversion(original_text=original_text, converted_text=wrong_text, task="object_detection",
                             configuration_path=configuration_path)

    # The instance segmentation never gets it
    instance_segmentation_text = EVALUATION_SECTION_TEXT.format(task="instance_segmentation") + NECK_SECTION_TEXT
    assert add_required_settings(configuration_text=instance_segmentation_text, task="instance_segmentation",
                                 configuration_path=configuration_path) == instance_segmentation_text


@pytest.mark.parametrize(argnames="task", argvalues=["object_detection", "instance_segmentation",
                                                     "keypoint_detection", "classification"])
def test_conversion_adds_the_size_report_setting(tmp_path: Path, task: str) -> None:
    """
    Verifies that the conversion writes 'size_report: False' with its comment lines right after the per-class report
    of the evaluation of the object detection, instance segmentation and keypoint detection runs written before it,
    the classification, whose report has no object sizes, getting nothing, and that the check refuses a converted
    detection file lacking the setting.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task (str): The task of the converted file.
    """
    configuration_path = tmp_path / "configuration.yaml"
    original_text = EVALUATION_SECTION_TEXT.format(task=task).replace("    size_report: False\n", "") + \
        "".join(f"    {line}\n" for line in EVALUATION_SAVE_PREDICTIONS_LINES) * (task == "object_detection") + \
        NECK_SECTION_TEXT * (task in ["object_detection", "instance_segmentation"])
    original_text = add_distillation_section(configuration_text=original_text, task=task)
    converted_text = add_required_settings(configuration_text=original_text, task=task,
                                           configuration_path=configuration_path)
    if task == "classification":
        assert converted_text == original_text
        return
    added_text = "".join(f"    {line}\n" for line in EVALUATION_SIZE_REPORT_LINES)
    assert converted_text == original_text.replace("per_class_report: True\n", "per_class_report: True\n" + added_text)
    assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                            configuration_path=configuration_path) == []
    with pytest.raises(expected_exception=ValueError, match=r"ExperimentConfiguration\.evaluation\.size_report\.$"):
        check_conversion(original_text=original_text, converted_text=original_text, task=task,
                         configuration_path=configuration_path)


@pytest.mark.parametrize(argnames="task", argvalues=["classification", "object_detection"])
def test_conversion_adds_the_residual_projections_to_the_backbone_modules(tmp_path: Path, task: str) -> None:
    """
    Verifies that the conversion writes 'residual_projections: False', with its comment lines, right after
    'residual_nets_v2' in the backbone modules of a file of any task written before it, its runs having no projection
    shortcuts, and that the check refuses a converted file lacking the setting.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task (str): The task of the converted file.
    """
    configuration_path = tmp_path / "configuration.yaml"
    original_text = add_distillation_section(configuration_text=(
        f"ExperimentConfiguration:\n  task: {task}\nBackbone:\n  modules:\n    residual_nets: True\n"
        f"    residual_nets_v2: False\n\n    inception: False\n    squeeze_and_excite: True\n"
        f"    attention_starting_block: null\n") + NECK_SECTION_TEXT * (task == "object_detection"),
        task=task)
    converted_text = add_required_settings(configuration_text=original_text, task=task,
                                           configuration_path=configuration_path)
    added_text = "".join(f"    {line}\n" for line in BACKBONE_RESIDUAL_PROJECTIONS_LINES)
    assert converted_text == original_text.replace("residual_nets_v2: False\n",
                                                   "residual_nets_v2: False\n" + added_text)
    assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                            configuration_path=configuration_path) == []
    with pytest.raises(expected_exception=ValueError, match=r"Backbone\.modules\.residual_projections\.$"):
        check_conversion(original_text=original_text, converted_text=original_text, task=task,
                         configuration_path=configuration_path)


@pytest.mark.parametrize(argnames="task", argvalues=["classification", "object_detection", "keypoint_detection",
                                                     "sequence_labelling", "self_supervised"])
def test_conversion_adds_the_attention_starting_block_to_the_backbone_modules(tmp_path: Path, task: str) -> None:
    """
    Verifies that the conversion writes 'attention_starting_block: null', with its comment lines, right after
    'squeeze_and_excite' in the backbone modules of a file of any task written before the attention blocks, whose
    backbones hold convolution blocks only, and that the check refuses a converted file lacking the setting or starting
    attention blocks, which would change its runs.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task (str): The task of the converted file.
    """
    configuration_path = tmp_path / "configuration.yaml"
    original_text = add_distillation_section(configuration_text=(
        f"ExperimentConfiguration:\n  task: {task}\nBackbone:\n  modules:\n    residual_nets_v2: False\n"
        f"    residual_projections: False\n    inception: False\n\n"
        f"    # Squeeze and excitation.\n    squeeze_and_excite: True\n\n  last_max_pooling: False\n")
        + NECK_SECTION_TEXT * (task == "object_detection"), task=task)
    converted_text = add_required_settings(configuration_text=original_text, task=task,
                                           configuration_path=configuration_path)
    added_text = "".join(f"    {line}\n" for line in BACKBONE_ATTENTION_STARTING_BLOCK_LINES)
    assert converted_text == original_text.replace("squeeze_and_excite: True\n",
                                                   "squeeze_and_excite: True\n" + added_text)
    assert check_conversion(original_text=original_text, converted_text=converted_text, task=task,
                            configuration_path=configuration_path) == []

    # Conversions without the setting, or starting attention blocks, are refused
    for wrong_text in [original_text, converted_text.replace("attention_starting_block: null",
                                                             "attention_starting_block: 5")]:
        with pytest.raises(expected_exception=ValueError, match=r"Backbone\.modules\.attention_starting_block\.$"):
            check_conversion(original_text=original_text, converted_text=wrong_text, task=task,
                             configuration_path=configuration_path)


# Lines of the two removed ConvNeXt settings, off, as the configuration files held them from 2026-12-13 to 2026-12-17
BACKBONE_CONVNEXT_TEXT = (
    "    # ConvNeXt blocks (https://arxiv.org/abs/2201.03545) from block 3: 7x7 depthwise convolution, layer norm,\n"
    "    # 4x inverted bottleneck, GELU, layer scale. No inception, residual_nets_v2 or residual_projections; CNX3 "
    "token.\n"
    "    convnext: False\n\n"
    "    # Stochastic depth of the ConvNeXt layers, ramped from 0 to this rate at the last layer; 0.0 without "
    "convnext.\n"
    "    drop_path_rate: 0.0\n\n")


def test_conversion_removes_the_convnext_settings(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the conversion removes 'convnext' and 'drop_path_rate', off, with their comment lines, from the
    files holding them, so that their runs load again, and that a file of a run with ConvNeXt blocks, which the code
    no longer builds, is reported and left as it was.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    expected_text = CONVERTED_CLASSIFICATION_TEXT
    original_text = expected_text.replace("    squeeze_and_excite: True\n",
                                          f"{BACKBONE_CONVNEXT_TEXT}    squeeze_and_excite: True\n")
    convnext_text = original_text.replace("convnext: False\n", "convnext: True\n")
    (tmp_path / "run-1.yaml").write_text(data=convnext_text, encoding="utf-8")
    (tmp_path / "run-2.yaml").write_text(data=original_text, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[tmp_path], write_files=True,
                                             backup_suffix=DEFAULT_BACKUP_SUFFIX)
    assert converted_paths == [tmp_path / "run-2.yaml"]
    assert (tmp_path / "run-2.yaml").read_text(encoding="utf-8") == expected_text
    assert (tmp_path / "run-1.yaml").read_text(encoding="utf-8") == convnext_text
    assert "Backbone.modules.convnext True" in capsys.readouterr().out


# Heads of a self-supervised file trained with the DINO method while SimCLR and Barlow Twins existed, before the Gram
# anchoring: the method and the settings of the three methods, those of DINO last
THREE_METHODS_HEAD_TEXT = """ExperimentConfiguration:
  task: self_supervised
ProjectionHead:
  fully_connected: [1024, 256]
  fully_connected_normalization: "none"
  # "simclr", "barlow_twins" or "dino".
  method: "dino"
  simclr:
    # Temperature dividing the similarities.
    temperature: 0.2
  barlow_twins:
    # Weight of the off-diagonal terms.
    off_diagonal_weight: 0.005
  # Settings of DINO.
  dino:
    # Prototypes scored by the heads.
    number_prototypes: 4096
    number_local_views: 4
    local_view_size: 64
    teacher_temperature_warmup_iterations: 30000
    prototype_freeze_iterations: 1000
"""

# The same file without the blocks of SimCLR and Barlow Twins, its 'method' key kept with its comment
METHOD_AND_DINO_HEAD_TEXT = """ExperimentConfiguration:
  task: self_supervised
ProjectionHead:
  fully_connected: [1024, 256]
  fully_connected_normalization: "none"
  # "simclr", "barlow_twins" or "dino".
  method: "dino"
  # Settings of DINO.
  dino:
    # Prototypes scored by the heads.
    number_prototypes: 4096
    number_local_views: 4
    local_view_size: 64
    teacher_temperature_warmup_iterations: 30000
    prototype_freeze_iterations: 1000
"""

# The file of a run written while DINO was the only method, without 'method' key
DINO_HEAD_TEXT = METHOD_AND_DINO_HEAD_TEXT.replace('  # "simclr", "barlow_twins" or "dino".\n  method: "dino"\n', "")

# Lines the conversion adds: the 'gram_anchoring' block after the last setting of DINO, the 'method' key after the
# normalization of the heads, and the 'lejepa' block after the one of DINO, with the 4 local views of 64 pixels of
# the file
PROJECTION_HEAD_GRAM_ANCHORING_TEXT = "".join(f"    {line}\n" for line in
                                              PROJECTION_HEAD_DINO_GRAM_ANCHORING_LINES)
PROJECTION_HEAD_METHOD_TEXT = "".join(f"  {line}\n" for line in PROJECTION_HEAD_METHOD_LINES)
PROJECTION_HEAD_LEJEPA_TEXT = "".join(f"  {line}\n" for line in PROJECTION_HEAD_LEJEPA_LINES).format(
    number_local_views=4, local_view_size=64)
CONVERTED_THREE_METHODS_HEAD_TEXT = (METHOD_AND_DINO_HEAD_TEXT + PROJECTION_HEAD_GRAM_ANCHORING_TEXT +
                                     PROJECTION_HEAD_LEJEPA_TEXT)
CONVERTED_DINO_HEAD_TEXT = DINO_HEAD_TEXT.replace(
    '  fully_connected_normalization: "none"\n',
    f'  fully_connected_normalization: "none"\n{PROJECTION_HEAD_METHOD_TEXT}') + \
    PROJECTION_HEAD_GRAM_ANCHORING_TEXT + PROJECTION_HEAD_LEJEPA_TEXT


def test_conversion_removes_the_settings_of_simclr_and_barlow_twins(tmp_path: Path) -> None:
    """
    Verifies the conversion of the 'ProjectionHead' section of a self-supervised file trained with the DINO method:
    the blocks of SimCLR and Barlow Twins are removed with their comment lines, the 'method' key is kept, the
    settings of DINO keep theirs and get the 'gram_anchoring' block, off, the 'lejepa' block is added after them with
    the local views of the file, no value of the run changes, a converted file is left as it is, the files of the
    other tasks get nothing, and a conversion without the Gram anchoring or turning it on is refused.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    text_without_methods = remove_fixed_settings(configuration_text=THREE_METHODS_HEAD_TEXT, task="self_supervised")
    assert text_without_methods == METHOD_AND_DINO_HEAD_TEXT
    converted_text = add_required_settings(configuration_text=text_without_methods, task="self_supervised",
                                           configuration_path=configuration_path)
    assert converted_text == CONVERTED_THREE_METHODS_HEAD_TEXT
    assert check_conversion(original_text=THREE_METHODS_HEAD_TEXT, converted_text=converted_text,
                            task="self_supervised", configuration_path=configuration_path) == []
    converted_head = yaml.safe_load(converted_text)["ProjectionHead"]
    assert converted_head["method"] == "dino"
    assert converted_head["dino"]["gram_anchoring"] == {
        "activated": False, "start_iteration": 100000, "teacher_iteration": None, "weight": 2.0,
        "local_loss_weight": 0.5, "update_interval": 10000, "maximum_updates": 3,
        "teacher_resolution_factor": 1}
    assert converted_head["lejepa"] == {"regularization_weight": 0.05, "number_local_views": 4, "local_view_size": 64}
    assert list(converted_head) == ["fully_connected", "fully_connected_normalization", "method", "dino", "lejepa"]

    # A converted file is not converted twice, and the classification files hold no projection head to complete
    assert remove_fixed_settings(configuration_text=converted_text, task="self_supervised") == converted_text
    assert add_required_settings(configuration_text=converted_text, task="self_supervised",
                                 configuration_path=configuration_path) == converted_text
    classification_text = DINO_HEAD_TEXT.replace("task: self_supervised", "task: classification")
    assert add_required_settings(configuration_text=classification_text, task="classification",
                                 configuration_path=configuration_path) == classification_text

    # Conversions without the Gram anchoring block or turning the anchoring on are refused
    with pytest.raises(expected_exception=ValueError, match=r"ProjectionHead\.dino\.gram_anchoring"):
        check_conversion(original_text=THREE_METHODS_HEAD_TEXT, converted_text=METHOD_AND_DINO_HEAD_TEXT,
                         task="self_supervised", configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: ProjectionHead\.dino\.gram_anchoring\.activated\.$"):
        check_conversion(original_text=THREE_METHODS_HEAD_TEXT,
                         converted_text=converted_text.replace("activated: False", "activated: True"),
                         task="self_supervised", configuration_path=configuration_path)


def test_conversion_adds_the_method_and_the_lejepa_block_to_the_dino_files(tmp_path: Path) -> None:
    """
    Verifies the conversion of a self-supervised file written while DINO was the only method, without 'method' key:
    the key is added after the normalization of the heads with the value "dino", the method of its runs, and the
    'lejepa' block after the one of DINO with the local views of the file, so that the file trains with LeJEPA by
    changing its 'method' key alone. A converted file is left as it is, and a conversion without the key, naming
    another method or giving the LeJEPA block other local views is refused.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    configuration_path = tmp_path / "configuration.yaml"
    assert remove_fixed_settings(configuration_text=DINO_HEAD_TEXT, task="self_supervised") == DINO_HEAD_TEXT
    converted_text = add_required_settings(configuration_text=DINO_HEAD_TEXT, task="self_supervised",
                                           configuration_path=configuration_path)
    assert converted_text == CONVERTED_DINO_HEAD_TEXT
    assert check_conversion(original_text=DINO_HEAD_TEXT, converted_text=converted_text, task="self_supervised",
                            configuration_path=configuration_path) == []
    converted_head = yaml.safe_load(converted_text)["ProjectionHead"]
    assert list(converted_head) == ["fully_connected", "fully_connected_normalization", "method", "dino", "lejepa"]
    assert converted_head["method"] == "dino"
    assert converted_head["lejepa"] == {"regularization_weight": 0.05, "number_local_views": 4, "local_view_size": 64}
    assert add_required_settings(configuration_text=converted_text, task="self_supervised",
                                 configuration_path=configuration_path) == converted_text

    # Refused conversions: no 'method' key, another method than the one of the runs, other local views for LeJEPA
    with pytest.raises(expected_exception=ValueError, match=r"ProjectionHead\.method"):
        check_conversion(original_text=DINO_HEAD_TEXT,
                         converted_text=converted_text.replace(PROJECTION_HEAD_METHOD_TEXT, ""),
                         task="self_supervised", configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError, match=r"than the fixed ones: ProjectionHead\.method\.$"):
        check_conversion(original_text=DINO_HEAD_TEXT,
                         converted_text=converted_text.replace('method: "dino"', 'method: "lejepa"'),
                         task="self_supervised", configuration_path=configuration_path)
    with pytest.raises(expected_exception=ValueError,
                       match=r"than the fixed ones: ProjectionHead\.lejepa\.number_local_views\.$"):
        check_conversion(original_text=DINO_HEAD_TEXT,
                         converted_text=converted_text.replace(
                             PROJECTION_HEAD_LEJEPA_TEXT,
                             PROJECTION_HEAD_LEJEPA_TEXT.replace("number_local_views: 4", "number_local_views: 2")),
                         task="self_supervised", configuration_path=configuration_path)

    # A file whose head holds no normalization setting has no place for the key
    with pytest.raises(expected_exception=ValueError, match=r"ProjectionHead\.fully_connected_normalization"):
        add_required_settings(configuration_text=DINO_HEAD_TEXT.replace('  fully_connected_normalization: "none"\n',
                                                                        ""),
                              task="self_supervised", configuration_path=configuration_path)


def test_files_trained_with_simclr_or_barlow_twins_stay_as_records(tmp_path: Path,
                                                                   capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the files of the runs trained with SimCLR and Barlow Twins, which the code no longer trains, are
    reported and left as they were, with or without the settings of the DINO method, next to a file trained with it,
    which is converted.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    record_texts = {"run-1.yaml": THREE_METHODS_HEAD_TEXT.replace('method: "dino"', 'method: "simclr"'),
                    "run-2.yaml": THREE_METHODS_HEAD_TEXT[:THREE_METHODS_HEAD_TEXT.index("  # Settings of DINO.")
                                                          ].replace('method: "dino"', 'method: "barlow_twins"')}
    for file_name, record_text in record_texts.items():
        (tmp_path / file_name).write_text(data=record_text, encoding="utf-8")
    (tmp_path / "run-3.yaml").write_text(data=THREE_METHODS_HEAD_TEXT, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[tmp_path], write_files=True,
                                             backup_suffix=DEFAULT_BACKUP_SUFFIX)
    assert converted_paths == [tmp_path / "run-3.yaml"]
    assert (tmp_path / "run-3.yaml").read_text(encoding="utf-8") == CONVERTED_THREE_METHODS_HEAD_TEXT
    assert {file_name: (tmp_path / file_name).read_text(encoding="utf-8") for file_name in record_texts} == record_texts
    printed_output = capsys.readouterr().out
    assert "ProjectionHead.method 'simclr'" in printed_output
    assert "ProjectionHead.method 'barlow_twins'" in printed_output


# Data section of a self-supervised file written before the removal of the grouped batches, off, with their comments
GROUPED_BATCHES_DATA_TEXT = """ExperimentConfiguration:
  task: self_supervised
Data:
  label_mapping:
    # Must be "multi_class" (self-supervised).
    mode: "multi_class"
  # Grouped batches (related images): rebuilt every pass from blocks of images_per_block images sharing a labels.json
  # "groups" value (e.g. {"camera": "c042"}); no keys: random batches, partial keys: error; test not grouped.
  grouped_batches:
    # Turns grouped batches on, random batches otherwise.
    activated: False
    # Attribute shared by the images of a block.
    block_key: "camera"
    # Images per block, an integer >= 2 dividing the batch size (batch_size / images_per_block blocks per batch).
    images_per_block: 32
    # Attribute shared by every image of a batch (e.g. "site", its blocks from cameras of one site), or null for blocks
    # of any value.
    batch_key: null
  # Self-supervised views: two global views and the local views of every training and validation image.
  data_augmentation:
    activated: True
"""

# The same file once converted: the block gone with the comment lines above it, the settings around it untouched
DATA_TEXT_WITHOUT_GROUPED_BATCHES = """ExperimentConfiguration:
  task: self_supervised
Data:
  label_mapping:
    # Must be "multi_class" (self-supervised).
    mode: "multi_class"
  # Self-supervised views: two global views and the local views of every training and validation image.
  data_augmentation:
    activated: True
"""


def test_conversion_removes_the_grouped_batches(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the conversion removes the 'grouped_batches' block of the 'Data' section of a self-supervised file,
    off, with its comment lines, so that its runs load again, no value of the run changing and a converted file being
    left as it is, and that a file of a run trained with grouped batches, which the code no longer builds, is
    reported and left as it was, next to a file without them, which is converted with its backup.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed messages.
    """
    configuration_path = tmp_path / "configuration.yaml"
    converted_text = remove_fixed_settings(configuration_text=GROUPED_BATCHES_DATA_TEXT, task="self_supervised")
    assert converted_text == DATA_TEXT_WITHOUT_GROUPED_BATCHES
    assert check_conversion(original_text=GROUPED_BATCHES_DATA_TEXT, converted_text=converted_text,
                            task="self_supervised", configuration_path=configuration_path) == []
    assert remove_fixed_settings(configuration_text=converted_text, task="self_supervised") == converted_text

    # A conversion keeping the block is refused
    with pytest.raises(expected_exception=ValueError, match=r"than the fixed ones: Data\.grouped_batches"):
        check_conversion(original_text=GROUPED_BATCHES_DATA_TEXT, converted_text=GROUPED_BATCHES_DATA_TEXT,
                         task="self_supervised", configuration_path=configuration_path)

    # A launch folder with a file trained with grouped batches, a record, and a file without them, converted
    grouped_text = GROUPED_BATCHES_DATA_TEXT.replace("    activated: False\n", "    activated: True\n")
    configuration_folder = tmp_path / "launch_files"
    configuration_folder.mkdir()
    (configuration_folder / "run-1.yaml").write_text(data=grouped_text, encoding="utf-8")
    (configuration_folder / "run-2.yaml").write_text(data=GROUPED_BATCHES_DATA_TEXT, encoding="utf-8")
    converted_paths = convert_fixed_settings(run_roots=[], configuration_folders=[configuration_folder],
                                             write_files=True, backup_suffix=DEFAULT_BACKUP_SUFFIX)
    assert converted_paths == [configuration_folder / "run-2.yaml"]
    assert (configuration_folder / "run-2.yaml").read_text(encoding="utf-8") == DATA_TEXT_WITHOUT_GROUPED_BATCHES
    backup_folder = configuration_folder / "previous_configurations"
    assert (backup_folder / f"run-2{DEFAULT_BACKUP_SUFFIX}.yaml").read_text(encoding="utf-8") == \
        GROUPED_BATCHES_DATA_TEXT
    assert (configuration_folder / "run-1.yaml").read_text(encoding="utf-8") == grouped_text
    assert not (backup_folder / f"run-1{DEFAULT_BACKUP_SUFFIX}.yaml").exists()
    printed_output = capsys.readouterr().out
    assert "Not converted, its runs staying as records" in printed_output
    assert "Data.grouped_batches.activated True" in printed_output
