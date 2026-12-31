"""
Checks of the configuration sections shared by every task: ExperimentConfiguration, Data, Backbone, the 'pretrained'
settings of the transferable components and Optimization, after the refusal of the settings and sections removed
from the configuration files. Run first by configuration_checker.py, before the checks of the task sections, and reused
by the task checks (e.g. refusing the sequence normalization for the image tasks, the geometric augmentation types
moving the image only for the tasks with boxes, masks or keypoints, the error images settings of the
classification-like and detection tasks, or the loss weights of the detection tasks).
"""

import math
import re

from typing import Any, Dict, List

from vision_training.configuration_processing.configuration_values import (BACKBONE_FEATURE_MAP_NORMALIZATIONS,
                                                                           check_boolean_flags, check_positive_integers,
                                                                           check_probability_value,
                                                                           get_configuration_value, is_number)
from vision_training.data.augmentations import (AUGMENTATION_TYPES, IMAGE_ONLY_AUGMENTATION_TYPES,
                                                SELF_SUPERVISED_AUGMENTATION_STRENGTHS,
                                                SUPERVISED_AUGMENTATION_STRENGTHS)
from vision_training.data.loaders import NUMBER_LOADER_WORKERS, PREFETCH_BATCHES
from vision_training.evaluation.classification.classification_metrics import TOP_K_ACCURACY_CLASSES
from vision_training.models.backbones.backbone import (ATTENTION_MINIMUM_STARTING_BLOCK, INCEPTION_STARTING_BLOCK,
                                                       MAXIMUM_GLOBAL_ATTENTION_TOKENS)
from vision_training.models.components.attention_block import ATTENTION_HEAD_CHANNELS
from vision_training.models.components.convolution_block import BATCH_NORMALIZATION_MOMENTUM
from vision_training.models.components.weight_initialization import WEIGHT_INITIALIZATIONS


# Label mapping modes handled by the configuration loader
VALID_LABEL_MODES = ["binary", "multi_class"]

# Channels of the images given by the loaders of every task (BGR) and taken by the exported models
IMAGE_CHANNELS = 3

# Characters of the suffix of the run names: letters, digits, '-' and '.', so that the suffix stays one section of the
# name ('_' separating the sections) and inside the experiment folder ('/' separating the folders)
RUN_NAME_SUFFIX_PATTERN = re.compile(pattern=r"[A-Za-z0-9.-]+")

# Optimizers and learning rate schedules of the 'Optimization' section
VALID_OPTIMIZERS = ["adam", "adamw", "sgd"]
VALID_LEARNING_RATE_SCHEDULES = ["constant", "cosine"]

# Tasks whose samples are sequences of frames (or pairs of them), the only ones holding the sequence augmentation
# settings 'independent_frames' and 'shuffle_frames'
SEQUENCE_TASKS = ["sequence_classification", "sequence_labelling", "sequence_comparison", "frame_selection"]

# Batch normalization momentums removed from the configuration files, every component using
# BATCH_NORMALIZATION_MOMENTUM, by the path of the setting with the name of its component in the messages
FIXED_MOMENTUM_COMPONENTS = {"Backbone.normalization.batch_normalization_momentum": "backbone",
                             "ClassificationHead.batch_normalization_momentum": "classification head",
                             "RegionProposal.normalization.batch_normalization_momentum": "region proposal heads",
                             "Detector.normalization.batch_normalization_momentum": "detection heads",
                             "MaskHead.normalization.batch_normalization_momentum": "mask heads",
                             "SegmentationDecoder.batch_normalization_momentum": "segmentation decoder",
                             "HRNet.normalization.batch_normalization_momentum": "high resolution network",
                             "ProjectionHead.batch_normalization_momentum": "self-supervised heads"}

# Self-supervised methods removed from the code, by the name of their block in the 'ProjectionHead' section of the
# files written before their removal, with their display name
REMOVED_SELF_SUPERVISED_METHODS = {"simclr": "SimCLR", "barlow_twins": "Barlow Twins"}

# Weights of the box, feature map and region proposal distillation losses of the 'Distillation' section of the object
# detection and of the instance segmentation, and of the mask distillation loss of the latter, removed with their losses
REMOVED_DISTILLATION_WEIGHTS = ["box_weight", "feature_weight", "proposal_weight", "mask_weight"]

# Settings and sections removed from the configuration files, refused with what replaced them so that the settings of
# a file written before are never silently ignored, as (replacement, tasks still holding the setting): the random views
# of the self-supervised task, now drawn by the types of 'Data.data_augmentation', its SimCLR and Barlow Twins methods,
# its grouped batches, the view losses of the image classifier, the settings that always took the same value, now fixed
# in the code, the distillation losses of the detection tasks that improved no student, and the renamed settings
REMOVED_SETTINGS = {
    "Data.view_augmentation": ("the self-supervised task draws its views with the types of "
                               "'Data.data_augmentation', whose strengths are hard-coded "
                               "(SELF_SUPERVISED_AUGMENTATION_STRENGTHS of vision_training/data/augmentations.py), so "
                               "its probabilities go to those types", []),
    "ClassificationHead.view_losses": ("the image classifier no longer has losses on a second view of every image",
                                       []),
    **{f"ProjectionHead.{method_name}": (f"the self-supervised task no longer trains with {display_name}, which "
                                         f"collapsed too easily, its methods being \"dino\" and \"lejepa\" "
                                         f"('ProjectionHead.method')", [])
       for method_name, display_name in REMOVED_SELF_SUPERVISED_METHODS.items()},
    "Data.grouped_batches": ("the self-supervised task always draws its batches at random, the batches grouped by the "
                             "\"groups\" of the samples having been removed with SimCLR, whose negatives they made "
                             "harder", []),
    "ExperimentConfiguration.evaluation.top_k": (f"the top-k accuracy counts the {TOP_K_ACCURACY_CLASSES} most "
                                                 f"probable classes (TOP_K_ACCURACY_CLASSES), the frame selection "
                                                 f"alone keeping the setting as the number of candidate frames of its "
                                                 f"deployment", ["frame_selection"]),
    "ExperimentConfiguration.tracking.log_artifacts": ("the files of every tracked run are sent to MLflow as "
                                                       "artifacts", []),
    "ExperimentConfiguration.resume_training": ("a run always resumes from the last checkpoint of its folder; to "
                                                "train from scratch, set another 'run_name_suffix' or "
                                                "'experiment_folder', or move the run folder away", []),
    "ExperimentConfiguration.diagnosis_modes.compute_model_size": ("the parameters of the model are always printed at launch, in the Export Sizes panel", []),
    "ExperimentConfiguration.diagnosis_modes.verbose": ("the verbose mode no longer exists", []),
    "Optimization.mixed_precision": ("the training and validation forward passes always run in bfloat16 (mixed "
                                     "precision), the weights and the test evaluation staying in float32", []),
    "Optimization.gradient_clipping_norm": ("the optimizer steps with the gradients of the backward pass as they "
                                            "are, the DINO method of the self-supervised task alone clipping them, to "
                                            "a fixed norm", []),
    "Data.loading": (f"every loader reads its batches with {NUMBER_LOADER_WORKERS} worker processes "
                     f"(NUMBER_LOADER_WORKERS of vision_training/data/loaders.py), each preparing "
                     f"{PREFETCH_BATCHES} batches in advance (PREFETCH_BATCHES)", []),
    "Backbone.modules.inception_starting_block": (f"inception modules start at block {INCEPTION_STARTING_BLOCK} "
                                                  f"(INCEPTION_STARTING_BLOCK of "
                                                  f"vision_training/models/backbones/backbone.py)", []),
    "Backbone.modules.convnext": ("the ConvNeXt blocks were removed, far behind the residual convolution blocks when "
                                  "trained from scratch (stage 15 of documentation/architecture_benchmarking/"
                                  "classification/experiment_plan.md)", []),
    "Backbone.modules.drop_path_rate": ("the stochastic depth only acted on the ConvNeXt blocks, removed with them",
                                        []),
    **{key_path: (f"the batch normalization of the {component_name} follows its batch statistics with a momentum of "
                  f"{BATCH_NORMALIZATION_MOMENTUM} (BATCH_NORMALIZATION_MOMENTUM)", [])
       for key_path, component_name in FIXED_MOMENTUM_COMPONENTS.items()},
    "RegionProposal.strict_fallback_assignment": ("the anchor made foreground for an object it does not overlap the "
                                                  "most always targets the object it overlaps the most, as the region "
                                                  "proposal network of torchvision", []),
    **{f"{section_name}.localisation_loss_beta": (f"the smooth L1 localisation losses of the region proposal network "
                                                  f"and of the detection heads have a beta of 1/9 "
                                                  f"(LOCALISATION_LOSS_BETA of "
                                                  f"vision_training/losses/detection_losses.py)", [])
       for section_name in ["RegionProposal", "Detector"]},
    "RegionProposal.box_loss": ("the region proposal network always uses the smooth L1 box loss on the offsets "
                                "(REGION_PROPOSAL_BOX_LOSS of vision_training/losses/detection_losses.py), the CIoU "
                                "box loss being an option of the detection heads only ('Detector.box_loss')", []),
    "RegionProposal.anchor_centres": ("the anchors are centred on the cell corners (column x stride, as the "
                                      "AnchorGenerator of torchvision), the anchors centred on the cell centres having "
                                      "tied with them in stage 8 of the detection benchmark", []),
    "MaskHead.mask_scoring": ("the masks are ranked by the class scores of their detections, the mask IoU heads of "
                              "Mask Scoring R-CNN having been removed with stage 8 of the instance segmentation "
                              "benchmark, dropped before its launch", []),
    **{f"Distillation.{weight_name}": ("the box, feature map, region proposal and mask distillation losses of the "
                                       "object detection and of the instance segmentation were removed, none having "
                                       "improved a student and the region proposal one slowing its training "
                                       "(documentation/reference/training_reference.md), the teacher keeping the class "
                                       "probabilities of the sampled proposals and its boxes and masks on the "
                                       "unlabelled images", [])
       for weight_name in REMOVED_DISTILLATION_WEIGHTS},
    "Data.data_augmentation.independent_frames": ("only the sequence tasks draw the photometric augmentation types "
                                                  "frame by frame, the other tasks having no frames", SEQUENCE_TASKS),
    "Data.data_augmentation.shuffle_frames": ("only the sequence tasks shuffle the frames of their samples, the other "
                                              "tasks having no frames", SEQUENCE_TASKS),
    "SegmentationDecoder.pretrained.load_class_layers": ("it is now 'SegmentationDecoder.pretrained.class_layers', "
                                                         "the name of the class layer flags of the detection, mask "
                                                         "and keypoint heads (scripts/configuration_processing/"
                                                         "convert_fixed_settings.py renames it in a saved run)", [])}

# Name of the component of every section whose 'pretrained' settings initialise it with the one of another run, used
# in the messages
PRETRAINED_COMPONENT_NAMES = {"Backbone": "backbone", "TemporalModel": "temporal module",
                              "ClassificationHead": "classification head",
                              "SegmentationDecoder": "segmentation decoder", "RegionProposal": "region proposal heads",
                              "Detector": "detection heads", "MaskHead": "mask heads",
                              "HRNet": "high resolution network", "KeypointHead": "keypoint head",
                              "Neck": "neck"}

# Flag of the 'pretrained' block of the sections whose component has class layers, False by default: True loads the
# class layers with the component (every source class then having to be a class of the new run, or every keypoint
# channel the same keypoint), False leaves them random so that a run of other classes still gets the other layers.
# The class layers of the segmentation decoder are the segmentation head and the deep supervision heads, outside it;
# those of the keypoint head are its heatmap and tag layers
PRETRAINED_CLASS_LAYER_KEYS = {"ClassificationHead": "class_layer", "SegmentationDecoder": "class_layers",
                               "Detector": "class_layers", "MaskHead": "class_layers", "KeypointHead": "class_layers"}

# Sections whose component holds its class layers and whose 'pretrained' block can leave them out (the flag of
# PRETRAINED_CLASS_LAYER_KEYS): False loads every layer of the component but its class layers (CLASS_LAYERS of
# model_transfer.py, and KEYPOINT_CHANNEL_LAYERS for the keypoint head), which keep the random initialisation of the new
# run whatever the classes of both runs and learn at its learning rate, e.g. the hidden layers of an ImageNet head for a
# run of unrelated classes, the run name adding '<prefix>RCL'; True also loads the class layers. The class layers of the
# segmentation decoder lie outside it, loaded by load_segmentation_class_layers with True only
CLASS_LAYER_OPTION_SECTIONS = ["ClassificationHead", "Detector", "MaskHead", "KeypointHead"]


def check_removed_settings(experiment_configuration: Dict[str, Any], model_configuration: Dict[str, Any]) -> List[str]:
    """
    Refuses the settings and sections of REMOVED_SETTINGS, removed from the configuration files, naming what replaced
    each of them, except in the configurations of the tasks still holding the setting (the sequence settings of the
    sequence tasks, the number of candidate frames of the frame selection). Run by configuration_checker.py before
    every other check, since a file written before the removal also lacks the keys added with it, and the first
    missing key stops the other checks without saying why.

    Args:
        experiment_configuration (Dict[str, Any]): The processed 'ExperimentConfiguration' section, giving the task.
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every removed setting found.
    """
    # Nest the experiment section under its name so that every key path matches its location in the YAML file
    configuration = {"ExperimentConfiguration": experiment_configuration, **model_configuration}
    task = experiment_configuration["task"] if "task" in experiment_configuration else None
    errors = []
    for key_path, (replacement, holding_tasks) in REMOVED_SETTINGS.items():
        if task in holding_tasks:
            continue

        # Walk down to the section holding the removed key, a missing section holding nothing
        *parent_keys, removed_key = key_path.split(".")
        section = configuration
        for parent_key in parent_keys:
            section = section[parent_key] if isinstance(section, dict) and parent_key in section else None
        if isinstance(section, dict) and removed_key in section:
            errors.append(f"'{key_path}' was removed: {replacement}. Delete it from the configuration file.")
    return errors


def check_experiment_configuration(experiment_configuration: Dict[str, Any], valid_tasks: List[str]) -> List[str]:
    """
    Verifies the task, the run name suffix, the training loop settings, the per-class report switch, the number of
    sample images and the MLflow tracking settings of the 'ExperimentConfiguration' section consumed by the trainers.

    Args:
        experiment_configuration (Dict[str, Any]): The processed experiment configuration.
        valid_tasks (List[str]): The tasks that can be trained, i.e. those with registered configuration checks.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []

    # Nest the section under its name so that every reported key path matches its location in the YAML file
    configuration = {"ExperimentConfiguration": experiment_configuration}

    # Task trained by the configuration, selecting the trainer, the model and the task-specific checks
    task = get_configuration_value(configuration=configuration, key_path="ExperimentConfiguration.task")
    if task not in valid_tasks:
        errors.append(f"'ExperimentConfiguration.task' must be one of {valid_tasks}, got {task!r}.")

    # Suffix appended as the last section of the run name (build_run_name), null for none
    run_name_suffix = get_configuration_value(configuration=configuration,
                                              key_path="ExperimentConfiguration.run_name_suffix")
    if run_name_suffix is not None and (not isinstance(run_name_suffix, str) or
                                        RUN_NAME_SUFFIX_PATTERN.fullmatch(string=run_name_suffix) is None):
        errors.append(f"'ExperimentConfiguration.run_name_suffix' must be null or a non-empty string of letters, "
                      f"digits, '-' and '.', got {run_name_suffix!r}.")

    # Counts driving the training loop, logging and checkpointing
    errors += check_positive_integers(configuration=configuration,
                                      key_paths=["ExperimentConfiguration.batch_size",
                                                 "ExperimentConfiguration.information_dump",
                                                 "ExperimentConfiguration.weight_saving_iterations",
                                                 "ExperimentConfiguration.number_iterations"], allow_zero=False)

    # Intermediate checkpoints (saved without test evaluation) must be more frequent than the evaluated ones, 0 for none
    intermediate_saving_errors = check_positive_integers(
        configuration=configuration, key_paths=["ExperimentConfiguration.intermediate_weight_saving_iterations"],
        allow_zero=True)
    errors += intermediate_saving_errors
    weight_saving_iterations = get_configuration_value(configuration=configuration,
                                                       key_path="ExperimentConfiguration.weight_saving_iterations")
    intermediate_weight_saving_iterations = get_configuration_value(
        configuration=configuration, key_path="ExperimentConfiguration.intermediate_weight_saving_iterations")
    if not intermediate_saving_errors and isinstance(weight_saving_iterations, int) and \
            0 < weight_saving_iterations <= intermediate_weight_saving_iterations:
        errors.append(f"'ExperimentConfiguration.intermediate_weight_saving_iterations' "
                      f"({intermediate_weight_saving_iterations}) must be smaller than "
                      f"'ExperimentConfiguration.weight_saving_iterations' ({weight_saving_iterations}).")
    errors += check_positive_integers(configuration=configuration,
                                      key_paths=["ExperimentConfiguration.validation_iteration_ratio"], allow_zero=True)

    # Fixed test samples drawn with their targets and predictions at every evaluation, 0 for none
    errors += check_positive_integers(configuration=configuration,
                                      key_paths=["ExperimentConfiguration.evaluation.number_sample_images"],
                                      allow_zero=True)

    # The optimizer requires a strictly positive learning rate
    learning_rate = get_configuration_value(configuration=configuration,
                                            key_path="ExperimentConfiguration.learning_rate")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
        errors.append(f"'ExperimentConfiguration.learning_rate' must be > 0, got {learning_rate!r}.")

    # Flags toggling the resumption on changed data, the per-class part of the evaluation reports, the diagnosis modes
    # and the MLflow tracking
    errors += check_boolean_flags(configuration=configuration,
                                  key_paths=["ExperimentConfiguration.allow_data_change_on_resume",
                                             "ExperimentConfiguration.evaluation.per_class_report",
                                             "ExperimentConfiguration.diagnosis_modes.compute_receptive_field",
                                             "ExperimentConfiguration.diagnosis_modes.view_input_images",
                                             "ExperimentConfiguration.diagnosis_modes.benchmark_speed",
                                             "ExperimentConfiguration.tracking.activated"])

    # Address of the MLflow server and name of the MLflow experiment, null for the local database and the task name
    for key_path in ["ExperimentConfiguration.tracking.tracking_uri",
                     "ExperimentConfiguration.tracking.experiment_name"]:
        tracking_value = get_configuration_value(configuration=configuration, key_path=key_path)
        if tracking_value is not None and (not isinstance(tracking_value, str) or not tracking_value.strip()):
            errors.append(f"'{key_path}' must be null or a non-empty string, got {tracking_value!r}.")

    return errors


def check_data_configuration(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies the 'Data' section: augmentation types with the grid of random_black_out, label mapping mode and the
    input image size, the sequence augmentation settings being checked by the sequence tasks
    (check_sequence_settings). The image size must be a positive even integer, its divisibility by every
    max pooling layer of the Backbone being checked by check_backbone_configuration, and a multiple of the grid size of
    random_jigsaw when it is activated.

    Args:
        model_configuration (Dict[str, Any]): The model configuration containing the 'Data' section.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []

    # Resizing flag and global augmentation settings
    errors += check_boolean_flags(configuration=model_configuration,
                                  key_paths=["Data.image_settings.keep_ratio", "Data.data_augmentation.activated"])
    errors += check_probability_value(
        value=get_configuration_value(configuration=model_configuration, key_path="Data.data_augmentation.probability"),
        key_path="Data.data_augmentation.probability")


    # Every supported augmentation type must be configured, and no unknown type may be listed
    augmentation_types = get_configuration_value(configuration=model_configuration,
                                                 key_path="Data.data_augmentation.types")
    unknown_types = sorted(set(augmentation_types) - set(AUGMENTATION_TYPES))
    if unknown_types:
        errors.append(f"'Data.data_augmentation.types' contains unknown augmentation types {unknown_types}, "
                      f"supported types are {AUGMENTATION_TYPES}.")

    # Each augmentation type has its own activation flag and probability
    for augmentation_type in AUGMENTATION_TYPES:
        key_prefix = f"Data.data_augmentation.types.{augmentation_type}"
        errors += check_boolean_flags(configuration=model_configuration, key_paths=[f"{key_prefix}.activated"])
        errors += check_probability_value(
            value=get_configuration_value(configuration=model_configuration, key_path=f"{key_prefix}.probability"),
            key_path=f"{key_prefix}.probability")

    # Only the binary and multi-class label mappings are handled by the configuration loader
    label_mode = get_configuration_value(configuration=model_configuration, key_path="Data.label_mapping.mode")
    if label_mode not in VALID_LABEL_MODES:
        errors.append(f"'Data.label_mapping.mode' must be one of {VALID_LABEL_MODES}, got {label_mode!r}.")

    # The image size must be even, the number of halvings it must survive depending on the Backbone
    image_size = get_configuration_value(configuration=model_configuration, key_path="Data.image_settings.size")
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1 or image_size % 2 != 0:
        errors.append(f"'Data.image_settings.size' must be a positive even integer, got {image_size!r}.")

    # Rows and columns of the grid of random_black_out, within the side of the network input
    grid_size_key_path = "Data.data_augmentation.types.random_black_out.grid_size"
    errors += check_black_out_grid_size(grid_size=get_configuration_value(configuration=model_configuration,
                                                                          key_path=grid_size_key_path),
                                        key_path=grid_size_key_path, image_size=image_size)

    # Pieces of random_jigsaw cut by slicing, of whole pixels only when the side of the network input is a multiple of
    # the grid size of the strengths of every task, so that the training does not stop at its first batch
    jigsaw_key_path = "Data.data_augmentation.types.random_jigsaw.activated"
    jigsaw_grid_sizes = sorted({SUPERVISED_AUGMENTATION_STRENGTHS["jigsaw_grid_size"],
                                SELF_SUPERVISED_AUGMENTATION_STRENGTHS["jigsaw_grid_size"]})
    required_multiple = math.lcm(*jigsaw_grid_sizes)
    image_size_valid = not isinstance(image_size, bool) and isinstance(image_size, int) and image_size >= 1
    if get_configuration_value(configuration=model_configuration, key_path=jigsaw_key_path) is True and \
            image_size_valid and image_size % required_multiple != 0:
        grid_text = " or ".join(f"{grid_size}x{grid_size}" for grid_size in jigsaw_grid_sizes)
        errors.append(f"'Data.image_settings.size' must be a multiple of {required_multiple} when '{jigsaw_key_path}' "
                      f"is True, the jigsaw cutting the image into {grid_text} pieces of whole pixels, got "
                      f"{image_size!r}.")

    return errors


def check_image_task_sequence_settings(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Refuses the sequence normalization of the backbone for the image tasks (classification, object detection...),
    whose samples have no frames, the sequence augmentation settings being refused by check_removed_settings.

    Args:
        model_configuration (Dict[str, Any]): The model configuration containing the 'Backbone' section.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []
    if get_configuration_value(configuration=model_configuration,
                               key_path="Backbone.normalization.feature_map_normalization") == "sequence":
        errors.append("'Backbone.normalization.feature_map_normalization' cannot be 'sequence' for this task, whose "
                      "samples have no frames.")
    return errors


def check_image_only_augmentation_types(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Refuses the geometric augmentation types moving the image only (IMAGE_ONLY_AUGMENTATION_TYPES, the perspective and
    the jigsaw) for the tasks whose targets move with the image, the object detection, the instance segmentation, the
    semantic segmentation and the keypoint detection: DataAugmenter cannot move their boxes, masks or keypoints with
    these types and stops at the first training batch given to one of them.

    Args:
        model_configuration (Dict[str, Any]): The model configuration containing the 'Data' section.

    Returns:
        List[str]: The description of every activated type moving the image only.
    """
    errors = []
    for augmentation_type in IMAGE_ONLY_AUGMENTATION_TYPES:
        key_path = f"Data.data_augmentation.types.{augmentation_type}.activated"
        if get_configuration_value(configuration=model_configuration, key_path=key_path) is True:
            errors.append(f"'{key_path}' must be False for this task: {augmentation_type} moves the image only, and "
                          f"its bounding boxes, masks or keypoints cannot follow it.")
    return errors


def check_backbone_configuration(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies the 'Backbone' section: the convolution blocks, their normalization and modules, the detection block
    indices, and that the image size is a multiple of 2 to the power of the number of pooling layers, so that every
    feature map entering a max pooling is even and halved without losing a row or a column. Otherwise the anchor
    strides of the detection levels (input size // feature map size) and the RoIAlign scales would no longer match the
    feature maps. The output of the last pooling may be odd, no layer halving it again (the keypoint detector checks
    the further halvings of its high resolution network in keypoint_checks.py).

    Args:
        model_configuration (Dict[str, Any]): The model configuration containing the 'Backbone' section.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []
    convolutions = get_configuration_value(configuration=model_configuration, key_path="Backbone.convolutions")
    number_blocks = len(convolutions)

    # Blocks are built in order, so their keys must be the consecutive block numbers "1" to "N"
    expected_block_keys = [str(block_number) for block_number in range(1, number_blocks + 1)]
    if list(convolutions.keys()) != expected_block_keys:
        errors.append(f"'Backbone.convolutions' keys must be {expected_block_keys} in that order, "
                      f"got {list(convolutions.keys())}.")

    # Each block is described by [number of layers, number of output channels]
    malformed_blocks = False
    for block_key, block_definition in convolutions.items():
        if not isinstance(block_definition, list) or len(block_definition) != 2 or \
                not all(isinstance(value, int) and not isinstance(value, bool) and value >= 1
                        for value in block_definition):
            malformed_blocks = True
            errors.append(f"'Backbone.convolutions.{block_key}' must be [number_layers, output_channels] with "
                          f"positive integers, got {block_definition!r}.")

    # The loaders of every task give 3-channel BGR images, and the exports take 3-channel inputs
    input_channels = get_configuration_value(configuration=model_configuration, key_path="Backbone.input_channels")
    if isinstance(input_channels, bool) or input_channels != IMAGE_CHANNELS:
        errors.append(f"'Backbone.input_channels' must be {IMAGE_CHANNELS}, the loaders giving 3-channel BGR images "
                      f"and the exports taking 3-channel inputs, got {input_channels!r}.")
    errors += check_boolean_flags(configuration=model_configuration,
                                  key_paths=["Backbone.last_max_pooling", "Backbone.normalization.input_normalization",
                                             "Backbone.normalization.per_sample_normalization",
                                             "Backbone.modules.squeeze_and_excite", "Backbone.modules.residual_nets",
                                             "Backbone.modules.residual_nets_v2",
                                             "Backbone.modules.residual_projections", "Backbone.modules.inception"])

    # The pre-activation placement is a placement of the residual shortcuts
    residual_nets = get_configuration_value(configuration=model_configuration,
                                            key_path="Backbone.modules.residual_nets")
    residual_nets_v2 = get_configuration_value(configuration=model_configuration,
                                               key_path="Backbone.modules.residual_nets_v2")
    if residual_nets_v2 is True and residual_nets is False:
        errors.append("'Backbone.modules.residual_nets_v2' must be False when 'Backbone.modules.residual_nets' is "
                      "False: it places the residual shortcuts before the activations.")

    # The projection shortcuts project the shortcuts of the original placement only
    residual_projections = get_configuration_value(configuration=model_configuration,
                                                   key_path="Backbone.modules.residual_projections")
    if residual_projections is True and (residual_nets is False or residual_nets_v2 is True):
        errors.append("'Backbone.modules.residual_projections' must be False when 'Backbone.modules.residual_nets' is "
                      "False or 'Backbone.modules.residual_nets_v2' is True: the projection shortcuts are made for "
                      "the residual shortcuts of the original placement.")

    # Feature map normalization strategy of the convolution blocks
    feature_map_normalization = get_configuration_value(configuration=model_configuration,
                                                        key_path="Backbone.normalization.feature_map_normalization")
    if feature_map_normalization not in BACKBONE_FEATURE_MAP_NORMALIZATIONS:
        errors.append(f"'Backbone.normalization.feature_map_normalization' must be one of "
                      f"{BACKBONE_FEATURE_MAP_NORMALIZATIONS}, got {feature_map_normalization!r}.")

    # Every block except the last one is followed by a max pooling layer, the last one only if requested, and every
    # feature map entering a pooling must be even, the size being a multiple of 2 to the power of the poolings
    image_size = get_configuration_value(configuration=model_configuration, key_path="Data.image_settings.size")
    last_max_pooling = get_configuration_value(configuration=model_configuration, key_path="Backbone.last_max_pooling")
    number_pooling_layers = number_blocks - 1 + int(bool(last_max_pooling))
    required_multiple = 2 ** number_pooling_layers
    if isinstance(image_size, int) and not isinstance(image_size, bool) and image_size >= 1 and \
            image_size % required_multiple != 0:
        # The valid sizes around the refused one, the smaller one only when it is positive
        larger_size = (image_size // required_multiple + 1) * required_multiple
        smaller_size = image_size // required_multiple * required_multiple
        nearest_sizes = f"{smaller_size} or {larger_size}" if smaller_size > 0 else f"{larger_size}"
        errors.append(f"'Data.image_settings.size' ({image_size}) must be a multiple of {required_multiple}, 2 to the "
                      f"power of the {number_pooling_layers} Backbone pooling layers, so that every feature map "
                      f"entering a pooling is even, e.g. {nearest_sizes}.")

    # Inception modules start at block INCEPTION_STARTING_BLOCK, which the backbone must reach, and need output
    # channels that are multiples of 8
    inception = get_configuration_value(configuration=model_configuration, key_path="Backbone.modules.inception")
    if inception is True and not malformed_blocks and list(convolutions.keys()) == expected_block_keys:
        if number_blocks < INCEPTION_STARTING_BLOCK:
            errors.append(f"'Backbone.modules.inception' needs at least {INCEPTION_STARTING_BLOCK} blocks in "
                          f"'Backbone.convolutions', inception modules starting at block {INCEPTION_STARTING_BLOCK}, "
                          f"got {number_blocks}.")
        for block_number in range(INCEPTION_STARTING_BLOCK, number_blocks + 1):
            output_channels = convolutions[str(block_number)][1]
            if output_channels % 8 != 0:
                errors.append(f"'Backbone.convolutions.{block_number}' has {output_channels} output channels, "
                              f"inception modules require a multiple of 8.")

    # Attention blocks from 'attention_starting_block' (section 5 of documentation/improving_grade.md)
    errors += check_attention_blocks(model_configuration=model_configuration,
                                     well_formed_blocks=not malformed_blocks and
                                     list(convolutions.keys()) == expected_block_keys)

    errors += check_pretrained_configuration(model_configuration=model_configuration, section_name="Backbone")
    return errors


def check_attention_blocks(model_configuration: Dict[str, Any], well_formed_blocks: bool) -> List[str]:
    """
    Verifies 'Backbone.modules.attention_starting_block', the first of the attention blocks replacing the convolution
    blocks of the backbone up to the last block: null for convolution blocks only, otherwise a block from
    ATTENTION_MINIMUM_STARTING_BLOCK to the last one, every attention block having channels split into heads of
    ATTENTION_HEAD_CHANNELS, and the first one receiving at most MAXIMUM_GLOBAL_ATTENTION_TOKENS tokens at the image
    size, every token attending to every token of its map. Called by check_backbone_configuration, so that a file is
    refused before the Backbone raises the same errors while the model is built.

    Args:
        model_configuration (Dict[str, Any]): The model configuration containing the 'Backbone' section.
        well_formed_blocks (bool): Whether 'Backbone.convolutions' holds the blocks "1" to "N" as [layers, channels],
            so that their channels can be read.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    attention_starting_block = get_configuration_value(configuration=model_configuration,
                                                       key_path="Backbone.modules.attention_starting_block")
    if attention_starting_block is None:
        return []
    convolutions = get_configuration_value(configuration=model_configuration, key_path="Backbone.convolutions")
    number_blocks = len(convolutions)
    if isinstance(attention_starting_block, bool) or not isinstance(attention_starting_block, int) or \
            not ATTENTION_MINIMUM_STARTING_BLOCK <= attention_starting_block <= number_blocks:
        return [f"'Backbone.modules.attention_starting_block' must be null or a block from "
                f"{ATTENTION_MINIMUM_STARTING_BLOCK} to the last block {number_blocks}, got "
                f"{attention_starting_block!r}: the blocks before {ATTENTION_MINIMUM_STARTING_BLOCK} receive maps too "
                f"large for global attention and stay convolution blocks."]
    errors = []

    # Channels of every attention block, split into heads of ATTENTION_HEAD_CHANNELS channels
    if well_formed_blocks:
        for block_number in range(attention_starting_block, number_blocks + 1):
            output_channels = convolutions[str(block_number)][1]
            if output_channels % ATTENTION_HEAD_CHANNELS != 0:
                errors.append(f"'Backbone.convolutions.{block_number}' has {output_channels} output channels, the "
                              f"attention blocks from 'Backbone.modules.attention_starting_block' "
                              f"({attention_starting_block}) require a multiple of {ATTENTION_HEAD_CHANNELS}, the "
                              f"channels of an attention head.")

    # Tokens of the map the first attention block receives, the image halved by the pooling of every block before it
    image_size = get_configuration_value(configuration=model_configuration, key_path="Data.image_settings.size")
    if isinstance(image_size, int) and not isinstance(image_size, bool) and image_size >= 1:
        input_sizes = {block_number: image_size // 2 ** (block_number - 1)
                       for block_number in range(1, number_blocks + 1)}
        number_tokens = input_sizes[attention_starting_block] ** 2
        if number_tokens > MAXIMUM_GLOBAL_ATTENTION_TOKENS:
            allowed_blocks = [block_number
                              for block_number in range(ATTENTION_MINIMUM_STARTING_BLOCK, number_blocks + 1)
                              if input_sizes[block_number] ** 2 <= MAXIMUM_GLOBAL_ATTENTION_TOKENS]
            advice = f"start at block {allowed_blocks[0]} or later" if allowed_blocks else "use smaller images"
            errors.append(f"'Backbone.modules.attention_starting_block' ({attention_starting_block}) gives the first "
                          f"attention block a {input_sizes[attention_starting_block]}x"
                          f"{input_sizes[attention_starting_block]} map at {image_size} pixels, {number_tokens} "
                          f"tokens, more than the {MAXIMUM_GLOBAL_ATTENTION_TOKENS} of global attention: {advice}.")
    return errors


def check_pretrained_configuration(model_configuration: Dict[str, Any], section_name: str) -> List[str]:
    """
    Verifies the 'pretrained' settings of a section (Backbone, TemporalModel, ClassificationHead, SegmentationDecoder,
    RegionProposal, Detector, MaskHead, HRNet, KeypointHead or Neck), which initialise its component with the trained
    one of another run: the source run folder or null, the checkpoint iteration or null for the last one, the freeze
    flag, only meaningful with a source run, and the learning rate multiplier of the transferred component. For the
    backbone, the 'freeze_normalization_parameters' flag keeps the scale and shift of its normalization layers fixed,
    which needs a source run that is not frozen anyway and a backbone with normalization layers. For the segmentation
    decoder, the 'class_layers' flag also loads the segmentation head and the deep supervision heads, and for the
    classification head ('class_layer'), the detection heads, the mask heads and the keypoint head
    (PRETRAINED_CLASS_LAYER_KEYS) the flag loads their class layers with them, True needing a source run. A
    classification head loaded without its class layer needs hidden layers ('fully_connected' not empty), and a keypoint
    head loaded without its keypoint channel layers a hidden width or the higher resolution branch, the only other
    layers they have.
    The source run itself is only read when a new training starts, so that a trained run can still be evaluated and
    exported once its source run is gone.

    Args:
        model_configuration (Dict[str, Any]): The model configuration containing the section.
        section_name (str): The section holding the 'pretrained' settings, a key of PRETRAINED_COMPONENT_NAMES.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []
    component_name = PRETRAINED_COMPONENT_NAMES[section_name]
    key_prefix = f"{section_name}.pretrained"
    experiment_folder = get_configuration_value(configuration=model_configuration,
                                                key_path=f"{key_prefix}.experiment_folder")
    iteration = get_configuration_value(configuration=model_configuration, key_path=f"{key_prefix}.iteration")

    # The source run is given by the path of its folder
    if experiment_folder is not None and not isinstance(experiment_folder, str):
        errors.append(f"'{key_prefix}.experiment_folder' must be null or the path of a run folder, "
                      f"got {experiment_folder!r}.")
    if iteration is not None:
        errors += check_positive_integers(configuration=model_configuration, key_paths=[f"{key_prefix}.iteration"],
                                          allow_zero=False)

    # A random component is never frozen
    freeze_errors = check_boolean_flags(configuration=model_configuration, key_paths=[f"{key_prefix}.freeze"])
    errors += freeze_errors
    freeze = get_configuration_value(configuration=model_configuration, key_path=f"{key_prefix}.freeze")
    if not freeze_errors and experiment_folder is None and freeze:
        errors.append(f"'{key_prefix}.freeze' must be False when '{key_prefix}.experiment_folder' is null: only a "
                      f"transferred {component_name} can be frozen.")

    # Factor of the learning rate of the component, strictly positive
    learning_rate_multiplier =get_configuration_value(configuration=model_configuration,
                                                       key_path=f"{key_prefix}.learning_rate_multiplier")
    if isinstance(learning_rate_multiplier, bool) or not isinstance(learning_rate_multiplier, (int, float)) or \
            learning_rate_multiplier <= 0:
        errors.append(f"'{key_prefix}.learning_rate_multiplier' must be > 0, got {learning_rate_multiplier!r}.")

    # Class layers only loaded from a source run, for the sections holding the flag
    if section_name in PRETRAINED_CLASS_LAYER_KEYS:
        class_layer_key_path = f"{key_prefix}.{PRETRAINED_CLASS_LAYER_KEYS[section_name]}"
        class_layer_errors = check_boolean_flags(configuration=model_configuration, key_paths=[class_layer_key_path])
        errors += class_layer_errors
        loads_class_layers = get_configuration_value(configuration=model_configuration, key_path=class_layer_key_path)
        class_layer_words = "class layer is" if section_name == "ClassificationHead" else "class layers are"
        if not class_layer_errors and experiment_folder is None and loads_class_layers:
            errors.append(f"'{class_layer_key_path}' must be False when '{key_prefix}.experiment_folder' is null: the "
                          f"{class_layer_words} loaded from the source run of the {component_name}.")

        # A classification head without hidden layer, or a keypoint head without hidden width nor higher resolution
        # branch, holds nothing but its class layers
        if not class_layer_errors and experiment_folder is not None and not loads_class_layers:
            if section_name == "ClassificationHead" and get_configuration_value(
                    configuration=model_configuration, key_path="ClassificationHead.fully_connected") == []:
                errors.append(f"'{class_layer_key_path}' must be True when 'ClassificationHead.fully_connected' is "
                              f"[]: a head without hidden layer has nothing to load but its class layer.")
            if section_name == "KeypointHead" and get_configuration_value(
                    configuration=model_configuration, key_path="KeypointHead.hidden_width") == 0 and \
                    get_configuration_value(configuration=model_configuration,
                                            key_path="KeypointHead.higher_resolution") is False:
                errors.append(f"'{class_layer_key_path}' must be True when 'KeypointHead.hidden_width' is 0 and "
                              f"'KeypointHead.higher_resolution' is False: the head has nothing to load but its "
                              f"keypoint channel layers.")
    if section_name != "Backbone":
        return errors

    # The scale and shift of the normalization layers are kept fixed in a transferred backbone that still learns
    normalization_errors = check_boolean_flags(configuration=model_configuration,
                                               key_paths=["Backbone.pretrained.freeze_normalization_parameters"])
    errors += normalization_errors

    # Settings the fixed normalization depends on: the flag itself and the normalization of the backbone
    freeze_normalization = get_configuration_value(configuration=model_configuration,
                                                   key_path="Backbone.pretrained.freeze_normalization_parameters")
    feature_map_normalization = get_configuration_value(
        configuration=model_configuration, key_path="Backbone.normalization.feature_map_normalization")

    # Only a transferred backbone that still learns and has normalization layers can keep them fixed
    if not normalization_errors and freeze_normalization:
        if experiment_folder is None:
            errors.append("'Backbone.pretrained.freeze_normalization_parameters' must be False when "
                          "'Backbone.pretrained.experiment_folder' is null: only the normalization of a transferred "
                          "backbone can be kept fixed.")
        elif freeze is True:
            errors.append("'Backbone.pretrained.freeze_normalization_parameters' must be False when "
                          "'Backbone.pretrained.freeze' is True: a frozen backbone already keeps every parameter "
                          "fixed.")
        if feature_map_normalization == "none":
            errors.append("'Backbone.pretrained.freeze_normalization_parameters' must be False when "
                          "'Backbone.normalization.feature_map_normalization' is 'none': the backbone has no "
                          "normalization layer.")
    return errors


def check_error_dumps_configuration(experiment_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies the 'ExperimentConfiguration.evaluation.error_dumps' settings of the tasks saving their errors as images
    (the classification-like and detection tasks): a boolean switch, and a positive number of images per folder.

    Args:
        experiment_configuration (Dict[str, Any]): The processed experiment configuration.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    # Nest the section under its name so that every reported key path matches its location in the YAML file
    configuration = {"ExperimentConfiguration": experiment_configuration}
    errors = check_boolean_flags(configuration=configuration,
                                 key_paths=["ExperimentConfiguration.evaluation.error_dumps.activated"])
    errors += check_positive_integers(configuration=configuration, allow_zero=False,
                                      key_paths=["ExperimentConfiguration.evaluation.error_dumps."
                                                 "maximum_per_class_pair"])
    return errors


def check_optimization_configuration(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies the 'Optimization' section shared by every task: the optimizer, its weight decay, the learning rate
    schedule (warm-up, cosine decay and its minimum), the starting weights of the model and the moving average of its
    weights, whose decay must be strictly between 0 and 1. The loss weights of the object detection and instance
    segmentation are checked with their task (check_loss_weights_configuration).

    Args:
        model_configuration (Dict[str, Any]): The model configuration containing the 'Optimization' section.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []
    optimizer = get_configuration_value(configuration=model_configuration, key_path="Optimization.optimizer")
    if optimizer not in VALID_OPTIMIZERS:
        errors.append(f"'Optimization.optimizer' must be one of {VALID_OPTIMIZERS}, got {optimizer!r}.")
    learning_rate_schedule = get_configuration_value(configuration=model_configuration,
                                                     key_path="Optimization.learning_rate_schedule")
    if learning_rate_schedule not in VALID_LEARNING_RATE_SCHEDULES:
        errors.append(f"'Optimization.learning_rate_schedule' must be one of {VALID_LEARNING_RATE_SCHEDULES}, "
                      f"got {learning_rate_schedule!r}.")

    # Weight decay and schedule lengths
    weight_decay = get_configuration_value(configuration=model_configuration, key_path="Optimization.weight_decay")
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)) or weight_decay < 0:
        errors.append(f"'Optimization.weight_decay' must be >= 0, got {weight_decay!r}.")
    errors += check_positive_integers(configuration=model_configuration, key_paths=["Optimization.warmup_iterations"],
                                      allow_zero=True)
    errors += check_positive_integers(configuration=model_configuration, key_paths=["Optimization.decay_iterations"],
                                      allow_zero=False)
    errors += check_probability_value(
        value=get_configuration_value(configuration=model_configuration,
                                      key_path="Optimization.minimum_learning_rate_ratio"),
        key_path="Optimization.minimum_learning_rate_ratio")

    # Starting weights of the layers trained from scratch
    weight_initialization = get_configuration_value(configuration=model_configuration,
                                                    key_path="Optimization.weight_initialization")
    if weight_initialization not in WEIGHT_INITIALIZATIONS:
        errors.append(f"'Optimization.weight_initialization' must be one of {WEIGHT_INITIALIZATIONS}, "
                      f"got {weight_initialization!r}.")

    # Moving average of the weights, its decay giving the fraction of the average kept at every step
    errors += check_boolean_flags(configuration=model_configuration,
                                  key_paths=["Optimization.exponential_moving_average.activated"])
    decay = get_configuration_value(configuration=model_configuration,
                                    key_path="Optimization.exponential_moving_average.decay")
    if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not 0 < decay < 1:
        errors.append(f"'Optimization.exponential_moving_average.decay' must be strictly between 0 and 1, "
                      f"got {decay!r}.")
    return errors


def check_loss_weights_configuration(model_configuration: Dict[str, Any], loss_names: List[str]) -> List[str]:
    """
    Verifies 'Optimization.loss_weights', the weight of every loss of the model in the total loss of the training,
    read by the trainers of the tasks weighting their losses (object detection and instance segmentation): exactly one
    weight per loss of the model, keyed by the name of its output, every weight a number >= 0 (0 leaving the layers
    only that loss trains unchanged), and not all 0.

    Args:
        model_configuration (Dict[str, Any]): The processed model sections.
        loss_names (List[str]): The names of the loss outputs of the model of the task.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    loss_weights = get_configuration_value(configuration=model_configuration, key_path="Optimization.loss_weights")
    if not isinstance(loss_weights, dict) or sorted(loss_weights) != sorted(loss_names):
        return [f"'Optimization.loss_weights' must give the weight of exactly the losses {loss_names}, "
                f"got {loss_weights!r}."]

    # Non-negative weights, at least one of them above 0 so that the model has a loss
    errors = [f"'Optimization.loss_weights.{loss_name}' must be a number >= 0, got {weight!r}."
              for loss_name, weight in loss_weights.items() if not is_number(value=weight) or weight < 0]
    if not errors and all(weight == 0 for weight in loss_weights.values()):
        errors.append("'Optimization.loss_weights' cannot all be 0, the model would have no loss.")
    return errors


def check_black_out_grid_size(grid_size: Any, key_path: str, image_size: Any) -> List[str]:
    """
    Verifies the number of rows and columns of the grid of the random_black_out type of the data augmentation of every
    task ('Data.data_augmentation.types.random_black_out.grid_size'): an integer of at least 1, and at most the side of
    the network input, so that every cell holds at least one pixel.

    Args:
        grid_size (Any): The grid size read from the configuration.
        key_path (str): The dotted key path of the grid size, used in the error message.
        image_size (Any): The side of the square network input, 'Data.image_settings.size', the upper bound being left
            unchecked when it is not a positive integer (reported by check_data_configuration).

    Returns:
        List[str]: A single error description if the grid size is invalid, otherwise an empty list.
    """
    image_size_valid = not isinstance(image_size, bool) and isinstance(image_size, int) and image_size >= 1
    if isinstance(grid_size, bool) or not isinstance(grid_size, int) or grid_size < 1 or \
            (image_size_valid and grid_size > image_size):
        return [f"'{key_path}' must be an integer within [1, 'Data.image_settings.size' ({image_size!r})], got "
                f"{grid_size!r}: a grid finer than the image would hide cells holding no pixel."]
    return []
