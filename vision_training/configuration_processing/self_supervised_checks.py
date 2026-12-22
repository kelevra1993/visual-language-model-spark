"""
Checks of the configuration sections specific to the self-supervised task, trained with the DINO method: the data
settings (label mapping of the k-nearest neighbour evaluation, and the data augmentation whose types draw the views of
every image, with the random resized crop of random_crop cutting every view), the grouped batches of
'Data.grouped_batches', the prototype heads of the 'ProjectionHead' section with their Gram anchoring, what the method
needs from the other sections (its teacher, the attention blocks, the size of its local views) and the evaluation
settings. Run by configuration_checker.py for the self-supervised task.
"""

from typing import Any, Dict, List

from vision_training.configuration_processing.common_checks import check_image_task_sequence_settings
from vision_training.configuration_processing.configuration_values import (check_boolean_flags,
                                                                           check_positive_integers,
                                                                           get_configuration_value, is_number)

# Reductions of 'ProjectionHead.global_pooling' giving the representation, the image token of a view: a flattened
# feature map would change its size between the global and the local views
VALID_REPRESENTATION_POOLINGS = ["average", "max"]

# Normalizations of 'ProjectionHead.fully_connected_normalization': the heads score the hidden tokens of a batch,
# sometimes one or none, which a batch normalization cannot normalize
VALID_PROTOTYPE_HEAD_NORMALIZATIONS = ["layer", "none"]

# Factors of 'ProjectionHead.dino.gram_anchoring.teacher_resolution_factor': the Gram teacher sees the global views
# at their size, or enlarged twice as in the DINOv3 refinement recipe
VALID_GRAM_TEACHER_RESOLUTION_FACTORS = [1, 2]


def check_self_supervised_data_configuration(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies the data settings of the self-supervised task: a multi-class label mapping whose class indices are 0 to
    K-1 (the classes of the k-nearest neighbour evaluation, possibly none for a dataset without labels), and the data
    augmentation on, its types drawing the views of every image (DataAugmenter.create_views and create_local_views),
    with random_crop, the random resized crop giving the global and the local views their areas and their sizes, on
    and drawn for every view (probability 1.0).

    Args:
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []

    # The evaluation classes are the mapped classes, indexed from 0 without gaps
    label_mode = get_configuration_value(configuration=model_configuration, key_path="Data.label_mapping.mode")
    if label_mode != "multi_class":
        errors.append(f"'Data.label_mapping.mode' must be 'multi_class' for the self-supervised task (the mapping file "
                      f"gives the class of every category for the k-nearest neighbour evaluation), got {label_mode!r}.")
    else:
        class_indices = sorted(set(get_configuration_value(configuration=model_configuration,
                                                           key_path="Data.label_dictionary").values()))
        if class_indices != list(range(len(class_indices))):
            errors.append(f"The classes of the label mapping file must be indexed 0 to K-1 without gaps, "
                          f"got {class_indices}.")

    # The types of the data augmentation draw the views of every image, which would otherwise be the image itself
    if get_configuration_value(configuration=model_configuration, key_path="Data.data_augmentation.activated") is False:
        errors.append("'Data.data_augmentation.activated' must be True for the self-supervised task: its types draw "
                      "the views of every image, which would otherwise all be the image itself.")

    # The random resized crop is drawn for every view, giving the global and the local views their areas and sizes
    crop_key_prefix = "Data.data_augmentation.types.random_crop"
    crop_probability = get_configuration_value(configuration=model_configuration,
                                               key_path=f"{crop_key_prefix}.probability")
    if get_configuration_value(configuration=model_configuration, key_path=f"{crop_key_prefix}.activated") is not True:
        errors.append(f"'{crop_key_prefix}.activated' must be True for the self-supervised task: the random resized "
                      f"crop cuts the global and the local views of every image.")
    elif is_number(value=crop_probability) and crop_probability != 1.0:
        errors.append(f"'{crop_key_prefix}.probability' must be 1.0 for the self-supervised task, got "
                      f"{crop_probability!r}: the random resized crop is drawn for every view.")
    return errors


def check_projection_head_configuration(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies the 'ProjectionHead' section, the settings of the DINO and iBOT heads: the pooling giving the image token,
    the layers (at least the bottleneck layer), the normalization of the hidden layers, the prototypes, the local
    views, the warm-up and freeze iterations, and the Gram anchoring (check_gram_anchoring_configuration).

    Args:
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []

    global_pooling = get_configuration_value(configuration=model_configuration,
                                             key_path="ProjectionHead.global_pooling")
    if global_pooling not in VALID_REPRESENTATION_POOLINGS:
        errors.append(f"'ProjectionHead.global_pooling' must be one of {VALID_REPRESENTATION_POOLINGS}, got "
                      f"{global_pooling!r}: the image token of a view keeps its size between the global and the local "
                      f"views.")

    # Layers of the heads, the last one being the bottleneck, each with a positive number of units
    fully_connected = get_configuration_value(configuration=model_configuration,
                                              key_path="ProjectionHead.fully_connected")
    if not isinstance(fully_connected, list) or not fully_connected or not all(
            isinstance(units, int) and not isinstance(units, bool) and units >= 1 for units in fully_connected):
        errors.append(f"'ProjectionHead.fully_connected' must be a non-empty list of positive integers, the last one "
                      f"being the bottleneck size, got {fully_connected!r}.")

    # Normalization of the hidden layers, which needs at least one of them
    fully_connected_normalization = get_configuration_value(
        configuration=model_configuration, key_path="ProjectionHead.fully_connected_normalization")
    if fully_connected_normalization not in VALID_PROTOTYPE_HEAD_NORMALIZATIONS:
        errors.append(f"'ProjectionHead.fully_connected_normalization' must be one of "
                      f"{VALID_PROTOTYPE_HEAD_NORMALIZATIONS}, got {fully_connected_normalization!r}: the heads score "
                      f"the hidden tokens of a batch, sometimes one or none.")
    elif fully_connected_normalization != "none" and isinstance(fully_connected, list) and len(fully_connected) == 1:
        errors.append("'ProjectionHead.fully_connected_normalization' must be 'none' when "
                      "'ProjectionHead.fully_connected' holds the bottleneck layer only: the heads have no hidden "
                      "layer to normalize.")

    # Counts of the method: at least two prototypes and a local view of one pixel, the other counts from 0
    errors += check_positive_integers(configuration=model_configuration,
                                      key_paths=["ProjectionHead.dino.local_view_size"], allow_zero=False)
    errors += check_positive_integers(configuration=model_configuration,
                                      key_paths=["ProjectionHead.dino.number_local_views",
                                                 "ProjectionHead.dino.teacher_temperature_warmup_iterations",
                                                 "ProjectionHead.dino.prototype_freeze_iterations"], allow_zero=True)
    number_prototypes = get_configuration_value(configuration=model_configuration,
                                                key_path="ProjectionHead.dino.number_prototypes")
    if isinstance(number_prototypes, bool) or not isinstance(number_prototypes, int) or number_prototypes < 2:
        errors.append(f"'ProjectionHead.dino.number_prototypes' must be an integer >= 2, got {number_prototypes!r}.")
    errors += check_gram_anchoring_configuration(model_configuration=model_configuration)
    return errors


def check_gram_anchoring_configuration(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies the 'ProjectionHead.dino.gram_anchoring' settings, the late phase of a run that keeps the
    similarities between the positions of the final feature map close to those of an earlier teacher, read by the
    self-supervised trainer at every step once activated: the switch, the iteration the anchoring starts after,
    the checkpoint giving the first Gram teacher (null, or an iteration up to the start), the weights of the Gram
    loss and of the DINO loss of the local views, the refreshes of the Gram teacher and the factor of its input
    size.

    Args:
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    section_path = "ProjectionHead.dino.gram_anchoring"
    errors = check_boolean_flags(configuration=model_configuration, key_paths=[f"{section_path}.activated"])

    # Iterations and counts: the start and the number of refreshes from 0, an interval of at least one iteration
    errors += check_positive_integers(configuration=model_configuration,
                                      key_paths=[f"{section_path}.start_iteration",
                                                 f"{section_path}.maximum_updates"], allow_zero=True)
    errors += check_positive_integers(configuration=model_configuration,
                                      key_paths=[f"{section_path}.update_interval"], allow_zero=False)

    # Checkpoint of the first Gram teacher: none, or one saved no later than the start of the anchoring
    start_iteration = get_configuration_value(configuration=model_configuration,
                                              key_path=f"{section_path}.start_iteration")
    teacher_iteration = get_configuration_value(configuration=model_configuration,
                                                key_path=f"{section_path}.teacher_iteration")
    if teacher_iteration is not None:
        if isinstance(teacher_iteration, bool) or not isinstance(teacher_iteration, int) or teacher_iteration < 1:
            errors.append(f"'{section_path}.teacher_iteration' must be null or an integer >= 1, the iteration of "
                          f"a checkpoint of the run, got {teacher_iteration!r}.")
        elif isinstance(start_iteration, int) and not isinstance(start_iteration, bool) and \
                teacher_iteration > start_iteration:
            errors.append(f"'{section_path}.teacher_iteration' ({teacher_iteration}) must be at most "
                          f"'{section_path}.start_iteration' ({start_iteration}): the first Gram teacher is a "
                          f"checkpoint saved before the anchoring starts.")

    # Weights of the Gram loss and of the DINO loss of the local views once the anchoring has started
    for key_name in ["weight", "local_loss_weight"]:
        value = get_configuration_value(configuration=model_configuration, key_path=f"{section_path}.{key_name}")
        if not is_number(value=value) or value < 0.0:
            errors.append(f"'{section_path}.{key_name}' must be a number >= 0, got {value!r}.")

    # Input of the Gram teacher: the global views at their size, or enlarged twice
    resolution_factor = get_configuration_value(configuration=model_configuration,
                                                key_path=f"{section_path}.teacher_resolution_factor")
    if isinstance(resolution_factor, bool) or resolution_factor not in VALID_GRAM_TEACHER_RESOLUTION_FACTORS:
        errors.append(f"'{section_path}.teacher_resolution_factor' must be one of "
                      f"{VALID_GRAM_TEACHER_RESOLUTION_FACTORS}, got {resolution_factor!r}.")
    return errors


def check_dino_method_configuration(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies what the DINO method of the self-supervised task needs from the other sections: the moving average of the
    weights on, which is its teacher, attention blocks in the backbone, whose first one takes the mask token, and
    local views whose side every pooling of the backbone halves, no larger than the global views.

    Args:
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []

    # The teacher is the moving average of the weights of the run
    if get_configuration_value(configuration=model_configuration,
                               key_path="Optimization.exponential_moving_average.activated") is not True:
        errors.append("'Optimization.exponential_moving_average.activated' must be True for the "
                      "self-supervised task: the moving average of the weights is its teacher.")

    # The mask token replaces the hidden tokens at the first attention block
    if get_configuration_value(configuration=model_configuration,
                               key_path="Backbone.modules.attention_starting_block") is None:
        errors.append("'Backbone.modules.attention_starting_block' must be set for the self-supervised task: "
                      "its mask token replaces the hidden tokens at the first attention block.")

    # Side of the local views: halved by every pooling of the backbone, and no larger than the global views
    number_local_views = get_configuration_value(configuration=model_configuration,
                                                 key_path="ProjectionHead.dino.number_local_views")
    local_view_size = get_configuration_value(configuration=model_configuration,
                                              key_path="ProjectionHead.dino.local_view_size")
    image_size = get_configuration_value(configuration=model_configuration, key_path="Data.image_settings.size")
    convolutions = get_configuration_value(configuration=model_configuration, key_path="Backbone.convolutions")
    last_max_pooling = get_configuration_value(configuration=model_configuration, key_path="Backbone.last_max_pooling")
    valid_sizes = all(isinstance(value, int) and not isinstance(value, bool) and value >= 1
                      for value in [number_local_views, local_view_size, image_size])
    if valid_sizes and isinstance(convolutions, dict) and convolutions:
        required_multiple = 2 ** (len(convolutions) - 1 + int(bool(last_max_pooling)))
        if local_view_size % required_multiple != 0:
            errors.append(f"'ProjectionHead.dino.local_view_size' ({local_view_size}) must be a multiple of "
                          f"{required_multiple}, 2 to the power of the Backbone pooling layers, like "
                          f"'Data.image_settings.size'.")
        if local_view_size > image_size:
            errors.append(f"'ProjectionHead.dino.local_view_size' ({local_view_size}) must be at most "
                          f"'Data.image_settings.size' ({image_size}), the side of the global views.")
    return errors


def check_grouped_batches_configuration(experiment_configuration: Dict[str, Any],
                                        model_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies the 'Data.grouped_batches' section of the self-supervised task, whose batches gather blocks of images
    sharing an attribute of their "groups" (vision_training/data/grouped_batch_sampler.py): the activated flag, the
    block key (a string), the batch key (null or a string) and the number of images of a block, an integer of at least
    2 that divides the batch size when the section is on, so that a batch holds a whole number of blocks while a batch
    size changed with the section off needs no change of the section.

    Args:
        experiment_configuration (Dict[str, Any]): The processed experiment configuration, giving the batch size.
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = check_boolean_flags(configuration=model_configuration, key_paths=["Data.grouped_batches.activated"])
    activated = get_configuration_value(configuration=model_configuration, key_path="Data.grouped_batches.activated")

    # Attribute shared by the images of a block, and the one shared by every image of a batch when given
    block_key = get_configuration_value(configuration=model_configuration, key_path="Data.grouped_batches.block_key")
    if not isinstance(block_key, str) or not block_key:
        errors.append(f"'Data.grouped_batches.block_key' must be a non-empty string, got {block_key!r}.")
    batch_key = get_configuration_value(configuration=model_configuration, key_path="Data.grouped_batches.batch_key")
    if batch_key is not None and (not isinstance(batch_key, str) or not batch_key):
        errors.append(f"'Data.grouped_batches.batch_key' must be null or a non-empty string, got {batch_key!r}.")

    # Images of a block, a whole number of blocks filling a batch when the section is on, the batch size being checked
    # by the common checks
    images_per_block = get_configuration_value(configuration=model_configuration,
                                               key_path="Data.grouped_batches.images_per_block")
    batch_size = experiment_configuration["batch_size"]
    batch_size_valid = isinstance(batch_size, int) and not isinstance(batch_size, bool) and batch_size >= 1
    if isinstance(images_per_block, bool) or not isinstance(images_per_block, int) or images_per_block < 2:
        errors.append(f"'Data.grouped_batches.images_per_block' must be an integer >= 2, got {images_per_block!r}.")
    elif activated is True and batch_size_valid and batch_size % images_per_block != 0:
        errors.append(f"'Data.grouped_batches.images_per_block' ({images_per_block}) must divide "
                      f"'ExperimentConfiguration.batch_size' ({batch_size}) when the grouped batches are on: a batch "
                      f"holds a whole number of blocks.")
    return errors


def check_self_supervised_evaluation_configuration(experiment_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies the settings of the self-supervised task in 'ExperimentConfiguration': the number of neighbours voting
    in the k-nearest neighbour evaluation and the largest number of its reference training images of a class, and a
    batch of at least two images, the targets of the teacher and the KoLeo loss comparing the images of a batch.

    Args:
        experiment_configuration (Dict[str, Any]): The processed experiment configuration.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    # Nest the section under its name so that every reported key path matches its location in the YAML file
    configuration = {"ExperimentConfiguration": experiment_configuration}
    errors = check_positive_integers(configuration=configuration,
                                     key_paths=["ExperimentConfiguration.evaluation.number_neighbours",
                                                "ExperimentConfiguration.evaluation.number_reference_images_per_class"],
                                     allow_zero=False)
    batch_size = get_configuration_value(configuration=configuration, key_path="ExperimentConfiguration.batch_size")
    if isinstance(batch_size, int) and not isinstance(batch_size, bool) and batch_size == 1:
        errors.append("'ExperimentConfiguration.batch_size' must be at least 2 for the self-supervised task: the "
                      "targets of the teacher and the KoLeo loss compare the images of a batch with each other.")
    return errors


def check_self_supervised_configuration(experiment_configuration: Dict[str, Any],
                                        model_configuration: Dict[str, Any]) -> List[str]:
    """
    Runs every check specific to the self-supervised task: its data settings with the data augmentation drawing its
    views, without the sequence settings, its grouped batches, its prototype heads, what the DINO method needs from
    the other sections, and its evaluation settings.

    Args:
        experiment_configuration (Dict[str, Any]): The processed experiment configuration.
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []
    errors += check_self_supervised_data_configuration(model_configuration=model_configuration)
    errors += check_image_task_sequence_settings(model_configuration=model_configuration)
    errors += check_grouped_batches_configuration(experiment_configuration=experiment_configuration,
                                                  model_configuration=model_configuration)
    errors += check_projection_head_configuration(model_configuration=model_configuration)
    errors += check_dino_method_configuration(model_configuration=model_configuration)
    errors += check_self_supervised_evaluation_configuration(experiment_configuration=experiment_configuration)
    return errors
