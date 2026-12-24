"""
Checks of the configuration sections specific to the self-supervised task, trained with the DINO or the LeJEPA method:
the data settings (label mapping of the k-nearest neighbour evaluation, and the data augmentation whose types draw the
views of every image, with the random resized crop of random_crop cutting every view), the 'ProjectionHead' section
(the method, the layers of its heads, the settings of LeJEPA, those of DINO with their Gram anchoring), what the method
of the run needs from the other sections (for DINO its teacher and the attention blocks, for both the size of their
local views) and the evaluation settings. Run by configuration_checker.py for the self-supervised task.
"""

from typing import Any, Dict, List

from vision_training.configuration_processing.common_checks import (REMOVED_SELF_SUPERVISED_METHODS,
                                                                    check_image_task_sequence_settings)
from vision_training.configuration_processing.configuration_values import (check_boolean_flags,
                                                                           check_positive_integers,
                                                                           get_configuration_value, is_number)

# Reductions of 'ProjectionHead.global_pooling' giving the representation, the image token of a view: a flattened
# feature map would change its size between the global and the local views
VALID_REPRESENTATION_POOLINGS = ["average", "max"]

# Methods of 'ProjectionHead.method', each with its block of settings of the same name in the section
VALID_SELF_SUPERVISED_METHODS = ["dino", "lejepa"]

# Normalizations of 'ProjectionHead.fully_connected_normalization' by method: the heads of DINO score the hidden tokens
# of a batch, sometimes one or none, which a batch normalization cannot normalize, while the head of LeJEPA scores
# every view of every image of the batch, batch normalized in its official code
VALID_HEAD_NORMALIZATIONS = {"dino": ["layer", "none"], "lejepa": ["batch", "layer", "none"]}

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
    Verifies the 'ProjectionHead' section: the method, the pooling giving the image token, the layers of the heads (at
    least the bottleneck layer) and the normalization of their hidden layers, among those the method accepts, then the
    blocks of both methods, each holding valid values whatever the method so that a file switches method by its
    'method' key alone: the weight of the SIGReg loss and the local views of LeJEPA, the prototypes, the local views,
    the warm-up and freeze iterations of DINO and its Gram anchoring (check_gram_anchoring_configuration).

    Args:
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []

    # Method of the run, a method removed from the code being named as such
    method = get_configuration_value(configuration=model_configuration, key_path="ProjectionHead.method")
    if method not in VALID_SELF_SUPERVISED_METHODS:
        removed_note = (f": {REMOVED_SELF_SUPERVISED_METHODS[method]} was removed from the code"
                        if isinstance(method, str) and method in REMOVED_SELF_SUPERVISED_METHODS else "")
        errors.append(f"'ProjectionHead.method' must be one of {VALID_SELF_SUPERVISED_METHODS}, got "
                      f"{method!r}{removed_note}.")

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

    # Normalization of the hidden layers, among those of the method (every one for an unknown method, refused above),
    # which needs at least one hidden layer
    fully_connected_normalization = get_configuration_value(
        configuration=model_configuration, key_path="ProjectionHead.fully_connected_normalization")
    valid_normalizations = (VALID_HEAD_NORMALIZATIONS[method] if method in VALID_SELF_SUPERVISED_METHODS
                            else VALID_HEAD_NORMALIZATIONS["lejepa"])
    if fully_connected_normalization not in valid_normalizations:
        batch_note = (": the heads of the DINO method score the hidden tokens of a batch, sometimes one or none"
                      if method == "dino" else "")
        errors.append(f"'ProjectionHead.fully_connected_normalization' must be one of {valid_normalizations}, got "
                      f"{fully_connected_normalization!r}{batch_note}.")
    elif fully_connected_normalization != "none" and isinstance(fully_connected, list) and len(fully_connected) == 1:
        errors.append("'ProjectionHead.fully_connected_normalization' must be 'none' when "
                      "'ProjectionHead.fully_connected' holds the bottleneck layer only: the heads have no hidden "
                      "layer to normalize.")

    # LeJEPA: the weight of its SIGReg loss, the prediction loss weighing 1 minus it
    regularization_weight = get_configuration_value(configuration=model_configuration,
                                                    key_path="ProjectionHead.lejepa.regularization_weight")
    if not is_number(value=regularization_weight) or not 0.0 <= regularization_weight <= 1.0:
        errors.append(f"'ProjectionHead.lejepa.regularization_weight' must be a number between 0 and 1, got "
                      f"{regularization_weight!r}.")

    # Counts of both methods: a local view of at least one pixel and at least two prototypes, the other counts from 0
    errors += check_positive_integers(configuration=model_configuration,
                                      key_paths=["ProjectionHead.lejepa.local_view_size",
                                                 "ProjectionHead.dino.local_view_size"], allow_zero=False)
    errors += check_positive_integers(configuration=model_configuration,
                                      key_paths=["ProjectionHead.lejepa.number_local_views",
                                                 "ProjectionHead.dino.number_local_views",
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


def check_local_view_size(model_configuration: Dict[str, Any], method: str) -> List[str]:
    """
    Verifies the side of the local views of a method of the self-supervised task against the backbone and the images:
    every pooling of the backbone halves it, and it is no larger than the global views. Run for the method of the run
    only, the local views of the other method not being drawn.

    Args:
        model_configuration (Dict[str, Any]): The processed model sections.
        method (str): The method, "dino" or "lejepa", naming its block of the 'ProjectionHead' section.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []
    size_key_path = f"ProjectionHead.{method}.local_view_size"
    number_local_views = get_configuration_value(configuration=model_configuration,
                                                 key_path=f"ProjectionHead.{method}.number_local_views")
    local_view_size = get_configuration_value(configuration=model_configuration, key_path=size_key_path)
    image_size = get_configuration_value(configuration=model_configuration, key_path="Data.image_settings.size")
    convolutions = get_configuration_value(configuration=model_configuration, key_path="Backbone.convolutions")
    last_max_pooling = get_configuration_value(configuration=model_configuration, key_path="Backbone.last_max_pooling")
    valid_sizes = all(isinstance(value, int) and not isinstance(value, bool) and value >= 1
                      for value in [number_local_views, local_view_size, image_size])
    if valid_sizes and isinstance(convolutions, dict) and convolutions:
        required_multiple = 2 ** (len(convolutions) - 1 + int(bool(last_max_pooling)))
        if local_view_size % required_multiple != 0:
            errors.append(f"'{size_key_path}' ({local_view_size}) must be a multiple of {required_multiple}, 2 to the "
                          f"power of the Backbone pooling layers, like 'Data.image_settings.size'.")
        if local_view_size > image_size:
            errors.append(f"'{size_key_path}' ({local_view_size}) must be at most 'Data.image_settings.size' "
                          f"({image_size}), the side of the global views.")
    return errors


def check_dino_method_configuration(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies what the DINO method of the self-supervised task needs from the other sections, for the runs of that
    method: the moving average of the weights on, which is its teacher, attention blocks in the backbone, whose first
    one takes the mask token, and local views whose side every pooling of the backbone halves, no larger than the
    global views (check_local_view_size).

    Args:
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []

    # The teacher is the moving average of the weights of the run
    if get_configuration_value(configuration=model_configuration,
                               key_path="Optimization.exponential_moving_average.activated") is not True:
        errors.append("'Optimization.exponential_moving_average.activated' must be True for the DINO method of the "
                      "self-supervised task: the moving average of the weights is its teacher.")

    # The mask token replaces the hidden tokens at the first attention block
    if get_configuration_value(configuration=model_configuration,
                               key_path="Backbone.modules.attention_starting_block") is None:
        errors.append("'Backbone.modules.attention_starting_block' must be set for the DINO method of the "
                      "self-supervised task: its mask token replaces the hidden tokens at the first attention block.")
    return errors + check_local_view_size(model_configuration=model_configuration, method="dino")


def check_lejepa_method_configuration(model_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies what the LeJEPA method of the self-supervised task needs from the other settings, for the runs of that
    method: the Gram anchoring off, a late phase of the DINO method reading its teacher, and local views whose side
    every pooling of the backbone halves, no larger than the global views (check_local_view_size). The method needs
    neither the moving average of the weights nor attention blocks.

    Args:
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []
    if get_configuration_value(configuration=model_configuration,
                               key_path="ProjectionHead.dino.gram_anchoring.activated") is True:
        errors.append("'ProjectionHead.dino.gram_anchoring.activated' must be False when 'ProjectionHead.method' is "
                      "\"lejepa\": the Gram anchoring anchors a DINO run to its teacher, which LeJEPA does not have.")
    return errors + check_local_view_size(model_configuration=model_configuration, method="lejepa")


def check_self_supervised_evaluation_configuration(experiment_configuration: Dict[str, Any]) -> List[str]:
    """
    Verifies the settings of the self-supervised task in 'ExperimentConfiguration': the number of neighbours voting
    in the k-nearest neighbour evaluation and the largest number of its reference training images of a class, and a
    batch of at least two images, the losses of both methods comparing the images of a batch (the targets of the
    teacher and the KoLeo loss of DINO, the SIGReg loss of LeJEPA).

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
        errors.append("'ExperimentConfiguration.batch_size' must be at least 2 for the self-supervised task: its "
                      "losses compare the images of a batch with each other.")
    return errors


def check_self_supervised_configuration(experiment_configuration: Dict[str, Any],
                                        model_configuration: Dict[str, Any]) -> List[str]:
    """
    Runs every check specific to the self-supervised task: its data settings with the data augmentation drawing its
    views, without the sequence settings, its 'ProjectionHead' section, what the method of the run needs from the
    other sections, and its evaluation settings.

    Args:
        experiment_configuration (Dict[str, Any]): The processed experiment configuration.
        model_configuration (Dict[str, Any]): The processed model sections.

    Returns:
        List[str]: The description of every inconsistency found.
    """
    errors = []
    errors += check_self_supervised_data_configuration(model_configuration=model_configuration)
    errors += check_image_task_sequence_settings(model_configuration=model_configuration)
    errors += check_projection_head_configuration(model_configuration=model_configuration)

    # Requirements of the method of the run, none for a method refused above
    method = get_configuration_value(configuration=model_configuration, key_path="ProjectionHead.method")
    if method == "dino":
        errors += check_dino_method_configuration(model_configuration=model_configuration)
    elif method == "lejepa":
        errors += check_lejepa_method_configuration(model_configuration=model_configuration)
    errors += check_self_supervised_evaluation_configuration(experiment_configuration=experiment_configuration)
    return errors
