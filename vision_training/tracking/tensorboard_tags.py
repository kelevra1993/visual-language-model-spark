"""
Names of the TensorBoard curves and images of a run, so that TensorBoard, which sorts its sections alphabetically by
the text before the first '/' of a tag, shows the training sections first and every test section last. The metric
tracker writes the losses of the training and validation batches into one 'Loss' section ('Loss/Total',
'Loss/Classification'), the other batch metrics keeping their names ('Accuracy', 'Learning Rate'). The evaluation
report writes the test curves and images of every task into sections starting with 'Test': the global scalars into
'Test' ('Test/Accuracy'), the scalars of a group into 'Test <group>' ('Test Precision/<class>', 'Test mAP@0.5/area'),
the images into 'Test Images' or 'Test <group>' ('Test Images/Confusion Matrix', 'Test Samples/<sample>'), so that
the test curves of the trained and averaged weights never share a chart with the training and validation curves.
The readers of the curves (the evaluation summary, the experiment scripts and the control panel) get back the plain
names of the reports ('Total Loss', 'Accuracy', 'Precision/<class>') with the inverse rules, which leave the tags of
the runs written before these names unchanged.
"""

# Section of the losses of the training and validation batches, and the end of the display name of every loss
LOSS_SECTION = "Loss"
LOSS_NAME_SUFFIX = " Loss"

# Suffix of the tracked keys of the losses, the other tracked keys being batch metrics keeping their display name
LOSS_KEY_SUFFIX = "_loss"

# Section of the global test scalars, start of the sections of the grouped test scalars and images, and section of
# the test images without group
TEST_SECTION = "Test"
TEST_IMAGES_SECTION = "Test Images"


def build_training_tag(metric_key: str, display_name: str) -> str:
    """
    Names the TensorBoard curve of a metric tracked on every training and validation batch, written by the metric
    tracker: a loss goes into the 'Loss' section under its name without ' Loss' ('Total Loss' as 'Loss/Total'), so
    that every loss of a task sits in one section above the test sections, and the other batch metrics keep their
    display name ('Accuracy').

    Args:
        metric_key (str): The model output key of the metric, ending with '_loss' for a loss.
        display_name (str): The display name of the metric in the console summary, ending with ' Loss' for a loss.

    Returns:
        str: The TensorBoard tag of the metric.

    Raises:
        ValueError: If a loss key has a display name not ending with ' Loss'.
    """
    if not metric_key.endswith(LOSS_KEY_SUFFIX):
        return display_name
    if not display_name.endswith(LOSS_NAME_SUFFIX):
        raise ValueError(f"Expected the display name of the loss '{metric_key}' to end with '{LOSS_NAME_SUFFIX}', "
                         f"got '{display_name}'.")
    return f"{LOSS_SECTION}/{display_name[:-len(LOSS_NAME_SUFFIX)]}"


def read_training_name(tag: str) -> str:
    """
    Gives back the display name of a training or validation curve from its TensorBoard tag, the inverse of
    build_training_tag ('Loss/Total' as 'Total Loss'), for the control panel, which shows the curves of the runs
    written before and after the 'Loss' section under the same names.

    Args:
        tag (str): The TensorBoard tag of the curve.

    Returns:
        str: The display name of the curve, the tag itself outside the 'Loss' section.
    """
    loss_prefix = f"{LOSS_SECTION}/"
    if tag.startswith(loss_prefix):
        return f"{tag[len(loss_prefix):]}{LOSS_NAME_SUFFIX}"
    return tag


def build_test_scalar_tag(scalar_name: str) -> str:
    """
    Names the TensorBoard curve of a test scalar of an evaluation, written by the evaluation report for every task: a
    global scalar goes into the 'Test' section ('Accuracy' as 'Test/Accuracy') and the scalar of a group into the
    'Test <group>' section ('Precision/<class>' as 'Test Precision/<class>'), so that every test section comes after
    the training sections.

    Args:
        scalar_name (str): The name of the scalar in the evaluation results.

    Returns:
        str: The TensorBoard tag of the scalar.
    """
    if "/" in scalar_name:
        return f"{TEST_SECTION} {scalar_name}"
    return f"{TEST_SECTION}/{scalar_name}"


def build_test_image_tag(image_name: str) -> str:
    """
    Names the TensorBoard image of an evaluation, written by the evaluation report for every task: an image without
    group goes into the 'Test Images' section ('Confusion Matrix' as 'Test Images/Confusion Matrix') and the image of
    a group into the 'Test <group>' section ('Samples/<sample>' as 'Test Samples/<sample>').

    Args:
        image_name (str): The name of the image in the evaluation results.

    Returns:
        str: The TensorBoard tag of the image.
    """
    if "/" in image_name:
        return f"{TEST_SECTION} {image_name}"
    return f"{TEST_IMAGES_SECTION}/{image_name}"


def read_test_scalar_name(tag: str) -> str:
    """
    Gives back the name of a test scalar in the evaluation results from its TensorBoard tag, the inverse of
    build_test_scalar_tag ('Test/Accuracy' as 'Accuracy', 'Test Precision/<class>' as 'Precision/<class>'), for the
    evaluation summary, the experiment scripts and the control panel, which read the test curves of the runs written
    before and after the 'Test' sections under the same names.

    Args:
        tag (str): The TensorBoard tag of the test curve.

    Returns:
        str: The name of the scalar, the tag itself for the runs written before the 'Test' sections.
    """
    global_prefix, group_prefix = f"{TEST_SECTION}/", f"{TEST_SECTION} "
    if tag.startswith(global_prefix):
        return tag[len(global_prefix):]
    if tag.startswith(group_prefix) and "/" in tag:
        return tag[len(group_prefix):]
    return tag
