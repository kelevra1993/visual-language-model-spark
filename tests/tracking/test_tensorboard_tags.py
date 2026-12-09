"""
Tests of the names of the TensorBoard curves and images (vision_training/tracking/tensorboard_tags.py): the losses go
into the 'Loss' section, the test scalars and images into the sections starting with 'Test', and the inverse rules
give back the plain names of the reports for the runs written before and after these sections.
"""

import pytest

from vision_training.tracking.tensorboard_tags import (build_test_image_tag, build_test_scalar_tag,
                                                        build_training_tag, read_test_scalar_name,
                                                        read_training_name)


@pytest.mark.parametrize(argnames=["scalar_name", "expected_tag"],
                         argvalues=[("Accuracy", "Test/Accuracy"), ("Precision/circle", "Test Precision/circle"),
                                    ("mAP@0.5/area", "Test mAP@0.5/area"),
                                    ("k-NN Recall/square", "Test k-NN Recall/square")])
def test_test_scalars_go_into_the_test_sections_and_read_back(scalar_name: str, expected_tag: str) -> None:
    """
    A global test scalar goes into the 'Test' section and the scalar of a group into 'Test <group>', and its name in
    the evaluation results is read back from the tag.

    Args:
        scalar_name (str): The name of the scalar in the evaluation results.
        expected_tag (str): Its TensorBoard tag.
    """
    assert build_test_scalar_tag(scalar_name=scalar_name) == expected_tag
    assert read_test_scalar_name(tag=expected_tag) == scalar_name


def test_test_images_go_into_the_test_sections() -> None:
    """
    An image without group goes into 'Test Images' and a sample image into 'Test Samples'.
    """
    assert build_test_image_tag(image_name="Confusion Matrix") == "Test Images/Confusion Matrix"
    assert build_test_image_tag(image_name="Samples/sample_0") == "Test Samples/sample_0"


@pytest.mark.parametrize(argnames="tag", argvalues=["Accuracy", "Precision/circle", "mAP@0.5/area", "Total Loss"])
def test_tags_written_before_the_sections_keep_their_name(tag: str) -> None:
    """
    The tags of the runs written before the 'Loss' and 'Test' sections are read under their own name.

    Args:
        tag (str): A tag of an earlier run.
    """
    assert read_test_scalar_name(tag=tag) == tag
    assert read_training_name(tag=tag) == tag


def test_losses_go_into_the_loss_section_and_read_back() -> None:
    """
    A loss goes into the 'Loss' section under its name without ' Loss', the other batch metrics keep their name, and
    the display name of the loss is read back from the tag.
    """
    assert build_training_tag(metric_key="total_loss", display_name="Total Loss") == "Loss/Total"
    assert build_training_tag(metric_key="region_proposal_classification_loss",
                              display_name="RPN Classification Loss") == "Loss/RPN Classification"
    assert build_training_tag(metric_key="accuracy", display_name="Accuracy") == "Accuracy"
    assert read_training_name(tag="Loss/Total") == "Total Loss"


def test_loss_without_loss_in_its_name_is_refused() -> None:
    """
    A loss whose display name does not end with ' Loss' is refused, its tag not being readable back.
    """
    with pytest.raises(ValueError, match="to end with ' Loss'"):
        build_training_tag(metric_key="total_loss", display_name="Total")
