"""
Tests of the InstanceSegmenter (vision_training/models/instance_segmentation/instance_segmenter.py) and its inference
version: the mask loss with ground truth, the masks of the final detections in evaluation mode, the refused ground
truth without masks and the inference instance segmenter reproducing the eager model, with a pool size per level and
bilinear upsamplings, without and with the finer inputs of the mask heads (image branch, backbone skips, fusion
convolutions), whose layers and channels are checked against the configuration, and with one mask head shared by the
levels ('MaskHead.shared'), trained on the positives of every level and refused for levels of different mask heads.
The stages of the instance segmenter return the mask targets and masks the mask loss was computed on, and the passes
with ground truth skip the final detections and their masks, at the losses recorded before. As the teacher of a
knowledge distillation, it predicts the masks of given boxes in their order, each read at the level of its best
anchor, and its stages pass the ignored boxes to the detector.
"""

import pytest
import torch

from functools import partial
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from tests.models.detection.test_detector_baseline import get_fixed_batch
from tests.testing_utilities import build_test_model, build_whole_input_windows, read_panel_rows, strip_console_codes
from vision_training.losses.instance_segmentation_losses import compute_mask_loss
from vision_training.models.instance_segmentation.inference_instance_segmenter import InferenceInstanceSegmenter
from vision_training.models.instance_segmentation.instance_segmenter import InstanceSegmenter
from vision_training.models.instance_segmentation.mask_operations import build_mask_targets

# Losses of the fixed batch with ground truth in training mode (seed 2), then in evaluation mode (the validation pass,
# seed 5), then the sum of the masks of its final detections without ground truth (seed 3), recorded in that order
# before the passes with ground truth skipped the final detections and their masks they never read
EXPECTED_SEGMENTER_TRAINING_LOSSES = {"region_proposal_classification_loss": 0.6914948225021362,
                                      "region_proposal_localisation_loss": 0.9389231171898904,
                                      "detection_classification_loss": 1.824884097553785,
                                      "detection_regression_loss": 0.7420200225082583,
                                      "mask_loss": 0.6936443448066711}
EXPECTED_SEGMENTER_VALIDATION_LOSSES = {"region_proposal_classification_loss": 0.6871014833450317,
                                        "region_proposal_localisation_loss": 0.9104503529897648,
                                        "detection_classification_loss": 1.7922922801644747,
                                        "detection_regression_loss": 0.469177360549743,
                                        "mask_loss": 0.6914305686950684}
EXPECTED_EVALUATION_MASK_SUM = 18987.757796664802

# Mask heads with a pool size per level and bilinear upsamplings: 7 doubled once to the 14 x 14 masks, 14 never
# doubled, and 5 doubled once then resized from 10 x 10, on level 7 which detects objects in the test model
MIXED_MASK_HEAD_SETTINGS = {"MaskHead": {"mask_resolution": 14, "upsampling": "bilinear"}, "level_mask_heads": {
    "5": {"roi_align_pool_size": 7, "convolutions": [2, 32]}, "6": {"roi_align_pool_size": 14, "convolutions": [2, 32]},
    "7": {"roi_align_pool_size": 5, "convolutions": [2, 32]}}}

# Finer inputs of the mask heads on the mixed geometry, whose pool of 5 doubled to 10 x 10 is resized to the 14 x 14
# fine features: the image branch with fusion convolutions (design A of stage 3b of the benchmark), the backbone
# skips of blocks 4 and 3 at the pool size and block 2 at the mask resolution with fusion convolutions (design B), the
# fusion convolutions alone, and every input at once without fusion convolutions, the predictor reading them directly
IMAGE_BRANCH_MASK_HEAD_SETTINGS = {"MaskHead": {**MIXED_MASK_HEAD_SETTINGS["MaskHead"],
                                                "image_branch_convolutions": [2, 8], "fusion_convolutions": [1, 16]},
                                   "level_mask_heads": MIXED_MASK_HEAD_SETTINGS["level_mask_heads"]}
BACKBONE_SKIP_MASK_HEAD_SETTINGS = {"MaskHead": {**MIXED_MASK_HEAD_SETTINGS["MaskHead"],
                                                 "skip_blocks_at_pool_size": [4, 3],
                                                 "skip_blocks_at_mask_resolution": [2], "fusion_convolutions": [1, 16]},
                                    "level_mask_heads": MIXED_MASK_HEAD_SETTINGS["level_mask_heads"]}
FUSION_ONLY_MASK_HEAD_SETTINGS = {"MaskHead": {**MIXED_MASK_HEAD_SETTINGS["MaskHead"], "fusion_convolutions": [2, 16]},
                                  "level_mask_heads": MIXED_MASK_HEAD_SETTINGS["level_mask_heads"]}
EVERY_FINE_INPUT_MASK_HEAD_SETTINGS = {"MaskHead": {**MIXED_MASK_HEAD_SETTINGS["MaskHead"],
                                                    "skip_blocks_at_pool_size": [4],
                                                    "image_branch_convolutions": [1, 8],
                                                    "skip_blocks_at_mask_resolution": [0, 2]},
                                       "level_mask_heads": MIXED_MASK_HEAD_SETTINGS["level_mask_heads"]}

# One mask head shared by the levels (stage 5 of the benchmark), with the same pool size on every level: a pool of 5
# doubled once with bilinear upsamplings then resized to the 14 x 14 masks, on the levels of 64 channels without
# neck, and with the image branch and fusion convolutions of design A on the levels of 32 channels after the neck
SHARED_MASK_HEAD_SETTINGS = {"MaskHead": {"shared": True, "mask_resolution": 14, "upsampling": "bilinear"},
                             "level_mask_heads": {level_key: {"roi_align_pool_size": 5, "convolutions": [2, 32]}
                                                  for level_key in ["5", "6", "7"]}}
SHARED_IMAGE_BRANCH_MASK_HEAD_SETTINGS = {"MaskHead": {**SHARED_MASK_HEAD_SETTINGS["MaskHead"],
                                                       "image_branch_convolutions": [2, 8],
                                                       "fusion_convolutions": [1, 16]},
                                          "level_mask_heads": SHARED_MASK_HEAD_SETTINGS["level_mask_heads"]}

# Mask geometries and neck types of the tests, the mask heads reading the levels after the neck, and those with finer
# inputs, the backbone skips being read before the neck
MASK_HEAD_GEOMETRIES_AND_NECKS = [(MIXED_MASK_HEAD_SETTINGS, "none"), (MIXED_MASK_HEAD_SETTINGS, "path_aggregation"),
                                  (SHARED_MASK_HEAD_SETTINGS, "none")]
FINE_INPUT_GEOMETRIES_AND_NECKS = [(IMAGE_BRANCH_MASK_HEAD_SETTINGS, "none"),
                                   (BACKBONE_SKIP_MASK_HEAD_SETTINGS, "none"),
                                   (FUSION_ONLY_MASK_HEAD_SETTINGS, "none"),
                                   (EVERY_FINE_INPUT_MASK_HEAD_SETTINGS, "path_aggregation"),
                                   (SHARED_IMAGE_BRANCH_MASK_HEAD_SETTINGS, "path_aggregation")]


def build_box_masks(boxes: List[torch.Tensor], image_size: int) -> List[torch.Tensor]:
    """
    Builds the ground truth masks of the fixed batch, every object filling its box, so that the instance segmenter is
    trained on the boxes of the detector baseline.

    Args:
        boxes (List[torch.Tensor]): The [N_i, 4] ground truth boxes of every image.
        image_size (int): The side of the network input.

    Returns:
        List[torch.Tensor]: The [N_i, image_size, image_size] uint8 masks of every image.
    """
    masks = []
    for image_boxes in boxes:
        image_masks = torch.zeros(size=(image_boxes.shape[0], image_size, image_size), dtype=torch.uint8)
        for object_index, (x_1, y_1, x_2, y_2) in enumerate(image_boxes.int().tolist()):
            image_masks[object_index, y_1:y_2, x_1:x_2] = 1
        masks.append(image_masks)
    return masks


@pytest.mark.parametrize(argnames=["mask_head_settings", "neck_type"],
                         argvalues=MASK_HEAD_GEOMETRIES_AND_NECKS + FINE_INPUT_GEOMETRIES_AND_NECKS)
def test_instance_segmenter_trains_and_predicts_masks(mask_head_settings: Optional[Dict[str, Any]],
                                                      neck_type: str) -> None:
    """
    Verifies that with ground truth the instance segmenter adds a finite mask loss that reaches the mask heads and the
    image branch of their fine inputs, and that in evaluation mode it gives the [B, K, M, M] mask probabilities of the
    final detections, within [0, 1] and zero for the padding detections, the validation pass (evaluation mode with
    ground truth) giving the mask loss without them.

    Args:
        mask_head_settings (Optional[Dict[str, Any]]): The mask geometry replacing the one of the fixture, None to
            keep it.
        neck_type (str): The 'Neck.type' of the instance segmenter.
    """
    model = build_test_model(dtype=torch.float32, instance_segmentation=True, mask_head_settings=mask_head_settings,
                             neck_type=neck_type)
    images, boxes, labels = get_fixed_batch()
    images, boxes = images.float(), [image_boxes.float() for image_boxes in boxes]
    masks = build_box_masks(boxes=boxes, image_size=model.input_image_size)

    # Training: the mask loss joins the four losses of the detector and trains the mask heads
    model.train()
    torch.manual_seed(seed=2)
    outputs = model(input_tensor=images, image_windows=build_whole_input_windows(images=images),
                    ground_truth_bounding_boxes=boxes, ground_truth_labels=labels,
                    ground_truth_masks=masks)
    assert torch.isfinite(input=outputs["mask_loss"]) and float(outputs["mask_loss"].detach()) > 0.0
    outputs["mask_loss"].backward()
    assert all(parameter.grad is not None for parameter in model.mask_heads_dictionary.parameters())
    assert all(parameter.grad is not None for parameter in model.mask_fine_inputs.parameters())

    # Evaluation: the mask of every final detection, empty for the padding detections
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor=images, image_windows=build_whole_input_windows(images=images))
    detection_masks = outputs["final_detection_masks"]
    assert detection_masks.shape == (2, model.maximum_detections, model.mask_size, model.mask_size)
    assert float(detection_masks.min()) >= 0.0 and float(detection_masks.max()) <= 1.0
    for image_index in range(2):
        number_detections = int(outputs["number_detections"][image_index])
        assert bool(detection_masks[image_index, number_detections:].eq(0.0).all())
        assert float(detection_masks[image_index, :number_detections].sum()) > 0.0

    # Validation: evaluation mode with ground truth gives the mask loss, without the detection masks it never reads
    with torch.no_grad():
        outputs = model(input_tensor=images, image_windows=build_whole_input_windows(images=images),
                        ground_truth_bounding_boxes=boxes, ground_truth_labels=labels,
                        ground_truth_masks=masks)
    assert torch.isfinite(input=outputs["mask_loss"]) and "final_detection_masks" not in outputs

    # Ground truth boxes without their masks are refused
    with pytest.raises(ValueError, match="needs the ground truth masks"):
        model(input_tensor=images, image_windows=build_whole_input_windows(images=images),
              ground_truth_bounding_boxes=boxes, ground_truth_labels=labels)


@pytest.mark.parametrize(argnames=["mask_head_settings", "neck_type", "nms_criterion"],
                         argvalues=[(mask_head_settings, neck_type, "iou")
                                    for mask_head_settings, neck_type in MASK_HEAD_GEOMETRIES_AND_NECKS] +
                                   [(MIXED_MASK_HEAD_SETTINGS, "none", "distance_iou")])
def test_inference_instance_segmenter_matches_the_eager_model(mask_head_settings: Optional[Dict[str, Any]],
                                                              neck_type: str, nms_criterion: str) -> None:
    """
    Verifies that the export-friendly inference instance segmenter reproduces the detections and masks of the eager
    model in evaluation mode, every detection using the mask head of its own level, with the greedy NMS and with
    DIoU-NMS, which the inference segmenter inherits from the inference detector.

    Args:
        mask_head_settings (Optional[Dict[str, Any]]): The mask geometry replacing the one of the fixture, None to
            keep it.
        neck_type (str): The 'Neck.type' of the instance segmenter.
        nms_criterion (str): The 'Detector.nms_criterion' of the final NMS, "distance_iou" with the exponent 0.6.
    """
    model = build_test_model(dtype=torch.float32, instance_segmentation=True, mask_head_settings=mask_head_settings,
                             neck_type=neck_type, nms_criterion=nms_criterion, nms_distance_exponent=0.6)
    segmenter = InferenceInstanceSegmenter(model=model).eval()
    images = torch.rand(size=(2, 3, 512, 512)) * 255.0

    with torch.no_grad():
        eager_outputs = model(input_tensor=images, image_windows=build_whole_input_windows(images=images))
        boxes, scores, labels, numbers, masks = segmenter(images=images,
                                                          image_windows=build_whole_input_windows(images=images))

    assert torch.equal(input=numbers, other=eager_outputs["number_detections"])
    assert torch.equal(input=labels, other=eager_outputs["final_detection_labels"])
    assert torch.allclose(input=boxes, other=eager_outputs["final_detection_boxes"])
    assert torch.allclose(input=scores, other=eager_outputs["final_detection_scores"])
    assert torch.allclose(input=masks, other=eager_outputs["final_detection_masks"], atol=1e-5)


def order_tied_detections(boxes: torch.Tensor, scores: torch.Tensor, masks: torch.Tensor,
                          number_detections: torch.Tensor) -> List[torch.Tensor]:
    """
    Orders the valid detections of every image by decreasing score, then by their box corners, so that detections of
    equal scores, which the eager model and the inference segmenter may list in either order, are compared with each
    other. The untrained test model gives such ties for some images.

    Args:
        boxes (torch.Tensor): The [B, K, 4] detection boxes.
        scores (torch.Tensor): The [B, K] detection scores.
        masks (torch.Tensor): The [B, K, M, M] detection masks.
        number_detections (torch.Tensor): The [B] number of valid detections of every image.

    Returns:
        List[torch.Tensor]: The ordered boxes, scores and masks of the valid detections, concatenated over the images.
    """
    ordered_boxes, ordered_scores, ordered_masks = [], [], []
    for image_index in range(boxes.shape[0]):
        number_valid = int(number_detections[image_index])
        image_boxes, image_scores = boxes[image_index, :number_valid], scores[image_index, :number_valid]
        order = sorted(range(number_valid), key=lambda detection_index: (-float(image_scores[detection_index]),
                                                                         *image_boxes[detection_index].tolist()))
        ordered_boxes.append(image_boxes[order])
        ordered_scores.append(image_scores[order])
        ordered_masks.append(masks[image_index, :number_valid][order])
    return [torch.cat(tensors=ordered_boxes), torch.cat(tensors=ordered_scores), torch.cat(tensors=ordered_masks)]


@pytest.mark.parametrize(argnames=["mask_head_settings", "neck_type"], argvalues=FINE_INPUT_GEOMETRIES_AND_NECKS)
def test_inference_instance_segmenter_with_fine_inputs_matches_the_eager_model(mask_head_settings: Dict[str, Any],
                                                                               neck_type: str) -> None:
    """
    Verifies that the export-friendly inference instance segmenter, which computes the fine features of every
    detection before the masks of every level, reproduces the detections and masks of the eager model, which computes
    them on the valid detections only, the detections of equal scores being compared in the same order, and that the
    padding detections get empty masks.

    Args:
        mask_head_settings (Dict[str, Any]): The mask geometry and finer inputs replacing those of the fixture.
        neck_type (str): The 'Neck.type' of the instance segmenter.
    """
    model = build_test_model(dtype=torch.float32, instance_segmentation=True, mask_head_settings=mask_head_settings,
                             neck_type=neck_type)
    images = torch.rand(size=(2, 3, 512, 512), generator=torch.Generator().manual_seed(1)) * 255.0

    # A score threshold at the median score of the first image, so that padding detections sit among the detections
    # whose fine features the eager model leaves out
    with torch.no_grad():
        first_outputs = model(input_tensor=images, image_windows=build_whole_input_windows(images=images))
        model.detection_score_threshold = float(first_outputs["final_detection_scores"][0].median())
    segmenter = InferenceInstanceSegmenter(model=model).eval()

    with torch.no_grad():
        eager_outputs = model(input_tensor=images, image_windows=build_whole_input_windows(images=images))
        boxes, scores, labels, numbers, masks = segmenter(images=images,
                                                          image_windows=build_whole_input_windows(images=images))

    assert 0 < int(numbers.min()) < model.maximum_detections
    assert torch.equal(input=numbers, other=eager_outputs["number_detections"])
    assert torch.equal(input=labels, other=eager_outputs["final_detection_labels"])
    inference_detections = order_tied_detections(boxes=boxes, scores=scores, masks=masks, number_detections=numbers)
    eager_detections = order_tied_detections(boxes=eager_outputs["final_detection_boxes"],
                                             scores=eager_outputs["final_detection_scores"],
                                             masks=eager_outputs["final_detection_masks"], number_detections=numbers)
    for inference_tensor, eager_tensor in zip(inference_detections, eager_detections):
        assert torch.allclose(input=inference_tensor, other=eager_tensor, atol=1e-5)
    for image_index in range(2):
        assert bool(masks[image_index, int(numbers[image_index]):].eq(0.0).all())


def test_mask_loss_gives_every_level_the_fine_features_of_its_proposals() -> None:
    """
    Verifies that the mask loss, which computes the fine features of the positive proposals of all the levels at once,
    gives the mask head of every level the rows of its own proposals: in evaluation mode, where the batch statistics no
    longer depend on the boxes of the batch, it equals the loss computed level by level with the fine features of the
    proposals of that level alone, the positive proposals spreading over several levels.
    """
    model = build_test_model(dtype=torch.float32, instance_segmentation=True,
                             mask_head_settings=IMAGE_BRANCH_MASK_HEAD_SETTINGS, neck_type="none")
    images, boxes, labels = get_fixed_batch()
    images, boxes = images.float(), [image_boxes.float() for image_boxes in boxes]
    masks = build_box_masks(boxes=boxes, image_size=model.input_image_size)

    with torch.no_grad():
        detection_stages = model.forward_detection_stages(input_tensor=images,
                                                          image_windows=build_whole_input_windows(images=images),
                                                          ground_truth_bounding_boxes=boxes,
                                                          ground_truth_labels=labels)
        feature_maps = detection_stages["backbone_output_tensor_dictionary"]
        skip_feature_maps = detection_stages["backbone_skip_dictionary"]
        aggregated_detections = detection_stages["aggregated_detections_dictionary"]
        mask_loss = model.compute_proposal_mask_loss(feature_maps=feature_maps, skip_feature_maps=skip_feature_maps,
                                                     aggregated_detections=aggregated_detections,
                                                     ground_truth_masks=masks)["mask_loss"]

        # Level by level, the fine features computed on the positive proposals of the level alone
        positive_mask = aggregated_detections["sliced_labels"] > 0
        level_logits, level_labels, level_proposals, level_matched_indices = [], [], [], []
        for index_string, feature_map in feature_maps.items():
            level_indices = torch.nonzero(input=positive_mask & (aggregated_detections["sliced_origins"] ==
                                                                 int(index_string))).flatten()
            proposals = aggregated_detections["sliced_proposals"][level_indices]
            fine_features = model.mask_fine_inputs(proposal_boxes=proposals, skip_feature_maps=skip_feature_maps)
            level_logits.append(model.mask_heads_dictionary[index_string](
                proposal_boxes=proposals, input_tensor=feature_map, skip_feature_maps=skip_feature_maps,
                fine_features=fine_features))
            level_labels.append(aggregated_detections["sliced_labels"][level_indices])
            level_proposals.append(proposals)
            level_matched_indices.append(aggregated_detections["sliced_matched_ground_truth_indices"][level_indices])
        mask_targets = build_mask_targets(ground_truth_masks=masks, proposal_boxes=torch.cat(tensors=level_proposals),
                                          matched_ground_truth_indices=torch.cat(tensors=level_matched_indices),
                                          mask_size=model.mask_size)
        expected_loss = compute_mask_loss(mask_logits=torch.cat(tensors=level_logits),
                                          labels=torch.cat(tensors=level_labels), mask_targets=mask_targets)

    # Positive proposals on several levels, in different numbers, so that a shifted slice would change the loss
    level_counts = [proposals.shape[0] for proposals in level_proposals]
    assert sum(count > 0 for count in level_counts) >= 2 and len(set(level_counts)) > 1
    assert torch.allclose(input=mask_loss, other=expected_loss, rtol=1e-6, atol=1e-7)


def test_shared_mask_head_trains_on_the_positives_of_every_level() -> None:
    """
    Verifies that with 'MaskHead.shared' the instance segmenter holds a single mask head read by every level, and that
    its mask loss, which pools the positive proposals of every level from the map of that level and predicts them at
    once, equals in evaluation mode (where the batch statistics no longer depend on the boxes of the batch) the loss
    computed level by level, each level pooled at its own scale with the fine features of its own proposals, the
    positive proposals spreading over several levels.
    """
    model = build_test_model(dtype=torch.float32, instance_segmentation=True,
                             mask_head_settings=SHARED_IMAGE_BRANCH_MASK_HEAD_SETTINGS, neck_type="path_aggregation")
    mask_head = model.mask_heads_dictionary["shared"]
    assert list(model.mask_heads_dictionary) == ["shared"]
    assert mask_head.level_names == list(model.detection_input_information)
    assert mask_head.spatial_scales == {level_key: information["feature_map_size"] / model.input_image_size
                                        for level_key, information in model.detection_input_information.items()}
    images, boxes, labels = get_fixed_batch()
    images, boxes = images.float(), [image_boxes.float() for image_boxes in boxes]
    masks = build_box_masks(boxes=boxes, image_size=model.input_image_size)

    with torch.no_grad():
        detection_stages = model.forward_detection_stages(input_tensor=images,
                                                          image_windows=build_whole_input_windows(images=images),
                                                          ground_truth_bounding_boxes=boxes,
                                                          ground_truth_labels=labels)
        feature_maps = detection_stages["backbone_output_tensor_dictionary"]
        skip_feature_maps = detection_stages["backbone_skip_dictionary"]
        aggregated_detections = detection_stages["aggregated_detections_dictionary"]
        mask_loss = model.compute_proposal_mask_loss(feature_maps=feature_maps, skip_feature_maps=skip_feature_maps,
                                                     aggregated_detections=aggregated_detections,
                                                     ground_truth_masks=masks)["mask_loss"]

        # Level by level, the shared head pooling each level at its own scale
        positive_mask = aggregated_detections["sliced_labels"] > 0
        level_logits, level_labels, level_proposals, level_matched_indices = [], [], [], []
        for index_string, feature_map in feature_maps.items():
            level_indices = torch.nonzero(input=positive_mask & (aggregated_detections["sliced_origins"] ==
                                                                 int(index_string))).flatten()
            proposals = aggregated_detections["sliced_proposals"][level_indices]
            pooled_features = mask_head.pool_box_features(proposal_boxes=proposals, input_tensor=feature_map,
                                                          skip_feature_maps=skip_feature_maps, level_name=index_string)
            fine_features = model.mask_fine_inputs(proposal_boxes=proposals, skip_feature_maps=skip_feature_maps)
            level_logits.append(mask_head.predict_from_pooled_features(pooled_features=pooled_features,
                                                                       fine_features=fine_features))
            level_labels.append(aggregated_detections["sliced_labels"][level_indices])
            level_proposals.append(proposals)
            level_matched_indices.append(aggregated_detections["sliced_matched_ground_truth_indices"][level_indices])
        mask_targets = build_mask_targets(ground_truth_masks=masks, proposal_boxes=torch.cat(tensors=level_proposals),
                                          matched_ground_truth_indices=torch.cat(tensors=level_matched_indices),
                                          mask_size=model.mask_size)
        expected_loss = compute_mask_loss(mask_logits=torch.cat(tensors=level_logits),
                                          labels=torch.cat(tensors=level_labels), mask_targets=mask_targets)

    # Positive proposals on several levels, in different numbers, so that a level pooled at another scale or a shifted
    # row would change the loss
    level_counts = [proposals.shape[0] for proposals in level_proposals]
    assert sum(count > 0 for count in level_counts) >= 2 and len(set(level_counts)) > 1
    assert torch.allclose(input=mask_loss, other=expected_loss, rtol=1e-6, atol=1e-7)


def test_shared_mask_head_refuses_levels_of_different_mask_heads() -> None:
    """
    Verifies that the instance segmenter refuses to share one mask head between levels whose mask heads differ (the
    pool sizes of the mixed geometry), one head having a single pool size and convolution block.
    """
    mask_head_settings = {"MaskHead": {**MIXED_MASK_HEAD_SETTINGS["MaskHead"], "shared": True},
                          "level_mask_heads": MIXED_MASK_HEAD_SETTINGS["level_mask_heads"]}
    with pytest.raises(expected_exception=ValueError, match="'MaskHead.shared' needs the same 'mask_head'"):
        build_test_model(dtype=torch.float32, instance_segmentation=True, mask_head_settings=mask_head_settings,
                         neck_type="none")


@pytest.mark.parametrize(argnames=["mask_head_settings", "neck_type", "expected_channels"], argvalues=[
    (MIXED_MASK_HEAD_SETTINGS, "none", {"fine": 0, "block": 64, "fusion": None, "predictor": 32}),
    (IMAGE_BRANCH_MASK_HEAD_SETTINGS, "none", {"fine": 8, "block": 64, "fusion": 40, "predictor": 16}),
    (BACKBONE_SKIP_MASK_HEAD_SETTINGS, "none", {"fine": 32, "block": 64 + 64 + 32, "fusion": 64, "predictor": 16}),
    (FUSION_ONLY_MASK_HEAD_SETTINGS, "none", {"fine": 0, "block": 64, "fusion": 32, "predictor": 16}),
    (EVERY_FINE_INPUT_MASK_HEAD_SETTINGS, "path_aggregation",
     {"fine": 8 + 3 + 32, "block": 32 + 64, "fusion": None, "predictor": 32 + 8 + 3 + 32})])
def test_mask_head_layers_follow_the_fine_inputs(mask_head_settings: Dict[str, Any], neck_type: str,
                                                 expected_channels: Dict[str, Optional[int]]) -> None:
    """
    Verifies the layers the finer inputs give the mask heads of the test model (levels of 64 channels, 32 after the
    neck, blocks 2, 3 and 4 of 32, 32 and 64 channels before their pooling, raw 3-channel images): the channels of the
    fine features shared by the levels (image branch, then the skips at the mask resolution in their order), the input
    of the convolution block of every level (its map, then the skips at the pool size in their order), the input of the
    fusion convolutions and of the predictor, the backbone outputs the model requests, the resizing of the doubled
    features to the fine features (pool 5 doubled to 10 on level 7) or of the logits without fine features, and the
    refusal of fine features a head was not built for.

    Args:
        mask_head_settings (Dict[str, Any]): The mask geometry and finer inputs replacing those of the fixture.
        neck_type (str): The 'Neck.type' of the instance segmenter.
        expected_channels (Dict[str, Optional[int]]): The expected channels of the fine features, of the input of the
            convolution blocks, of the input of the fusion convolutions (None without them) and of the predictors.
    """
    model = build_test_model(dtype=torch.float32, instance_segmentation=True, mask_head_settings=mask_head_settings,
                             neck_type=neck_type)
    mask_head_configuration = model.mask_head_configuration
    image_branch_layers = mask_head_configuration["image_branch_convolutions"][0]
    skip_blocks_at_pool_size = mask_head_configuration["skip_blocks_at_pool_size"]
    skip_blocks_at_mask_resolution = mask_head_configuration["skip_blocks_at_mask_resolution"]

    # Backbone outputs requested by the mask heads, the input image only for the image branch
    expected_skip_blocks = set(skip_blocks_at_pool_size) | set(skip_blocks_at_mask_resolution) | \
        ({0} if image_branch_layers > 0 else set())
    assert model.backbone.skip_block_indices == sorted(expected_skip_blocks)

    # Fine features shared by the levels, the image branch being plain convolutions on the image channels
    fine_inputs = model.mask_fine_inputs
    assert fine_inputs.number_channels == expected_channels["fine"]
    assert fine_inputs.skip_keys == [f"skip_{block}" for block in skip_blocks_at_mask_resolution]
    if image_branch_layers > 0:
        assert fine_inputs.image_branch.input_channels == 3 and not fine_inputs.image_branch.residual
        assert fine_inputs.image_branch.number_layers == image_branch_layers
    else:
        assert fine_inputs.image_branch is None

    # Layers of the mask head of every level
    for level_key, mask_head in model.mask_heads_dictionary.items():
        assert mask_head.skip_keys == [f"skip_{block}" for block in skip_blocks_at_pool_size]
        assert mask_head.convolutional_block.input_channels == expected_channels["block"]
        if expected_channels["fusion"] is None:
            assert mask_head.fusion_block is None
        else:
            assert mask_head.fusion_block.input_channels == expected_channels["fusion"]
        assert mask_head.mask_predictor.in_channels == expected_channels["predictor"]

        # Pool 5 of level 7 doubled to 10 x 10, resized to the 14 x 14 masks before the fine features, or after the
        # predictor without them
        falls_short = level_key == "7"
        assert mask_head.resizes_features == (falls_short and expected_channels["fine"] > 0)
        assert mask_head.resizes_logits == (falls_short and expected_channels["fine"] == 0)

    # A mask head refuses fine features it was not built for, and needs those it was built for
    level_head = model.mask_heads_dictionary["5"]
    skip_feature_maps = {"skip_0": torch.rand(size=(1, 3, 512, 512)), "skip_2": torch.rand(size=(1, 32, 256, 256)),
                         "skip_3": torch.rand(size=(1, 32, 128, 128)), "skip_4": torch.rand(size=(1, 64, 64, 64))}
    level_channels = level_head.convolutional_block.input_channels - sum(
        skip_feature_maps[skip_key].shape[1] for skip_key in level_head.skip_keys)
    wrong_fine_features = None if expected_channels["fine"] > 0 else torch.rand(size=(1, 4, 14, 14))
    with pytest.raises(expected_exception=ValueError, match="channels of fine features"):
        level_head(proposal_boxes=torch.tensor(data=[[0.0, 10.0, 10.0, 90.0, 120.0]]),
                   input_tensor=torch.rand(size=(1, level_channels, 16, 16)), skip_feature_maps=skip_feature_maps,
                   fine_features=wrong_fine_features)


def test_instance_segmentation_stages_return_the_mask_targets_of_the_loss() -> None:
    """
    Verifies the mask entries that forward_instance_segmentation_stages adds to the training targets for the training
    target viewer ('view_training_targets'): the positive sampled proposals of the detection losses, the mask targets
    build_mask_targets crops for them from the masks of their matched objects, and the mask logits the mask loss
    compares with them. The same seed gives the same mask loss through forward, and the evaluation without ground
    truth returns no targets but the masks of the final detections.
    """
    model = build_test_model(dtype=torch.float32, instance_segmentation=True,
                             mask_head_settings=MIXED_MASK_HEAD_SETTINGS, neck_type="none").train()
    images, boxes, labels = get_fixed_batch()
    images, boxes = images.float(), [image_boxes.float() for image_boxes in boxes]
    masks = build_box_masks(boxes=boxes, image_size=model.input_image_size)
    torch.manual_seed(seed=4)
    with torch.no_grad():
        stages = model.forward_instance_segmentation_stages(input_tensor=images, ground_truth_bounding_boxes=boxes,
                                                            ground_truth_labels=labels, ground_truth_masks=masks)
    targets = stages["training_targets"]

    # The mask proposals are the positive sampled proposals of the detection losses, with their labels
    positives = targets["sampled_labels"] > 0
    number_positives = int(positives.sum())
    assert number_positives > 0 and targets["mask_proposals"].shape == (number_positives, 5)
    assert sorted(map(tuple, targets["mask_proposals"].tolist())) == sorted(
        map(tuple, targets["sampled_proposals"][positives].tolist()))
    assert bool((targets["mask_labels"] > 0).all())

    # Targets cropped by build_mask_targets, and the mask loss of the logits against them
    expected_targets = build_mask_targets(ground_truth_masks=masks, proposal_boxes=targets["mask_proposals"],
                                          matched_ground_truth_indices=targets["mask_matched_ground_truth_indices"],
                                          mask_size=model.mask_size)
    assert torch.equal(input=targets["mask_targets"], other=expected_targets)
    assert targets["mask_logits"].shape == (number_positives, model.number_classes, model.mask_size, model.mask_size)
    expected_loss = compute_mask_loss(mask_logits=targets["mask_logits"], labels=targets["mask_labels"],
                                      mask_targets=expected_targets)
    assert torch.equal(input=stages["model_output_dictionary"]["mask_loss"], other=expected_loss)

    # Same seed, same mask loss through forward
    torch.manual_seed(seed=4)
    with torch.no_grad():
        outputs = model(input_tensor=images, ground_truth_bounding_boxes=boxes, ground_truth_labels=labels,
                        ground_truth_masks=masks)
    assert torch.equal(input=outputs["mask_loss"], other=expected_loss)

    # No targets without ground truth, the masks of the final detections in evaluation mode
    model.eval()
    with torch.no_grad():
        evaluation_stages = model.forward_instance_segmentation_stages(
            input_tensor=images, image_windows=build_whole_input_windows(images=images))
    assert evaluation_stages["training_targets"] is None
    assert "final_detection_masks" in evaluation_stages["model_output_dictionary"]


def spread_boxes_over_levels(proposals: torch.Tensor, levels: List[int]) -> torch.Tensor:
    """
    Stands for TwoStageDetector.find_proposal_levels on the test model, whose levels share their anchor sizes so that
    every box takes its first level: gives every box a level read from its own corners, whatever the other boxes of
    the call, so that the boxes of one call are read at several levels.

    Args:
        proposals (torch.Tensor): The [K, 5] boxes (image index, then the corners).
        levels (List[int]): The detection levels of the model.

    Returns:
        torch.Tensor: The [K] int64 level of every box.
    """
    level_numbers = torch.tensor(data=levels, dtype=torch.int64)
    return level_numbers[proposals[:, 1:].sum(dim=1).round().long() % len(levels)]


@pytest.mark.parametrize(argnames=["mask_head_settings", "neck_type"], argvalues=[
    (MIXED_MASK_HEAD_SETTINGS, "none"), (EVERY_FINE_INPUT_MASK_HEAD_SETTINGS, "path_aggregation"),
    (SHARED_IMAGE_BRANCH_MASK_HEAD_SETTINGS, "path_aggregation")])
def test_segmenter_predicts_the_masks_of_given_boxes(mask_head_settings: Dict[str, Any], neck_type: str) -> None:
    """
    Verifies predict_proposal_masks, the masks an instance segmenter predicts as the teacher of a knowledge
    distillation for boxes it did not sample: one [number_classes, M, M] mask per box and none for no box, the very
    masks of its own stages for the ground truth boxes added to its own proposals, which both read at the level of
    their best anchor, and, the boxes being spread over the levels, the mask of every box in the order of the boxes
    whatever the level each is read at, the one it gets when given alone, which is another one than at the level of
    its best anchor.

    Args:
        mask_head_settings (Dict[str, Any]): The mask head settings of the test model.
        neck_type (str): The 'Neck.type' of the test model.
    """
    model = build_test_model(dtype=torch.float32, instance_segmentation=True, mask_head_settings=mask_head_settings,
                             neck_type=neck_type).eval()
    images, boxes, labels = get_fixed_batch()
    images, boxes = images.float(), [image_boxes.float() for image_boxes in boxes]
    masks = build_box_masks(boxes=boxes, image_size=model.input_image_size)
    torch.manual_seed(seed=4)
    with torch.no_grad():
        stages = model.forward_instance_segmentation_stages(
            input_tensor=images, image_windows=build_whole_input_windows(images=images),
            ground_truth_bounding_boxes=boxes, ground_truth_labels=labels, ground_truth_masks=masks)
    feature_maps = {"feature_maps": stages["backbone_output_tensor_dictionary"],
                    "skip_feature_maps": stages["backbone_skip_dictionary"]}
    proposals, own_masks = stages["training_targets"]["mask_proposals"], stages["training_targets"]["mask_logits"]

    # Its own positive proposals and no box: the ground truth copies are read at the level of their best anchor by
    # its stages too, the other proposals at the level of the region proposal head they come from
    with torch.no_grad():
        predicted_masks = model.predict_proposal_masks(**feature_maps, proposals=proposals)
        no_masks = model.predict_proposal_masks(**feature_maps, proposals=proposals[:0])
    assert predicted_masks.shape == (proposals.shape[0], model.number_classes, model.mask_size, model.mask_size)
    assert no_masks.shape == (0, model.number_classes, model.mask_size, model.mask_size)
    ground_truth_copies = torch.stack(tensors=[
        (boxes[int(proposal[0])] == proposal[1:]).all(dim=-1).any() for proposal in proposals])
    assert int(ground_truth_copies.sum()) > 1
    assert torch.allclose(input=predicted_masks[ground_truth_copies], other=own_masks[ground_truth_copies], atol=1e-5)

    # Boxes spread over the levels: the mask of every box given alone, in the order of the boxes
    levels = sorted(int(level_name) for level_name in stages["backbone_output_tensor_dictionary"])
    spread_levels = spread_boxes_over_levels(proposals=proposals, levels=levels)
    assert len(set(spread_levels.tolist())) == len(levels) and spread_levels.tolist() != sorted(spread_levels.tolist())
    with patch.object(target=model, attribute="find_proposal_levels",
                      side_effect=partial(spread_boxes_over_levels, levels=levels)), torch.no_grad():
        spread_masks = model.predict_proposal_masks(**feature_maps, proposals=proposals)
        single_masks = torch.cat(tensors=[
            model.predict_proposal_masks(**feature_maps, proposals=proposals[box_index:box_index + 1])
            for box_index in range(proposals.shape[0])], dim=0)
    assert torch.allclose(input=spread_masks, other=single_masks, atol=1e-5)
    moved_boxes = spread_levels != model.find_proposal_levels(proposals=proposals)
    assert bool(moved_boxes.any()) and not bool(moved_boxes.all())
    assert torch.allclose(input=spread_masks[~moved_boxes], other=predicted_masks[~moved_boxes], atol=1e-5)
    assert not torch.allclose(input=spread_masks[moved_boxes], other=predicted_masks[moved_boxes], atol=1e-3)


def test_instance_segmentation_stages_pass_the_ignored_boxes_to_the_detector() -> None:
    """
    Verifies that the stages of the instance segmenter give the ignored boxes of a knowledge distillation to the
    stages of the detector, with the ground truth, so that the background anchors and proposals inside the uncertain
    detections of a teacher are left out of the samples of the instance segmenter as of the detector.
    """
    model = build_test_model(dtype=torch.float32, instance_segmentation=True,
                             mask_head_settings=MIXED_MASK_HEAD_SETTINGS, neck_type="none").train()
    images, boxes, labels = get_fixed_batch()
    images, boxes = images.float(), [image_boxes.float() for image_boxes in boxes]
    masks = build_box_masks(boxes=boxes, image_size=model.input_image_size)
    ignored_boxes = [torch.tensor(data=[[0.0, 0.0, 64.0, 64.0]]), torch.zeros(size=(0, 4))]
    with patch.object(target=model, attribute="forward_detection_stages",
                      wraps=model.forward_detection_stages) as detection_stages, torch.no_grad():
        model.forward_instance_segmentation_stages(
            input_tensor=images, ground_truth_bounding_boxes=boxes, ground_truth_labels=labels,
            ground_truth_masks=masks, ignored_bounding_boxes=ignored_boxes)
        model.forward_instance_segmentation_stages(
            input_tensor=images, ground_truth_bounding_boxes=boxes, ground_truth_labels=labels,
            ground_truth_masks=masks)
    assert detection_stages.call_args_list[0].kwargs["ignored_bounding_boxes"] is ignored_boxes
    assert detection_stages.call_args_list[1].kwargs["ignored_bounding_boxes"] is None


def test_passes_with_ground_truth_skip_the_masks_of_the_final_detections() -> None:
    """
    Verifies that the training and validation passes of the instance segmenter (with ground truth, in training and in
    evaluation mode) skip the final detections and their masks, which only the evaluation without ground truth reads,
    at the five losses recorded before, and that this evaluation still gives the masks recorded before.
    """
    model = build_test_model(dtype=torch.float64, instance_segmentation=True)
    images, boxes, labels = get_fixed_batch()
    windows = build_whole_input_windows(images=images)
    masks = build_box_masks(boxes=boxes, image_size=model.input_image_size)
    with patch.object(target=InstanceSegmenter, attribute="predict_detection_masks",
                      side_effect=AssertionError("masks of the final detections predicted with ground truth")), \
            patch(target="vision_training.models.detection.two_stage_detector.postprocess_detections",
                  side_effect=AssertionError("final detections computed with ground truth")):
        for training_mode, seed, expected_losses in [(True, 2, EXPECTED_SEGMENTER_TRAINING_LOSSES),
                                                     (False, 5, EXPECTED_SEGMENTER_VALIDATION_LOSSES)]:
            model.train(mode=training_mode)
            torch.manual_seed(seed=seed)
            with torch.no_grad():
                outputs = model(input_tensor=images, image_windows=windows, ground_truth_bounding_boxes=boxes,
                                ground_truth_labels=labels, ground_truth_masks=masks)
            assert set(outputs) == set(expected_losses)
            losses = {key: float(value) for key, value in outputs.items()}
            assert losses == pytest.approx(expected=expected_losses, rel=1e-9)

    # Evaluation without ground truth: the masks of the final detections, as recorded before
    model.eval()
    torch.manual_seed(seed=3)
    with torch.no_grad():
        outputs = model(input_tensor=images, image_windows=windows)
    assert outputs["number_detections"].tolist() == [100, 100]
    assert float(outputs["final_detection_masks"].sum()) == pytest.approx(expected=EXPECTED_EVALUATION_MASK_SUM,
                                                                          rel=1e-9)


def test_mask_panel_gives_one_row_per_level_and_its_fine_inputs(capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the Mask Architecture panel of the launch: the fine inputs shared by the levels (image branch, backbone
    skips at the mask resolution) on its settings line, and one row per level with its RoI Align grid, its backbone
    skips at the pool size, its doublings and its mask size, the mask of level 7 (pool 5, doubled to 10) alone resized
    to the mask resolution of 14.

    Args:
        capsys (pytest.CaptureFixture): The captured standard output of the printed panel.
    """
    model = build_test_model(dtype=torch.float32, instance_segmentation=True,
                             mask_head_settings=EVERY_FINE_INPUT_MASK_HEAD_SETTINGS)
    model.print_mask_summary()
    mask_text = capsys.readouterr().out
    assert "Image Branch: RoI Align [14, 14] of the input" in strip_console_codes(text=mask_text)
    assert "Skips At Mask Size: backbone blocks 0, 2 before pooling" in strip_console_codes(text=mask_text)
    assert [(row[0], row[3], row[4], row[6]) for row in read_panel_rows(console_output=mask_text)] == [
        ("5", "[7, 7]", "4", "1 → [14, 14]"), ("6", "[14, 14]", "4", "0 → [14, 14]"),
        ("7", "[5, 5]", "4", "1 → [10, 10]")]
    assert [row[-1].startswith("[14, 14]") for row in read_panel_rows(console_output=mask_text)] == [True] * 3
    assert strip_console_codes(text=mask_text).count("resized") == 1
