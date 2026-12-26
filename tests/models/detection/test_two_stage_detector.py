"""
Tests of the intermediate results of vision_training/models/detection/two_stage_detector.py read by the instance
segmenter: the level and matched ground truth of the sampled proposals and the proposal of every final detection
carried through forward_detection_stages, and the filtered proposals and the anchors of every level read by the anchor
and proposal recall of the detection trainers. The box loss of the configuration trains the detection heads, the
criterion of its final NMS suppresses the detections of the evaluation, and the padding copies of the proposal filter
never become detections of the evaluation, which match those of the deployed detector. The training targets returned
for the training target viewer are those the losses were computed on. As the teacher of a knowledge distillation, the
detector predicts the classes and box offsets of the boxes of its student with the heads of the level of their best
anchor (predict_proposals); as the student, it leaves the background anchors and proposals inside its ignored boxes
out of its training samples and returns the outputs of its region proposal heads.
The training and validation passes skip the decoded boxes, the regrouping by image and the final detections they
never read, at the losses recorded before.
"""

import pytest
import re
import torch

from unittest.mock import patch

from tests.models.detection.test_detector_baseline import EXPECTED_TRAINING_LOSSES, get_fixed_batch
from tests.fixtures.configuration_fixtures import get_detection_model_configuration
from tests.testing_utilities import build_test_model, build_whole_input_windows, read_panel_rows, strip_console_codes
from vision_training.deployment.export_specifications import compare_detections
from vision_training.losses.detection_losses import LOCALISATION_LOSS_BETA
from vision_training.models.detection.inference_detector import InferenceDetector
from vision_training.models.detection.postprocessing import postprocess_detections
from vision_training.models.detection.two_stage_detector import TwoStageDetector
from vision_training.models.detection.target_assignment import (batch_assign_targets_to_anchors,
                                                                compute_best_anchor_overlaps)

# Losses of the fixed batch in evaluation mode with ground truth (the validation pass), seed 5, recorded before the
# passes with ground truth skipped the regrouping by image, the decoded boxes and the final detections they never read
EXPECTED_VALIDATION_LOSSES = {"region_proposal_classification_loss": 0.6868340969085693,
                              "region_proposal_localisation_loss": 0.9107653112982489,
                              "detection_classification_loss": 1.7917532121115598,
                              "detection_regression_loss": 0.5073973526570194}


@pytest.mark.parametrize(argnames="neck_type", argvalues=["none", "path_aggregation"])
def test_detection_stages_carry_levels_and_matched_ground_truths(neck_type: str) -> None:
    """
    Verifies that with ground truth the sampled proposals carry their level and their matched ground truth (an index
    exactly for the positive proposals, whose label is the one of that ground truth), and that in evaluation mode the
    level of every proposal and the proposal of every final detection are returned, so that the level of every
    detection can be read, with the filtered proposals, their level and their validity for the proposal recall. The
    anchors of every level are given for the anchor recall. With a neck, the feature maps returned to the mask heads
    are those of the neck, at the size of their block with the neck channels.

    Args:
        neck_type (str): The 'Neck.type' of the detector.
    """
    model = build_test_model(dtype=torch.float64, neck_type=neck_type)
    images, boxes, labels = get_fixed_batch()
    level_numbers = {int(level) for level in model.detector_heads_dictionary}

    # Training path: matched ground truth of every positive sampled proposal
    model.train()
    with torch.no_grad():
        stages = model.forward_detection_stages(input_tensor=images,
                                                image_windows=build_whole_input_windows(images=images),
                                                ground_truth_bounding_boxes=boxes,
                                                ground_truth_labels=labels)
    detections = stages["aggregated_detections_dictionary"]
    positive_mask = detections["sliced_labels"] > 0
    assert bool(positive_mask.any())
    assert torch.equal(input=detections["sliced_matched_ground_truth_indices"] >= 0, other=positive_mask)
    assert set(detections["sliced_origins"].tolist()) <= level_numbers
    for proposal_index in torch.nonzero(input=positive_mask).flatten().tolist():
        image_index = int(detections["sliced_batch_indices"][proposal_index, 0])
        ground_truth_index = int(detections["sliced_matched_ground_truth_indices"][proposal_index])
        assert int(labels[image_index][ground_truth_index]) == int(detections["sliced_labels"][proposal_index])
    assert set(stages["backbone_output_tensor_dictionary"]) == {str(level) for level in level_numbers}
    for level_name, feature_map in stages["backbone_output_tensor_dictionary"].items():
        assert feature_map.shape[1:] == (model.detection_input_information[level_name]["number_channels"],
                                         *[model.detection_input_information[level_name]["feature_map_size"]] * 2)
    assert {information["number_channels"] for information in model.detection_input_information.values()} == (
        {32} if neck_type != "none" else {64})

    # Inference path: level of every proposal, and proposal of every final detection
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor=images, image_windows=build_whole_input_windows(images=images))
    proposal_levels = outputs["sliced_origins"]
    assert proposal_levels.shape == outputs["classification_scores"].shape[:2]
    detection_levels = torch.gather(input=proposal_levels, dim=1, index=outputs["final_detection_proposal_indices"])
    assert set(detection_levels.flatten().tolist()) <= level_numbers

    # Filtered proposals of every image with their level and the mask of the valid ones, read by the proposal recall
    assert outputs["proposal_boxes"].shape == (*outputs["valid_proposal_mask"].shape, 4)
    assert outputs["proposal_levels"].shape == outputs["valid_proposal_mask"].shape
    assert outputs["valid_proposal_mask"].dtype == torch.bool and bool(outputs["valid_proposal_mask"].any())
    assert set(outputs["proposal_levels"][outputs["valid_proposal_mask"]].tolist()) <= level_numbers

    # Anchors of every level in network input pixels, read by the anchor recall at launch
    level_anchors = model.get_level_anchors()
    assert set(level_anchors) == level_numbers
    assert all(anchors.dim() == 2 and anchors.shape[1] == 4 and anchors.shape[0] > 0
               for anchors in level_anchors.values())

    # Anchor generator of every level, holding those anchors, read by the anchor recall to find the best anchors
    level_anchor_generators = model.get_level_anchor_generators()
    assert set(level_anchor_generators) == level_numbers
    assert all(level_anchor_generators[level].anchors is level_anchors[level] for level in level_numbers)

    # Every valid detection is the decoded box of its proposal for its class, clipped to the image
    for image_index in range(images.shape[0]):
        for detection_index in range(int(outputs["number_detections"][image_index])):
            proposal_index = int(outputs["final_detection_proposal_indices"][image_index, detection_index])
            label = int(outputs["final_detection_labels"][image_index, detection_index])
            proposal_box = outputs["detection_boxes"][image_index, proposal_index, label].clamp(
                min=0.0, max=float(model.input_image_size))
            assert torch.allclose(input=proposal_box, other=outputs["final_detection_boxes"][image_index,
                                                                                             detection_index])


def test_complete_iou_box_loss_trains_the_detection_heads_only() -> None:
    """
    Verifies that the 'Detector.box_loss' set to "complete_iou" changes the localisation loss of the detection heads
    and nothing else, the region proposal network keeping its smooth L1 loss: the same seed sampling the same positives
    with both box losses, the classification losses and the region proposal localisation loss are equal, while the
    detection CIoU loss is finite, different from the smooth L1 one and backpropagates to the box regression layers of
    the detection heads.
    """
    images, boxes, labels = get_fixed_batch()
    losses = {}
    for box_loss in ["smooth_l1", "complete_iou"]:
        model = build_test_model(dtype=torch.float64, box_loss=box_loss).train()
        torch.manual_seed(seed=2)
        outputs = model(input_tensor=images, image_windows=build_whole_input_windows(images=images),
                        ground_truth_bounding_boxes=boxes, ground_truth_labels=labels)
        losses[box_loss] = {key: value for key, value in outputs.items() if key.endswith("_loss")}

    # Classification losses and the region proposal localisation loss unchanged, the detection one changed and finite
    for loss_name in ["region_proposal_classification_loss", "detection_classification_loss",
                      "region_proposal_localisation_loss"]:
        assert torch.equal(input=losses["complete_iou"][loss_name], other=losses["smooth_l1"][loss_name])
    complete_iou_loss = losses["complete_iou"]["detection_regression_loss"].detach()
    assert bool(torch.isfinite(input=complete_iou_loss)) and 0 < float(complete_iou_loss) < 2
    assert not torch.isclose(input=complete_iou_loss, other=losses["smooth_l1"]["detection_regression_loss"].detach())

    # Gradients of the CIoU loss reaching the box regression layers of the detection heads, the last model built
    model.zero_grad()
    losses["complete_iou"]["detection_regression_loss"].backward()
    regressor_gradients = [parameter.grad for name, parameter in model.named_parameters()
                           if name.startswith("detector_heads_dictionary") and ".bounding_box_regressor." in name]
    assert regressor_gradients and all(gradient is not None and bool(torch.isfinite(input=gradient).all())
                                       for gradient in regressor_gradients)
    assert any(float(gradient.abs().sum()) > 0 for gradient in regressor_gradients)


def test_plain_l1_box_loss_trains_the_detection_heads_only() -> None:
    """
    Verifies that the 'Detector.box_loss' set to "l1" (the smooth L1 of beta 0) changes the localisation loss of the
    detection heads and nothing else: the same seed sampling the same positives, the classification losses and the
    region proposal localisation loss are those of "smooth_l1", while the detection regression loss is above the smooth
    L1 one by at most beta / 2 for each of the 4 offsets of a positive, every positive counting once.
    """
    images, boxes, labels = get_fixed_batch()
    losses = {}
    for box_loss in ["smooth_l1", "l1"]:
        model = build_test_model(dtype=torch.float64, box_loss=box_loss).train()
        torch.manual_seed(seed=2)
        with torch.no_grad():
            losses[box_loss] = model(input_tensor=images, image_windows=build_whole_input_windows(images=images),
                                     ground_truth_bounding_boxes=boxes, ground_truth_labels=labels)

    # Classification losses and the region proposal localisation loss unchanged, the detection one above smooth L1
    for loss_name in ["region_proposal_classification_loss", "detection_classification_loss",
                      "region_proposal_localisation_loss"]:
        assert torch.equal(input=losses["l1"][loss_name], other=losses["smooth_l1"][loss_name])
    loss_increase = float(losses["l1"]["detection_regression_loss"] - losses["smooth_l1"]["detection_regression_loss"])
    assert 0.0 < loss_increase <= 4 * LOCALISATION_LOSS_BETA / 2


def test_final_nms_criterion_of_the_configuration_suppresses_the_evaluated_detections() -> None:
    """
    Verifies that the 'nms_criterion' and 'nms_distance_exponent' of the 'Detector' section reach the final
    postprocessing of the eager detector in evaluation mode: the same weights and images give the same head outputs
    with the greedy NMS and with DIoU-NMS, the final detections of each model being those postprocess_detections gives
    with its own criterion, and different from one another on the untrained detector, whose boxes overlap.
    """
    images, _, _ = get_fixed_batch()
    nms_settings = {"iou": 1.0, "distance_iou": 0.6}
    outputs, models = {}, {}
    for nms_criterion, nms_distance_exponent in nms_settings.items():
        models[nms_criterion] = build_test_model(dtype=torch.float64, nms_criterion=nms_criterion,
                                                 nms_distance_exponent=nms_distance_exponent)
        assert models[nms_criterion].detection_nms_criterion == nms_criterion
        assert models[nms_criterion].detection_nms_distance_exponent == nms_distance_exponent
        torch.manual_seed(seed=3)
        with torch.no_grad():
            outputs[nms_criterion] = models[nms_criterion](input_tensor=images,
                                                           image_windows=build_whole_input_windows(images=images))

    # Same head outputs, and the final detections of the criterion and exponent of every model
    for key in ["classification_scores", "detection_boxes"]:
        assert torch.equal(input=outputs["iou"][key], other=outputs["distance_iou"][key])
    for nms_criterion, nms_distance_exponent in nms_settings.items():
        model, model_outputs = models[nms_criterion], outputs[nms_criterion]
        expected_detections = postprocess_detections(
            classification_scores=model_outputs["classification_scores"],
            detection_boxes=model_outputs["detection_boxes"],
            valid_proposal_mask=torch.ones_like(input=model_outputs["classification_scores"][..., 0], dtype=torch.bool),
            image_windows=build_whole_input_windows(images=images), score_threshold=model.detection_score_threshold,
            nms_iou_threshold=model.detection_nms_iou_threshold, nms_criterion=nms_criterion,
            nms_distance_exponent=nms_distance_exponent,
            maximum_detections=model.maximum_detections, input_image_size=model.input_image_size,
            suppress_candidates_only=True)
        for key, expected_value in expected_detections.items():
            assert torch.equal(input=model_outputs[key], other=expected_value), f"{key} differs for {nms_criterion}"
    assert not torch.equal(input=outputs["iou"]["final_detection_boxes"],
                           other=outputs["distance_iou"]["final_detection_boxes"])


def test_padding_proposals_never_become_evaluated_detections() -> None:
    """
    Verifies that the eager detector in evaluation mode masks the padding copies of the proposal filter like the
    deployed InferenceDetector: with a proposal suppression leaving half of the 50 proposal slots to padding copies of
    random survivors, and a final NMS threshold of 1.0, which keeps identical boxes, the evaluation gives the detections
    of the deployed detector, none of them read on a padding proposal, instead of every detection of a copied survivor
    twice. The mask of the valid proposals is carried in the order of the head outputs, with as many valid proposals
    per image as the proposal filter kept.
    """
    model = build_test_model(dtype=torch.float32)
    model.region_proposal_filter.nms_iou_threshold = 0.05
    model.detection_nms_iou_threshold = 1.0
    model.maximum_detections = 5000
    detector = InferenceDetector(model=model).eval()
    images = torch.rand(size=(2, 3, 512, 512), generator=torch.Generator().manual_seed(0)) * 255.0

    with torch.no_grad():
        eager_outputs = model(input_tensor=images, image_windows=build_whole_input_windows(images=images))
        inference_outputs = detector(images=images, image_windows=build_whole_input_windows(images=images))

    # Half of the proposal slots are padding copies
    survivor_counts = eager_outputs["valid_proposal_mask"].sum(dim=1)
    assert survivor_counts.tolist() == [25, 25] and eager_outputs["valid_proposal_mask"].shape[1] == 50

    # Same detections as the deployed detector
    assert torch.equal(input=eager_outputs["number_detections"], other=inference_outputs[3])
    assert compare_detections(reference=[eager_outputs[key].numpy() for key in [
        "final_detection_boxes", "final_detection_scores", "final_detection_labels", "number_detections"]],
        candidate=[output.numpy() for output in inference_outputs], box_tolerance=1e-4, score_tolerance=1e-6) == []

    # The mask in the order of the head outputs counts the same survivors per image, every detection being read on
    # a valid proposal
    assert torch.equal(input=eager_outputs["sliced_valid_mask"].sum(dim=1), other=survivor_counts)
    for image_index in range(images.shape[0]):
        number_detections = int(eager_outputs["number_detections"][image_index])
        detection_proposals = eager_outputs["final_detection_proposal_indices"][image_index, :number_detections]
        assert bool(eager_outputs["sliced_valid_mask"][image_index, detection_proposals].all())


def test_training_and_validation_passes_skip_the_unread_detections() -> None:
    """
    Verifies that the passes with ground truth, training and validation (evaluation mode), skip the work whose outputs
    only the evaluation without ground truth reads, with the losses recorded before: the detection heads decode no box
    in training mode, with one head per level as with the head shared by the levels, and neither the regrouping of the
    head outputs by image (_rearrange_predictions_by_batch) nor the final detections (postprocess_detections) run, the
    outputs holding the four losses alone. The evaluation without ground truth still gives its detections.
    """
    images, boxes, labels = get_fixed_batch()
    windows = build_whole_input_windows(images=images)
    shared_model = build_test_model(dtype=torch.float64, neck_type="path_aggregation", shared_detector=True).train()
    with patch.object(target=TwoStageDetector, attribute="_rearrange_predictions_by_batch",
                      side_effect=AssertionError("regrouped by image with ground truth")), \
            patch(target="vision_training.models.detection.two_stage_detector.postprocess_detections",
                  side_effect=AssertionError("final detections computed with ground truth")):
        # Training and validation passes of the fixed batch, at the losses recorded before the skipped work, each on
        # the freshly built detector, whose batch normalization statistics no training pass has moved
        for training_mode, seed, expected_losses in [(True, 2, EXPECTED_TRAINING_LOSSES),
                                                     (False, 5, EXPECTED_VALIDATION_LOSSES)]:
            model = build_test_model(dtype=torch.float64).train(mode=training_mode)
            torch.manual_seed(seed=seed)
            with torch.no_grad():
                stages = model.forward_detection_stages(input_tensor=images, image_windows=windows,
                                                        ground_truth_bounding_boxes=boxes, ground_truth_labels=labels)
            assert set(stages["model_output_dictionary"]) == set(expected_losses)
            losses = {key: float(value) for key, value in stages["model_output_dictionary"].items()}
            assert losses == pytest.approx(expected=expected_losses, rel=1e-9)
            assert (stages["aggregated_detections_dictionary"]["detection_boxes"] is None) == training_mode

        # The head shared by the levels decodes no box in training either
        with torch.no_grad():
            shared_stages = shared_model.forward_detection_stages(
                input_tensor=images, ground_truth_bounding_boxes=boxes, ground_truth_labels=labels)
        assert shared_stages["aggregated_detections_dictionary"]["detection_boxes"] is None
        assert all(torch.isfinite(input=loss) for loss in shared_stages["model_output_dictionary"].values())

    # The evaluation without ground truth regroups the head outputs and gives the final detections
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor=images, image_windows=windows)
    assert {"classification_scores", "detection_boxes", "sliced_origins", "final_detection_boxes"} <= set(outputs)
    assert not any(key.endswith("_loss") for key in outputs)


def test_training_targets_are_those_the_losses_were_computed_on() -> None:
    """
    Verifies the training targets returned by forward_detection_stages for the training target viewer
    ('view_training_targets'): the anchors labelled as batch_assign_targets_to_anchors labels them with the
    'RegionProposal' thresholds, regressing to the boxes of their objects, the sampled anchors among the foreground and
    background ones within the sampling counts, the filtered proposals with objectness probabilities, and the sampled
    proposals of the detection losses, the ground truth copies among them being the boxes of their matched object, of
    its class. The same seed gives the same losses with and without reading the targets, and the evaluation without
    ground truth returns none.
    """
    model = build_test_model(dtype=torch.float64).train()
    images, boxes, labels = get_fixed_batch()
    torch.manual_seed(seed=2)
    with torch.no_grad():
        stages = model.forward_detection_stages(input_tensor=images, ground_truth_bounding_boxes=boxes,
                                                ground_truth_labels=labels)
    targets = stages["training_targets"]

    # Anchors of every level with the labels of the target assignment
    assert torch.equal(input=targets["anchors"], other=model.anchors)
    assert targets["anchor_levels"].shape == (model.anchors.shape[0],)
    assert set(targets["anchor_levels"].tolist()) == {int(level) for level in model.detector_heads_dictionary}
    _, expected_labels = batch_assign_targets_to_anchors(
        batched_ground_truth_boxes=boxes, batched_anchors=model.anchors.unsqueeze(dim=0).expand(size=(2, -1, 4)),
        background_iou_threshold=model.region_proposal_configuration["background_iou_threshold"],
        foreground_iou_threshold=model.region_proposal_configuration["foreground_iou_threshold"])
    assert torch.equal(input=targets["anchor_labels"], other=expected_labels)

    # The foreground anchors regress to boxes of the objects of their image
    for image_index, image_boxes in enumerate(boxes):
        foreground_targets = targets["anchor_target_boxes"][image_index][expected_labels[image_index] == 1]
        assert bool((foreground_targets.unsqueeze(dim=1) == image_boxes.unsqueeze(dim=0)).all(dim=-1).any(dim=1).all())

    # Sampled anchors among the foreground and background ones, within the sampling counts of every image
    positives, negatives = targets["sampled_positive_anchors"], targets["sampled_negative_anchors"]
    assert bool(positives.any()) and bool((expected_labels[positives] == 1).all())
    assert bool((expected_labels[negatives] == 0).all()) and not bool((positives & negatives).any())
    configuration = model.region_proposal_configuration
    assert bool((positives.sum(dim=1) <= configuration["number_training_positives"]).all())
    assert bool(((positives | negatives).sum(dim=1) <= configuration["total_training_samples"]).all())

    # Filtered proposals with their objectness probabilities, before the ground truth boxes are added
    assert targets["proposal_boxes"].shape == (*targets["valid_proposal_mask"].shape, 4)
    assert targets["proposal_scores"].shape == targets["proposal_levels"].shape == targets["valid_proposal_mask"].shape
    assert 0.0 <= float(targets["proposal_scores"].min()) and float(targets["proposal_scores"].max()) <= 1.0

    # Sampled proposals: every ground truth copy is the box of its matched object and a positive of its class
    copies = targets["sampled_ground_truth_copies"]
    number_sampled = targets["sampled_proposals"].shape[0]
    assert targets["sampled_labels"].shape == targets["sampled_levels"].shape == copies.shape == (number_sampled,)
    assert int(copies.sum()) == sum(len(image_boxes) for image_boxes in boxes)
    for proposal_index in torch.nonzero(input=copies).flatten().tolist():
        image_index = int(targets["sampled_proposals"][proposal_index, 0])
        ground_truth_index = int(targets["sampled_matched_ground_truth_indices"][proposal_index])
        assert torch.equal(input=targets["sampled_proposals"][proposal_index, 1:],
                           other=boxes[image_index][ground_truth_index])
        assert int(targets["sampled_labels"][proposal_index]) == int(labels[image_index][ground_truth_index])

    # Same seed, same losses through forward, which drops the targets
    torch.manual_seed(seed=2)
    with torch.no_grad():
        outputs = model(input_tensor=images, ground_truth_bounding_boxes=boxes, ground_truth_labels=labels)
    for loss_name in [key for key in outputs if key.endswith("_loss")]:
        assert torch.equal(input=outputs[loss_name], other=stages["model_output_dictionary"][loss_name])

    # No targets without ground truth
    model.eval()
    with torch.no_grad():
        assert model.forward_detection_stages(input_tensor=images, image_windows=build_whole_input_windows(
            images=images))["training_targets"] is None


@pytest.mark.parametrize(argnames=("neck_type", "shared_detector"), argvalues=[("none", False),
                                                                               ("path_aggregation", True)])
def test_teacher_classifies_boxes_with_the_heads_of_their_best_anchor_level(neck_type: str,
                                                                           shared_detector: bool) -> None:
    """
    Verifies that the detector predicting the boxes of another detector (the teacher of a distillation) gives every
    box the class logits and the box offsets its detection heads give it at the level of its best anchor among its
    levels, in the order of the boxes, with one head per level or one head shared by the levels, and none without any
    box.

    Args:
        neck_type (str): The 'Neck.type' of the detector, a neck giving the levels the equal channels of a shared head.
        shared_detector (bool): The 'Detector.shared' of the detector.
    """
    model = build_test_model(dtype=torch.float64, neck_type=neck_type, shared_detector=shared_detector).eval()
    images, boxes, _ = get_fixed_batch()
    with torch.no_grad():
        stages = model.forward_detection_stages(input_tensor=images,
                                                image_windows=build_whole_input_windows(images=images))
    feature_maps = stages["backbone_output_tensor_dictionary"]
    outputs = stages["model_output_dictionary"]

    # Boxes of both images, the ground truth boxes then a few of the filtered proposals, as [K, 5] proposals
    image_boxes = [torch.cat(tensors=[boxes[image_index], outputs["proposal_boxes"][image_index][
        outputs["valid_proposal_mask"][image_index]][:20]], dim=0) for image_index in range(images.shape[0])]
    proposals = torch.cat(tensors=[torch.cat(tensors=[torch.full(size=(image_box_tensor.shape[0], 1),
                                                                 fill_value=float(image_index), dtype=torch.float64),
                                                      image_box_tensor], dim=1)
                                   for image_index, image_box_tensor in enumerate(image_boxes)], dim=0)

    # Anchors of every level kept to one range of widths, the test detector giving every level the same scales, so
    # that boxes of different sizes have their best anchor on different levels
    level_width_ranges = {5: (0.0, 70.0), 6: (70.0, 150.0), 7: (150.0, 1024.0)}
    level_anchors = {}
    for level, anchors in model.get_level_anchors().items():
        anchor_widths = anchors[:, 2] - anchors[:, 0]
        level_anchors[level] = anchors[(anchor_widths >= level_width_ranges[level][0]) &
                                       (anchor_widths < level_width_ranges[level][1])]

    # Level of the best anchor of every box, then the logits of the heads of every level on every box
    levels = sorted(level_anchors)
    best_level_overlaps = torch.stack(tensors=[compute_best_anchor_overlaps(
        padded_boxes=proposals[:, 1:].unsqueeze(dim=0), anchors=level_anchors[level].to(dtype=torch.float64))
        for level in levels], dim=-1)[0]
    proposal_levels = [levels[level_position] for level_position in best_level_overlaps.argmax(dim=-1).tolist()]
    with torch.no_grad(), patch.object(target=model, attribute="get_level_anchors", return_value=level_anchors):
        class_logits, box_regressions = model.predict_proposals(feature_maps=feature_maps, proposals=proposals)
        level_outputs = model.predict_level_detections(
            feature_maps=feature_maps, level_proposals={level_name: proposals for level_name in feature_maps})
        empty_class_logits, empty_box_regressions = model.predict_proposals(feature_maps=feature_maps,
                                                                            proposals=proposals[:0])
    expected_class_logits = torch.stack(tensors=[level_outputs[str(level)][0][box_index]
                                                 for box_index, level in enumerate(proposal_levels)])
    expected_box_regressions = torch.stack(tensors=[level_outputs[str(level)][1][box_index]
                                                    for box_index, level in enumerate(proposal_levels)])
    assert len(set(proposal_levels)) > 1
    assert class_logits.shape == (proposals.shape[0], model.number_classes)
    assert torch.allclose(input=class_logits, other=expected_class_logits)
    assert empty_class_logits.shape == (0, model.number_classes)

    # Box offsets of every class from the same heads, those of two levels differing for the same box
    assert box_regressions.shape == (proposals.shape[0], model.number_classes, 4)
    assert torch.allclose(input=box_regressions, other=expected_box_regressions)
    assert not torch.allclose(input=level_outputs[str(levels[0])][1], other=level_outputs[str(levels[1])][1])
    assert empty_box_regressions.shape == (0, model.number_classes, 4)


def test_launch_panels_give_one_row_per_detection_level(capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the launch panels of the detector: the region proposal panel gives one row per level with its feature map,
    convolutions, anchor scales and ratios and its anchors grouped by three, their total in the footer; the detection
    panel gives the modules every head shares once, on its settings line, and one row per level; the receptive field
    panel gives the anchor scales of the detection blocks in their own column.

    Args:
        capsys (pytest.CaptureFixture): The captured standard output of the printed panels.
    """
    configuration, device, dtype = get_detection_model_configuration()
    configuration["Detector"]["modules"]["residual_nets"] = True
    detector = TwoStageDetector(configuration=configuration, device=device, dtype=dtype)

    # One region proposal row per level (32 x 32 x 6 = 6 144 anchors on level 5), the total in the footer
    detector.print_region_proposal_summary()
    region_proposal_text = capsys.readouterr().out
    assert read_panel_rows(console_output=region_proposal_text) == [
        ["5", "[32, 32]", "2 × 128", "[64, 128]", "[0.5, 1.0, 2.0]", "6 144"],
        ["6", "[16, 16]", "2 × 128", "[64, 128]", "[0.5, 1.0, 2.0]", "1 536"],
        ["7", "[8, 8]", "2 × 128", "[64, 128]", "[0.5, 1.0, 2.0]", "384"]]
    assert re.search(pattern=r"Total +8 064", string=strip_console_codes(text=region_proposal_text))

    # The modules of the detection heads once on the settings line, one row per level without a modules column
    detector.print_detection_summary()
    detection_text = capsys.readouterr().out
    assert strip_console_codes(text=detection_text).count("Residual Shortcuts") == 1
    assert read_panel_rows(console_output=detection_text) == [
        ["5", "[32, 32]", "0.0312", "[7, 7]", "2 × 64", "[256, 128]"],
        ["6", "[16, 16]", "0.0156", "[7, 7]", "2 × 64", "[256, 128]"],
        ["7", "[8, 8]", "0.0078", "[7, 7]", "2 × 64", "[256, 128]"]]

    # The anchor scales beside the receptive field of the detection blocks only
    detector.print_receptive_field_summary()
    receptive_field_rows = read_panel_rows(console_output=capsys.readouterr().out)
    assert [row[-1] for row in receptive_field_rows if row[0] in ["5", "6", "7"]] == ["[64, 128]"] * 3
    assert all(len(row) == 5 for row in receptive_field_rows if row[0] not in ["5", "6", "7"])


def test_detection_modules_move_to_a_column_when_the_heads_differ(capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the modules of the detection heads are written in a column when the heads of the levels use
    different ones: a head of one convolution adds no residual shortcut, unlike the heads of two convolutions.

    Args:
        capsys (pytest.CaptureFixture): The captured standard output of the printed panel.
    """
    configuration, device, dtype = get_detection_model_configuration()
    configuration["Detector"]["modules"]["residual_nets"] = True
    configuration["DetectionLevels"]["5"]["detector"]["convolutions"] = [1, 64]
    detector = TwoStageDetector(configuration=configuration, device=device, dtype=dtype)

    detector.print_detection_summary()
    assert [(row[0], row[4], row[-1]) for row in read_panel_rows(console_output=capsys.readouterr().out)] == [
        ("5", "1 × 64", "-"), ("6", "2 × 64", "Residual Shortcuts"), ("7", "2 × 64", "Residual Shortcuts")]


def test_ignored_boxes_leave_background_anchors_and_proposals_out_of_the_samples() -> None:
    """
    Verifies the ignored boxes of forward_detection_stages, the uncertain teacher detections of a knowledge
    distillation: with an ignored box covering the whole second image, its background anchors become ignored anchors
    and neither a negative anchor nor a background proposal of that image is sampled, its objects still giving their
    foreground anchors and proposals, while the first image, without ignored box, keeps the anchor labels it has
    without them and its negative samples. The losses stay finite, the outputs of the region proposal heads of every
    level are returned, and ignored boxes without ground truth are refused.
    """
    model = build_test_model(dtype=torch.float64).train()
    images, boxes, labels = get_fixed_batch()
    ignored_boxes = [torch.zeros(size=(0, 4), dtype=torch.float64),
                     torch.tensor(data=[[-2000.0, -2000.0, 4000.0, 4000.0]], dtype=torch.float64)]
    torch.manual_seed(seed=2)
    with torch.no_grad():
        stages = model.forward_detection_stages(input_tensor=images, ground_truth_bounding_boxes=boxes,
                                                ground_truth_labels=labels, ignored_bounding_boxes=ignored_boxes)
        reference_stages = model.forward_detection_stages(input_tensor=images, ground_truth_bounding_boxes=boxes,
                                                          ground_truth_labels=labels)
    targets, reference_targets = stages["training_targets"], reference_stages["training_targets"]

    # Anchors: the background ones of the second image are ignored, its foreground ones and the first image unchanged
    assert torch.equal(input=targets["anchor_labels"][0], other=reference_targets["anchor_labels"][0])
    assert bool((reference_targets["anchor_labels"][1] == 0).any())
    assert torch.equal(input=targets["anchor_labels"][1], other=reference_targets["anchor_labels"][1].masked_fill(
        mask=reference_targets["anchor_labels"][1] == 0, value=-1.0))
    assert int(targets["sampled_negative_anchors"][1].sum()) == 0
    assert int(targets["sampled_negative_anchors"][0].sum()) > 0
    assert int(targets["sampled_positive_anchors"][1].sum()) > 0

    # Sampled proposals: only foreground ones in the second image, both kinds in the first
    sampled_images = targets["sampled_proposals"][:, 0]
    assert bool((targets["sampled_labels"][sampled_images == 1] > 0).all()) and bool((sampled_images == 1).any())
    assert bool((targets["sampled_labels"][sampled_images == 0] == 0).any())
    assert bool((reference_targets["sampled_labels"][reference_targets["sampled_proposals"][:, 0] == 1] == 0).any())
    assert all(bool(torch.isfinite(input=loss_value)) for loss_name, loss_value in
               stages["model_output_dictionary"].items() if loss_name.endswith("_loss"))

    # Outputs of the region proposal head of every level, one objectness logit per anchor
    region_proposal_outputs = stages["region_proposal_output_tensor_dictionary"]
    assert list(region_proposal_outputs) == list(stages["backbone_output_tensor_dictionary"])
    for level_name, level_outputs in region_proposal_outputs.items():
        assert level_outputs["classification_scores"].shape == (
            images.shape[0], model.level_anchor_generators[level_name].anchors.shape[0])

    # The ignored boxes are read with the ground truth only
    with pytest.raises(expected_exception=ValueError, match="read with the ground truth boxes only"):
        model.forward_detection_stages(input_tensor=images, ignored_bounding_boxes=ignored_boxes)
