"""
Trainer of the instance segmentation task: the detection trainer with the instance masks of the COCO loaders, the
instance segmenter with its mask loss, the masks moved by the geometric augmentations with their boxes recomputed, and
the evaluation of the checkpoints with the box and mask average precisions and mean average recalls (the mask ones
sizing the objects by their mask areas), at the network resolution or, with 'evaluation.original_resolution', at the
original resolution of the test images (the detections restored to them, scored against the objects of the original
annotations), the proposal recall, the class thresholds, confusion matrix and error images of the detection trainer
matched by the masks, the sample and error images painting the masks under the boxes at the network resolution and
captioning every detection with its box and mask overlaps with its object, and the training target viewer of the
detection trainer with the mask targets of a few positive regions of interest of every image. With
'Data.instance_index_maps', the loaders give one instance index map per image, expanded into the masks on the device
by prepare_batch (and on the CPU for the input viewer). With a teacher run ('Distillation'), it adds to the
distillation of the detection trainer the masks of the teacher detections, which become those of the images without
labels, and the distillation of the masks of the positive proposals ('Distillation.mask_weight'). Registered for the
instance segmentation task in the task registry.
"""

import numpy as np
import torch

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vision_training.core.contracts import EvaluationResults, InstanceSegmentationBatch
from vision_training.data.detection.coco_masks import expand_instance_index_maps
from vision_training.data.preprocessing import restore_boxes_to_original_image
from vision_training.evaluation.detection.average_precision_report import summarise_average_precisions
from vision_training.evaluation.evaluation_report import write_class_metrics_file
from vision_training.losses.distillation_losses import compute_distillation_loss
from vision_training.models.detection.box_operations import get_intersection_over_union
from vision_training.models.instance_segmentation.instance_segmenter import InstanceSegmenter
from vision_training.models.instance_segmentation.mask_operations import (compute_mask_intersection_over_union,
                                                                          paste_instance_masks)
from vision_training.trainers.detection_trainer import DETECTION_DISTILLATION_LOSSES, DetectionTrainer
from vision_training.utilities.visualization import (build_mask_target_strip, convert_image_to_array,
                                                     overlay_instance_masks)

# Number of detection masks of a 1024 x 1024 image pasted and compared with the ground truth masks at once, scaled
# inversely to the number of pixels of the evaluated image, bounding the memory of the pasted detection masks at any
# resolution (a 1024 x 1024 float mask takes 4 MB); the ground truth masks of the image are compared all at once
MASK_OVERLAP_CHUNK_SIZE = 16
MASK_OVERLAP_REFERENCE_PIXELS = 1024 * 1024

# Positive regions of interest of a training image whose mask targets the training target viewer draws, at most one
# per object (the region overlapping its object the least, where the cropping of the target matters most)
MAXIMUM_MASK_TARGET_REGIONS = 8

# First sentences of the legends of the mean average precision tables, the mask mAP@0.5 comparing the checkpoints
MASK_TABLE_LEGEND = "The mask mAP@0.5 of all the objects compares the checkpoints of the run."
BOX_TABLE_LEGEND = "Box average precisions of the same detections, comparable with the object detection runs."


class InstanceSegmentationTrainer(DetectionTrainer):
    """
    Trainer of the instance segmentation task: the instance segmenter trained on COCO-format datasets with
    segmentations, its five losses tracked, its instance masks moved by the geometric augmentations, and every
    evaluated checkpoint scored with the box and mask mean average precisions on the test split.
    """

    TASK_NAME = "instance_segmentation"
    LOAD_INSTANCE_MASKS = True

    # The distillation runs the stages of the instance segmenter on the student and on its teacher, and adds the
    # distillation of the masks of the positive proposals to the optional losses of the detection
    STAGES_METHOD_NAME = "forward_instance_segmentation_stages"
    OPTIONAL_DISTILLATION_LOSSES = {
        **DETECTION_DISTILLATION_LOSSES,
        "distillation_mask_loss": ("mask_weight", "Distillation Mask Loss", "mask distillation")}

    # The class thresholds, the confusion matrix and the error images match the detections to the objects by their
    # masks, like the headline mask mAP
    MATCHING_OVERLAP_TYPE = "masks"

    # No predictions file: the setting 'evaluation.save_predictions' belongs to the object detection only
    WRITES_PREDICTIONS = False

    def __init__(self, experiment_configuration: Dict[str, Any], model_configuration: Dict[str, Any],
                 configuration_path: str | Path) -> None:
        """
        Reads the mask threshold of the evaluation and the sample images, the resolution of the evaluation and whether
        the loaders give instance index maps, then prepares the run like the detection trainer.

        Args:
            experiment_configuration (Dict[str, Any]): The processed 'ExperimentConfiguration' section.
            model_configuration (Dict[str, Any]): The processed model sections (Data, Backbone, DetectionLevels,
                RegionProposal, Detector, MaskHead).
            configuration_path (str | Path): The file path to the original YAML configuration used for this run.
        """
        # Probability from which a pixel of a pasted mask belongs to its object, for the mask overlaps and the images
        self.mask_threshold = model_configuration["MaskHead"]["inference"]["mask_threshold"]

        # Boxes and masks scored at the original resolution of the test images, and the masks of every image loaded
        # as one instance index map, read before the loaders are built
        self.original_resolution = experiment_configuration["evaluation"]["original_resolution"]
        self.instance_index_maps = model_configuration["Data"]["instance_index_maps"]
        super().__init__(experiment_configuration=experiment_configuration, model_configuration=model_configuration,
                         configuration_path=configuration_path)

    def build_model(self) -> InstanceSegmenter:
        """
        Builds the instance segmenter from the model configuration.

        Returns:
            InstanceSegmenter: The untrained instance segmenter.
        """
        return InstanceSegmenter(configuration=self.model_configuration, device=self.device, dtype=self.dtype)

    def get_tracked_metrics(self) -> Dict[str, str]:
        """
        Lists the losses of the detector and the mask loss, tracked on every training and validation batch, the
        mask loss following the losses of the detector, before the distillation losses and the teacher metrics of a
        run taught by a teacher (DetectionTrainer.get_tracked_metrics).

        Returns:
            Dict[str, str]: The display name of every tracked loss and batch metric.
        """
        tracked_metrics = {}
        for metric_key, display_name in super().get_tracked_metrics().items():
            tracked_metrics[metric_key] = display_name
            if metric_key == "detection_regression_loss":
                tracked_metrics["mask_loss"] = "Mask Loss"
        return tracked_metrics

    def prepare_batch(self, batch: Dict[str, Any]) -> InstanceSegmentationBatch:
        """
        Moves a batch to the device like the detection trainer, with the uint8 instance masks of every image: the
        instance index maps of the loaders ('Data.instance_index_maps') are moved to the device and expanded there
        into the masks, so that the rest of the training and the evaluation read the same masks either way. The
        masks and boxes of the objects at the original resolution, given by the test loader with
        'evaluation.original_resolution', stay on the CPU and are moved one image at a time by the evaluation, the
        original masks of a whole batch being possibly too large for the device.

        Args:
            batch (Dict[str, Any]): The batch dictionary yielded by a COCO loader with instance masks.

        Returns:
            InstanceSegmentationBatch: The batch ready for the instance segmenter.
        """
        # Masks expanded on the device from the instance index maps, or the masks of the loader moved to it
        if "instance_index_maps" in batch:
            instance_masks = expand_instance_index_maps(
                index_maps=batch["instance_index_maps"].to(device=self.device),
                object_counts=[image_labels.shape[0] for image_labels in batch["labels"]])
        else:
            instance_masks = [masks.to(device=self.device) for masks in batch["instance_masks"]]
        prepared_batch = {**super().prepare_batch(batch=batch), "instance_masks": instance_masks}

        # Objects at the original resolution of the test images, only in the test batches of that evaluation
        if "original_instance_masks" in batch:
            prepared_batch["original_instance_masks"] = batch["original_instance_masks"]
            prepared_batch["original_bounding_boxes"] = batch["original_bounding_boxes"]
        return prepared_batch

    def augment_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Randomly augments the training images, moving the instance masks with the geometric augmentations, the boxes
        becoming the tight boxes of the moved masks and the objects leaving the image being removed with their label
        and mask. The batch of the input viewer comes from the loader without prepare_batch: its instance index maps
        are expanded into the masks here, on the CPU, and left out of the augmented batch, which they no longer
        match.

        Args:
            batch (Dict[str, Any]): The training batch.

        Returns:
            Dict[str, Any]: The batch with its augmented images, boxes, labels and instance masks, and the
                'augmentation_reports' of its samples for the input viewer.
        """
        # Masks of the input viewer batch expanded from its maps, the prepared batches holding their masks already
        if "instance_index_maps" in batch:
            batch = {**{key: value for key, value in batch.items() if key != "instance_index_maps"},
                     "instance_masks": expand_instance_index_maps(
                         index_maps=batch["instance_index_maps"],
                         object_counts=[image_labels.shape[0] for image_labels in batch["labels"]])}
        images, bounding_boxes, labels, _, instance_masks, _, augmentation_reports = self.data_augmenter.augment_batch(
            images=batch["images"], bounding_boxes=batch["bounding_boxes"], labels=batch["labels"],
            instance_masks=batch["instance_masks"])
        return {**batch, "images": images, "bounding_boxes": bounding_boxes, "labels": labels,
                "instance_masks": instance_masks, "augmentation_reports": augmentation_reports}

    def merge_unlabelled_batch(self, batch: Dict[str, Any], unlabelled_batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Appends the images without labels of a distillation to a training batch like the detection trainer
        (DetectionTrainer.merge_unlabelled_batch), each with no mask yet, the teacher giving them theirs in the
        forward pass with their boxes: no mask per image, or with 'Data.instance_index_maps' an instance index map
        without any object.

        Args:
            batch (Dict[str, Any]): The training batch as the COCO loader gives it, with its instance masks or its
                instance index maps.
            unlabelled_batch (Dict[str, Any]): The batch of the unlabelled loader.

        Returns:
            Dict[str, Any]: The merged batch.
        """
        merged_batch = super().merge_unlabelled_batch(batch=batch, unlabelled_batch=unlabelled_batch)
        number_unlabelled = unlabelled_batch["images"].shape[0]

        # Maps without object for the images without labels, expanded into no mask by prepare_batch
        if "instance_index_maps" in batch:
            index_maps = batch["instance_index_maps"]
            empty_maps = torch.zeros(size=(number_unlabelled, *index_maps.shape[1:]), dtype=index_maps.dtype)
            return {**merged_batch, "instance_index_maps": torch.cat(tensors=[index_maps, empty_maps], dim=0)}

        # No mask per image without labels, at the size of the masks of the labelled images
        empty_masks = [batch["instance_masks"][0][:0] for _ in range(number_unlabelled)]
        return {**merged_batch, "instance_masks": list(batch["instance_masks"]) + empty_masks}

    def forward_pass(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs the instance segmenter with the ground truth boxes, labels and masks of the batch, giving its five losses,
        with the windows of the images, to which the detections of the validation are clipped. With a teacher run,
        the teacher gives the boxes and masks of the images without labels and the two segmenters are compared on the
        sampled proposals (DetectionTrainer.forward_distillation_pass).

        Args:
            batch (Dict[str, Any]): The prepared batch.

        Returns:
            Dict[str, Any]: The outputs of the instance segmenter, with its five losses, and its distillation losses
                with a teacher.
        """
        if self.teacher_model is not None:
            return self.forward_distillation_pass(batch=batch)
        return self.training_model(input_tensor=batch["images"], image_windows=batch["image_windows"],
                                   ground_truth_bounding_boxes=batch["bounding_boxes"],
                                   ground_truth_labels=batch["labels"], ground_truth_masks=batch["instance_masks"])

    def label_unlabelled_images(self, batch: Dict[str, Any], teacher_outputs: Dict[str, torch.Tensor],
                                teacher_positions: torch.Tensor, teacher_scale: float
                                ) -> Tuple[Dict[str, Optional[List[torch.Tensor]]], torch.Tensor]:
        """
        Gives the boxes, labels and masks the instance segmenter trains on in a distillation batch: those of the
        detection trainer (DetectionTrainer.label_unlabelled_images), with the ground truth masks of the labelled
        images and, for every image without labels, the masks of the confident detections of the teacher, which
        became its boxes. The mask of a detection is pasted into the image of the run inside its box
        (paste_instance_masks) and keeps the pixels reaching the mask threshold of the teacher
        ('MaskHead.inference.mask_threshold' of its run), as its own evaluation reads its masks.

        Args:
            batch (Dict[str, Any]): The prepared batch, with the 'labelled_mask' of a training batch holding images
                without labels.
            teacher_outputs (Dict[str, torch.Tensor]): The final detections of the teacher on the images it saw, in
                its input pixels, with their [T, K, M, M] 'final_detection_masks'.
            teacher_positions (torch.Tensor): The [B] place of every image of the batch among the images the teacher
                saw, -1 for the others.
            teacher_scale (float): The ratio of the input size of the teacher to the one of the run.

        Returns:
            Tuple[Dict[str, Optional[List[torch.Tensor]]], torch.Tensor]: The ground truth arguments of the stages
                of the instance segmenter, those of the detection trainer with the [G_i, H, W] uint8
                'ground_truth_masks' of every image, and the scalar mean number of teacher boxes per image.
        """
        ground_truth, teacher_boxes_per_image = super().label_unlabelled_images(
            batch=batch, teacher_outputs=teacher_outputs, teacher_positions=teacher_positions,
            teacher_scale=teacher_scale)
        instance_masks = list(batch["instance_masks"])
        if "labelled_mask" not in batch:
            return {**ground_truth, "ground_truth_masks": instance_masks}, teacher_boxes_per_image

        # Masks of the confident teacher detections of every image without labels, pasted inside the boxes it was
        # given, in the input pixels of the run
        _, _, confident_boxes = self.select_teacher_detections(teacher_outputs=teacher_outputs,
                                                               teacher_scale=teacher_scale)
        image_height, image_width = batch["images"].shape[-2:]
        unlabelled_images = torch.where(~batch["labelled_mask"])[0]
        unlabelled_positions = teacher_positions[unlabelled_images]
        for image_index, teacher_index in zip(unlabelled_images.tolist(), unlabelled_positions.tolist()):
            pasted_masks = paste_instance_masks(
                masks=teacher_outputs["final_detection_masks"][teacher_index, confident_boxes[teacher_index]],
                boxes=ground_truth["ground_truth_bounding_boxes"][image_index], image_height=image_height,
                image_width=image_width)
            instance_masks[image_index] = (pasted_masks >= self.teacher_model.mask_threshold).to(dtype=torch.uint8)
        return {**ground_truth, "ground_truth_masks": instance_masks}, teacher_boxes_per_image

    def compute_distillation_outputs(self, batch: Dict[str, Any], detection_stages: Dict[str, Any],
                                     teacher_stages: Dict[str, Any], distilled_mask: Optional[torch.Tensor],
                                     teacher_positions: torch.Tensor, teacher_scale: float) -> Dict[str, torch.Tensor]:
        """
        Compares the instance segmenter with its teacher like the detection trainer
        (DetectionTrainer.compute_distillation_outputs), then, with 'Distillation.mask_weight' above 0, on the masks
        of the positive sampled proposals of the images the teacher saw: the teacher predicts the masks of these
        proposals on its own feature maps (InstanceSegmenter.predict_proposal_masks), and the mask distillation loss
        compares, pixel by pixel, the softened probabilities of the two segmenters for the class of every proposal
        (compute_distillation_loss, every pixel being one binary decision). The masks of a teacher of another mask
        resolution are resized to the one of the run.

        Args:
            batch (Dict[str, Any]): The prepared batch.
            detection_stages (Dict[str, Any]): The stages of the instance segmenter on every image of the batch
                (InstanceSegmenter.forward_instance_segmentation_stages).
            teacher_stages (Dict[str, Any]): The stages of the teacher on the images it saw.
            distilled_mask (Optional[torch.Tensor]): The [B] boolean mask of the images the teacher saw, or None for
                every image (select_distilled_images).
            teacher_positions (torch.Tensor): The [B] place of every image of the batch among the images the teacher
                saw, -1 for the others.
            teacher_scale (float): The ratio of the input size of the teacher to the one of the run.

        Returns:
            Dict[str, torch.Tensor]: The distillation outputs of the detection trainer, with the
                'distillation_mask_loss' when its weight is above 0.
        """
        distillation_outputs = super().compute_distillation_outputs(
            batch=batch, detection_stages=detection_stages, teacher_stages=teacher_stages,
            distilled_mask=distilled_mask, teacher_positions=teacher_positions, teacher_scale=teacher_scale)
        if self.distillation_configuration["mask_weight"] == 0:
            return distillation_outputs

        # Positive proposals of the images the teacher saw, placed among its images and in its input pixels
        training_targets = detection_stages["training_targets"]
        mask_proposals = training_targets["mask_proposals"].detach()
        proposal_positions = teacher_positions[mask_proposals[:, 0].to(dtype=torch.int64)]
        distilled_rows = torch.where(proposal_positions >= 0)[0]
        mask_labels = training_targets["mask_labels"][distilled_rows]
        student_masks = training_targets["mask_logits"][distilled_rows, mask_labels]

        # Mask logits of the teacher for the class of every proposal, at the mask resolution of the run
        with torch.no_grad():
            teacher_proposals = torch.cat(tensors=[
                proposal_positions[distilled_rows].to(dtype=mask_proposals.dtype).unsqueeze(dim=1),
                mask_proposals[distilled_rows, 1:] * teacher_scale], dim=1)
            teacher_mask_logits = self.teacher_model.predict_proposal_masks(
                feature_maps=teacher_stages["backbone_output_tensor_dictionary"],
                skip_feature_maps=teacher_stages["backbone_skip_dictionary"], proposals=teacher_proposals)
            teacher_masks = teacher_mask_logits[torch.arange(end=distilled_rows.shape[0], device=self.device),
                                                mask_labels]
            if teacher_masks.shape[-2:] != student_masks.shape[-2:]:
                teacher_masks = torch.nn.functional.interpolate(
                    input=teacher_masks.unsqueeze(dim=1).to(dtype=torch.float32), size=student_masks.shape[-2:],
                    mode="bilinear", align_corners=False,
                    antialias=teacher_masks.shape[-1] > student_masks.shape[-1]).squeeze(dim=1)
        distillation_outputs["distillation_mask_loss"] = compute_distillation_loss(
            student_logits=student_masks.flatten(start_dim=1), teacher_logits=teacher_masks.flatten(start_dim=1),
            temperature=self.distillation_configuration["temperature"], output_mode="multi_label")
        return distillation_outputs

    def compute_training_targets(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Runs the instance segmenter on a prepared and augmented training batch with its ground truth, as the training
        step does, and gives the targets its losses were computed on, for the training target viewer: those of the
        detector with the mask targets and mask logits of the positive regions of interest
        (forward_instance_segmentation_stages).

        Args:
            batch (Dict[str, Any]): The prepared and augmented training batch.

        Returns:
            Dict[str, torch.Tensor]: The training targets of the batch, with their mask entries.
        """
        return self.model.forward_instance_segmentation_stages(
            input_tensor=batch["images"], ground_truth_bounding_boxes=batch["bounding_boxes"],
            ground_truth_labels=batch["labels"], ground_truth_masks=batch["instance_masks"])["training_targets"]

    def build_mask_target_section(self, batch: Dict[str, Any], training_targets: Dict[str, torch.Tensor],
                                  sample_index: int, width: int) -> Tuple[Optional[np.ndarray], List[str]]:
        """
        Draws the mask targets of a training image under its training target grid in the training target viewer: for
        every object, the positive region of interest of the mask loss overlapping it the least (where the target
        cropped from its mask by build_mask_targets differs most from the object), at most
        MAXIMUM_MASK_TARGET_REGIONS, each shown as the image cropped to the region with the contour of its target, the
        target, and the mask predicted for the class of the object, captioned with the box overlap of the region with
        its object and the overlap of the predicted mask (thresholded at the mask threshold) with the target.

        Args:
            batch (Dict[str, Any]): The prepared and augmented training batch, on the CPU.
            training_targets (Dict[str, torch.Tensor]): The training targets of the batch, on the CPU.
            sample_index (int): The index of the image in the batch.
            width (int): The width of the training target grid in pixels.

        Returns:
            Tuple[Optional[np.ndarray], List[str]]: The image of the mask targets, None for an image without positive
                region, and their panel lines.
        """
        image_rows = training_targets["mask_proposals"][:, 0].round().long() == sample_index
        number_regions = int(image_rows.sum())
        if number_regions == 0:
            return None, ["Mask targets : none (no positive RoI)"]

        # Positive regions of the image with their object, target and predicted mask of the class of the object
        region_boxes = training_targets["mask_proposals"][image_rows, 1:].float()
        region_labels = training_targets["mask_labels"][image_rows].long()
        region_objects = training_targets["mask_matched_ground_truth_indices"][image_rows].long()
        mask_targets = training_targets["mask_targets"][image_rows].float()
        mask_logits = training_targets["mask_logits"][image_rows].float()
        mask_probabilities = torch.sigmoid(mask_logits[torch.arange(end=number_regions), region_labels])

        # Box overlap of every region with its object, and the region of every object overlapping it the least
        object_boxes = batch["bounding_boxes"][sample_index].float()
        box_overlaps = get_intersection_over_union(boxes_1=region_boxes, boxes_2=object_boxes)[
            torch.arange(end=number_regions), region_objects]
        shown_regions = []
        for object_index in torch.unique(input=region_objects).tolist()[:MAXIMUM_MASK_TARGET_REGIONS]:
            object_regions = torch.nonzero(input=region_objects == object_index).flatten()
            shown_regions.append(int(object_regions[box_overlaps[object_regions].argmin()]))

        # Overlap of every predicted mask with its target, then the caption of every shown region
        predicted_masks = mask_probabilities >= self.mask_threshold
        target_masks = mask_targets >= 0.5
        mask_intersections = (predicted_masks & target_masks).flatten(start_dim=1).sum(dim=1)
        mask_unions = (predicted_masks | target_masks).flatten(start_dim=1).sum(dim=1)
        region_captions = []
        for region_index in shown_regions:
            mask_overlap = (f"{float(mask_intersections[region_index] / mask_unions[region_index]):.2f}"
                            if int(mask_unions[region_index]) > 0 else "none")
            region_captions.append(f"#{int(region_objects[region_index]) + 1} "
                                   f"{self.class_names[int(region_labels[region_index])]} | RoI IoU "
                                   f"{float(box_overlaps[region_index]):.2f} | mask IoU {mask_overlap}")
        mask_size = mask_targets.shape[-1]
        strip = build_mask_target_strip(
            image=convert_image_to_array(image=batch["images"][sample_index]),
            region_boxes=region_boxes[shown_regions].numpy(), mask_targets=mask_targets[shown_regions].numpy(),
            mask_probabilities=mask_probabilities[shown_regions].numpy(), region_captions=region_captions, width=width,
            title="Mask targets: RoI with its target contour | target | predicted mask of the class of its object")
        return strip, [f"Mask targets : {number_regions} positive RoIs, {len(shown_regions)} drawn (the loosest of "
                       f"every object)",
                       f"    Mask : {mask_size} x {mask_size} pixels, predicted masks thresholded at "
                       f"{self.mask_threshold:.2f} for their IoU"]

    def compute_sample_overlaps(self, ground_truth_boxes: np.ndarray, predicted_boxes: np.ndarray,
                                ground_truth_masks: Optional[np.ndarray],
                                predicted_masks: Optional[np.ndarray]) -> Dict[str, torch.Tensor]:
        """
        Gives the overlaps of the drawn detections of a sample or error image with its objects like the detection
        trainer, with the intersection over union of their masks at the network resolution, which matches the
        detections of a sample image as the masks match them in the evaluation (MATCHING_OVERLAP_TYPE).

        Args:
            ground_truth_boxes (np.ndarray): The [G, 4] boxes of the objects in network input pixels.
            predicted_boxes (np.ndarray): The [D, 4] boxes of the drawn detections.
            ground_truth_masks (Optional[np.ndarray]): The [G, H, W] binary masks of the objects.
            predicted_masks (Optional[np.ndarray]): The [D, H, W] binary masks of the drawn detections.

        Returns:
            Dict[str, torch.Tensor]: The [D, G] float64 overlaps of the "boxes" and of the "masks".
        """
        overlaps = super().compute_sample_overlaps(ground_truth_boxes=ground_truth_boxes,
                                                   predicted_boxes=predicted_boxes,
                                                   ground_truth_masks=ground_truth_masks,
                                                   predicted_masks=predicted_masks)
        image_height, image_width = ground_truth_masks.shape[-2], ground_truth_masks.shape[-1]
        overlaps["masks"] = compute_mask_intersection_over_union(
            predicted_masks=torch.from_numpy(predicted_masks), ground_truth_masks=torch.from_numpy(ground_truth_masks),
            chunk_size=max(1, MASK_OVERLAP_CHUNK_SIZE * MASK_OVERLAP_REFERENCE_PIXELS // (image_height * image_width))
        ).to(dtype=torch.float64)
        return overlaps

    def gather_image_detections(self, batch: Dict[str, Any], predictions: Dict[str, Any],
                                image_index: int) -> Dict[str, torch.Tensor]:
        """
        Gives the valid detections of one test image like the detection trainer, with the mask intersection over union
        of every valid detection with every ground truth mask and the area of every detection mask, computed on the
        device of the model from the detection masks pasted into the image, for the mask average precision (the areas
        sizing the detections) and the matching of the confusion matrix. The masks themselves are not kept, since
        those of a whole test split would not fit in memory. With 'evaluation.original_resolution', the detection
        boxes are restored to the original image, both for the box average precision and for pasting the masks, the
        detector having clipped every box to the window of its image before predicting its mask, and the masks are
        compared with the original ground truth masks; otherwise everything stays at the network resolution.

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The outputs of the instance segmenter.
            image_index (int): The index of the image in the batch.

        Returns:
            Dict[str, torch.Tensor]: The detection 'boxes' [D, 4], 'scores' [D] and 'labels' [D] of the image, their
                'mask_overlaps' [D, G] with its objects and their 'mask_areas' [D].
        """
        detection = super().gather_image_detections(batch=batch, predictions=predictions, image_index=image_index)
        number_detections = int(predictions["number_detections"][image_index])
        network_boxes = predictions["final_detection_boxes"][image_index, :number_detections]

        # Ground truth masks of the original image, moved to the device one image at a time, with the detection boxes
        # restored to that image
        if self.original_resolution:
            ground_truth_masks = batch["original_instance_masks"][image_index].to(device=self.device)
            image_height, image_width = ground_truth_masks.shape[-2], ground_truth_masks.shape[-1]
            paste_boxes = self.restore_detection_boxes(boxes=network_boxes, image_height=image_height,
                                                       image_width=image_width)
            detection["boxes"] = paste_boxes.cpu()
        else:
            ground_truth_masks = batch["instance_masks"][image_index]
            paste_boxes = network_boxes
        mask_overlaps, mask_areas = self.compute_mask_overlaps(predictions=predictions, detection_boxes=paste_boxes,
                                                               ground_truth_masks=ground_truth_masks,
                                                               image_index=image_index)
        detection["mask_overlaps"], detection["mask_areas"] = mask_overlaps.cpu(), mask_areas.cpu()
        return detection

    def gather_image_ground_truth(self, batch: Dict[str, Any], image_index: int) -> Dict[str, torch.Tensor]:
        """
        Gives the objects of one test image like the detection trainer, with the number of pixels of every ground truth
        mask, which sizes the objects of the mask average precision. With 'evaluation.original_resolution', the boxes
        and the mask areas are those of the original annotations, in the order of the objects at the network
        resolution kept for the proposal recall and the error images, and the image area is that of the original
        image, which the object sizes are then relative to.

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            image_index (int): The index of the image in the batch.

        Returns:
            Dict[str, torch.Tensor]: The ground truth 'boxes' [G, 4], 'labels' [G] and 'mask_areas' [G] of the image,
                and its 'image_area'.
        """
        ground_truth = super().gather_image_ground_truth(batch=batch, image_index=image_index)

        # Objects of the original annotations, or those of the network input
        if self.original_resolution:
            ground_truth["boxes"] = batch["original_bounding_boxes"][image_index].cpu()
            ground_truth_masks = batch["original_instance_masks"][image_index]
            ground_truth["image_area"] = float(ground_truth_masks.shape[-2] * ground_truth_masks.shape[-1])
        else:
            ground_truth_masks = batch["instance_masks"][image_index]
        ground_truth["mask_areas"] = (ground_truth_masks > 0).flatten(start_dim=1).sum(dim=1).cpu()
        return ground_truth

    def restore_detection_boxes(self, boxes: torch.Tensor, image_height: int, image_width: int) -> torch.Tensor:
        """
        Maps the detection boxes of the network input back to the original test image for the evaluation at the
        original resolution, undoing the resizing and the padding of the preprocessing (Data.image_settings) as a
        client of the exported model would, the boxes clipped to the image.

        Args:
            boxes (torch.Tensor): The [D, 4] [x1, y1, x2, y2] detection boxes in network input pixels, inside the window
                of their image.
            image_height (int): The height of the original image.
            image_width (int): The width of the original image.

        Returns:
            torch.Tensor: The [D, 4] float32 boxes in original image pixels, on the device of the given boxes.
        """
        image_settings = self.model_configuration["Data"]["image_settings"]
        restored_boxes = restore_boxes_to_original_image(
            bounding_boxes=boxes.detach().to(dtype=torch.float32).cpu().numpy(), image_width=image_width,
            image_height=image_height, image_size=image_settings["size"], keep_ratio=image_settings["keep_ratio"])
        return torch.from_numpy(restored_boxes).to(device=boxes.device, dtype=torch.float32)

    def compute_mask_overlaps(self, predictions: Dict[str, Any], detection_boxes: torch.Tensor,
                              ground_truth_masks: torch.Tensor, image_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the mask intersection over union of the valid detections of an image with its ground truth masks and
        the area of every detection mask, the detection masks being pasted into their boxes at the size of the ground
        truth masks and thresholded at the mask threshold, a few at a time (fewer on larger images).

        Args:
            predictions (Dict[str, Any]): The outputs of the instance segmenter, with the masks of the detections.
            detection_boxes (torch.Tensor): The [D, 4] boxes the masks of the D valid detections are pasted into, in
                the pixels of the ground truth masks.
            ground_truth_masks (torch.Tensor): The [G, H, W] binary ground truth masks of the image.
            image_index (int): The index of the image in the batch.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The [D, G] mask intersection over union of the D valid detections, and
                the [D] number of pixels of their thresholded masks.
        """
        number_detections = int(predictions["number_detections"][image_index])
        detection_masks = predictions["final_detection_masks"][image_index, :number_detections]
        image_height, image_width = ground_truth_masks.shape[-2], ground_truth_masks.shape[-1]
        binary_ground_truth_masks = ground_truth_masks > 0
        overlaps = [torch.zeros(size=(0, ground_truth_masks.shape[0]), dtype=torch.float64,
                                device=ground_truth_masks.device)]
        mask_areas = [torch.zeros(size=(0,), dtype=torch.int64, device=ground_truth_masks.device)]

        # Masks compared at once, as many as a chunk of 1024 x 1024 masks takes, at least one
        chunk_size = max(1, MASK_OVERLAP_CHUNK_SIZE * MASK_OVERLAP_REFERENCE_PIXELS // (image_height * image_width))

        # Paste and compare a chunk of detections at a time, counting the pixels of their masks
        for chunk_start in range(0, number_detections, chunk_size):
            chunk_end = chunk_start + chunk_size
            pasted_masks = paste_instance_masks(masks=detection_masks[chunk_start:chunk_end],
                                                boxes=detection_boxes[chunk_start:chunk_end],
                                                image_height=image_height, image_width=image_width)
            binary_detection_masks = pasted_masks >= self.mask_threshold
            overlaps.append(compute_mask_intersection_over_union(
                predicted_masks=binary_detection_masks, ground_truth_masks=binary_ground_truth_masks,
                chunk_size=chunk_size))
            # Pixels counted in int32 (twice as fast as the int64 sum of booleans), kept in int64 for the evaluation
            mask_areas.append(binary_detection_masks.flatten(start_dim=1).sum(dim=1, dtype=torch.int32).to(
                dtype=torch.int64))
        return torch.cat(tensors=overlaps, dim=0), torch.cat(tensors=mask_areas)

    def compute_evaluation_results(self, accumulator: Dict[str, Any], iteration: int) -> EvaluationResults:
        """
        Computes the mask and box mean average precisions of the test split for all the objects and for every object
        size (by mask and by box area), the mask and box mean average recalls, the mask mAP@0.5 of all the objects
        comparing the checkpoints, the score threshold of every class reaching the target precision with the masks (none
        when 'evaluation.target_precision' is null), the mask precision and recall of the detections kept from a few
        fixed scores and the proposal recall, and organises them for the report: the mask tables then the box tables
        (mean average precisions always shown, then the mean average recalls, the mask precision by score and the
        proposal recall, classes with the per-class report, the thresholds in the mask table), the box scalars under the
        names of the object detection and the mask scalars under 'Mask' names. The box and mask average precisions, the
        thresholds and the mask precision and recall at 'Detector.inference.score_threshold' of every class are saved
        together to class_metrics.csv in '<run>/[Checkpoint_]Evaluation/Iteration_<n>/', with the proposal
        recall (proposal_recall.csv), the class thresholds, the confusion matrix and the error images of the detection
        trainer (save_error_analysis). The report writes the rates as percentages, the headline mask mAP@0.5 included
        in the best checkpoint line of the evaluation of several checkpoints.

        Args:
            accumulator (Dict[str, Any]): The detections, with their mask overlaps and areas, and ground truths of the
                test split, with the confusion matrix, the error images and the proposal recall.
            iteration (int): The training iteration of the evaluated checkpoint.

        Returns:
            EvaluationResults: The results of the evaluation.
        """
        # Mask average precisions with the class thresholds, then the box ones, at the resolution of the evaluation
        resolution_name = "original image" if self.original_resolution else "network input"
        image_side = None if self.original_resolution else self.input_image_size
        mask_summary = summarise_average_precisions(
            detections=accumulator["detections"], ground_truths=accumulator["ground_truths"],
            number_classes=len(set(self.label_dictionary.values())), class_names=self.class_names, overlap_type="masks",
            title_prefix="Mask", name_prefix="Mask ", column_prefix="mask_", legend=MASK_TABLE_LEGEND,
            target_precision=self.target_precision, resolution_name=resolution_name, image_side=image_side,
            selection=self.detection_selection, size_report=self.size_report)
        box_summary = summarise_average_precisions(
            detections=accumulator["detections"], ground_truths=accumulator["ground_truths"],
            number_classes=len(set(self.label_dictionary.values())), class_names=self.class_names, overlap_type="boxes",
            title_prefix="Box", legend=BOX_TABLE_LEGEND, resolution_name=resolution_name, image_side=image_side,
            selection=self.detection_selection, size_report=self.size_report)
        proposal_recall = self.save_proposal_recall(accumulator=accumulator, iteration=iteration)

        # Class thresholds, confusion matrix and error images of the detections of the deployed instance segmenter, and
        # the mask precision and recall of the detections kept from the same score for every class
        error_analysis = self.save_error_analysis(accumulator=accumulator, iteration=iteration,
                                                  class_score_thresholds=mask_summary["class_score_thresholds"])

        # Box and mask average precisions and mask precision at 'Detector.inference.score_threshold' of every class in
        # one row per class, saved whatever the per-class report, and the proposal recall
        class_rows = [{**box_row, **mask_row, **error_analysis["class_columns"][mask_row["class_index"]]}
                      for box_row, mask_row in zip(box_summary["class_rows"], mask_summary["class_rows"], strict=True)]
        evaluation_folder = self.get_evaluation_folder(iteration=iteration)
        files = {"Class Metrics": write_class_metrics_file(class_rows=class_rows, evaluation_folder=evaluation_folder),
                 "Proposal Recall": proposal_recall["file"], **error_analysis["files"]}

        # Tables of the mean average precisions first, then the mean average recalls, the mask precision by score and
        # the proposal recall, then the per-class tables, each followed by its per-class recall table, the masks before
        # the boxes
        tables = [mask_summary["tables"]["precisions"], box_summary["tables"]["precisions"],
                  mask_summary["tables"]["recalls"], box_summary["tables"]["recalls"], error_analysis["table"],
                  proposal_recall["table"], mask_summary["tables"]["classes"], mask_summary["tables"]["class_recalls"],
                  box_summary["tables"]["classes"], box_summary["tables"]["class_recalls"]]
        return {"evaluated_samples": f"{len(accumulator['detections'])} Test Images", "metrics": {},
                "notes": error_analysis["notes"], "tables": tables,
                "scalars": {**box_summary["scalars"], **mask_summary["scalars"], **error_analysis["scalars"],
                            **proposal_recall["scalars"]},
                "class_scalars": {**box_summary["class_scalars"], **mask_summary["class_scalars"]},
                "images": error_analysis["images"], "files": files, "headline_metric": "Mask mAP@0.5/area",
                "percent_metrics": ["Mask mAP@0.5/area"]}

    def get_sample_masks(self, batch: Dict[str, Any], predictions: Dict[str, Any], sample_index: int,
                         kept_detections: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Gives the masks painted on a sample image under its boxes: the ground truth masks, and the masks of the kept
        detections pasted into their boxes at the network resolution and thresholded at the mask threshold.

        Args:
            batch (Dict[str, Any]): The prepared test batch.
            predictions (Dict[str, Any]): The outputs of the instance segmenter.
            sample_index (int): The index of the image in the batch.
            kept_detections (np.ndarray): The [K] flags of the valid detections drawn on the image.

        Returns:
            Tuple[Optional[np.ndarray], Optional[np.ndarray]]: The [N, H, W] ground truth and [M, H, W] predicted binary
                masks.
        """
        ground_truth_masks = batch["instance_masks"][sample_index]
        number_detections = kept_detections.shape[0]
        kept_indices = torch.from_numpy(np.flatnonzero(kept_detections)).to(device=ground_truth_masks.device)
        detection_masks = predictions["final_detection_masks"][sample_index, :number_detections][kept_indices]
        detection_boxes = predictions["final_detection_boxes"][sample_index, :number_detections][kept_indices]
        pasted_masks = paste_instance_masks(masks=detection_masks.detach(), boxes=detection_boxes.detach(),
                                            image_height=ground_truth_masks.shape[-2],
                                            image_width=ground_truth_masks.shape[-1])
        return ((ground_truth_masks > 0).cpu().numpy(), (pasted_masks >= self.mask_threshold).cpu().numpy())

    def get_input_sample_image(self, batch: Dict[str, Any], sample_index: int) -> torch.Tensor:
        """
        Gives the image of a batch shown by the input viewer and the input samples of a training launch with the masks
        of its objects painted in the colour of their class, so that the user checks the masks and their augmentations
        along with the boxes. The validation and test batches come from the loader as they are: with
        'Data.instance_index_maps', the map of the image is expanded into its masks here.

        Args:
            batch (Dict[str, Any]): The training, validation or test batch, on the CPU.
            sample_index (int): The index of the image in the batch.

        Returns:
            torch.Tensor: The [3, H, W] image in [0, 255] with its masks.
        """
        image = convert_image_to_array(image=batch["images"][sample_index])

        # Masks of the image, expanded from its instance index map when the batch holds maps
        if "instance_index_maps" in batch:
            instance_masks = expand_instance_index_maps(
                index_maps=batch["instance_index_maps"][sample_index:sample_index + 1],
                object_counts=[batch["labels"][sample_index].shape[0]])[0]
        else:
            instance_masks = batch["instance_masks"][sample_index]
        painted_image = overlay_instance_masks(image=image, instance_masks=instance_masks.cpu().numpy(),
                                               labels=batch["labels"][sample_index].cpu().numpy(),
                                               class_colours=self.class_colours)
        return torch.from_numpy(painted_image).permute(2, 0, 1).float()
