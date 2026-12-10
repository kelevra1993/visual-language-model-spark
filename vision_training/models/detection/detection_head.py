"""
Second stage of the object detector: the DetectionHead pools the proposals with RoIAlign, runs them through a
ConvolutionBlock and fully connected layers, and predicts the class scores and the per-class box offsets. Built for
every detection block by the TwoStageDetector, or once for all the blocks when the head is shared by the levels
('Detector.shared'), every proposal being then pooled from the map of its own level at the spatial scale of that level.
"""

import torch

from typing import Any, Dict, Optional, Tuple
from torchvision.ops import roi_align
from torch import nn

from vision_training.models.components.convolution_block import ConvolutionBlock
from vision_training.models.components.fully_connected_block import build_fully_connected_block
from vision_training.models.detection.box_operations import apply_regression_predictions


class DetectionHead(nn.Module):
    """
    Classifies and refines the proposals of the detection levels it reads: one level, or every level when the
    detection head is shared by the levels ('Detector.shared').
    """

    def __init__(self, detector_configuration: Dict[str, Any], number_classes: int, input_channels: int,
                 feature_map_normalization: str, batch_normalization_momentum: float, input_image_size: int,
                 feature_map_sizes: Dict[str, int], dtype: torch.dtype, device: torch.device,
                 modules: Dict[str, Any]) -> None:
        """
        Initializes the detection head of one feature map scale, or the detection head shared by every scale.

        This module receives pooled features from the ROI Align layer and processes them through
        convolutional blocks followed by fully connected layers. Finally, it outputs the
        class scores and bounding box regression offsets for the detected objects.

        Args:
            detector_configuration (Dict[str, Any]): The detection head of its level
                ('DetectionLevels.<level>.detector'), the same on every level for the shared head.
            number_classes (int): The total number of classes to predict (including background).
            input_channels (int): The number of channels in the input feature maps, the same on every level for the
                shared head.
            feature_map_normalization (str): The chosen normalization layer type (e.g., 'batch', 'layer', 'none').
            batch_normalization_momentum (float): The momentum of the running statistics of the batch normalization of
                the convolutional block.
            input_image_size (int): The spatial dimension (height and width) of the original input image.
            feature_map_sizes (Dict[str, int]): The spatial dimension (height and width) of the feature map of every
                level it reads, keyed by level: its own level alone, or every level for the shared head.
            dtype (torch.dtype): The tensor data type.
            device (torch.device): The computational device.
            modules (Dict[str, Any]): The 'Detector.modules' configuration selecting the architecture
                modules ('squeeze_and_excite', 'residual_nets', 'inception') of the convolutional block.
        """
        super(DetectionHead, self).__init__()

        self.dtype = dtype
        self.device = device
        self.number_classes = number_classes
        self.input_image_size = input_image_size
        self.feature_map_sizes = dict(feature_map_sizes)
        self.level_names = list(feature_map_sizes)
        self.feature_map_normalization = feature_map_normalization

        # The spatial scale of every level is the ratio used by RoIAlign to map coordinates from the original
        # input image space down into the downsampled feature map coordinate space (e.g., 32 / 1024 = 1/32)
        self.spatial_scales = {level_name: feature_map_size / self.input_image_size
                               for level_name, feature_map_size in feature_map_sizes.items()}
        self.roi_align_pool_size = detector_configuration["roi_align_pool_size"]

        self.convolution_number_layers = detector_configuration["convolutions"][0]
        convolution_output_channels = detector_configuration["convolutions"][1]
        self.fully_connected_dimensions = detector_configuration["fully_connected"]

        # Convolutional feature extraction block
        self.convolutional_block = ConvolutionBlock(
            input_channels=input_channels, output_channels=convolution_output_channels,
            bias=True, number_layers=self.convolution_number_layers,
            kernel_size=3, stride=1, padding=1,
            feature_map_normalization=self.feature_map_normalization,
            batch_normalization_momentum=batch_normalization_momentum,
            activation=True, dropout_rate=0.0, add_pooling=False, device=self.device, dtype=self.dtype,
            squeeze_and_excite=bool(modules["squeeze_and_excite"]),
            residual=bool(modules["residual_nets"]), pre_activation=False, projection_shortcut=False,
            inception=bool(modules["inception"]))

        # Fully connected layers, without normalization so that the checkpoints keep their layers
        flattened_dimension = self.roi_align_pool_size * self.roi_align_pool_size * convolution_output_channels
        self.fully_connected_block = build_fully_connected_block(input_dimension=flattened_dimension,
                                                                 dimensions=self.fully_connected_dimensions,
                                                                 dropout_rate=0.0, add_dropout_layers=False,
                                                                 normalization="none",
                                                                 batch_normalization_momentum=0.1,
                                                                 device=self.device, dtype=self.dtype)

        # Final task-specific output layers
        # Object classification layer (outputs un-normalized logits for number_classes)
        self.classifier = nn.Linear(in_features=detector_configuration["fully_connected"][-1],
                                    out_features=self.number_classes, device=self.device, dtype=self.dtype)

        # Bounding box regression layer (outputs [dx, dy, dw, dh] per class)
        self.bounding_box_regressor = nn.Linear(in_features=detector_configuration["fully_connected"][-1],
                                                out_features=self.number_classes * 4,
                                                device=self.device, dtype=self.dtype)

    def forward(self, proposal_boxes: torch.Tensor,
                input_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Classifies and refines the sampled proposals of the one level this head reads, pooled from the feature map of
        that level. The shared head, which reads several levels, pools the proposals of every level with
        pool_box_features and predicts them at once with predict_from_pooled_features instead.

        Args:
            proposal_boxes (torch.Tensor): A tensor of shape [K, 5] representing the sampled proposals across the
                batch, where the first column is the batch index and the rest are [x1, y1, x2, y2].
            input_tensor (torch.Tensor): Batched feature map from backbone of shape [Batch, Channels, Height, Width].

        Returns:
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]: The class logits [K, number_classes], the box
                regressions [K, number_classes, 4] and the refined boxes [K, number_classes, 4] of
                predict_from_pooled_features, None in training mode.

        Raises:
            ValueError: If the head reads more than one level, the map of the proposals being then ambiguous.
        """
        if len(self.level_names) != 1:
            raise ValueError(f"The detection head reads the levels {self.level_names}: pool the proposals of every "
                             f"level with pool_box_features, then predict them with predict_from_pooled_features.")
        pooled_features = self.pool_box_features(proposal_boxes=proposal_boxes, input_tensor=input_tensor,
                                                 level_name=self.level_names[0])
        return self.predict_from_pooled_features(pooled_features=pooled_features, proposal_boxes=proposal_boxes)

    def pool_box_features(self, proposal_boxes: torch.Tensor, input_tensor: torch.Tensor,
                          level_name: str) -> torch.Tensor:
        """
        Pools every proposal from the feature map of one level at the spatial scale of that level, the input of the
        convolution block of the head of that level or of the head shared by the levels.

        Args:
            proposal_boxes (torch.Tensor): The [K, 5] proposals, the image index followed by the [x1, y1, x2, y2]
                corners in network input pixels.
            input_tensor (torch.Tensor): The [Batch, Channels, Height, Width] feature map of the level.
            level_name (str): The detection level of the feature map, one of the levels the head reads.

        Returns:
            torch.Tensor: The [K, Channels, Pool_Size, Pool_Size] pooled features.

        Raises:
            ValueError: If the head does not read the level, whose spatial scale it does not know.
        """
        if level_name not in self.spatial_scales:
            raise ValueError(f"The detection head reads the levels {self.level_names}, not level {level_name!r}.")

        # RoIAlign: Extract and pool features for each proposal
        # A sampling ratio of 0 uses an adaptive number of sampling points per bin (identical to torchvision's default
        # of -1), and is the value the ONNX RoiAlign operator expects, so the export keeps it without warning
        return roi_align(input=input_tensor, boxes=proposal_boxes,
                         output_size=(self.roi_align_pool_size, self.roi_align_pool_size),
                         spatial_scale=self.spatial_scales[level_name], sampling_ratio=0, aligned=True)

    def predict_from_pooled_features(self, pooled_features: torch.Tensor, proposal_boxes: torch.Tensor
                                     ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Predicts the class logits, the per-class box offsets and the refined boxes of pooled proposals, whatever the
        levels they were pooled from: the convolution block, the fully connected layers and the two output layers.
        The refined boxes, read by the final detections only, are decoded in evaluation mode: in training mode the
        losses read the offsets, and decoding the K x number_classes boxes of every step would be wasted.

        Args:
            pooled_features (torch.Tensor): The [K, Channels, Pool_Size, Pool_Size] pooled features
                (pool_box_features).
            proposal_boxes (torch.Tensor): The [K, 5] proposals in the order of the pooled features, the image index
                followed by the corners, the boxes the offsets are applied to.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]: A tuple containing:
                - classification_scores (torch.Tensor): The predicted class logits of shape [K, number_classes].
                - box_regressions (torch.Tensor): The predicted bounding box regressions of shape [K, number_classes,
                  4].
                - detection_boxes (Optional[torch.Tensor]): The final bounding box coordinates after
                 applying regression offsets of shape [K, number_classes, 4], None in training mode.
        """
        # Convolutional Block: Process the pooled features
        # Input Shape: [K, Channels, Pool_Size, Pool_Size]
        # Output Shape: [K, Conv_Out_Channels, Pool_Size, Pool_Size]
        enhanced_pooled_features = self.convolutional_block(input_tensor=pooled_features)

        # Flatten the spatial dimensions for the fully connected layers
        # Input Shape: [K, Conv_Out_Channels, Pool_Size, Pool_Size]
        # Output Shape: [K, Flattened_Dimension]
        flattened_enhanced_pooled_features = enhanced_pooled_features.flatten(start_dim=1)

        # Fully Connected Block: Deep feature extraction
        # Input Shape: [K, Flattened_Dimension]
        # Output Shape: [K, FC_Out_Dimension]
        fully_connected_output_tensor = self.fully_connected_block(input=flattened_enhanced_pooled_features)

        # Prediction Heads: Output classification and regression predictions
        # Output Classification Shape: [K, number_classes]
        classification_scores = self.classifier(input=fully_connected_output_tensor)

        # Output Regression Shape: [K, number_classes * 4] -> reshaped to [K, number_classes, 4]
        box_regressions = self.bounding_box_regressor(input=fully_connected_output_tensor)

        # Reshape box regressions to isolate the coordinates per class cleanly
        number_boxes = box_regressions.shape[0]
        box_regressions = box_regressions.reshape(number_boxes, self.number_classes, 4)

        # The final boxes of evaluation mode only, the training losses reading the offsets. The proposal_boxes have
        # shape [K, 5] where the first column is the batch index, sliced [:, 1:] to extract the [K, 4] coordinates
        if self.training:
            return classification_scores, box_regressions, None
        detection_boxes = apply_regression_predictions(regression_predictions=box_regressions.detach(),
                                                       boxes=proposal_boxes[:, 1:])
        return classification_scores, box_regressions, detection_boxes
