# Audit Actions Taken

Whenever a finding of a task audit report is implemented or left out on purpose, it is removed from its report and listed here.

## Shared Pipeline

If you are looking for a finding that left [general.md](general.md), or its copy in a task report, it is here.

| Finding | Status | Summary |
|---|---|---|
| B1 | Implemented | The rotation weights its edge pixels by their covered share once, not twice, and skips that share for a black fill. |
| B2 | Implemented | Boxes, polygons and keypoints use the per-axis scale of the rounded resized image, like the image and its masks. |
| B3 | Not implemented | No copy of the BatchNorm statistics nor gradient check at every step; a non-finite loss still skips its batch. |
| B4 | Not implemented | An error on a saving or evaluation iteration still skips that save or evaluation; the next scheduled one and the final save after the loop run. |
| B5 | Not implemented | Not a bug: the double normalization and ReLU of residual nets v2 beat ResNet-v1 in the audit's own test, so it stays. |
| B6 (B1 of frame_selection.md) | Implemented | The export of a frame selector with its averaged weights reads the thresholds of their evaluation (EMA folder). |
| B7 | Not implemented | No ceiling on the TensorRT tolerances nor real images in the overflow scans: the test split parity of the export checks TensorRT FP16. |
| B8 | Implemented | The images left out of a grouped pass are drawn over the whole split, so small groups are no longer starved. |
| B9 | Not implemented | COCO keypoints keep their integer pixel numbers: the half-pixel shift cancels when predictions are mapped back, and the edge drop needs flips the COCO configuration keeps off. |
| B10, EMA and optimizer state on save | Not implemented | Only the trained weights are checked on save: a NaN in the averaged weights or the optimizer state comes with NaN trained weights, whose save is already refused. |
| B10, dropout of frozen components | Not implemented | Freezing a pretrained component leaves its dropout layers in training mode. |
| B10, export parity workers and Triton restart | Not implemented | export_parity.py keeps its loader workers and its Triton restart after the last format as they are. |
| B10, export of the last checkpoint during a training | Implemented | The export reads the iteration from the checkpoint it loaded, not from the registry again after the export. |
| B10, speed benchmark TensorRT engine cache | Implemented | The FP32 and FP16 TensorRT sessions of the speed benchmark cache their engines in separate folders. |
| B10, speed benchmark NaN loss | Implemented | A NaN or infinite loss in a training step of the speed benchmark stops its training measurements with a clear message, the inference results kept. |
| B10, keypoint-less objects and zero-area boxes | Not implemented | clean_bounding_boxes keeps an object while its box or one of its keypoints stays in the image. |
| B10, classes of unlabelled COCO splits | Not implemented | count_manifest_classes keeps reading the annotations of every split. |
| B10, plasma borders and CLAHE padding guard | Not implemented | The plasma map keeps its border compensation and the CLAHE tiles keep their padding check. |
| B10, worker_init_fn | Not implemented | The loader workers keep their default seeding; each loader runs one worker. |
| B10, minor edge cases | Not implemented | Manifest reentrancy, negative record indices, the forked random state and duplicate sample identifiers stay as they are. |
| L1 | Implemented | With a weight decay above 0, biases, normalization layers and positional embeddings are not decayed; no shipped configuration uses one. |
| L2 | Not implemented | The biases before BatchNorm stay: they change no output, and removing them would break the loading of every checkpoint and pretrained model. |
| L3 | Implemented | Backbone.modules.residual_projections (RESP, off by default, ResNet v1 only) adds 1×1 projection shortcuts to the backbone blocks changing their channel count. |
| L4, crop over the letterbox bars | Implemented | The self-supervised random resized crop is drawn inside the image window given by the dataset (`image_windows`): 0 % black pixels in the views at 16:9 to 3:1, from 26 % to 53 %. |
| L7, InceptionConvolution | Implemented | BN-Inception: the reductions and the first of two 3×3 (replacing the 5×5) normalized like the block, a 1×1 pooling projection. |
| L4, crop after the CPU downsampling and stacked resamplings | Not implemented | Cropping before the resize and one resampling for the geometric types would rewrite the data pipeline, with no measured gain. |
| M1 | Not implemented | The test loaders keep their shuffling. |
| M2 | Not implemented | The Korn-Graubard interval keeps its fallback to the sample count when the groups share one recall. |
| M3, iterations per epoch and MLflow sample count | Not implemented | Both keep counting the unfiltered manifests. |
| M3, class names split source | Not implemented | The detection tasks keep reading their class names from the test split. |
| M3, EMA metrics and lagged BatchNorm statistics | Not implemented | Pointer to L6 removed; L6 itself is decided on its own. |
| L5 | Not implemented | Images stay shrunk with bilinear interpolation; area interpolation, alone or mixed in as an augmentation, was dropped (one-seed gain, needs a token and a matching serving resize). |
| L7, PyTorch default initialization | Implemented | Optimization.weight_initialization: "pytorch" (default) or "he" (He normal on every convolution and linear layer trained from scratch). |
| P2 | Not implemented | The augmentations and the self-supervised views keep their loop over the images of a batch. |
| P1 | Implemented | The training step queues its backward pass before reading its metrics, read in one transfer (track_iteration_metrics), the NaN loss check before the optimizer step; one TensorBoard point per step kept. |
| P5 | Implemented | The manifests shared by read_manifests_once are freed with their heap memory right after the launch summary, their last reader, before the checkpoint and the diagnosis modes. |

## Classification

If you are looking for a finding that left [classification.md](classification.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| B1 | Implemented | Multi-label balanced weights go on the positive targets only: images without the class / images with it. |
| B5, stale class weights on resume | Implemented | The class weights are set again from the training split when a checkpoint is loaded. |
| B2, top-k | Implemented | The top-k accuracy ranks the classes on the logits, not on probabilities tied at 0. |
| B2, probabilities saturated at 1 | Not implemented | Left to the logit temperature, which spreads them before the thresholds are chosen. |
| L1 | Not implemented | Head width, flatten and dropout are chosen per training run. |
| L2 | Not implemented | The augmentation stack is chosen per training run. |
| B4 | Implemented | With the decorrelation on, the last incomplete training batch is dropped and batches of 1 image are refused. |
| B5, shuffled test split | Implemented | The test split keeps the order of its manifest. |
| B5, absent class and label smoothing | Implemented | The class weight multiplies the whole smoothed loss of a sample, so smoothing no longer pulls towards heavy classes. |
| B5, infinite temperature | Implemented | The inference classifier refuses an infinite or NaN logit temperature. |
| B5, duplicate class names | Implemented | Two classes of one name stop the launch. |
| B5, helper tensors on the wrong device | Implemented | The threshold and curve helpers follow the device of the scores. |
| L3 | Not implemented | Squeeze and excitation stays on; it is turned off per training run when wanted. |

## Semantic Segmentation

If you are looking for a finding that left [semantic_segmentation.md](semantic_segmentation.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| B1 | Implemented | The class weight multiplies the whole smoothed loss of a pixel, normalised by the true class weights; the focal factor of every class multiplies its own term. |

## Sequence Labelling

If you are looking for a finding that left [sequence_labelling.md](sequence_labelling.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| B1, label smoothing with class weights | Implemented | The class weight multiplies the whole smoothed loss of a frame, so smoothing no longer pulls towards heavily weighted classes. |

## Frame Selection

If you are looking for a finding that left [frame_selection.md](frame_selection.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| L1, selection loss on raw logits | Implemented | The selection loss takes the log-odds against the unselected class, the gain of the Hungarian decoding, unchanged by a per-frame offset. |
| B2 | Implemented | Loading a checkpoint whose unselected class differs from 'Selection.unselected_category' stops with both classes named; no run name token. |
| B4 | Implemented | The greedy decoding completes the short classes by decreasing probability over every free frame and short class, whatever the class order. |

## Object Detection

In case you look for a finding that left [object_detection.md](object_detection.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| B1 | Implemented | An image whose proposals are all left out by "per_level" keeps no valid proposal instead of reading slot -1. |
| B4, zero-area detections | Implemented | A box clipped by the image window to no width or height never becomes a detection, in the eager and export paths. |
| P1, regrouping by image in training | Implemented | `_rearrange_predictions_by_batch` runs in the evaluation without ground truth only; the other syncs of P1 stay. |
| P2 | Implemented | The heads decode no box in training, and the validation pass skips the final detections; same losses. |
| P4 | Implemented | `torch.topk` on the random keys of every kind replaces the full sort, same draw: 31 to 12.7 ms and 0.28 to 0.07 GiB for 16 x 330 240 anchors (shared GPU). |
| L5 | Implemented | `Detector.box_loss: "l1"` (smooth L1 of beta 0, `DL1` token) is opt-in, every configuration keeping `smooth_l1`; the audit paired it with a `detection_regression_loss` weight of 0.25. |

## Instance Segmentation

Should you look for a finding that left [instance_segmentation.md](instance_segmentation.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| B4, zero-area letterbox boxes | Implemented | Fixed with B4 of the object detection: no zero-area detection reaches the mask heads. |
| P5 | Implemented | The validation pass skips the final detections and their masks, which it never reads; same losses. |

## Keypoint Detection

If you are looking for a finding that left [keypoint_detection.md](keypoint_detection.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| P1 | Implemented | On the GPU the heatmap loss runs compiled (compile_for_gpu): 14 times less memory and time, same loss and gradients. |
| P2 | Implemented | The forward pass with the ground truth computes no sigmoid heatmaps; the inference alone makes them. |
| B7 | Not implemented | The official HigherHRNet feeds its higher-resolution branch the raw heatmaps and attached tags, as here; the detached heatmaps (one 2,000-step run) would break every keypoint checkpoint. |

## Self-Supervised

If you are looking for a finding that left [self_supervised.md](self_supervised.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| P2 | Implemented | The evaluation encodes its images and sample views with represent(): the projection head no longer runs. |
| B3, projection head in the TorchScript exports | Implemented | InferenceEncoder holds the backbone and the pooling only: 51.3 MB to 0.88 MB on Barlow Twins counted shapes, same outputs. |
