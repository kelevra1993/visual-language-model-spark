# General Pipeline, Model, Training, Evaluation, And Deployment Audit

If you want to understand issues that affect every task built on the repository's one backbone design, shared data pipeline, training loop, evaluation framework, and export path, start here. This audit is strictly read-only on the codebase (`2026-11-29` static pass; `2026-12-03` empirical GPU probes on idle NVIDIA GB10, PyTorch 2.14.0+cu130, CUDA 13.0, 20 CPUs, 121 GiB unified memory). Every static finding is verified line by line against the code, and key runtime, VRAM, and convergence hypotheses were measured or tested directly on GB10 without modifying any repository source files.

## Table Of Content
- [Task Audit Files](#task-audit-files)
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)
- [Verified Non-Issues](#verified-non-issues)

---

## Task Audit Files

To inspect findings specific to one vision task rather than shared infrastructure, open its separate audit report in this folder.

| Code | Task | Audit File |
|---|---|---|
| GEN | Shared pipeline, models, training, evaluation, deployment | [general.md](general.md) |
| CLS | Classification (multi-class and multi-label) | [classification.md](classification.md) |
| DET | Object detection | [object_detection.md](object_detection.md) |
| INS | Instance segmentation | [instance_segmentation.md](instance_segmentation.md) |
| KPT | Keypoint detection | [keypoint_detection.md](keypoint_detection.md) |
| SEG | Semantic segmentation | [semantic_segmentation.md](semantic_segmentation.md) |
| M2O | Sequence classification | [sequence_classification.md](sequence_classification.md) |
| M2M | Sequence labelling | [sequence_labelling.md](sequence_labelling.md) |
| CMP | Sequence comparison | [sequence_comparison.md](sequence_comparison.md) |
| SEL | Frame selection | [frame_selection.md](frame_selection.md) |
| SSL | Self-supervised learning | [self_supervised.md](self_supervised.md) |

---

## Priority Overview

Before reading the detailed breakdowns, use this summary table to triage the highest-impact shared findings across bugs, learning hindrances, metric distortions, and speed or memory optimizations.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| P1 | Performance | Critical | Confirmed (GB10) | `base_trainer.py:2986,2998-2999`, `metric_tracking.py:159,191` | Per-step `.item()` GPU-to-CPU sync stalls (`+8.55 ms` at `B=32`, `+10.11 ms` at `B=128`), plus duplicate `.item()` and per-step TensorBoard writes |
| P2 | Performance | Critical | Confirmed (GB10) | `augmentations.py:764-795,830-841` | Per-sample Python loop is `3.1×` slower for `augment_batch` (`77.48 ms`) and `7.1–8.1×` slower for `create_views` (`388.03 ms` at `B=256`) |
| P3 | Performance | Critical | Confirmed / Hypothesis | `augmentations.py:1012,1364,1453,1763,1836,1861` | Blocking GPU-to-CPU syncs (`shuffle_frames`, torchvision `equalize`, Kornia `adjust_hue`) and per-image H2D copies in hot augmentation loops |
| B1 | Bug | High | Confirmed | `device_image_operations.py:110-123` | `rotate_on_device` bilinear fill double-attenuates boundary pixels (`C^2 * I`) and corrupts non-zero fills |
| B2 | Bug | High | Confirmed | `preprocessing.py:82-86,184-196,222-237`, `coco_masks.py:112,370` | `preprocess_boxes` and `restore_boxes_to_original_image` use unrounded scale instead of actual `resized / original` axis scales |
| B3 | Bug | High | Confirmed | `base_trainer.py:2926-2991,961-965` | BatchNorm running stats are poisoned with NaN before `NonFiniteLossError` rejects the batch; NaN/Inf gradients are never checked before `optimizer.step()` |
| B4 | Bug | High | Confirmed | `base_trainer.py:2598-2707` | Transient `NonFiniteLossError` on a checkpoint or dump iteration silently skips checkpoint saving, summary, and test evaluation |
| B5 | Bug | High | Confirmed | `convolution_block.py:188-194,239-242,374-379`, `backbone.py:118-136` | `residual_nets_v2: True` executes double `BN -> ReLU` across every block boundary |
| B6 | Bug | High | Confirmed | `export_model.py:576-580`, `frame_selection_deployment.py:46-48,79-80` | Exporting a frame selector with `--use_averaged_weights` silently embeds trained-weight thresholds (`use_averaged_weights=False` hardcoded) |
| B7 | Bug | High | Confirmed | `tensorrt_check.py:66,95-162,271-290,361-383,490-500` | TensorRT precision fallback has no upper tolerance cap (can widen probability tolerance to `1.0`) and overflow scans only test random noise |
| B8 | Bug | High | Confirmed | `grouped_batch_sampler.py:66-72,101-129` | Groups smaller than `images_per_block` (or `batch_size`) have 0 % sampling probability forever when leftovers are smaller than one batch |
| B9 | Bug | High | Confirmed | `coco_dataset.py:449-451,475-480`, `augmentations.py:1143-1148` | Raw COCO integer keypoints miss `+0.5` pixel-center shift; boundary keypoints at `0.0` are silently dropped on flip or 90-degree rotation |
| L1 | Learning | High | Confirmed | `base_trainer.py:785-844` | Global `weight_decay` is applied to BatchNorm, LayerNorm, biases, and embeddings |
| L2 | Learning | High | Confirmed | `backbone.py:128`, `fully_connected_block.py:94-101`, heads | Redundant `bias=True` directly before BatchNorm across backbone, neck, and heads (except HRNet) |
| L3 | Learning | High | Confirmed | `convolution_block.py:165,342-368`, `backbone.py:122` | No 1×1 projection shortcuts: 2-layer channel-changing blocks have zero shortcuts; even-length blocks leave first and last layers un-shortcutted |
| L4 | Learning | High | Confirmed (GB10) | `augmentations.py:1196-1248`, `classification_dataset.py:149` | `random_crop` crops over `keep_ratio` black bars (`25.82–52.66 %` mean black pixels in SSL views at `16:9`–`3:1`) and crops after CPU downsampling |
| L5 | Learning | High | Confirmed | `preprocessing.py:117-159`, `input_contract.py:62,464` | `preprocess_image` downsamples with `cv2.INTER_LINEAR` (no antialiasing) across all non-tiled tasks |
| M1 | Metric / Eval | High | Confirmed | `loaders.py:51,157,359,423,508`, datasets | Test DataLoaders default to `shuffle=True`, causing non-deterministic `Errors/` dumps, permuted `predictions.csv`, and sequence padding blow-up |
| M2 | Metric / Eval | Medium-High | Confirmed | `recall_intervals.py:203-227` | Korn-Graubard bootstrap CI degenerates to pixel-level effective sample size when a few groups share identical recall in `(0, 1)`; `np.nanvar` uses `ddof=0` |
| L6 | Learning / Metric | Medium-High | Confirmed / Hypothesis | `weight_averaging.py:22,138-149` | EMA double-smooths BatchNorm running stats with a 5 000-step lag instead of matching averaged weights |
| P4 | Performance | High | Confirmed (GB10) | `main.py`, `base_trainer.py:365-395,836-843` | `torch.compile(default)` on NCHW cuts step time `-16.7 %` and peak VRAM `-24.9 %` on GB10; eager `channels_last` cuts `-12.0 %`; TF32+benchmark cuts FP32 `-12.7 %` |
| P5 | Performance / Memory | High | Confirmed | `main.py:60-68`, `manifest_cache.py:54-70`, `base_trainer.py:408-444` | `read_manifests_once()` holds 11–15 GiB of parsed manifests through model init and inside `benchmark_speed()` / `view_input_images()` |
| P6 | Performance | High | Confirmed | `grouped_batch_sampler.py:170-198`, `serialized_records.py:70,120` | `build_grouped_batch_sampler` scans and unpickles `SerializedRecords` up to 6 times; `SerializedRecords` copies 2× RAM on init and per fetch |
| P7 | Performance | High | Confirmed | `augmentations.py:764-795`, `sequence_dataset.py:56-65,128-142` | GPU augmentation runs on discarded sequence padding frames; `collate_padded_sequences` performs 3–4 full-batch CPU copies |
| P8 | Performance | High | Confirmed | `coco_dataset.py:394-405,608-611`, `preprocessing.py:195-196` | Single CPU loader worker pays redundant `np.array` copy, CPU HWC-to-CHW transpose, Python-loop box transforms, and double RLE decode |
| P9 | Performance | Medium-High | Confirmed | `base_trainer.py:3016-3024,3118-3142` | EMA test evaluation decodes and iterates `test_dataloader` twice instead of single-pass dual inference; uses `torch.no_grad()` instead of `torch.inference_mode()` |

---

## Bugs

In order to prevent silent numerical corruption, dropped samples, or broken exports across all tasks, fix these verified bugs first.

### B1. `rotate_on_device` bilinear fill double-attenuates border pixels and corrupts non-zero fills
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/device_image_operations.py:110-123` (called by `vision_training/data/augmentations.py:1535`)
- **Mechanism:** `F.grid_sample(..., mode="bilinear", padding_mode="zeros", align_corners=False)` already returns $S = \sum_{k \in \text{in}} w_k I_k$ (outside pixels contribute $0$) alongside $C = \sum_{k \in \text{in}} w_k$. Line 122 computes `sampled_images.sub_(fill).mul_(coverage).add_(fill)`, which evaluates $C \cdot S + (1 - C) \cdot \text{fill} = C^2 \cdot \bar{I}_{\text{in}} + (1 - C) \cdot \text{fill}$ instead of $S + (1 - C) \cdot \text{fill}$.
  - For `fill = 0.0` (used by `random_rotation` on all images), boundary pixels are multiplied by `coverage` twice (at $C = 0.5$, a `255` pixel becomes `63.75` instead of `127.5`).
  - For `fill != 0.0`, rotating a constant image equal to `fill` creates a dark seam along every border (`191.25` instead of `255.0` at $C = 0.5$).
- **Fix:** Replace line 122 with `sampled_images.add_(other=1.0 - coverage, alpha=fill)`, and skip allocating or concatenating `coverage` completely when `fill == 0` (which is exact for both `bilinear` and `nearest` under `padding_mode="zeros"`).

### B2. Unrounded scale mismatch between `preprocess_image` and `preprocess_boxes` / `restore_boxes_to_original_image`
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/preprocessing.py:82-86,144-156,184-196,222-237`; `vision_training/data/detection/coco_masks.py:112-114,370-371`
- **Mechanism:** `compute_letterbox_region` rounds the resized image dimensions to integers (`resized_w = max(1, int(round(W * scale)))`, `resized_h = max(1, int(round(H * scale)))`), and `cv2.resize` scales pixels by `resized_w / W` and `resized_h / H`. However, `preprocess_boxes` and `restore_boxes_to_original_image` use the unrounded single `scale = image_size / max(H, W)`.
  - On COCO `640×427` images at `512` pixels, `427 * 0.8 = 341.6` rounds to `342`, creating a `0.4` network-pixel mismatch between boxes/polygons/keypoints and the image/RLE masks (up to `0.5` pixels on odd-ratio photos).
  - In `coco_masks.py`, polygons use `preprocess_boxes` (unrounded) while RLE masks use `preprocess_image` (rounded), shifting the two mask formats relative to each other.
  - On extreme aspect ratios (such as `1×2000` at `512` pixels), `resized_h = 1` (true scale `1.0`) while `preprocess_boxes` uses `0.256`, shrinking full-height boxes by `74.40 %`.
- **Fix:** Compute per-axis `scale_x = resized_width / image_width` and `scale_y = resized_height / image_height` from `compute_letterbox_region` in both `preprocess_boxes` and `restore_boxes_to_original_image`.

### B3. BatchNorm running stats are poisoned before `NonFiniteLossError` rejects a batch, and NaN/Inf gradients are never checked
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/base_trainer.py:961-965,2926-2936,2974-2991`; `vision_training/trainers/checkpointing.py:249-256`
- **Mechanism:**
  1. `run_training_step` puts BatchNorm layers in `train()` mode (`line 2926`) and runs `forward_pass` (`line 2975`), which mutates `running_mean` and `running_var` in place before `torch.isfinite(total_loss).item()` (`line 2986`) rejects the batch. A single corrupted batch poisons BN running statistics with `NaN` permanently: training keeps running on batch statistics while every validation pass returns `NaN`, and the next `save_checkpoint` aborts the run.
  2. If `total_loss` is finite but `backward()` produces `NaN` or `Inf` gradients (for example `d/dx sqrt(0)`), `step_optimizer` runs `optimizer.step()` and `exponential_moving_average.update()` without checking gradient finiteness, corrupting model weights, optimizer moments, and EMA weights in one step.
- **Fix:** Snapshot BN running buffers before forward (or restore them inside `except NonFiniteLossError`), and check gradient finiteness via `torch._foreach_norm` before `optimizer.step()`.

### B4. Transient errors on scheduled iterations silently skip checkpoint saves, summaries, and test evaluations
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/base_trainer.py:2598-2707`; `vision_training/trainers/metric_tracking.py:474`
- **Mechanism:** Inside the main `for training_iteration in range(...)` loop, `except Exception:` (`line 2684`) executes `continue` (`lines 2700, 2707`). If `NonFiniteLossError` or a transient error occurs on a `weight_saving_iterations` or `information_dump` step, the checkpoint save, console summary, MLflow logging, and test evaluation are permanently skipped while `training_iteration` still advances. Similarly, a `NonFiniteLossError` during the validation batch (`line 2635`) skips both the summary and `run_test_evaluation` even though `save_model` already ran.
- **Fix:** Isolate the training step and validation step in separate `try/except` blocks from scheduled save/summary/evaluation triggers, or trigger scheduled actions against `last_saved_iteration` / `last_evaluated_iteration` thresholds on the next healthy step.

### B5. Pre-activation residual networks (`residual_nets_v2: True`) run double `BN -> ReLU` at every block boundary
- **Severity:** High · **Status:** Confirmed by static code proof and GB10 step timing (`+6.4 %` step overhead on a 4-block ResNet)
- **Location:** `vision_training/models/components/convolution_block.py:188-194,239-242,374-379`; `vision_training/models/backbones/backbone.py:118-136`
- **Mechanism:** Block 1 always ends with post-activation `BN -> ReLU -> MaxPool`, and every subsequent pre-activation block $b \ge 2$ appends `output_normalization (BN) -> output_activation (ReLU) -> MaxPool`. Yet `ConvolutionBlock.__init__` also prepends `BN -> ReLU` before `layer_index == 0` of every pre-activation block. Every stage boundary therefore runs `BN -> ReLU -> MaxPool -> BN -> ReLU -> Conv`. The second `BN` re-centers strictly non-negative features around zero and the second `ReLU` zeroes half of the channels a second time.
- **Fix:** Omit `BN -> ReLU` before `layer_index == 0` when `pre_activation=True` (since every preceding block already finishes with `BN -> ReLU -> MaxPool`), or apply `output_normalization`/`output_activation` only on feature taps and the final block. Note that this changes `state_dict` keys for existing `RES2` checkpoints.

### B6. Exporting a frame selector with `--use_averaged_weights` silently embeds trained-weight thresholds
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/deployment/export_model.py:576-580`; `vision_training/deployment/frame_selection_deployment.py:46-48,79-80`
- **Mechanism:** `export_experiment` passes `use_averaged_weights` to threshold lookup for classification, detection, and instance segmentation, but omits it when calling `build_decoding_settings`. Inside `build_decoding_settings`, `find_evaluation_file(..., use_averaged_weights=False, ...)` is hardcoded to `False`, so an exported EMA frame selector is served with the non-EMA weights' `class_thresholds.json` (or fails to find thresholds when only EMA was evaluated).
- **Fix:** Add `use_averaged_weights: bool` to `build_decoding_settings`, forward it from `export_model.py:577-580`, and pass it to `find_evaluation_file`.

### B7. TensorRT precision fallback has no upper tolerance ceiling, and FP16 overflow checks test only random noise
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/deployment/tensorrt_check.py:55,66,95-162,271-290,361-383,490-500`; `vision_training/deployment/export_model.py:583-586`
- **Mechanism:**
  1. `derive_precision_tolerances` multiplies base tolerances by `4 * precision_scale` (up to `PRECISION_SEARCH_RANGE = 1e4`) with no hard upper bound. If eager FP16 drifts by `0.25` on a `1e-4` probability tolerance, the derived tolerance becomes `1.0` (accepting any output in `[0, 1]`) and `minimum_equal_share` can drop to `0.0`.
  2. `find_half_precision_overflows` and `check_tensorrt_engine` only feed uniform random `[0, 255]` noise (`export_model.py:585`), which produces very different activation magnitudes and detection counts than real images.
  3. `list_floating_node_outputs` (`tensorrt_check.py:95`) only inspects top-level `model_proto.graph.node` and misses floating outputs inside nested ONNX `If`/`Loop` subgraphs.
- **Fix:** Add explicit hard ceilings to `derive_precision_tolerances` (for example max probability difference `0.02`, max box difference `2.0` pixels, minimum equal share `0.95`), recurse into ONNX subgraphs in `list_floating_node_outputs`, and optionally probe real validation images during overflow scans.

### B8. `GroupedBatchSampler` permanently starves small groups when leftovers fit in less than one batch
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/grouped_batch_sampler.py:66-72,101-129`
- **Mechanism:** Every group smaller than `images_per_block` (or every `batch_key` group with fewer than `blocks_per_batch` blocks) is placed into `leftover_indices`. When `len(leftover_indices) < batch_size`, `number_leftover_batches == 0`, so every sample in every small group is dropped on **100.00 %** of epochs and never seen once during training. Even when `number_leftover_batches >= 1`, small groups always absorb the remainder drop rate `len(leftover_indices) % batch_size / len(leftover_indices)` (up to `49.90 %`) while large aligned groups have `0.00 %` drop rate.
- **Fix:** Carry over or rotate dropped leftover indices across epochs, or pack leftover samples into mixed batches padded from full groups so every sample keeps uniform marginal inclusion probability.

### B9. COCO 2017 integer keypoints lack `+0.5` pixel-center offset, and `0.0` boundary keypoints drop on flip or 90-degree rotation
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/detection/coco_dataset.py:449-451,475-480`; `vision_training/data/augmentations.py:1143-1148,1482-1483,1505-1506,1586-1588`
- **Mechanism:**
  1. `heatmap_targets.py` and `cv2.resize` assume continuous pixel-edge coordinates (first pixel center at `0.5`), whereas raw COCO 2017 `person_keypoints_*.json` stores 0-indexed integer pixel centers `[0..W-1, 0..H-1]`. Passing them directly to `preprocess_boxes` shifts every COCO keypoint up-left by `0.5 * scale` pixels.
  2. `clean_bounding_boxes` checks `0.0 <= x < image_width` and `0.0 <= y < image_height`. Under `random_left_right_flip`, a valid keypoint at `x = 0.0` maps to `x' = image_width`, failing `< image_width` and silently resetting to unlabelled `(0, 0, 0)`. The same happens for `y = 0.0` on vertical flip and `0.0` edges on 90-degree rotation.
- **Fix:** Support optional `+0.5` pixel-center conversion for integer-indexed keypoint manifests (or clamp flipped boundary coordinates inside `[0, W - eps]` / use `<= image_width` before clamping).

### B10. Medium and low-severity shared bugs
- **Location & Details:**
  1. **Unvalidated EMA and optimizer state on save (`checkpointing.py:249-270`, Medium, Confirmed):** `find_non_finite_tensors` only checks `model.state_dict()`, allowing NaN/Inf in EMA weights or Adam moments (`exp_avg`/`exp_avg_sq`) to be written as healthy checkpoints.
  2. **Frozen pretrained components leave `Dropout` in `train()` mode (`base_trainer.py:845-855`, `model_transfer.py:1756-1769`, Medium, Confirmed):** `freeze_batch_normalization_statistics` puts BatchNorm in `eval()` mode, but leaves `nn.Dropout` / `nn.Dropout2d` in frozen heads or temporal modules in `train()` mode, injecting random dropout noise during training.
  3. **`clean_bounding_boxes` keeps keypoint-less objects and zero-area boxes (`augmentations.py:1129-1151`, Medium, Confirmed):** `kept_mask |= labelled.any(dim=1)` keeps objects whose keypoints all moved outside when the box survived, and keeps zero-area boxes when a keypoint outside the box survived.
  4. **`count_manifest_classes` crashes on unlabelled COCO splits and miscounts `category_id == 0` in binary mode (`data_record.py:138-139,178-183`, Medium, Confirmed):** Accesses `labels["annotations"]` unconditionally (failing on unlabelled test splits supported by `CocoDetectionDataset`), and maps `category_id == 0` to foreground in binary mode.
  5. **Plasma border over-scaling and CLAHE reflect-padding guard (`augmentations.py:584-598`, `device_image_operations.py:151-155`, Medium, Confirmed):** `refine_plasma_map` multiplies `border_compensation` (`4/3`, meant for zero padding) onto Kornia's `reflect`-padded `filter2d`, over-brightening borders at every step. `compute_clahe_tiles` checks `padding_height > image_height` instead of `>=`, crashing `F.pad(..., mode="reflect")` when `padding == size`.
  6. **`export_parity.py` leaks persistent DataLoader workers and needlessly restarts Triton on last-format failure (`export_parity.py:918-921,969-980,1005`, Medium, Confirmed):** Deletes `trainer` without calling `trainer.shutdown_loader_workers()` in a `finally` block, and restarts Triton after the final format fails only to immediately stop it and wipe `triton_server.log`.
  7. **`export_model.py` race condition when `iteration=None` (`export_model.py:518,709-710`, Medium, Confirmed):** Re-queries `get_last_checkpoint_iteration` after export instead of parsing the iteration from the resolved `checkpoint_path`, risking mismatch against a concurrently advancing training run.
  8. **`speed_benchmark.py` shared TensorRT cache directory & uncaught `NonFiniteLossError` (`base_trainer.py:1879-1910,1980-2007`, `speed_benchmark.py:603-638`, Medium, Confirmed / Hypothesis):** Shares one `trt_engine_cache_path` without precision prefix between FP32 and FP16 probes (Hypothesis: FP16 may load FP32's cached engine), and training probes mutate live weights on one repeated batch without catching `NonFiniteLossError`.
  9. **Missing `worker_init_fn` (`loaders.py:83-100`, Medium, Hypothesis):** Workers calling Python `random` (such as `SegmentationDataset.cut_tile`) are not explicitly seeded from `torch.initial_seed()`, risking correlated draws if `num_workers > 1` is ever used.
  10. **Minor edge cases (`manifest_cache.py:54-70`, `serialized_records.py:24,115-116`, `tensor_utilities.py:32-58`, `classification_dataset.py:80-119`, Low-Medium, Confirmed):** `read_manifests_once` is non-reentrant; `SerializedRecords.__getitem__` rejects negative indices; `fork_random_state` skips NumPy RNG and omits `device_type` (breaking MPS); `ClassificationDataset` and `SegmentationDataset` do not reject duplicate sample IDs (causing silent drops in `evaluate_test_split`).

---

## Learning Hindrances

Whenever convergence is slower than expected or validation metrics plateau early across tasks, inspect these shared architectural, optimization, and preprocessing bottlenecks.

### L1. Global `weight_decay` is applied to normalization layers, biases, and embeddings
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/base_trainer.py:785-844`
- **Mechanism:** `build_optimizer` groups parameters only by pretrained LR multiplier and applies one `weight_decay` to every parameter in the group. Under `AdamW` or `SGD` with `weight_decay > 0`, BatchNorm/LayerNorm $\gamma$ and $\beta$, all convolution/linear biases, and embeddings decay toward zero, destabilizing feature scale and prior calibration.
- **Fix:** Split each LR group into decayed (`parameter.ndim >= 2` and not norm/embedding) and non-decayed (`weight_decay=0.0`) sub-groups.

### L2. Redundant `bias=True` directly before BatchNorm across backbone, neck, and heads
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `backbone.py:128`, `fully_connected_block.py:94-101`, `feature_neck.py:44`, `detection_head.py:76`, `mask_head.py:72,159`, `segmentation_decoder.py:99` (contrast with `hrnet.py:27-40`, which already disables bias before normalization)
- **Mechanism:** BatchNorm subtracts the channel mean, mathematically cancelling any preceding additive bias. Those biases receive only floating-point cancellation noise (plus weight decay), waste optimizer and EMA updates, and can block Conv+BN kernel fusion.
- **Fix:** Set `bias = (normalization not in ("batch", "sequence"))` on post-activation Conv/Linear layers followed by normalization.

### L3. No 1×1 projection shortcuts in `ConvolutionBlock`
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/models/components/convolution_block.py:165,342-368`; `vision_training/models/backbones/backbone.py:122`
- **Mechanism:** Because `residual_parity = 1` whenever `input_channels != output_channels`, a 2-layer channel-changing block (such as blocks 2, 4, and 6 of `semantic_segmentation/configuration_example.yaml`) has **zero** residual shortcuts even with `residual_nets: True`. Every even-length channel-changing block (`[4, C]`, `[6, C]`, `[16, C]`, `[20, C]`) leaves both its first layer and its last layer outside any shortcut, forcing gradients across every stage transition through two consecutive un-shortcutted convolutions plus `MaxPool2d`.
- **Fix:** Add an optional 1×1 projection shortcut on `layer_index == 0` when `input_channels != output_channels` so every pair `(0, 1), (2, 3), ...` carries a residual path.

### L4. `random_crop` crops blindly across `keep_ratio` black letterbox bars and runs after CPU downsampling
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`25.82 %` / `32.19 %` / `52.66 %` mean black pixels in SSL views at `16:9` / `2:1` / `3:1`; `61.91 %` of `3:1` views `>50 %` black)
- **Location:** `vision_training/data/augmentations.py:52-54,1196-1248,1308-1379`; `vision_training/data/classification/classification_dataset.py:149`
- **Mechanism:**
  1. On a letterboxed non-square image (`keep_ratio: True`), `draw_area_crop` (`crop_area_range=(0.2, 1.0)`) samples crops over the entire padded square without knowing `image_window`. Measured on GB10 (`DataAugmenter.create_views` with `random_crop` alone, `512` views per ratio): views contain **`25.82 %`** (`16:9`), **`32.19 %`** (`2:1`), and **`52.66 %`** (`3:1`) black-bar pixels on average, with **`61.91 %`** of `3:1` views `>50 %` black (`0.20 %` `>95 %` black; `16:9`/`2:1` do not reach `100 %` black because SSL crop side `>= 0.45 * S` exceeds one bar), leaking aspect ratio across both positive SSL views.
  2. Images are downsampled on CPU to `image_size` before GPU cropping zooms back in, discarding high-frequency detail from the source file and stacking up to 4–6 sequential bilinear resamplings when multiple geometric augmentations fire together.
- **Fix:** Constrain `draw_area_crop` to the active `image_window` (or crop before resizing when `keep_ratio` is enabled), and compose affine geometric transforms (`rotation`, `translation`, `scale`, `perspective`) into a single `grid_sample` resampling pass.

### L5. `preprocess_image` downsamples with `cv2.INTER_LINEAR` (no antialiasing) across all non-tiled tasks
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/preprocessing.py:117-159`; `vision_training/deployment/input_contract.py:62,464`
- **Mechanism:** Shrinking high-resolution photos to `256` or `512` pixels with `cv2.INTER_LINEAR` samples only a 2×2 source neighborhood per output pixel, causing Moiré aliasing and erasing thin edges and Extra-Small objects (`SegmentationDataset.cut_tile` already uses `cv2.INTER_AREA` when shrinking).
- **Fix:** Use `cv2.INTER_AREA` when downsampling (gated by a configuration option and reflected in `input_contract.py` so existing deployed models stay compatible).

### L6. EMA double-smooths BatchNorm running statistics with a 5 000-step lag
- **Severity:** Medium-High · **Status:** Confirmed mechanism / Hypothesis on metric gain
- **Location:** `vision_training/trainers/weight_averaging.py:22,138-149`
- **Mechanism:** `ExponentialMovingAverage.update` applies `decay = 0.9998` to `running_mean` and `running_var`, which are already exponential moving averages of past training batches. This creates a ~5 000-step statistical lag and a variance mismatch between noisy iterates $\theta_t$ and smoothed weights $\bar{\theta}$.
- **Fix:** Copy current BN buffers directly (or average with a much shorter decay) and optionally run a short `update_bn` pass over 50–200 training batches before final evaluation or export.

### L7. Additional medium-severity learning hindrances
- **Default `kaiming_uniform(a=sqrt(5))` init & missing `zero_init_residual` (`convolution_block.py:198-205`, `inception.py`, `detection_head.py:90`, Medium-High, Confirmed / Hypothesis):** PyTorch's default conv/linear init gives 6× smaller variance than He init for ReLU (hurting unnormalized paths like `DetectionHead` FC layers and internal `InceptionConvolution` branches), and 61-layer residual backbones start with closing BN $\gamma = 1.0$ instead of `0.0` (while `warmup_iterations` defaults to `0`).
- **Squeeze-and-Excitation after every conv layer with pre-ReLU zero-mean squeeze (`convolution_block.py:228-230,350-359`, `squeeze_and_excitation.py:21,38-41,54-61`, Medium-High, Confirmed / Hypothesis):** Placing SE (`reduction_ratio=2`, `bias=False`) on all 61 layers adds ~3.7M parameters and 122 tiny GEMMs; on residual closing layers it runs after BN and before ReLU on zero-mean inputs with `bias=False`, halving initial residual branch amplitude (`sigmoid ≈ 0.5`).
- **Missing symmetric left-right keypoint flip swap (`augmentations.py:854-856,1464-1485`, High for KPT, Confirmed):** Forces horizontal flip off for pose estimation because symmetric channels are never swapped.
- **`InceptionConvolution` lacks internal normalization and uses a 3×3 pooling projection (`inception.py:53-67,80-88`, Medium, Confirmed):** 2-layer unnormalized ReLU branches concatenate with 1-layer linear branches (severe initial scale mismatch), and the pooling projection uses 3×3 instead of 1×1 conv (9× extra FLOPs/params).
- **Custom losses run inside `bfloat16` autocast (`base_trainer.py:2974-2975`, Medium, Confirmed):** `forward_pass` wraps both network execution and task losses in `bfloat16` (7-bit mantissa), risking rounding noise in custom losses (IoU/CIoU, Dice, Focal, Barlow Twins, SimCLR, AE tag losses) unless explicitly upcast to FP32.
- **Photometric augmentations include black letterbox padding (`augmentations.py:1732-1743,2045-2048`, `device_image_operations.py:180-206`, Medium, Confirmed):** Contrast mean and CLAHE tile CDFs include black `0.0` padding bars, distorting real-pixel contrast and brightening padding bars that remain exact `0` at test/deployment time.
- **Checkpoint resume omits RNG and DataLoader epoch state (`checkpointing.py:266-270`, Medium, Confirmed):** Frequently resumed runs restart shuffling from the beginning of the dataset.

---

## Metric And Evaluation Hindrances

If evaluation reports vary between runs or confidence intervals look suspiciously narrow, check these shared evaluation mechanisms.

### M1. Test DataLoaders default to `shuffle=True` and all datasets pre-shuffle in `__init__`
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/loaders.py:51,157,359-360,423,508-509`; `coco_dataset.py:262-263`, `classification_dataset.py:113-114`, `segmentation_dataset.py:117-118`, `sequence_dataset.py:342-343`, `sequence_pair_dataset.py:116-117`
- **Mechanism:** None of the task loader builders pass `shuffle=False` for the test split.
  1. `Errors/` dumps (`maximum_per_class_pair: 20`) capture a different random subset at every checkpoint, and `predictions.csv` rows are randomly permuted across runs.
  2. Shuffling variable-length test sequences mixes 5-frame and 50-frame sequences in the same batch, multiplying padding compute and memory fragmentation during test evaluation.
- **Fix:** Pass `shuffle=False` to every test dataset and test DataLoader (and optionally sort test sequences by length for minimal padding). Keep `shuffle=True` for validation, which scores a single batch per validation step.

### M2. Korn-Graubard bootstrap recall interval degenerates to pixel-level effective sample size on identical groups
- **Severity:** Medium-High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/evaluation/recall_intervals.py:203-227`
- **Mechanism:** When $G > 1$ groups (for example 2 segmentation images with 10 000 pixels each) share identical recall in `(0, 1)`, `has_variance` is `False`, setting `independent_sizes = present_samples` (`20 000` pixels instead of `2` images) and yielding an effective sample size of ~`476` — a falsely tight ±4.50 percentage-point interval from only 2 images. Additionally, `np.nanvar` uses `ddof=0` instead of `ddof=1`.
- **Fix:** Fall back to `present_groups` (clusters) rather than `present_samples` when variance is zero, add a cluster-level floor for small $G$, and use `ddof=1` when at least 2 valid resamples exist.

### M3. Minor shared reporting inconsistencies
- **`iterations_per_epoch` and MLflow `number_training_samples` count unfiltered manifests (`split_description.py:31-88`, `base_trainer.py:1332-1348,2752-2755`, Medium, Confirmed):** When `label_mapping.json` filters out unmapped categories, epoch length is over-reported even though `len(self.train_dataloader)` is already known.
- **Inconsistent `class_names` split source (`coco_split_trainer.py:30-32` vs other trainers, Medium, Confirmed):** Detection, instance segmentation, and keypoints read `class_names` only from `test/labels.json`, whereas classification, segmentation, and sequence trainers read from `train/labels.json`. A category missing from `test/labels.json` degrades `class_names` to raw integer strings and breaks name-based class-layer transfer.
- **EMA evaluation metrics depressed by lagged BN stats (Medium-High):** See [L6](#l6-ema-double-smooths-batchnorm-running-statistics-with-a-5-000-step-lag).

---

## Performance, Throughput, And Memory Optimizations

Should you need faster step times, shorter evaluations, or more headroom inside the Spark's 121 GiB unified memory, prioritize these shared pipeline and training-loop optimizations.

### P1. Per-iteration GPU-to-CPU sync stalls (`.item()`) and per-step TensorBoard writes
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`+8.55 ms/step` at `B=32`, `+10.11 ms/step` at `B=128`)
- **Location:** `vision_training/trainers/base_trainer.py:968,2986,2998-2999`; `vision_training/trainers/metric_tracking.py:159,191`
- **Mechanism:** `torch.isfinite(total_loss).item()` (`base_trainer.py:2986`) drains the CUDA stream between forward and backward on every step. Immediately after, `metric_tracker.accumulate` and `metric_tracker.log_to_tensorboard` call `.item()` twice on every tracked scalar and serialize TensorBoard protobufs to disk on every single iteration. On GB10 (`ImageClassifier`, `256×256` BF16), adding just two `.item()` syncs per step stalled training by **`+8.55 ms/step` (`+7.67 %`, `111.50 -> 120.05 ms`)** at `B=32` and **`+10.11 ms/step` (`+2.32 %`, `434.96 -> 445.07 ms`)** at `B=128` before TensorBoard write overhead.
- **Fix:** Accumulate scalar metrics on GPU and transfer/log to TensorBoard every $K$ iterations (for example every `information_dump` or every 20–50 steps); at minimum, read each `.item()` once and throttle TensorBoard writes.

### P2. Per-sample Python loop in `DataAugmenter.augment_batch` and `create_views`
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`3.1×` slower for `augment_batch`; `7.1–8.1×` slower / `388.03 ms` for `create_views` at `B=256`)
- **Location:** `vision_training/data/augmentations.py:764-795,826-841,1738-1743,1832-1840,1891,2092-2095`
- **Mechanism:** `create_views` loops over `2 * B` single images (`512` sequential passes at `B=256`), launching ~25 000–30 000 `B=1` GPU kernels per step plus two full-batch `torch.stack` copies. Measured on GB10 (`256×256`): `create_views` takes **`46.79 ms`** (`B=32`), **`185.26 ms`** (`B=128`), and **`388.03 ms`** (`B=256`) vs `6.39 / 26.13 / 48.06 ms` for a vectorized batched 2-view GPU baseline (**`7.1–8.1×` slower**); `augment_batch` (`p=1.0`) takes **`77.48 ms`** at `B=256` (**`3.1×` slower** than `25.04 ms` batched; `25.90 ms` even at `p=0.3`). Several photometric ops also copy images with `.flip(dims=(-3,))` just to swap BGR to RGB for linear weights, and `random_black_out` bit-packs CPU lists instead of running one `torch.rand` kernel on GPU.
- **Fix:** Update only active indices in place in `augment_batch`; batch photometric and batched-grid geometric transforms across active samples; use native BGR luminance/YUV weights directly; generate `random_black_out` masks directly on GPU.

### P3. Blocking GPU-to-CPU syncs and per-image H2D copies inside hot augmentation loops
- **Severity:** Critical · **Status:** Confirmed (`shuffle_frames`, `random_zoom_out`, `random_translation`) / Hypothesis (torchvision `equalize`, Kornia `adjust_hue`, `tv_tensors.BoundingBoxes`)
- **Location:** `vision_training/data/augmentations.py:1012,1316-1318,1364-1366,1453-1454,1541-1543,1763,1836,1861`
- **Mechanism:**
  - `shuffle_frames` (`line 1012`) calls `int(sequence_mask[...].sum())` inside a per-sequence loop, causing up to `2 * B` blocking CUDA syncs per batch.
  - `random_zoom_out` (`1364-1366`) and `random_translation` (`1453-1454`) construct new GPU tensors from Python lists on every image with boxes/keypoints.
  - `vision_functional.equalize` (`1836, 1861`, active by default at `p=0.25`) and `kornia.enhance.adjust_hue` (`1763`, `p=0.8` in SSL) are strong candidates for per-image internal GPU-to-CPU syncs (test with `torch.cuda.set_sync_debug_mode("warn")` once the GPU is idle).
- **Fix:** Vectorize `shuffle_frames` on GPU with `masked_fill` + `argsort`; replace box/keypoint `torch.tensor([...])` copies with scalar slice math; replace `equalize` with a sync-free GPU `scatter_add_` LUT.

### P4. Missing GPU compiler, kernel, and memory-format optimizations (`cudnn.benchmark`, TF32, `fused=True`, `channels_last`, `torch.compile`)
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`-16.7 %` step time and `-24.9 %` peak VRAM with `torch.compile` on NCHW; `-12.0 %` eager with `channels_last`)
- **Location:** `vision_training/main.py:45-70`, `vision_training/trainers/base_trainer.py:365-395,836-843`, `vision_training/models/components/convolution_block.py:57-61`
- **Mechanism:** Measured on GB10 (`ImageClassifier`, `B=64, 256×256`, baseline BF16 `219.67 ms/step` / `3.628 GiB` peak VRAM; FP32 no-TF32 `457.44 ms` / `6.396 GiB`):
  1. `cudnn.benchmark = True` + TF32 cut FP32 step time by **`-12.7 %`** (`457.44 -> 399.47 ms`), with modest `-0.6 %` impact in BF16 (`218.29 ms`).
  2. `AdamW(fused=True)` trimmed BF16 step time to `216.48 ms` (`-1.5 %` cumulative).
  3. `torch.channels_last` (eager BF16) cut step time to **`193.30 ms` (`-12.0 %`, `1.14×` faster)** at identical `3.628 GiB` VRAM.
  4. **`torch.compile(mode="default")` on NCHW (BF16)** delivered the best result: **`182.91 ms` (`-16.7 %`, `1.20×` faster)** AND cut peak VRAM to **`2.725 GiB` (`-24.9 %` VRAM)**. Notably, `torch.compile` on NCHW (`182.91 ms`) outperformed `torch.compile` on `channels_last` (`189.91 ms`) on GB10.
- **Fix:** Enable `fused=True` on CUDA optimizers, enable `cudnn.benchmark = True` + TF32 on fixed-shape tasks, use `torch.compile(mode="default")` on NCHW for fixed-shape models/backbones, and use `channels_last` for uncompiled eager modules.

### P5. `read_manifests_once()` retains 11–15 GiB of parsed JSON through model init and exiting diagnosis modes
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/main.py:60-68`; `vision_training/data/manifest_cache.py:54-70`; `vision_training/trainers/base_trainer.py:343-444,1707,1716`
- **Mechanism:** `with read_manifests_once():` wraps the entire `trainer_class(...)` constructor. After `print_experiment_information()` (`line 408`), nothing reads manifests again, yet `shared_manifests` blocks `CocoDetectionDataset`'s heap release during model/checkpoint init and stays resident when `benchmark_speed()` forks workers and measures free unified memory via `limit_process_memory()` (underestimating maximum batch size by 11–15 GiB).
- **Fix:** Clear `shared_manifests` and call `release_freed_heap_memory()` immediately after `print_experiment_information()`.

### P6. `build_grouped_batch_sampler` scans `SerializedRecords` up to 6 times, plus 2× RAM and per-fetch `.tobytes()` copies
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/grouped_batch_sampler.py:170-198`; `vision_training/data/serialized_records.py:70,120`
- **Mechanism:** `build_grouped_batch_sampler` iterates and unpickles every record in `SerializedRecords` 4 to 6 separate times at startup (up to 84.6 million unpickles on ImageNet-22k). `SerializedRecords.__init__` calls `stream.getvalue()`, doubling peak RAM on construction, and `__getitem__` copies bytes with `.tobytes()` on every sample fetch instead of passing `memoryview(...)` directly to `pickle.loads`.
- **Fix:** Collapse `build_grouped_batch_sampler` into a single pass, use `stream.getbuffer()` on init, and unpickle from a zero-copy `memoryview` slice.

### P7. Wasted sequence padding augmentation and redundant CPU sequence collation copies
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/augmentations.py:764-795,938-945`; `vision_training/trainers/sequence_classification_trainer.py:227-231`; `vision_training/data/sequence/sequence_dataset.py:56-65,128-142`
- **Mechanism:** Sequence trainers pass `[B, T, 3, H, W]` to `DataAugmenter` without `sequence_mask`, wasting up to `75.00 %` of GPU augmentation work on padding frames that `encode_frames` immediately drops. On CPU, `read_sequence_frames`, `collate_padded_sequences` (`torch.cat`), and `default_collate` (`torch.stack`) copy the entire batch 3–4 times.
- **Fix:** Augment only real frames indexed by `sequence_mask`, and pre-allocate a single zero-filled batch tensor in `collate_padded_sequences`.

### P8. Single-worker CPU preprocessing bottlenecks (`np.array` copy, CPU HWC-to-CHW transpose, Python-loop box transforms, double RLE decode)
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/detection/coco_dataset.py:394-405,475-479,608-611`; `vision_training/data/preprocessing.py:48-61,195-196`; `vision_training/data/detection/coco_masks.py:112-118,187`
- **Mechanism:** With `NUMBER_LOADER_WORKERS = 1` and `cv2.setNumThreads(1)`:
  1. `coco_dataset.py:402` runs an unnecessary `np.array(resized_image)` full-image copy (`120 MB` per batch of 40 at 1024 px).
  2. Every dataset returns non-contiguous `.permute(2, 0, 1)` tensors, making CPU `torch.stack` perform a slow strided HWC-to-CHW transpose instead of contiguous `memcpy` followed by a GPU permute.
  3. `preprocess_boxes` runs nested Python loops over every box, keypoint, and polygon vertex instead of vectorized NumPy slice scaling.
  4. `add_original_instances` (`coco_dataset.py:608-611`) decodes every RLE mask twice when `original_resolution: True`, and `read_image` (`preprocessing.py:48-61`) re-reads >8-bit files from disk twice.
- **Fix:** Drop the redundant `np.array` copy, collate contiguous `uint8` HWC and permute on GPU, vectorize `preprocess_boxes` in NumPy, and resize already-decoded masks in `add_original_instances`.

### P9. Dual-pass EMA test evaluation and `torch.no_grad()` overhead
- **Severity:** Medium-High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/base_trainer.py:1851,2630,3016-3024,3118-3142`; `vision_training/trainers/speed_benchmark.py:660`
- **Mechanism:** `run_test_evaluation` iterates and decodes the entire `test_dataloader` twice (once for trained weights, once for EMA weights) with a single loader worker, doubling disk I/O, image/mask decoding, and collation time. Evaluation loops also use `torch.no_grad()` instead of `torch.inference_mode()`.
- **Fix:** Support single-pass dual inference through `test_dataloader` (guarded when CPU class-accumulator memory is large, such as 21 842-class ImageNet), and switch pure evaluation loops to `torch.inference_mode()`.

### P10. Additional medium and low-severity shared optimizations
- **Redundant allocations in `rotate_on_device`, CLAHE weights, and `refine_plasma_map` (`device_image_operations.py:107-126,200-201,303-313`, `augmentations.py:577-598`, Medium-High, Confirmed):** Skipping `coverage` when `fill == 0` cuts peak `rotate_on_device` mask memory ~2× (and `float16` for binary masks cuts another 2×); caching CLAHE interpolation weights with `@lru_cache` avoids per-image rebuilds; replacing 18 `filter2d` calls in `refine_plasma_map` with strided neighbor averages speeds up plasma shadow and fixes the border bug.
- **Idle persistent workers for `test_dataloader` and `reference_dataloader` + per-image `.to(device)` loops (`loaders.py:97-100`, `prepare_batch` in trainers, Medium, Confirmed):** Test/reference persistent workers hold unified RAM and prefetched batches for the entire run despite running rarely; detection/IS/keypoint `prepare_batch` issues 80–120 synchronous `.to(device)` calls per batch instead of packed single transfers with `non_blocking=True`.
- **Duplicate SHA-256 hashing and double `data.json` parsing on resume (`data_record.py:106-114`, `base_trainer.py:311,354,1239-1304`, Medium, Confirmed):** `check_resumed_data` and `save_data_record` hash multi-GB `labels.json` files and parse `data.json` twice back to back.
- **Per-step EMA list rebuilds & static-buffer copies (`weight_averaging.py:131-152`, Low-Medium, Confirmed):** Cache trainable parameter and BN-buffer lists once instead of rebuilding lists and copying immutable buffers (`anchors`, `class_weights`) every step.
- **`SequenceBatchNormalization` redundant whole-batch stats & FP32 copies (`sequence_normalization.py:24-68`, High, Confirmed on GB10):** Measured **`11.44×` slower** than `nn.BatchNorm2d` in BF16 (`6.99 ms` vs `0.61 ms` at `N=160, C=128, 32×32`, with unused `update_running_statistics` alone costing `0.75 ms`/layer) and `4.59×` slower in FP32 (`5.39` vs `1.17 ms`). Derive running stats algebraically from per-sequence stats and fuse with `torch.compile`.
- **Per-tensor syncs in `find_non_finite_tensors` & synchronous `torch.save` (`checkpointing.py:213-214,275-276`, Low-Medium, Confirmed):** Check all checkpoint tensors in one fused norm/stack sync on the fast path.

---

## Verified Non-Issues

In case you wonder whether common PyTorch pitfalls exist here, these items were inspected and confirmed clean.

- `optimizer.zero_grad()` (`base_trainer.py:868`): PyTorch 2.x already defaults to `set_to_none=True`.
- Frozen parameters left in `other_parameters` (`base_trainer.py:818`): Their `.grad` stays `None`, so PyTorch optimizers skip them without applying weight decay.
- `InputNormalizer.forward` (`input_normalization.py:56`): Inputs do not require grad, so `std(unbiased=False)` does not produce `d/dx sqrt(0)` NaN gradients.
- `ChannelLayerNormalizer` (`convolution_block.py:42-62`): Normalizes across channels per pixel and its inner `nn.LayerNorm` is matched by `freeze_normalization_parameters`.
- Deliberate repository choices respected: `NUMBER_LOADER_WORKERS = 1`, `uses_pinned_memory() == False` on GB10 unified memory, FP32 test evaluation, and `freeze_normalization_parameters` keeping BN stats updating (`model_transfer.py:1743`).
