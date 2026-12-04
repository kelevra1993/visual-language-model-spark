# Instance Segmentation (`INS`) Audit

If you train, evaluate, or export two-stage instance segmenters (built on top of the repository's two-stage detector with Design A `MaskFineInputs.image_branch`, Design B backbone skips, or shared/per-level `MaskHead`), this report documents every INS-specific bug, learning hindrance, metric flaw, and performance bottleneck from a read-only code audit (`2026-11-29`) updated with idle-GPU probes, converged-checkpoint checks, and `512×512` `InstanceSegmenter` ablations on NVIDIA GB10 (`2026-12-03`–`2026-12-04`). Shared infrastructure issues live in [general.md](general.md), and shared detector/RPN/NMS issues live in [object_detection.md](object_detection.md).

## Table Of Content
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)
- [Verified Non-Issues](#verified-non-issues)

---

## Priority Overview

Before reading the detailed findings, use this summary table to triage the highest-impact instance segmentation items.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| B1 | Bug | Critical | Confirmed | `model_transfer.py:44,134-136,526-546`, `instance_segmentation_checks.py:242-250`, `instance_segmenter.py:63-74` | `MaskHead.pretrained` is completely unusable for the default benchmark-winning Design A architecture (`mask_fine_inputs` sits outside `mask_heads_dictionary`); Design B transfer skips channel-width validation |
| P1 | Performance / Memory | High (revised) | Confirmed / Fix Revised (GB10) | `instance_segmentation_trainer.py:38-39,308,377-420`, `mask_operations.py:82-109,149-188` | Hoist GT segment cuts outside chunk loop & return `prediction_areas`; **do NOT use a per-box Python ROI loop** (measured **`7.4×` SLOWER** at `512 px`: `1.347 s` vs `0.182 s`) |
| P2 | Performance / Memory | High | Confirmed (GB10) | `mask_operations.py:41-51`, `instance_segmenter.py:280-285`, `two_stage_detector.py:525-531,719-721` | `build_mask_targets` measured `4.09 ms / 0.187 GiB` (`B=8, 1024 px, 15 inst`), scaling with `B` and instance count alongside inherited detector syncs |
| B2 | Bug | Low | Refuted (PyTorch 2.14) | `instance_segmenter.py:280-294,311-345`, `mask_head.py:74,161,258-398`, `instance_segmentation_losses.py:26-27` | Empty `[0, C, H, W]` into `BatchNorm2d.train()` is a safe no-op on PyTorch 2.14.0+cu130 GB10 (zero NaNs, untouched running stats) |
| B3 | Bug | High | Confirmed (GB10) | `models/instance_segmentation/mask_operations.py:71-79,82-109` | `paste_instance_masks` leaks `18 756` non-zero pixels outside a `512×512` box (`8 024` pixels `>= 0.3`, peak `0.4727`) |
| L1 | Learning | High | Confirmed / Fix Revised (GB10) | `mask_head.py:168-198,294-308`, `instance_segmentation_losses.py:31-32`, `configuration_example.yaml:110-120,437-443` | Reproduced Design A's `-1.63` Box drop (`+7.10` Mask); **upsample BN & `reg_w=2` refuted** (`-2.09` to `-4.43` Box); **`0.5×` aux FPN mask + `beta=0.0, reg_w=0.25` (`H9`)** hit **`+3.15` EMA Box @0.5 / `+1.63` EMA Mask @[0.5:0.95]** |
| L2 | Learning | High | Confirmed | `configurations/instance_segmentation/configuration_example.yaml:12-16,88-107,133,226,270-294` | `configuration_example.yaml` ships with EMA off (costing +3.61 points in Stage 5), binary mode on 80-class COCO, no stride-16 level, and constant LR with zero warmup |
| L3 | Learning / Metric | High | Confirmed | `coco_dataset.py:109,129-157,495-499`, `mean_average_precision.py:145-174,228-243` | COCO `iscrowd: 1` multi-object blobs are trained and scored as ordinary single instances instead of ignored crowds |
| M1 | Metric / Eval | Medium (revised) | Nuanced (GB10) | `mask_operations.py:71-79,82-109`, `instance_segmentation_experiment_plan.md:114,145-148,257` | On converged `Iteration_6000` (`2 000` imgs): repo zero-padding **beat** border-clamped at `thr=0.5` (`68.33 %` vs `68.17 %`; `@0.95`: `7.79 %` vs `6.85 %`); clamped won only at `thr=0.6` (`+0.34` pts) & `INS2` XL `@0.95` |
| M2 | Metric / Eval | Low-Medium (revised) | Confirmed / Minor on converged (GB10) | `instance_segmentation_trainer.py:412-418`, `object_sizes.py:19,71,92` | 0-pixel empty masks stay high-score FPs misbinned to `Extra Small`, but affected only `3 / 36 536` (`0.008 %`) detections on converged `Iteration_6000` |
| P3 | Performance / Memory | High | Confirmed | `mask_head.py:200-201,308`, `instance_segmentation_losses.py:30-31`, `instance_segmenter.py:400-401` | `mask_predictor` computes and retains all `C` class channels (`[R, C, M, M]`, 0.45–7.7 GiB) only to slice 1 class per RoI (`C×` waste) |
| P4 | Performance / Memory | High | Confirmed (GB10) | `instance_segmentation_trainer.py:120-126,150-159`, `augmentations.py:889-934,1363-1543` | Expanding `instance_index_maps` before GPU geometric augs is `2.52×` slower at `B=8, 512 px, 15 inst` (`16.21 ms` vs `6.42 ms`); box H2D transforms are overwritten |
| P5 | Performance | High | Confirmed | `base_trainer.py:2628-2637`, `instance_segmenter.py:238-250`, `two_stage_detector.py:957-970` | Validation-loss passes run full `postprocess_detections` AND a full `predict_detection_masks` pass on up to `B × 100` boxes, then discard all outputs |
| P6 | Performance | High | Confirmed | `inference_instance_segmenter.py:95-140`, `mask_head.py:263-268`, `instance_segmenter.py:331-333` | Design B pools `skip_blocks_at_pool_size` redundantly `L` times (`3–4×`); export runs the full 129M-MAC/box mask branch on ~90 % empty padding slots up to `maximum_detections: 100` |

---

## Bugs

In order to unlock pretrained transfer for the winning Design A mask head and eliminate pasting, BN, and diagnostic bugs, resolve these verified issues first.

### B1. `MaskHead.pretrained` is broken for the default winning Design A architecture, and Design B transfer skips channel checks
- **Severity:** Critical · **Status:** Confirmed by static code proof
- **Location:** `model_transfer.py:44,134-136,526-546`; `instance_segmentation_checks.py:242-250`; `instance_segmenter.py:63-74`; `configuration_example.yaml:437,463-474`
- **Mechanism:**
  1. `InstanceSegmenter` stores Design A's image branch in `self.mask_fine_inputs` outside `self.mask_heads_dictionary`, while `TRANSFERABLE_COMPONENTS["MaskHead"]` covers only `mask_heads_dictionary`. As a result, `instance_segmentation_checks.py:245-249` refuses `MaskHead.pretrained` whenever `image_branch_convolutions[0] > 0` — blocking transfer, freezing, and LR scaling for the exact winning architecture shipped in `configuration_example.yaml`.
  2. For Design B, `compare_detection_heads` checks skip block indices and neck channels, but never validates the skip blocks' output channel counts (`Backbone.convolutions[str(b)][1]`).
- **Fix:** Include `mask_fine_inputs` in `MaskHead` transfer/freeze/optimizer-group handling and validate Design B skip-block channel widths in `compare_detection_heads`.

### B2. Empty `[0, C, H, W]` tensors pass unconditionally into `BatchNorm2d` in training mode
- **Severity:** Low (downgraded from High after GB10 verification) · **Status:** Refuted as a PyTorch 2.14.0+cu130 crash/NaN bug on GB10 (safe no-op in FP32/BF16/FP16)
- **Location:** `instance_segmenter.py:280-294,311-345`; `mask_head.py:74,161,258-398`; `instance_segmentation_losses.py:26-27`
- **Mechanism:** `predict_box_mask_logits` invokes every per-level `MaskHead` even when 0 positive proposals land on that level, and invokes `MaskFineInputs.image_branch` + shared `MaskHead` on `[0, C, H, W]` when a batch has 0 positive proposals. Verified directly on GB10 (PyTorch 2.14.0+cu130): passing `(0, 64, 7, 7)` into `BatchNorm2d.train()` (FP32, BF16, FP16) and full `roi_align -> Conv2d -> BatchNorm2d.train() -> ReLU -> Linear` + `backward()` succeeds cleanly with zero exceptions, zero NaNs, and untouched `running_mean`/`running_var`. Keep an empty-proposal guard only as defensive hygiene against older PyTorch/export backends.
- **Fix:** Short-circuit BN updates (or bypass conv/BN with a zero-grad dummy connection) when `proposal_boxes.shape[0] == 0`.

### B3. `paste_instance_masks` leaks non-zero probabilities (up to `0.5`) outside bounding boxes
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`18 756` non-zero pixels outside a `512×512` box; `8 024` pixels `>= 0.3`; peak outside probability `0.4727`)
- **Location:** `vision_training/models/instance_segmentation/mask_operations.py:71-79,82-109`
- **Mechanism:** For pixels strictly outside `[x1, x2] × [y1, y2]` within `0.5 * w / M` of a box edge, `build_interpolation_weights` produces `weight[0]` or `weight[M - 1]` in `(0, 0.5)`, contradicting the docstring (`"0 outside the boxes"`). Whenever `mask_threshold < 0.5` (such as `0.4`), binary masks spill outside boxes and into letterbox padding. (Pair the fix with [M1](#m1-zero-padded-border-fall-off-in-paste_instance_masks-erodes-tight-box-and-large-object-masks) border-clamped inside-box pasting!)

### B4. Medium-severity INS bugs
- **Zero-area letterbox boxes survive NMS and enter `MaskHead` (`box_operations.py:262-283`, `postprocessing.py:412-488`, `instance_segmenter.py:365-403`, Medium, Confirmed):** Same root cause as [object_detection.md B4](object_detection.md#b4-postprocess_detections-keeps-zero-area-boxes-collapsed-on-letterbox-edges-and-nms-never-suppresses-them); zero-area detections waste `MaskHead` compute and paste to empty masks that pollute Extra-Small Mask AP.
- **Unrounded vs rounded letterbox scale mismatch (`preprocessing.py:82-86,144-155,184-196,222-237`, `coco_masks.py:112-118`, Medium, Confirmed):** Polygon masks and restored boxes drift up to `0.5` network pixels relative to images and RLE masks on non-square photos (see [general.md B2](general.md#b2-unrounded-scale-mismatch-between-preprocess_image-and-preprocess_boxes-restore_boxes_to_original_image)).
- **Error captions contradict error highlights under `original_resolution: True` (`instance_segmentation_trainer.py:258-284,313-325`, Medium, Confirmed):** Error highlighting uses original-resolution match indices while caption text prints network-resolution mask IoUs.
- **Unclipped polygon vertices in `compute_segmentation_bounding_box` (`coco_masks.py:266-273`, `coco_dataset.py:143-149,621-624`, Medium, Confirmed):** Out-of-image polygon vertices leak into `anchor_recall.csv` and vanished-mask fallback boxes.

---

## Learning Hindrances

To recover Design A's box localization drop and improve mask boundary precision on real datasets like COCO, investigate these mechanisms.

### L1. Root cause of Design A's `-1.23` Box mAP (`-2.18` Box mAP@0.95) drop
- **Severity:** High · **Status:** Mechanism #2 confirmed & solved empirically on GB10 (`512×512` `InstanceSegmenter`); **upsample BN & `reg_w=2.0` fixes refuted**
- **Location:** `mask_head.py:168-198,294-308,359-398`; `instance_segmentation_losses.py:31-32`; `configuration_example.yaml:110-120,437-443`; `instance_segmentation_experiment_plan.md:126,199,257-269,281,314`
- **Mechanism:**
  1. Without an image branch, `MaskHead` pushes dense `28×28` boundary gradients into the shared FPN/backbone (`INS1` jumped `+5.71` points Box mAP@[0.5:0.95] over pure detector `DET2`: `20.27 % -> 25.98 %`). In Design A (`INS2`), `image_branch` reads `skip_0` directly (zero gradient to backbone/FPN) and solves sharp boundaries immediately, dropping `mask_loss` `3.3×` (`0.255 -> 0.078`) and removing that auxiliary spatial regularizer from FPN — directly reproducing a **`-1.63` point Box mAP@[0.5:0.95] drop** (`25.98 % -> 24.35 %`) alongside a **`+7.10` point Mask mAP@[0.5:0.95] jump** (`21.50 % -> 28.60 %`; `@0.95`: `0.16 % -> 8.22 %`).
  2. **GB10 Real `512×512` Ablations (35-class `synthetic_shapes`, 2 000 cosine steps, `B=16`, identical seed 42 & batch order):**
     - `INS1` (`no Design A`, `994k` params): LIVE Box `36.52 %` @0.5 / `25.98 %` @[0.5:0.95] (`EMA 35.74 %` / `25.39 %`) | Mask `21.50 %` (`EMA 20.97 %`).
     - `INS2` (`Design A repo`, `1 088k` params): LIVE Box `34.63 %` @0.5 / `24.35 %` @[0.5:0.95] (`EMA 34.04 %` / `23.97 %`) | Mask `28.60 %` (`@0.95 = 8.22 %`; `EMA 28.07 %`).
     - **`H5` (`Design A + BN after upsampling ONLY` — REFUTED):** dropped to `31.50 %` / `22.26 %` Box (**`-2.09` points**) and `25.99 %` Mask (**`-2.61` points**) — normalizing upsampled mask features removes semantic confidence magnitude before fusion.
     - **`H6` (`Design A + BN + reg_w=2.0`, `beta=1/9` — REFUTED) & `INS3` (`+ beta=0.0` — REFUTED):** dropped further to `19.92 %` Box / `22.71 %` Mask (`H6`) and `11.32 %` Box / `12.89 %` Mask (`INS3`) because `compute_detection_losses` divides by `N_pos`, so raising `reg_w` starves `det_cls` (see [object_detection.md L5](object_detection.md#l5-1-1-1-1-regression-weights-with-smooth_l1-beta-19-starve-tight-box-gradients-map095-ceiling)).
     - **`H8` (`Design A + 0.5×` auxiliary FPN-only mask BCE loss before `image_branch` concat, `+2 340` training-only params, ZERO inference cost):** beat `INS2` on **every metric** — LIVE Box **`35.38 %` @0.5 / `24.67 %` @[0.5:0.95]** (`@0.95 0.37 %`; EMA **`35.14 %` (`+1.10` points) / `24.55 %` (`+0.58` points)**) and Mask **`28.91 %` LIVE / `28.79 %` EMA (`+0.72` points)**.
     - **`H7` (`Design A + H4 beta=0.0, reg_w=0.25`):** Box @0.5 **`37.19 %` (`+2.56` points)** / @[0.5:0.95] `24.06 %` and Mask **`29.34 %` LIVE (`+0.74` points) / `28.56 %` EMA**.
     - **`H9` (`Design A + H4 beta=0.0, reg_w=0.25` + `0.5×` aux FPN mask loss):** **best overall Mask mAP (`30.00 %` LIVE / `29.70 %` EMA, `+1.40` / `+1.63` points over `INS2`) AND best Box mAP@0.5 (`37.52 %` LIVE / `37.19 %` EMA, `+2.89` / `+3.15` points over `INS2`, surpassing `INS1`!)** with `24.64 %` / `24.53 %` Box @[0.5:0.95] (`det_cls = 0.319` lowest of all runs).
- **Fix:** **Do NOT add BN after `MaskHead.upsampling_layers` or raise `reg_w` above `1.0`.** Instead, add a lightweight training-only `1×1` auxiliary FPN mask loss before `image_branch` concatenation (restoring FPN boundary supervision at zero inference cost) and pair with Detectron2-scaled Stage-2 regression (`beta = 0.0, reg_w = 0.25`).

### L2. `configuration_example.yaml` ships with accuracy-hurting defaults for COCO
- **Severity:** High · **Status:** Confirmed by static code proof and INS benchmark history
- **Location:** `configurations/instance_segmentation/configuration_example.yaml:12-16,88-107,133,226,270-294`
- **Mechanism:** Leaves `exponential_moving_average.activated: False` (despite EMA adding `+3.31` to `+5.29` Mask mAP points in every INS benchmark stage), sets `label_mapping.mode: "binary"` on 80-class COCO-2017, starts `DetectionLevels` at stride-32 block `"5"` (missing stride-16 block `"4"`), and uses constant `1e-3` LR with zero warmup.

### L3. COCO `iscrowd: 1` annotations are trained and scored as single instances
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `coco_dataset.py:109,129-157,495-499`; `mean_average_precision.py:145-174,228-243`
- **Mechanism:** Unlike `keypoint_detection`, INS never flags `iscrowd: 1` RLEs as ignored crowds, training RPN, Box Head, and Mask Head on merged multi-object blobs and penalizing valid detections on crowd regions as false positives during COCO evaluation.

### L4. Medium-severity INS learning hindrances
- **Hard `>= 0.5` binarization of RoIAlign mask targets (`mask_operations.py:47-50`, `instance_segmentation_losses.py:32`, Medium, Hypothesis):** Thresholding exact fractional area coverage from `roi_align(sampling_ratio=0, aligned=True)` into `{0, 1}` quantizes large-object contours to `1/28`-box steps (~29 px on 800 px objects); keeping soft fractional targets lets bilinear pasting place the `0.5` iso-contour at sub-cell precision.
- **Under-variance default init, redundant `bias=True` before BN, and dead channel 0 (`mask_head.py:72-77,158-201`, Medium, Confirmed / Hypothesis):** `MaskHead` uses default `kaiming_uniform(a=sqrt(5))` (6× under-scaled on unnormalized `upsampling_layers`, likely explaining Stage 4 bilinear's `-1.40`-point slow start), redundant biases before BN, and a permanently untrained background channel 0 in `mask_predictor`.
- **Per-level BN starvation when `MaskHead.shared: False` & global weight decay on BN/biases (`configuration_synthetic_shapes.yaml:447`, `base_trainer.py:806-844`, Medium, Confirmed):** Coarse levels 5–7 receive only 4.5–7.7 proposals/image under per-level heads (explaining Stage 5 `shared: True`'s `+1.69` point gain on Large objects).

---

## Metric And Evaluation Hindrances

Whenever large-object Mask mAP@0.95 lags or `Extra Small` Mask AP drops unexpectedly, inspect these pasting and binning behaviors.

### M1. Zero-padded border fall-off in `paste_instance_masks` erodes tight-box and large-object masks
- **Severity:** Medium (downgraded from High after converged-checkpoint test) · **Status:** Synthetic edge erosion confirmed, **but repo zero-padding BEAT border-clamped at `thr=0.5` on real `Iteration_6000` (`68.33 %` vs `68.17 %`)**
- **Location:** `mask_operations.py:71-79,82-109`; `coco_masks.py:300-328`; `instance_segmentation_experiment_plan.md:114,145-148,257`
- **Mechanism:** Because `build_interpolation_weights` zero-pads outside cells `[0, M - 1]` (matching Detectron2), pixels within the outer half-cell of any box edge decay down to `0.5` on edges and `0.25` at corners (eroding `1.00–4.00 px`/side on solid squares at `p = 0.80`).
- **GB10 Converged-Checkpoint Check (`Iteration_6000` EMA, `2 000` `test_5000` images, `36 536` dets; Box `88.27 %` @0.5 / `73.65 %` @[0.5:0.95]):**
  - `thr = 0.5`: **repo zero-padded `68.33 %` @[0.5:0.95] / `7.79 %` @0.95 BEAT border-clamped `68.17 %` / `6.85 %` (`-0.94` points at `@0.95`)** because real polygonal/rounded objects do not fill box corners and the head adapts to Detectron2's pasting geometry (on `INS2` Extra-Large `1_2_and_above`, clamped edged repo `12.55 %` vs `11.04 %` @0.95 while tying overall `28.60 %` vs `28.60 %`).
  - `thr = 0.4`: repo (`67.73 %` / `5.86 %`) beat border-clamped (`67.23 %` / `4.62 %`, `-1.24` points @0.95).
  - `thr = 0.6`: **border-clamped (`67.03 %`) beat repo (`66.69 %`, `+0.34` points)**, confirming M1 explains Stage 0b's asymmetric `thr = 0.6` drop.
- **Fix:** **Keep Detectron2 zero-padded pasting at `mask_threshold = 0.5`** (optionally masking outside-box pixels to `0.0` solely to fix [B3](#b3-paste_instance_masks-leaks-non-zero-probabilities-up-to-05-outside-bounding-boxes) when `mask_threshold < 0.5`); do not replace zero-padded interior edge weights with border-clamping unless evaluating at `mask_threshold >= 0.6` or on rectangular objects.

### M2. Empty-mask detections (0 pixels) stay high-score FPs and contaminate `Extra Small` Mask AP
- **Severity:** Low-Medium (calibrated from High on converged models) · **Status:** Confirmed statically; **negligible frequency on converged `Iteration_6000` (`3 / 36 536` = `0.008 %` at `thr = 0.5`, `1 / 36 536` at `thr = 0.4`)**
- **Location:** `instance_segmentation_trainer.py:412-418`; `mean_average_precision.py:484-498,596-604`; `object_sizes.py:19,71,92`
- **Mechanism:** Any detection whose pasted mask has 0 pixels `>= mask_threshold` gets `side_share = 0.0` and is routed into `Extra Small` (`under_1_16`) even if its box is `600×600`, injecting `IoU = 0.0` FPs into `Extra Small` Mask AP (mostly relevant during early training checkpoints or high `mask_threshold`; negligible at `0.008 %` on converged checkpoints).
- **Fix:** Filter out (or zero-score) detections with `mask_areas == 0` for Mask AP, and bin by box size or drop empty masks cleanly.

### M3. Additional medium and low-severity INS metric hindrances
- **Headline metric `Mask mAP@0.5/area` is blind to mask boundary quality (`instance_segmentation_trainer.py:46,480-481`, Medium, Confirmed):** In Stage 3b, Design A gained `+7.19` Mask mAP@[0.5:0.95] and `+20.50` Mask mAP@0.95 while `Mask mAP@0.5` slipped `-0.01` points; consider selecting best checkpoints on `Mask mAP@[0.5:0.95]/area`.
- **COCO `iscrowd: 1` scoring (`coco_dataset.py:109`, `mean_average_precision.py:145-174`, Medium, Confirmed):** See [L3](#l3-coco-iscrowd-1-annotations-are-trained-and-scored-as-single-instances).
- **In-sample threshold calibration on `validation` (`configuration_example.yaml:14-16`, Low, Confirmed):** `validation_data_folder` equals `test_data_folder` and thresholds are fit on the reported test split.

---

## Performance, Throughput, And Memory Optimizations

Because INS spends substantial time in test-split mask IoU evaluation, per-image `build_mask_targets` syncs, and full-class mask prediction, these optimizations offer large wall-clock and VRAM gains.

### P1. Redundant GT re-segmentation/summing, double predicted-area sums, and full-image pasting in evaluation mask IoU
- **Severity:** High (calibrated from Critical at `512 px`; Critical at 12 MP `original_resolution`) · **Status:** Confirmed statically; **per-box Python ROI loop refuted on GB10 (`7.4×` SLOWER at `512 px`)**
- **Location:** `instance_segmentation_trainer.py:38-39,308,377-420`; `mask_operations.py:82-109,149-188`
- **Mechanism:**
  1. Inside `for chunk_start in range(0, number_detections, chunk_size):`, `compute_mask_intersection_over_union` re-cuts ALL `ground_truth_masks` to `float16` segments and re-sums `ground_truth_areas` on **every chunk** (`7×` at `1024 px`; **`100×` per image** = ~24 GiB wasted GPU traffic at 12 MP `original_resolution: True`).
  2. `compute_mask_intersection_over_union` sums `prediction_areas`, discards it, and `compute_mask_overlaps` immediately re-sums `binary_detection_masks` a second time.
  3. `int(predictions["number_detections"][image_index])` runs **twice per image** (`128` syncs per batch of 64).
  4. **GB10 Benchmark Warning (`200` `512 px` images from `Iteration_6000`):** Replacing batched GPU pasting with a naive Python per-box ROI crop loop ran **`7.4×` SLOWER** (`1.347 s` vs `0.182 s`, `0.14×` speedup, `0.0` max IoU diff) because per-box CUDA kernel launch overhead swamps full-canvas batched `bmm` at `512 px`.
- **Fix:** Keep batched GPU chunking; hoist GT segments and areas outside the chunk loop (largest win at `1024 px` / `12 MP`), return `prediction_areas` from `compute_mask_intersection_over_union`, and call `.cpu().tolist()` once per batch.

### P2. ~136 GPU-to-CPU syncs and ~2.2 GiB of `uint8 -> float32` mask copies per training step in `build_mask_targets`
- **Severity:** High (calibrated from Critical on GB10) · **Status:** Confirmed empirically on GB10 (`4.09 ms / 0.187 GiB` for `build_mask_targets` at `B=8, 1024 px, 15 inst`; scales with `B` and instance count)
- **Location:** `mask_operations.py:41-51`; `instance_segmenter.py:280-285,383,392-394`; `two_stage_detector.py:525-531,719-721`
- **Mechanism:** `build_mask_targets` loops over all `B = 64` images calling `torch.nonzero` (`64` CUDA syncs) and casting `[N_i, 1024, 1024]` `uint8` masks to `float32` (~`2.2 GiB`/step) purely to sample `28×28` targets — on top of `64` syncs in `_rearrange_predictions_by_batch` and `8` level-partition syncs.
- **Fix:** Compute per-image GT mask offsets on CPU for zero-sync offset-batched `roi_align`, or sample directly from `uint8` masks / compact `instance_index_maps` via a compiled bilinear kernel.

### P3. `MaskHead.mask_predictor` computes and stores all `C` class channels only to slice 1 class (`C×` waste)
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `mask_head.py:200-201,308`; `instance_segmentation_losses.py:30-31`; `instance_segmenter.py:400-401`; `inference_instance_segmenter.py:123-134`
- **Mechanism:** `1×1 Conv2d(64, C)` materializes `[R, C, M, M]` (`0.45 GiB` at `C=36`, `1.04 GiB` on COCO, `7.7 GiB` on Open Images) and saves it for backward even though only `labels[r]` is ever used.
- **Fix:** Gather `W = weight[labels, :, 0, 0]` and compute `einsum("rchw,rc->rhw", features, W) + bias[labels, None, None]` for identical outputs at `1/C` memory and FLOPs.

### P4. Expanding `instance_index_maps` before GPU geometric augmentations (`8.5–12×` waste) + discarded box H2D syncs
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`16.21 ms` expanded 15-instance masks vs `6.42 ms` 1-channel index map at `B=8, 512 px` — `2.52×` slower)
- **Location:** `instance_segmentation_trainer.py:120-126,150-159`; `augmentations.py:764-786,889-934,1363-1543`
- **Mechanism:** `prepare_batch` expands `[B, 1024, 1024]` index maps into `[N_i, 1024, 1024]` stacks *before* geometric augmentations even though every mask geometric op uses exact nearest-neighbor / permutation (lossless on integer `0..255` maps). Additionally, `augment_sample` runs synchronous H2D box transfers in `random_zoom_out`, `random_translation`, and `rotate` only to overwrite `bounding_boxes` with `compute_mask_bounding_boxes(instance_masks)` at line 920.
- **Fix:** Keep `instance_index_maps` compact through geometric augmentations and skip box geometric transforms when `moves_instance_masks and keypoints is None`.

### P5. Validation-loss passes execute wasted NMS + `predict_detection_masks` on up to `B × 100` boxes
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `base_trainer.py:2628-2637`; `instance_segmenter.py:238-250`; `two_stage_detector.py:957-970`
- **Mechanism:** Validation checks only `if not self.training:`, running full NMS and full `103M MAC/box` mask inference on up to `4 000` boxes every `validation_iteration_ratio` steps only to discard them. Gate both on `not self.training and ground_truth_bounding_boxes is None`.

### P6. Redundant `L×` Design-B skip pooling, export padding slots, double RLE decode, and uncompiled `MaskHead`
- **Severity:** High / Medium · **Status:** Confirmed (`P6a`, `P6b`, `P7`) / Hypothesis (`P8`)
- **Location:** `inference_instance_segmenter.py:95-140`, `instance_segmenter.py:331-333`, `coco_dataset.py:402,608-611`, `coco_masks.py:186-191,409-445`, `mask_head.py:294-314`
- **Mechanism:**
  1. **Design B redundant skip pooling (High):** `pool_box_features` pools `skip_blocks_at_pool_size` inside the level loop (`3–4×` identical full-res/stride-8 RoIAligns); hoist outside the level loop.
  2. **Export padding slots (High):** `InferenceInstanceSegmenter` runs the full `129M MAC/box` mask branch on ~`90.00 %` empty `[0, 0, 0, 0]` slots up to `maximum_detections: 100`.
  3. **CPU loader waste (Medium):** `add_original_instances` decodes every RLE twice when `original_resolution: True`; `build_instance_index_map` allocates `int32` and promotes `np.cumsum` to `int64` (`8 MB`) when `int16` (`2 MB`, max `32 640 <= 32 767`) is exact; `coco_dataset.py:402` copies `resized_image` needlessly.
  4. **Uncompiled `MaskHead` + `image_branch` (Medium, Hypothesis):** Compiling `MaskHead.predict_from_pooled_features` and `MaskFineInputs.image_branch` with `torch.compile(dynamic=True)` + `channels_last` should reduce Stage 3b-A's `+13.4 %` step-time overhead.

---

## Verified Non-Issues

In case you verify INS mask math and alignment, these components were checked and confirmed sound.

- `fill_polygon_part` (`coco_masks.py:29-78`), compressed COCO RLE decoding & overlap detection (`coco_masks.py:122-297,439-442`), and `rotate_on_device` pixel-center alignment (`device_image_operations.py:46-57`) are exact.
- Interior `roi_align(aligned=True)` to `paste_instance_masks` mapping (`mask_operations.py:47-50,71-79`) has no interior half-pixel shift.
- Segmented float16 mask IoU (`MASK_PRODUCT_SEGMENT_PIXELS = 1024 <= 2048`, `mask_operations.py:16,169-180`) is exact on CUDA for `{0, 1}` boolean masks.
- `loaders.py:217-218` cleanly disables `instance_index_maps` when `load_original_instances` is active on test splits.
