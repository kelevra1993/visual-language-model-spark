# Object Detection (`DET`) Audit

If you train, evaluate, or export two-stage object detectors (such as COCO or 601-class Open Images V7 models), this report documents every task-specific bug, learning hindrance, metric flaw, and performance bottleneck from a read-only code audit (`2026-11-29`) updated with idle-GPU probes and `512×512` `TwoStageDetector` ablations on NVIDIA GB10 (`2026-12-03`–`2026-12-04`, PyTorch 2.14.0+cu130). Shared pipeline issues are documented in [general.md](general.md).

## Table Of Content
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)
- [Verified Non-Issues](#verified-non-issues)

---

## Priority Overview

Before reading the detailed sections, use this summary to prioritize the highest-impact object detection issues.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| B1 | Bug | Critical | Confirmed (GB10) | `models/detection/region_proposer.py:84-85,149-173,385-413` | Unrecoverable CUDA device-side assert (`index -1` gather) reproduced on GB10 when `"per_level"` filters out all proposals of an image |
| B2 | Bug | Critical | Confirmed (GB10) | `models/detection/postprocessing.py:48-50,113-135,281-344,439-459`, `export_formats.py:284-294` | At `C=601, B=1`: export `iou` crashes (`cudaErrorInvalidValue`) at `P=1000` (`2.17 s/img` at `P=300`); export `distance_iou` takes `923.55 ms` / `23.02 GiB` at `P=1000` |
| L1 | Learning | Critical | Confirmed (GB10) | `configurations/object_detection/configuration_{small,medium,large}_model.yaml:276-292,407`, `detection_head.py:86-102` | `512 px` 35-class `2×2` factorial: `shared [256, 256]` (`825k` params) jumped **`+25.90` pts @0.5 / `+18.06` pts @[0.5:0.95]** (`29.03 %` / `20.27 %`) vs `per_level [64, 32]` (`3.13 %` / `2.21 %`) |
| L2 | Learning | Critical | Confirmed (GB10) | `models/detection/target_assignment.py:320-364`, `configurations/object_detection/configuration_{small,medium,large}_model.yaml:270-292,345` | `background_iou_threshold.min: 0.1` starves Level 3 & 7 of negatives (`100.0 %` vs `0.0 %` pure-background FP rate in GB10 probe) |
| P1 | Performance | Critical | Confirmed (GB10) | `two_stage_detector.py:518-538,613-623,719-721,948-951`, `detection_losses.py:198-210,242` | `torch.profiler` measured `52.0` `cudaStreamSynchronize` (`4.53 ms` = `9.2 %` of step time) & `34.0` `nonzero` per step + dead `_rearrange_predictions_by_batch` |
| B3 | Bug | Low | Refuted (PyTorch 2.14) | `two_stage_detector.py:719-723,762-781`, `detection_head.py:74-83` | Empty `(0, C, 7, 7)` into `BatchNorm2d.train()` is a safe no-op on PyTorch 2.14.0+cu130 GB10 (`K_l == 1` BN running-stat noise still applies) |
| B4 | Bug | High | Confirmed | `region_proposer.py:143-145`, `postprocessing.py:412-413,422-488` | `clamp_boxes_to_image_windows` collapses letterbox-bar boxes to zero area, which are never filtered and never suppressed by NMS |
| B5 | Bug | High | Confirmed | `postprocessing.py:434-437,454-458`, `box_operations.py:28,119` | Eager vs export DIoU-NMS epsilon differs by $1024^2 \approx 10^6\times$ (pixel coords vs normalized coords with fixed `1e-7`) |
| L3 | Learning | High | Confirmed / Hypothesis | `two_stage_detector.py:719-723`, `inference_detector.py:242-261` | Proposals always pool from their spawning RPN level instead of canonical FPN scale assignment after RPN regression |
| L4 | Learning | High | Confirmed | `region_proposer.py:228-240`, `detection_head.py:96-102`, `configuration_{small,medium,large}_model.yaml:65,90,95,262` | 100× oversized box-regressor init (`std ~0.10`), no background prior bias, zero warmup, no grad clip, full backbone LR (`1.0`), and Large config still at `1e-3` |
| L5 | Learning | High | Confirmed / Fix Calibrated (GB10) | `box_operations.py:19-24`, `detection_losses.py:23,112-114,255` | Naive `beta=0.0, reg_w=1.0` **hurt `-6.36` pts** (`13.91 %` vs `20.27 %`), but Detectron2-scaled `beta=0.0, reg_w=0.25` jumped **`+8.32` pts @0.5 / `+3.57` pts @[0.5:0.95]** (`37.35 %` / `23.84 %`) |
| M1 | Metric / Eval | Medium-High | Confirmed (GB10) | `configurations/object_detection/*.yaml:39-43`, `detection_trainer.py:179,621` | `thr=0.001` added `+0.24` pts @0.5 / `+0.13` pts @[0.5:0.95] on 35-class shapes (`Iteration_5000`); expected larger on 601-class hierarchical Open Images |
| M2 | Metric / Eval | High | Confirmed | `detection_trainer.py:738-773,881-899`, `configuration_{example,small,medium,large}_model.yaml:14-20` | `class_thresholds.json` is calibrated and evaluated on the same test split (val folder equals test folder in shipped configs) |
| P2 | Performance | High | Confirmed (GB10) | `detection_head.py:206-208`, `two_stage_detector.py:957-971` | Wasted training decode (`+1.64 ms / 0.115 GiB` at `B=4, P=512, C=602`); wasted validation-loss NMS (`+4.77 ms` at `B=4, 512 px`) |
| P3 | Performance | Low | Revised (GB10) | `target_assignment.py:125-147,235-243`, `anchors.py:123-159` | `add_ground_truth_proposals` is already compiled (`compile_for_gpu`) and costs only `0.50 ms / 0.006 GiB` at `B=8, 327k` anchors |
| P4 | Performance | High | Confirmed (GB10) | `target_assignment.py:463-471` | `sample_positive_and_negative_training_targets` takes `8.44 ms / 0.316 GiB` (`B=16 × 330k`) vs `0.41 ms / 0.064 GiB` random draw (`20.7×` faster) |
| P5 | Performance | High | Confirmed | `detection_trainer.py:691-702,764-793`, `postprocessing.py:167-244`, `mean_average_precision.py:465-787`, `inference_detector.py:251-262` | 160–768 GPU syncs/batch in eval accumulation, per-iter `torch.equal` sync in DIoU-NMS, Python confusion loops, 36 060-iter mAP loop, and 5× redundant export head execution |

---

## Bugs

To prevent unrecoverable CUDA crashes, export OOMs, and silent detection/export mismatches, address these verified bugs first.

### B1. Unrecoverable CUDA device-side assert (`index -1`) when `"per_level"` drops all proposals of an image
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`CUDA error: device-side assert triggered` at `region_proposer.py:410`)
- **Location:** `vision_training/models/detection/region_proposer.py:84-85,149-173,385-413`
- **Mechanism:** Under `"per_level"` (default in all 5 DET configs), `find_nonempty_proposals` filters out any clamped proposal with width or height `< 1e-3`. If every pre-NMS proposal of an image collapses outside `[0, input_image_size]` (for example during early high-LR steps), `number_valid = valid_mask.sum(dim=1, keepdim=True)` equals `0`. Line 405 then computes `torch.minimum(random_valid_slots, number_valid - 1) = -1`, and `torch.gather` (`lines 410-412`) triggers an out-of-bounds `-1` gather—an unrecoverable CUDA device-side assert that poisons the CUDA context and bypasses `BaseTrainer`'s non-finite recovery.
- **Fix:** Clamp `other=(number_valid - 1).clamp(min=0)` at `region_proposer.py:405`.

### B2. `InferenceDetector` export postprocessing crashes (`cudaErrorInvalidValue`), OOMs, unrolls ~1 250 graph nodes, and loses float32 precision at 601-class Open Images scale
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`iou` export crashes at `P=1000` and takes `2.17 s/img` at `P=300`; `distance_iou` takes `923.55 ms` / `23.02 GiB` at `B=1, P=1000`)
- **Location:** `vision_training/models/detection/postprocessing.py:48-50,113-135,281-344,439-459`; `vision_training/deployment/export_formats.py:284-294`
- **Mechanism:** Measured directly on GB10 at `B = 1, C - 1 = 601` (compare eager `suppress_candidates_only=True`: **`1.23–2.60 ms`**, **`0.013–0.044 GiB`**):
  1. **`nms_criterion == "distance_iou"` (all 5 DET configs):** Export (`suppress_candidates_only=False`) takes **`86.34 ms` / `2.085 GiB`** at `P=300` and **`923.55 ms` (`505×` slower) / `23.018 GiB` peak VRAM for `B = 1`** at `P=1000` (unrolling `for rank in range(P):` into ~1 250+ ONNX/TorchScript nodes).
  2. **`nms_criterion == "iou"` (eager `InferenceDetector` & TorchScript):** Export takes **`2 169.41 ms` (`1 764×` slower) / `3.811 GiB`** at `P=300`, and **hard-crashes with `RuntimeError: CUDA error: invalid argument` (`cudaErrorInvalidValue`)** inside `torchvision.ops.nms` at `P=1000` (`601 000` flattened boxes exceed CUDA's NMS grid-y limit).
  3. **Float32 coordinate collapse (`postprocessing.py:49`):** Confirmed on GB10: at class 600 (`offset = 615 000.0`), float32 ULP is `0.0625 px` (`10.0 + offset == 10.03 + offset`), reaching `1.0 px` ULP at `B=16, C-1=601`.
  4. **Zero-score padding interference & unfiltered ONNX NMS:** When `score_threshold == 0.0`, padding slots (score `0.0`, not `-1.0`) enter `"iou"` suppression and can suppress real `0.0`-score boxes; `translate_stacked_group_suppression` omits `score_threshold` from ONNX `NonMaxSuppression`.
- **Fix:** Add a static Top-K candidate pre-filter before export NMS (for example top `M = 200`–`500` `(proposal, class)` pairs per image), pass `score_threshold` to ONNX `NonMaxSuppression`, and cap/offset group coordinates in float64 or per-image slices.

### B3. Empty-proposal levels (`K_l == 0`) feed `(0, C, 7, 7)` into `DetectionHead` `BatchNorm2d` in `train()` mode
- **Severity:** Low (downgraded from High after GB10 check; `K_l == 1` BN instability still applies) · **Status:** Refuted as a PyTorch 2.14.0+cu130 crash/NaN bug on GB10 (safe no-op in FP32/BF16/FP16); `K_l == 1` running-stat instability still applies
- **Location:** `vision_training/models/detection/two_stage_detector.py:719-723,762-781`; `vision_training/models/detection/detection_head.py:74-83,126-128,181`
- **Mechanism:** Verified on GB10 (PyTorch 2.14.0+cu130): passing `(0, 64, 7, 7)` into standalone `BatchNorm2d.train()` (FP32, BF16, FP16) AND full `roi_align -> Conv2d -> BatchNorm2d.train() -> ReLU -> Linear` + `backward()` succeeds cleanly with zero exceptions, zero NaNs, and untouched `running_mean`/`running_var`. However, with `Detector.shared: False` and `feature_map_normalization: "batch"` on Open Images, `K_l == 1` still updates BN running statistics (`momentum = 0.1`) from a single `7×7` RoI, destabilizing Level 6/7 eval statistics.
- **Fix:** Guard `K_l == 0` (bypass BN or use `GroupNorm`/`LayerNorm` or `Detector.shared: True` so all batch RoIs share one stable BN batch).

### B4. `postprocess_detections` keeps zero-area boxes collapsed on letterbox edges, and NMS never suppresses them
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/models/detection/region_proposer.py:143-145`; `vision_training/models/detection/postprocessing.py:412-413,422-488`
- **Mechanism:** Under `keep_ratio: True`, `RegionProposalFilter` clamps proposals to `[0, S]` (allowing proposals completely inside black letterbox bars into Stage 2). `postprocess_detections` then clamps boxes to `image_windows`, collapsing out-of-window boxes into zero-area lines (`x1 == x2` or `y1 == y2`) without filtering `(x2 > x1) & (y2 > y1)`. Because `IoU == 0` and `DIoU <= 0` for zero-area boxes, even exact duplicates survive NMS, consume `maximum_detections` slots, create Extra-Small false positives, and feed zero-area RoIs into `MaskHead` in `InstanceSegmenter`.
- **Fix:** Add `(boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1])` to `candidate_mask` at `postprocessing.py:423` (and clamp RPN proposals to `image_windows` when available).

### B5. Eager vs export DIoU-NMS epsilon differs by $1024^2 \approx 10^6\times$
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/models/detection/postprocessing.py:434-437,454-458`; `vision_training/models/detection/box_operations.py:28,119`
- **Mechanism:** `get_distance_intersection_over_union` adds `ENCLOSING_DIAGONAL_EPSILON = 1e-7` to `enclosing_diagonal_squared`. Eager NMS passes pixel coordinates (`[0, 1024]`, so `eps = 1e-7 px^2`), whereas export NMS divides boxes by `input_image_size` (`[0, 1]`, making `eps = 0.1049 px^2` — `1 048 576×` larger!). This alters borderline DIoU-NMS decisions on tiny objects and breaks eager/export parity.
- **Fix:** Normalize boxes by `input_image_size` (or scale the epsilon consistently) in both eager and export paths.

### B6. Medium and low-severity detection bugs
- **Unregistered anchors & stale `self.device`/`self.dtype` (`anchors.py:47-55`, `two_stage_detector.py:120,583-584`, `region_proposer.py:228-240`, Medium, Confirmed):** `Anchors` are not registered buffers (`.cpu()`/`.to()` leaves anchors and `_prepare_detector_inputs` `batch_indices` on the old device), and `RegionProposal` output convs omit `device`/`dtype`.
- **Missing positive-size box filter, `iscrowd` ignore, and NaN RPN BCE (`coco_dataset.py:109,147-155`, `detection_losses.py:197-199`, `target_assignment.py:320-364`, Medium, Confirmed):** `select_image_objects` filters `w <= 0 or h <= 0` only when `load_masks=True`, never ignores COCO `iscrowd` annotations, and a batch with only zero-area boxes yields `0 / 0 = NaN` in `binary_cross_entropy_with_logits(..., reduction="mean")` under `background_iou_threshold.min > 0`.
- **Coordinate drift on non-divisible sizes & unrounded `preprocess_boxes` (`anchors.py:66`, `detection_head.py:65`, `preprocessing.py:82-86,186-189`, Medium, Confirmed):** Non-power-of-two `input_image_size` diverges `stride = S // F` from `spatial_scale = F / S`; unrounded `scale` lets GT boxes extend up to `0.5 px` beyond `image_window` (see [general.md B2](general.md#b2-unrounded-scale-mismatch-between-preprocess_image-and-preprocess_boxes-restore_boxes_to_original_image)).
- **Positional `class_thresholds.json` & config check bugs (`detection_deployment.py:64-78`, `detection_checks.py:326-328,354-356,431-438`, Medium, Confirmed):** Thresholds load by dict insertion order rather than class name; `detection_checks.py` blocks `post_nms_proposals > pre_nms_proposals` even under `"per_level"`, omits checking `total_training_samples <= inference.post_nms_proposals`, and validates unused `foreground_iou_threshold.max`.
- **Minor numerical/diagnostic issues (`box_operations.py:218-219`, `detection_losses.py:121-123`, `detection_trainer.py:427-428`, Low, Confirmed):** `dw, dh` clamp only `max` (not `min`, risking `exp` underflow to `0` and dead CIoU grad); CIoU re-decodes clamped targets instead of using true GT boxes; target visualization double-counts identical Open Images hierarchical boxes.

---

## Learning Hindrances

Whenever 601-class Open Images detectors plateau early, struggle with rare/small objects, or lag on tight localization (`mAP@0.95`), examine these architectural and training bottlenecks.

### L1. Extreme Stage-2 rank bottleneck (`fc=[64, 32]` / `[128, 64]` / `[256, 128]` for 602 classes) + 5× head fragmentation (`Detector.shared: False`)
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`512×512` real 35-class `TwoStageDetector` `2×2` factorial: **`+25.90` points @0.5 / `+18.06` points @[0.5:0.95]** for `+3.0 %` params)
- **Location:** `configurations/object_detection/configuration_{small,medium,large}_model.yaml:276-292,407`; `detection_head.py:86-102`; `object_detection_experiment_plan.md:222`
- **Mechanism:**
  1. Small (`32` units), Medium (`64` units), and Large (`128` units) squeeze **602 classes and 2 408 box regression outputs** through a tiny penultimate MLP embedding (standard FPN Faster R-CNN uses `[1 024, 1 024]` even for 80 classes).
  2. With `Detector.shared: False`, 5 separate heads must each learn all 602 classes and 2 408 regressors from scratch with zero cross-scale transfer, while ~`93.00 %` of proposals come from the finest level and Levels 6–7 average only ~5–6 proposals per image (starving coarse heads and destabilizing their BN stats).
- **GB10 `2×2` Factorial Ablation (real `512×512` `TwoStageDetector`, 35-class `synthetic_shapes`, 2 000 cosine steps, `B=16`, identical seed 42 & batch order):**
  - `DET1` (`per_level [64, 32]`, `801 559` params — repo default): LIVE `3.13 %` @0.5 / `2.62 %` @0.75 / `2.21 %` @[0.5:0.95] (`EMA 3.01 %` / `2.10 %`).
  - `H1` (`shared [64, 32]`, **`420 379` params = `-47.6 %`** — sharing alone): LIVE **`9.57 %` @0.5 (`+6.44` points / `3.1×`)** / `7.28 %` @0.75 / **`6.39 %` @[0.5:0.95] (`+4.18` points)** (`EMA 9.22 %` / `6.10 %`).
  - `H2` (`per_level [256, 256]`, `2 422 679` params = `+202 %` — widening alone): LIVE **`22.01 %` @0.5 (`+18.88` points)** / `18.02 %` @0.75 / **`15.18 %` @[0.5:0.95] (`+12.97` points)** (`EMA 21.43 %` / `14.80 %`).
  - **`DET2` (`shared [256, 256]`, `825 659` params = `+3.0 %` — BOTH):** LIVE **`29.03 %` @0.5 (`+25.90` points / `9.3×`)** / **`23.97 %` @0.75** / **`20.27 %` @[0.5:0.95] (`+18.06` points / `9.2×`)** (`EMA 28.25 %` / `19.66 %`) — beating `H2` by `+7.02` points @0.5 (`+5.09` points @[0.5:0.95]) with **`3×` fewer parameters**!
- **Fix:** Benchmark `Detector.shared: True` with a wider single MLP (`[256, 256]` on 35 classes, `[512, 512]` or `[1 024, 1 024]` on 601-class Open Images, optionally with class-agnostic 4-output box regression) — simultaneously lifting the rank cap, stabilizing BN, sharing rare-class statistics across scales, and cutting Stage-2 export compute by `5×`.

### L2. `RegionProposal.background_iou_threshold.min: 0.1` starves Level 3 and Level 7 of negatives and leaves pure background unsupervised on real images
- **Severity:** Critical · **Status:** Confirmed mathematically and via controlled GB10 probe (`100.0 %` vs `0.0 %` pure-background FP rate) / Hypothesis on Open Images mAP magnitude
- **Location:** `vision_training/models/detection/target_assignment.py:320-364`; `configurations/object_detection/configuration_{small,medium,large}_model.yaml:270-292,345`
- **Mechanism:** While `min: 0.1` helped on dense 4-level unletterboxed `synthetic_hard_shapes`, on 5-level Open Images/COCO with `keep_ratio: True` and separate per-level RPN heads:
  1. Level 3 anchors (`8–16 px`, max area `256 px^2`) have `IoU <= 0.0625 < 0.1` even when fully inside any `>= 64×64` object, leaving Level 3 with **zero negative anchors** on every image lacking tiny objects.
  2. Level 7 anchors (`384–768 px`, min area `147 456 px^2`) have `IoU < 0.1` against all objects smaller than `120×120`, leaving Level 7 with **zero negatives** on most images.
  3. **100.00 %** of pure background (sky, walls, foliage) and black letterbox bars (`IoU == 0.0`) receive zero negative RPN supervision on every non-empty image, letting unsupervised Level 3/7 cells flood `"per_level"` proposals.
- **Fix:** Test `background_iou_threshold.min: 0.0` on Open Images and COCO (or enforce a minimum fraction of `IoU == 0` negatives per level).

### L3. Proposals always pool from their RPN origin level instead of canonical FPN scale assignment
- **Severity:** High · **Status:** Confirmed by static code proof / Hypothesis on mAP gain
- **Location:** `two_stage_detector.py:719-723`; `inference_detector.py:242-261`; `target_assignment.py:235-243`
- **Mechanism:** Proposals permanently keep their spawning anchor's level (`filtered_origins`) regardless of their refined box size after RPN regression. A small anchor regressed large pools from high-stride texture maps; a coarse anchor regressed small pools from stride-64 maps coarser than the object itself.
- **Fix:** Re-assign refined proposals to FPN levels by $\lfloor k_0 + \log_2(\sqrt{wh} / 224) \rfloor$ (pairs cleanly with `Detector.shared: True`).

### L4. Uncalibrated head initialization, zero warmup, no gradient clipping, full pretrained backbone LR, and Large config LR `1e-3`
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `region_proposer.py:228-240`; `detection_head.py:96-102`; `base_trainer.py:806-843,2934-2935`; `configuration_{small,medium,large}_model.yaml:65,90,95,262`
- **Mechanism:**
  1. Box regressors use default PyTorch init (`std ~0.10`, 100× larger than Faster R-CNN's `Normal(0, 0.001)` for Stage-2 and `0.01` for RPN), causing huge initial `dw/dh` predictions.
  2. Classifiers lack background prior bias (`P(bg) = 1/602 = 0.17 %` at step 0, initial CE `~6.40` on background RoIs).
  3. All 5 configs use `warmup_iterations: 0`, no gradient clipping, and `Backbone.pretrained.learning_rate_multiplier: 1.0`, exposing pretrained ImageNet weights to uncalibrated random head gradients on step 1.
  4. `configuration_large_model.yaml:65` still sets `learning_rate: 1.0e-3` while Small and Medium were lowered to `2.0e-4`.
- **Fix:** Initialize Stage-2 box regressor with `std=0.001` (RPN `0.01`), add linear warmup (`500–1 000` steps) + optional grad-norm clipping + `learning_rate_multiplier: 0.1` for pretrained backbones, and align Large's LR.

### L5. `(1, 1, 1, 1)` regression weights with `smooth_l1` `beta = 1/9` starve tight-box gradients (`mAP@0.95` ceiling)
- **Severity:** High · **Status:** Confirmed mathematically and empirically on GB10 (critical weighting discovery: naive `beta=0.0, reg_w=1.0` **hurt `-6.36` pts**, while Detectron2-scaled `beta=0.0, reg_w=0.25` gained **`+8.32` pts @0.5 / `+3.57` pts @[0.5:0.95]**!)
- **Location:** `box_operations.py:19-24`; `detection_losses.py:23,112-114,255`; `object_detection_experiment_plan.md:93,231`
- **Mechanism:** With unscaled `(1, 1, 1, 1)` deltas and `beta = 1/9 ≈ 0.111`, once a box reaches `IoU ≈ 0.85` (`|e| ≈ 0.02`), `smooth_l1_loss` enters its quadratic basin (`loss ≈ 0.0072`, ~50× smaller than classification loss, gradient shrinking linearly to `0`). In an isolated GB10 regression probe (`smooth_l1(beta=1/9)`), `(1, 1, 1, 1)` stalled at `63.67 %` (step 150) / `80.27 %` (step 300) boxes reaching `IoU >= 0.95` vs `96.19 %` / `97.95 %` for `(10, 10, 5, 5)` (corroborated on converged `Iteration_5000` `DET_..._MC35`, which hit `68.60 %` @0.75 yet only `0.52 %` @0.95).
- **GB10 Full `TwoStageDetector` Ablation (`512×512`, `shared [256, 256]`, `825 659` params, 2 000 cosine steps, `B=16`, seed 42):**
  - `DET3` (naive pure L1 `beta = 0.0, reg_w = 1.0`): **DROPPED to `20.07 %` @0.5 / `16.14 %` @0.75 / `13.91 %` @[0.5:0.95] (`-6.36` points vs `DET2`!)** — because `compute_detection_losses` divides box regression by `N_pos` (not `N_total = 128` like Detectron2), unscaled pure L1 doubled `det_reg` (`0.205` vs `0.094`) and slowed 35-class classification inside the shared FC head (`det_cls 0.437` vs `0.387`).
  - `DET2` (repo `beta = 1/9, reg_w = 1.0`): `29.03 %` @0.5 / `23.97 %` @0.75 / `20.27 %` @[0.5:0.95] (`EMA 28.25 %` / `19.66 %`, `det_cls = 0.387`).
  - **`H3` (`beta = 0.01, reg_w = 0.5`):** **`31.86 %` @0.5 (`+2.83` points) / `24.93 %` @0.75 (`+0.96` points) / `21.35 %` @[0.5:0.95] (`+1.08` points LIVE / `+1.27` points EMA)** (`det_cls = 0.349`).
  - **`H4` (`beta = 0.0, reg_w = 0.25`, matching Detectron2's `N_pos / N_total ≈ 1/4`):** **`37.35 %` @0.5 (`+8.32` points!) / `27.58 %` @0.75 (`+3.61` points!) / `23.84 %` @[0.5:0.95] (`+3.57` points LIVE / `+3.51` points EMA!)** (`det_cls = 0.350`, zero extra parameters!).
- **Fix:** Pair lowering Stage-2 `smooth_l1_loss` `beta` to `0.0` (or `0.01`) strictly with re-scaling `loss_weights.detection_regression_loss` to `0.25` (or `0.5` at `beta = 0.01`, or dividing regression by `N_total` as in Detectron2) so box gradients do not overpower `detection_classification_loss`.

### L6. Medium-severity detection learning hindrances
- **`FeatureNeck` 4:1 variance accumulation & PANet ReLU asymmetry (`feature_neck.py:111-135,155-181`, Medium, Confirmed / Hypothesis):** Unscaled top-down additions `lateral[l] + interpolate(pyramid[l+1])` grow variance `1 -> 5` from Level 7 to Level 3 (drowning Level 3's fresh lateral signal 4:1); in `path_aggregation` (used in all 3 Open Images configs), Level 3 outputs signed pre-ReLU features while Levels 4–7 output post-ReLU non-negative features.
- **Suboptimal shipped defaults (`configuration_example.yaml:100`, `configuration_{small,medium,large}_model.yaml:143,153,199`, `region_proposer.py:228-230,267`, Medium, Confirmed):** `configuration_example.yaml` leaves EMA off despite its +8.00-point benchmark gain; Open Images configs enable `random_black_out` (128×128 black squares erasing small objects while keeping their GT boxes), `random_aspect_crop` alongside `keep_ratio: True`, and `random_rotation` (±5° inflates axis-aligned GT boxes by ~17 %); `RegionProposal.forward` constructs a fresh `nn.ReLU()` module every call.

---

## Metric And Evaluation Hindrances

Should mAP or deployed precision disagree with expectations on Open Images or occluded datasets, check these evaluation behaviors.

### M1. `score_threshold: 0.05` and `maximum_detections: 100` truncate PR curves on 601-class hierarchical Open Images
- **Severity:** Medium-High · **Status:** Confirmed config & measured on GB10 (`+0.24` pts @0.5 / `+0.13` pts @[0.5:0.95] on non-hierarchical 35-class shapes; larger expected on 601-class hierarchical Open Images)
- **Location:** `configurations/object_detection/*.yaml:39-43`; `detection_trainer.py:179,621`
- **Mechanism:** Standard COCO evaluation uses `score_threshold: 0.001` (and Open Images uses `max_dets = 300`). Because single-label softmax splits probability across overlapping Open Images hierarchy classes (`Vehicle`/`Car`/`Wheel`), true detections regularly score in `[0.005, 0.05)` and are discarded before mAP integration, while `maximum_detections: 100` caps crowded scenes at ~15–20 physical objects. Measured on converged `Iteration_5000` `DET_..._MC35` (`1 500` non-hierarchical `synthetic_shapes` test images): `repo (thr=0.05, max=100)` scored `75.41 %` @0.5 / `68.60 %` @0.75 / `0.52 %` @0.95 / `55.10 %` @[0.5:0.95] (`32 487` dets) vs `thr=0.001, max=100` at `75.65 %` @0.5 (`+0.24` points) / `55.24 %` @[0.5:0.95] (`+0.13` points, `94 646` dets; `max=300` `55.24 %`, `107 094` dets).
- **Fix:** Evaluate with `score_threshold: 0.001` and `maximum_detections: 300` for Open Images (no retraining needed; test via `evaluate_checkpoint.py`).

### M2. In-sample test-set threshold calibration and identical val/test folders
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `detection_trainer.py:738-773,881-899`; `configurations/object_detection/configuration_{example,small,medium,large}_model.yaml:14-20`
- **Mechanism:** `class_thresholds.json` is calibrated and then evaluated (for `Recall @ P90 %` and confusion matrix) on the exact same test split, overfitting score gaps on rare Open Images classes and leaking test data into exported `InferenceDetector` thresholds. Shipped configs also set `validation_data_folder == test_data_folder`.
- **Fix:** Calibrate `class_thresholds.json` on a held-out calibration/validation split and score deployed precision/recall on a separate test split.

### M3. Matching rule mismatch between `mean_average_precision.py` (PASCAL VOC) and `detection_confusion.py` (COCO free-GT)
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `evaluation/detection/mean_average_precision.py:184-189,661-691` vs `evaluation/detection/detection_confusion.py:83-98`
- **Mechanism:** `mean_average_precision.py` uses the PASCAL VOC rule (checks only the single highest-IoU GT; if already matched, marks FP even when another unmatched GT exceeds `iou_threshold`), whereas `detection_confusion.py` uses COCO free-GT greedy matching. Consequently, thresholds calibrated from VOC TP/FP flags do not hit their target precision in the deployed confusion matrix, and VOC matching penalizes secondary occluded same-class detections kept by DIoU-NMS.
- **Fix:** Use consistent COCO free-GT greedy matching across both `mean_average_precision.py` and `detection_confusion.py`.

### M4. Letterbox padding inflates `image_area = S^2` in network-resolution size binning
- **Severity:** Low · **Status:** Confirmed by static code proof
- **Location:** `detection_trainer.py:809-811`; `region_recall.py:147,255`; `object_sizes.py:5-6,51-71`
- **Mechanism:** Network-resolution size binning passes `S * S` instead of the active `image_window` area, shifting objects on 16:9 photos downward by ~`25.00 %` in `side_share` compared to original-resolution reports.

---

## Performance, Throughput, And Memory Optimizations

Because two-stage detection training and 4-hour test evaluations are bottlenecked by host syncs, redundant anchor scans, and Python eval loops, these optimizations offer the largest wall-clock returns.

### P1. 34–82 blocking GPU-to-CPU syncs per training step and 100 % dead `_rearrange_predictions_by_batch`
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`torch.profiler`: `52.0` `cudaStreamSynchronize` / `34.0` `aten::nonzero` / `276.0` `aten::item` per step = `4.53 ms` out of `49.40 ms`, `9.2 %` of step time)
- **Location:** `two_stage_detector.py:518-538,613-623,719-721,948-951`; `detection_losses.py:198-210,242`; `base_trainer.py:2986,2998-2999`
- **Mechanism:**
  1. `_rearrange_predictions_by_batch` runs `B` (16–64) `torch.where` syncs and 5 `torch.stack` copies of `[B, 128, 602, 4]` **whose output is never read during training** (neither by `TwoStageDetector` nor by `InstanceSegmenter`).
  2. `_prepare_detector_inputs` masks 7 tensors with `sampled_mask` (`7` `nonzero()` syncs instead of 1); `_forward_detections` adds `L` `torch.where` syncs; `compute_region_proposal_losses` adds `5` boolean-mask syncs; `compute_detection_losses` adds `1` `torch.where` sync.
- **Fix:** Skip `_rearrange_predictions_by_batch` when `self.training` (and use `argsort + reshape` during inference), precompute `nonzero()` indices once (or return fixed `[B, K]` indices from P4), and use masked weighted loss sums instead of boolean indexing.

### P2. Wasted 1.23M-box decoding during training and wasted NMS/postprocessing during validation-loss passes
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`+1.64 ms / 0.115 GiB` wasted training decode at `B=4, P=512, C=602`; `+4.77 ms` wasted val NMS at `B=4, 512 px, 20 cls`)
- **Location:** `detection_head.py:206-208`; `two_stage_detector.py:957-971`; `instance_segmenter.py:247-250`
- **Mechanism:**
  1. `DetectionHead.predict_from_pooled_features` unconditionally decodes `box_regressions.detach()` across all `K × C` (`1 232 896` boxes, ~100 MB per step at `B=16, C=602`) even during training when nothing reads `detection_boxes`.
  2. During validation-loss passes (`eval()` + GT boxes passed), `two_stage_detector.py:957` checks `if not self.training:` instead of `if not self.training and ground_truth_bounding_boxes is None:`, running full `postprocess_detections` (and `predict_detection_masks` in INS) only to discard all results.
- **Fix:** Gate `apply_regression_predictions` on `not self.training`, and gate `postprocess_detections` / `predict_detection_masks` on `not self.training and ground_truth_bounding_boxes is None`.

### P3. `add_ground_truth_proposals` scans all 330 240 anchors every step instead of closed-form nearest-grid lookup
- **Severity:** Low (downgraded from High after GB10 timing) · **Status:** Revised on GB10 (`compile_for_gpu` already reduces `B=8, 327 360` anchors to `0.50 ms/step` and `0.006 GiB` after warmup)
- **Location:** `target_assignment.py:125-147,235-243`; `two_stage_detector.py:589-591,979-982`; `anchors.py:123-159`
- **Mechanism:** Every step, `add_ground_truth_proposals` runs chunked IoU against all 330 240 anchors purely to pick each GT box's best level, and then `batch_assign_targets_to_anchors` scans all 330 240 anchors a second time. Yet `Anchors.compute_best_iou` already proves the exact best anchor lies at the single nearest grid cell (`75` comparisons instead of `330 240` — a `4 400×`–`22 000×` reduction).
- **Fix:** Vectorize `Anchors.compute_best_iou` on GPU to assign `object_levels` in $O(G \cdot L \cdot A_{\text{cell}})$.

### P4. `sample_positive_and_negative_training_targets` sorts 5.28M anchors (~168 MB) every step to pick 256 samples
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`8.44 ms / 0.316 GiB` current vs `0.41 ms / 0.064 GiB` random draw — `20.7×` faster, saving `8.03 ms/step`)
- **Location:** `vision_training/models/detection/target_assignment.py:463-471`
- **Mechanism:** Runs full $O(A \log A)$ `torch.argsort` + `scatter_` over `B × 330 240 = 5.28M` elements (~168 MB temps) every step just to select 256 anchors per image.
- **Fix:** Replace with two `torch.topk(..., k=min(desired_total, A), dim=1)` calls on masked random keys, cutting temporary memory ~4× and producing compact `[B, 256]` index tensors directly.

### P5. Evaluation and export inference bottlenecks
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `detection_trainer.py:691-702,764-793`; `region_recall.py:217-234`; `postprocessing.py:167-244`; `detection_confusion.py:83-98`; `mean_average_precision.py:465-787`; `inference_detector.py:251-262`
- **Mechanism:**
  1. `accumulate_evaluation_batch` executes 10–12 GPU-to-CPU syncs per image (`160–768` syncs/batch); one bulk `.cpu()` transfer + vectorized level `bincount` reduces this to 1 sync/batch.
  2. `batched_distance_nms` runs `torch.equal` (GPU sync) on every Cluster-NMS iteration and 5 boolean-mask syncs per chunk.
  3. `build_deployed_confusion_matrix` runs nested Python loops over every image × detection × GT.
  4. `mean_average_precision.py` computes full cross-class `[P, G]` IoU matrices before filtering same-class pairs and loops over `36 060` `(threshold, size, class)` buckets without skipping empty buckets.
  5. Under `Detector.shared: False`, `InferenceDetector` runs all 5 `DetectionHead`s on all `B × P` proposals and masks out 4/5 of the work (`5×` wasted Stage-2 compute).
- **Fix:** Bulk-transfer eval outputs, check Cluster-NMS convergence every 4 iterations, skip empty `(size, class)` buckets in mAP, vectorize confusion matching, and adopt `Detector.shared: True`.

### P6. Unfused backbone + SE + neck (`torch.compile` / `channels_last`) and host preprocessing overhead
- **Severity:** Medium-High · **Status:** Confirmed structure / Hypothesis on exact speedup
- **Location:** `backbone.py:175-188`; `squeeze_and_excitation.py:54-61`; `coco_dataset.py:402-405`; `preprocessing.py:182-209`; `region_recall.py:55-71`
- **Mechanism:** Compiling `backbone + neck + region_proposal_heads` (keeping dynamic RoI/NMS eager) with `channels_last` fuses 486+ SE/BN/ReLU/Add kernels per step on the 81-layer Large detector. Vectorizing `preprocess_boxes` in NumPy accelerates both dataloader workers and startup `gather_object_boxes` across 1.87M Open Images training images (~14M boxes) by ~20–50× (also see [general.md P2, P4, P8](general.md#p8-single-worker-cpu-preprocessing-bottlenecks-nparray-copy-cpu-hwc-to-chw-transpose-python-loop-box-transforms-double-rle-decode)).

---

## Verified Non-Issues

In case you check these delicate areas, they were inspected and verified sound.

- `batch_assign_targets_to_anchors` chunking (`target_assignment.py:293-314`): tie-breaking and `resurrected_anchors` OR-reduction match unchunked assignment identically.
- `translate_stacked_group_suppression` ONNX `NonMaxSuppression` `[x1, y1, x2, y2]` vs `[y1, x1, y2, x2]` (`export_formats.py:284`): swapping x/y axes is an isometry leaving IoU unchanged.
- `DataAugmenter.random_90_rotation` (`augmentations.py:1585-1589`) and `random_zoom_out` (`1364-1367`): box coordinate transforms are exact.
