# Semantic Segmentation (`SEG`) Audit

If you train, evaluate, or deploy U-Net semantic segmentation models — especially on many-class imbalanced datasets like the 35-class synthetic shapes benchmark where the default recipe collapsed to background (`3.67 %`–`4.44 %` mIoU) — this report details every task-specific bug, learning hindrance, metric flaw, and performance bottleneck from a read-only code audit (`2026-11-29`) updated with idle-GPU probes and `256×256` + `384×384` real 35-class `synthetic_shapes` ablations on NVIDIA GB10 (`2026-12-03`–`2026-12-04`). Shared pipeline issues are documented in [general.md](general.md).

## Table Of Content
- [Why The 35-Class Synthetic Recipe Collapses To Background](#why-the-35-class-synthetic-recipe-collapses-to-background)
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)
- [Verified Non-Issues](#verified-non-issues)

---

## Why The 35-Class Synthetic Recipe Collapses To Background

Before reviewing individual items, understand the five code-proven mechanisms that combine to trap the 35-class synthetic segmentation recipe (`K = 36` classes, `75.00 %` background, average foreground prior `0.71 %`, `lr = 1e-3` constant Adam, `CE + Soft Dice`, no class weighting, `B1x16.2x32.2x32.2x64.2x64.2x128` + `D2x64.2x64.2x32.2x32.1x16`) in an all-background collapse:

1. **Exact stationary basin in `CE + Soft Dice` plus 36× Dice gradient vanishing ([L1]):** At the constant class-prior predictor $p_k(i) = q_k$ (`argmax = 0` everywhere, `mIoU ≈ 2.08 %`), both $\partial L_{\text{CE}} / \partial b_k = 0$ and $\partial L_{\text{Dice}} / \partial b_k = 0$ identically for all $k$. On rare foreground pixels, Dice's $1/T_c$ area boost cancels against the softmax Jacobian $q_c(1 - q_c) \approx T_c/N$, leaving foreground Soft Dice gradients **36× weaker than unweighted CE**. Meanwhile at uniform initialization ($p_k = 1/36$), background Dice gradient is **23× larger** than foreground Dice gradient, driving logits straight into the background trap.
2. **Severe final-decoder rank bottleneck (`16 < 36` classes) ([L2]):** Decoder level `"1"` outputs only `16` channels from a single 3×3 convolution directly into `nn.Conv2d(16, 36, 1)`.
3. **Zero residual shortcuts across the entire decoder and 4 of 6 backbone blocks ([L3]):** `ConvolutionBlock` has no 1×1 projection shortcut, so every 2-layer channel-changing block gets zero shortcuts.
4. **No deep supervision, no warmup, no gradient clipping, and `backbone_lr_mult = 1.0` at `lr = 1e-3` ([L4]):** Step-1 random decoder gradients hit a 19-conv non-residual U-Net (and any pretrained backbone) at full learning rate.
5. **Unnormalized/unactivated upsampling concatenated with post-BN+ReLU+SE skips, plus receptive field `282 px` smaller than maximum `410 px` shapes ([L5], [L6]).**

**GB10 Empirical Verification (`256×256`, 1 200 steps & `384×384`, 2 500 steps on real 36-class `synthetic_shapes`, `B=16`, AdamW `1e-3`):**
- **`256×256` (`2 000` train / `200` val, 1 200 steps):** repo default stalled at **`0.55 %` foreground mIoU** (`2.94 %` all-class, `9/35` classes active); dropping Soft Dice + widening `"1"` to `64` ch + deep supervision + warmup + `SE=False` jumped **`9.9×` to `5.44 %` fg mIoU**; adding dampened $\sqrt{N/(K \cdot N_c)}$ class weights ([L6]) jumped **`21.9×` to `12.07 %` fg mIoU** (`32/35` classes active), whereas uncapped repo `"balanced"` degraded to `5.40 %` fg mIoU and collapsed `binary_fg_IoU` to `40.86 %`.
- **`384×384` full ladder (`4 000` train / `200` val, 2 500 cosine steps, `B=16`):**
  - `B1` repo default (`16` ch + `CE + Soft Dice` + `SE=True`, `784 964` params): **`1.02 %` fg mIoU** (`3.63 %` all-mIoU, `85.33 %` binary fg IoU, `14/35` classes active).
  - `B2` (`64` ch + `CE` + sqrt-balanced + DS + bilinear + `SE=False`, **fewer params `772 884`**): **`26.84 %` fg mIoU (`+25.82` points)**, `28.79 %` all-mIoU, `91.11 %` binary fg IoU, **`35/35` classes active**.
  - `B3` (`B2` + `1×1` projection shortcuts [L3] + BN after upsampling [L5], `810 708` params): **`29.74 %` fg mIoU (`+2.90` points over `B2`)**, `31.60 %` all-mIoU, `90.52 %` binary fg IoU, `35/35` classes.
  - **`B4` (`B3` + `0.5×` foreground-only Log-Dice [L1], `810 708` params):** **`30.95 %` fg mIoU (`+29.93` points / `30.3×` over `B1`, `+1.21` points over `B3`), `32.80 %` all-mIoU, `92.99 %` binary fg IoU (`+2.47` points over `B3`), `35/35` classes active**.

---

## Priority Overview

To prioritize fixes quickly, this table lists the highest-impact semantic segmentation findings.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| L1 | Learning | Critical | Confirmed (GB10) | `losses/segmentation_losses.py:14-88`, `configuration_synthetic_shapes.yaml:294-307` | All-background stationary basin in `CE + Soft Dice`; `384 px` 36-class ablation jumped `1.02 % -> 26.84 % -> 30.95 %` fg mIoU (`30.3×`, `+1.21` pts from fg-only Log-Dice) |
| L2 | Learning | Critical | Confirmed (GB10) | `configuration_synthetic_shapes.yaml:263`, `configuration_example.yaml:263`, `semantic_segmenter.py:73-76` | Final decoder level outputs only `16` (or `32`) channels into a 36-class 1×1 classifier after a single 3×3 conv |
| P1 | Performance / Memory | Critical | Confirmed (GB10) | `losses/segmentation_losses.py:76-88` | `compute_dice_loss` takes `92.66 ms / 1.846 GiB` (`B=8, K=36, 512 px`) vs `39.61 ms / 1.281 GiB` gather/scatter Dice (**`2.34×` faster**, `-30.6 %` VRAM, zero syncs) |
| P2 | Performance | Critical | Confirmed | `segmentation_trainer.py:342-348`, `segmentation_metrics.py:38-40,129-149` | Per-step `compute_batch_metrics` runs boolean-mask syncs and 5 `.tolist()` syncs while discarding per-class lists |
| B1 | Bug | High | Confirmed | `losses/segmentation_losses.py:38-53` | `compute_segmentation_cross_entropy` denominator ignores `label_smoothing` weight shift (11.4× background distortion under balanced weights) |
| B2 | Bug | High | Confirmed | `models/segmentation/sliding_window.py:28-31` | `compute_tile_starts` emits 1-pixel-shifted duplicate tiles (e.g. `[0, 384, 385]`), wasting up to 2.25× compute and doubling right/bottom overlap weight |
| L3 | Learning | High | Confirmed (GB10) | `convolution_block.py:163-165`, `segmentation_decoder.py:97-105` | Zero residual shortcuts in 2-layer decoder levels and 4/6 backbone blocks; adding 1×1 projection shortcuts + upsample BN (`B3`) added **`+2.90` points fg mIoU** (`26.84 % -> 29.74 %` @ `384 px`) |
| L4 | Learning | High | Confirmed (GB10) | `configuration_{example,synthetic_shapes}.yaml:60,77-96,249,278` | Deep supervision off, zero warmup, constant Adam, EMA off, and pretrained `backbone_lr_mult: 1.0` |
| M1 | Metric / Eval | High | Confirmed | `segmentation_metrics.py:140-143`, `boundary_metrics.py:42,97-99`, `segmentation_trainer.py:594` | Headline `Mean IoU` and `Mean Boundary IoU/F1` include background class 0 (masking foreground collapse and rewarding wrong-class silhouettes) |
| P3 | Performance / Memory | High | Confirmed (GB10) | `segmentation_losses.py:49,76,111-134`, `semantic_segmenter.py:168-176` | Lovász measured `204.76 ms/step` at `B=4, K=36, 512 px` (`>400 ms` at `B=8`); Focal CE, Dice, and Lovász recompute softmax up to 3× |
| P4 | Performance | Low | Refuted (GB10) | `boundary_metrics.py:42-61`, `mask_morphology.py:28-29` | Separable 1D `max_pool2d` gave `0.98×` (`112.82` vs `111.04 ms`) and `5.4×` more VRAM on GB10 at `tol=4`; keep simple 2D loop unless compiled |
| P5 | Performance | High | Confirmed (GB10) | `segmentation_metrics.py:92-105` | `compute_pixel_score_histograms` runs `1.48×` slower (`86.01 ms` vs `58.10 ms` at `B=8, K=36, 512 px`) on 90 %-bg skewed probabilities due to bin-0 `atomicAdd` contention |

---

## Bugs

In order to keep training losses, tiled inference, evaluation samples, and exports mathematically consistent, fix these verified bugs first. (Also see [general.md B1](general.md#b1-rotate_on_device-bilinear-fill-double-attenuates-border-pixels-and-corrupts-non-zero-fills) for the rotated-image dark border halo along valid/ignored mask edges.)

### B1. Broken normalization in `compute_segmentation_cross_entropy` when `label_smoothing > 0` and `class_weights` are non-uniform
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/losses/segmentation_losses.py:38-53`
- **Mechanism:** `F.cross_entropy(..., weight=class_weights, label_smoothing=ε, reduction="none")` assigns pixel $i$ effective weight $(1 - \varepsilon) w_{y_i} + (\varepsilon / K) \sum_c w_c$. Line 45 instead computes `pixel_weights = class_weights[target_classes] * labelled_pixels` and line 53 divides by `pixel_weights.sum()`. Under `balanced` weights on `75.00 %` background (`w[0] ≈ 0.037`, `mean(w) ≈ 3.9`), `label_smoothing = 0.1` inflates every background pixel's effective weight by **11.4×**, shifting loss mass back onto background and mismatching `F.cross_entropy(..., reduction="mean")`. When `focal_gamma > 0` as well, line 51 also scales off-class smoothing terms by $(1 - p_{y_i})^\gamma$.
- **Fix:** Normalize by `((1 - label_smoothing) * class_weights[target_classes] + label_smoothing * class_weights.mean()) * labelled_pixels` (or match PyTorch's exact weighted smoothing denominator).

### B2. `compute_tile_starts` emits 1-pixel-shifted duplicate tiles and asymmetric overlap weights
- **Severity:** Medium-High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/models/segmentation/sliding_window.py:28-31,76-77`
- **Mechanism:** `range(0, length - tile_size, tile_size - overlap)` + `[length - tile_size]` produces `[0, 384, 385]` whenever `length = 897, tile_size = 512, overlap = 128` (`step = 384`). In 2D (`897×897`), this evaluates **9 tiles instead of 4** (`2.25×` compute) and weights right/bottom tiles twice as heavily as left/top tiles inside overlaps, creating asymmetric seam artifacts.
- **Fix:** Space `n_tiles = math.ceil((length - tile_size) / step) + 1` starts uniformly across `[0, length - tile_size]`.

### B3. Medium and low-severity semantic segmentation bugs
- **Stale `class_pixel_counts.json` cache (`segmentation_trainer.py:150-160`, Medium, Confirmed):** Cache key checks only folder, image count, label mode, and mapping — not `labels_sha256` or mask timestamps — so regenerating a dataset in place or resuming with `allow_data_change_on_resume: True` silently reuses stale `balanced` weights.
- **`InferenceSegmenter` train-mode crash & `argmax` parity (`inference_segmenter.py:50-51`, `semantic_segmenter.py:116-117`, `segmentation_trainer.py:421`, Medium, Confirmed):** Calling `InferenceSegmenter.forward` without `.eval()` raises `KeyError: 'class_probabilities'`; `InferenceSegmenter` takes `argmax(logits)` while evaluation takes `argmax(probabilities)`, which can diverge on FP16 softmax ties.
- **Duplicate `sample_identifier` rows in `export_parity.py` for tiled segmentation (`export_parity.py:459-460,522-531`, Medium, Confirmed):** Records every tile batch as a separate sample with the same `sample_identifier`, inflating sample counts and writing duplicate rows to `parity_samples.csv`.
- **`build_sample_image` half-pixel shift and `original_resolution` mismatch (`segmentation_trainer.py:470-490`, Low-Medium, Confirmed):** Uses `cv2.INTER_NEAREST` instead of `cv2.INTER_NEAREST_EXACT` for display masks, and renders/captions network-resolution masks even when `original_resolution: True`.
- **Training loader `drop_last=False` (`loaders.py:423`, Low, Confirmed):** A 1-image trailing epoch batch corrupts `BatchNorm2d` stats and produces noisy single-image batch Dice loss.

---

## Learning Hindrances

To unblock 35-class segmentation and improve convergence across all multi-class dense masks, target these architectural and loss bottlenecks.

### L1. Exact background-collapse stationary basin in `CE + Soft Dice` and `1/K` Soft Dice gradient vanishing
- **Severity:** Critical · **Status:** Confirmed by static mathematical proof and real 36-class GB10 ablations (`256 px`: `0.55 % -> 12.07 %`; `384 px`: `1.02 % -> 26.84 % -> 30.95 %` fg mIoU)
- **Location:** `vision_training/losses/segmentation_losses.py:14-88`; `configurations/semantic_segmentation/configuration_synthetic_shapes.yaml:294-307`
- **Mechanism:** At the all-background prior predictor $p_k = q_k$, $\sum_i \partial \text{Dice}_k / \partial p_k(i) = 1/2$ identically for all $k$, so chaining through the softmax Jacobian yields $\partial L_{\text{Dice}} / \partial b_m = 0$ alongside $\partial L_{\text{CE}} / \partial b_m = 0$ for any positive loss weights. Moreover, on rare foreground pixels, $1/T_c$ cancels against $q_c(1 - q_c) \approx T_c/N$, leaving Soft Dice gradients **36× weaker than unweighted CE**. On `384×384` (`B4` vs `B3`), adding `0.5×` foreground-only **Log-Dice** (`-log(Dice + eps)`, excluding class 0) on top of the stabilized U-Net added another **`+1.21` points fg mIoU** (`29.74 % -> 30.95 %`) and **`+2.47` points binary fg IoU** (`90.52 % -> 92.99 %`).
- **Fix:** Enable `focal_gamma: 2.0` (15.8× relative foreground boost at `q_0 = 0.75`), add a foreground-only **Log-Dice** (`-log(Dice + eps)`) or **Focal-Tversky** option (preserving the $1/T_c$ boost after softmax), exclude background class 0 from Dice (standard in nnU-Net), and pair with dampened class weighting ([L6](#l6-additional-medium-severity-segmentation-learning-hindrances)).

### L2. Severe final-decoder channel bottleneck (`16` or `32` channels into `36+` classes)
- **Severity:** Critical · **Status:** Confirmed statically and in real 35-class GB10 ablation (see summary above)
- **Location:** `configuration_synthetic_shapes.yaml:263`; `configuration_example.yaml:263`; `semantic_segmenter.py:73-76`
- **Mechanism:** Decoder level `"1": [1, 16]` forces 36 classes (including 15 filled/hollow pairs) through a 16-dimensional linear subspace after a single 3×3 convolution fusing raw stride-1 skips. Even `configuration_example.yaml` uses `[1, 32]`.
- **Fix:** Widen decoder level `"1"` to at least `[2, 64]` (generally `[2, max(64, 2 * K)]`).

### L3. Zero residual shortcuts in every 2-layer decoder block and 4 of 6 backbone blocks
- **Severity:** High · **Status:** Confirmed statically and empirically on GB10 (`B3` added `+2.90` points fg mIoU over `B2` at `384 px` when paired with upsample BN)
- **Location:** `convolution_block.py:163-165,342-344`; `segmentation_decoder.py:97-105`; `configuration_synthetic_shapes.yaml:198-205,257-271`
- **Mechanism:** Every decoder level concatenates `skip_channels + level_channels > level_channels`, so `residual_parity = 1` produces **0 residual shortcuts** in every 2-layer decoder level even when `residual_nets: True`, and 0 shortcuts in Backbone blocks 1, 2, 4, and 6 (see [general.md L3](general.md#l3-no-11-projection-shortcuts-in-convolutionblock)). Adding 1×1 projection shortcuts across backbone and decoder blocks plus BN+ReLU after upsampling (`B3` vs `B2` at `384×384`, 2 500 steps) lifted fg mIoU from **`26.84 %` to `29.74 %` (`+2.90` points)** and all-class mIoU from `28.79 %` to `31.60 %`.
- **Fix:** Add optional 1×1 projection shortcuts in `ConvolutionBlock` when `input_channels != output_channels`.

### L4. Default recipe omits deep supervision, LR warmup, schedule decay, EMA, gradient clipping, and pretrained backbone LR scaling
- **Severity:** High · **Status:** Confirmed statically and empirically on GB10 (`B2` jumped `+25.82` points fg mIoU over `B1` at `384 px`)
- **Location:** `configuration_{example,synthetic_shapes}.yaml:60,77-96,249,278`; `base_trainer.py:946-969`
- **Mechanism:** `deep_supervision_weights: {}` leaves a 19-conv unshortcutted U-Net without intermediate gradient paths; `warmup_iterations: 0`, constant Adam `1e-3`, EMA off, and `Backbone.pretrained.learning_rate_multiplier: 1.0` overwrite pretrained features on step 1.
- **Fix:** Enable `deep_supervision_weights` (e.g. `{"5": 0.1, "4": 0.2, "3": 0.3, "2": 0.4}`), 200+ warmup iterations, AdamW + cosine decay, EMA, and `learning_rate_multiplier: 0.1` for pretrained backbones.

### L5. Unnormalized/unactivated upsampling concatenation, checkerboard `ConvTranspose2d`, and SE background dominance
- **Severity:** Medium-High · **Status:** Confirmed statically and empirically on GB10 (combined `B3` added `+2.90` points fg mIoU over `B2` at `384 px`)
- **Location:** `segmentation_decoder.py:86-95,132-142`; `squeeze_and_excitation.py:54-61`; `configuration_synthetic_shapes.yaml:234,254`
- **Mechanism:** Upsampling layers have no BN or ReLU before concatenating with strictly non-negative post-BN+ReLU+SE skips; default `transposed` upsampling introduces checkerboard artifacts; per-layer SE (`sigmoid ≈ 0.5`) attenuates non-residual blocks and is dominated by `75.00 %` textured background pixels in global average pooling.
- **Fix:** Add BN + ReLU after upsampling, default to `bilinear`, and test `squeeze_and_excite: False` on dense small-object segmentation.

### L6. Additional medium-severity segmentation learning hindrances
- **Uncapped `"balanced"` class weights (`classification_losses.py:96-109`, `segmentation_checks.py:190-194`, Medium-High, Confirmed on GB10):** Only `"none"` or uncapped $N / (K \cdot N_c)$ exist, giving 105×–1 500× weight ratios on rare classes. Confirmed on real 35-class `synthetic_shapes` (`256×256`, 1 200 steps): uncapped `"balanced"` over-predicted foreground (`39.04 %` bg vs `75.2 %` true, `40.86 %` binary FG IoU, `5.40 %` fg mIoU), whereas dampened $\sqrt{N / (K \cdot N_c)}$ weights kept `85.01 %` binary FG IoU and reached **`12.07 %` fg mIoU (`2.2×` higher than both unweighted CE and uncapped balanced)**. Add dampened weighting (square-root or ENet $1 / \ln(1.02 + f_c)$).
- **Backbone receptive field `282 px` < `410 px` max shape size (`backbone.py:322-362`, `configuration_synthetic_shapes.yaml:198-209`, Medium, Confirmed):** With `last_max_pooling: False`, interior pixels of large hollow vs filled shapes cannot see opposite borders; enable `last_max_pooling: True` or a dilated/ASPP bottleneck.
- **Shared optimizer/BN issues (`base_trainer.py:806-843`, `segmentation_decoder.py:99`, Medium):** See [general.md L1 & L2](general.md#l1-global-weight_decay-is-applied-to-normalization-layers-biases-and-embeddings).

---

## Metric And Evaluation Hindrances

Whenever segmentation mIoU or boundary scores appear inflated or inconsistent across splits, inspect these metric behaviors.

### M1. Headline `Mean IoU` and `Mean Boundary IoU/F1` include background class 0
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `segmentation_metrics.py:140-143`; `boundary_metrics.py:42,97-99`; `segmentation_trainer.py:521-525,594`
- **Mechanism:** Including class 0 lets an all-background collapsed binary model (`95.00 %` background) score `47.50 %` Mean IoU. In boundary metrics, class 0's contour is the outer silhouette of all foreground objects combined, so predicting completely wrong foreground classes still yields ~`100.00 %` class-0 Boundary IoU/F1 (and double-counts the exact same contour in binary segmentation).
- **Fix:** Report `Mean Foreground IoU` and foreground-only `Boundary IoU/F1` alongside all-class averages.

### M2. Medium and low-severity segmentation metric hindrances
- **Uniform tile blending & post-softmax averaging (`sliding_window.py:69,75-80`, Medium, Confirmed / Hypothesis):** `tile_counts += 1.0` weights zero-padded tile edges equally to well-contextualized neighbor tile interiors and averages probabilities instead of logits. Use a 2D Hann/Gaussian weight window and average logits before softmax.
- **Fixed-pixel $L_\infty$ boundary tolerance & unpenalized hallucinated classes (`boundary_metrics.py:47-55,97-103`, `mask_morphology.py:28-29`, Medium, Confirmed):** Fixed `boundary_tolerance: 2` pixels swallows entire thin strokes (`<= 4 px`) while being overly strict at 4K `original_resolution`; `scored_classes = true_edges > 0` excludes hallucinated absent classes (unlike `Mean IoU`, which penalizes `union > 0`).
- **Per-batch `mean_iou` averaging bias (`segmentation_trainer.py:342-348`, Low-Medium, Confirmed):** Averaging mini-batch `mean_iou` over `information_dump` steps drifts from dataset-level `Mean IoU` when rare classes are absent in individual batches.

---

## Performance, Throughput, And Memory Optimizations

To eliminate multi-gigabyte VRAM spikes and per-step host stalls during semantic segmentation training and evaluation, apply these optimizations.

### P1. Per-step GPU-to-CPU syncs and excessive VRAM in `compute_dice_loss`
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`92.66 ms / 1.846 GiB` current vs `39.61 ms / 1.281 GiB` gather/scatter Dice at `B=8, K=36, 512×512` BF16 — **`2.34×` faster**, `-30.6 %` VRAM, `1e-7` max diff)
- **Location:** `vision_training/losses/segmentation_losses.py:76-88`
- **Mechanism:**
  1. `if not bool(present_classes.any()):` (`line 85`) and boolean indexing `intersections[present_classes]` (`line 87`) trigger **2 GPU-to-CPU syncs** on every training step and every deep supervision head.
  2. `F.one_hot(masks.clamp(min=0), K)` allocates a `[B, H, W, K]` `int64` tensor (`2.42 GiB` at `B=32, K=36, 512×512`, scaling linearly with `B` and `K`). Measured on GB10 (`B=8, K=36, 512×512` BF16 forward+backward), eliminating `F.one_hot` via `gather` + `scatter_add_` cuts runtime from **`92.66 ms -> 39.61 ms` (`-53.05 ms/step`, `2.34×` faster)** and peak VRAM from **`1.846 GiB -> 1.281 GiB` (`-30.6 %`)** while matching numerically within `1e-7`.
- **Fix:** Replace `one_hot` with `probabilities.gather(1, target_classes.unsqueeze(1))` + `scatter_add_`, and compute the present-class mean branchlessly (`((1.0 - dice) * present).sum() / present.sum().clamp(min=1.0)`) — zero syncs and ~5–6× lower peak VRAM.

### P2. Multiple GPU-to-CPU syncs every step in `SegmentationTrainer.compute_batch_metrics`
- **Severity:** Critical · **Status:** Confirmed by static code proof / Hypothesis on exact speedup
- **Location:** `segmentation_trainer.py:342-348`; `segmentation_metrics.py:38-40,129-149`
- **Mechanism:** Runs boolean-mask gathers (`nonzero()` syncs) in `compute_pixel_confusion_matrix` plus `averaged_classes.any()`, `float(...)`, and 5 `.tolist()` syncs in `compute_segmentation_metrics` on every step, throwing away all per-class lists afterward.
- **Fix:** Map ignored pixels to a dummy bin `K * K` in `torch.bincount(..., minlength=K*K + 1)[:K*K]` (zero syncs), and add a tensor-only batch-metric helper returning 0-D GPU scalars.

### P3. Lovász-Softmax `K`-sort autograd overhead and 3× redundant `[B, K, H, W]` softmaxes
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`204.76 ms/step` and `1.325 GiB` at `B=4, K=36, 512×512` BF16 — `>400 ms/step` at `B=8`)
- **Location:** `segmentation_losses.py:49,76,111-134`; `semantic_segmenter.py:168-176`
- **Mechanism:** `compute_lovasz_softmax_loss` boolean-indexes labelled pixels and runs `K` full-batch sorts over 4M–8M pixels, retaining ~3+ GiB of sort/error autograd buffers; meanwhile Focal CE, Dice, and Lovász each recompute `torch.softmax(class_logits.float(), dim=1)` separately.
- **Fix:** Compute softmax once in `compute_mask_losses` and share it across active losses (and derive `p_t = exp(-ce)` for Focal CE when `label_smoothing == 0`).

### P4. Unvectorized per-class loop and non-separable 2D pooling in `compute_boundary_counts`
- **Severity:** Low (downgraded from High after GB10 timing) · **Status:** Refuted as a separable-1D speedup on GB10 (`111.04 ms / 0.149 GiB` current 2D loop vs `112.82 ms / 0.802 GiB` chunked separable 1D at `B=8, K=36, 512×512, tol=4` — `0.98×`)
- **Location:** `boundary_metrics.py:42-61`; `mask_morphology.py:28-29`
- **Mechanism:** Loops in Python over all `K` classes, launching ~720 GPU kernels per eval batch (`K=36`) and running $O(r^2)$ 2D `max_pool2d(2r+1)`. However, on GB10 at `tolerance = 4` (`9×9`), two separable 1D passes double memory-bandwidth traffic and use `5.4×` more VRAM (`0.802` vs `0.149 GiB`) with zero speedup (`112.82` vs `111.04 ms`). Only worthwhile if fused into a single Triton/`torch.compile` kernel or at much larger tolerances.
- **Fix:** Leave the simple 2D loop as-is unless fused with `@torch.compile` or used with large tolerances (`tolerance >= 8`).

### P5. GPU bin-0 `atomicAdd` contention and `K` mask gathers in `compute_pixel_score_histograms`
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`86.01 ms` on 90 %-background skewed probabilities vs `58.10 ms` on uniform probabilities at `B=8, K=36, 512×512` — **`1.48×` slowdown / `+27.91 ms`** pure bin-0 contention)
- **Location:** `vision_training/evaluation/segmentation/segmentation_metrics.py:92-105`
- **Mechanism:** Loops `K` times doing boolean mask gathers (`nonzero()` syncs) and `torch.bincount(..., minlength=20000)` on GPU where >`97.00 %` of pixels have `p_c ≈ 0`, serializing millions of CUDA threads onto bin 0.

### P6. Medium-high and medium segmentation optimizations
- **Deep supervision upsamples logits to full resolution before losses (`semantic_segmenter.py:131-136`, Medium-High, Confirmed on GB10):** Multiplies loss VRAM and compute by 5× when 4 auxiliary levels are active (measured **`+78 %`** wall time on 1 200 `256×256` steps: `185.8 s` vs `104.3 s` even with `SE=False`); downsampling the GT mask to `(H_l, W_l)` (at least for stride 4/8/16 heads) cuts auxiliary loss cost ~20×.
- **Single-threaded `count_class_pixels()` (`segmentation_dataset.py:296-303`, Medium, Confirmed):** Reads every PNG mask sequentially; `ThreadPoolExecutor` (OpenCV releases the GIL) speeds startup ~8–12×.
- **Synchronous disk reads & large `[K, H_orig, W_orig]` GPU tensors under `original_resolution: True` (`segmentation_trainer.py:403-420`, Medium, Confirmed):** Reads original masks on the main process while GPU idles and allocates ~864 MiB–3.6 GiB per high-res image on GPU.
- **Tiled `probability_sums` peak VRAM (`sliding_window.py:72-77`, Medium, Confirmed):** Allocates full float32 `[K, H_pad, W_pad]` on GPU (`2.4 GiB` for a 4096×4096 image at `K=36`).
- **Shared optimizations:** `fused=True` optimizers, `channels_last`, `torch.compile`, and sync-free metric accumulation ([general.md P1 & P4](general.md#p1-per-iteration-gpu-to-cpu-sync-stalls-item-and-per-step-tensorboard-writes)).

---

## Verified Non-Issues

In case you check these common segmentation pitfalls, they were verified clean in the codebase.

- Mask resizing and geometric augmentations use `INTER_NEAREST_EXACT` and fill uncovered pixels with `IGNORED_MASK_VALUE` / `IGNORED_LABEL_INDEX = -100` (`preprocessing.py:148-157`, `segmentation_dataset.py:193-242`, `augmentations.py:89,1322-1548`).
- `compute_pixel_confusion_matrix` accumulates strictly in `torch.int64` (`segmentation_metrics.py:38-40`).
- `mask_morphology.py` runs on GPU via `F.max_pool2d` and excludes ignored pixels and borders.
- `sliding_window.py:65-69` already batches tiles up to `tiles_per_batch`.
