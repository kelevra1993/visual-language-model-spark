# Self-Supervised Learning (`SSL`) Audit

If you pretrain backbones with SimCLR or Barlow Twins (`self_supervised`), evaluate representations with k-NN and Effective Rank, or transfer SSL backbones into downstream tasks, this report covers every SSL-specific bug, learning hindrance, metric flaw, and performance bottleneck from a read-only code audit (`2026-11-29`) updated with idle-GPU probes, converged-checkpoint checks, and 8 000-step real `synthetic_shapes` ablations on NVIDIA GB10 (`2026-12-03`–`2026-12-04`). Shared pipeline issues live in [general.md](general.md).

## Table Of Content
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)
- [Verified Non-Issues](#verified-non-issues)

---

## Priority Overview

Before reading the detailed findings, use this table to triage the highest-impact SSL items.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| L1 | Learning | Critical | Confirmed (GB10) | `configurations/self_supervised/configuration_example.yaml:98-100,129`, `preprocessing.py:142-155`, `augmentations.py:1192-1248` | `keep_ratio: True` + post-resize `random_crop` fills `25.82–52.66 %` of views with black bars; inside-window crop gained **`+4.00` pts k-NN / `+4.45` pts linear** (`28.67 %` vs `24.67 %`) on `2:1` letterboxed shapes |
| L2 | Learning | High (revised) | Nuanced / Fix Revised (GB10) | `losses/self_supervised_losses.py:124-130`, `configurations/self_supervised/*.yaml:20,258,272` | Unscaled `w=0.005` confirmed, **but shrinking `D: 2048 -> 256` HURT `-3.06` pts k-NN** (`25.50 %` vs `28.56 %`) on 8 000-step real shapes (`B=128`); keep wide `D` and scale `w` instead |
| L3 | Learning | Critical | Confirmed / Hypothesis | `configuration_counted_shapes_{simclr,barlow_twins}.yaml:138-147,190,255,258` | Pairs `global_pooling: "flatten"` with flips/rotations (`75.00 %` flipped pairs), `random_black_out` (zeroing `35.00 %` of View 2 and corrupting shape counts), and a projector 40–115× larger than the backbone |
| P1 | Performance | Critical | Confirmed (GB10) | `data/augmentations.py:826-841,292-319,452-462,601-639,1760-2129`, `self_supervised_trainer.py:364` | `create_views` takes `185.26 ms` (`B=128`) and `388.03 ms` (`B=256`) on GB10 — **`7.1–8.1×` slower** than batched GPU (`26.13 / 48.06 ms`) |
| P2 | Performance | High (projector-dependent) | Confirmed (GB10) | `self_supervised_trainer.py:213-214,367-377,421,585-586`, `self_supervised_model.py:75-101` | Eval runs unused `projection_head`: `+0.59 %` on compact `[512, 128]` (`Iteration_20000`), scales sharply on 8.5M–12.6M `[2048, 2048, 2048]` Barlow Twins projectors |
| B1 | Bug | High | Confirmed | `models/model_transfer.py:63,223-240,263-267` | `compare_backbone_architectures` refuses equal-depth SSL-to-downstream transfer when only parameter-free `last_max_pooling` differs (while allowing unequal-depth transfer) |
| L4 | Learning | High | Confirmed | `configurations/self_supervised/configuration_example.yaml:200-207,255,258` | ImageNet-22k template squeezes 21 841 classes through a flat 64-channel (`F = 64`) backbone expanded 32× into a 21× larger `[2048, 2048, 2048]` projector |
| L5 | Learning | High | Confirmed / Hypothesis | `configurations/self_supervised/*.yaml:74-93`, `base_trainer.py:806-843` | All 4 SSL configs use constant Adam with zero warmup, zero weight decay, and EMA off; enabling WD decays BN/LN/biases |
| L6 | Learning | Medium (revised) | Output BN Refuted on `D=128` (GB10) | `projection_head.py:78-84`, `augmentations.py:82,173-183,1991-1994` | Adding SimCLR output `BN(affine=False)` **hurt `-2.06` pts k-NN / `-2.00` pts linear** (`34.33 %` vs `36.39 %`) at `D=128`; darkened BN skew and fixed `9×9, sigma=2.5` blur still apply |
| L7 | Learning | High | Confirmed | `grouped_batch_sampler.py:66-73,101-134`, `self_supervised_checks.py:114-153`, `loaders.py:346,355` | `GroupedBatchSampler` is unchecked against Barlow Twins (breaks i.i.d. correlation), swings BN stats, allows same-block duplicates, sidelines small groups, and mismatches val vs train loss |
| M1 | Metric / Eval | High | Confirmed | `configuration_example.yaml:42,45`, `representation_metrics.py:102-106` | Sets `number_neighbours: 20 > number_reference_images_per_class: 10`, forcing $\ge 50.00 \%$ of k-NN voters to be wrong classes even for a perfect encoder |
| M2 | Metric / Eval | Medium (revised) | Nuanced (GB10) | `self_supervised_model.py:86-87`, `representation_metrics.py:90-91`, `inference_encoder.py:46` | Mean-centering gained **`+1.00` to `+1.89` pts** on all four 8 000-step runs, but was **`-0.06` to `-0.78` pts** on converged 20k-step `SE=True` `Iteration_20000`; offer as optional toggle |
| P3 | Performance | High | Confirmed / Hypothesis | `self_supervised_trainer.py:214,421,500-519`, `representation_metrics.py:90-107,129-133` | k-NN search over 218k references and float64 full `[N, F]` SVD (`Effective Rank`) both execute on CPU instead of GPU (with thin QR) |
| P4 | Performance | High | Confirmed | `representation_metrics.py:48-59`, `grouped_batch_sampler.py:170-198`, `base_trainer.py:3016-3024` | `select_reference_samples` re-materializes all 14.1M dicts in RAM; `build_grouped_batch_sampler` unpickles 6×; EMA eval decodes 237k JPEGs twice |

---

## Bugs

In order to unblock equal-depth SSL backbone transfer, eliminate dead parameters, and prevent silent sample loss or 115× TorchScript export bloat, fix these verified bugs first.

### B1. `model_transfer.py` refuses equal-depth backbone transfer when only `last_max_pooling` differs
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/models/model_transfer.py:63,223-240,263-267`
- **Mechanism:** `ARCHITECTURE_BACKBONE_KEYS` includes `"last_max_pooling"`, and `compare_backbone_architectures` only exempts it when `count_shared_backbone_blocks(...) is not None` — which returns `None` whenever source and target have the **same** number of blocks. Transferring a 6-block SSL backbone (`last_max_pooling: False`) into a 6-block downstream model with `last_max_pooling: True` therefore raises `ValueError`, even though `MaxPool2d` has zero weights and transferring into a 5-block or 7-block model succeeds.
- **Fix:** Remove `"last_max_pooling"` from `ARCHITECTURE_BACKBONE_KEYS` unconditionally.

### B2. Dead `embedding_layer.bias` under Barlow Twins and redundant linear biases before BatchNorm
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `models/self_supervised/projection_head.py:82-83`; `losses/self_supervised_losses.py:88-92`; `models/components/fully_connected_block.py:94-101`
- **Mechanism:** `compute_feature_cross_correlation` subtracts the batch mean from every feature dimension, algebraically cancelling `embedding_layer.bias` (2 048 dead weights + Adam states receiving exact `0.0` gradient every step). Likewise, hidden `nn.Linear(..., bias=True)` before `FeatureBatchNormalization` holds 4 096 redundant biases.
- **Fix:** Set `bias=False` on `embedding_layer` under Barlow Twins (and before BatchNorm in `build_fully_connected_block`).

### B3. Medium and low-severity SSL bugs
- **`ClassificationDataset` drops merged single-class multi-label samples in SSL mode (`classification_dataset.py:81-98`, Medium, Confirmed):** Line 87 builds `class_indices` without `set(...)` deduplication before checking `len(class_indices) != 1`, silently dropping samples whose two raw categories merge to one mapped class from k-NN reference/test evaluation.
- **`InferenceEncoder` bundles the unused `projection_head` into TorchScript exports (`inference_encoder.py:31,46`, `export_formats.py:249-251,346`, Low-Medium, Confirmed):** Stores `self.model = model` instead of `self.backbone` + `self.global_pooling`, bloating TorchScript `.pt` files **22×–115×** (`51 MB` vs `0.44 MB` on Barlow Twins counted shapes).
- **`random_noise` leaves pixels unclamped before downstream blur/haze (`augmentations.py:62-67,1876-1878`, Low, Confirmed):** Negative noise values (`-90` on black letterbox borders) bleed unclamped into `gray_scale_augment`, `random_blur`, `random_motion_blur`, and `random_haze`.

---

## Learning Hindrances

Whenever SSL representations fail to transfer cleanly, collapse dimensionally, or exploit dataset shortcuts, address these structural issues.

### L1. `keep_ratio: True` + post-resize `random_crop` leaks aspect ratio, fills `26–53 %` of views with black bars, and double-resamples pixels
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (black-bar share `25.82–52.66 %`; **`+4.00` pts k-NN / `+4.45` pts linear probe** on 8 000-step `2:1` letterboxed `synthetic_shapes`)
- **Location:** `configurations/self_supervised/configuration_example.yaml:98-100,129`; `classification_dataset.py:149`; `preprocessing.py:142-155`; `augmentations.py:1192-1248`
- **Mechanism:**
  1. Both views are cropped from the same letterboxed `[256, 256]` canvas, so both views inherit identical portrait/landscape black-bar orientation and thickness — providing a trivial positive-pair matching shortcut on multi-aspect datasets like ImageNet-22k.
  2. Measured directly on GB10 (`512` views per aspect ratio from `DataAugmenter.create_views` with `random_crop` alone): mean black-bar pixel share is **`25.82 %`** (`16:9`), **`32.19 %`** (`2:1`), and **`52.66 %`** (`3:1`), with **`61.91 %`** of `3:1` views exceeding `50 %` black (`0.78 %` `>80 %` black, `0.20 %` `>95 %` black).
  3. **GB10 8 000-Step Real-Dataset Proof (9-class `synthetic_shapes`, `128 px`, `B=128`, 50/50 `2:1` landscape/portrait letterbox):** `C5` (repo crop across black bars) stalled at **`24.67 %` k-NN / `23.44 %` linear probe** (`erank = 15.07`, inflated by encoding black-bar geometry), whereas **`C6` (cropping strictly inside the active non-black window) jumped to `28.67 %` k-NN (`+4.00` points) and `27.89 %` linear probe (`+4.45` points)** (square unletterboxed `C3` reached `36.39 %` / `42.94 %`).
  4. High-resolution files are downsampled to `256` on CPU, then cropped to ~`114 px` and bilinearly upsampled back to `256` on GPU (double resampling loss).
- **Fix:** Crop directly from the source image (or restrict crops strictly inside the active `image_window` / use `keep_ratio: False` during SSL view generation).

### L2. Unscaled Barlow Twins `off_diagonal_weight: 0.005` and severe rank deficiency at `D = 2048 >> N`
- **Severity:** High (calibrated from Critical after 8 000-step real-data test) · **Status:** Unscaled $\lambda$ math confirmed, **but shrinking `D: 2048 -> 256` REFUTED on real 8 000-step `synthetic_shapes` (`-3.06` pts k-NN)**
- **Location:** `losses/self_supervised_losses.py:124-130`; `configurations/self_supervised/*.yaml:20,258,272`; `documentation/suggestions.md:109-112`
- **Mechanism:**
  1. Raw-sum $\lambda = 0.005$ was calibrated in Zbontar et al. for $D = 8192$ ($(D-1)\lambda \approx 41.8$). At $D = 2048$, redundancy pressure per feature is **4× weaker** (`10.2`), and at $D = 128$ (`configuration_synthetic_shapes.yaml`), **64× weaker** (`0.635`).
  2. **GB10 8 000-Step Real-Dataset Check (9-class `synthetic_shapes`, `128 px`, `B=128`):** Although an earlier 400-step toy probe at `B=64` raised `erank` when shrinking `D: 2048 -> 256`, on real 8 000-step training **wide `C1` (`D=2048, w=0.005`) outperformed narrowed `C2` (`D=256, w=0.04`)** at **`28.56 %` (`29.56 %` centered) vs `25.50 %` (`26.83 %` centered, `-3.06` points) k-NN** and `29.78 %` vs `29.17 %` linear probe (`erank 19.78` vs `19.36`), confirming Zbontar et al. that wide projectors protect backbone representations. Note also that SimCLR `C3` (`36.39 %` k-NN / `42.94 %` linear) beat both Barlow Twins runs cleanly at `B=128`.
- **Fix:** Normalize redundancy by `1 / (D - 1)` (or scale $\lambda \propto 1 / D$) **while keeping a wide projector `D`** — do not shrink `D` down to `256`, and prefer SimCLR at modest batch sizes (`B <= 128`).

### L3. Contradictions in `configuration_counted_shapes_*.yaml` (`flatten` vs flips, `random_black_out`, 115× projector ratio)
- **Severity:** Critical · **Status:** Confirmed by static code proof / Hypothesis on probe impact
- **Location:** `configuration_counted_shapes_{simclr,barlow_twins}.yaml:138-147,190,200-207,255,258`; `documentation/suggestions.md:121-148`
- **Mechanism:**
  1. Both configs choose `global_pooling: "flatten"` specifically to preserve shape positions, yet enable horizontal and vertical flips (`p = 0.5` each → `75.00 %` of positive pairs are flipped relative to each other!), forcing either position destruction or the projector to absorb flip symmetrization.
  2. `ProjectionHead` holds `4.46M` (SimCLR) to `12.6M` (Barlow Twins) parameters on top of a `~110K`-parameter backbone (`97–99 %` of weights in the discarded head).
  3. `random_black_out` (`p = 0.3, grid_size = 8`, zeroing `~35.00 %` of View 2) is active and hides shapes far more aggressively than `random_erasing`, corrupting shape counts between positive views.
- **Fix:** Align flips/black-out with the spatial/counting goals (disable `random_black_out` and flips if preserving spatial count under `flatten`, or switch to `"average"` pooling) and right-size the projector before launching `suggestions.md §J`.

### L4. 64-channel backbone bottleneck (`F = 64`) in `configuration_example.yaml` (ImageNet-22k)
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `configurations/self_supervised/configuration_example.yaml:200-207,255,258`
- **Mechanism:** All 6 blocks use width `64` with `global_pooling: "average"`, capping backbone `Effective Rank <= 64` for 21 841 ImageNet classes while projecting `64 -> [2048, 2048, 2048]` (a rank-64 bottleneck feeding a 21× larger projector). Use a widening channel pyramid (`64 -> 128 -> 256 -> 512`).

### L5. Suboptimal SSL optimization defaults and indiscriminate weight decay on BN/biases
- **Severity:** High · **Status:** Confirmed by static code proof / Hypothesis on k-NN gain
- **Location:** `configurations/self_supervised/*.yaml:74-93`; `base_trainer.py:806-843`
- **Mechanism:** All 4 SSL configs use constant Adam, zero warmup, zero weight decay (allowing unbounded weight-norm growth before L2/BN normalization, which decays effective LR uncontrollably), and EMA off; enabling AdamW decays BN/LN/biases unless 1D parameters are excluded ([general.md L1](general.md#l1-global-weight_decay-is-applied-to-normalization-layers-biases-and-embeddings)).

### L6. Missing SimCLR output `BN(affine=False)`, darkened/asymmetric BN skew, and fixed truncated `random_blur`
- **Severity:** Medium (downgraded from High after 8 000-step GB10 test) · **Status:** **SimCLR output `BN(affine=False)` refuted at `D=128` (`-2.06` pts k-NN / `-2.00` pts linear)**; darkened BN skew & truncated blur confirmed statically
- **Location:** `projection_head.py:78-84`; `self_supervised_model.py:145`; `augmentations.py:82,173-183,1991-1994`
- **Mechanism:**
  1. **Output `BN(affine=False)` refuted on compact `D=128` (`C3` vs `C4`, 8 000 steps, 9-class `synthetic_shapes`):** Repo plain linear output `C3` beat `C4` (`+ BatchNorm1d(128, affine=False)`) at every checkpoint (`2000/4000/6000/8000`), finishing **`36.39 %` vs `34.33 %` k-NN (`-2.06` points)**, `37.89 %` vs `36.22 %` centered (`-1.67` points), and **`42.94 %` vs `40.94 %` linear probe (`-2.00` points, `erank 15.87` vs `15.38`)** because forcing unit variance across all 128 dimensions amplifies noise on a lower-rank manifold. Do not add output BN to narrow `D=128` SimCLR heads.
  2. Brightness/contrast/saturation ranges `(0.6, 1.2)` (mean `0.90`), strictly darkening `plasma_shadow`, and View-2 `random_black_out` (`35 %` zeros) shift shared BN running stats away from clean test and downstream images.
  3. `random_blur` uses a fixed `blur_sigma_range: (2.5, 2.5)` inside a truncated `9×9` kernel (`1.6σ` half-width, cutting the Gaussian at `0.278`) instead of randomized `sigma ~ Uniform(0.1, 2.0)` with a wider kernel.

### L7. `GroupedBatchSampler` pitfalls (Barlow Twins incompatibility, BN swings, same-block duplicates, val/train skew)
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `grouped_batch_sampler.py:66-73,101-134`; `self_supervised_checks.py:114-153`; `loaders.py:346,355-360`
- **Mechanism:**
  1. Unchecked against `method: "barlow_twins"`, which requires i.i.d. mini-batches for unbiased cross-correlation estimation (grouping collapses variance with zero hard-negative benefit).
  2. Alternating homogeneous grouped batches with random leftover batches oscillates BN running stats (`momentum = 0.1`) and causes single-site batch-mean subtraction that vanishes at eval time.
  3. With `batch_key = None`, blocks from the same large group can collide in one batch; groups smaller than `images_per_block` never enter grouped batches (and starve completely if leftovers `< batch_size`, [general.md B8](general.md#b8-groupedbatchsampler-permanently-starves-small-groups-when-leftovers-fit-in-less-than-one-batch)).
  4. Applying `GroupedBatchSampler` to a much smaller validation split produces a different grouped-to-leftover ratio, making validation InfoNCE loss incomparable to training loss.

### L8. Downstream transfer drops SSL EMA weights when target EMA is off, and freezes view-skewed BN stats
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `models/model_transfer.py:1264-1267,1592-1594,1756-1769`
- **Mechanism:** `load_pretrained_component` gates loading source EMA weights on the *target* run's EMA flag (`line 1594`), discarding SSL EMA weights during EMA-off linear probes or fine-tuning; under `freeze: True`, BN running stats remain calibrated to darkened/blacked-out SSL views unless recalibrated on clean downstream batches.

---

## Metric And Evaluation Hindrances

If k-NN accuracy under-reports representation quality or early validation looks collapsed, check these evaluation mechanics.

### M1. `number_neighbours: 20 > number_reference_images_per_class: 10` in ImageNet-22k template
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `configurations/self_supervised/configuration_example.yaml:42,45`; `representation_metrics.py:102-106`
- **Mechanism:** With at most 10 reference images per class and `k = 20` voting neighbors, at least `50.00 %` of voting neighbors are guaranteed to be wrong classes even for a perfect encoder (and dense confuser classes can outvote rare classes with `< 10` references). Keep `number_neighbours <= number_reference_images_per_class` and warn in `self_supervised_checks.py`.

### M2. Uncentered post-ReLU representations compress cosine similarity into `[0, 1]`
- **Severity:** Medium (calibrated from High) · **Status:** Confirmed regime-dependent on GB10 (**`+1.00` to `+1.89` pts** on four 8 000-step non-SE runs, **`-0.06` to `-0.78` pts** on converged 20k-step `SE=True` `Iteration_20000`)
- **Location:** `self_supervised_model.py:86-87`; `convolution_block.py:216,367,378`; `representation_metrics.py:90-91`; `inference_encoder.py:46`
- **Mechanism:** Because the backbone ends in ReLU, all pooled representations are non-negative (on `Iteration_20000`, mean pairwise cosine was `0.578`, min `0.144`, dropping to mean `0.004`, min `-0.631` after subtracting $\mu_{\text{ref}}$).
- **GB10 Empirical Results:**
  - Across all 4 un-letterboxed 8 000-step non-SE runs (`128 px`, `k=20`), subtracting $\mu_{\text{ref}}$ consistently improved k-NN: `C3 +1.50` points (`36.39 % -> 37.89 %`), `C4 +1.89` points (`34.33 % -> 36.22 %`), `C1 +1.00` point (`28.56 % -> 29.56 %`), `C2 +1.33` points (`25.50 % -> 26.83 %`).
  - Conversely, on the converged 20 000-step `SE=True` `256 px` tutorial checkpoint (`2 500` refs, `5 000` test), centering did NOT improve k-NN (`k=10`: `46.08 % -> 46.02 %`, `-0.06` points; `k=20`: `47.14 % -> 46.36 %`, `-0.78` points) because temperature `0.07` already sharpens local neighborhoods.
- **Fix:** Expose reference-mean centering as an optional evaluation toggle rather than replacing uncentered cosine unconditionally.

### M3. Additional SSL metric hindrances
- **`compute_embedding_standard_deviation` checks only View 1 (`self_supervised_model.py:153`, Low, Confirmed):** Misses View-2-specific collapse under harsher `SECOND_VIEW_ONLY_TYPES` (`random_solarize`, `random_black_out`); pass `[2N, D]` embeddings directly at zero extra cost.
- **Unsettled early BN stats distort early validation loss and `Effective Rank` (`base_trainer.py:2629`, `self_supervised_trainer.py:364-365`, Medium, Confirmed):** Early `eval()` checks at iterations 5–25 can show `Effective Rank ~ 1.0` solely from uninitialized BN running stats, mimicking collapse.

---

## Performance, Throughput, And Memory Optimizations

Vectorizing view generation and skipping the unused projection head at eval time offer dramatic wall-clock gains for SSL.

### P1. `DataAugmenter.create_views` loops one-by-one over `2 * B` images on GPU (`185.26 ms/step` at `B=128`, `388.03 ms` at `B=256` — `7.1–8.1×` slower than batched GPU)
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`46.79 ms` at `B=32`, `185.26 ms` at `B=128`, `388.03 ms` at `B=256` vs `6.39 / 26.13 / 48.06 ms` batched) and repo measurements (`harder-views-grouped-batches.md`)
- **Location:** `data/augmentations.py:826-841,292-319,452-462,601-639,1760-2129`; `self_supervised_trainer.py:364`
- **Mechanism:** Launches 7 500–12 800 tiny `B = 1` CUDA kernels per step at `B = 256` (1 430 `filter2d` launches for plasma shadow, 256 CPU `8×8` `linalg.solve` calls for perspective, 410 `adjust_hue` + 2× `flip` copies, CPU bit-packing in `random_black_out`), formats 512 discarded report strings per step, and stacks `[B]` + `[B]` only for `SelfSupervisedModel.forward` to allocate a third `[2B]` copy via `torch.cat`.
- **Fix:** Add a batched `[2B, 3, H, W]` `create_views(..., build_reports=False)` path (5–15× expected view-generation speedup).

### P2. Evaluation runs the 8.5M–12.6M `projection_head` on up to 474 512 images/checkpoint and throws away `embeddings`
- **Severity:** High (projector-dependent; Critical on wide Barlow Twins heads) · **Status:** Confirmed statically and measured on GB10 (`+0.59 %` on compact `[512, 128]` SimCLR `Iteration_20000`: `472.24 ms` vs `475.02 ms` over 10×128 images; scales steeply with 8.5M–12.6M `[2048, 2048, 2048]` projectors)
- **Location:** `self_supervised_trainer.py:213-214,367-377,421,585-586`; `self_supervised_model.py:75-101`
- **Mechanism:** `predict_batch` calls `self.model(images)` (running the entire `projection_head`, `95–99 %` of Barlow Twins parameters) even though `encode_reference_images`, `accumulate_evaluation_batch`, and `build_sample_image` only ever read `["representations"]`.
- **Fix:** Return `{"representations": self.model.represent(images=batch["images"])}` in `predict_batch` (and call `represent` in `build_sample_image`) — a 2-line fix.

### P3. CPU k-NN search and CPU float64 full `[N, F]` SVD (`Effective Rank`)
- **Severity:** High · **Status:** Confirmed by static code proof / Hypothesis on exact speedup
- **Location:** `self_supervised_trainer.py:214,421,500-519`; `representation_metrics.py:90-107,129-133`
- **Mechanism:** Runs `[1024, F] @ [F, 218 410]` + `topk` + `scatter_add_` on CPU (twice with EMA) when the ImageNet-22k reference bank is only `56 MB` on GPU; runs full float64 `torch.linalg.svdvals` on CPU (`3.28 GiB` and $3.3 \times 10^{12}$ ops for `50k × 8 192`).
- **Fix:** Run chunked k-NN matmul/topk/voting on GPU, and compute `Effective Rank` via thin GPU QR (`svdvals(torch.linalg.qr(Z_gpu.double(), mode="r"))`, mathematically identical singular values in milliseconds).

### P4. Large-dataset startup & evaluation I/O bottlenecks + redundant `[D, D]` Barlow allocation
- **Severity:** High / Low · **Status:** Confirmed by static code proof
- **Location:** `representation_metrics.py:48-59`, `grouped_batch_sampler.py:170-198`, `base_trainer.py:3016-3024`, `self_supervised_losses.py:124-129`
- **Mechanism:**
  1. `select_reference_samples` re-materializes all 14.1M `SerializedRecords` dicts into Python RAM instead of using a bounded size-`k` `heapq` (~65× less RAM).
  2. `build_grouped_batch_sampler` unpickles `SerializedRecords` up to 6 times ([general.md P6](general.md#p6-build_grouped_batch_sampler-scans-serializedrecords-up-to-6-times-plus-2-ram-and-per-fetch-tobytes-copies)).
  3. EMA test evaluation decodes ~237k reference + test JPEGs twice on 1 worker ([general.md P9](general.md#p9-dual-pass-ema-test-evaluation-and-torchno_grad-overhead)), and `test_dataloader` shuffles unnecessarily.
  4. `compute_barlow_twins_loss` (`Low`) allocates `torch.diag_embed` + `off_diagonal` `[D, D]` intermediates instead of `cross_correlation.pow(2).sum() - diagonal.pow(2).sum()`.
  5. Per-step `.item()` stalls before `backward()` ([general.md P1](general.md#p1-per-iteration-gpu-to-cpu-sync-stalls-item-and-per-step-tensorboard-writes)).

---

## Verified Non-Issues

In case you verify core SSL loss math and BN behavior, these areas were checked and confirmed clean.

- SimCLR / NT-Xent (`self_supervised_losses.py:23-63`) runs in float32 outside autocast, uses exact `2N - 1` self-masked denominator, and symmetric positive pairs.
- Barlow Twins (`self_supervised_losses.py:66-95`) runs in float32 outside autocast with `eps = 1e-5` inside `sqrt` (NaN-safe on zero-variance collapse).
- `compute_embedding_standard_deviation` (`self_supervised_losses.py:141-159`) implements exact SimSiam collapse std (`mean * sqrt(D)` in `[0, 1]`).
- Multi-GPU / MoCo BN leakage does not apply here (`cat([v1, v2])` shares single-GPU batch stats across positives and negatives).
- `create_views` produces independent RNG draws across View 1 and View 2, and k-NN queries test against train with zero self-overlap.
