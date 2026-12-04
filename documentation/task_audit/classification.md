# Classification (`CLS`) Audit

If you train, evaluate, calibrate, or export multi-class or multi-label image classifiers, this report covers every task-specific bug, learning hindrance, metric flaw, and performance bottleneck from a read-only code audit (`2026-11-29`) updated with idle-GPU probes and high-resolution ablations on NVIDIA GB10 (`2026-12-03`–`2026-12-04`). Shared pipeline issues (data loading, augmentation batching, optimizer weight decay, `BaseTrainer` syncs, EMA BN lag) are detailed in [general.md](general.md) and cross-referenced here where they directly impact classification.

## Table Of Content
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)

---

## Priority Overview

Before reading the full breakdown, use this table to triage the highest-impact classification findings.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| B1 | Bug | Critical | Confirmed (GB10) | `losses/classification_losses.py:38-40,96-109` | Multi-label `class_weighting: "balanced"` passes `weight=` instead of `pos_weight=`: collapsed to `0.00 %` F1 vs `32.91 %` all-F1 (`32.62 %` rare-F1) with `pos_weight=` on real 10-class `256 px` multi-shape images |
| L1 | Learning | Critical | Confirmed (GB10) | `configurations/classification/configuration_{small,medium,large}_model.yaml:123-144,248-255`, `classification_head.py:137-143` | `[256, 128]` + dropout collapsed to `1.45 %` vs `97.10 %` Top-1 (`+95.65` points) at `K=2 000` on GB10; `flatten` clashes with spatial augmentations |
| M1 | Metric / Eval | Critical | Confirmed | `classification_trainer.py:668-676,720-735`, `temperature_explorer.py:228-260` | Both per-class thresholds and logit temperature are fitted directly on the test split (selection bias); no NLL or ECE calibration metric |
| P1 | Performance / Memory | Critical | Confirmed | `classification_trainer.py:334,629-676`, `threshold_finder.py:37-73` | Large-$K$ eval runs $K \times |\text{targets}|$ strided CPU `argsort`s (21 841+ sorts) and allocates 3.3–9.8 GiB `[N, K]` tables |
| P2 | Performance | Medium | Confirmed (GB10) | `image_classifier.py:103-110`, `inference_classifier.py:70-72`, `base_trainer.py:2986-3000` | Wasted `[B, K]` training softmax adds `+0.23 ms` BF16 / `+0.61 ms` FP32 at `B=256, K=21 841` (modest `<0.1 %` total share); double softmax in `InferenceClassifier` |
| B2 | Bug | High | Confirmed | `classification_metrics.py:142-143`, `classification_trainer.py:334,646,668-683` | Float32 softmax underflow (`p = 0`) corrupts Top-k tie-breaking; saturation (`p = 1`) collapses PR/ROC curves and thresholds |
| B3 | Bug | High | Confirmed | `evaluation/classification/score_curves.py:135-160` | `format_threshold_label` has binary-float floor drop, FP32 round-trip collision near `1.0`, and `OverflowError` on tiny float64 scores |
| B4 | Bug | High | Confirmed | `classification_trainer.py:142-152`, `classification_losses.py:43-76`, `classification_checks.py:141-177` | `drops_last_training_batch()` ignores `decorrelation.activated`, causing ~64× loss spikes on small trailing batches and zero grad at $N = 1$ |
| L2 | Learning | High | Confirmed (GB10) | `configurations/classification/configuration_{small,medium,large}_model.yaml:119-185` | Shipped bimodal `p = 0.3` 26-op stack scored `74.54 %` vs smooth `p = 0.8` 4-op `DataAugmenter` at **`84.49 %` (`+9.95` points, `+20.97` at step 1000)** on `384 px` 35-class shapes |
| L3 | Learning / Perf | High | Confirmed | `configurations/classification/*.yaml:228,231`, `experiment_plan.md:286-311` | `squeeze_and_excite: True` (61 per-conv SE modules) remains on in all 6 CLS configs despite the settled benchmark favoring `False` (25–33 % faster) |
| L4 | Learning | High | Confirmed / Hypothesis | `base_trainer.py:806-844`, `configurations/classification/*.yaml:64,81-92` | Constant Adam `2e-4` with zero warmup, zero weight decay, and zero cosine decay allows unbounded logit growth; enabling WD decays BN/LN/biases |
| L5 | Learning | High | Confirmed | `configurations/classification/configuration_example.yaml:15-18,30,97,261` | Example template sets `class_weighting: "balanced"` on long-tailed ImageNet-22k (~1 500× weight ratio), EMA off, and val equal to test |
| M2 | Metric / Eval | High | Confirmed | `classification_trainer.py:276-281,659-660,768` | Multi-label batch `Accuracy` is element-wise (high for all-zero predictions) while test `headline_metric` is `Subset Accuracy` (near `0.00 %` early) |
| M3 | Metric / Eval | High | Confirmed | `configurations/classification/configuration_{example,small,medium,large}_model.yaml:17`, `classification_metrics.py:116-125` | 1-sample-per-class ImageNet-22k test split makes Balanced Accuracy equal Accuracy, biases Macro F1 on 2 995 absent classes, and invalidates thresholds |
| P3 | Performance / Memory | High | Confirmed | `classification_trainer.py:720-735`, `temperature_explorer.py:30-31,81-82,118-208` | Temperature explorer runs 23 full `[N, K]` float64 softmaxes and 2 300+ CPU sorts; concatenates logits twice; rebuilds `positive_masks` |
| P4 | Performance | High | Confirmed | `classification_trainer.py:334-343,394-415` | `dump_errors` executes 2–3 GPU-to-CPU syncs per sample (512–768 syncs/batch) instead of reading the CPU copies made 5 lines earlier |

---

## Bugs

In order to avoid silent gradient distortion, metric corruption, and deployment threshold mismatches in classification, resolve these verified bugs first.

### B1. Multi-label `class_weighting: "balanced"` passes `weight=` instead of `pos_weight=` to BCE
- **Severity:** Critical · **Status:** Confirmed statically and empirically on GB10 (`0.00 %` F1 finite collapse vs `32.91 %` all-F1 / `32.62 %` rare-F1 with `pos_weight=`)
- **Location:** `vision_training/losses/classification_losses.py:38-40,96-109`; `vision_training/trainers/classification_trainer.py:176-178`; active in `configurations/classification/configuration_synthetic_counted_shapes.yaml:260,264`
- **Mechanism:** `build_model` computes $w_k = \frac{\sum_j n_j}{K \cdot \max(n_k, 1)}$ and passes it as `weight=class_weights` to `binary_cross_entropy_with_logits`. In PyTorch, `weight` multiplies **both** the positive term and the negative term of class $k$ equally: $\ell_k = w_k [-y_k \log \sigma(z_k) - (1-y_k)\log(1-\sigma(z_k))]$. For a rare class, `weight` scales its `~97 %` negative gradients by $w_k$ too, failing to rebalance positives against negatives (which requires `pos_weight = (N - n_k) / max(n_k, 1)`), while down-weighting common classes (`w < 1.0`). Worse, an absent class ($n_k = 0$) gets huge weight $\sum n_j / K$ on `100.00 %` negative targets.
- **GB10 Real Multi-Label Ablation (`ImageClassifier`, `256×256` real 5–6-shape images, 10 classes: 5 common at `24.52 %`–`26.23 %` pos, 5 rare at `2.61 %`–`3.22 %` pos, 2 000 cosine steps, `B=64`):**
  - `unweighted`: `23.57 %` all-F1 (`43.94 %` common-F1, `3.20 %` rare-F1, `1.75 %` rare recall).
  - **`repo weight=` (`w ≈ 0.50..0.60` common, `4.59..6.12` rare):** **`0.00 %` all-F1 / `0.00 %` common-F1 / `0.00 %` rare-F1** — verified 100 % finite negative collapse (not NaN; at step 200, `loss = 0.2915`, `mean_prob_common = 0.2360`, `mean_prob_rare = 0.0266`, `max_prob = 0.2886 < 0.5` across all 10 classes).
  - **`B1 fixed pos_weight = (N - n_k) / n_k`:** **`32.91 %` all-F1 (`+9.34` points over unweighted, `+32.91` points over repo), `32.62 %` rare-F1 (`10.2×` unweighted), `52.80 %` rare recall** (`33.19 %` common-F1).
- **Fix:** Compute `pos_weight = (total_samples - counts) / counts.clamp(min=1.0)` (zeroing absent classes) and pass `pos_weight=` in `multi_label` mode.

### B2. Float32 softmax underflow corrupts Top-k accuracy, and saturation collapses PR/ROC curves and thresholds
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/classification_trainer.py:334,640,646-647,668-670,682-683`; `vision_training/evaluation/classification/classification_metrics.py:128-144`; `threshold_finder.py:37-51`; `score_curves.py:257-273`
- **Mechanism:**
  1. In float32 softmax, any class whose logit is more than `103.3` below $z_{\max}$ underflows to exact `0.0`. `probabilities.topk(k=5, dim=1)` breaks ties among `0.0` probabilities by lowest class index (`0, 1, 2, 3`), corrupting Top-5 accuracy when logits grow large (common with `weight_decay: 0.0`).
  2. Any top-1 logit margin $> 16.64$ saturates float32 softmax to exact `1.0`. All saturated true positives and false positives tie at `1.0` in `find_score_threshold`, preventing `target_precision: 0.99` from finding a cut even when raw logits cleanly separate them.
- **Fix:** Compute `compute_top_k_accuracy` and `argmax` directly on `class_logits`, and support logit-based ranking (or float64 softmax) during evaluation curves and threshold search.

### B3. `format_threshold_label` has binary-float floor drop, FP32 round-trip collision, and `OverflowError`
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/evaluation/classification/score_curves.py:135-160`
- **Mechanism:**
  1. Line 157 uses binary float scaling `math.floor(threshold * 10 ** decimals) / 10 ** decimals`, where values such as `0.29 * 100 = 28.999999999999996` drop to `0.28`.
  2. Line 158 checks `rounded_threshold > next_lower_score` in float64 even though deployed probabilities are float32: near `1.0` (for example `float32(0.99999994)` vs `float32(0.99999988)`), the rounded `"0.9999999"` passes in float64 but collapses onto `next_lower_score` when parsed back as float32.
  3. On tiny float64 probabilities (such as `1e-315`, possible from `compute_temperature_probabilities` or `SequenceLabellingTrainer`), `10 ** 309` raises `OverflowError`.
- **Fix:** Use `decimal.Decimal` floor rounding, clamp `maximum_decimals`, and verify strict separation after `np.float32` round-trip.

### B4. `drops_last_training_batch()` ignores `decorrelation.activated`, causing ~64× loss spikes on trailing batches
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/classification_trainer.py:142-152`; `vision_training/losses/classification_losses.py:43-76`; `vision_training/configuration_processing/classification_checks.py:141-177`
- **Mechanism:** `drops_last_training_batch()` only returns `True` when `fully_connected_normalization == "batch"`, leaving `drop_last=False` for all `"layer"` configs even when `decorrelation.activated: True`. Because the off-diagonal squared-correlation noise floor scales as $D(D-1)/(N-1)$, a trailing batch of $N = 5$ (at $D = 256$) spikes the decorrelation loss by **~64×** every epoch, and a trailing batch of $N = 1$ produces zero loss and zero gradient. `classification_checks.py` also fails to require `batch_size >= 2` when decorrelation is active.
- **Fix:** Return `True` from `drops_last_training_batch()` whenever `decorrelation.activated` is `True`, and enforce `batch_size >= 2` in `check_classification_decorrelation_configuration`.

### B5. Medium and low-severity classification bugs
- **Stale `model.class_weights` on resume with data change (`classification_trainer.py:176-178`, `base_trainer.py:3348-3350`, Medium, Confirmed):** `build_model` sets fresh `class_weights`, then `restore_last_model` overwrites the registered buffer with the old checkpoint's weights even when `allow_data_change_on_resume: True`.
- **Shuffled test split (`loaders.py:51,94,359`, `classification_dataset.py:47,113-114`, Medium, Confirmed):** Both dataset `__init__` and test `DataLoader` shuffle the test split, making `predictions.csv`, `class_logits.npz`, and `Errors/` non-deterministic across checkpoints (cross-ref [general.md M1](general.md#m1-test-dataloaders-default-to-shuffletrue-and-all-datasets-pre-shuffle-in-__init__)).
- **Absent classes clamped to `min=1.0` distort weighted label smoothing (`classification_losses.py:34-35,96-109`, Medium, Confirmed):** Clamping `count == 0` to `1.0` gives absent classes massive weight $N / K$; with `label_smoothing > 0`, `F.cross_entropy` places $N/K$-weighted smoothing mass on classes never seen in training. Absent classes should get weight `0.0`.
- **`InferenceClassifier.set_logit_temperature` accepts `float("inf")` (`inference_classifier.py:54-56`, Low, Confirmed):** `not logit_temperature > 0` lets `+inf` through, collapsing probabilities to uniform or NaN. Check `not math.isfinite(logit_temperature)`.
- **Device mismatch, duplicate class names, and `multi_label` $K=1$ (`threshold_finder.py:40,43,98-100`, `score_curves.py:200,213,217`, `classification_checks.py:57`, Low, Confirmed):** Helper tensors omit `device=...`; duplicate resolved class names silently overwrite dict keys in `class_thresholds.json` and crash `export_model.py`; `classification_checks.py:57` rejects valid single-class multi-label ($K=1$).

---

## Learning Hindrances

Whenever ImageNet-22k or multi-label classifiers underfit, over-saturate logits, or train more slowly than expected, examine these configuration and head design issues.

### L1. Extreme 21 841-class softmax bottleneck (`[256, 128]` / `[512, 256]` + triple dropout) and `flatten` clashing with spatial augmentations
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`1.45 %` vs `97.10 %` Top-1 at `K=2 000`) and repo rank evidence (`suggestions.md:97,117`)
- **Location:** `configurations/classification/configuration_{small,medium,large}_model.yaml:123-144,194-200,248-255`; `models/classification/classification_head.py:137-143`; `models/components/fully_connected_block.py:91-105`
- **Mechanism:**
  1. Small (`128` units) and Medium/Large (`256` units) squeeze **21 841 fine-grained classes** through a narrow post-ReLU non-negative penultimate layer (already corroborated by `suggestions.md:97,117`, where Medium on ImageNet-1k underfits at `59.90 %` train vs `61.30 %` val with effective rank `38`). In a controlled GB10 probe (`K=2 000` separable classes in `512-d`, 400 steps), `[256, 128]` + triple `Dropout(0.5)` collapsed to **`1.45 %` Top-1** (`8.53 %` without dropout) vs **`97.10 %` Top-1** for a direct `512 -> K` linear layer (**`+95.65` points**).
  2. Triple `Dropout(0.2)` (before `fc1`, before `fc2`, and directly on the narrow 128/256-dim vector before the 21 841-way classifier) worsens underfitting.
  3. `global_pooling: "flatten"` binds 4.2M–8.4M `fc1` parameters to fixed $8 \times 8$ spatial cells, directly clashing with `random_jigsaw` (2×2 quadrant scramble), `random_translation` (±25 %), `random_zoom_out`, and `random_crop` active in the ImageNet-22k configs.
- **Fix:** Benchmark wider penultimate width (`>= 512` or `1 024`) with `global_pooling: "average"` (paired with wider final backbone channels) and dropout only before the final linear layer (or `0.0` on underfitting 22k runs).

### L2. Bimodal and label-corrupting augmentation stack in ImageNet-22k configs
- **Severity:** High · **Status:** Confirmed statically and empirically on GB10 (`+9.95` points final / `+20.97` points at step 1000 on `384×384` real `DataAugmenter`)
- **Location:** `configurations/classification/configuration_{small,medium,large}_model.yaml:119-185`; `data/augmentations.py:764-778`
- **Mechanism:** Global `probability: 0.3` leaves `70.00 %` of training images completely unaugmented (not even flipped or cropped), while the remaining `30.00 %` draw from 26 simultaneous active ops (~6.5 stacked distortions per image on average), including label-destroying `random_colour_augmentation` (BGR/RGB channel swaps on color-defined species), `random_jigsaw`, and `random_solarize`.
- **GB10 High-Resolution Ablation (`ImageClassifier`, `384×384` real 35-class `synthetic_shapes`, 3 000 cosine steps, `B=64`, seed 42):**
  - **Shipped ImageNet-22k `DataAugmenter` (`p = 0.3`, 26 active ops):** step 1000 `25.97 %` (`val_ce 2.1974`), step 2000 `63.46 %` (`1.0427`), step 3000 **`74.54 %` (`val_ce 0.7726`)**.
  - **Smooth moderate `DataAugmenter` (`p = 0.8`, 4 mild ops: `random_left_right_flip`, `random_crop`, `brightness_contrast_saturation`, `random_blur`):** step 1000 **`46.94 %` (`+20.97` points, `val_ce 1.4732`)**, step 2000 **`75.57 %` (`+12.11` points, `0.7117`)**, step 3000 **`84.49 %` (`+9.95` points, `val_ce 0.4793`)**.
- **Fix:** Apply mild geometric augmentations (horizontal flip, crop) across most images and limit photometric transforms to 1–2 mild ops per image, turning off channel swaps and jigsaw for fine-grained natural imagery.

### L3. `squeeze_and_excite: True` stays enabled across all 6 CLS configs despite the settled benchmark
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`+44.5 %` step time on 4-block ResNet-v1) and repo benchmark (`experiment_plan.md:286-311`)
- **Location:** `configurations/classification/configuration_{example,small,medium,large,synthetic_shapes}.yaml:228`; `configuration_synthetic_counted_shapes.yaml:231`; `convolution_block.py:228-230`
- **Mechanism:** All 6 CLS configs attach 61 per-conv SE modules (`reduction_ratio=2`) even though the 6-launch repeat benchmark in `experiment_plan.md:286-311` showed `squeeze_and_excite: False` matched or edged out `True` (`98.44 %` vs `97.76 %` last-4 mean, 6× lower late variance) while running **25–33 % faster** and using **20–39 % less memory**.
- **Fix:** Set `squeeze_and_excite: False` in new classification runs (or keep SE only per residual pair if re-benchmarked).

### L4. Constant Adam `2e-4` with zero warmup, zero weight decay, and zero cosine decay in all CLS configs
- **Severity:** High · **Status:** Confirmed config & code / Hypothesis on top-1 gain
- **Location:** `configurations/classification/*.yaml:64,81-92`; `trainers/base_trainer.py:806-844`
- **Mechanism:** Zero weight decay and zero label smoothing allow unbounded classifier logit growth (directly causing B2 softmax saturation and forcing post-hoc temperature scaling). Zero warmup on 61-layer models increases early run-to-run variance, and constant LR prevents late-stage loss basin convergence. Note that turning `weight_decay > 0` on should first be paired with [general.md L1](general.md#l1-global-weight_decay-is-applied-to-normalization-layers-biases-and-embeddings) so BN/LN/biases stay undecayed.

### L5. `configuration_example.yaml` defaults harm out-of-the-box runs
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `configurations/classification/configuration_example.yaml:15-18,30,97,261`
- **Mechanism:** Sets `class_weighting: "balanced"` on long-tailed ImageNet-22k (~1 500× weight ratio between tail and head classes), leaves `exponential_moving_average.activated: False`, and evaluates `validation_data_folder` (identical to `test_data_folder`) every 25 iterations.
- **Fix:** Align `configuration_example.yaml` with the Small/Medium/Large defaults (`class_weighting: "none"`, EMA on, `validation_iteration_ratio: 0` when val equals test).

### L6. Medium-severity classification learning hindrances
- **Bottom-heavy channel pyramid & zero shortcuts in 2-layer channel-changing blocks (`configuration_{small,medium,large,synthetic_shapes}_model.yaml:192-200`, `convolution_block.py:130-150`, Medium, Confirmed / Hypothesis):** Flat `[64..256]` blocks spend heavy FLOPs at high resolution while capping final semantic width; blocks 2, 4, and 6 of `configuration_synthetic_shapes.yaml` get zero residual shortcuts (see [general.md L3](general.md#l3-no-11-projection-shortcuts-in-convolutionblock)).
- **Multi-label linear bias initialized near `0` (`classification_head.py:142-143`, Medium, Confirmed / Hypothesis):** Starting every sigmoid class at $p_0 = 0.5$ creates large negative-class gradient spikes on sparse multi-label datasets; initializing biases to $\log(\pi_k / (1 - \pi_k))$ stabilizes early steps.

---

## Metric And Evaluation Hindrances

If deployed classification precision misses its target or multi-label curves look contradictory, inspect these evaluation and calibration issues.

### M1. Per-class thresholds and logit temperature are fitted directly on the test split, with no calibration metric
- **Severity:** Critical · **Status:** Confirmed by static code proof
- **Location:** `classification_trainer.py:668-676,720-735`; `threshold_finder.py:14-73`; `temperature_explorer.py:228-260,382-408`; `export_model.py:165-190`
- **Mechanism:** `find_class_thresholds` picks the most aggressive recall cut satisfying `precision >= target_precision` on the test split, and `temperature_explorer.py` tunes `logit_temperature` on the same test split before exporting `saved_temperature_thresholds.json`. Multiple testing over all $N$ empirical cuts creates optimistic precision bias—especially for classes with fewer than ~100 positives—so production precision systematically falls short of `target_precision`. Moreover, `temperature_explorer.py` computes no proper calibration metric (no NLL, ECE, or Brier score).
- **Fix:** Calibrate temperature and thresholds on a dedicated validation/calibration split (or require a lower confidence bound on precision) and report NLL and ECE in `temperature_explorer.py`.

### M2. Multi-label batch `Accuracy` masks collapse while test `Subset Accuracy` hides early progress
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/classification_trainer.py:276-281,659-660,768`
- **Mechanism:** Training/validation batch `"accuracy"` is element-wise across all $B \times K$ labels (`85.00 %`–`98.00 %` even when predicting all zeros on sparse multi-label datasets), whereas test `headline_metric` is exact-match `"Subset Accuracy"` (near `0.00 %` for much of training on 35+ classes).
- **Fix:** Track batch `Micro F1` or `Macro F1` during multi-label training and use `Macro F1` or `Macro Average Precision` as the multi-label headline metric.

### M3. 1-sample-per-class ImageNet-22k test split degenerates metrics and wastes threshold compute
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `configurations/classification/configuration_{example,small,medium,large}_model.yaml:17-18`; `classification_metrics.py:116-125`; `classification_trainer.py:668-676`
- **Mechanism:** With 1 test image across 18 846 classes and 0 images across 2 995 classes, `Balanced Accuracy == Accuracy` identically, `averaged_classes` penalizes predictions landing in the 2 995 absent classes asymmetrically, and `find_class_thresholds` runs 21 841 sorts for statistically meaningless 1-sample thresholds.

### M4. Additional medium and low-severity metric hindrances
- **Multi-class one-vs-rest thresholds ignore `argmax` exclusivity (`threshold_finder.py:54-73`, `score_curves.py:238-273`, Medium, Confirmed):** Whenever $\tau_c < 0.5$ (common under temperature scaling $T > 1$), independent per-class cuts allow multiple classes per image and diverge from argmax-gated deployment.
- **Uniform index subsampling skips the high-precision PR knee (`score_curves.py:119-133,219-220,433`, Medium, Confirmed):** Taking 2 000 evenly spaced sorted indices allocates only ~4–6 points to the entire high-precision region of imbalanced classes, making exact threshold markers float off the rendered step curve. Subsample by arc length and always retain marked threshold indices.
- **Absent-class table vs TensorBoard mismatch (`class_metrics_report.py:151-154,251-254`, Low, Confirmed):** Absent-but-predicted classes show as `—` in the report table despite entering `Macro F1` as `0.0`, while absent unpredicted classes log fake `0.0` precision/recall/F1 scalars to TensorBoard.

---

## Performance, Throughput, And Memory Optimizations

To accelerate both training and large-$K$ evaluations on the GB10 while protecting the unified memory budget, target these task-specific bottlenecks.

### P1. Strided CPU column sorts and 3.3–9.8 GiB `[N, K]` allocation spikes during large-$K$ evaluation
- **Severity:** Critical · **Status:** Confirmed complexity & memory math / Hypothesis on exact speedup
- **Location:** `classification_trainer.py:334,629-676,681-684`; `threshold_finder.py:37-73`; `temperature_explorer.py:113-115`; `score_curves.py:257-273`
- **Mechanism:** On ImageNet-22k ($N = 18{,}846$ to $50{,}000$, $K = 21{,}842$), `find_class_thresholds` loops over all $K$ classes slicing strided columns (`87 KB` stride — 100 % cache miss) and running $K \times |\text{targets}|$ CPU `argsort`s. Meanwhile, `torch.cat` duplicates the 1.65–4.37 GiB `accumulator["probabilities"]` list (3.3–8.7 GiB peak) and `build_positive_masks` allocates an extra 411 MiB–1.1 GiB dense boolean matrix even for 1D multi-class labels.
- **Fix:** Stream headline metrics, Top-5, sparse confusion counts, and recall CIs on GPU in `< 1 MB` RAM when `per_class_report: False` and thresholds are not needed; when thresholds/curves are needed, free the batch list on concat, skip zero-support classes, compute all targets and curves from a single sort, and sort contiguous `[chunk_K, N]` tiles on GPU.

### P2. Wasted `[B, K]` softmax + autograd node every training step, plus double softmax in `InferenceClassifier`
- **Severity:** Medium (downgraded from Critical after GB10 timing) · **Status:** Confirmed empirically on GB10 (`+0.23 ms` BF16 / `+0.61 ms` FP32 per step at `B=256, K=21 841`)
- **Location:** `models/classification/image_classifier.py:103-110`; `models/classification/inference_classifier.py:70-72`; `classification_trainer.py:275-281`
- **Mechanism:**
  1. `ImageClassifier.forward` computes `torch.softmax(class_logits, dim=-1)` with `requires_grad=True` on every training step even though multi-class loss and accuracy read only `class_logits`. Measured on GB10 (`B=256, K=21 841`), the extra softmax adds **`+0.61 ms` (`+38.2 %` on head+CE, `+20.7 MB`)** in FP32 and **`+0.23 ms` (`+29.7 %` on head+CE, `+11.4 MB`)** in BF16 — `<0.1 %` of a full `B=256` backbone step, though still a clean free removal of an unused autograd graph node. Multi-label training accuracy (`>= 0.5`) can likewise read `class_logits >= 0.0`.
  2. `InferenceClassifier.forward` calls `self.model(images)["class_logits"]` (which runs and discards `softmax`/`sigmoid`), then runs `softmax`/`sigmoid` a second time after dividing by `logit_temperature`.
- **Fix:** Compute `class_probabilities` only when needed (inference/eval or explicit flag), and call backbone → pooling → head directly inside `InferenceClassifier`. (Also combine with [general.md P1 & P4](general.md#p1-per-iteration-gpu-to-cpu-sync-stalls-item-and-per-step-tensorboard-writes) for sync-free metric accumulation, `fused=True` optimizers, `channels_last`, and `torch.compile`.)

### P3. Temperature explorer runs 23 full `[N, K]` float64 softmaxes, duplicates `torch.cat`, and rebuilds `positive_masks`
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `classification_trainer.py:650,720-735`; `temperature_explorer.py:30-31,66-82,118-158,191,204-208`
- **Mechanism:** `describe_temperature` casts all $K$ columns to float64 and runs softmax 23 times before slicing to at most `100` `shown_class_indices`. `classification_trainer.py` calls `torch.cat(accumulator["logits"])` twice back to back (`lines 723, 731`), and `build_explorer_data` rebuilds `positive_masks` already computed on line 650.
- **Fix:** Slice `shown_class_indices` before sigmoid in `multi_label` mode (or compute `logsumexp` in float32 and exponentiate only `shown_class_indices` in `multi_class` mode), reuse concatenated logits, and pass `positive_masks` through.

### P4. `dump_errors` runs 2–3 GPU-to-CPU syncs per sample inside a Python loop
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/classification_trainer.py:334-343,394-415`
- **Mechanism:** Five lines after copying `probabilities` and `labels` to CPU, `dump_errors` reads the original GPU tensors inside a per-sample Python loop (`int(...)`, `argmax()`, `float(...)`), causing 512–768 CUDA syncs per batch of 256.
- **Fix:** Reuse the CPU tensors already copied at lines 334–335 and iterate only over `(preds != labels).nonzero()`.

### P5. Medium and low-severity classification optimizations
- **`write_predictions_file` builds $N \times K$ Python dicts in RAM (`classification_trainer.py:505-583`, Medium, Confirmed):** Materializes millions of formatted string dicts before writing CSV; stream rows directly with `csv.writer`.
- **Synchronous matplotlib figure rendering per checkpoint (`classification_trainer.py:684,702-716`, `score_curves.py:478-633`, `confusion_matrix.py:115-134`, Medium, Confirmed):** Renders up to 8–10 150-DPI `constrained` figures synchronously on the training thread and calls `compute_macro_curve_metrics` twice (`classification_trainer.py:684`, `score_curves.py:616`).
- **Repeated `SerializedRecords` deserialization in `ClassificationDataset` (`classification_dataset.py:150,220-243`, Low, Confirmed):** Cache `class_counts` during the single manifest pass in `__init__` instead of deserializing up to 14.1M records in `get_class_counts()`; drop the redundant `np.ascontiguousarray`.
- **Shared optimizations with large CLS impact:** Batched `DataAugmenter` ([general.md P2](general.md#p2-per-sample-python-loop-in-dataaugmenteraugment_batch-and-create_views)) and single-pass dual EMA test evaluation ([general.md P9](general.md#p9-dual-pass-ema-test-evaluation-and-torchno_grad-overhead)).
