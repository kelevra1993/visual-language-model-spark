# Keypoint Detection (`KPT`) Audit

If you train, evaluate, benchmark, or export bottom-up HRNet + Associative Embedding keypoint detectors (`keypoint_detection`), this report documents every KPT-specific bug, learning hindrance, metric flaw, and performance bottleneck from a read-only code audit (`2026-11-29`) updated with idle-GPU probes, converged-checkpoint checks, and `512×512` `C=243` `KeypointDetector` ablations on NVIDIA GB10 (`2026-12-03`–`2026-12-04`). Shared infrastructure findings live in [general.md](general.md).

## Table Of Content
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)

---

## Priority Overview

Before reading the detailed breakdowns, use this table to prioritize fixes — especially the Critical VRAM, grouping, and AE push-loss findings that directly affect the upcoming Stage 0 / Stage 0b keypoint benchmark.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| B1 | Bug | High (revised) | Confirmed (GB10) | `models/keypoints/keypoint_grouping.py:48-63` | Hungarian matching keeps finite invalid costs (`d >= tag_threshold`); on `Iteration_6000` (`1 024` imgs), `B1` + `M1` while keeping `np.round(d)` beat repo (`96.33 %` @0.5, `87.59 %` @[0.5:0.95]) |
| B2 | Bug | Critical | Confirmed (GB10) | `losses/keypoint_losses.py:105,112-113` | `push_losses.mean()` dilutes push ~7× (`raw_push` stuck at `0.1134`, `inter=0.187` in `512 px` `E1`); `E3` (`B7 + B2/L2`, `push_w=0.025`) lifted `inter` **`+39.6 %`** (`0.261`, `ratio 3.33`) |
| L1 | Learning / Perf | Critical | Confirmed / Hypothesis | `coco_dataset.py:254,482-516`, `keypoint_losses.py:65-66`, `configuration_example.yaml:2` | `52.10 %` of COCO 2017 training images have zero keypoints and stay unfiltered (>52 % wasted compute + ~200× negative focal gradient spikes on empty batches without grad clipping) |
| P1 | Performance / Memory | Critical | Confirmed (GB10) | `losses/keypoint_losses.py:49-66` | `compute_heatmap_loss` takes `987.16 ms / 30.85 GiB` at `B=32, C=243, 256 px` (`~61.7 GiB` at `B=64`); `torch.compile` cuts runtime **`21.3×`** (`23.29 ms`) & VRAM **`8.1×`** (`1.90 GiB`) |
| B3 | Bug | Medium (revised) | Naive Fix Refuted (GB10) | `models/keypoints/keypoint_grouping.py:50` | Replacing `np.round(d)` with continuous `d` **CRASHED** `Iteration_6000` OKS mAP by **`-11.60` to `-12.93` pts** (`87.53 % -> 74.60–75.96 %`) because phantom 1-peak noise objects stole real keypoints! |
| B4 | Bug | High | Confirmed | `heatmap_targets.py:50-63`, `keypoint_detector.py:135-144` | Overwriting `values[:, radius, radius] = 1.0` breaks DARK's log-Gaussian parabola ($\hat{\delta} = \delta / (1 + \delta^2)$, up to 20 % bias), compounded by focal loss pushing neighbors to `0` |
| B5 | Bug | High | Confirmed | `keypoint_detector.py:193-196`, `keypoint_grouping.py:112-121` | `heatmaps == window_maxima` retains every tied cell in saturated plateaus (guaranteed in FP16 at `logit >= 6.8`), spawning duplicate false-positive objects |
| B6 | Bug | High | Confirmed | `object_keypoint_similarity.py:161-182`, `mean_average_precision.py:596-600` | `compute_keypoint_boxes` assigns zero area (`side_share = 0.0`) to every 1-keypoint or collinear FP, dumping 100 % of single-keypoint FPs from all sizes into `Extra Small` |
| B7 | Bug | Critical (upgraded) | Confirmed (GB10) | `keypoint_detector.py:349-350`, `hrnet.py:429-432,465` | Detached `sigmoid(hm_s4)` (`-2.2 %` fewer params, faster) jumped **`+1.93` pts EMA OKS mAP** (`82.82 % -> 84.75 %`, **`+3.98` pts** at `thr=0.5`), cut `raw_pull` `3.4×`, and raised `inter/intra` `2.35×` (`1.30 -> 3.06`) |
| B8 | Bug / Memory | High (memory) / Low (acc) | Fix Revised (GB10) | `keypoint_detector.py:183-184,228` | Direct `(rows//2, cols//2)` gather dipped `-0.34` pts (`87.53 % -> 87.19 %`) on `Iteration_6000`; use peak-only `F.grid_sample` bilinear gather instead (exact parity, `4.08 GiB -> 0.0002 GiB`) |
| L2 | Learning | High | Confirmed (GB10) | `losses/keypoint_losses.py:112` | Push loss `exp(-d^2)` vs `exp(-0.5 * d^2)`: paired with `B2`/`B7` (`E3`), lifted real `512 px` inter-object tag separation **`+39.6 %`** (`0.187 -> 0.261`) |
| L3 | Learning | High | Confirmed / Hypothesis | `keypoint_detector.py:294-296`, `configuration_example.yaml:283` | Heatmaps and tags share one under-dimensioned linear projection (`32 -> 34` on COCO `hidden_width=0`; `128 -> 486` on Stage 0 synthetic shapes) |
| L4 | Learning | High | Hypothesis | `augmentations.py:149,854-856`, `configuration_example.yaml:130,134` | Missing semantic left/right keypoint swap disables horizontal flip; rotation is hardcoded to `±5°` (vs HigherHRNet's `±30°`) |
| M1 | Metric / Eval | High | Confirmed (GB10) | `keypoint_grouping.py:48,104,119,126` | Descending-score channel order + score-weighted mean tag (`B1_round + M1`) beat repo with zero retraining (`96.33 %` @0.5 `+0.18` pts, `87.42 %` @0.75 `+0.20` pts, `87.59 %` @[0.5:0.95]) |
| P2 | Performance / Memory | High | Confirmed | `models/keypoints/keypoint_detector.py:343-359` | Training computes and retains unused `torch.sigmoid` heatmaps in VRAM (`2.55–5.10 GiB` wasted per launch at `B=64, C=243`) |
| P3 | Performance | High | Confirmed / Hypothesis | `heatmap_targets.py:66-68,121-136`, `keypoint_trainer.py:167-175` | 6 GPU-to-CPU syncs per training step in `build_keypoint_targets` plus `2 * B` copy kernels and unused `image_windows` H2D transfers |
| P4 | Performance | High | Confirmed (GB10) | `keypoint_grouping.py:42-63,104-109`, `keypoint_trainer.py:259-269` | Skipping empty channels + `n == 1` fast path ran **`2.18×` faster** (`0.5555 s -> 0.2547 s` on `1 024` real `C=243` imgs) with bit-identical OKS mAP |
| P5 | Performance / Memory | High | Confirmed / Hypothesis | `hrnet.py:240-248,450-452`, `convolution_block.py:228-230,358-360` | 216 per-conv SE blocks in HRNet-W32, heavy `256×256` stride-2 hidden conv (~261 GFLOPs + 4 GiB at `B=64`), and no `torch.compile` / `channels_last` |

---

## Bugs

In order to prevent fractured objects in grouping, 7× AE push dilution, and tag corruption before running Stage 0 / Stage 0b, fix these verified bugs first.

### B1. Hungarian matching allows invalid distant matches (`d >= tag_threshold`) to steal valid matches
- **Severity:** Critical · **Status:** Confirmed empirically on GB10/NumPy (`thr=1.0`: `[0.90, 1.10]` -> `[-1, -1]` instead of `[0, -1]`; `thr=0.5`: `[0.49, 0.50]` -> `[-1, -1]`)
- **Location:** `vision_training/models/keypoints/keypoint_grouping.py:48-63`
- **Mechanism:** `match_candidates_to_objects` builds `costs` with finite values for all candidate–object pairs (including `d >= tag_threshold`), sets `UNMATCHED_COST = 1e10` only on extra columns, and filters `tag_distances < tag_threshold` only *after* `linear_sum_assignment` returns (`line 61`). Because invalid pairs have varying finite costs (`100` to `10 000+` << `1e10`), the solver swaps a valid match for two invalid matches whenever their sum is cheaper — and line 61 then rejects both, fracturing a real object into duplicate objects (exact counterexample: `candidate_tags=[2.02, 10.0]`, `object_tags=[[0.0], [2.51]]`, `tag_threshold=1.0` returns `[-1, -1]` instead of `[1, -1]`).
- **Fix:** Set `costs[tag_distances >= tag_threshold] = UNMATCHED_COST` before `linear_sum_assignment`, and append `number_candidates` dummy columns filled with `UNMATCHED_COST` so every invalid edge has identical cost.

### B2. `push_losses.mean()` and `pull_losses.mean()` average over zero-pair and empty images
- **Severity:** Critical · **Status:** Confirmed by static code proof and real `512×512` `C=243` GB10 training ablation (important tuning caveat: re-scale `tag_push_weight` when fixing!)
- **Location:** `vision_training/losses/keypoint_losses.py:105,112-113`
- **Mechanism:** Any image without `>= 2` same-class objects contributes `0.0` to `push_losses`, yet `push_losses.mean()` divides by the full `batch_size`. On 33-class `synthetic_shapes` (2–5 objects/image), ~`86.00 %` of images have zero same-class pairs, silently diluting `tag_push_weight` by **~7×** (`0.1 -> ~0.014`) relative to pull and heatmap losses. Confirmed in `512 px` `C=243` `KeypointDetector` training (`E1` repo, 2 000 steps): `raw_push` never decreased (`0.1098 -> 0.1134`) and same-class different-object tags stalled only `0.187` apart (`intra = 0.144`, `ratio = 1.30`). On COCO 2017 (`52.10 %` 0-keypoint images, ~`75.00 %` `< 2` persons), pull is diluted ~2× and push ~4×.
- **GB10 Ablations & Caveat:**
  - In a 300-step COCO-mix (`25.39 %` multi-instance) probe, fixing B2/L2 at `1.0 : 1.0` pull:push boosted inter-object separation `+36.0 %` (`2.161 -> 2.940`) but widened intra spread (`0.256 -> 0.378`) and dropped `thr=0.5` accuracy (`81.44 % -> 69.07 %`).
  - In real `512×512` `C=243` `KeypointDetector` training (`E3`: `B7 + B2/L2` with reduced `push_w = 0.025`), inter-object separation rose **`+39.6 %`** over `E1` (`0.187 -> 0.261`, `+26.1 %` over `E2`'s `0.207`) and `inter/intra` reached **`3.33` (`2.56×` over `E1`)**, matching `E2`'s LIVE OKS mAP (`84.77 %` vs `84.73 %`, `+1.87` points over `E1`; EMA `84.57 %` vs `84.75 %` due to mild `intra` widening `0.068 -> 0.078`).
- **Fix:** Average `pull_losses` only over images with at least one `>= 2`-keypoint object, average `push_losses` only over images with `pairs.sum(dim=(1, 2)) > 0` (clamped to `min=1.0`), and reduce `tag_push_weight` (e.g. `0.015`–`0.025` instead of `0.1`) when fixing.

### B3. `np.round(tag_distances)` disables tag discrimination at `tag_threshold <= 0.5` and inside `[0, 0.5)`
- **Severity:** Medium (downgraded from High after converged-checkpoint test) · **Status:** Synthetic counterexample confirmed, **but naive continuous replacement REFUTED on real `Iteration_6000` (`-11.60` to `-12.93` points OKS mAP crash!)**
- **Location:** `vision_training/models/keypoints/keypoint_grouping.py:50`
- **Mechanism:** `np.round(tag_distances)` collapses every distance `< 0.5` to `0.0`, while `-candidate_scores[:, None]` is a constant across every column of row $i$. On synthetic separated tags at `tag_threshold = 0.5`, valid pairs tie at `0.0`.
- **CRITICAL GB10 Refutation (`Iteration_6000` EMA, all `1 024` `test_first_1024` images):**
  - Replacing `np.round(d) * 100 - score` with continuous `d * w - score` (`w = 1, 2, 5, 100`) **crashed OKS mAP@[0.5:0.95] from `87.53 %` down to `74.60 %–75.96 %` (`-11.60` to `-12.93` points!)** at `thr = 1.0`, and from `86.89 %` down to `75.50 %–75.57 %` (`-11.33` points!) at `thr = 0.5`!
  - **Root cause verified on real images:** When `keypoint_threshold = 0.1` admits phantom 1-peak noise objects (`score ~0.14`, spawned at indices `1, 2, ...`) and repo tags sit only `~0.245` apart due to `B2`/`B7`, continuous distance lets phantom objects steal real `0.898` keypoints from Object `0` whenever their noisy tag happens to be `0.02` closer — whereas `np.round(d)` unintentionally shielded Object `0` by tying all `[0, 0.5)` distances to `0.0` so SciPy kept the lowest-column (earliest/real) object!
  - **Working zero-retrain fix (`B1_round_plus_M1_thr1.0`):** Keeping `np.round(d)` while adding `B1` invalid-edge masking (`c[d >= tag_thr] = UNMATCHED_COST`) + `M1` descending-score channel order & score-weighted mean tag **beat repo** at **`96.33 %` @0.5 (`+0.18` points), `87.42 %` @0.75 (`+0.20` points), and `87.59 %` @[0.5:0.95] (`+0.06` points)**!
- **Fix:** **Do NOT replace `np.round(d)` with continuous `d` on existing models or while low-score noise peaks can spawn unchecked phantom objects.** Apply `B1` invalid-edge masking + `M1` ordering/weighted-mean while keeping `np.round(d)`, and revisit continuous distance only after `B7` + `B2/L2` separate tags (`inter >> 1.0`) AND object seeding penalizes/filters low-score phantom objects (matching official Associative Embedding's score-prioritized grouping).

### B4. `values[:, radius, radius] = 1.0` corrupts DARK log-parabola decoding, compounded by focal-loss neighbor suppression
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `heatmap_targets.py:50-63`; `keypoint_losses.py:52-57`; `keypoint_detector.py:135-144`
- **Mechanism:**
  1. Overwriting the peak cell to `1.0` sets $\ln(y_j) = 0$ instead of $-\delta^2 / (2\sigma^2)$, turning `compute_peak_offsets` into $\hat{\delta} = \delta / (1 + \delta^2) \neq \delta$ (up to `20.00 %` systematic shrinkage bias even on exact ground-truth heatmaps).
  2. CornerNet focal loss drives every neighbor cell (`y < 1`) toward `p* = 0` rather than `p* = y`, breaking DARK's Gaussian assumption (CornerNet/CenterNet pair focal loss with a dedicated 2-channel L1 subpixel offset head).
- **Fix:** Add a lightweight 2-channel L1 subpixel offset head (for exact subpixel localization under focal loss) or invert $\delta / (1 + \delta^2)$ if keeping focal + DARK.

### B5. 3×3 max-pool equality (`heatmaps == window_maxima`) spawns duplicate objects on saturated plateaus
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `keypoint_detector.py:193-196`; `keypoint_grouping.py:112-121`
- **Mechanism:** Keeping every cell equal to the 3×3 maximum turns any adjacent tie at `p = 1.0` (guaranteed in FP16 export whenever `logit >= 6.8`) into multiple high-score candidates for the same keypoint, and every extra candidate spawns a duplicate false-positive object in `group_keypoint_candidates`.
- **Fix:** Run 3×3 NMS on heatmap logits before sigmoid (or suppress duplicate candidates within 1–2 cells of the same channel inside `group_keypoint_candidates`).

### B6. `compute_keypoint_boxes` dumps 100 % of single-keypoint false positives into `Extra Small`
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `evaluation/keypoints/object_keypoint_similarity.py:161-182`; `evaluation/detection/mean_average_precision.py:596-600`
- **Mechanism:** Any unmatched detection with 1 found keypoint (or collinear keypoints) gets `area = 0.0` (`side_share = 0.0`) and lands exclusively in `under_1_16` (`Extra Small`), contaminating `Extra Small` OKS mAP with single-keypoint FPs from objects of every size.

### B7. `HigherResolutionBranch` receives un-detached `tags` and raw logits (`2 * C` channels), corrupting AE tags
- **Severity:** Critical (upgraded from High after `512×512` GB10 training ablation) · **Status:** Confirmed empirically on GB10 (**`+1.93` points EMA OKS mAP**, `3.4×` lower pull loss, `2.35×` higher `inter/intra` tag separation with **`-2.2 %` fewer params and faster steps**)
- **Location:** `keypoint_detector.py:301-302,342-352`; `hrnet.py:429-432,465`
- **Mechanism:** Passing all `2 * C` channels (raw heatmap logits + **attached tags**) into `HigherResolutionBranch` deviates from official HigherHRNet (heatmaps only): stride-2 focal loss backprops directly into tag maps (overwhelming 4–7× diluted AE losses), doubles deconv input channels (`502` channels on `synthetic_shapes`), and feeds `-4.6..-10` background logits against `ConvTranspose2d` zero-padding along image borders.
- **GB10 Real `512×512` `C=243` `KeypointDetector` Ablation (33-class `synthetic_shapes`, 2 000 cosine steps, `B=16`, identical seed 42 & batch order):**
  - `E1` repo (`2C` raw logits + attached tags, `2 879 417` params, `1 156.4 s`): `hm = 0.6716`, `raw_pull = 0.0293`, LIVE `82.90 %` / EMA **`82.82 %`** OKS mAP@[0.5:0.95] (`EMA @0.5 = 94.52 %`, `fix@0.5 = 79.91 %`), tag `intra = 0.144`, `inter = 0.187` (`ratio = 1.30`).
  - **`E2` `B7` (`torch.sigmoid(hm_logits_s4).detach()`, `2 817 209` params = `-2.2 %` fewer, `1 131.9 s` faster):** `hm = 0.6588`, **`raw_pull = 0.0085` (`3.4×` lower!)**, LIVE **`84.73 %` (`+1.83` points)** / EMA **`84.75 %` (`+1.93` points!)** OKS mAP@[0.5:0.95] (`EMA @0.5 = 95.15 %` `+0.63` points, `fix@0.5 = 83.89 %` **`+3.98` points EMA!**), tag `intra` cut in half (`0.144 -> 0.068`), `inter = 0.207`, **`inter / intra` jumped `2.35×` (`1.30 -> 3.06`)**.
- **Fix:** Pass only the `C` detached sigmoid heatmap channels (`torch.sigmoid(heatmap_logits[0]).detach()`, never `tags`) into `HigherResolutionBranch`.

### B8. Bilinear upsampling of stride-4 `tags` mixes `43.75 %` unsupervised neighbor cells and wastes 4.08 GiB VRAM
- **Severity:** High (memory) / Low (accuracy) · **Status:** Memory waste confirmed; **nearest-cell `(rows//2, cols//2)` fix revised after `Iteration_6000` check (`-0.34` pts)**
- **Location:** `keypoint_detector.py:183-184,228`; `heatmap_targets.py:147-152`
- **Mechanism:** Inference bilinearly upsamples full `[B, C, H/4, W/4]` `tags` 2× to `[B, C, H/2, W/2]` (`4.08 GiB` FP32 at `B=64, C=243`) solely to gather `N = 30` peak scalars per channel. However, on `Iteration_6000` EMA (`1 024` test images), direct nearest-cell gather `(rows // 2, cols // 2)` shifted peak tags by `mean|Δtag| = 0.076` (`p95 = 0.208`) and dipped OKS mAP@[0.5:0.95] by **`-0.34` points** (`87.53 % -> 87.19 %` at `thr = 1.0`, `86.89 % -> 85.98 %` at `thr = 0.5`) because smooth bilinear interpolation slightly averages out single-cell tag noise.
- **Fix:** Replace full-map `F.interpolate(tags, scale_factor=2, mode="bilinear")` with **peak-only bilinear sampling via `F.grid_sample`** at the `N = 30` candidate coordinates — slashing memory `20 000×` (`4.08 GiB -> 0.0002 GiB`) with **bit-exact parity** to bilinear upsampling and zero accuracy loss!

### B9. Medium and low-severity KPT bugs
- **Single-keypoint objects dilute pull loss (`keypoint_losses.py:97-105`, Medium, Confirmed):** Objects with `keypoint_counts == 1` have `object_pull == 0.0` yet enter `present_objects.sum(dim=1)`; use `keypoint_counts >= 2` for pull while keeping `>= 1` for push.
- **Letterbox scale rounding drift, COCO integer keypoints, and `x = 0.0` flip drop (`preprocessing.py:184-196`, `coco_dataset.py:475-479`, `augmentations.py:1143-1144`, Medium, Confirmed):** See [general.md B2 & B9](general.md#b2-unrounded-scale-mismatch-between-preprocess_image-and-preprocess_boxes-restore_boxes_to_original_image).
- **Missing config check for flips/90° rotation without keypoint-pair swap (`keypoint_checks.py:265-288`, Medium, Confirmed):** Allows enabling `random_left_right_flip` on COCO with no warning, silently corrupting `50.00 %` of left/right labels.
- **`keypoint_channels.json` omits grouping thresholds (`keypoint_deployment.py:22-55`, `export_model.py:648-650`, Medium, Confirmed):** Exported artifact lacks `keypoint_threshold`, `tag_threshold`, and `object_score_threshold` needed by Triton clients.
- **`print_receptive_field_summary()` ignores HRNet (`task_model.py:55-101`, Low, Confirmed):** Traces only the 3-block stem (~18 px RF) and omits all 4 HRNet branches.

---

## Learning Hindrances

To stabilize convergence, improve tag separation, and eliminate wasted COCO compute, target these training issues.

### L1. Unfiltered empty-keypoint COCO images (`52.10 %`) + ~200× negative focal gradient spikes without gradient clipping
- **Severity:** Critical · **Status:** Confirmed by static code proof / Hypothesis on COCO AP gain
- **Location:** `coco_dataset.py:254,482-516`; `keypoint_losses.py:65-66`; `configuration_example.yaml:2`; `common_checks.py:81`
- **Mechanism:** `61 688` of `118 287` (`52.10 %`) COCO 2017 training images contain zero annotated keypoints and are never filtered out (wasting >52 % of compute and halving effective batch size). On empty or 1-keypoint batches, `compute_heatmap_loss` divides the negative loss summed over 22.3M cells by `clamp(min=1)` instead of `~200`, causing ~200× negative-gradient spikes with gradient clipping disabled.
- **Fix:** Filter zero-keypoint images on training splits when `load_keypoints=True` (keeping all images on val/test), and stabilize the focal denominator with an EMA positive count when `number_positives == 0`.

### L2. AE push loss missing `0.5` factor (`exp(-d^2)` vs `exp(-0.5 * d^2)`)
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`+36.0 %` inter-object tag separation when paired with B2 fix; must re-tune `tag_push_weight` or `tag_threshold = 1.0` per B2 caveat)
- **Location:** `vision_training/losses/keypoint_losses.py:112`
- **Mechanism:** Official Associative Embedding / HigherHRNet uses `exp(-0.5 * d^2)` ($\sigma = 1$). Using `exp(-d^2)` weakens push gradients by **3.7×** at `|Δh| = 2.0`, stalling separation right where safety margin above `tag_threshold = 1.0` is needed.
- **Fix:** Change to `torch.exp(-0.5 * tag_differences ** 2)`.

### L3. Under-dimensioned shared heatmap+tag head (`32 -> 34` on COCO; `128 -> 486` on Stage 0)
- **Severity:** High · **Status:** Confirmed by static code proof / Hypothesis on OKS gain
- **Location:** `keypoint_detector.py:294-296`; `hrnet.py:104-140`; `configuration_example.yaml:283`; `keypoint_detection_experiment_plan.md:51,89`
- **Mechanism:** `configuration_example.yaml` sets `hidden_width: 0` with `base_width: 32` even though `prediction_convolution` outputs `2 * 17 = 34` channels (strictly rank-deficient!), and Stage 0 projects `128 -> 486` channels while forcing translation-equivariant localization and instance-specific tagging through one shared `3×3` conv.
- **Fix:** Split `prediction_convolution` into separate lightweight heatmap and tag branches (e.g. `64 -> 243` heatmaps + `64 -> 243` tags: same hidden width, fewer FLOPs, zero task interference).

### L4. Additional KPT learning hindrances
- **Disabled horizontal flip & narrow `±5°` rotation (`augmentations.py:149,854-856`, `configuration_example.yaml:130,134`, High, Hypothesis):** Add config-driven `keypoint_flip_pairs` to unlock horizontal flipping (+2–4 AP on COCO) and allow wider rotation (`±30°`).
- **Unbalanced multi-stride heatmap sum (`keypoint_detector.py:180-182,373-377`, Medium, Confirmed / Hypothesis):** Summing stride-4 and stride-2 focal losses doubles heatmap-to-tag weight when `higher_resolution=True` (confounding Stage 4's on/off comparison), and bilinear upsampling of sharp stride-4 focal peaks pulls averaged stride-2 peaks toward stride-4 centers. Average over strides (`sum / len`) and test pure stride-2 decoding weight.
- **Uniform weight decay on BN & `-4.595` focal prior bias (`base_trainer.py:806-843`, Medium, Confirmed):** See [general.md L1](general.md#l1-global-weight_decay-is-applied-to-normalization-layers-biases-and-embeddings).

---

## Metric And Evaluation Hindrances

Should multi-person grouping drop valid detections or summary accuracy look oddly high compared to OKS mAP, inspect these grouping and scoring rules.

### M1. Grouping order, unweighted tag mean, missing-keypoint refinement, and `sum / K` deployment cutoff
- **Severity:** High · **Status:** Confirmed statically and empirically on GB10 (`Iteration_6000` `1 024` images: **`+0.18` pts @0.5 / `+0.20` pts @0.75 / `+0.06` pts @[0.5:0.95]** with zero retraining)
- **Location:** `vision_training/models/keypoints/keypoint_grouping.py:48,104,119,126`
- **Mechanism:** Fixed manifest channel order lets noisy/occluded head keypoints (`nose, eyes, ears`) seed object tags before reliable torso joints; `np.mean(tags)` weights `0.101` peaks equally with `0.99` peaks; no tag-guided refinement recovers sub-threshold keypoints; and `object_score = sum(scores) / K` with `object_score_threshold = 0.2` makes any COCO person with `<= 3` visible keypoints (`max = 3/17 = 0.176 < 0.2`) impossible to detect. Tested zero-retrain on converged `Iteration_6000` EMA (`1 024` test images): combining `B1` invalid-edge masking + `M1` descending max-score channel order + score-weighted mean tag (while keeping `np.round(d)` per [B3](#b3-nproundtag_distances-disables-tag-discrimination-at-tag_threshold-05-and-inside-0-05)) beat repo at **`96.33 %` @0.5 (`+0.18` points), `87.42 %` @0.75 (`+0.20` points), and `87.59 %` @[0.5:0.95] (`+0.06` points)**.
- **Fix:** Process channels per image in descending max-candidate-score order (dataset-agnostic) and compute score-weighted mean tags.

### M2. Score-less oracle matching decouples `Matched Objects`, `PCK@0.05`, and `Mean OKS` from precision
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `object_keypoint_similarity.py:184-210`; `keypoint_trainer.py:267`
- **Mechanism:** Runs maximum-OKS 1-to-1 matching across all unthresholded grouped fragments (`object_score_threshold = 0.0`), allowing hundreds of noisy low-score predictions to inflate `Matched Objects`, `PCK@0.05`, and `Mean OKS` even when OKS mAP is low.

---

## Performance, Throughput, And Memory Optimizations

Fixing `compute_heatmap_loss` and training-mode `sigmoid` is essential before launching two parallel `B=64, C=243` Stage-0 runs inside the Spark's 121 GiB unified memory.

### P1. `compute_heatmap_loss` materializes ~40–62 GiB of FP32 intermediates per launch at `B=64, C=243, 512 px`
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`torch.compile` cuts runtime **`21.3×`** and peak VRAM **`8.1×`**!)
- **Location:** `vision_training/losses/keypoint_losses.py:49-66`
- **Mechanism:** One FP32 `[64, 243, 256, 256]` tensor is `4.08 GiB`. Measured directly on GB10 (`C=243`, BF16 forward+backward):
  - Stride-4 (`128×128`): `B=16 -> 125.27 ms / 3.87 GiB`, `B=32 -> 247.84 ms / 7.72 GiB`, **`B=64 -> 510.61 ms / 15.43 GiB`**.
  - Stride-2 (`256×256`): `B=8 -> 248.46 ms / 7.72 GiB`, **`B=16 -> 495.70 ms / 15.43 GiB`**, **`B=32 -> 987.16 ms / 30.85 GiB`** (scaling linearly to **`~1 974 ms` / `~61.70 GiB`** at `B=64` for stride-2 alone!).
  - **`torch.compile(compute_heatmap_loss)`** on the exact same `C=243, H=256, B=16` input dropped runtime from **`495.70 ms -> 23.29 ms` (`21.3×` faster)** and peak VRAM from **`15.426 GiB -> 1.898 GiB` (`8.1×` less VRAM — saving ~`54 GiB` at `B=64`)**!
- **Fix:** Decorate/wrap `compute_heatmap_loss` with `@torch.compile` (or compute `positive_losses` only on `logits[positive_cells]` + custom autograd), immediately unlocking two parallel `B=64` Stage-0 runs on the Spark.

### P2. Unused `torch.sigmoid` heatmaps computed and retained during training (`2.55–5.10 GiB` wasted per launch)
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/models/keypoints/keypoint_detector.py:343-359`
- **Mechanism:** Computes autograd-tracked `torch.sigmoid` for stride-4 and stride-2 heatmaps on every training step even though all losses take raw `heatmap_logits` and `tags`. Gate `torch.sigmoid` strictly inside the `ground_truth_keypoints is None` inference branch.

### P3. 6 GPU-to-CPU syncs per step in `build_keypoint_targets` + unused H2D transfers
- **Severity:** High · **Status:** Confirmed sync points / Hypothesis on exact speedup
- **Location:** `heatmap_targets.py:66-68,121-136`; `keypoint_trainer.py:167-175`
- **Mechanism:** Boolean indexing `[valid]` and `[inside]` causes 6 CUDA syncs per step, `121-124` loops over `B` launching `2 * B` tiny copy kernels, and `prepare_batch` moves unused `image_windows` and per-image `bounding_boxes` to GPU.
- **Fix:** Replace boolean indexing in `draw_gaussian_heatmaps` with `torch.where(inside, flat_indices, 0)` and `torch.where(inside, values, 0.0)` (zero syncs under `reduce="amax"`), collate padded `[B, M, K, 3]` keypoints on CPU, and skip transferring unused `image_windows`.

### P4. Synchronous single-threaded CPU grouping stalls GPU and runs SciPy Hungarian on empty `(0, M)` and trivial `(1, M)` channels
- **Severity:** High · **Status:** Confirmed empirically on GB10 (**`2.18×` faster**: `0.5555 s -> 0.2547 s` across `1 024` real `C=243` test images with bit-identical OKS mAP)
- **Location:** `keypoint_grouping.py:42-63,104-109`; `keypoint_trainer.py:259-269`
- **Mechanism:** `group_keypoint_candidates` invokes `linear_sum_assignment` on empty `(0, M)` channels (~80–90 % of 243 channels) and trivial `1×M` channels (~86 % of active classes on `synthetic_shapes`), blocking the GPU synchronously on the main thread across 40 000 images/checkpoint (with EMA). Skipping empty channels and fast-pathing `n == 1` cut grouping time on all `1 024` `Iteration_6000` test images from **`0.5555 s` to `0.2547 s` (`2.18×` faster)** with bit-identical OKS mAP.
- **Fix:** Skip empty channels (`if not kept.any(): continue`), add an $O(M)$ `argmin` fast path for `n == 1` or `m == 1`, and overlap CPU grouping across a `ThreadPoolExecutor` (SciPy releases the GIL).

### P5. HRNet kernel overhead and augmentation/loader CPU bottlenecks
- **Severity:** High / Medium · **Status:** Confirmed structure / Hypothesis on exact speedup
- **Location:** `hrnet.py:240-248,450-452`, `convolution_block.py:228-230,358-360`, `augmentations.py:1364-1543`, `coco_masks.py:29-79`, `coco_dataset.py:475-479`
- **Mechanism:**
  1. **HRNet compute & launch overhead (High):** 216 per-conv SE blocks in HRNet-W32, `hidden_width=256` at `256×256` stride 2 (~261 GFLOPs + 4 GiB activations at `B=64`), and ~400+ eager NCHW kernels without `channels_last` or `torch.compile`.
  2. **Augmentation & loader overhead (Medium):** `vision_functional.rotate` on `[x, y, x, y]` point-boxes executes H2D copies and rotates 4 redundant corners per keypoint (replace with 2-line scalar `cos/sin` rotation on GPU); pure-NumPy `fill_polygon_part` rasterizes ~113k COCO `ignored_regions` on 1 worker where `cv2.fillPoly` is ~10–30× faster; `coco_dataset.py:475-479` round-trips keypoints through Python lists instead of NumPy scaling.
