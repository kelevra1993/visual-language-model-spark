# Frame Selection (`SEL`) Audit

If you train, evaluate, or deploy frame selectors (`frame_selection`, selecting the best $N$ frames for each wanted class in a sequence), this report details every SEL-specific bug, learning hindrance, metric flaw, and performance bottleneck from a read-only code audit (`2026-11-29`) updated with idle-GPU probes, converged-checkpoint checks, and real `FrameSelector` ablations on NVIDIA GB10 (`2026-12-03`–`2026-12-04`). General pipeline findings live in [general.md](general.md), and shared sequence-core details (`encode_frames`, `SequenceBatchNormalization`, `TransformerTemporalModule`, `TemporalConvolutionModule`) also cross-reference [sequence_classification.md](sequence_classification.md).

## Table Of Content
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)

---

## Priority Overview

Before reading the detailed breakdowns, use this table to triage the highest-impact frame selection issues.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| B1 | Bug | Critical | Confirmed | `frame_selection_deployment.py:46-48,79-80`, `export_model.py:575-580` | `build_decoding_settings` hardcodes `use_averaged_weights=False`, silently deploying non-EMA thresholds (or `[0.0] * W`) for EMA exports |
| L1 | Learning / Math | Critical | Confirmed (GB10) | `losses/sequence_losses.py:46-82`, `frame_selector.py:88-91` | Real `FrameSelector` (`256 px`, 1 200 steps): Hungarian log-odds `z_c - z_u` + balanced CE jumped **`93.33 % -> 96.83 %` H_acc (`+3.50` pts)** and **`84.50 % -> 92.50 %` exact seq (`+8.00` pts, error halved!)**; `log_softmax` refuted (`84.00 %` exact) |
| M1 | Metric / Eval | Critical | Confirmed | `frame_selection_trainer.py:505-518,541-566`, `frame_selection_metrics.py:141-183` | Deployment confidence thresholds are fit on the test split, scored on the same test split, and exported directly to Triton (selection bias) |
| B2 | Bug | High | Confirmed | `run_name.py:541-559`, `frame_selection_trainer.py:145-147`, `base_trainer.py:3348` | `unselected_category` is omitted from the run name, so resuming with a changed `unselected_category` silently overwrites `model.wanted_class_mask` with the old checkpoint's buffer |
| B3 | Bug | High | Confirmed | `models/sequence/frame_selection_decoding.py:23,88-90` | `decode_hungarian_selection` clips probabilities at `1e-12` before `log`, creating gain saturation ties on confident frames and rank collapse (swapped picks) on low-probability frames |
| B4 | Bug | High | Confirmed | `models/sequence/frame_selection_decoding.py:131-140` | `decode_greedy_selection` fills under-selected classes in fixed ascending class-index order rather than global probability order |
| L2 | Learning | High | Confirmed (GB10) | `configurations/frame_selection/configuration_example.yaml:115,312`, `frame_selection_trainer.py:157-158` | Real `FrameSelector`: adding balanced CE to Hungarian log-odds (`F3`) jumped step-400 H_acc **`+13.34` pts** (`87.67 %` vs `74.33 %`) and step-1200 exact seq **`+8.00` pts** (`92.50 %` vs `84.50 %`); batch `Accuracy` masks collapse |
| L3 | Learning | High | Confirmed | `configurations/frame_selection/configuration_example.yaml:135-146` | Default `random_left_right_flip: True` (`p = 0.5`) and `random_crop: True` (`p = 0.25`) risk corrupting orientation-dependent and framing-quality labels |
| M2 | Metric / Eval | High | Confirmed | `sequence_dataset.py:175-193,315-338`, `frame_selection_metrics.py:148,165-177` | Dataset loader rejects any sequence missing a wanted class, so `low_confidence` thresholds are never calibrated against absent-class sequences |
| P1 | Performance | High | Confirmed (GB10) | `frame_encoder.py:54-60`, `temporal_modules.py:225`, `classification_head.py:200-202` | Up to 6 mid-forward GPU-to-CPU sync stalls/step (`RecurrentTemporalModule` `.cpu()` sync `+27.7–37.3 %`, `encode_frames` `+1.04 ms` on GB10) |
| P2 | Performance / Memory | High | Confirmed / Hypothesis | `frame_selection_trainer.py:175-178,248-277,470-498`, `frame_selection_decoding.py:230-231` | Eval loop runs per-sequence GPU syncs, decodes twice when `error_dumps` is on, accumulates `float64` probabilities, and computes $O(T^2 W)$ ranks |

---

## Bugs

In order to prevent silent EMA threshold mismatches, resume buffer corruption, and Hungarian/Greedy decoding defects, fix these verified bugs first.

### B1. `build_decoding_settings` hardcodes `use_averaged_weights=False`, deploying non-EMA thresholds for EMA exports
- **Severity:** Critical · **Status:** Confirmed by static code proof
- **Location:** `vision_training/deployment/frame_selection_deployment.py:46-48,79-80`; `vision_training/deployment/export_model.py:575-580`
- **Mechanism:** `export_experiment` passes `use_averaged_weights` for classification and detection threshold lookup, but omits it when calling `build_decoding_settings`. Line 80 hardcodes `use_averaged_weights=False`, bundling non-EMA thresholds with the exported EMA network — or dropping all thresholds to `[0.0] * W` (disabling low-confidence flagging) when only EMA was evaluated (cross-ref [general.md B6](general.md#b6-exporting-a-frame-selector-with---use_averaged_weights-silently-embeds-trained-weight-thresholds)).
- **Fix:** Add `use_averaged_weights: bool` to `build_decoding_settings` and forward it from `export_model.py:577` into `find_evaluation_file`.

### B2. `Selection.unselected_category` is absent from the run name, silently corrupting `wanted_class_mask` on resume
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `configuration_processing/run_name.py:541-559`; `trainers/frame_selection_trainer.py:145-147`; `trainers/base_trainer.py:3348`
- **Mechanism:** `build_frame_selection_sections` encodes only `FPC` and `SLW`. If `unselected_category` changes on resume, `load_state_dict` overwrites `model.wanted_class_mask` with the old checkpoint's buffer, causing `FrameSelector`'s selection loss and exported `model.get_unselected_class_index()` to disagree with `FrameSelectionTrainer.unselected_class_index`.
- **Fix:** Encode `unselected_category` in the run name (or assert `model.get_unselected_class_index() == self.unselected_class_index` immediately after `load_state_dict`).

### B3. `decode_hungarian_selection` clips probabilities at `1e-12` before `log`, creating gain saturation ties and low-probability swapped picks
- **Severity:** High (regime-dependent; triggers when `|Δz| > 27.6` in FP32, `> 11–16` in FP16, or on very hard low-prob classes) · **Status:** Confirmed statically (on converged `Iteration_2000` synthetic shapes, `max|logit| = 19.12 < 27.6`, so all Hungarian variants tied at `98.17 %` / `95.50 %` exact)
- **Location:** `vision_training/models/sequence/frame_selection_decoding.py:23,88-90`
- **Mechanism:** Although $\log p(f, c) - \log p(f, u) \equiv z_{f, c} - z_{f, u}$, computing it from post-softmax probabilities clipped at `1e-12` breaks down at both tails:
  1. **Confident-frame saturation:** Whenever `p(f, u) < 1e-12` ($z_{f,c} - z_{f,u} \gtrsim 27.6$ in FP32, or as low as `11–16` in FP16 where `p(f, u)` underflows to `0.0`), gains saturate identically to `+27.631` and `linear_sum_assignment` breaks ties by arbitrary frame index instead of logit margin.
  2. **Low-probability rank collapse:** When all frames have `p(f, c) < 1e-12` for a hard class, `log(clip(p, 1e-12))` is constant `-27.631`, so `gains[f, c] = -27.631 - log(p(f, u))` ranks frames solely by **lowest unselected probability** — actively steering the Hungarian solver onto frames belonging to *other* wanted classes (swapped picks!).
- **Fix:** Pass FP32 `class_logits` (or `log_softmax`) into the decoder so gains are exact `logits[:, wanted] - logits[:, [unselected]]` with zero underflow; if restricted to probabilities, lower `MINIMUM_PROBABILITY` to `np.finfo(np.float32).tiny` as an interim mitigation.

### B4. `decode_greedy_selection` completes under-selected classes in fixed ascending class-index order
- **Severity:** High · **Status:** Confirmed by static code proof (tied at `98.33 %` / `95.50 %` exact on converged `Iteration_2000` synthetic shapes where under-selection rarely triggered)
- **Location:** `vision_training/models/sequence/frame_selection_decoding.py:131-140`
- **Mechanism:** After trimming over-predicted classes, line 132 loops `for wanted_index, class_index in enumerate(wanted_class_indices):`. Class `0` can therefore steal a free frame with `p(f, c0) = 0.03` that class `1` strongly preferred at `p(f, c1) = 0.48` (merely because `p(f, u) = 0.49`), making Greedy Selection Accuracy depend on class order in `label_mapping.json`.
- **Fix:** Sort all `(frame, deficient_class)` pairs by descending probability (or descending $p(f, c) / p(f, u)$) and assign globally.

### B5. Medium-severity SEL bugs
- **Unvalidated `class_thresholds.json` class count & silent `[0.0] * W` fallback (`frame_selection_deployment.py:81-98,118-123`, Medium, Confirmed):** `build_decoding_settings` does not verify `len(class_thresholds) == len(wanted_class_indices)` or `unselected_class`; when a checkpoint is unevaluated, it sets `[0.0] * W`, marking every production pick high-confidence instead of `[None] * W` (fail-safe low-confidence) or refusing export.
- **`export_parity.py` never tests `frame_selection_decoder_backend.py` or `frame_selector_<format>_ensemble` (`export_parity.py:924,944-962`, `export_model.py:694-700`, Medium, Confirmed):** Parity checks only the raw neural network (`decoding_settings=None`), leaving Triton decoder `config.pbtxt`, ensemble wiring, and Python backend SciPy execution completely untested during export.
- **`TransformerTemporalModule` non-zero padding outputs (`temporal_modules.py:316-328`, `export_formats.py:33-34,249-251`, Medium, Confirmed):** Leaves non-zero activations in padded slots when `keep_time_axis=True`. Note: `is_causal=True` + `src_key_padding_mask` was verified NaN-free in both `train()` and `eval()` (FP32 and BF16) on PyTorch 2.14.0+cu130 GB10.

---

## Learning Hindrances

Whenever a frame selector reaches low `selection_loss` while still picking the wrong frames, or collapses into predicting `unselected` everywhere, inspect these causes.

### L1. Gauge-invariance mismatch in `compute_frame_selection_loss` decouples selection loss from per-frame CE and Hungarian decoding
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (Hungarian log-odds `61.72 %` vs repo `CE + raw logits` `46.88 %`; **`F.log_softmax` refuted** at `38.80 %`)
- **Location:** `vision_training/losses/sequence_losses.py:46-82`; `vision_training/models/sequence/frame_selector.py:88-91`
- **Mechanism:**
  1. Per-frame softmax $p(t, c)$, per-frame CE, top-$k$ ranking, greedy decoding, and Hungarian gain $\log p(t, c) - \log p(t, u) = z_{t, c} - z_{t, u}$ are all strictly invariant to adding any per-frame scalar offset $\delta_t$ to all $K$ logits of frame $t$.
  2. `compute_frame_selection_loss` (`lines 68-79`) applies `log_softmax(..., dim=1)` directly to **raw logits** $z_{t, c}$, which is **not** invariant to $\delta_t$. The network can minimize `selection_loss -> 0` merely by shifting a shared frame-level offset $\delta_t$ upward on wanted frames (raising `unselected` together with wanted classes) without improving $p(t, c)$ or Hungarian gain.
  3. **Concrete proof:** For `z = [[[10, 12, 0], [2, 0, -5]]]` (class 1 = unselected, class 0 = wanted, true frame = 0), frame 0 has $p(0, A) = 0.119$ and Hungarian gain `-2.0` while frame 1 has $p(1, A) = 0.881$ and gain `+2.0`. Yet `compute_frame_selection_loss` evaluates to **`0.000335`** (almost zero gradient!) while **every decoder picks the wrong frame** (`0.00 %` accuracy).
  4. **GB10 Real `FrameSelector` Ablation (CNN + BiGRU, `256×256` real `synthetic_selected_shapes`, 2 000 train / 200 test sequences, 1 200 cosine steps, `B=12`, seed 42; consistent with earlier synthetic 300-step probe `+14.84` pts):**
     - `F1` repo (`CE + raw logits`): step 400 `74.33 %` (`52.00 %` exact), step 1200 **`93.33 %` H_acc (`84.50 %` exact seq, `93.33 %` G_acc)**.
     - `F4` (`CE + F.log_softmax(logits, dim=-1)` — **REFUTED**): step 400 `68.17 %` (`44.50 %` exact), step 1200 **`93.50 %` H_acc (`84.00 %` exact — worse than repo!)** — **do NOT use `log_softmax`**, because its hard `0.0` upper ceiling saturates high-probability frames!
     - `F2` (`L1: CE + Hungarian log-odds z_c - z_u`): step 800 `92.00 %` (`81.50 %` exact), step 1200 **`94.33 %` H_acc (`+1.00` point; `86.00 %` exact `+1.50` points)**.
     - `F5` (`L1: Hungarian log-odds only`): step 400 `84.33 %` (`+10.00` points), step 1200 **`96.83 %` H_acc (`+3.50` points; `90.50 %` exact `+6.00` points; `96.67 %` G_acc)**.
     - **`F3` (`L1 + L2: balanced CE + Hungarian log-odds`):** step 400 **`87.67 %` (`+13.34` points; `71.50 %` exact `+19.50` points!)**, step 1200 **`96.83 %` H_acc (`+3.50` points; `92.50 %` exact seq `+8.00` points — cutting exact sequence errors in half from `15.50 %` to `7.50 %`!)**.
  5. When `frames_per_class = N > 1`, `target_distributions = true_frames / N` (`line 76`) also imposes a $\log N$ loss floor and penalizes uneven scores among valid true frames instead of simply ranking all $N$ true frames above non-true frames.
- **Fix:** Replace raw `logits` at `sequence_losses.py:65` strictly with the exact unbounded Hungarian log-odds `logits - logits[..., unselected_class_index : unselected_class_index + 1]` (never `log_softmax`), restoring exact gauge invariance and 1-to-1 alignment with Hungarian decoding.

### L2. Extreme `94.00 %` background imbalance with `class_weighting: "none"` and uninformative batch `Accuracy`
- **Severity:** High · **Status:** Confirmed empirically on GB10 (real `FrameSelector`: balanced CE + log-odds `F3` gained **`+13.34` pts** at step 400 and **`+8.00` pts exact seq** at step 1200 over repo `F1`, and `+2.00` pts exact seq over log-odds-only `F5`)
- **Location:** `configurations/frame_selection/configuration_example.yaml:115,312,336`; `frame_selection_trainer.py:157-158`; `sequence_labelling_trainer.py:48-62`
- **Mechanism:** In a 50-frame sequence with 3 wanted classes and `frames_per_class = 1`, `94.00 %` of frames are `unselected`, so unweighted `classification_loss` suppresses wanted-frame probabilities (fighting `selection_loss` and compressing thresholds). Meanwhile, `compute_batch_metrics` inherits raw per-frame `Accuracy`, which reports `~94.00 %` even for a collapsed all-`unselected` model between `weight_saving_iterations` (every 10 000 steps).
- **Fix:** Track batch `Selection Accuracy` (or wanted-class recall / `Mean True Frame Rank`) during training, and benchmark balanced or inverse-square-root class weighting alongside gauge-invariant `selection_loss`.

### L3. Default `random_left_right_flip: True` and `random_crop: True` risk corrupting view-angle and framing labels
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/configurations/frame_selection/configuration_example.yaml:135-146`
- **Mechanism:** Enables `random_left_right_flip` (`p = 0.5`) directly below its own inline warning (`line 135`) and enables `random_crop` (`p = 0.25`, cutting 25 % off borders), risking label corruption whenever classes distinguish left/right views or best framing. Default both to `False`.

### L4. Shared sequence optimization hindrances
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `configuration_example.yaml:82-104,262-277`; `base_trainer.py:836-843`; `temporal_modules.py:362-400`
- **Mechanism:** Same shared sequence issues as [sequence_classification.md L3–L4](sequence_classification.md#l3-no-gradient-clipping-for-bptt-and-default-lstm-forget-gate-bias-00): unclipped BPTT in 2-layer BiGRU/LSTM, constant Adam with zero warmup/WD and EMA off, uniform weight decay on norms/biases/positional embedding, and unnormalized non-residual TCN.

---

## Metric And Evaluation Hindrances

If deployed Triton `low_confidence` flags miss bad picks on unseen sequences or precision falls below `99.00 %`, check these calibration gaps.

### M1. Test-split threshold leakage deployed directly to Triton
- **Severity:** Critical · **Status:** Confirmed by static code proof
- **Location:** `frame_selection_trainer.py:505-518,541-566`; `frame_selection_metrics.py:141-183`; `frame_selection_deployment.py:79-85`
- **Mechanism:** `find_selection_thresholds` optimizes `class_thresholds.json` on the test split, reports `Recall @ P99 %` and `low_confidence` flags on that exact same split, and deploys that file to Triton. Finite-sample selection bias inflates reported recall and causes production precision to drop below `99.00 %`.
- **Fix:** Fit `class_thresholds.json` on a held-out validation/calibration split and report both empirical test precision and test recall at those frozen thresholds.

### M2. Dataset check forbids absent-class sequences, leaving `low_confidence` uncalibrated for missing views
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `sequence_dataset.py:175-193,315-338`; `frame_selection_metrics.py:148,165-177`
- **Mechanism:** `SequenceDataset` refuses any split where a wanted class does not appear *exactly* `frames_per_class` times — even though `low_confidence` thresholds exist specifically to catch sequences holding no good frame of a class (`frame_selection_metrics.py:148`) and both `compute_frame_selection_loss` (`sequence_losses.py:80`) and `compute_selection_metrics` (`frame_selection_metrics.py:67-84`) already handle `0` true frames gracefully!
- **Fix:** Allow absent-class sequences (`0` true frames for one or more wanted classes) in validation and test splits so thresholds calibrate against forced background picks.

### M3. Additional medium and low-severity SEL metric hindrances
- **Silent exclusion of long test sequences & lack of temporal-distance metric (`sequence_dataset.py:304-308`, `frame_selection_metrics.py:63-85`, Medium, Confirmed):** Long test sequences are dropped without recording the count in `Results.txt` / `evaluation_summary.csv`; exact frame-index matching penalizes a `±1`-frame shift identically to a 30-frame error (logging `Mean Temporal Distance` on wrong picks separates near-adjacent ambiguity from semantic errors).
- **Floating-point round-trip in `find_selection_thresholds` (`frame_selection_metrics.py:173-182`, `threshold_finder.py:14-15,51`, Low, Confirmed):** Calls `find_class_thresholds` then rescales recall instead of passing `number_positives=number_true_frames` directly to `find_score_threshold`.

---

## Performance, Throughput, And Memory Optimizations

To remove mid-forward stalls, double evaluation decoding, and single-threaded Triton bottlenecks, apply these optimizations.

### P1. Up to 6 mid-forward GPU-to-CPU sync stalls per training step
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`RecurrentTemporalModule` `.cpu()` sync adds `+27.7–37.3 %`; `encode_frames` mask adds `+1.04 ms` / `+1.63 %`)
- **Location:** `frame_encoder.py:54-60`; `temporal_modules.py:225`; `classification_head.py:200-202`; `augmentations.py:1012`; `metric_tracking.py:159,191`
- **Mechanism:** Under `fully_connected_normalization: "batch"`, every training step executes 3 `nonzero()` syncs in `encode_frames`, 1 `.sum(dim=1).cpu()` sync in `RecurrentTemporalModule`, and 2 more `nonzero()` syncs in `ClassificationHead.forward` (`features[feature_mask]`), plus `B` syncs in `shuffle_frames` when active and `.item()` syncs in `metric_tracking`. Precomputing CPU `sequence_lengths` and flat `real_frame_indices` in `collate_padded_sequences` eliminates all 6 mid-forward syncs.

### P2. Eval bottlenecks: per-sequence GPU syncs, duplicate decoding under `error_dumps`, `float64` probabilities, and $O(T^2 W)$ ranking
- **Severity:** High · **Status:** Confirmed by static code proof / Hypothesis on exact speedup
- **Location:** `frame_selection_trainer.py:175-178,248-277,470-498`; `frame_selection_decoding.py:230-231`
- **Mechanism:**
  1. `get_sequence_predictions` runs inside `for sample_index in sample_indices:` doing `3 * B` per-sequence GPU syncs and casting probabilities to `float64` (2× RAM vs `float32`).
  2. When `error_dumps.activated: True`, `dump_errors` calls `get_sequence_predictions` a **second time** (`3 * B` more syncs) and runs Hungarian decoding per sequence — which `compute_evaluation_results` then runs again across every sequence!
  3. `compute_frame_ranks` broadcasts a `[T, T, W]` boolean matrix ($O(T^2 W)$) instead of $O(T \log T \cdot W)$ via `scipy.stats.rankdata(-class_probabilities, method="min", axis=0)`.
- **Fix:** Bulk-transfer `[B, T, K]` `float32` probabilities and lengths once per batch, reuse accumulated arrays and cached selections in `dump_errors`, and replace `compute_frame_ranks` with `rankdata`.

### P3. Medium-severity SEL optimizations
- **Triton Python backend single instance & Python loops (`frame_selection_deployment.py:175`, `frame_selection_decoder_backend.py:83-95`, `frame_selection_decoding.py:186-214`, Medium, Confirmed):** Hardcodes `KIND_CPU count: 1` (single GIL process for all concurrent requests), runs full `np.argsort` instead of `np.argpartition` for top-$k$ candidates, and loops per class in `gather_frame_probabilities`. Also shares `benchmark_speed`'s masked-vs-padded FPS mismatch ([sequence_comparison.md B2](sequence_comparison.md#b2-benchmark_speed-compares-masked-real-frame-pytorch-evaluation-against-unmasked-padded-frame-exports)).
- **Unbucketed sequence padding & GPU augmentation of black padding frames (`sequence_dataset.py:110-142`, `augmentations.py:764-787,938-947`, Medium, Confirmed):** Same fix as [sequence_classification.md P2](sequence_classification.md#p2-unbucketed-padding-triple-cpu-collate-copy-gpu-padding-augmentation-and-serial-single-thread-decoding).
