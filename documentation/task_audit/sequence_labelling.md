# Sequence Labelling (`M2M`) Audit

If you train, evaluate, or export frame-level sequence labellers (`sequence_labelling`, one class per frame), this report covers every M2M-specific bug, learning hindrance, metric flaw, and performance bottleneck from a read-only code audit (`2026-11-29`) updated with idle-GPU probes on NVIDIA GB10 (`2026-12-03`). General infrastructure findings live in [general.md](general.md), and shared sequence-core findings (`encode_frames` syncs, padding/collation copies, `SequenceBatchNormalization`, `benchmark_speed` padded mismatch, long-sequence dropping, Triton ragged batching, BPTT clipping, Transformer/TCN gaps) are detailed in [sequence_classification.md](sequence_classification.md) and summarized below where they hit M2M hardest.

## Table Of Content
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)
- [Verified Non-Issues](#verified-non-issues)

---

## Priority Overview

Before reading the detailed breakdowns, use this table to triage the highest-impact M2M findings.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| P1 | Performance | Critical | Confirmed | `sequence_labelling_trainer.py:231-258`, `sequence_dataset.py:397,437`, `configuration_example.yaml:46` | `build_prediction_rows` (`save_predictions: True` by default) unpickles every sequence `2 × T` times (700 000 unpickles on 50k × 7 frames) and runs ~25M scalar reads |
| P2 | Performance / Memory | Critical | Confirmed (GB10) | `frame_encoder.py:51-60`, `temporal_modules.py:225`, `classification_head.py:200-202`, `sequence_dataset.py:110-142` | Mid-forward CUDA syncs (`RecurrentTemporalModule` `+27.7–37.3 %`, `encode_frames` `+1.04 ms`), `SequenceBatchNormalization` (`11.44×` slower in BF16), padding waste, and triple collate copy |
| B1 | Bug / Learning | High | Confirmed | `losses/sequence_losses.py:13-44` | `compute_sequence_labelling_loss` denominator ignores `label_smoothing` weight shift (~330× smoothing amplification on majority frames under balanced weights) and jitters on small batches |
| B2 | Bug | High | Confirmed | `sequence_dataset.py:292-294,312-323`, `sequence_metrics.py:23-25`, `sequence_labelling_trainer.py:214-229` | All-unlabelled M2M sequences (`all(-100)`) are never filtered: they pollute BN stats, emit zero loss/accuracy, and render `"0/0 labelled frames right"` in green |
| B3 | Bug / Numerical | High | Confirmed (revised on GB10) | `sequence_model.py:106`, `classification_losses.py:92`, `temporal_modules.py:200-203,289-293`, `sequence_normalization.py:63-84` | Structural FP16 sensitivity: flattened 2 304+ LSTM dot-products, FP16 `softmax`, unnormalized Pre-LN Transformer/TCN, and TensorRT FP16 cast-stripping on `centred_input.square()` (PyTorch eager upcasts to FP32) |
| B4 | Bug | High | Confirmed | `temporal_modules.py:326-327` + shared sequence core (`sequence_classification.md` B1–B3) | `TransformerTemporalModule` leaves non-zero values in padded slots when `keep_time_axis=True`; inherits `benchmark_speed` padding mismatch, dropped long test sequences, and `max_len == 1` ONNX crash |
| P3 | Performance / Memory | High | Confirmed | `sequence_labelling_trainer.py:97-112`, `sequence_classification_trainer.py:235-237` | `accumulate_evaluation_batch` casts all frame probabilities to `float64` (2× RAM), does CPU→GPU→CPU roundtrips, recomputes `argmax` 4×; `augment_batch` runs no-op `torch.gather` every step |
| L1 | Learning | High | Confirmed | `base_trainer.py:2934-2935`, `temporal_modules.py:200-203,281-293,361-396` | Unclipped BPTT + LSTM forget-gate bias `0.0` (4 full-collapse runs in M2M sweep); bare TCN missing residuals/norm; Pre-LN Transformer missing final `LayerNorm` |
| M1 | Metric / Learning | Medium | Confirmed | `segment_metrics.py:48,93-186`, `sequence_labelling_trainer.py:317-378` | `Segment F1` is micro-averaged only (hiding minority events) and ignores deployed thresholds; no temporal smoothness regularization to curb 1-frame flicker |

---

## Bugs

In order to keep M2M losses, dataset filtering, and FP16 exports mathematically sound, fix these verified bugs first.

### B1. `compute_sequence_labelling_loss` distorts `label_smoothing > 0` with `balanced` weights and jitters on small batches
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/losses/sequence_losses.py:13-44`; `losses/classification_losses.py:96-109`
- **Mechanism:**
  1. When `label_smoothing = ε > 0` and `class_weighting: "balanced"`, `F.cross_entropy(..., reduction="none")` puts `(1 - ε) * w[y_i] * (-log p[y_i]) + (ε / K) * Σ_c w[c] * (-log p[c])` on frame $i$, yet line 42–43 divides by `Σ_i w[y_i]`. When majority class `no_change` has `w[0] = 0.03` and 70 event classes have `w[c] = 10.0` (`mean(w) ≈ 9.86`), majority-frame batches amplify the smoothing term by **`~330×`** relative to minority-frame batches and break parity with `F.cross_entropy(..., reduction="mean")`.
  2. Even with `label_smoothing == 0`, normalizing by batch-local `frame_weights.sum()` at default `batch_size: 8` cancels `w[0]` completely on any pure-majority batch, giving majority frames up to 35× higher gradient weight than intended.
  3. Clamping the denominator to `torch.finfo(torch.float32).tiny` (`1.175e-38`) creates an `8.5e37` backward multiplier on all-ignored batches (FP16 hazard).
  4. Pooling all frames flat gives a 50-frame sequence 25× more gradient than a 2-frame sequence.
- **Fix:** Match PyTorch's exact weighted smoothing denominator `((1 - ε) * w[y_i] + ε * w.mean()) * labelled_frames` (or divide by `labelled_frames.sum()` since `E[w_y] == 1`), and guard zero-labelled batches with `torch.where(denom > 0, num / denom.clamp(min=1e-12), num * 0.0)`.

### B2. All-unlabelled M2M sequences (`all(label == -100)`) are never filtered out
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/sequence/sequence_dataset.py:292-294,312-323`; `sequence_metrics.py:23-25`; `sequence_labelling_trainer.py:214-229`
- **Mechanism:** `SequenceDataset.__init__` filters unmapped categories only when `label_type == "sequence"` (M2O). An M2M sequence whose frames are all unmapped (`-100`) stays in the dataset: during training it updates `BatchNorm2d` stats while contributing zero gradient and returning `0.0` accuracy/loss if it forms a batch; during evaluation it wastes inference, gets dropped by `compute_sequence_exact_matches` while remaining in `len(test_dataset)` and `data.json`, and renders `"0/0 labelled frames right"` in green in `build_sample_image`.
- **Fix:** Drop sequences where `all(label == IGNORED_LABEL_INDEX for label in frame_labels)` in `SequenceDataset.__init__` when `label_type == "frame"`.

### B3. Structural causes of M2M FP16 precision drift and TensorRT export sensitivity
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `sequence_model.py:106`, `classification_losses.py:92`, `temporal_modules.py:200-203,289-293,362-396`, `sequence_normalization.py:84`
- **Mechanism:** Four compounding FP16 hazards explain why M2M drifts by `1e-2`–`3e-2` in FP16:
  1. `global_pooling: "flatten"` feeds 2 304+ non-negative ReLU features directly into FP16 LSTM gate dot-products (`W_ih @ x_t`), while unbounded cell states `c_t` accumulate across up to 50 steps without `LayerNorm`.
  2. `convert_logits_to_probabilities` does **not** upcast `class_logits` to FP32 before `softmax` (unlike `compute_frame_selection_loss`).
  3. Pre-LN Transformer (`norm=None`) and unnormalized `TemporalConvolutionModule` let residual/conv magnitudes grow across depth.
  4. `SequenceBatchNormalization` computes `centred_input.square()`: verified safe in PyTorch eager FP16/BF16 on GB10 (zero overflow even at scale `300.0` because `sequence_normalization.py:63-64` explicitly upcasts to FP32), so overflow (`> 65 504` when `|x - μ| > 256`) is a hazard only if a TensorRT FP16 engine strips the FP32 cast.
- **Fix:** Upcast `class_logits` to FP32 inside `convert_logits_to_probabilities`, add `LayerNorm` before/after temporal modules, and keep sensitive temporal/softmax layers in FP32 for TensorRT FP16.

### B4. Padded-slot leakage in `TransformerTemporalModule` + shared sequence-core bugs
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `temporal_modules.py:326-327`, plus [sequence_classification.md B1–B3](sequence_classification.md#bugs)
- **Mechanism:** Unlike RNN and TCN, `TransformerTemporalModule.forward` does not zero padded positions when `keep_time_axis=True`, leaving non-zero projection bias + positional embeddings + FFN outputs in padded slots. M2M also inherits `benchmark_speed`'s masked-vs-unmasked FLOP mismatch, silent dropping of long test sequences, Triton same-`T`-only dynamic batching, unchecked `T > maximum_sequence_length`, and the `maximum_sequence_length == 1` ONNX crash.

---

## Learning Hindrances

Whenever an M2M training collapses to predicting only `no_change`, underperforms with TCN/Transformer, or exhibits causal train/eval drift, inspect these causes.

### L1. Unclipped BPTT + LSTM forget-gate bias `0.0` + Transformer/TCN architectural gaps
- **Severity:** High · **Status:** Confirmed by static code proof (4 collapses recorded in `sequence_labelling_experiment_plan.md:108,134,201,225`)
- **Location:** `base_trainer.py:2934-2935`; `temporal_modules.py:200-203,281-293,361-396`; `classification_head.py:137-141`
- **Mechanism:** Identical to [sequence_classification.md L3 & L4](sequence_classification.md#l3-no-gradient-clipping-for-bptt-and-default-lstm-forget-gate-bias-00): unclipped BPTT at `lr = 1e-3` Adam with zero warmup and balanced weights triggers recurrent gate saturation; default LSTM forget-gate bias `0.0` decays long-range gradients exponentially; bare TCN lacks residuals, normalization, and `Dropout1d` (and stacks double dropout with `ClassificationHead`), explaining why TCN plateaued at `10.55 %` vs `19.36 %` LSTM in the sweep; Pre-LN Transformer omits final `LayerNorm`.

### L2. Causal M2M training leaks future frames through `BatchNorm` statistics
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `configuration_processing/sequence_checks.py:118-125`; `frame_encoder.py:55`; `classification_head.py:200-202`
- **Mechanism:** `sequence_checks.py` blocks `"sequence"` normalization for causal M2M, but allows `"batch"` normalization in both `Backbone` and `ClassificationHead`. During training at `batch_size: 8`, BN averages over all real frames of all sequences in the batch — so ~`12.50 %` of each frame's BN statistics come from future frames of the exact same sequence (up to `100.00 %` at `batch_size: 1`), creating a train/eval causality gap.
- **Fix:** Prefer `feature_map_normalization: "layer"` and `fully_connected_normalization: "layer"` for strictly causal online deployments.

### L3. `sequence_labelling/configuration_example.yaml` drops its own benchmark winners
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `configurations/sequence_labelling/configuration_example.yaml:21,98,302`; `documentation/architecture_benchmarking/sequence_labelling_experiment_plan.md:40,49,51`
- **Mechanism:** The M2M benchmark winner (`75.84 %` Macro F1) used `exponential_moving_average.activated: True`, `fully_connected_normalization: "layer"`, and `batch_size: 64`, whereas `configuration_example.yaml` ships with EMA off, `fully_connected_normalization: "none"`, and `batch_size: 8` (compounding correlated-frame BN noise and small-batch balanced-loss jitter). Also note `random_crop` is enabled by default (`line 134`) and no temporal augmentations exist.

---

## Metric And Evaluation Hindrances

Should frame accuracy look high while event segments flicker or minority events fail silently, inspect these evaluation behaviors.

### M1. Micro-only `Segment F1`, `argmax`-only segment decoding, and no temporal smoothness loss
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `evaluation/sequence/segment_metrics.py:48,93-186`; `sequence_labelling_trainer.py:317-378`; `losses/sequence_losses.py:13-44`
- **Mechanism:**
  1. `compute_segment_metrics` sums `TP, FP, FN` globally across all classes (micro-averaged), letting majority `no_change` segments dominate `Segment F1@50` and hide poor minority-event segmentation.
  2. `Edit Score`, `Segment F1@{10,25,50}`, and `Sequence Exact Match` decode strictly via `argmax`, ignoring `class_thresholds.json` and offering no optional temporal smoothing/Viterbi diagnostic.
  3. Per-frame cross-entropy treats consecutive frames independently, encouraging 1-frame flicker blips that disproportionately hurt `Edit Score` and `Segment F1@50`; an optional truncated MSE smoothing loss on consecutive frame log-probabilities (MS-TCN `L_T-MSE`) directly suppresses flicker.
  4. Also inherits [classification.md M1](classification.md#m1-per-class-thresholds-and-logit-temperature-are-fitted-directly-on-the-test-split-with-no-calibration-metric) in-sample threshold fitting and [general.md M1](general.md#m1-test-dataloaders-default-to-shuffletrue-and-all-datasets-pre-shuffle-in-__init__) shuffled test batches.
- **Fix:** Add macro-averaged and per-class `Segment F1@50` alongside micro `Segment F1`, and avoid redundant `argmax`/`torch.cat` in `compute_segment_results`.

---

## Performance, Throughput, And Memory Optimizations

Because M2M evaluates hundreds of thousands of frames per checkpoint and runs per-frame heads over variable-length batches, these bottlenecks dominate training and evaluation time.

### P1. `build_prediction_rows` unpickles every sequence `2 × T` times (`save_predictions: True` by default)
- **Severity:** Critical · **Status:** Confirmed by static code proof / Hypothesis on exact speedup
- **Location:** `sequence_labelling_trainer.py:231-258`; `sequence_dataset.py:397,437`; `serialized_records.py:142-145`; `classification_trainer.py:521-536`; `configuration_example.yaml:46`
- **Mechanism:** For every single labelled frame, lines 253–254 call both `get_sequence_frame_names` and `describe_sample` (each executing `SerializedRecords.find_record` → `pickle.loads`), followed by per-class Python `float(prob)` extraction in `describe_prediction`. On 50 000 sequences × 7 frames × 71 classes, this runs **700 000 `pickle.loads()` calls** and **~25 million PyTorch scalar extractions** on every evaluation.
- **Fix:** Cache `(sequence_identifier, sequence_name, frame_names)` across consecutive frames of the same sequence (`2 × T -> 1` unpickle/sequence) and convert `probabilities`, `argmax`, and `labels` to NumPy once before streaming rows directly with `csv.writer`.

### P2. Shared sequence-core bottlenecks (6–70+ CUDA syncs/step, unbucketed padding, triple collate copy, `SequenceBatchNormalization`)
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`SequenceBatchNormalization` `11.44×` slower in BF16; `RecurrentTemporalModule` `.cpu()` sync `+27.7–37.3 %`; `encode_frames` mask `+1.04 ms`)
- **Location:** `frame_encoder.py:51-60`, `temporal_modules.py:225`, `classification_head.py:200-202`, `sequence_dataset.py:56-65,110-142`, `sequence_normalization.py:25-105`
- **Mechanism:** M2M hits every bottleneck in [sequence_classification.md P1–P4](sequence_classification.md#performance-throughput-and-memory-optimizations), plus 2 extra boolean-mask syncs in `ClassificationHead.forward` (`200-202`) when `fully_connected_normalization == "batch"` and 7×–50× larger double-sorted CPU probability arrays (`threshold_finder.py` + `score_curves.py`).

### P3. `float64` eval probability accumulation, GPU↔CPU roundtrips, 4× `argmax`, and no-op `torch.gather` every step
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `sequence_labelling_trainer.py:97-112,303`; `sequence_classification_trainer.py:235-237`; `segment_metrics.py:48`; `classification_metrics.py:100`
- **Mechanism:**
  1. Line 100 casts frame probabilities to `.double()` (`float64`) — missed when `ClassificationTrainer` switched to `.float()` — doubling RAM on `[N_frames, K]` and slowing every downstream sort and reduction.
  2. Lines 104–108 move CPU `SAMPLE_IDENTIFIERS_KEY` to GPU, index with GPU `labelled_frames` (2 syncs), and immediately copy back to CPU instead of indexing on CPU with `labelled_frames.cpu()`.
  3. `sequence_classification_trainer.py:235-237` runs `torch.gather` on `labels` every training step even when `shuffle_frames.activated` is `False` (default).
  4. `probabilities.argmax(dim=-1)` is recomputed 4 separate times over the full test frame set.
- **Fix:** Switch `.double()` to `.float()`, index identifiers/positions on CPU, guard `torch.gather` on `shuffle_frames_activated`, and compute `argmax` once.

### P4. `dump_errors` runs `3 × B` GPU syncs per batch and writes full multi-frame grid PNGs per wrong frame
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/sequence_labelling_trainer.py:133-167`
- **Mechanism:** Calls `.tolist()` and `int(sequence_mask.sum())` on GPU tensors inside a per-sequence loop even after all error folders are full, and writes a full multi-frame grid PNG (up to 50 frames tiled at 384×384) for every single misclassified frame in a sequence.
- **Fix:** Reuse the CPU tensors from `accumulate_evaluation_batch` and short-circuit once error pair caps are reached.

---

## Verified Non-Issues

In case you inspect sequence padding isolation and statistical intervals, these paths were verified clean.

- `encode_frames` (`frame_encoder.py:55-60`) and `ClassificationHead.forward` (`classification_head.py:195-203`) gather only real frames before `BatchNorm2d`/`BatchNorm1d`.
- All temporal modules (`RecurrentTemporalModule`, `TemporalConvolutionModule`, `MaskedMeanPooling`, `MaskedMaxPooling`, `AttentionPooling`) mask padded frames properly (except Transformer output zeroing noted in B4).
- M2M recall confidence intervals (`sequence_labelling_trainer.py:276-315`) use sequence-clustered bootstrap Korn-Graubard intervals rather than naive frame-level binomial intervals (subject to the shared identical-group edge case in [general.md M2](general.md#m2-korn-graubard-bootstrap-recall-interval-degenerates-to-pixel-level-effective-sample-size-on-identical-groups)).
