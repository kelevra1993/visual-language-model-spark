# Sequence Classification (`M2O`) Audit

If you train, evaluate, or serve sequence-level classifiers (`sequence_classification`, one class per frame sequence), this report details every M2O-specific bug, learning hindrance, metric gap, and performance bottleneck — along with the shared sequence-core findings affecting M2O — from a read-only code audit (`2026-11-29`) updated with idle-GPU probes on NVIDIA GB10 (`2026-12-03`–`2026-12-04`). General pipeline and training-loop issues are in [general.md](general.md).

## Table Of Content
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)
- [Verified Non-Issues](#verified-non-issues)

---

## Priority Overview

Before reading the detailed breakdowns, use this table to triage the highest-impact M2O findings.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| L1 | Learning | Critical | Confirmed | `configurations/sequence_classification/configuration_example.yaml:203-213,259-273,295-302`, `temporal_modules.py:200-203` | `configuration_example.yaml` flattens `64 × 16 × 16 = 16 384` directly into a 2-layer bi-GRU, putting 25.2M weights (~99 % of the model) in Layer 0 alone |
| P1 | Performance | Critical | Confirmed (GB10) | `frame_encoder.py:51-60`, `temporal_modules.py:225`, `augmentations.py:1012` | Mid-forward GPU-to-CPU sync cascade: `RecurrentTemporalModule` `.cpu()` sync adds `+27.7–37.3 %`; `encode_frames` mask adds `+1.04 ms` (`+1.63 %`) |
| P2 | Performance / Memory | Critical | Confirmed / Hypothesis | `loaders.py:508-509`, `sequence_dataset.py:56-65,110-142`, `sequence_classification_trainer.py:227` | Unbucketed variable-length batching, triple full-batch CPU copy in `collate_padded_sequences`, GPU augmenting discarded padding frames, and single-thread frame decoding |
| B1 | Bug | High | Confirmed | `base_trainer.py:926-940,1806-1817`, `inference_sequence_model.py:38-50` | `benchmark_speed` runs `PyTorch Evaluation` on real frames only (`sequence_mask`) while running ONNX/TRT on all padded frames, under-reporting export throughput |
| B2 | Bug / Metric | High | Confirmed | `sequence_dataset.py:290-308`, `split_description.py:59-64`, `data_record.py:204-214` | Test sequences longer than `maximum_sequence_length` are silently dropped from metrics; `count_split_sequences` and `data.json` disagree with filtered dataset size |
| B3 | Bug | High | Confirmed | `inference_sequence_model.py:38-50`, `triton_configuration.py:188-191`, `temporal_modules.py:313`, `sequence_checks.py:37-38` | `InferenceSequenceModel` lacks `sequence_mask` (zero-padded Triton batches silently corrupt predictions); `T > max_len` crashes Transformer; `max_len == 1` breaks ONNX export |
| L2 | Learning | High | Confirmed (GB10) | `temporal_modules.py:220-239` | On 24–40-frame BiLSTM mid-sequence events, `masked_max` / `masked_mean` over all `T` outputs jumped step-200 val acc **`+30.27` / `+26.95` pts** (`97.75 %` / `94.43 %` vs `67.48 %` endpoint) |
| L3 | Learning | High | Confirmed (GB10) | `base_trainer.py:2934-2935`, `temporal_modules.py:200-203` | No gradient clipping for BPTT; initializing LSTM forget-gate bias to `+1.0` jumped step-200 val acc **`+24.51` pts** (`91.99 %` vs `67.48 %`) on 24–40-frame BiLSTM mid-sequence cues |
| L4 | Learning | High | Confirmed / Hypothesis | `temporal_modules.py:146-148,202,281-293,361-396`, `sequence_checks.py:86-89` | Pre-LN Transformer missing final `LayerNorm`; bare TCN missing residuals & norm with double dropout; unnormalized `flatten` into RNN/Attention; 1-layer RNN silently ignores `dropout_rate` |
| P3 | Performance / Memory | High | Confirmed (GB10) | `sequence_normalization.py:25-105` | `SequenceBatchNormalization` is `11.44×` slower than `BatchNorm2d` in BF16 (`6.99 ms` vs `0.61 ms`; `4.59×` in FP32); eager FP16 overflow refuted |

---

## Bugs

In order to keep M2O training, benchmarking, and serving free from silent padding corruption and export crashes, fix these verified bugs first.

### B1. `benchmark_speed` compares mismatched workloads on variable-length sequence batches
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/base_trainer.py:926-940,1806-1817,2120-2127`; `vision_training/models/sequence/inference_sequence_model.py:38-50`; `frame_encoder.py:43-55`
- **Mechanism:** `benchmark_speed` captures one variable-length training batch (`stored_batch`). `PyTorch Evaluation` passes `sequence_mask` so `encode_frames` processes only `N_real` frames, whereas all exported runtimes (`TorchScript`, `ONNX`, `TensorRT`) run `InferenceSequenceModel` without `sequence_mask` over all `B × T_max` frames (including black padding) while dividing by `N_real`. A 50 % padded batch forces exported runtimes to execute 2× more FLOPs and under-reports their throughput by up to `T_max / T_mean`×.
- **Fix:** Benchmark sequence models on an unpadded fixed-length batch (`sequence_mask = ones`) so eager and exported runtimes perform identical work.

### B2. Silent dropping of long test sequences and split-count desynchronization
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/data/sequence/sequence_dataset.py:290-308,324-325`; `split_description.py:59-64`; `data_record.py:204-214`; `base_trainer.py:1345-1347`
- **Mechanism:** Sequences with `len(frames) > maximum_sequence_length` are dropped silently in Train, Validation, and Test without logging the dropped test count in `Results.txt` or evaluation JSONs (biasing test metrics away from the longest, hardest events). Additionally, `count_split_sequences` ignores unmapped M2O categories (making `iterations_per_epoch` wrong), and `data_record.py` counts dropped long sequences so `data.json` disagrees with `SequenceDataset.get_class_counts()`.
- **Fix:** Record dropped test sequence counts in evaluation reports (or support chunked/windowed test inference), and align `count_split_sequences` and `data.json` with `SequenceDataset` filtering.

### B3. Triton batching vs `InferenceSequenceModel` padding gap, unchecked `T > max_len`, and `maximum_sequence_length == 1` ONNX crash
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `inference_sequence_model.py:38-50`; `triton_configuration.py:188-191`; `temporal_modules.py:313`; `sequence_checks.py:37-38`; `export_formats.py:529-553`
- **Mechanism:**
  1. `InferenceSequenceModel` accepts no `sequence_mask`, so Triton dynamic batching only works for equal-length sequences; any client that zero-pads sequences to batch them silently corrupts `Mean`/`Max`/`Attention` pooling, RNNs, Transformers, TCNs, and `SequenceBatchNormalization`.
  2. `TransformerTemporalModule.forward` slices `self.positional_embedding[:, :sequence_length]` with no bounds check, failing with an opaque broadcast error if `T > maximum_sequence_length`.
  3. `sequence_checks.py:37-38` permits `maximum_sequence_length: 1`, causing PyTorch ONNX export (`Dim("frames", min=1, max=1)`) to specialize the dim to static `1` and crash `find_fixed_dynamic_dimensions`.
- **Fix:** Require `maximum_sequence_length >= 2`, add an explicit `T <= maximum_sequence_length` check in `TransformerTemporalModule`, and support optional `sequence_mask` / `sequence_lengths` in `InferenceSequenceModel` for ragged Triton batching.

### B4. `drops_last_training_batch()` misses 1-sequence × 1-frame × 1×1 `BatchNorm2d` crash
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/classification_trainer.py:152`; `vision_training/trainers/sequence_classification_trainer.py:91`
- **Mechanism:** Only returns `True` when `fully_connected_normalization == "batch"`. When `feature_map_normalization == "batch"` and `fully_connected_normalization` is `"none"` or `"layer"`, a 1-sequence trailing batch whose single sequence has 1 frame and a `1 × 1` final feature map crashes `BatchNorm2d`.
- **Fix:** Return `True` whenever `feature_map_normalization == "batch"` (and dataset size `>= batch_size`).

---

## Learning Hindrances

Whenever an M2O run stalls near chance, fails to capture mid-sequence events, or collapses from scratch, inspect these architectural and recipe bottlenecks.

### L1. 25.2M-parameter Layer-0 GRU explosion in `sequence_classification/configuration_example.yaml`
- **Severity:** Critical · **Status:** Confirmed by static code proof
- **Location:** `configurations/sequence_classification/configuration_example.yaml:203-213,259-273,295-302`; `temporal_modules.py:200-203`
- **Mechanism:** Setting `size: 256`, 5 blocks with `last_max_pooling: False` (`16 × 16` spatial grid), and `global_pooling: "flatten"` feeds **`64 × 16 × 16 = 16 384` features** directly into a 2-layer bidirectional GRU (`hidden_size: 256`). Layer-0 `W_ih` alone holds **25 165 824 parameters** (~99 % of the entire model, vs ~150K in the CNN backbone), paired with `batch_size: 8`, `weight_decay: 0.0`, `TemporalModel.dropout_rate: 0.0`, and `EMA: False`. (`configuration_synthetic_sequences.yaml:105-106` already notes that a 50M-param flattened GRU stayed at chance.)
- **Fix:** Enable `last_max_pooling: True` (or add a 6th block as in M2M), and add an optional linear projection + `LayerNorm` before `nn.RNN`/`GRU`/`LSTM` when `input_features >> hidden_size` (~6× fewer parameters even with `flatten`).

### L2. `RecurrentTemporalModule` discards all intermediate frame states in M2O
- **Severity:** High · **Status:** Confirmed empirically on GB10 (real 2-layer BiLSTM `RecurrentTemporalModule`, `T = 24..40`, 2-frame mid-sequence cue: **`+26.95` to `+30.27` points faster step-200 convergence**)
- **Location:** `vision_training/models/sequence/temporal_modules.py:220-239`
- **Mechanism:** Unlike `TransformerTemporalModule` and `TemporalConvolutionModule` (which masked-mean pool across all `T` contextualized frames), `RecurrentTemporalModule` takes only the final forward state (`T - 1`) and backward state (`0`), discarding `frame_outputs` `[B, T, 2H]`. On 24–40-frame sequences with a brief 2-frame mid-sequence event (GB10 probe on real `RecurrentTemporalModule` 2-layer BiLSTM with grad clipping), endpoint pooling lagged at **`67.48 %`** at step 200 (catching up to `99.02 %` at step 600), whereas **`masked_mean` reached `94.43 %` (`+26.95` points)** and **`masked_max` reached `97.75 %` (`+30.27` points, matching peak `99.02 %` `3×` sooner)**.
- **Fix:** Support masked mean/max/attention pooling over `pad_packed_sequence(packed_outputs)` for M2O RNNs.

### L3. No gradient clipping for BPTT and default LSTM forget-gate bias `0.0`
- **Severity:** High · **Status:** Confirmed statically and empirically on GB10 (`forget_bias = +1.0` jumped step-200 val acc **`+24.51` points**: `67.48 % -> 91.99 %`)
- **Location:** `base_trainer.py:2934-2935`; `common_checks.py:81-82`; `temporal_modules.py:200-203`
- **Mechanism:** Unclipped BPTT over up to 50 frames at `lr = 1e-3` Adam with zero warmup and inverse-frequency balanced weights causes recurrent gate saturation collapses (4 separate collapses observed in the M2M sweep). Default `nn.LSTM` forget-gate bias near `0.0` gives `0.5^T` gradient decay across long sequences (`~1e-6` at `T = 20`); setting `forget_bias = +1.0` in the GB10 24–40-frame BiLSTM probe accelerated step-200 accuracy from `67.48 %` to **`91.99 %` (`+24.51` points)** (reaching `97.46 %` at step 600).
- **Fix:** Add fixed gradient-norm clipping (e.g. `max_norm = 1.0–5.0`) and initialize LSTM forget-gate biases to `+1.0`.

### L4. Deficiencies in `TransformerTemporalModule`, `TemporalConvolutionModule`, `AttentionPooling`, and 1-layer RNN dropout
- **Severity:** High · **Status:** Confirmed by static code proof (note: SDPA `is_causal + src_key_padding_mask` was verified NaN-free in both `train()` and `eval()`, FP32 and BF16, on PyTorch 2.14.0+cu130 GB10)
- **Location:** `temporal_modules.py:146-148,202,281-293,316-327,361-396`; `classification_head.py:137-141`; `sequence_checks.py:86-89`
- **Mechanism:**
  1. `TransformerTemporalModule` uses `norm_first=True` with `norm=None` (missing the required final `LayerNorm` before an unnormalized head).
  2. `TemporalConvolutionModule` is a bare `Conv1d -> ReLU -> Dropout` stack with no residual connections, no normalization, element-wise `nn.Dropout` instead of `Dropout1d`, and double dropout in series with `ClassificationHead`.
  3. High-dimensional non-negative `flatten` vectors enter RNNs and `AttentionPooling`'s `Linear -> Tanh` without `LayerNorm`, saturating `Tanh` at init.
  4. 1-layer `lstm`/`gru` silently forces `dropout_rate` to `0.0` with no warning or check.

### L5. Additional M2O learning hindrances
- **Correlated-frame & length-skewed `BatchNorm2d` (`frame_encoder.py:55`, `configuration_example.yaml:21`, High, Confirmed):** At `batch_size: 8`, BN averages over only 8 independent scenes while weighting a 50-frame sequence 25× heavier than a 2-frame sequence. Also see [general.md L1 & L2](general.md#l1-global-weight_decay-is-applied-to-normalization-layers-biases-and-embeddings) for indiscriminate weight decay and redundant conv biases before BN.
- **Outdated `configuration_example.yaml` defaults (`configuration_example.yaml:65,87-98,271,300-302`, Medium, Confirmed):** Ships with `lr: 2e-4`, EMA off, `fully_connected_normalization: "none"`, `ClassificationHead.dropout_rate: 0.5`, `TemporalModel.dropout_rate: 0.0`, and zero warmup.
- **No temporal augmentations & risky `random_crop` (`configuration_example.yaml:134`, `augmentations.py:1000-1035`, Medium, Confirmed):** Default `random_crop` can crop away localized motion cues; no temporal crop, frame dropout, or speed jitter exists.

---

## Metric And Evaluation Hindrances

If deployed M2O thresholds saturate near `0.9999` or test metrics look optimistic, check these items.

### M1. No logit temperature calibration or explorer for M2O
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/classification_trainer.py:305-315`; `configurations/sequence_classification/configuration_example.yaml:43`
- **Mechanism:** `saves_temperature_explorer()` restricts temperature exploration strictly to `TASK_NAME == "classification"`, leaving M2O without temperature scaling despite targeting `target_precision: 0.99` in `class_thresholds.json`. (Also inherits [classification.md M1](classification.md#m1-per-class-thresholds-and-logit-temperature-are-fitted-directly-on-the-test-split-with-no-calibration-metric) in-sample threshold fitting on the test split and [general.md M1](general.md#m1-test-dataloaders-default-to-shuffletrue-and-all-datasets-pre-shuffle-in-__init__) shuffled test loader.)

---

## Performance, Throughput, And Memory Optimizations

Because M2O runs `B × T` frames per batch through the backbone and temporal head, removing mid-forward syncs and padding waste delivers major speedups.

### P1. Mid-forward and per-step GPU-to-CPU synchronization cascade (4–70+ syncs/step)
- **Severity:** Critical · **Status:** Confirmed empirically on GB10 (`RecurrentTemporalModule` `.cpu()` sync adds `+27.7 %` / `+37.3 %` overhead; `encode_frames` mask adds `+1.04 ms` / `+1.63 %`)
- **Location:** `frame_encoder.py:51-60`; `temporal_modules.py:225`; `augmentations.py:1012`; `base_trainer.py:2986`
- **Mechanism:**
  1. `frame_encoder.py:54` runs boolean-masked `sequence_groups[sequence_mask]` (CUDA sync) every step even when `feature_map_normalization == "batch"` never reads `sequence_grouping`. On GB10 (`B=8, T=16`), passing a full `sequence_mask` + `sequence_groups` adds `+1.04 ms` (`+1.63 %`, `+94 MB`) over the maskless path (`64.54 ms` vs `63.51 ms`).
  2. `frame_encoder.py:55,60` trigger 2 more boolean-mask syncs even when all sequences in a batch share the same length.
  3. `temporal_modules.py:225` calls `sequence_mask.sum(dim=1).cpu()` mid-forward right after the backbone completes, even though `sequence_mask` originated on CPU in `collate_padded_sequences`. On GB10 (`B=16, T=32, F=256`, 2-layer Bi-LSTM), this slows the RNN from `4.46 ms` (maskless) to **`5.69 ms` (`+27.7 %`)** on full masks and **`6.12 ms` (`+37.3 %`)** on variable masks.
  4. When `shuffle_frames.activated: True`, `augmentations.py:1012` runs `batch_size` GPU-to-CPU syncs per batch.
- **Fix:** Pass precomputed CPU `sequence_lengths` from `collate_padded_sequences` into `RecurrentTemporalModule` and `shuffle_frames`, compute `frame_sequence_indices` only for `"sequence"` norm, and take the maskless fast path when `min(lengths) == max(lengths)`.

### P2. Unbucketed padding, triple CPU collate copy, GPU padding augmentation, and serial single-thread decoding
- **Severity:** Critical · **Status:** Confirmed by static code proof / Hypothesis on exact speedup
- **Location:** `loaders.py:28,89,508-509`; `sequence_dataset.py:56-65,110-142`; `sequence_classification_trainer.py:227`; `augmentations.py:764-794,938-947`
- **Mechanism:** Mixing 2-frame and 50-frame sequences pads every downstream temporal op (`AttentionPooling`, `Transformer`, `TCN`), GPU augmentation runs on discarded black padding frames and copies the whole batch via `torch.stack` (~708 MB extra at `B=8, T=50, 384px`), and `collate_padded_sequences` copies every frame 3 times on CPU (`read_sequence_frames` -> `torch.cat` -> `default_collate` `torch.stack`).
- **Fix:** Add noisy length-bucketed batching, preallocate one `[B, T_max, 3, H, W]` zero tensor in `collate_padded_sequences`, and augment only real frames indexed by `sequence_mask`.

### P3. `SequenceBatchNormalization` is `11.44×` slower than `BatchNorm2d` in BF16 (`4.59×` in FP32) due to FP32 copies and redundant running stats
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`6.99 ms` vs `0.61 ms` in BF16 = **`11.44×` slower**; PyTorch eager FP16 overflow **refuted** because line 63 already upcasts to FP32)
- **Location:** `vision_training/models/components/sequence_normalization.py:25-105`
- **Mechanism:** Computes full-tensor `[N_real, C, H, W]` `mean` and `var` every training step for `running_mean`/`running_var` buffers that `SequenceBatchNormalization` never reads, and upcasts/materializes 3 full FP32 activation copies per layer. Measured directly on GB10 (`N=160, C=128, 32×32`):
  - **FP32:** `5.39 ms` vs `1.17 ms` for `nn.BatchNorm2d` (**`4.59×` slower**; `update_running_statistics` adds `0.66 ms`).
  - **BF16:** **`6.99 ms` vs `0.61 ms` (`11.44×` slower — BF16 is actually slower than FP32** because of the FP32 cast overhead; `update_running_statistics` alone costs `0.75 ms`/layer, more than an entire `nn.BatchNorm2d` call!).
  - **FP16 precision correction:** Because lines 63–64 explicitly cast `input_tensor` to `float32` and use two-pass centered variance, PyTorch eager FP16/BF16 has **zero NaN/Inf overflow** even at input scale `300.0` (FP16 square overflow is a risk only if a TensorRT FP16 engine strips the FP32 cast).
- **Fix:** Derive running stats algebraically from the already-computed `sequence_means`/`sequence_variances` (zero extra spatial pass) and fuse with `torch.compile`.

### P4. No eval frame chunking / activation checkpointing, missing `fused=True` / `channels_last`, and double CPU sorting
- **Severity:** High · **Status:** Confirmed by static code proof / Hypothesis on exact speedup
- **Location:** `frame_encoder.py:46,55`; `base_trainer.py:839,843`; `threshold_finder.py:37`; `score_curves.py:259`
- **Mechanism:** `encode_frames` forwards all `N_real` frames (up to 400–800 images) at once without eval micro-batching or optional activation checkpointing; `find_class_thresholds` and `compute_precision_recall_curves` sort every class probability column twice on CPU; CUDA optimizers omit `fused=True` and backbone stays NCHW (see [general.md P4](general.md#p4-missing-gpu-compiler-kernel-and-memory-format-optimizations-cudnnbenchmark-tf32-fusedtrue-channels_last-torchcompile)).

---

## Verified Non-Issues

In case you inspect sequence padding safety, these paths were verified clean.

- `encode_frames` (`frame_encoder.py:55-60`) runs the backbone only on `input_tensor[sequence_mask]`, so padded frames never pollute `BatchNorm2d` running stats or gradients.
- `MaskedMeanPooling`, `MaskedMaxPooling` (`-inf` fill), `AttentionPooling` (`-inf` fill), `RecurrentTemporalModule` (`pack_padded_sequence`), and `TemporalConvolutionModule` (multiplies `frame_weights` before every dilated conv) all isolate padded frames properly.
- Geometric augmentations (`augmentations.py:899-945`) share one parameter draw across all frames of a sequence.
