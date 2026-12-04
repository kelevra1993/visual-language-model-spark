# Sequence Comparison (`CMP`) Audit

If you train, evaluate, or export before/after sequence comparison models (`sequence_comparison`, one class per pair of frame sequences), this report details every CMP-specific bug, learning hindrance, metric flaw, and performance bottleneck from a read-only code audit (`2026-11-29`) updated with idle-GPU probes and real `SequenceComparator` ablations on NVIDIA GB10 (`2026-12-03`–`2026-12-04`). General pipeline findings live in [general.md](general.md), and shared sequence-core details (`encode_frames`, `SequenceBatchNormalization`, `TransformerTemporalModule`, `TemporalConvolutionModule`) also cross-reference [sequence_classification.md](sequence_classification.md).

## Table Of Content
- [Priority Overview](#priority-overview)
- [Bugs](#bugs)
- [Learning Hindrances](#learning-hindrances)
- [Metric And Evaluation Hindrances](#metric-and-evaluation-hindrances)
- [Performance, Throughput, And Memory Optimizations](#performance-throughput-and-memory-optimizations)

---

## Priority Overview

Before reading the full breakdown, use this table to triage the highest-impact CMP findings.

| ID | Category | Severity | Status | Location | Summary |
|---|---|---|---|---|---|
| B1 | Bug | High | Confirmed | `configurations/sequence_comparison/configuration_example.yaml:16-18` | Default template points `test_data_folder` to `validation`, leaking validation into test metrics, best checkpoint, and thresholds |
| B2 | Bug | High | Confirmed | `sequence_comparison_trainer.py:71-83`, `base_trainer.py:1806-1817,2120-2127` | `benchmark_speed` runs `PyTorch Evaluation` on real frames only (`sequence_mask`) while running ONNX/TRT on all padded frames, dividing every row by real frames |
| B3 | Bug / Memory | High | Confirmed | `sequence_checks.py:225-233`, `sequence_comparator.py:85-96`, `member_fusion.py:60-64` | `check_fusion_configuration` checks `last_block_channels % number_heads` instead of `frame_features % number_heads` and allows `flatten + cross_attention` to allocate a 1.07B-parameter `MultiheadAttention` |
| L1 | Learning | High (task-dependent) | Confirmed Two-Regime (GB10) | `sequence_comparator.py:84-96,216-228`, `configuration_example.yaml:203-209,305` | Spatial `4×4` pre-pool jumped **`+6.88` pts** (`97.50 %` vs `90.62 %`, `3.75×` fewer errors) on fixed-camera localized swap, while late avg pool won `94.00 %` vs `93.50 %` on viewpoint-independent counting |
| L2 | Learning | High | Confirmed / Hypothesis | `sequence_pair_dataset.py:161-163`, `augmentations.py:850-947`, `configuration_example.yaml:124-133` | Coupled augmentation applies identical lighting/geometry to `before` and `after` (no `independent_members` mode), while default `random_crop: True` can crop out the changed region |
| M1 | Metric / Eval | High | Confirmed | `classification_trainer.py:305-315,668-676`, `export_model.py:543` | `class_thresholds.json` is fitted and scored on the same test split (selection bias), and logit temperature scaling is unavailable for CMP |
| P1 | Performance | High | Confirmed (GB10) | `frame_encoder.py:54-60`, `temporal_modules.py:225`, `augmentations.py:1012` | 4 to `2*B + 4` mandatory GPU-to-CPU sync stalls per forward (`RecurrentTemporalModule` `+27.7–37.3 %`, `encode_frames` `+1.04 ms` on GB10) |
| P2 | Performance / Memory | High | Confirmed (GB10) | `sequence_dataset.py:110-142`, `augmentations.py:764-787,938-947` | Unbucketed variable-length `512 px` pairs (`B=12`) spiked CUDA allocator to `42.0 GiB` vs `5.0 GiB` (`8.4×` less) with micro-batch `4` + `expandable_segments:True`; GPU also augments black padding |

---

## Bugs

In order to prevent validation leakage, multi-billion-parameter OOM surprises, and broken transfer or export checks in CMP, fix these verified bugs first.

### B1. Default `configuration_example.yaml` points `test_data_folder` to `validation`
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/configurations/sequence_comparison/configuration_example.yaml:16-18`
- **Mechanism:** Both `validation_data_folder` (`line 16`) and `test_data_folder` (`line 18`) point to `.../sequence_comparison/manifests/validation`. Any run derived from the template evaluates checkpoints, selects `best_model`, calibrates `class_thresholds.json`, and runs export parity on the validation split rather than a held-out test split.
- **Fix:** Point `test_data_folder` to `.../sequence_comparison/manifests/test` and warn when `validation_data_folder == test_data_folder` with `validation_iteration_ratio > 0`.

### B2. `benchmark_speed` compares masked real-frame PyTorch Evaluation against unmasked padded-frame exports
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/trainers/sequence_comparison_trainer.py:71-83`; `vision_training/trainers/base_trainer.py:1806-1817,2120-2127`
- **Mechanism:** `build_inference_inputs` strips `before_mask` and `after_mask`, so TorchScript/ONNX/TensorRT execute on all `2 * B * T_max` padded frames, while `PyTorch Evaluation` skips padding frames via masks. Because `count_benchmark_frames` divides every row by real frames only, variable-length batches systematically under-report export throughput by up to `T_max / T_mean`× (e.g. `5.13×` on one 50-frame pair among 4-frame pairs).
- **Fix:** Benchmark uniform-length unpadded inputs across all formats (or count `2 * B * T_max` frames for maskless runtimes).

### B3. Wrong head-divisibility check and 1.07B-parameter explosion in `flatten` + `cross_attention`
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `vision_training/configuration_processing/sequence_checks.py:225-233`; `sequence_comparator.py:85-96`; `member_fusion.py:60-64`
- **Mechanism:**
  1. `sequence_checks.py:225-232` checks `last_block[1] % number_heads == 0`, even though `MemberFusion` builds `nn.MultiheadAttention(embed_dim=frame_features)` where `frame_features = C * H * W` under `global_pooling: "flatten"`.
  2. With the template backbone (`256 px`, 5 blocks → `16×16×64`, `frame_features = 16 384`), enabling `global_pooling: "flatten"` + `Fusion.type: "cross_attention"` allocates **1 073 840 128 parameters** (~4.3 GiB FP32 weights, ~17.2 GiB with Adam states) on top of a ~150K-parameter backbone with zero check warning.
- **Fix:** Validate `frame_features % number_heads == 0` and project `frame_features` to a configurable `embed_dim` (or `TemporalModel.hidden_size`) before `MultiheadAttention`.

### B4. Medium and low-severity CMP bugs
- **Incomplete `ClassificationHead` transfer check & untransferable `MemberFusion` (`model_transfer.py:41-45,388-436`, Medium, Confirmed):** `compare_classification_heads` ignores `Fusion.type` (`2 * F'` vs `3 * F'`) and `TemporalModel` width, and `TRANSFERABLE_COMPONENTS` omits `MemberFusion`, so transferring `Backbone` + `TemporalModel` + `ClassificationHead` from a `cross_attention` run leaves `MemberFusion` randomly initialized without warning.
- **`count_split_pairs` ignores `label_dictionary` (`split_description.py:67-88`, `sequence_pair_dataset.py:95-110`, Medium, Confirmed):** Counts unmapped pairs that `SequencePairDataset` drops, skewing `iterations_per_epoch` and MLflow counts.
- **Potential FP16 TorchScript dtype mismatch in `MultiheadAttention` (`export_formats.py:33-34,218-251`, `member_fusion.py:60-85`, `temporal_modules.py:289-325`, Medium, Hypothesis):** `convert_to_half_precision` casts `MultiheadAttention` to FP16 while keeping `LayerNorm` in FP32; mixed FP32 query + FP16 projection weights may fail `torch.jit.trace` under `torchscript_precision="FP16"`.
- **Unchecked `T > maximum_sequence_length` in `TransformerTemporalModule` (`temporal_modules.py:310-313`, Low, Confirmed):** Sending a sequence longer than `maximum_sequence_length` to a deployed Transformer fails with an opaque broadcast mismatch on `positional_embedding`.

---

## Learning Hindrances

Whenever a comparison model misses small object changes, overfits lighting shifts between visits, or trains unstably, inspect these design issues.

### L1. Late fusion after `AdaptiveAvgPool2d(1)` destroys spatial correspondence before comparing `before` and `after`
- **Severity:** High (for fixed-camera / localized-change tasks) · **Status:** Confirmed two-regime split on GB10 (real `SequenceComparator`: **`+6.88` points** on localized spatial swap; `-0.50` points on viewpoint-independent counting)
- **Location:** `sequence_comparator.py:84-96,216-228`; `configurations/sequence_comparison/configuration_example.yaml:203-209,305`
- **Mechanism:** Default `global_pooling: "average"` collapses each `16×16×64` feature map into a single 64-D vector *before* `MemberFusion` compares `before` and `after`.
- **GB10 Real `SequenceComparator` Ablation (`repo lateAvgPool`, `175 394` params vs `1×1 Conv(64->16)+BN+ReLU+AvgPool(4×4)`, `213 314` params):**
  - **Viewpoint-independent object counting (`synthetic_object_loss_pairs`, `512×512`, 1 000 steps):** `F6` (`repo late avg pool`) scored **`94.00 %`** (`94.00 %` at step 500) vs `F7` (`spatial 4×4 pool`) at **`93.50 %`** (`85.00 %` at step 500) — confirming translation-invariant global average pooling is well matched to random-viewpoint counting.
  - **Fixed-camera localized spatial swap (`128×128`, 600 steps, identical 6 colored blobs/global counts with 2 blobs swapped):** `F8` (`repo late avg pool`) stalled at `90.62 %` (`86.88 %` at step 300), whereas **`F9` (`spatial 4×4 pool`) reached `97.50 %` (`+6.88` points — cutting errors `3.75×` from `9.38 %` to `2.50 %`, `92.81 %` at step 300)** without `"flatten"`'s parameter blow-up!
- **Fix:** Add an optional spatial pre-pooling option (`1×1` bottleneck + `4×4` adaptive average pool) for fixed-camera / localized-change comparison tasks, while keeping `"average"` for viewpoint-independent counting tasks.

### L2. Coupled before/after augmentation (no `independent_members` mode) and default `random_crop: True`
- **Severity:** High · **Status:** Confirmed by static code proof / Hypothesis on robustness gain
- **Location:** `sequence_pair_dataset.py:161-163`; `sequence_classification_trainer.py:212-238`; `augmentations.py:850-947`; `configuration_example.yaml:124-133`
- **Mechanism:**
  1. `SequencePairDataset` concatenates `before` and `after` into `[2T, 3, H, W]`, so `independent_frames: False` applies identical brightness, contrast, haze, and geometry to both members. Training pairs never exhibit the cross-visit lighting or slight camera-pose differences seen in production, encouraging brittle photometric shortcuts; `independent_frames: True` instead introduces artificial frame-to-frame flicker inside each clip.
  2. `configuration_example.yaml:133` turns on `random_crop` (removing up to `43.75 %` of image area), contradicting its own inline warning on line 131 and risking cropping out border changes while keeping the changed label.
- **Fix:** Add an `independent_members` augmentation mode (independent photometric draw and optional mild pose jitter per member, shared across frames within each member) and default `random_crop` to `False`.

### L3. Medium-severity CMP learning hindrances
- **`MemberFusion("cross_attention")` residual addition can dilute differences (`member_fusion.py:60-85,110-137`, Medium, Confirmed / Hypothesis):** Computes `LayerNorm(x + CrossAttn(x, y))` with no positional encoding and no FFN, pulling similar `before`/`after` features closer before subtracting `after_vectors - before_vectors` (and receives unnormalized post-ReLU inputs). Testing explicit cross-difference `[x, x - CrossAttn(x, y)]` or pre-norm + FFN is warranted.
- **Shared sequence optimization hindrances (`configuration_example.yaml:78-100,310-312`, `base_trainer.py:823-843`, `temporal_modules.py:362-400`, Medium, Confirmed):** Unclipped BPTT in 2-layer BiGRU/LSTM, constant Adam with zero warmup/WD and EMA off, `dropout_rate: 0.5` applied independently across `[before, after, after - before]` with `fully_connected_normalization: "none"`, uniform weight decay on norms/biases/embeddings, and unnormalized non-residual TCN (see [sequence_classification.md L3–L4](sequence_classification.md#l3-no-gradient-clipping-for-bptt-and-default-lstm-forget-gate-bias-00)).

---

## Metric And Evaluation Hindrances

If deployed CMP precision drops below its target or comparisons across `maximum_sequence_length` settings look inconsistent, check these two evaluation gaps.

### M1. Test-split threshold leakage and missing logit temperature calibration
- **Severity:** High · **Status:** Confirmed by static code proof
- **Location:** `classification_trainer.py:305-315,668-676`; `threshold_finder.py:14-51`; `export_model.py:543`
- **Mechanism:** `class_thresholds.json` is optimized and reported on the same test split (finite-sample selection bias; see [classification.md M1](classification.md#m1-per-class-thresholds-and-logit-temperature-are-fitted-directly-on-the-test-split-with-no-calibration-metric)), and logit temperature scaling is restricted exclusively to `task == "classification"`, leaving `InferenceSequenceComparator` uncalibrated.
- **Fix:** Calibrate thresholds on a held-out validation split and support temperature scaling in `InferenceSequenceComparator`.

### M2. Silent exclusion of long test pairs (`> maximum_sequence_length`) from reported metrics
- **Severity:** Medium · **Status:** Confirmed by static code proof
- **Location:** `sequence_pair_dataset.py:101-112`; `classification_trainer.py:742-763`
- **Mechanism:** Pairs with either member exceeding `maximum_sequence_length` are dropped at dataset load without recording the excluded count in `Results.txt` or `evaluation_summary.csv`, making `T30` vs `T50` runs evaluate silently different test subsets.

---

## Performance, Throughput, And Memory Optimizations

Because each CMP batch carries `2 * B * T` frames through the backbone, removing host syncs and padding waste gives the highest throughput gain.

### P1. 4 to `2*B + 4` synchronous GPU-to-CPU stalls inside every forward pass
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`RecurrentTemporalModule` `.cpu()` sync adds `+27.7–37.3 %`; `encode_frames` mask adds `+1.04 ms` / `+1.63 %`; also note `SequenceBatchNormalization` is `11.44×` slower than `BatchNorm2d` in BF16 per [sequence_classification.md P3](sequence_classification.md#p3-sequencebatchnormalization-is-1144-slower-than-batchnorm2d-in-bf16-459-in-fp32-due-to-fp32-copies-and-redundant-running-stats))
- **Location:** `frame_encoder.py:54-60`; `temporal_modules.py:225`; `augmentations.py:1012`; `metric_tracking.py:159,191`
- **Mechanism:** Every forward pass runs 3 CUDA boolean-mask `nonzero()` syncs in `encode_frames` plus `sequence_mask.sum(dim=1).cpu()` before `pack_padded_sequence` (plus `2 * B` syncs in `shuffle_frames` when active, and `.item()` syncs in `metric_tracking`).
- **Fix:** Precompute CPU `sequence_lengths` and flat `real_frame_indices` in `collate_padded_sequences` and pass them directly to `encode_frames` (`index_select` / `index_copy_`) and `pack_padded_sequence`.

### P2. Unbucketed padding (`2 * T_max`), GPU augmentation on black padding frames, and single-thread decoding
- **Severity:** High · **Status:** Confirmed empirically on GB10 (`42.0 GiB` unbucketed variable-length allocator fragmentation at `512 px, B=12` vs `5.0 GiB` with micro-batch `4` + `expandable_segments:True` — `8.4×` reduction!)
- **Location:** `sequence_dataset.py:60-65,110-142`; `augmentations.py:764-787,938-947`; `loaders.py:28`
- **Mechanism:** One 50-frame pair pads all 7 shorter pairs in a batch of 8 to 100 frames (and varying `2 * T_max` batch shapes fragment PyTorch's default CUDA caching allocator: observed directly on GB10 during `synthetic_object_loss_pairs` `512 px` training, where `B = 12` ballooned GPU unified memory to **`42.0 GiB`** vs **`5.0 GiB`** at micro-batch `4` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`); `DataAugmenter` runs on every black padding frame (especially expensive under `independent_frames: True` with per-frame Python loops over up to 800 frames/batch); single-worker decoding decodes up to 800 JPEGs serially on one thread.
- **Fix:** Add length-bucketed batching, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for variable-length sequence runs, augment only real frames indexed by `sequence_mask`, and evaluate `torchvision.io.decode_jpeg` or `cv2.setNumThreads(2..4)` inside the single worker.

### P3. Minor wasted accumulator rows in `SequenceBatchNormalization` under `normalization_scope == "pair"`
- **Severity:** Low · **Status:** Confirmed by static code proof
- **Location:** `sequence_comparator.py:153-160`; `frame_encoder.py:53-54`; `sequence_normalization.py:91-103`
- **Mechanism:** Passes `number_sequences = 2 * B` when `sequence_groups` only takes values in `[0, B)`, leaving half of the `[2*B, C]` accumulator rows unused in every norm layer.
