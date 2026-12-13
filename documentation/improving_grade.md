# Improving Grade Plan

In order to raise the repository from a single-workstation vision workbench to a stronger training and serving tool without adding unused cloud infrastructure, this plan covers the four areas that matter here: native ConvNeXt blocks inside the existing backbone, stricter export and TensorRT serving parity, simple two-node distributed training across two DGX Sparks, and decoupling local machine paths for fast onboarding. Plain ViT, `timm`, and general testing/documentation rework are deliberately left out.

## Table Of Content
- [1. ConvNeXt Blocks In The Backbone](#1-convnext-blocks-in-the-backbone)
  - [Primary Sources And Line-By-Line Comparison](#primary-sources-and-line-by-line-comparison)
  - [How ConvNeXt Fits The One Backbone Design](#how-convnext-fits-the-one-backbone-design)
  - [ConvNeXt Files And Changes](#convnext-files-and-changes)
  - [ConvNeXt Verification](#convnext-verification)
- [2. Export And Numerical Parity](#2-export-and-numerical-parity)
  - [Gaps Left Open Today](#gaps-left-open-today)
  - [Planned Upgrades](#planned-upgrades)
  - [Export Files And Changes](#export-files-and-changes)
  - [Export Verification](#export-verification)
- [3. Two-Node DGX Spark Distributed Training](#3-two-node-dgx-spark-distributed-training)
  - [DDP Versus FSDP For Two DGX Sparks](#ddp-versus-fsdp-for-two-dgx-sparks)
  - [Architecture And Traps Found In The Code](#architecture-and-traps-found-in-the-code)
  - [Distributed Files And Changes](#distributed-files-and-changes)
  - [Two-Spark Launch Commands](#two-spark-launch-commands)
  - [Distributed Verification](#distributed-verification)
- [4. Decoupling Local Machine For Faster Onboarding](#4-decoupling-local-machine-for-faster-onboarding)
  - [Environment File Scoped Strictly To Tracked Configurations](#environment-file-scoped-strictly-to-tracked-configurations)
  - [Synthetic Dataset Defaults And One-Command Generation](#synthetic-dataset-defaults-and-one-command-generation)
  - [Leaner Environment Setup And Preflight Doctor](#leaner-environment-setup-and-preflight-doctor)
  - [Control Panel Discovery And Repository Hygiene](#control-panel-discovery-and-repository-hygiene)
  - [Fresh-Machine CI And End-To-End Smoke Script](#fresh-machine-ci-and-end-to-end-smoke-script)
  - [Onboarding Files And Changes](#onboarding-files-and-changes)
  - [Onboarding Verification](#onboarding-verification)
- [Recommended Implementation Order](#recommended-implementation-order)

---

## 1. ConvNeXt Blocks In The Backbone

If one wishes to upgrade the accuracy and receptive field of the backbone without giving up block-by-block expandability, prefix transfer, or export parity, a native ConvNeXt block belongs directly inside `vision_training/models/`. It uses standard convolutions, channel-wise `LayerNorm`, and `GELU`, keeping the one backbone design shared by all ten tasks intact.

**Status (2026-12-13): implemented.** `Backbone.modules.convnext` (`CNX3`) and `Backbone.modules.drop_path_rate` are in every configuration file, built by `vision_training/models/components/convnext.py`. Differences from the plan below:
- `drop_path_rate` gives no run name token, as the dropout, so that it can change between two resumptions of a run; it changes no weight, so the transfer ignores it.
- Every ConvNeXt block ends with a layer normalization before its max pooling, as the output normalizations of the official detection and segmentation backbones, so that the heads and the next block read a normalized map.
- The `LN + 2×2 stride-2` downsampling option and the synthetic ablation against `SE-RES-BN` were not built or run; the TensorRT FP32/FP16 check of a ConvNeXt export was not run (the TorchScript and ONNX Runtime parity tests and the FP16 TorchScript conversion pass).

### Primary Sources And Line-By-Line Comparison

Before writing any layer, check each detail against the published paper (*A ConvNet for the 2020s*, Liu et al., CVPR 2022, arXiv:2201.03545) and the official repository (`facebookresearch/ConvNeXt`, `models/convnext.py`).

| Aspect | Paper (arXiv:2201.03545) | Official Code (`models/convnext.py`) | Common Reimplementations | Plan For This Repository |
|---|---|---|---|---|
| **Spatial mixing** | `7×7` depthwise conv moved to the top of the block (§2.5, Fig. 3c, Fig. 4) | `nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)` (`lines 28, 39`) | Same | Exact match: `nn.Conv2d(..., kernel_size=7, padding=3, groups=channels)`. |
| **Normalization** | One `LayerNorm` per block, after depthwise conv (§2.6, Fig. 4) | `LayerNorm(dim, eps=1e-6)` on `(N, H, W, C)` (`lines 29, 40-41, 119-143`) | `nn.LayerNorm` with `eps=1e-5` (PyTorch default) | Permute once to `(N, H, W, C)` and run `nn.LayerNorm(..., eps=1e-6)` so both pointwise linear layers stay channels-last; avoids double permute. |
| **Inverted bottleneck** | `1×1` expand `4×`, single `GELU`, `1×1` project back (§2.4, §2.6, Fig. 4) | `nn.Linear(dim, 4 * dim)` → `nn.GELU()` → `nn.Linear(4 * dim, dim)` (`lines 30-32, 42-44`) | `1×1` `Conv2d` in NCHW (equivalent, slightly slower in PyTorch per `line 19`) | Follow official code (`nn.Linear` in channels-last) and verify ONNX/TensorRT FP16 graph speed and parity against `1×1` `Conv2d`. |
| **Layer Scale** | Initial value `1e-6` (§3.2, p. 5) | `nn.Parameter(1e-6 * torch.ones((dim)))`, skipped when `<= 0` (`lines 33-34, 45-46`) | Sometimes omitted | Include `layer_scale_gamma` initialized to `1e-6` (`1D` tensor, so `split_weight_decay_groups` in `base_trainer.py:215-216` already leaves it undecayed). |
| **Stochastic depth** | Linearly ramped `drop_path_rate` across all blocks (§2.1, §3.2) | `DropPath(drop_path)` inside residual branch before `input + ...` (`lines 35, 49, 86-94`) | Often omitted or constant rate | Add a small native `DropPath` module (zero external dependency), ramped linearly across ConvNeXt layers; disabled (`0.0`) by default and no-op in `eval()`. |
| **Stem and downsampling** | `4×4` stride-4 patchify stem; separate `LN + 2×2` stride-2 conv between stages (§2.2, §2.6) | `stem` (`lines 73-76`) + 3 downsamplers (`lines 78-83`) | Same | Keep `Backbone`'s block-per-resolution layout: blocks 1–2 remain plain/residual conv blocks down to `1/4` (preserving SEG `1/1` & `1/2` skips, INS fine skips, and KPT `1/4` stem); ConvNeXt blocks start at block `CONVNEXT_STARTING_BLOCK` (default `3`, matching `INCEPTION_STARTING_BLOCK = 3`). On a channel change entering a ConvNeXt block, apply `ChannelLayerNormalizer` + `1×1` projection before the residual ConvNeXt layers (or `LN + 2×2 stride-2` downsampling option tested in an ablation). |
| **Weight initialization** | Appendix A.1 Table 5 prints `trunc. normal (0.2)` (known paper typo) | `trunc_normal_(m.weight, std=.02)` and `bias = 0` (`lines 103-106`) | `std=0.02` | Add `"truncated_normal"` (`std=0.02`, biases `0`) to `weight_initialization.py` or mark ConvNeXt layers cleanly so He-ReLU init does not oversize GELU + LayerScale weights. |

### How ConvNeXt Fits The One Backbone Design

To be able to reuse a single pretrained backbone across all ten tasks, the ConvNeXt module must obey every existing contract in `vision_training/models/backbones/backbone.py` and `vision_training/models/model_transfer.py`:

- **Multi-scale pyramid and skips**: Because blocks 1 and 2 stay standard `ConvolutionBlock`s and every block keeps `compute_layers()` followed by `apply_pooling()`, `return_pre_pooling_outputs=True` (SEG U-Net), `skip_block_indices` (INS mask heads), `detection_convolution_block_indices` (DET/INS), and the `1/4` stem (KPT HRNet) work without modifying a single task head.
- **Expandable shorter↔deeper prefix transfer**: Every ConvNeXt stage still lives inside `self.convolution_blocks` under the same `convolution_blocks.<index>.*` state-dict prefix (`BACKBONE_BLOCK_TENSOR_PATTERN` in `model_transfer.py:68`). A shorter pretrained backbone can initialize the first blocks of a deeper one, and a deeper ImageNet ConvNeXt backbone can initialize a KPT stem.
- **Resolution-agnostic and sequence-safe**: Neither depthwise `7×7` conv nor channel `LayerNorm` depends on `input_image_size` or batch size, so resolution changes and sequence tasks (M2O, M2M, CMP, SEL) work with no `SequenceBatchNormalization` dependency inside the ConvNeXt layers.
- **FP16 export safety**: `nn.Linear` and `nn.Conv2d` are already in `HALF_PRECISION_MODULE_TYPES` (`export_formats.py:33-34`), while `nn.LayerNorm` stays FP32 under autocast. Check that `layer_scale_gamma` stays FP32 (not cast to FP16 where `1e-6` would underflow to subnormal/zero in FP16!).

### ConvNeXt Files And Changes

Whenever you start the implementation, touch these files in order:

1. **`vision_training/models/components/convnext.py` (new)**:
   - Implement `DropPath` (native stochastic depth, exact PyTorch tensor ops, zero `timm` dependency, clean no-op in `eval()` so TorchScript/ONNX trace only the identity).
   - Implement `ConvNeXtLayer` (`dwconv 7×7` → permute → `LayerNorm(eps=1e-6)` → `pwconv1(4×)` → `GELU` → `pwconv2` → `layer_scale_gamma` → permute → `DropPath` → residual add).
   - Implement `ConvNeXtBlock` (or integrate into `ConvolutionBlock`) handling channel transitions cleanly (`ChannelLayerNormalizer` + `1×1` projection when `input_channels != output_channels`), `compute_layers()` / `apply_pooling()` split, `get_active_module_names()`, and `get_receptive_field_layers()` (reporting `kernel_size=7, stride=1, padding=3` per layer).
2. **`vision_training/models/backbones/backbone.py`**:
   - Define `CONVNEXT_STARTING_BLOCK = 3` (parallel to `INCEPTION_STARTING_BLOCK = 3`).
   - Read `modules["convnext"]` and optional `modules["drop_path_rate"]` (default `0.0`), linearly ramping stochastic depth rates across the ConvNeXt layers of the backbone.
   - Keep `print_summary()`, `compute_detection_input_information()`, `compute_skip_output_information()`, and `compute_receptive_field_information()` working identically.
3. **`vision_training/models/components/weight_initialization.py`**:
   - Ensure `initialize_weights()` handles ConvNeXt cleanly: either add `"truncated_normal"` (`nn.init.trunc_normal_(..., std=0.02)`, biases `0`, preserving `layer_scale_gamma` at `1e-6`) or mark `ConvNeXtLayer` parameters with `keep_initialization` when `weight_initialization == "he"` so ReLU-calibrated He init does not disrupt LayerScale.
4. **`vision_training/configuration_processing/` (`configuration_keys.py`, `common_checks.py`, `run_name.py`)**:
   - Register `Backbone.modules.convnext` (bool) and `Backbone.modules.drop_path_rate` (float in `[0.0, 1.0)`).
   - Reject mutually incompatible combinations in `common_checks.py` (e.g., `convnext: True` alongside `inception: True` or `residual_nets_v2: True` or `residual_projections: True`, and fewer than `CONVNEXT_STARTING_BLOCK` blocks; require `drop_path_rate == 0.0` when `convnext` is False).
   - Add a run-name token in `run_name.py` (e.g., `CNX3` and `DP<rate>` when non-zero) so ConvNeXt runs never collide with ResNet/Inception run folders.
5. **`vision_training/models/model_transfer.py`**:
   - Add `"convnext": False` and `"drop_path_rate": 0.0` to `BACKBONE_MODULE_DEFAULTS` (and treat `drop_path_rate` as a non-weight key, like dropout, so fine-tuning can change stochastic depth without blocking transfer).
6. **`vision_training/deployment/export_formats.py`**:
   - Verify `convert_to_half_precision` keeps `layer_scale_gamma` (`1e-6`) in FP32 and runs `nn.Linear`/`nn.Conv2d` in FP16 cleanly; check ONNX opset 18 export of `nn.GELU()` and `groups=channels` depthwise `7×7` conv under TensorRT FP32 and FP16.

### ConvNeXt Verification

After a change to the backbone modules, prove correctness in three steps before launching any large pretraining:

- **Unit & transfer tests**: Add tests under `tests/models/components/test_convnext.py` and `tests/models/test_model_transfer.py` verifying forward shapes, gradient flow, receptive field recursion, `eval()` determinism of `DropPath`, shorter↔deeper prefix transfer, and backward-compatible loading of older non-ConvNeXt configs.
- **Export parity check**: Export a small synthetic ConvNeXt CLS and DET model to TorchScript (FP32/FP16) and ONNX + TensorRT (FP32/FP16), verifying zero FP16 underflow/overflow and numerical parity.
- **Controlled ablation**: Compare the existing `SE-RES-BN` backbone against `CNX3` on one synthetic classification run and one synthetic detection run at matched parameter count and FLOPs before committing to an ImageNet-merged pretraining.

---

## 2. Export And Numerical Parity

Should you need exported models to serve at full speed from the first request with verified parity at every production batch size, several concrete gaps remain in `vision_training/deployment/` and `vision_training/deployment/triton/`.

### Gaps Left Open Today

To see what is still unchecked or slow right now, these findings come directly from `documentation/suggestions.md` (item 41), `documentation/architecture_benchmarking/serving_benchmark_plan.md`, and `vision_training/deployment/triton_configuration.py`:

- **Unchecked production batch sizes**: `tensorrt_check.py` only builds and verifies the TensorRT engine on its small check batch (3 samples). Every larger batch up to `maximum_batch_size` (16) compiles lazily in Triton at the first live request and is never parity-checked unless `--test_split_parity` is run.
- **Cold-start compile stalls lost on container restart**: `vision_training/deployment/triton/docker-compose.yml` does not mount `/tmp/tensorrt_engine_cache`. Every recreated container pays 10–34 s per batch size for DET (over 60 s across batches 1, 4, and 16) before serving at full speed.
- **No native TensorRT `.plan` export and no BF16 serving**: The ONNX Runtime backend in `nvcr.io/nvidia/tritonserver:26.01-py3` refuses BF16 (`serving_benchmark_plan.md`, row 7). Native `model.plan` engines (`platform: "tensorrt_plan"`) are the only path to zero compile time on startup and native BF16 on the GB10.
- **Sub-optimal serving defaults**: `serving_benchmark_plan.md` measured that `dynamic_batching` (`max_queue_delay_microseconds: 1000`) hurts CLS, DET (post-NMS fix), and M2M at concurrency 1–16 compared to batching off and 2 instances for CLS/M2M.
- **Slow eager/TorchScript detector batches and heavy gRPC payloads**: Outside TensorRT, `suppress_groups_apart` makes batch-16 DET 89 % NMS time (1,313 ms vs 82 ms in TensorRT), and sending `float32` tensors over gRPC bottlenecks large images (50–201 MB per batch of 16).
- **INT8 / FP8 quantization**: Previously left out by user decision (2026-11-17); kept below only as an optional later phase.

### Planned Upgrades

In case you want to roll these out incrementally without breaking existing exports, implement them in five self-contained stages:

1. **Persistent engine cache in `docker-compose.yml` (quick win)**:
   - Mount a host volume (`./tensorrt_engine_cache:/tmp/tensorrt_engine_cache`) in `vision_training/deployment/triton/docker-compose.yml`. Because `triton_configuration.py` already keys `trt_engine_cache_prefix` by a 16-char SHA-256 of the exported version folder (`build_tensorrt_engine_cache_prefix`), stale engines are never reused across exports.
2. **Explicit dynamic-shape profiles + multi-batch TensorRT parity check**:
   - Add `trt_profile_min_shapes`, `trt_profile_opt_shapes`, and `trt_profile_max_shapes` parameters in `triton_configuration.py` (opt-in flag first while verifying Triton 26.01 ONNX Runtime backend support, then default when verified).
   - Extend `tensorrt_check.py` to verify **both batch 1 and `maximum_batch_size`** (or configurable check batches, guarding memory on huge sequence models via `export_size_estimates.py`) so batch-dependent bugs like the historical DET NMS FP16 overflow are caught at export time even without `--test_split_parity`.
3. **Native TensorRT `.plan` export (`--formats tensorrt`)**:
   - Build `model.plan` directly from the verified staged `model.onnx` using `trtexec` inside `nvcr.io/nvidia/tritonserver:26.01-py3` (no host TensorRT install needed) with explicit `--minShapes`, `--optShapes`, and `--maxShapes` covering `[1, ..., maximum_batch_size]`.
   - Support `--tensorrt_precision FP32 | FP16 | BF16` for native `.plan` engines (`--bf16` on Blackwell GB10 eliminates the FP16 65,504 overflow ceiling while keeping tensor-core throughput).
   - Write `platform: "tensorrt_plan"` in `triton_configuration.py`, store `input_contract` in `preprocessing.json` + a `tensorrt_engine_metadata.json` recording GPU name, TensorRT version, precision, and shapes, and run the exact same `tensorrt_check.py` + `export_parity.py` pipeline against the served `.plan`.
   - Measure `model.plan` (FP16 and BF16) as Row 8 in `scripts/deployment/benchmark_serving_formats.py` and `evaluate_served_formats.py`.
4. **Serving defaults, gRPC payload size, and non-TensorRT DET NMS**:
   - Expose `--dynamic_batching` (on/off) and `--instance_count` on `export_model.py` and `write_triton_configuration()`, with task-aware defaults backed by `serving_benchmark_plan.md`.
   - Add an opt-in `--input_dtype uint8` export mode (recording `"input_dtype": "uint8"` in `input_contract.py` v4 and casting `uint8 → float32` inside `InputNormalizer`) to cut gRPC request size by 4× without breaking v3 clients.
   - Speed up eager and TorchScript DET batches (`suppress_stacked_groups` / per-image top-k candidate cap before NMS) so non-TensorRT serving stops scaling quadratically with batch size.
5. **Optional later phase — PTQ INT8 / FP8 (deferred unless needed)**:
   - Only if latency or memory on an edge GPU demands it: add `trtexec`/ModelOpt calibration using a representative subset of the training loader, gated by mandatory `--test_split_parity` metric drop thresholds (e.g., fail export if headline metric drops > 0.5 points).

### Export Files And Changes

For each stage to land cleanly without changing existing CLI defaults unexpectedly, modify:

1. **`vision_training/deployment/triton/docker-compose.yml`**: Mount `./tensorrt_engine_cache:/tmp/tensorrt_engine_cache` (and add `./tensorrt_engine_cache/` to `.gitignore`).
2. **`vision_training/deployment/triton_configuration.py`**:
   - Add `"tensorrt": "tensorrt_plan"` to `EXPORT_PLATFORMS` and `"BF16"` support for native `.plan`.
   - Add `trt_profile_{min,opt,max}_shapes` emission for ONNX+TensorRT.
   - Accept `dynamic_batching: bool` and `instance_count: int`.
3. **`vision_training/deployment/tensorrt_plan.py` (new)**:
   - Wrap `docker run ... nvcr.io/nvidia/tritonserver:26.01-py3 trtexec --onnx=... --saveEngine=model.plan ...` with dynamic shape profiles, precision flags (`--fp16`, `--bf16`), and metadata output (`tensorrt_engine_metadata.json`).
4. **`vision_training/deployment/tensorrt_check.py`**:
   - Extend check batches to cover batch `1` and `maximum_batch_size` (or a memory-safe upper bound logged clearly).
   - Add BF16 eager reference comparison (`REDUCED_PRECISION_MEASURES["BF16"] = "eager BF16 vs FP32"`) alongside TF32 and FP16.
5. **`vision_training/deployment/export_model.py` & `export_parity.py` & `input_contract.py`**:
   - Wire `--formats tensorrt`, `--dynamic_batching`, `--instance_count`, and optional `--input_dtype uint8` (input contract version 4).
   - Run `export_parity.py` on `tensorrt_plan` identically to `onnx` and `torchscript`.
6. **`vision_training/models/detection/postprocessing.py`**:
   - Optimize batched NMS outside TensorRT and verify bit-for-bit or metric-identical DET test mAP.

### Export Verification

Before promoting any export change, confirm every invariant with real exports:

- **Zero cold start**: Recreate the Triton container (`docker compose down && docker compose up`) and verify first-request latency on DET is under 1 second for both cached ONNX+TRT and native `model.plan`.
- **Full-batch parity**: Run `export_model.py --test_split_parity` on CLS, DET, KPT, and M2M for `tensorrt` (`FP16` and `BF16`) and verify headline metric stays within expected precision bounds of eager FP32.
- **Stale cache safety**: Export two different checkpoints of the same architecture to version `1` and verify `build_tensorrt_engine_cache_prefix` produces different prefixes and different predictions.
- **Unit tests**: Extend `tests/deployment/test_triton_configuration.py`, `tests/deployment/test_tensorrt_check.py`, `tests/deployment/test_input_contract.py`, and `tests/deployment/test_export_model.py`.

---

## 3. Two-Node DGX Spark Distributed Training

Suppose you want to cut long training runs (such as ImageNet-merged pretraining or 1024-pixel DET/INS runs) roughly in half by pooling two DGX Sparks as one two-GPU cluster while keeping single-machine runs identical.

### DDP Versus FSDP For Two DGX Sparks

So that you pick the simplest strategy that fits two DGX Sparks (each with one GB10 GPU and 128 GB unified memory), compare both options against this repository's models:

| Criterion | `torchrun` + `DistributedDataParallel` (DDP) | `torchrun` + `FullyShardedDataParallel` (FSDP / FSDP2) |
|---|---|---|
| **Memory fit on GB10 (128 GB)** | Every model here (tens to low hundreds of millions of parameters = < 3 GB for FP32 weights + AdamW states + EMA) fits effortlessly on one Spark. | Sharding parameters across 2 nodes solves a VRAM bottleneck you do not have. |
| **Network traffic per step** | One gradient all-reduce per step, overlapped with backward pass (`1×` param volume). | Extra parameter all-gather on forward + backward plus reduce-scatter (`~1.5×–3×` traffic across the inter-node link). |
| **Compatibility with this codebase** | Clean fit with `ExponentialMovingAverage`, `model_transfer.py`, per-component optimizer parameter groups, `save_model` / `restore_last_model`, and all 10 tasks. | Requires sharded state-dict conversion for checkpoints, EMA, `model_transfer.py`, and custom wrapping policies for every task head. |
| **Complexity** | Small: one helper module + clean hooks in `main.py`, `base_trainer.py`, and `loaders.py`. | High: complex failure modes and maintenance cost across 10 task trainers. |

**Decision**: Implement **`torchrun` + `DistributedDataParallel` (DDP) only**. Skip FSDP unless you later introduce multi-billion-parameter vision-language models whose weights + optimizer + activations cannot fit inside a single Spark's 128 GB memory.

### Architecture And Traps Found In The Code

Before editing `BaseTrainer` or the loaders, account for these real details verified in the current repository:

1. **Keep single-process mode zero-overhead**: When launched normally (`python -m vision_training.main ...`, without `WORLD_SIZE` in the environment), `is_distributed` is `False`, no process group is initialized, and nothing changes.
2. **Task trainer bypass of `forward()`**: Every task trainer calls `self.model(...)` in `forward_pass` **except** `detection_trainer.py:754` (`forward_distillation_pass`), which calls `self.model.forward_detection_stages(...)`. Under DDP, calling a custom method bypasses DDP's forward hook and skips gradient synchronization. Route it through `self.distributed_model(..., return_detection_stages=True)` while keeping `self.raw_model` for attributes, `state_dict()`, `print_summary()`, `EMA`, and `predict_batch()`.
3. **`SyncBatchNorm` trap with custom subclasses**: `SequenceBatchNormalization` inherits from `nn.BatchNorm2d`, and `FeatureBatchNormalization` inherits from `nn.BatchNorm1d`. Calling `nn.SyncBatchNorm.convert_sync_batchnorm(model)` blindly replaces them and breaks sequence grouping and 3D tensor reshaping. Write a narrow helper that converts **only exact `type(module) is nn.BatchNorm2d`** (leaving `SequenceBatchNormalization`, `FeatureBatchNormalization`, and `LayerNorm`/ConvNeXt untouched).
4. **Conditionally unused parameters in DET / INS / KPT**: A batch on one rank may have zero positive RoIs for a mask/detection head or zero keypoints, causing DDP to error unless handled. Check per-task whether `find_unused_parameters=True` is needed only for tasks with conditional heads (DET, INS, KPT), keeping it `False` for CLS/SEG/SSL/sequence tasks to avoid overhead.
5. **Synchronized error and Ctrl+C handling (deadlock prevention)**: In `base_trainer.py:2840-2876`, if rank 0 hits `NonFiniteLossError` or `KeyboardInterrupt` while rank 1 proceeds to `backward()` or the next step, NCCL will hang until timeout. After computing the loss (before `step_optimizer`), all-reduce a 1-element `int8` flag across ranks for non-finite loss (so **both** ranks skip the optimizer step together) and install a SIGINT/SIGTERM handler that sets a flag all-reduced at the end of the iteration so **both** ranks exit cleanly and rank 0 saves the final checkpoint.
6. **Data sharding across infinite iteration loops**:
   - `build_native_loader` (`vision_training/data/loaders.py:52`) must accept an optional `DistributedSampler` for the training split when distributed, and `BaseTrainer.get_next_batch` must call `sampler.set_epoch(epoch)` each time the training iterator wraps so both Sparks see distinct shards every epoch.
   - `GroupedBatchSampler` (`vision_training/data/grouped_batch_sampler.py`) for SSL needs a simple rank-strided slice (`batches[rank::world_size]` with a shared epoch seed) so both Sparks never train on identical groups.
   - `unlabelled_dataloader` (KD) must also use a `DistributedSampler`.
   - `batch_size` semantics: decide clearly whether `Data.batch_size` means **per-rank** or **global** batch size. Keeping `Data.batch_size` as **global batch size** (asserting `batch_size % world_size == 0` and giving each rank `batch_size // world_size`) keeps run names, learning rates, iteration counts, and resuming a 1-Spark checkpoint on 2 Sparks 100 % consistent!
7. **Single-writer discipline (`rank == 0` only)**: Only rank 0 creates the run folder, writes `training_configuration.yaml`, `data.json`, `input_samples`, `Results.txt`, TensorBoard events, MLflow logs, checkpoints, and runs test evaluation. Rank 1 skips all filesystem writes and waits at a barrier after checkpoint saves and test evaluations (set NCCL timeout generous enough, e.g. 60 minutes, so long test evaluations on ImageNet/Open Images never time out rank 1).
8. **Shared filesystem vs mirrored datasets**: Each Spark needs the dataset at the same configured path (local NVMe mirror on both Sparks is fastest and avoids network I/O stalls); the run folder (`experiment_folder`) only needs to live on rank 0 because only rank 0 writes checkpoints and logs (on resume, rank 0 loads the checkpoint and DDP broadcasts rank 0's parameters and buffers to rank 1 at initialization, or rank 0 broadcasts the loaded checkpoint state).

### Distributed Files And Changes

To keep distributed logic isolated and easy to maintain, confine changes to these files:

1. **`vision_training/trainers/distributed.py` (new)**:
   - Small, explicit context/helper (`DistributedContext`: `enabled`, `rank`, `local_rank`, `world_size`, `is_main_process`).
   - `initialize_distributed()` (reads `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, calls `torch.cuda.set_device(local_rank)`, initializes `nccl` with explicit timeout, returns single-process context when `WORLD_SIZE` is unset).
   - `cleanup_distributed()`, `barrier()`, `all_reduce_mean(tensor)`, `any_rank_flag(flag, device)`, and `convert_plain_batchnorm_to_sync(model)` (exact `type(module) is nn.BatchNorm2d` only).
2. **`vision_training/main.py`**:
   - Call `distributed = initialize_distributed()` at startup, pass `distributed` into the trainer, and wrap `trainer.run_training_loop()` in `try ... finally: cleanup_distributed()`.
   - Gate `exits_after_diagnosis` modes (`view_input_images`, `benchmark_speed`, etc.) to refuse multi-rank launches with a clear error message.
3. **`vision_training/trainers/base_trainer.py`**:
   - Store `self.distributed`, `self.raw_model` (unwrapped `TaskModel`), and `self.model` (wrapped with `DistributedDataParallel` when `distributed.enabled`, else `self.raw_model`).
   - Load checkpoints and pretrained components on `self.raw_model` on rank 0 (broadcasting weights + buffers to rank 1 so rank 1 does not even need the checkpoint folder on disk on resume).
   - Gate console summaries, `save_input_samples`, TensorBoard writers, MLflow tracker, `save_model`, `Results.txt`, and `run_test_evaluation` behind `self.distributed.is_main_process`, surrounded by `barrier()` where needed.
   - All-reduce tracked training/validation scalar losses across ranks for accurate interval logging, all-reduce the non-finite loss flag before `step_optimizer`, and synchronize graceful stop on `SIGINT`/`SIGTERM`.
   - Call `sampler.set_epoch(epoch)` when `get_next_batch` resets the training iterator.
   - Update `ExponentialMovingAverage` on `self.raw_model` (weights are identical on both ranks after `optimizer.step()`, so EMA stays identical on rank 0 without extra communication).
4. **`vision_training/trainers/detection_trainer.py` & `vision_training/models/detection/two_stage_detector.py`**:
   - Add `return_detection_stages: bool = False` to `TwoStageDetector.forward` and use `self.model(..., return_detection_stages=True)` in `forward_distillation_pass` so DDP gradient hooks fire during detection distillation.
5. **`vision_training/data/loaders.py` & `vision_training/data/grouped_batch_sampler.py`**:
   - Pass `distributed` into `build_native_loader` and `build_grouped_batch_sampler` to shard the training and unlabelled splits cleanly across ranks with deterministic epoch seeding.
   - Keep `uses_pinned_memory()` returning `False` on integrated GB10 GPUs.

### Two-Spark Launch Commands

For two DGX Sparks connected over their direct Ethernet/QSFP link (say Spark 0 at `192.168.100.1` and Spark 1 at `192.168.100.2`, interface `enp1s0f0` or `enP7s7` — check with `ip -br addr` on both machines), launch the same command on each machine with its `node_rank`:

```bash
# On Spark 0 (rank 0, writes the run folder, TensorBoard, MLflow and checkpoints)
NCCL_SOCKET_IFNAME=enP7s7 .venv/bin/torchrun \
  --nnodes=2 --nproc_per_node=1 --node_rank=0 \
  --master_addr=192.168.100.1 --master_port=29500 \
  -m vision_training.main \
  --configuration_path="vision_training/configurations/classification/my_configuration.yaml"

# On Spark 1 (rank 1, joins Spark 0 over NCCL and runs no filesystem writes)
NCCL_SOCKET_IFNAME=enP7s7 .venv/bin/torchrun \
  --nnodes=2 --nproc_per_node=1 --node_rank=1 \
  --master_addr=192.168.100.1 --master_port=29500 \
  -m vision_training.main \
  --configuration_path="vision_training/configurations/classification/my_configuration.yaml"
```

When using the direct 200 GbE ConnectX-7 RoCE link between the two Sparks, verify RDMA is picked up by running a 10-iteration smoke run with `NCCL_DEBUG=INFO` (and set `NCCL_IB_DISABLE=0` only if needed; fall back to `NCCL_IB_DISABLE=1` over TCP if debugging connectivity).

### Distributed Verification

Before trusting multi-node training on a multi-day run, verify correctness step by step on a tiny dataset first:

- **Single-machine 2-rank loopback test (`gloo` on CPU or `nccl` on 1 GPU)**: Run `torchrun --nproc_per_node=2` on synthetic CLS, DET (with distillation), INS, KPT, SEG, M2M, and SSL for 10 iterations to verify gradient sync, `SyncBatchNorm` preservation of `SequenceBatchNormalization`, `NonFiniteLossError` lockstep skipping, and clean exit with zero hang.
- **Gradient & loss equivalence**: Compare 1 rank at `batch_size=16` against 2 ranks at per-rank `batch_size=8` (global `16`) with fixed seeds and `LayerNorm` (or `SyncBatchNorm`): losses and updated weights must match within floating-point tolerance.
- **Checkpoint portability**: Train 10 iterations on 2 Sparks, stop with Ctrl+C, resume cleanly on 1 Spark (and vice versa), confirming iteration count, optimizer state, EMA, and metrics continue seamlessly.
- **2-Spark throughput check**: Time 200 iterations of a medium CLS and DET run on 1 Spark vs 2 Sparks and confirm throughput scales near 1.7×–1.95× (identifying any network bottleneck via `NCCL_DEBUG=INFO` before starting long runs).

---

## 4. Decoupling Local Machine For Faster Onboarding

When a new engineer clones the repository onto a fresh workstation or a second DGX Spark, they should be able to install dependencies, generate synthetic shapes, train, inspect results in the control panel, and export a model in minutes without hand-editing machine paths. Every change below is small, self-contained, and avoids magic fallbacks.

**Status (2026-12-13): implemented**, CI workflow aside. The tracked configurations write `${DATA_ROOT}` and `${EXPERIMENTS_ROOT}`, replaced from `.env` by `expand_configuration_paths` of `vision_training/configuration_processing/environment_paths.py`; `vision_training/doctor.py` and `scripts/onboarding/run_smoke_pipeline.py` exist. Differences from the plan below:
- `EXPERIMENTS_ROOT` is the folder holding the experiment folders (the repository root on the Spark): the configurations write `${EXPERIMENTS_ROOT}/experiments`, `/imagenet_experiments/<size>`, `/open_images_experiments/<size>` and `/ssl-experiments-counted-shapes`, so that the existing runs keep resuming in place, rather than the `imagenet/<size>`, `open_images/<size>` and `ssl_counted_shapes` folders of the table.
- The tests are not rewritten to temporary configurations: `tests/conftest.py` points the loader at a `.env` of the test session, and its `synthetic_data_root` fixture gives the tests loading a synthetic configuration the label mapping files of the synthetic datasets.
- The manifest keeps `source_experiment_folder`, written as `${EXPERIMENTS_ROOT}/...` (or `${DATA_ROOT}/...`), since a republication compares it with the runs; the download check leaves it out.
- The control panel searches the subfolders of `EXPERIMENTS_ROOT` whose name holds `experiments`, not `EXPERIMENTS_ROOT` itself, the repository root here.
- No `.github/workflows/ci.yml`: the repository is private (Actions minutes billed on every push), the suite has never run on an x86 `ubuntu-latest` runner, and a workflow cannot be checked before it is pushed. The doctor and the smoke run check a fresh machine locally.
- The smoke run skips its export and ONNX Runtime steps without a CUDA GPU, `export_model.py` building its reference on `cuda`.

### Environment File Scoped Strictly To Tracked Configurations

In order to run the tracked synthetic and example configurations without editing paths by hand, introduce a root `.env.example` (committed) and `.env` (git-ignored) read explicitly by the configuration loader.

- **Strict scope**: Only the 29 tracked YAMLs under `vision_training/configurations/` (13 synthetic configs, 10 task `configuration_example.yaml` files, and 6 ImageNet / Open Images `configuration_{small,medium,large}_model.yaml` files) use `${DATA_ROOT}` and `${EXPERIMENTS_ROOT}`. Personal and company launch configs keep literal absolute paths and never require `.env`.
- **No automatic `/tmp` fallbacks or hidden overrides**: Read variables explicitly from `<repository_root>/.env` only, with no fallback directory. When a YAML value contains `${VAR}` and `.env` is missing or `VAR` is unset or empty, raise a `ConfigurationError` telling the user to run `cp .env.example .env` and set `VAR`.
- **Zero extra dependencies**: Parse `.env` with ~40 lines of standard-library Python (`KEY=VALUE`, ignoring blank lines and `#` comments, stripping optional matching quotes) in a dedicated module `vision_training/configuration_processing/environment_paths.py`.
- **Backward compatibility**: Literal absolute paths without `${...}` pass through untouched, so existing local configs and older run folders keep loading identically.

Tracked `.env.example` at the repository root:

```env
# Root folder holding datasets (e.g. /home/your-user/Data)
DATA_ROOT=

# Root folder where training runs, TensorBoard logs and checkpoints are written
EXPERIMENTS_ROOT=

# Optional: shared MLflow tracking URI (leave commented to use the local backend inside EXPERIMENTS_ROOT)
# MLFLOW_TRACKING_URI=
```

Single integration point in `vision_training/configuration_processing/configuration_loader.py` (`prepare_experiment_configuration`, right after `check_configuration_keys`), expanding `${VAR}` across all 9 path keys listed in `vision_training/configuration_processing/configuration_keys.py`:

| Section | Keys Expanded | Notes |
|---|---|---|
| `ExperimentConfiguration` | `experiment_folder`, `train_data_folder`, `validation_data_folder`, `test_data_folder`, `tracking.tracking_uri` (when string) | Runs before `Path(...)` conversion and before `tracking_root` is copied from `experiment_folder`. |
| `Data.label_mapping` | `mapping_file_path` | Runs before `build_label_dictionary` opens the JSON file. |
| `Distillation` | `teacher_experiment_folder`, `unlabelled_data_folder` | Ignored when `null`. |
| `<Component>.pretrained` | `experiment_folder` (for every section in `PRETRAINED_COMPONENT_NAMES`) | Runs before `resolve_pretrained_path`, keeping `pretrained_models/<name>` resolution intact. |

Path mapping across all 29 tracked configurations:

| Tracked Configurations | Count | Current Literal Prefix | Replacement |
|---|---|---|---|
| Synthetic & task `configuration_example.yaml` (`experiment_folder`) | 21 | `/home/robert_kelevra/Projects/visual-language-model-spark/experiments` | `${EXPERIMENTS_ROOT}` |
| SSL counted shapes (`configuration_counted_shapes_{barlow_twins,simclr}.yaml`) | 2 | `/home/robert_kelevra/Projects/visual-language-model-spark/ssl-experiments-counted-shapes` | `${EXPERIMENTS_ROOT}/ssl_counted_shapes` |
| ImageNet pretraining (`classification/configuration_{small,medium,large}_model.yaml`) | 3 | `/home/robert_kelevra/Projects/visual-language-model-spark/imagenet_experiments/<size>` | `${EXPERIMENTS_ROOT}/imagenet/<size>` |
| Open Images pretraining (`object_detection/configuration_{small,medium,large}_model.yaml`) | 3 | `/home/robert_kelevra/Projects/visual-language-model-spark/open_images_experiments/<size>` | `${EXPERIMENTS_ROOT}/open_images/<size>` |
| All `*_data_folder` and `mapping_file_path` keys | 29 | `/home/robert_kelevra/Data/...` | `${DATA_ROOT}/...` |

Two real codebase interactions to handle at the same time:
1. **Saved `training_configuration.yaml`**: `base_trainer.py:1215` copies the raw YAML via `copyfile`, so saved configs from tracked runs stay portable across machines (for example between Spark 0 and Spark 1) while old saved configs with literal paths keep loading as before.
2. **Fresh-machine tests**: `tests/scripts/evaluation/test_evaluate_checkpoint.py` (`lines 37, 75, 97, 156, 174, 185, 213, 228`) currently passes tracked YAMLs straight to `load_experiment_configuration`, which fails on any machine lacking local mapping files or `.env`. Switch those tests to write temporary `tmp_path` configs (the pattern already used by `write_task_configuration` in `tests/configuration_processing/test_configuration_checker.py:923`).

### Synthetic Dataset Defaults And One-Command Generation

To avoid typing matching `--output_folder` paths across ten separate commands in `README.md`, make `vision_training/data/synthetic/create_synthetic_dataset.py` share one source of truth with the 13 synthetic configurations:

- **Canonical `TASK_DEFAULT_SUBFOLDERS` mapping**: Store the exact subfolder of every synthetic dataset under `${DATA_ROOT}`:

| `--task` | Relative Subfolder Under `${DATA_ROOT}` | Synthetic Configurations Reading It |
|---|---|---|
| `classification` | `classifier_data/synthetic_shapes` | `classification/configuration_synthetic_shapes.yaml`, `self_supervised/configuration_synthetic_shapes.yaml` |
| `multi_label_classification` | `classifier_data/synthetic_counted_shapes` | `classification/configuration_synthetic_counted_shapes.yaml` |
| `instance_segmentation` | `instance_segmentation_data/synthetic_shapes` | `object_detection/configuration_synthetic_shapes.yaml`, `instance_segmentation/configuration_synthetic_shapes.yaml` |
| `keypoint_detection` | `keypoint_data/synthetic_shapes` | `keypoint_detection/configuration_synthetic_shapes.yaml` |
| `semantic_segmentation` | `segmentation_data/synthetic_shapes` | `semantic_segmentation/configuration_synthetic_shapes.yaml` |
| `sequence_classification` | `sequence_data/synthetic_moving_shapes` | `sequence_classification/configuration_synthetic_sequences.yaml` |
| `sequence_labelling` | `sequence_data/synthetic_changing_shapes` | `sequence_labelling/configuration_synthetic_sequences.yaml` |
| `sequence_comparison` | `sequence_data/synthetic_object_loss_pairs` | `sequence_comparison/configuration_synthetic_pairs.yaml` |
| `frame_selection` | `sequence_data/synthetic_selected_shapes` | `frame_selection/configuration_synthetic_sequences.yaml` |
| `self_supervised` | `self_supervised_data/synthetic_counted_shapes` | `self_supervised/configuration_counted_shapes_{simclr,barlow_twins}.yaml` |

- **Optional `--output_folder`**: When `--output_folder` is omitted, resolve `${DATA_ROOT}/<subfolder>` from `.env` (failing loudly if neither `--output_folder` nor `.env` `DATA_ROOT` is set). Passing `--output_folder` explicitly keeps working identically.
- **Batch and fast presets**: Add `--task=all` (iterating every entry of `TASK_DEFAULT_SUBFOLDERS`) and `--quick` (small onboarding split sizes such as `train=200 validation=40 test=40`, overridable by `--split_sizes`).

Day-1 quick start drops to three commands:

```bash
# Copy the template once and fill DATA_ROOT and EXPERIMENTS_ROOT
cp .env.example .env

# Generate the synthetic classification dataset in its standard DATA_ROOT subfolder
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=classification

# Train immediately with zero YAML edits
uv run python -m vision_training.main --configuration_path="vision_training/configurations/classification/configuration_synthetic_shapes.yaml"
```

### Leaner Environment Setup And Preflight Doctor

Before a newcomer hits a slow install, an OpenCV conflict, or a deep CUDA/Docker traceback, simplify `uv sync` and add a two-second environment check:

- **Opt-in `fiftyone` group (`pyproject.toml:43`)**: Change `default-groups = ["dev", "datasets"]` to `default-groups = ["dev"]`. `vision_training/data/data_retriever.py:61-62` already lazy-imports `fiftyone` via `importlib` and `tests/data/test_data_retriever.py:138` already tests running without it. Engineers who download FiftyOne datasets run `uv sync --group datasets`; everyone else gets a faster install with no MongoDB or duplicate OpenCV build.
- **Preflight CLI (`vision_training/doctor.py`)**: Run `uv run python -m vision_training.doctor` to print a compact `rich` pass/warn/fail table checking:
  1. Python version matching `.python-version`, `torch` version, CUDA availability, and GPU name (`GB10` / discrete).
  2. `<repository_root>/.env` presence, non-empty `DATA_ROOT` and `EXPERIMENTS_ROOT`, writability of `EXPERIMENTS_ROOT`, and free disk space on both volumes.
  3. Which synthetic datasets from `TASK_DEFAULT_SUBFOLDERS` already exist under `DATA_ROOT` (with the exact one-line generation command for missing ones).
  4. Docker + NVIDIA Container Runtime + Triton image (`nvcr.io/nvidia/tritonserver:26.01-py3`), reusing `check_triton_available()` from `vision_training/deployment/triton_server.py`.
  5. Published pretrained models status (`is_model_up_to_date` from `vision_training/models/pretrained_models.py`), and an optional `--check_configs` flag delegating to `vision_training/check_configuration.py` across the tracked YAMLs.
  - Exit `0` when required checks pass, `1` on hard failures, printing the exact fix for every failed row.

### Control Panel Discovery And Repository Hygiene

So that the browser control panel works with zero flags on a fresh machine and `git status` stays clean during day-to-day work:

- **Control panel `.env` discovery (`vision_training/control_panel/run_discovery.py` & `serve_control_panel.py`)**:
  - `find_default_experiments_roots()` (`run_discovery.py:66-86`) currently regex-scrapes `experiment_folder:` from raw YAML text (`EXPERIMENT_FOLDER_PATTERN`). Update it to expand `${...}` via `environment_paths.py` (ignoring unresolved placeholders quietly if `.env` is absent) and directly include `EXPERIMENTS_ROOT` from `.env` when set and existing.
  - In `serve_control_panel.py:90`, add `DATA_ROOT` from `.env` to default `readable_roots` when it lies outside `Path.home()`, so dataset browsing works immediately with zero flags (`uv run python -m vision_training.control_panel.serve_control_panel`).
- **Keep company and local scratch configs cleanly separated**:
  - Keep `vision_training/configurations/` strictly to tracked example, synthetic, and pretraining templates. Add `vision_training/configurations/ficha_configuration_files/`, `vision_training/configurations/**/previous_configurations/`, and `vision_training/configurations/**/run-*.yaml` to `.gitignore` so local experiments stay out of `git status`.
  - In `scripts/models/publish_pretrained_model.py`, stop writing local `/home/<user>/...` `source_experiment_folder` paths into `pretrained_models/manifest.json` (the run name alone is enough; downloads only read `drive_file_id`).

### Fresh-Machine CI And End-To-End Smoke Script

Whenever a commit lands on `main` or a teammate runs the full pipeline for the first time, two small additions guarantee the fresh-machine workflow stays unbroken:

- **Lightweight CPU CI workflow (`.github/workflows/ci.yml`)**:
  - Trigger on push and pull requests to `main` using `ubuntu-latest`.
  - Install with `uv sync --group dev` (no `fiftyone`, proving the lean default install works cleanly).
  - Run `pytest` on the CPU-safe unit and configuration test suite with **no `.env` file present** (proving zero hidden local-machine assumptions).
  - Write a temporary `.env` inside the runner workspace and run `vision_training/check_configuration.py` against all 29 tracked YAMLs (without `--check_paths`, verifying every tracked YAML stays syntactically and structurally valid).
- **One-command end-to-end smoke script (`scripts/onboarding/run_smoke_pipeline.py`)**:
  - Takes `--output_folder` (required or under `EXPERIMENTS_ROOT/onboarding_smoke` from `.env`) and optional `--skip_tensorrt_check`.
  - Runs the complete repository lifecycle in ~2 minutes on synthetic classification: generates a tiny synthetic split (`train=64 validation=16 test=16`), checks the config with `check_configuration`, trains for 20 iterations, runs `evaluate_checkpoint`, exports TorchScript + ONNX via `export_model`, and runs an ONNX Runtime inference check.
  - Prints a concise summary table of the created run folder, test accuracy, and exported files so a newcomer sees every stage succeed end to end on Day 1.

### Onboarding Files And Changes

Should you implement these onboarding improvements step by step, modify these files in order:

1. **`.env.example` (new) & `.gitignore`**: Add the `.env.example` template; ignore `.env`, `ficha_configuration_files/`, `previous_configurations/`, and `run-*.yaml` under `vision_training/configurations/`.
2. **`vision_training/configuration_processing/environment_paths.py` (new)**: Stdlib `.env` reader (`load_repository_environment`) and strict `${VAR}` expander (`expand_path_variables`) with loud `ConfigurationError` messages and zero `/tmp` fallback.
3. **`vision_training/configuration_processing/configuration_loader.py`**: Call `expand_path_variables` in `prepare_experiment_configuration` on all 9 path keys before `Path(...)` conversion, `build_label_dictionary`, and `resolve_pretrained_path`.
4. **29 tracked YAMLs in `vision_training/configurations/`**: Replace `/home/robert_kelevra/...` prefixes with `${DATA_ROOT}` and `${EXPERIMENTS_ROOT}`.
5. **`tests/scripts/evaluation/test_evaluate_checkpoint.py`**: Rewrite direct tracked-YAML loads to temporary `tmp_path` copies so `pytest` passes on a fresh clone with no `.env` or local data.
6. **`vision_training/data/synthetic/create_synthetic_dataset.py`**: Add `TASK_DEFAULT_SUBFOLDERS`, make `--output_folder` default to `${DATA_ROOT}/<subfolder>`, and add `--task=all` and `--quick`.
7. **`pyproject.toml`**: Change `default-groups = ["dev", "datasets"]` to `default-groups = ["dev"]`.
8. **`vision_training/doctor.py` (new)**: Implement the fast environment, `.env`, dataset, Docker/Triton, and pretrained-model preflight check.
9. **`vision_training/control_panel/run_discovery.py` & `serve_control_panel.py`**: Expand `${EXPERIMENTS_ROOT}` inside `find_default_experiments_roots` and include `EXPERIMENTS_ROOT` / `DATA_ROOT` from `.env` by default.
10. **`scripts/models/publish_pretrained_model.py` & `pretrained_models/manifest.json`**: Omit machine-local `source_experiment_folder` paths on future publications.
11. **`.github/workflows/ci.yml` (new) & `scripts/onboarding/run_smoke_pipeline.py` (new)**: Add fresh-machine CPU CI and the 2-minute end-to-end onboarding smoke script.
12. **`README.md`**: Update Prerequisites and Quick Start to the 3-command `.env` + synthetic workflow, document `vision_training.doctor`, `uv sync --group datasets`, and `run_smoke_pipeline.py`.

### Onboarding Verification

After applying the changes, verify the fresh-machine path from a clean environment before merging:

- **Zero hardcoded paths in tracked YAMLs**: Run `git ls-files vision_training/configurations/ | xargs grep "/home/robert_kelevra"` and confirm 0 matches.
- **Loud failure without `.env`**: Temporarily rename `.env` and run `check_configuration.py` on `configuration_synthetic_shapes.yaml`; confirm it exits `1` with a clear message naming `.env.example` and `DATA_ROOT` / `EXPERIMENTS_ROOT`.
- **Unit tests without `.env`**: Add `tests/configuration_processing/test_environment_paths.py` (parsing, missing-var error, literal-path pass-through, `pretrained_models/<name>` preserved) and run `pytest` on `tests/configuration_processing/` and `tests/scripts/evaluation/test_evaluate_checkpoint.py` with no `.env` present.
- **Full Day-1 dry run**: Restore `.env`, run `uv run python -m vision_training.doctor`, generate synthetic classification with `--task=classification --quick` (no `--output_folder`), run `scripts/onboarding/run_smoke_pipeline.py`, and launch `serve_control_panel.py` with zero flags to confirm the run appears automatically.

---

## Recommended Implementation Order

To get the fastest practical return with the lowest risk, tackle the remaining tracks in this sequence (Section 1 ConvNeXt blocks and Section 4 onboarding, CI workflow aside, already implemented on 2026-12-13):

| Order | Track | Deliverable | Why In This Order |
|---|---|---|---|
| **1** | Onboarding & `.env` (Section 4, Steps 1–9) | `.env` + `.env.example`, loader expansion, synthetic defaults, leaner `uv sync`, `doctor.py`, control panel discovery | Smallest diff; immediately decouples all 29 tracked configs so both DGX Sparks and new teammates share one zero-edit workflow. |
| **2** | Export & Parity (Section 2, Stage 1–2) | Persistent Triton engine cache + multi-batch TRT parity check + dynamic-shape profiles | Small diff; removes 34 s cold starts and closes the unchecked batch-size gap immediately. |
| **3** | 2-Spark `torchrun` + DDP (Section 3) | `distributed.py` + `BaseTrainer` / `loaders.py` / `detection_trainer.py` DDP support | Lets you run ConvNeXt ImageNet / Open Images pretrainings at ~2× speed across both Sparks (benefiting directly from `.env` path decoupling between Spark 0 and Spark 1). |
| **4** | Export & Parity (Section 2, Stage 3–4) + CI/Smoke (Section 4, Step 11) | Native TensorRT `.plan` export (FP16 & BF16), serving defaults, uint8 gRPC option, batched NMS, plus CPU CI and end-to-end smoke script | Unlocks GB10 BF16 serving, maximum Triton throughput, and permanent fresh-machine regression protection. |
