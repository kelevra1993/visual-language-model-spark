# Improving Grade Plan

In order to raise the repository from a single-workstation vision workbench to a stronger training and serving tool without adding unused cloud infrastructure, this plan covers the three areas that matter here: native ConvNeXt blocks inside the existing backbone, stricter export and TensorRT serving parity, and simple two-node distributed training across two DGX Sparks. Plain ViT, `timm`, and testing/documentation rework are deliberately left out.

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

## Recommended Implementation Order

To get the fastest practical return with the lowest risk, tackle the three tracks in this sequence:

| Order | Track | Deliverable | Why First |
|---|---|---|---|
| **1** | Export & Parity (Stage 1–2) | Persistent Triton engine cache + multi-batch TRT parity check + dynamic-shape profiles | Smallest diff; removes 34 s cold starts and closes the unchecked batch-size gap immediately. |
| **2** | ConvNeXt Block | Native `ConvNeXt` block inside `Backbone` + tests + export check + synthetic ablation | Directly improves model quality across all 10 tasks before launching any new large pretraining. |
| **3** | 2-Spark `torchrun` + DDP | `distributed.py` + `BaseTrainer` / `loaders.py` / `detection_trainer.py` DDP support | Lets you run the new ConvNeXt ImageNet / Open Images pretrainings at ~2× speed across both Sparks. |
| **4** | Export & Parity (Stage 3–4) | Native TensorRT `.plan` export (FP16 & BF16), serving defaults, uint8 gRPC option, batched NMS | Unlocks GB10 BF16 serving and maximum Triton throughput once new models are ready. |
