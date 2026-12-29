# Improving Grade Plan

In order to raise the repository from a single-workstation vision workbench to a stronger training and serving tool without adding unused cloud infrastructure, this plan covers the seven areas that matter here: ConvNeXt blocks inside the existing backbone (tested, then removed), stricter export and TensorRT serving parity, simple two-node distributed training across two DGX Sparks, decoupling local machine paths for fast onboarding, hybrid attention blocks in the backbone (implemented, not benchmarked), the DINO self-supervised method with the Gram anchoring of DINOv3 (implemented, first run on ImageNet-100 finished without the anchoring), and the JEPA self-supervised methods (LeJEPA implemented, first run on ImageNet-100 finished). Plain ViT, `timm`, and general testing/documentation rework are deliberately left out.

## Table Of Content
- [1. ConvNeXt Blocks In The Backbone](#1-convnext-blocks-in-the-backbone)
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
- [5. Hybrid Attention Blocks In The Backbone](#5-hybrid-attention-blocks-in-the-backbone)
  - [Why Convolutions First](#why-convolutions-first)
  - [Block Design](#block-design)
  - [Where Attention Starts](#where-attention-starts)
  - [What Changes And What It Breaks](#what-changes-and-what-it-breaks)
  - [Transfer From The ImageNet Pretrainers](#transfer-from-the-imagenet-pretrainers)
  - [Training Recipe](#training-recipe)
  - [Attention Files And Changes](#attention-files-and-changes)
  - [Attention Verification](#attention-verification)
  - [Implementation Notes](#implementation-notes)
  - [Benchmark Protocol](#benchmark-protocol)
  - [Left Out For Now](#left-out-for-now)
- [6. DINO Self-Supervised Method](#6-dino-self-supervised-method)
  - [What DINOv3 Adds To DINOv2](#what-dinov3-adds-to-dinov2)
  - [How DINO Maps To The Hybrid Backbone](#how-dino-maps-to-the-hybrid-backbone)
  - [Gram Anchoring Key](#gram-anchoring-key)
  - [Comparing DINOv2 And DINOv3](#comparing-dinov2-and-dinov3)
  - [DINO Files And Changes](#dino-files-and-changes)
  - [DINO Verification](#dino-verification)
  - [Left Out Of The DINO Method](#left-out-of-the-dino-method)
- [7. JEPA Self-Supervised Methods](#7-jepa-self-supervised-methods)
  - [Which JEPA First](#which-jepa-first)
  - [How LeJEPA Works](#how-lejepa-works)
  - [How LeJEPA Maps To The Repository](#how-lejepa-maps-to-the-repository)
  - [LeJEPA Keys](#lejepa-keys)
  - [JEPA Files And Changes](#jepa-files-and-changes)
  - [JEPA Verification](#jepa-verification)
  - [Comparing JEPA And DINO](#comparing-jepa-and-dino)
  - [JEM As A Second Step](#jem-as-a-second-step)
  - [Left Out Of The JEPA Plan](#left-out-of-the-jepa-plan)
- [Recommended Implementation Order](#recommended-implementation-order)

---

## 1. ConvNeXt Blocks In The Backbone

**Status (2026-12-17): tested and removed.** The ConvNeXt blocks were built on 2026-12-13, fell far behind the residual blocks when trained from scratch, and were removed. The results are in stage 15 of the [classification experiment plan](architecture_benchmarking/experiment_plan.md#stage-15-convnext-blocks-7-launches).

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

**Status (2026-12-18): implemented, not yet run on two Sparks.** `vision_training/trainers/distributed.py`, `main.py`, `BaseTrainer`, the loaders and the forward passes of the trainers follow the plan below; the launch and the rules are in [Distributed Training](reference/training_reference.md#distributed-training). Checked here with two processes on the CPU (gloo): every task trains on disjoint shares with the same weights in both processes, and a single process trains exactly as before (same losses and weights over 6 steps of CLS, DET and M2M). This Spark has one GPU, so NCCL and the speed of two Sparks are not measured. Differences from the plan below:
- `batch_size` is per GPU, not global (the user's choice): every GPU takes the whole batch, so two GPUs train twice the samples per step; the learning rate, the run name and `number_iterations` are unchanged.
- No `SyncBatchNorm`: with the whole batch on every GPU, plain batch normalization already normalizes over the configured batch, and DistributedDataParallel copies the statistics of the first process at every forward pass. `convert_plain_batchnorm_to_sync` is not written.
- The detection distillation reaches `forward_detection_stages` through `ModelMethodRouter`, the module DistributedDataParallel wraps (`self.training_model(method_name=...)`), instead of a `return_detection_stages` argument of `TwoStageDetector.forward`.
- Every process reads the checkpoint at a resume (the run folder at the same path on both Sparks, shared or copied) instead of a broadcast from the first process; `check_processes_agree` stops the launch when the processes find another iteration, other classes, other trainable parameters or other batches.
- `find_unused_parameters` is on for DET, INS and KPT. One step on the smoke configurations, also on a batch without objects, left no parameter without gradient in any task.
- An error of one process other than a non-finite loss ends every process (`DistributedTrainingError`, then torchrun), instead of being skipped. Ctrl+C is a stop request shared with the step metrics, so `--shutdown_timeout` of torchrun must cover the longest test evaluation.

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
3. **`SyncBatchNorm` trap with custom subclasses**: `SequenceBatchNormalization` inherits from `nn.BatchNorm2d`, and `FeatureBatchNormalization` inherits from `nn.BatchNorm1d`. Calling `nn.SyncBatchNorm.convert_sync_batchnorm(model)` blindly replaces them and breaks sequence grouping and 3D tensor reshaping. Write a narrow helper that converts **only exact `type(module) is nn.BatchNorm2d`** (leaving `SequenceBatchNormalization`, `FeatureBatchNormalization`, and `LayerNorm` untouched).
4. **Conditionally unused parameters in DET / INS / KPT**: A batch on one rank may have zero positive RoIs for a mask/detection head or zero keypoints, causing DDP to error unless handled. Check per-task whether `find_unused_parameters=True` is needed only for tasks with conditional heads (DET, INS, KPT), keeping it `False` for CLS/SEG/SSL/sequence tasks to avoid overhead.
5. **Synchronized error and Ctrl+C handling (deadlock prevention)**: In `base_trainer.py:2840-2876`, if rank 0 hits `NonFiniteLossError` or `KeyboardInterrupt` while rank 1 proceeds to `backward()` or the next step, NCCL will hang until timeout. After computing the loss (before `step_optimizer`), all-reduce a 1-element `int8` flag across ranks for non-finite loss (so **both** ranks skip the optimizer step together) and install a SIGINT/SIGTERM handler that sets a flag all-reduced at the end of the iteration so **both** ranks exit cleanly and rank 0 saves the final checkpoint.
6. **Data sharding across infinite iteration loops**:
   - `build_native_loader` (`vision_training/data/loaders.py:52`) must accept an optional `DistributedSampler` for the training split when distributed, and `BaseTrainer.get_next_batch` must call `sampler.set_epoch(epoch)` each time the training iterator wraps so both Sparks see distinct shards every epoch.
   - Since 2026-12-22 `Data.grouped_batches` and its `GroupedBatchSampler` are gone, removed with SimCLR: the SSL batches are random and shared out like those of the other tasks.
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
5. **`vision_training/data/loaders.py`**:
   - Pass `distributed` into `build_native_loader` to shard the training and unlabelled splits cleanly across ranks with deterministic epoch seeding.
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
- `EXPERIMENTS_ROOT` is the folder holding the experiment folders (the repository root on the Spark): the configurations write `${EXPERIMENTS_ROOT}/experiments`, `/imagenet_experiments/<size>` and `/open_images_experiments/<size>`, so that the existing runs keep resuming in place, rather than the `imagenet/<size>` and `open_images/<size>` folders of the table.
- Since 2026-12-22 the two counted shapes files of the self-supervised task are gone, with SimCLR and Barlow Twins, and so is `--task=self_supervised` of the generator, which wrote their dataset.
- The tests are not rewritten to temporary configurations: `tests/conftest.py` points the loader at a `.env` of the test session, and its `synthetic_data_root` fixture gives the tests loading a synthetic configuration the label mapping files of the synthetic datasets.
- The manifest keeps `source_experiment_folder`, written as `${EXPERIMENTS_ROOT}/...` (or `${DATA_ROOT}/...`), since a republication compares it with the runs; the download check leaves it out.
- The control panel searches the subfolders of `EXPERIMENTS_ROOT` whose name holds `experiments`, not `EXPERIMENTS_ROOT` itself, the repository root here.
- No `.github/workflows/ci.yml`: the repository is private (Actions minutes billed on every push), the suite has never run on an x86 `ubuntu-latest` runner, and a workflow cannot be checked before it is pushed. The doctor and the smoke run check a fresh machine locally.
- The smoke run skips its export and ONNX Runtime steps without a CUDA GPU, `export_model.py` building its reference on `cuda`.

### Environment File Scoped Strictly To Tracked Configurations

In order to run the tracked synthetic and example configurations without editing paths by hand, introduce a root `.env.example` (committed) and `.env` (git-ignored) read explicitly by the configuration loader.

- **Strict scope**: Only the 29 tracked YAMLs under `vision_training/configurations/` (13 synthetic configs, 10 task `configuration_example.yaml` files, and 6 ImageNet / Open Images `configuration_{small,medium,large}_model.yaml` files) use `${DATA_ROOT}` and `${EXPERIMENTS_ROOT}`. Local launch configs keep literal absolute paths and never require `.env`.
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

Path mapping across all 27 tracked configurations:

| Tracked Configurations | Count | Current Literal Prefix | Replacement |
|---|---|---|---|
| Synthetic & task `configuration_example.yaml` (`experiment_folder`) | 21 | `/home/robert_kelevra/Projects/visual-language-model-spark/experiments` | `${EXPERIMENTS_ROOT}` |
| ImageNet pretraining (`classification/configuration_{small,medium,large}_model.yaml`) | 3 | `/home/robert_kelevra/Projects/visual-language-model-spark/imagenet_experiments/<size>` | `${EXPERIMENTS_ROOT}/imagenet/<size>` |
| Open Images pretraining (`object_detection/configuration_{small,medium,large}_model.yaml`) | 3 | `/home/robert_kelevra/Projects/visual-language-model-spark/open_images_experiments/<size>` | `${EXPERIMENTS_ROOT}/open_images/<size>` |
| All `*_data_folder` and `mapping_file_path` keys | 27 | `/home/robert_kelevra/Data/...` | `${DATA_ROOT}/...` |

Two real codebase interactions to handle at the same time:
1. **Saved `training_configuration.yaml`**: `base_trainer.py:1215` copies the raw YAML via `copyfile`, so saved configs from tracked runs stay portable across machines (for example between Spark 0 and Spark 1) while old saved configs with literal paths keep loading as before.
2. **Fresh-machine tests**: `tests/scripts/evaluation/test_evaluate_checkpoint.py` (`lines 37, 75, 97, 156, 174, 185, 213, 228`) currently passes tracked YAMLs straight to `load_experiment_configuration`, which fails on any machine lacking local mapping files or `.env`. Switch those tests to write temporary `tmp_path` configs (the pattern already used by `write_task_configuration` in `tests/configuration_processing/test_configuration_checker.py:923`).

### Synthetic Dataset Defaults And One-Command Generation

To avoid typing matching `--output_folder` paths across ten separate commands in `README.md`, make `vision_training/data/synthetic/create_synthetic_dataset.py` share one source of truth with the 11 synthetic configurations:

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
- **Keep the local launch files apart from the tracked ones**:
  - Keep `vision_training/configurations/` strictly to tracked example, synthetic, and pretraining templates. Add `vision_training/configurations/*_configuration_files/`, `vision_training/configurations/**/previous_configurations/`, and `vision_training/configurations/**/run-*.yaml` to `.gitignore` so local experiments stay out of `git status`.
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

1. **`.env.example` (new) & `.gitignore`**: Add the `.env.example` template; ignore `.env`, `*_configuration_files/`, `previous_configurations/`, and `run-*.yaml` under `vision_training/configurations/`.
2. **`vision_training/configuration_processing/environment_paths.py` (new)**: Stdlib `.env` reader (`load_repository_environment`) and strict `${VAR}` expander (`expand_path_variables`) with loud `ConfigurationError` messages and zero `/tmp` fallback.
3. **`vision_training/configuration_processing/configuration_loader.py`**: Call `expand_path_variables` in `prepare_experiment_configuration` on all 9 path keys before `Path(...)` conversion, `build_label_dictionary`, and `resolve_pretrained_path`.
4. **27 tracked YAMLs in `vision_training/configurations/`**: Replace `/home/robert_kelevra/...` prefixes with `${DATA_ROOT}` and `${EXPERIMENTS_ROOT}`.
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

## 5. Hybrid Attention Blocks In The Backbone

Suppose you want transformer layers in the backbone of every task. You also want to keep the convolutions that turn the image into tokens, the published ImageNet backbones and the heads that read the blocks.

**Status (2026-12-19): implemented, not benchmarked.** On 2026-12-19 the user chose three things. First, the hybrid design below: convolution blocks, then attention blocks from block `k`. Second, weights trained in this repository only: the convolution blocks load from the published `imagenet-classification-*` runs, and no external ViT weights are used. Third, this design comes before any code. Plain ViT and `timm` stay out. The code followed the same day, as planned below except for the points of [Implementation Notes](#implementation-notes). The benchmark is not launched.

### Why Convolutions First

In case you wonder whether plain ViT is still the norm: it is, for large pretrained backbones such as DINOv3 and the SAM 3 Perception Encoder, trained on hundreds of millions of images. Models trained from scratch or on mid-size data put convolutions first and attention at stride 16 to 32. This repository mostly trains from scratch on mid-size data, where ConvNeXt already failed.

| Finding | Source |
|---|---|
| "hybrids slightly outperform ViT at small computational budgets, but the difference vanishes for larger models" | ViT ([2010.11929](https://arxiv.org/abs/2010.11929)), §4.4, Fig. 5 |
| Trained on ImageNet-1k alone, ViT gives "modest accuracies of a few percentage points below ResNets of comparable size" | ViT, §1 |
| A stem of 3x3 stride-2 convolutions "converges faster", trains with AdamW or SGD and "shows greater stability to learning rate and weight decay choice". At 4 GFLOPs and 50 epochs, the top-1 error goes from 27.7 to 24.0 with AdamW, and from 33.0 to 24.7 with SGD | Xiao et al. ([2106.14881](https://arxiv.org/abs/2106.14881)), Fig. 1, Table 3 |
| Generalisation on ImageNet-1k: C-C-C-C ≈ C-C-C-T ≥ C-C-T-T > C-T-T-T ≫ ViT. Capacity: C-C-T-T ≈ C-T-T-T > ViT. C-C-T-T is kept, with "convolution stages must appear before Transformer stages" | CoAtNet ([2106.04803](https://arxiv.org/abs/2106.04803)), §2.2 |
| Two ResNet-50 stages under six DeiT-S layers reach 80.9 %, against 79.9 % for DeiT-S and 78.4 % for ResNet-50. The grafted models converge "similar to a convnet during the early epochs" | LeViT ([2104.01136](https://arxiv.org/abs/2104.01136)), §3.2, Table 1 |
| One attention layer on the stride-32 map only: 46.8 AP at 7.9 ms, against 46.4 AP at 12.2 ms on every scale | RT-DETR ([2304.08069](https://arxiv.org/abs/2304.08069)), Table 3 |
| ViT-B in Mask R-CNN from random weights: 48.1 box AP, against 51.2 after MAE pretraining | ViTDet ([2203.16527](https://arxiv.org/abs/2203.16527)), Table 4 |
| ConvNeXt blocks trained from scratch here: 19.82 %, against 86.45 % for the residual blocks | [Stage 15](architecture_benchmarking/experiment_plan.md#stage-15-convnext-blocks-7-launches) |

The design is the hybrid of the ViT paper: "the input sequence is obtained by simply flattening the spatial dimensions of the feature map and projecting to the Transformer dimension" (ViT §3.1). The convolution blocks act as the patch embedding.

### Block Design

Should you need the layout: blocks `1` to `k-1` stay `ConvolutionBlock`s, with their residual, squeeze-and-excitation and inception settings. Blocks `k` to the last become `AttentionBlock`s. Every attention block runs these steps:
1. A 1x1 convolution projects the channels when the input and output channels differ (ViT §3.1, 1x1 patches).
2. The map is flattened into `H x W` tokens.
3. Every layer computes `x = x + Attention(LayerNorm(x))`, then `x = x + MLP(LayerNorm(x))`.
4. The position convolution is added after the first layer.
5. A LayerNorm normalizes the block output. The tokens are folded back into a map, and the same 2x2 max pooling as a convolution block ends the block.

| Part | Paper | Official code | Here |
|---|---|---|---|
| Layer order | Pre-norm encoder (ViT §3.1, Eq. 2-3) | `Encoder1DBlock`: LayerNorm, attention, residual, LayerNorm, MLP, residual (google-research/vision_transformer `vit_jax/models_vit.py:138-156`, commit 64801f1b). timm `Block.forward` (`timm/models/vision_transformer.py:215`, commit 70962d05) | Same |
| Attention | Multi-head self-attention | timm `Attention`: one `qkv` linear, `scaled_dot_product_attention`, one `proj` linear (`timm/layers/attention.py:102-124`). DeiT uses `qkv_bias=True` (facebookresearch/deit `models.py:65`, commit 7e160fe4) | `nn.Linear(C, 3C)` with bias, `F.scaled_dot_product_attention`, `nn.Linear(C, C)` |
| Heads | "we set the size of each attention head to 32". Going from 32 to 64 "can slightly hurt performance" (CoAtNet Table 3, Table 8) | | `C / 32` heads (`ATTENTION_HEAD_CHANNELS = 32`): 4 heads at 128 channels, 8 at 256 |
| MLP | Hidden width of 4 times the channels, GELU | `mlp_ratio=4` (`deit/models.py:65`) | `Linear(C, 4C)`, GELU, `Linear(4C, C)` |
| Normalization | LayerNorm | `partial(nn.LayerNorm, eps=1e-6)` (`deit/models.py:66`) | LayerNorm with epsilon 1e-6. `feature_map_normalization` still applies to the convolution blocks only |
| Position | PEG: "a 2-D convolution with kernel k (k≥3) and (k−1)/2 zero paddings", where "the zero paddings here are important to make the model be aware of the absolute positions". Placed after the first encoder: 72.4 %, against 70.6 % before it and 68.2 % without (CPVT [2102.10882](https://arxiv.org/abs/2102.10882), §3.2, Table 6) | `PosCNN`: 3x3 depthwise `Conv2d` with bias and padding 1, added to its input (Meituan-AutoML/Twins `gvt.py:305-320`, commit c1ff6714), after layer 0 of every stage (`gvt.py:377-378`) | Same, once per attention block, after its first layer |
| Class token | CPVT-GAP replaces it with global average pooling (CPVT §3.3) | `return x.mean(dim=1)` (`gvt.py:384`) | None: the heads read the map, as today |
| Block output | | A LayerNorm on every output stage of Swin (`norm{i}`, SwinTransformer/Swin-Transformer-Object-Detection `mmdet/models/backbones/swin_transformer.py:550-553`, commit c7b20110). `encoder_norm` of ViT (`models_vit.py:206`) | A LayerNorm at the end of every attention block, read by the pooling, the detection levels and the decoder |
| Downsampling | "the standard max pooling of stride 2 is directly applied to the input states of both branches" (CoAtNet App. A.1, Eq. 4) | | 2x2 max pooling after the block, as in every convolution block |
| Initialization | Truncated normal (DeiT §6) | Linear `trunc_normal_(std=.02)`, biases at 0 (timm `init_weights_vit_timm`, `vision_transformer.py:1347-1358`). `PosCNN` normal with variance 2 / fan-out (`gvt.py:356-359`) | Same, with every layer marked by `keep_initialization`, so that `weight_initialization: "he"` leaves them unchanged |
| Weight decay | | Twins leaves the `PosCNN` weights undecayed (`no_weight_decay`, `gvt.py:366-367`) | The position convolution weight joins `UNDECAYED_PARAMETER_NAMES`. LayerNorms and biases are 1-D, so they are already undecayed |

Deviations from the sources:
- CoAtNet pools inside the first layer of a stage (`Pool(Norm(x))`). Here the map is pooled after the block, as in every convolution block, so that the outputs before pooling keep their meaning.
- The first version has no dropout, layer scale or stochastic depth. ViT, DeiT and CoAtNet use no layer scale, and layer scale changed nothing for ConvNeXt in stage 15. `Backbone.modules.drop_path_rate` is a removed setting, so stochastic depth would need a new key.

### Where Attention Starts

So that every task picks its own trade-off, `Backbone.modules.attention_starting_block` sets `k`. `null` keeps every block convolutional, as today. The table gives the backbone cost in multiply-accumulates, from the layer formulas, with 20 attention layers per block unless noted:

| Backbone | Image | Tokens at the inputs of blocks 4 / 5 / 6 / 7 | k = 4 | k = 5 | k = 6 |
|---|---|---|---|---|---|
| CLS medium (B1x64.2x64.2x64.16x128.20x128.20x128), 4.9 G | 256 | 32x32 / 16x16 / 8x8 / - | x2.21 | x1.14 (x1.06 with 15 layers) | x1.02 |
| CLS large (128 and 256 channels), 19.4 G | 256 | 32x32 / 16x16 / 8x8 / - | x1.74 | x1.10 | x1.02 |
| DET medium (with block 7), 79.3 G | 1024 | 128x128 / 64x64 / 32x32 / 16x16 | x16.29 | x2.22 (x1.16 with 16x16 windows) | x1.09 (x1.05 with 15 layers) |

Rules:
- `k` is at least 4 (`ATTENTION_MINIMUM_STARTING_BLOCK`). Block 4 starts at 1/8 of the image, where the search space of CoAtNet starts attention. Its S1 stage, at 1/4, "always employs MBConv blocks [...] as the spatial size is too large for global attention" (§2.2). Blocks 1 to 3 stay convolutional: the mask heads and the first skips of the segmentation decoder read them. The keypoint stem has 2 blocks, so it never holds attention blocks.
- Block `k` takes at most 4,096 tokens (64x64, `MAXIMUM_GLOBAL_ATTENTION_TOKENS`). 1024-pixel DET and INS can start at block 5 at the earliest, and block 6 is recommended.
- The channels of attention blocks are multiples of 32.
- An attention layer holds 12C² + 13C parameters, against 9C² + 3C for a 3x3 convolution with its batch normalization. At 128 channels, 15 attention layers (2.98 M) match 20 convolution layers (2.96 M).
- In attention blocks, the `[layers, channels]` of `Backbone.convolutions` counts attention layers.

### What Changes And What It Breaks

To find your way in what the attention blocks touch, every consumer of the backbone blocks is listed below with what it reads. The attention block keeps the interface of `ConvolutionBlock` that they call:

| Consumer | What it reads | With attention blocks |
|---|---|---|
| `Backbone.forward` (`backbone.py:146-192`) | `compute_layers`, `apply_pooling`, detection levels, skips | Unchanged. Attention blocks ignore `sequence_grouping`: their LayerNorm normalizes every token on its own, with no batch statistics |
| Semantic segmenter (`semantic_segmenter.py:68-69, 194-203`) | `output_channels` and `add_pooling` of every block | Unchanged |
| Instance segmentation skips (`compute_skip_output_information`, `backbone.py:297-322`) | `apply_pooling`, `output_channels` | Unchanged. The skips sit in blocks 0 to 3 |
| Size of the classification head input (`compute_pooled_features`, `classification_head.py:68`) | Last entry of the receptive field | Needs the attention entries of the next row |
| Receptive field (`backbone.py:324-364`, `diagnosis_modes.compute_receptive_field`) | `kernel_size`, `stride` and `padding` of every layer | A global attention layer over a map of side `s` is entered as kernel `2s - 1` with padding `s - 1`. The output size stays the same, and the receptive field covers the image |
| Summaries (`print_summary`, `get_active_module_names`, `count_residual_additions`) | Module names, shortcut count | "Self-Attention (4 Heads)" and "Position Convolution"; 2 additions per layer |
| Block transfer (`BACKBONE_BLOCK_TENSOR_PATTERN`, `model_transfer.py:68`) | `convolution_blocks.<i>.` tensor names | Attention blocks stay in `convolution_blocks`. Renaming it would break every saved run |
| Architecture comparison (`count_shared_backbone_blocks`, `compare_backbone_architectures`, `model_transfer.py:218-289`) | `[layers, channels]` and `modules` | Must compare the block kind (see the transfer below) |
| Weight initialization (`initialize_weights`, `weight_initialization.py:35-63`) | He initialization of every convolution and linear layer, except `nn.MultiheadAttention` and marked layers | Attention layers marked with `keep_initialization` |
| Weight decay (`split_weight_decay_groups`, `base_trainer.py:157-247`) | `ndim <= 1` and `positional_embedding` left undecayed | Position convolution weight name added |
| Mixed precision (`base_trainer.py:3425`) | bfloat16 autocast | `scaled_dot_product_attention` runs in bfloat16, LayerNorm in float32 |
| ONNX export (`export_formats.py:536-539`, dynamo, opset 18) | | `scaled_dot_product_attention` becomes MatMul, Softmax, MatMul. TensorRT 10 fuses that pattern in FP16 on SM120/SM121 for head sizes of 16 to 256 that are multiples of 8 (32 here) |
| FP16 TorchScript export (`HALF_PRECISION_MODULE_TYPES`, `export_formats.py:31-32`) | `nn.Linear` and `nn.Conv2d` in FP16, normalizations in FP32 | Covered as is. The FP16 overflow scan of `tensorrt_check.py` checks the softmax under FP16 autocast |
| Configuration keys, checks, run name, older files | `KNOWN_KEY_PATHS` (`configuration_keys.py:99-103`), `check_backbone_configuration` (`common_checks.py:382`), `build_backbone_tokens` (`run_name.py:163`), `convert_fixed_settings.py` | New key, new checks, `ATT<k>` token, `null` added to older files |

Unchanged: the heads and losses of every task, the distillation, the self-supervised losses, the distributed training, the speed benchmark and the export size estimates. They read the backbone outputs only.

### Transfer From The ImageNet Pretrainers

If one wishes to start blocks `1` to `k-1` from `pretrained_models/imagenet-classification-medium`, the transfer must load the first source blocks into a backbone of the same depth. That run is SE-RES-BN with blocks B1x64.2x64.2x64.16x128.20x128.20x128, trained at 256 pixels. Today `count_shared_backbone_blocks` (`model_transfer.py:218-243`) only shares blocks between backbones of different depths. `compare_backbone_architectures` also refuses different `modules`.

Planned rule:
- Every block gets a kind, convolution or attention. The kind is compared along with the block key, layers and channels.
- The loaded blocks are the leading blocks that match on all four.
- A partial load is allowed in two cases. Either the depths differ, as today, or every target block after the loaded ones is an attention block, while the source has convolution blocks or none there. Any other difference is refused, as today.
- In the second case, the `modules` comparison ignores `modules.attention_starting_block`. `BACKBONE_MODULE_DEFAULTS` gets `attention_starting_block: None`, so that older source runs count as convolutional.
- The rest follows the deeper-backbone transfer of 2026-11-17. `freeze`, `freeze_normalization_parameters` and `learning_rate_multiplier` act on the loaded blocks only. The attention blocks start random and learn at the run learning rate. The checkpoint stores the loaded count (`pretrained_backbone_blocks`) for resumes.

A hybrid source loads fully into the same hybrid. Since 2026-12-22 a convolutional target takes the convolution blocks of a hybrid source, its next blocks starting random: the self-supervised runs are always hybrid.

### Training Recipe

Before benchmarking, note that every published from-scratch transformer recipe differs from the one of stage 15 (Adam, constant 2e-4, no weight decay, about one epoch):

| Setting | DeiT (`deit/main.py`, commit 7e160fe4) | Here, for attention blocks | Supported today |
|---|---|---|---|
| Optimizer | AdamW (`:56`) | `optimizer: "adamw"` | Yes (`base_trainer.py:990-1001`) |
| Learning rate | 5e-4 × batch / 512 (`:71`, `:350`) | Peak 2e-4, the stage 1 best at batch 128 (the DeiT rule gives 1.25e-4) | Yes |
| Warm-up | 5 of 300 epochs (`:86`) | `warmup_iterations: 200`, 5 % of 4,000 | Yes (`learning_rate_schedule.py`) |
| Schedule | Cosine down to 1e-5 (`:69`, `:81`) | `learning_rate_schedule: "cosine"`, `decay_iterations: 3800`, `minimum_learning_rate_ratio: 0.01` | Yes |
| Weight decay | 0.05 (`:66`) | 0.05 | Yes, with the undecayed groups split |
| Stochastic depth | 0.1 (`:46`). Without it, DeiT-B "did not train well" (Table 8) | None at first | No: removed with ConvNeXt |
| Mixup and CutMix | 0.8 and 1.0 (`:128-130`). Without both, 75.8 % against 81.8 % (Table 8) | None at first | No |
| Random erasing | 0.25 (`:118`) | `random_erasing` type | Yes |
| Gradient clipping | None (`:62`) | None | Removed setting |

AugReg ([2106.10270](https://arxiv.org/abs/2106.10270), §7) warns "not to apply AugReg to a model that is too small, or when pre-training for too short". The first stage therefore runs without stochastic depth, Mixup or CutMix.

### Attention Files And Changes

To keep the change in the places that build and check the backbone, edit these files:

1. **`vision_training/models/components/attention_block.py` (new)**: `PositionConvolution` (PEG), `AttentionLayer` (pre-norm attention and MLP) and `AttentionBlock`. The block offers `forward`, `compute_layers(input_tensor, sequence_grouping)`, `apply_pooling`, `output_channels`, `add_pooling`, `count_residual_additions`, `get_active_module_names` and `get_receptive_field_layers`.
2. **`vision_training/models/backbones/backbone.py`**: read `modules["attention_starting_block"]`, add the constants `ATTENTION_MINIMUM_STARTING_BLOCK`, `ATTENTION_HEAD_CHANNELS` and `MAXIMUM_GLOBAL_ATTENTION_TOKENS`, build `AttentionBlock`s from block `k`, show them in `print_summary`, and handle the global attention entries in `compute_receptive_field_information`.
3. **`vision_training/trainers/base_trainer.py`**: add the position convolution weight to `UNDECAYED_PARAMETER_NAMES`.
4. **`vision_training/models/model_transfer.py`**: add block kinds and the attention case to `count_shared_backbone_blocks` and `compare_backbone_architectures`, and `attention_starting_block: None` to `BACKBONE_MODULE_DEFAULTS`.
5. **`vision_training/configuration_processing/`**: `common_checks.py` checks the range, the multiples of 32 and the token limit. `configuration_keys.py` lists `modules.attention_starting_block`. `run_name.py` adds `ATT<k>` after `INC3`.
6. **`scripts/configuration_processing/convert_fixed_settings.py`**: write `attention_starting_block: null` into older files, with the backup suffix `_before_attention_blocks`.
7. **Configuration files**: the 29 tracked configurations, the workflow and tutorial run files, and the run snapshots with their manifests get `attention_starting_block: null` with a comment of at most 2 lines.
8. **Tests**: `tests/models/components/test_attention_block.py` (new), `test_configuration_checker.py`, `test_run_name.py`, `test_model_transfer.py`, `test_export_specifications.py`, `test_convert_fixed_settings.py`, `tests/fixtures/configuration_fixtures.py` and `tests/testing_utilities.py`.
9. **Documentation**: `configuration_reference.md` (the key and its rules), `training_reference.md` (the recipe), and later stage 16 of `experiment_plan.md` and the status of this section. The storyboard `01_foundations/04_backbone_and_modules.yaml` changes only when the user asks, since it needs a rebuild.

### Attention Verification

After the implementation, check each point below on a small input before any benchmark:

- **Layer parity**: an `AttentionLayer` matches a reference layer written in the test from `models_vit.py:138-156`, with an explicit softmax instead of `scaled_dot_product_attention` and the same weights. `timm` is not a dependency.
- **Shapes for every task**: with `k` set, CLS, SEG, DET, INS, sequence, SSL and frame selection models give the same output shapes. The keypoint detector is refused by the range check.
- **Receptive field**: a global attention layer gives a receptive field that covers the image, and the flattened head size is unchanged.
- **Transfer**: the first blocks load into a hybrid, the refused cases are refused, and a resume reads `pretrained_backbone_blocks`.
- **Export**: ONNX and TorchScript (FP32 and FP16) parity for CLS, SEG and DET with attention blocks, then the TensorRT check on CLS once the GPU is free. A looser FP16 parity, like the one of the M2M model, would be reported, not hidden.
- **Attention kernel on the GB10**: log which `scaled_dot_product_attention` backend runs at 64x64 tokens, and the memory of one DET step at 1024 pixels with `k = 5` and `k = 6`.
- **Smoke training**: a tiny hybrid on synthetic shapes lowers its loss within 200 iterations.
- **Full suite**: compared with the baseline taken before the change.

### Implementation Notes

In case you compare the code with the plan above, it differs on these points:
- `ATTENTION_HEAD_CHANNELS` sits in `attention_block.py`, with the other attention constants. `backbone.py` holds `ATTENTION_MINIMUM_STARTING_BLOCK` and `MAXIMUM_GLOBAL_ATTENTION_TOKENS`.
- `count_residual_additions` counts 2 additions per layer plus 1 for the position convolution, which adds its output to the tokens.
- `UNDECAYED_PARAMETER_NAMES` now matches any part of a parameter name, since the weight is `position_convolution.convolution.weight`.
- A hybrid source gives its convolution blocks to a convolutional backbone: a shorter one, such as a keypoint stem, and since 2026-12-22 one of the same depth or deeper, whose next blocks start random. A hybrid backbone starting attention at another block still refuses it.

The checks of [Attention Verification](#attention-verification) gave:
- Layer parity, shapes, receptive field, transfer and refusals: covered by `tests/models/components/test_attention_block.py` and the new cases of the checker, run name, transfer and conversion tests.
- Export: TorchScript and ONNX Runtime match the eager model for CLS, SEG, M2M, SEL, SSL, DET and INS with attention blocks (`test_export_specifications.py`). The FP16 conversion keeps the layer normalizations in FP32 and matches FP32 within 3e-2 on the GPU.
- TensorRT: a tiny hybrid classifier exported with `--tensorrt_precision FP16` passed the overflow scan and the Triton engine check.
- Attention kernel: on the GB10 (PyTorch 2.14), flash attention runs in bfloat16 and the memory-efficient kernel in FP32, on 4 heads of 32 channels and 1,024 tokens.
- Smoke training: on 2,000 synthetic images at 128 pixels, a tiny hybrid from block 4 went from 3.70 to 3.52 training loss in 400 iterations, and the convolutional twin from 3.64 to 3.45. Both stay near chance (ln 35 = 3.56) at that size, so this only shows that the blocks train.
- Transfer: the hybrid loaded 3 of the 5 blocks of a convolutional run and stored `pretrained_backbone_blocks: 3`.
- Not measured: the memory of one DET step at 1024 pixels with `k = 5` and `k = 6`, left for when the GPU is free.

### Benchmark Protocol

In order to separate the effect of the recipe from that of the blocks, the first stage reuses the stage 15 setup: 35-class synthetic shapes, batch 128, 4,000 iterations, test at every 500, two launches A and B per setting, and the mean of the 8 test accuracies of the trained and averaged weights. The 15-layer attention blocks match the parameters of the 20-layer convolution blocks.

| Setting | Blocks 1 to 4 | Blocks 5 and 6 | Start | Recipe | Launches |
|---|---|---|---|---|---|
| R0 | RES-BN convolutions | Convolutions, 20 and 20 layers | Scratch | Stage 15 (Adam, constant 2e-4) | 0: stage 15 best_a and best_b (86.45 %, 90.29 % EMA at 4,000) |
| H5-Adam | RES-BN convolutions | Attention, 15 and 15 layers | Scratch | Stage 15 | 2 |
| R1 | RES-BN convolutions | Convolutions, 20 and 20 layers | Scratch | AdamW recipe above | 2 |
| H5 | RES-BN convolutions | Attention, 15 and 15 layers | Scratch | AdamW recipe | 2 |
| P0 | SE-RES-BN convolutions | Convolutions, 20 and 20 layers | All 6 blocks from `imagenet-classification-medium` | AdamW recipe | 2 |
| P5 | SE-RES-BN convolutions | Attention, 15 and 15 layers | Blocks 1 to 4 from `imagenet-classification-medium` | AdamW recipe | 2 |

The pairs read: H5-Adam against R0 (the direct swap that ConvNeXt failed), H5 against R1 (from scratch with the AdamW recipe), and P5 against P0 (with ImageNet blocks). The head starts random in every launch. A stage 15 run took about 2 hours next to another training, so the 10 launches take about 20 hours, or about 10 hours in two lanes if memory allows.

Next stages, each only if the previous one gains:
- DET at 1024 pixels with `k = 6` on the DET medium layout (blocks 6 and 7 as attention), blocks 1 to 5 from `imagenet-classification-medium`, against the current DET medium configuration.
- An ImageNet-merged pretraining of the best hybrid, published as a new pretrained model.

Nothing is launched until the user says so.

### Left Out For Now

So that the first version stays small, these options are left for later:
- **Window attention for `k = 5` at 1024 pixels** (x1.16 instead of x2.22). ViTDet keeps a few global blocks: window attention alone gives 52.9 box AP, and 54.6 with 4 global blocks (Table 2a).
- **Stochastic depth, Mixup and CutMix**: they come after the first stage, because of the AugReg warning above.
- **BatchNorm in the attention blocks**: at 100 epochs, LeViT-128S drops from 71.9 % to 66.6 % with LayerNorm instead of BatchNorm (Table 5). It is a candidate if the LayerNorm blocks learn slowly.
- **2D RoPE** (RoPE-ViT [2403.13298](https://arxiv.org/abs/2403.13298), DINOv3): it needs `RotaryEmbedding` (ONNX opset 23, TensorRT 10.15) or a decomposed graph. The position convolution exports as a plain convolution. It also handles new input sizes: trained at 224 pixels, CPVT-Ti keeps 70.3 % at 512 pixels, against 65.9 % for DeiT-Ti (CPVT Table 2).
- **Plain ViT and external weights** (DINOv2, DINOv3): left out by the user's choice.

---

## 6. DINO Self-Supervised Method

Suppose you want the self-supervised task to train the hybrid backbone with DINOv2, and then to switch on what DINOv3 adds, so that both can be compared on the same run.

**Status (2026-12-22): DINOv2 is the method of the self-supervised task, and the Gram anchoring of DINOv3 is turned on with `ProjectionHead.dino.gram_anchoring.activated`.** On 2026-12-21 the user chose the order below: the DINOv2 method first, then one key for the Gram anchoring of DINOv3. The method was first a third `ProjectionHead.method`. On 2026-12-22 the user had SimCLR and Barlow Twins removed, too prone to collapse, with the `method` key. The key came back on 2026-12-24 with LeJEPA ([Section 7](#7-jepa-self-supervised-methods)): it is `"dino"` or `"lejepa"`. Everything DINOv3 changes besides its loss is listed in [Left Out Of The DINO Method](#left-out-of-the-dino-method), so that it is not forgotten.

### What DINOv3 Adds To DINOv2

In case you wonder whether DINOv3 is DINOv2 plus one loss: for the training objective it is. The official code of both versions was read for this section, and sections 3 to 5 of the DINOv3 paper ([2508.10104](https://arxiv.org/abs/2508.10104)); its appendix was not read. File paths are those of the `dinov2` and `dinov3` repositories of `facebookresearch`.

| Part | DINOv2 | DINOv3 | Here |
|---|---|---|---|
| Image loss | DINO loss on the class token: the student sees 2 global and 8 local crops, the teacher the global crops (`dinov2/train/ssl_meta_arch.py:278-309`) | Same (`dinov3/train/ssl_meta_arch.py:610-633`) | Same, on the pooled final map instead of a class token |
| Patch loss | iBOT on the masked patch tokens of the global crops, with its own head (`ssl_meta_arch.py:322-340`, `configs/train/vitl14.yaml:5`) | Same (`ssl_meta_arch.py:640-649`) | Same, the mask token entering at the first attention block |
| KoLeo | Weight 0.1, on the class tokens of each global crop before the head (`ssl_meta_arch.py:313-317`) | Same (`ssl_meta_arch.py:635-638`) | Same, on the pooled tokens |
| Teacher targets | Sinkhorn-Knopp in the ViT-L and ViT-g recipes (`configs/train/vitl14.yaml:10`) | Sinkhorn-Knopp only (`ssl_meta_arch.py:456-465`) | Sinkhorn-Knopp, 3 iterations |
| Temperatures | Student 0.1, teacher 0.04 to 0.07 over a warm-up (`configs/ssl_default_config.yaml:90-94`) | Same | Same, the warm-up length is a key |
| Teacher | EMA of the student, momentum 0.992 to 1 on a cosine (`ssl_default_config.yaml:90-91`) | Constant 0.994, then 0.999 during Gram anchoring (`dinov3_vit7b16_pretrain.yaml:168-172`, `dinov3_vit7b16_gram_anchor.yaml:199-203`) | The averaged model of `Optimization.exponential_moving_average`: its `decay`, lower during the first updates (`compute_update_decay`) |
| Crops | Global 224 pixels on 32 % to 100 % of the area, local 96 pixels on 5 % to 32 % (`ssl_default_config.yaml:112-121`) | Global 256, local 112 for ViT-7B | Global at `Data.image_settings.size`, local at `local_view_size`, same area ranges |
| Masks | Half of the global crops, 10 % to 50 % of their tokens, in blocks (`data/collate.py:22-34`, `data/masking.py`) | Same | Same |
| Heads | MLP 2048-2048-256 with GELU, L2 normalization, 65,536 prototypes by default, 131,072 for ViT-L (`layers/dino_head.py`) | 8192-8192-512 and 262,144 prototypes (DINO), 4096-4096-384 and 98,304 (iBOT) for ViT-7B | `fully_connected` with ReLU, `fully_connected_normalization` "layer" or "none", and `number_prototypes` |
| Prototype weights | Weight-normalized layer, every prototype of norm 1 at the start: `weight_norm(nn.Linear(...))`, `weight_g.data.fill_(1)` (`dinov2/layers/dino_head.py:27-28`) | Plain linear layer started from a truncated normal law of standard deviation 0.02 (`dinov3/layers/dino_head.py:32-39`, `head_norm_last_layer: false` in `ssl_default_config.yaml:15`) | Weight-normalized as DINOv2: rows divided by their norm, times a learned scale starting at 1 |
| Gradient clipping | Norm 3.0 on the backbone and on each head (`ssl_default_config.yaml:105`, `train/train.py:259-262`) | 3.0, 30.0 for ViT-7B (`train/train.py:488-493`) | 3.0 on the backbone and on each head |
| Prototype layer | Learning rate 0 during the first epoch (`ssl_default_config.yaml:106`, `train/train.py:99-100`) | Same, 5 epochs for ViT-7B | Restored after every step of the first `prototype_freeze_iterations` |
| Gram anchoring | None | New loss, off in the pretraining recipe (`dinov3_vit7b16_pretrain.yaml:38-40`), on in the refinement recipe | `gram_anchoring` key |

The total loss of DINOv3 before its refinement is "L_Pre = L_DINO + L_iBOT + 0.1 L_DKoleo" (paper, Eq. 1), the loss of DINOv2.

### How DINO Maps To The Hybrid Backbone

Should you need the choices made where the hybrid backbone differs from a ViT, they are these:
- **Image token**: the backbone has no class token. The global pooling of the final map gives the image token, as DINOv3 does for its ConvNeXt models: `x_pool = x.mean([-2, -1])` (`dinov3/models/convnext.py:230-239`).
- **Patch tokens**: the positions of the final map, after the output normalization of the last attention block.
- **Mask token**: a learned vector of the DINO model replaces the masked tokens at the entrance of the first attention block. A mask drawn on the final map is enlarged to that block when later blocks pool. The convolution blocks before it still see the whole image, so the masked tokens leak into their neighbours more than in a ViT.
- **Teacher**: the averaged model of `Optimization.exponential_moving_average` is the teacher, so the method needs it on. It is the model scored as `Test_EMA` and preferred by `Backbone.pretrained`.
- **Batch normalization**: the convolution blocks keep it. The teacher runs in evaluation mode on its own running statistics, averaged like its weights. The official code has no batch normalization and refuses it (`dinov2/train/ssl_meta_arch.py:392-393`).
- **Views**: the local views are drawn by the same augmentation chain as the global ones, at `local_view_size`, without the types of the second view only.

### Gram Anchoring Key

In case you turn `gram_anchoring` on, this is what it does. The paper observes that on long runs "segmentation performance declines in both cases after approximately 200k iterations" while the image-level scores keep rising (§4.1). The Gram loss keeps the similarities between the patches of an image close to those of an earlier teacher:

`L_Gram = || X_S X_S^T - X_G X_G^T ||_F^2` (paper, Eq. 2)

`X_S` and `X_G` are the L2-normalized patch tokens of the student and of the Gram teacher on a global crop. The official loss is the mean squared difference of the two matrices, per image (`dinov3/loss/gram_loss.py:54-84`, `img_level: true`).

| Setting | Official ViT-7B recipe (`dinov3_vit7b16_gram_anchor.yaml`) | Key here |
|---|---|---|
| Start | Iteration 1,000,000, the weight rising from 0 on a cosine over 1,000 iterations (`:64-69`) | `start_iteration`, the same 1,000 iteration ramp (`GRAM_WEIGHT_RAMP_ITERATIONS`) |
| Weight | 2.0 (`:67`) | `weight` |
| First Gram teacher | An earlier checkpoint of the teacher (`ckpt`, `:51`) | `teacher_iteration`, null for the teacher at the start |
| Refresh | From the EMA teacher every 10,000 iterations, 3 times (`:53-55`) | `update_interval`, `maximum_updates` |
| Gram teacher input | Global crops at 512 pixels for 256 pixel student crops, its features resized by bicubic interpolation (`:165`, `ssl_meta_arch.py:493-510`) | `teacher_resolution_factor`, 1 (default) or 2; with 2 the global views are enlarged by interpolation, the images being loaded at the input size |
| Local DINO loss | Weight 1 to 0.5 over the same ramp (`:25-31`) | `local_loss_weight` |
| Negative similarities | Kept (`remove_neg: false`, `:59`) | Kept |
| Tokens compared | All the patch tokens of the masked student views (`tokens_used: all`, `:61`) | Same |
| Before the start | No Gram loss; a separate mode compares with the EMA teacher (`gram.ema_teacher`, `ssl_meta_arch.py:204`) | The Gram loss is measured against the teacher of the step, with a weight of 0 and without gradient |
| Run name | A new configuration file resuming the pretrained checkpoint | No token: the same run resumes with `activated: True` |
| Teacher momentum | 0.999 instead of 0.994 during the phase (`:199-203`) | Not changed by the key: raise `Optimization.exponential_moving_average.decay` when the phase starts, the run name not holding it |

The tracked configurations keep `activated: False`, with the official values for the other keys (`start_iteration: 100000` is a placeholder to set to the last checkpoint of the run). The Gram teacher is saved in every checkpoint written after the start (`gram_teacher_state`) and left out of the published models.

Paper ablation on ViT-7B (Fig. 9b): ADE20k goes from 50.3 to 53.6 mIoU with the Gram loss, and to 55.7 with the 2x teacher. ImageNet linear accuracy goes from 88.2 % to 88.0 %. The gain is on the dense features only.

### Comparing DINOv2 And DINOv3

Before reading a difference between the two, keep these points in mind:
- **Model size**: the paper says the degradation "appears in longer training runs with models above ViT-Large size (300M parameters)" (§1). Its distilled ViT-S, ViT-B and ViT-L skip the loss: "We do not observe patch-level consistency issues and therefore do not apply the Gram anchoring technique" (§5.2). The ViT-L recipe of the DINOv3 repository has no `gram` block (`configs/train/vitl_im1k_lin834.yaml`). The backbones of this repository are far smaller, so the key may change little.
- **Protocol**: Gram anchoring is a late phase of one run. Train one DINO run to iteration N and copy its run folder to `<run folder>_<suffix>`. Then continue both for the same number of iterations with `start_iteration: N`: the run with `weight: 2.0`, the copy with `run_name_suffix: "<suffix>"`, `weight: 0.0` and `local_loss_weight: 1.0` (the Gram loss is measured, not trained, and the local views keep their weight).
- **Metric**: the k-NN accuracy is an image-level score and should not move. Compare the tracked `Gram Loss`, the patch similarity images of the evaluation, and a segmentation or detection training started from each backbone.

### DINO Files And Changes

To keep the change in the places that build the self-supervised task, edit these files:

1. **`vision_training/losses/self_supervised_losses.py`**: Sinkhorn-Knopp targets, the DINO cross-entropy, the iBOT loss, the KoLeo regularizer and the Gram loss.
2. **`vision_training/data/token_masks.py` (new)**: the block masks of iBOT.
3. **`vision_training/data/augmentations.py`**: local views at their own size and area range, the global area range of the multi-crop, and the second-view-only types kept off the local views.
4. **`vision_training/models/components/attention_block.py`, `vision_training/models/backbones/backbone.py`**: optional token mask and mask token at the first attention block.
5. **`vision_training/models/self_supervised/prototype_head.py` (new), `self_supervised_model.py`**: the DINO and iBOT heads with their weight-normalized prototypes, the mask token, the teacher targets and the DINO forward pass.
6. **`vision_training/trainers/dino_schedules.py` (new)**: the teacher temperature warm-up, the loss weight ramp of the Gram anchoring and the refresh count of the Gram teacher, each a function of the iteration.
7. **`vision_training/trainers/self_supervised_trainer.py`, `vision_training/trainers/base_trainer.py`**: multi-crop views, teacher targets from the averaged model, loss weights by iteration, gradient clipping, prototype freeze, the Gram teacher with its checkpoint state, the tracked losses and the patch similarity images; the base trainer gets the hooks they need (the optimizer step, the extra state of a checkpoint), `checkpointing.py` the `gram_teacher_state` key, `pretrained_models.py` its removal from the published models and `utilities/visualization.py` the drawing of the patch similarities.
8. **`vision_training/configuration_processing/`**: the `ProjectionHead.dino` keys, `gram_anchoring` included, their checks (averaged model on, attention blocks, view sizes, head normalization) and the `DINO-K<prototypes>` run name tokens.
9. **`scripts/configuration_processing/convert_fixed_settings.py`**: remove `method`, `simclr` and `barlow_twins` from the self-supervised files trained with DINO and write their `gram_anchoring` block when it is missing (backups `_before_contrastive_removal`). A file trained with SimCLR or Barlow Twins is reported and left as it is.
10. **Configuration files, tests and documentation**: the two tracked self-supervised configurations (`configuration_synthetic_shapes.yaml`, `configuration_example.yaml`), the tests mirroring each file above, `configuration_reference.md`, `tasks_reference.md`, `metrics_reference.md` and the self-supervised workflow.

### DINO Verification

To know what was checked on a small input, this list gives each point with its result on 2026-12-22. Every run was on the CPU, the GPU being left to the trainings.

- **Losses**: each loss matches a loop written in the test from the official formulas. Done (`tests/losses/test_dino_losses.py`).
- **Masks**: half of the global views are masked, within the ratio range. Done (`tests/data/test_token_masks.py`).
- **Mask token**: the backbone output changes only when tokens are masked. Done (`tests/models/components/test_attention_block.py`).
- **Training**: a tiny hybrid trains, saves, evaluates and resumes with the method. Done: `test_self_supervised_training_saves_evaluates_and_resumes`, and a run through `main()` on 2,000 synthetic shapes of 64 pixels (batch 16, 256 prototypes), interrupted at iteration 186 and resumed from its checkpoint of iteration 185, the total loss continuing (7.948 then 8.044).
- **Schedules**: loss weights, teacher temperature, clipping at 3.0 and prototype freeze. Done (`test_training_step_follows_its_schedules`).
- **Learning**: the losses fall on synthetic shapes. Partly, on a float32 run of 2,000 shapes of 64 pixels (batch 32, 256 prototypes, 2 local views of 32 pixels, learning rate 0.0002), stopped at iteration 1,150:
  - The total loss goes from 9.65 to 7.5, iBOT from 3.12 to 2.0, KoLeo from 1.28 to about 0.2, and the image token standard deviation from 0.60 to 0.89.
  - Both DINO losses fall to 5.40 around iteration 250, then go back to 5.48 around iteration 950, the teacher temperature having reached 0.07 at iteration 500, just under ln(256) = 5.545.
  - A second run, with a learning rate of 0.0005 and a teacher temperature warm-up of 3,000 iterations (0.05 at iteration 1,000), keeps falling: both DINO losses at 5.17 and iBOT at 1.56 around iteration 950.
  - At iteration 1,000 the teacher gives the two views of an image closer image tokens than the views of two images (cosine similarity 0.32 against 0.10), and the same strongest prototype for 8.3 % of the images against 0.5 %. At iteration 1,150 a view finds its other view among the 32 of a batch 17.7 % of the time, against 13.5 % for the untrained model: a small gain.
  - The k-NN accuracy does not rise above the untrained model, 5.4 % on the 35 classes: 5.0 % and 4.2 % at iterations 500 and 1,000, 4.6 % and 5.4 % for the teacher; 3.8 % and 4.2 % for the second run.
  - This data set is too small to tell: a SimCLR run of the same backbone, batch and images, made before SimCLR was removed, gave 4.4 %, 5.2 % and 4.2 % at iterations 500, 1,000 and 1,500. A k-NN accuracy that rises needed a run of a real size on the GPU: the first one, on ImageNet-100, reaches 17.12 % against 6.64 % for the untrained model ([results](architecture_benchmarking/self_supervised_experiment_plan.md#results)).
- **Gram anchoring**: the Gram teacher starts, refreshes, is saved and is restored by a resume; `weight: 0.0` leaves the gradients unchanged. Done: four tests of `tests/trainers/test_self_supervised_trainer.py` (start, refresh, checkpoint and resume; a resume without Gram teacher; the enlarged views; a skipped iteration), each behaviour removed in turn to see its test fail. The 64 pixel run above, stopped at iteration 1,150, was continued three ways with `start_iteration: 1150`, `update_interval: 20` and `maximum_updates: 2`:
  - `weight: 2.0`, stopped at 1,180 and resumed to 1,210: the Gram teacher is built at 1,151, refreshed at 1,170 and, after the resume, at 1,190; `Gram Loss` stays between 0.015 and 0.017.
  - `weight: 0.0` and `local_loss_weight: 1.0` in a copy of the run folder (`run_name_suffix: "control"`): same refreshes, `Gram Loss` between 0.016 and 0.017.
  - `teacher_resolution_factor: 2` in a second copy, to 1,170: `Gram Loss` 0.12, the Gram teacher of enlarged views agreeing less with the student.
  - Not shown: an effect of the loss on the final map. Over 60 iterations the Gram weight only reaches 0.018 of its 2.0, and the backbones here are far below the size where the paper sees the problem.
- **Export**: the encoder of a DINO checkpoint holding a Gram teacher is loaded as the export loads it, with its trained and its averaged weights, traced and written as ONNX. Partly: done on the CPU, the traced encoder equal to the eager one and the ONNX one within 1.5e-7. `export_model.py` builds its model on the GPU and was not run.
- **Full suite**: run on every pushed commit, in a clean checkout. Done: 1,902 passed and 52 skipped with the building blocks, 1,924 and 52 with the method, 1,931 and 52 with the Gram anchoring, without failure.

### Left Out Of The DINO Method

So that nothing DINOv3 changed is forgotten, these parts are not implemented. The first eight are the list the user asked to keep on 2026-12-21.

| Left out | What it is in DINOv3 | Why it is out |
|---|---|---|
| Register tokens | 4 extra learned tokens (`n_storage_tokens: 4`) that absorb global information | The hybrid backbone has no extra tokens; they would change the backbone of every task |
| RoPE | Rotary position embeddings with box jitter (`pos_embed_type: rope`) | Positions come from the position convolution of the attention blocks; see also section 5 |
| Class token | A learned token read as the image representation | The pooled final map is the image token, which leaves the backbone as it is. Two class tokens are to test later (user's request of 2026-12-29): [To Test Later](architecture_benchmarking/self_supervised_experiment_plan.md#to-test-later) |
| Stochastic depth | Drop path 0.3 to 0.4 in the ViT blocks | `drop_path_rate` is a removed setting; the backbones are small |
| High-resolution adaptation | 10,000 more iterations on crops of 512 to 768 pixels (paper §5.1) | A separate phase after Gram anchoring |
| Distillation from a larger teacher | ViT-S to ViT-H+ and ConvNeXt students trained on the frozen ViT-7B (paper §5.2) | Needs a large trained teacher |
| Text alignment | A text encoder aligned to the frozen backbone (paper §5.3) | Out of the scope of the self-supervised task |
| Meta's weights | The published DINOv2 and DINOv3 checkpoints | Weights trained in this repository only (user's choice of 2026-12-19) |
| Teacher momentum schedule | Cosine from 0.992 to 1 in DINOv2 | The averaged model keeps one decay, as DINOv3 keeps one momentum |
| Weight decay schedule, layer-wise learning rate decay, patch embedding multiplier | 0.04 to 0.4, decay 0.9 per layer, 0.2 on the patch embedding in DINOv2 | The optimizer settings of the repository are used as they are |
| Separate normalization of the local class token | `untie_global_and_local_cls_norm` for ViT-7B | No class token |
| Different DINO and iBOT head sizes | Two prototype counts and bottlenecks for ViT-7B | One `number_prototypes` and one `fully_connected` for both heads |
| Gram teacher crops without distortions, native 2x crops | `gram_teacher_no_distortions`, crops cut at 512 pixels | The Gram teacher reads the global views of the student, enlarged by interpolation for the factor 2 |
| Sinkhorn-Knopp and KoLeo across GPUs | Reductions over every process | Each process normalizes its own batch in a distributed training |
| Asymmetric view augmentations | Blur always on the first global crop, solarization on the second only | The views use the configured `Data.data_augmentation` types |
| GELU in the heads | The hidden layers of the DINO and iBOT heads use a GELU | The fully connected layers of the repository use a ReLU |
| Batch normalization in the heads | None in DINOv2 and DINOv3 | Refused for this method: the heads see token batches of any size, some empty |
| Local views cut from the full-resolution image | A local crop keeps the pixels of the original image | The loader gives the image at `Data.image_settings.size`: a small crop is enlarged to `local_view_size` |
| Prototype layer without weight normalization | DINOv3 drops the weight normalization of DINOv2: scores near 0 and teacher targets near uniform at the start | Tried on 2026-12-21 on the tiny verification run: the DINO losses stayed at ln(256) for 300 iterations and the k-NN accuracy at chance, where the layer of DINOv2 learns (see [DINO Verification](#dino-verification)) |
| Teacher momentum from the first step | 0.992 or 0.994 from iteration 0 | The decay of the averaged model is lower during its first updates, as for every task |

---

## 7. JEPA Self-Supervised Methods

Suppose you want a second self-supervised method next to DINO, and to know which of the two gives the better backbone on the same images.

**Status (2026-12-27): LeJEPA implemented, first comparison with DINO on ImageNet-100 finished.** With one launch of each method, the linear probe gives 43.18 % for LeJEPA and 30.28 % for DINO ([results](architecture_benchmarking/self_supervised_experiment_plan.md#results)); the second launches are still to run. On 2026-12-23 the user asked for a plan of the JEPA methods, and on 2026-12-24 for LeJEPA to be implemented and compared with DINO on ImageNet-100. `ProjectionHead.method: "lejepa"` trains it; the checks made on the CPU are in [JEPA Verification](#jepa-verification). JEM, chosen on 2026-12-28 as the method to try after LeJEPA in place of I-JEPA, is not started. The official code and the passages of the papers quoted below were read for this section, not the whole papers. File paths are those of `rbalestr-lab/lejepa` (commit c293d29) and `kaland313/CNN-JEPA` (b7b246c). No official code of JEM was found on 2026-12-28.

### Which JEPA First

In case you wonder what a JEPA is: a model that predicts the representation of one part or view of an image from another one, never its pixels. The methods differ by what they predict and by what keeps them from collapsing, that is from giving every image the same vector.

| Method | What is predicted | What prevents the collapse | Fit with the backbones here |
|---|---|---|---|
| I-JEPA ([2301.08243](https://arxiv.org/abs/2301.08243)) | The patch tokens of 4 hidden blocks, from the visible patches of the same view | An EMA teacher and a predictor, nothing in the loss | Poor: the convolution blocks see the hidden patches |
| CNN-JEPA ([2408.07514](https://arxiv.org/abs/2408.07514)) | The same, for a ResNet | The same | Possible: every convolution is masked again after it runs |
| **LeJEPA** ([2511.08544](https://arxiv.org/abs/2511.08544)) | The mean of the global views of an image, from each of its views | **A term of the loss, SIGReg** | Good: any backbone, convolutions only included |
| JEM ([2610.10013](https://arxiv.org/abs/2610.10013)) | The categories the teacher gives to each patch, from the patch at the same place in another view | An EMA teacher and two terms of the loss | Not tested: published for transformers of 303 million parameters and more |
| V-JEPA 2 ([2506.09985](https://arxiv.org/abs/2506.09985)) | Hidden parts of a video | An EMA teacher and a predictor | Later: it needs video training |

**Recommendation: LeJEPA first, then JEM for the patches.** On 2026-12-28 the user chose JEM as the next method to try after LeJEPA, in place of I-JEPA ([JEM As A Second Step](#jem-as-a-second-step)). Its authors do not call it a JEPA, but it also predicts representations and never pixels. The reasons for LeJEPA first, and against I-JEPA, are these:
- **Collapse**: SimCLR and Barlow Twins were removed because they collapsed too easily. I-JEPA carries the same risk: when only the last layer of the teacher is predicted, training beyond 200 epochs "makes kNN performance fall and the effective rank collapse" (Bootleg, [2603.15553](https://arxiv.org/abs/2603.15553), §6.5). LeJEPA penalizes the collapse directly.
- **Small backbones**: on ViT-S/16 trained on ImageNet-1k, the linear probe gives 52.4 % for I-JEPA, 76.1 % for DINO and 77.0 % for iBOT (Bootleg, Table 1, I-JEPA retrained by its authors). LeJEPA publishes results for backbones of 8 to 27 million parameters (Table 5).
- **Convolutions**: LeJEPA hides no token, so it needs no attention block. The published small, medium and large backbones can be pre-trained as they are, which DINO cannot do here.
- **Size of the change**: one loss and one head. No teacher, no prototypes, no temperature, no predictor.

Keep one doubt in mind: the good results of LeJEPA come from its own authors. No comparison with DINO on a hybrid backbone was found, hence the protocol below.

### How LeJEPA Works

To follow the loss, take `N` images, `V` views of each (2 global and 8 local) and `z`, the vector of `K` values the head gives to a view.

1. **Prediction loss**: the centre of an image is the mean `z` of its global views. The loss is the mean squared distance of its `V` vectors to that centre. The gradient also goes through the centre.
2. **SIGReg**: the `N` vectors of a view must look drawn from a Gaussian law of mean 0 and variance 1 in every direction. They are projected on random directions, and each projection is compared with that law (Epps-Pulley test).
3. **Total loss**: `(1 - w) x prediction loss + w x SIGReg`, with `w` the only weight to set, 0.05 in the paper.

Giving every image the same vector makes the prediction loss 0 but SIGReg large. A CPU check of the formula on 2026-12-23 (1,024 directions, `K` = 128) gives:

| Vectors | `N` = 64 | `N` = 256 | `N` = 1,024 |
|---|---|---|---|
| Gaussian, the target | 1.1 | 1.1 | 1.1 |
| Spread over 8 of the 128 dimensions | 20.1 | 81.3 | 329.2 |
| The same vector for every image | 25.7 | 102.9 | 411.7 |

SIGReg grows with the batch size once the vectors leave the target, so `w` and the batch size go together: compare runs at the same batch size.

### How LeJEPA Maps To The Repository

Should you need the choices taken in the code, they are these:

| Part | Paper and official code | Here |
|---|---|---|
| Views | 2 global on 30 % to 100 % of the area, 6 or 8 local on 5 % to 30 % (`README.md:55-58`, paper §6.1) | The views of DINO, unchanged: 2 global on 32 % to 100 %, 8 local on 5 % to 32 % (`draw_views`) |
| Views of a convolution backbone | Every view at the global size and used in the centre (Algorithm 2) | Local views at `local_view_size`, as for DINO; to revisit if a convolution backbone learns badly |
| Image vector | Class token, or mean of the patch tokens | The pooled final map (`represent`), as for DINO |
| Head | 3 layers with batch normalization: `MLP(512, [2048, 2048, proj_dim])` (`MINIMAL.md:88`) | `fully_connected: [2048, 2048, 128]` with "batch", no L2 normalization and no prototypes |
| Test of SIGReg | 17 points on [0, 3] in the code (`univariate/epps_pulley.py:62-78`), that is [-3, 3] by symmetry; the paper recommends [-5, 5] | [0, 3]: Table 1a gives both within 0.6 points |
| Directions | 1,024, drawn again at every step from the step number (`multivariate/slicing.py:131-143`) | Same, seeded by the iteration so that a resumed run draws the same ones |
| Precision | bfloat16 training | The model under autocast, SIGReg in float32 |
| Several GPUs | The means of the test are averaged over the processes (`epps_pulley.py:91-93`) | Same |
| Teacher | None. Averaged weights for the centre give 84.12 % instead of 81.07 % for ViT-S and 83.50 % instead of 83.93 % for ResNet-50 (Table 4) | None. The averaged model stays available and is scored as `Test_EMA` |
| Gradient clipping, prototype freeze, token masks, Gram anchoring | None | Off for this method |
| Optimizer | AdamW, 5e-4, weight decay 5e-2 for ViT and 5e-4 for ResNet, cosine down to a thousandth (`README.md:69-76`) | The `Optimization` keys as they are |

### LeJEPA Keys

So that one key switches the method, `ProjectionHead.method` is a required key again. Every block is required whatever the method, as it was with three methods, and only the block of the method is checked against the other sections:

```yaml
ProjectionHead:
  # Self-supervised method: "dino" or "lejepa".
  method: "lejepa"
  global_pooling: "average"
  fully_connected: [2048, 2048, 128]
  # "batch" is accepted for "lejepa" only.
  fully_connected_normalization: "batch"
  lejepa:
    # Weight of SIGReg, the prediction loss weighing 1 minus it; W<weight> token.
    regularization_weight: 0.05
    number_local_views: 8
    local_view_size: 96
  dino: { ... }
```

The number of directions, the points and the range of the test stay constants of the code. The run name reads `PAVG.2048.2048.128-PBN_LEJEPA-W0.05-L8x96`.

### JEPA Files And Changes

To find the change in the places that build the self-supervised task, these files hold it:

1. **`vision_training/losses/self_supervised_losses.py`**: the prediction loss and SIGReg.
2. **`vision_training/models/self_supervised/prototype_head.py`**: split `PrototypeHead` into the layers up to the bottleneck, used by LeJEPA, and the prototypes added on top for DINO, the tensor names of the saved runs staying the same.
3. **`vision_training/models/self_supervised/self_supervised_model.py`**: build the head of the method, and add `compute_lejepa_losses` next to `compute_dino_losses`.
4. **`vision_training/trainers/self_supervised_trainer.py`**: `forward_pass`, `get_tracked_metrics`, `get_loss_weights` and `apply_optimizer_step` by method, with `Prediction Loss` and `SIGReg Loss` tracked.
5. **`vision_training/configuration_processing/`**: the keys (`configuration_keys.py`), `method` taken out of `REMOVED_SETTINGS` (`common_checks.py`), the checks by method (`self_supervised_checks.py`: averaged model and attention blocks for DINO only, Gram anchoring refused with LeJEPA) and the tokens (`run_name.py`).
6. **`scripts/configuration_processing/convert_fixed_settings.py`**: write `method: "dino"` and the `lejepa` block in the existing self-supervised files.
7. **Configurations, tests and documentation**: the two tracked self-supervised configurations, the tests mirroring each file above, `configuration_reference.md`, `tasks_reference.md`, `metrics_reference.md` and the self-supervised workflow.

Unchanged: the evaluation (k-NN, effective rank), the exported encoder, the transfer to the other tasks and the views.

### JEPA Verification

Before any long run, these points were checked on a small input, on the CPU, on 2026-12-24:

- **SIGReg**: equal to a reference written from the formula with complex numbers, about 1 on Gaussian vectors (1.07, 1.16 and 0.99 for 64, 256 and 1,024 images) and above 20 on 64 identical ones (`tests/losses/test_lejepa_losses.py`).
- **DINO untouched**: with `method: "dino"`, the four losses, the gradient norm and the tensor names of a seeded step are identical before and after the change (8.886, 5.265, 2.598 and 8.841 for the global, iBOT, KoLeo and local losses).
- **Collapse**: on the test backbone, 150 steps with `regularization_weight: 0.0` leave an embedding standard deviation of 0.03 to 0.06, and 0.92 to 0.97 with 0.05, with and without attention block. The term does its work.
- **Both kinds of backbone**: a tiny hybrid backbone with averaged weights and a tiny convolution backbone without them trained 6 iterations, saved, were evaluated and resumed to 8 through `main()`.
- **Two processes**: a LeJEPA run trains in two CPU processes and ends with the same weights in both (`tests/trainers/test_distributed_training.py`).
- **Transfer**: a classification run started from each of the two LeJEPA backbones and trained.
- **Export**: the exported encoder holds the backbone only for both methods (`tests/models/self_supervised/test_self_supervised_model.py`). `export_model.py` builds its model on the GPU and was not run, no GPU run being launched for now.
- **Full suite**: 1,956 passed and 52 skipped, no failure, against 1,918 passed and 52 skipped before the two LeJEPA changes.

### Comparing JEPA And DINO

So that the comparison says something about the methods and not about their settings, it follows the rules of the [classification benchmark](architecture_benchmarking/experiment_plan.md): two launches per value, and a gap smaller than the gap inside a pair is a tie.

**Dataset**: ImageNet-100, chosen by the user on 2026-12-24 and written the same day. The launches, their settings and their scores are in the [self-supervised experiment plan](architecture_benchmarking/self_supervised_experiment_plan.md), which replaces the outline below where they differ. The datasets considered were:

| Dataset | Training images | Iterations per epoch, batch 256 | What it tells |
|---|---|---|---|
| **ImageNet-100 (chosen)** | 125,689, 100 classes of the ImageNet-1k on disk | 491 | Real images at a tenth of the cost of ImageNet-1k. Published linear probes of a ResNet-50: 83.93 % for LeJEPA (400 epochs, Table 4), 73.26 % for CNN-JEPA and 79.02 % for BYOL (CNN-JEPA, Table I). Its manifests are in `imagenet-100`, outside the ImageNet folders |
| ImageNet-1k | 1,271,167 | 4,965 | The dataset of most published numbers |
| A dataset of your own domain | | | What counts in the end. On Galaxy10 (11,000 images), the paper gives 75.95 % for a frozen ResNet-18 trained with LeJEPA and 71.38 % for the frozen DINOv3 ViT-S/16 |
| Synthetic shapes | 500,000 | 1,953 | A check of the code only: the short DINO run did not beat the untrained model there |

**Fixed for both methods**: a hybrid backbone (DINO needs its attention blocks), the images, the batch size, the views and their augmentations, the number of iterations, AdamW with its schedule, and the averaged model.

| Stage | Launches | Goal |
|---|---|---|
| 0. Speed | `diagnosis_modes.benchmark_speed`, both methods | Set the number of iterations. DINO also runs its teacher on the global views, so LeJEPA is faster: 51 images per second against 44 on the backbone of the comparison |
| 1. Settings | 5 short runs per method: 3 learning rates, then 2 other values of `regularization_weight` or of `number_prototypes` | The same tuning effort on both sides |
| 2. Long runs | 2 per method with the best settings, and one supervised run of the same backbone | The comparison itself |
| 3. Transfer | The other tasks started from each backbone and from random weights | What the pre-training is for |

**Scores**, in the order they decide:
1. **Linear probe**: a classification run with the backbone loaded and frozen (`Backbone.pretrained.freeze: True`, `fully_connected: []`, `global_pooling: "average"`). It needs no new code.
2. **Transfer with few labels**: the whole network trained on 1 % and 10 % of the labels, from two smaller manifests.
3. **Dense tasks**: segmentation or detection from each backbone. LeJEPA has no patch loss while DINO has iBOT, so this is where DINO may win.
4. **k-NN accuracy and effective rank** at every checkpoint, to follow the runs. The total losses of the two methods cannot be compared.
5. **Training time**: give every score by iterations and by hours. On a tie, the faster method is kept.

### JEM As A Second Step

Say LeJEPA keeps its lead on whole images: it still has no loss on the patches, which the dense tasks read. JEM ("Scalable Patch-Level Self-Supervised Learning", [2610.10013](https://arxiv.org/abs/2610.10013), Meta, October 2026) trains on the patches only. On 2026-12-28 the user chose it as the next method to try after LeJEPA, in place of I-JEPA. No code is written, and its start waits for the user's word.

**The method**: a student sees crops of an image, most of them with hidden patches. A teacher, the moving average of its weights, sees another crop. The crops are cut on one patch grid, so that where they overlap a patch of the student and a patch of the teacher cover the same pixels. A head gives each patch a distribution over 4,096 categories. The loss adds three terms:

| Term | What it asks | Without it (ViT-L on ImageNet-22k, Table 1) |
|---|---|---|
| Alignment | The student gives each shared patch the distribution of the teacher, hidden (weight 0.8) or visible (0.2) | 63.1 % on ImageNet-1k instead of 82.8 % |
| Against the global collapse | At each patch position, the categories are varied over the batch and sharp for one image | 10.3 %: the model collapses |
| Against the structural collapse | The similarities between the patches of an image follow those of earlier layers of the teacher, after a learned projection | 82.3 %; the paper needs it for its larger models |

**Published results**: on ViT-L trained on ImageNet-1k (Table 2), against DINOv2 trained again by the authors with the same setup, JEM gives 82.8 % against 83.8 % on classification, 46.4 against 45.7 mIoU on ADE20k and 13.5 against 12.1 mask AP on COCO. The paper gives no comparison with LeJEPA.

**Already in the DINO code**:
- The teacher as the moving average of the weights (`compute_teacher_targets`).
- A prototype head that scores the patch tokens (`ibot_head`), and the hidden positions replaced by a mask token at the first attention block (`compute_tokens`).
- The similarities between the patches of an image (`compute_patch_similarities`), which the structural term compares.

**New**:
- **Views on one grid**: `create_views` and `create_local_views` cut each view on its own, and nothing records where two views overlap. The crops have to start on the positions of the final feature map (8x8 for a view of 256 pixels) and their overlap has to be kept. The paper says that interpolating between two grids degrades the dense features (appendix A.1).
- **Loss on every shared patch**: `compute_ibot_loss` only scores the hidden positions. JEM also needs the visible ones: without them, ADE20k falls from 48.1 to 28.1 mIoU (Table 1).
- **The two terms against collapse**, in place of the Sinkhorn-Knopp normalization, the temperature schedule of the teacher and the frozen prototypes of DINO: student and teacher share one temperature, 0.1.
- **A projection for the structural term**, and the tokens of earlier blocks of the teacher.

**Start small**: the first version can leave out the masks (82.3 % and 45.3 mIoU without them, against 82.8 % and 48.1), the targets from several layers (81.7 % and 48.3) and the structural term. With masks, the hidden pixels pass through the convolution blocks before the mask token replaces them, as with DINO today; CNN-JEPA masks every convolution again after it runs (`models/sparse_encoder.py:20-36`).

**Risks**, to check on ImageNet-100 with the protocol of [Comparing JEPA And DINO](#comparing-jepa-and-dino). The second and the third are our reading, not statements of the paper:
- **Size**: the smallest published model has 303 million parameters, the backbone of the comparison 8.83 million.
- **Batch**: the paper trains with 2,048 images per batch and more, against 256 here. The term against the global collapse is measured over the batch at each patch position, and 256 sharp predictions cannot fill 4,096 categories. Fewer categories may be needed.
- **Backbone**: only transformers with patches of 16 pixels are published. Here the convolution blocks let a position see beyond its own cell, so two shared patches do not see exactly the same pixels.
- **Scores**: JEM has no image token, and the paper scores classification with an attention probe. Here the k-NN and the linear probe read the pooled final feature map (`represent`), which no term of JEM trains directly.
- **No official code** was found on 2026-12-28. The authors say they started from the open code of DINOv3.

For the action models planned later, V-JEPA 2-AC trains a predictor conditioned on actions on top of a frozen encoder, with less than 62 hours of robot videos. That predictor comes after the encoder, so neither LeJEPA nor JEM closes this path.

### Left Out Of The JEPA Plan

So that nothing is forgotten, these parts are not planned:

| Left out | What it is | Why it is out |
|---|---|---|
| Averaged weights for the centre | The teacher variant of LeJEPA (Table 4) | A gain for ViT, none for ResNet-50; to try if LeJEPA is close to DINO |
| Predictor of LeJEPA | An extra network before the loss (Table 4) | "We thus recommend training without a predictor or register tokens" (§6.1) |
| Register tokens | Extra learned tokens | Same quote; the hybrid backbone has no extra tokens |
| SIGReg added to DINO | Its term in the total loss of DINO | It would mix the two methods being compared |
| SIGReg on the patch tokens | A dense version of the loss | Not in the paper; an idea for weak dense results |
| Video | V-JEPA 2 and its action-conditioned predictor | Needs a video loader and tokens over time |
| I-JEPA | The hidden patches of a view, predicted by a predictor network | Replaced by JEM on 2026-12-28 (user's choice): it needs a predictor, masks through every convolution and targets from several layers of the teacher |
| Meta's weights | The published I-JEPA and V-JEPA checkpoints | Weights trained in this repository only (user's choice of 2026-12-19) |

---

## Recommended Implementation Order

To get the fastest practical return with the lowest risk, tackle the remaining tracks in this sequence (Section 4 onboarding, CI workflow aside, already implemented on 2026-12-13, Section 3 distributed training implemented on 2026-12-18, Section 1 ConvNeXt blocks tested and removed, and Section 5 hybrid attention blocks designed and implemented on 2026-12-19, benchmark not launched):

| Order | Track | Deliverable | Why In This Order |
|---|---|---|---|
| **1** | Onboarding & `.env` (Section 4, Steps 1–9) | `.env` + `.env.example`, loader expansion, synthetic defaults, leaner `uv sync`, `doctor.py`, control panel discovery | Smallest diff; immediately decouples all 27 tracked configs so both DGX Sparks and new teammates share one zero-edit workflow. |
| **2** | Export & Parity (Section 2, Stage 1–2) | Persistent Triton engine cache + multi-batch TRT parity check + dynamic-shape profiles | Small diff; removes 34 s cold starts and closes the unchecked batch-size gap immediately. |
| **3** | 2-Spark `torchrun` + DDP (Section 3) | `distributed.py` + `BaseTrainer` / `loaders.py` / `detection_trainer.py` DDP support | Lets you run ImageNet / Open Images pretrainings at ~2× speed across both Sparks (benefiting directly from `.env` path decoupling between Spark 0 and Spark 1). |
| **4** | Export & Parity (Section 2, Stage 3–4) + CI/Smoke (Section 4, Step 11) | Native TensorRT `.plan` export (FP16 & BF16), serving defaults, uint8 gRPC option, batched NMS, plus CPU CI and end-to-end smoke script | Unlocks GB10 BF16 serving, maximum Triton throughput, and permanent fresh-machine regression protection. |
| **5** | Hybrid attention blocks (Section 5) | Implemented 2026-12-19: `AttentionBlock`, `Backbone.modules.attention_starting_block`, the transfer by block kind. Next: the classification benchmark | Independent of the other tracks; its benchmark needs the GPU free of other trainings. |
| **6** | DINO self-supervised method (Section 6) | Implemented 2026-12-22: DINO as the method of the task, then the `gram_anchoring` key. First run on ImageNet-100 finished on 2026-12-26, without the anchoring. Next: its second launch | Builds on the hybrid attention blocks of Section 5, which give its patch tokens. |
| **7** | JEPA self-supervised method (Section 7) | Implemented 2026-12-24: LeJEPA behind `ProjectionHead.method`. First comparison with DINO on ImageNet-100 finished on 2026-12-27, LeJEPA ahead. Next: the second launches, then the tuning of each method. JEM is the next method to implement, in place of I-JEPA | Reuses the views, the evaluation and the transfer of Section 6. |
