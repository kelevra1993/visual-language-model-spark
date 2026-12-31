# Improving Grade Plan

To see at a glance which of the larger upgrades are done, dropped or still to do, read the table below. What is done is described in the reference documents, so its section only keeps the decisions. The plans kept in full are the ones still open.

| Upgrade | State | Still open |
|---|---|---|
| [1. ConvNeXt blocks](#1-convnext-blocks-in-the-backbone) | **Dropped** on 2026-12-17 | Nothing |
| [2. Export and serving](#2-export-and-numerical-parity) | **Not started** | The four stages |
| [3. Training on two DGX Sparks](#3-two-node-dgx-spark-distributed-training) | **Done** on 2026-12-18 | A first run on two Sparks |
| [4. Setup on a new machine](#4-decoupling-local-machine-for-faster-onboarding) | **Done** on 2026-12-13 | Nothing |
| [5. Attention blocks](#5-hybrid-attention-blocks-in-the-backbone) | **Done** on 2026-12-19 | The benchmark |
| [6. DINO](#6-dino-self-supervised-method) | **Done** on 2026-12-22 | The next launches, a class token |
| [7. LeJEPA and JEM](#7-jepa-self-supervised-methods) | LeJEPA **done** on 2026-12-24, JEM **not started** | The next launches, then JEM |

## Table Of Content
- [1. ConvNeXt Blocks In The Backbone](#1-convnext-blocks-in-the-backbone)
- [2. Export And Numerical Parity](#2-export-and-numerical-parity)
- [3. Two-Node DGX Spark Distributed Training](#3-two-node-dgx-spark-distributed-training)
- [4. Decoupling Local Machine For Faster Onboarding](#4-decoupling-local-machine-for-faster-onboarding)
- [5. Hybrid Attention Blocks In The Backbone](#5-hybrid-attention-blocks-in-the-backbone)
  - [Benchmark Protocol](#benchmark-protocol)
  - [Left Out For Now](#left-out-for-now)
- [6. DINO Self-Supervised Method](#6-dino-self-supervised-method)
  - [Comparing DINOv2 And DINOv3](#comparing-dinov2-and-dinov3)
  - [DINO Verification](#dino-verification)
  - [Left Out Of The DINO Method](#left-out-of-the-dino-method)
- [7. JEPA Self-Supervised Methods](#7-jepa-self-supervised-methods)
  - [JEM As A Second Step](#jem-as-a-second-step)
  - [Left Out Of The JEPA Plan](#left-out-of-the-jepa-plan)

---

## 1. ConvNeXt Blocks In The Backbone

In case you wonder why the backbone has no ConvNeXt blocks: they were built on 2026-12-13, reached 19.82 % against 86.45 % for the residual blocks when trained from scratch, and were removed on 2026-12-17 ([stage 15](architecture_benchmarking/classification/experiment_plan.md#stage-15-convnext-blocks-7-launches)).

---

## 2. Export And Numerical Parity

Should you need an exported model to serve at full speed from its first request, four stages are left. None is started (checked in the code on 2026-12-31). The measurements behind them are in the [serving benchmark](architecture_benchmarking/serving/experiment_plan.md#follow-ups).

| Stage | Problem today | Change |
|---|---|---|
| 1. Engine cache | `docker-compose.yml` does not mount `/tmp/tensorrt_engine_cache`, so a recreated container builds its TensorRT engines again: about a minute for DET at batches 1, 4 and 16 | Mount a git-ignored host folder there. The cache prefix already changes with every export (`build_tensorrt_engine_cache_prefix`) |
| 2. Check of the largest batch | `tensorrt_check.py` only builds the engine of its batches of 3. Larger ones are built in Triton at their first request, unchecked unless `--test_split_parity` is run | Check batch 1 and `maximum_batch_size`, within the memory estimated by `export_size_estimates.py`. Then try `trt_profile_min_shapes`, `trt_profile_opt_shapes` and `trt_profile_max_shapes` in `triton_configuration.py`: whether Triton 26.01 accepts them is unchecked |
| 3. Native TensorRT export | The ONNX Runtime backend of Triton 26.01 refuses BF16, and builds its engines while serving | `--formats tensorrt`: a `model.plan` built by `trtexec` in the Triton image, in FP32, FP16 or BF16, for batches 1 to `maximum_batch_size`, served with `platform: "tensorrt_plan"` and checked like the other formats. Then time it in `benchmark_serving_formats.py` |
| 4. Serving settings | Dynamic batching, always on, slows CLS and M2M, and DET slightly. Requests of `float32` images over gRPC take 50 to 201 MB per batch of 16. Outside TensorRT, the NMS takes 89 % of a DET batch of 16 | `--dynamic_batching` (off by default) and `--instance_count` (2 for CLS and M2M) on `export_model.py`. An optional `uint8` input. A top-k of the candidates per image before the NMS |

Before a stage is called done, check that:
- the first DET request after recreating the container takes less than 1 second (stages 1 and 3);
- `--test_split_parity` keeps the metric of the eager model on CLS, DET, KPT and M2M (stages 2 and 3);
- two exports of the same architecture never share a cached engine.

INT8 and FP8 are left out (user's decision of 2026-11-17).

---

## 3. Two-Node DGX Spark Distributed Training

When one Spark is too slow for a run, `torchrun` trains it on two. This is implemented, and the commands and rules are in [Distributed Training](reference/training_reference.md#distributed-training).

**Decisions**
- DistributedDataParallel only. FSDP splits a model too large for one GPU, and every model here fits on one Spark.
- `batch_size` is per GPU (user's choice), so batch normalization needs no `SyncBatchNorm`.

**Left to do**: it was checked with two processes on the CPU only. Before a long run on two Sparks:
1. Run 10 iterations with `NCCL_DEBUG=INFO` and check that the direct link between the Sparks is used.
2. Stop with Ctrl+C on two Sparks, resume on one, then the other way round.
3. Time 200 iterations of a CLS and a DET run on one and on two Sparks. Between 1.7 and 1.95 times the images per second is expected.

---

## 4. Decoupling Local Machine For Faster Onboarding

After cloning the repository on a new machine, nobody edits a path by hand any more: the tracked configurations read `DATA_ROOT` and `EXPERIMENTS_ROOT` from `.env`. The default folders of the synthetic datasets, `doctor.py`, the smoke run and the discovery of the runs by the control panel are done too. The commands are in the [README](../README.md) and in the [tools reference](reference/tools_reference.md).

**Decided against**: a GitHub Actions workflow. `doctor.py` and `scripts/onboarding/run_smoke_pipeline.py` check a new machine locally.

---

## 5. Hybrid Attention Blocks In The Backbone

Suppose you want transformer layers in the backbone of any task: `Backbone.modules.attention_starting_block` turns its last blocks into attention blocks. This is implemented, and the layers, limits and transfer rules are in [Attention Blocks](reference/training_reference.md#attention-blocks) and [Transfer Between Runs](reference/training_reference.md#transfer-between-runs).

**Decisions** (user, 2026-12-19)
- Convolutions first, attention after. Trained from scratch on mid-size data, this order generalises better than a plain ViT (CoAtNet, [2106.04803](https://arxiv.org/abs/2106.04803), §2.2).
- Weights trained in this repository only: no plain ViT, no `timm`, no published weights.

**Where to start attention**: block 5 at 256 pixels (the CLS medium backbone then costs 1.14 times as much). At 1024 pixels, block 6 (the DET medium backbone then costs 1.09 times as much, against 2.22 times from block 5).

**Left to do**: the benchmark below, and the memory of one DET step at 1024 pixels, never measured.

### Benchmark Protocol

In order to separate the effect of the recipe from that of the blocks, the first stage reuses the stage 15 setup: 35-class synthetic shapes, batch 128, 4,000 iterations, test at every 500, two launches A and B per setting, and the mean of the 8 test accuracies of the trained and averaged weights. The 15-layer attention blocks match the parameters of the 20-layer convolution blocks.

| Setting | Blocks 1 to 4 | Blocks 5 and 6 | Start | Recipe | Launches |
|---|---|---|---|---|---|
| R0 | RES-BN convolutions | Convolutions, 20 and 20 layers | Scratch | Stage 15 (Adam, constant 2e-4) | 0: stage 15 best_a and best_b (86.45 %, 90.29 % EMA at 4,000) |
| H5-Adam | RES-BN convolutions | Attention, 15 and 15 layers | Scratch | Stage 15 | 2 |
| R1 | RES-BN convolutions | Convolutions, 20 and 20 layers | Scratch | AdamW recipe below | 2 |
| H5 | RES-BN convolutions | Attention, 15 and 15 layers | Scratch | AdamW recipe | 2 |
| P0 | SE-RES-BN convolutions | Convolutions, 20 and 20 layers | All 6 blocks from `imagenet-classification-medium` | AdamW recipe | 2 |
| P5 | SE-RES-BN convolutions | Attention, 15 and 15 layers | Blocks 1 to 4 from `imagenet-classification-medium` | AdamW recipe | 2 |

The pairs read: H5-Adam against R0 (the direct swap that ConvNeXt failed), H5 against R1 (from scratch with the AdamW recipe), and P5 against P0 (with ImageNet blocks). The head starts random in every launch. A stage 15 run took about 2 hours next to another training, so the 10 launches take about 20 hours, or about 10 hours in two lanes if memory allows.

Next stages, each only if the previous one gains:
- DET at 1024 pixels with `k = 6` on the DET medium layout (blocks 6 and 7 as attention), blocks 1 to 5 from `imagenet-classification-medium`, against the current DET medium configuration.
- An ImageNet-merged pretraining of the best hybrid, published as a new pretrained model.

Nothing is launched until the user says so.

The AdamW recipe follows DeiT ([2012.12877](https://arxiv.org/abs/2012.12877)): AdamW, peak learning rate 2e-4, weight decay 0.05, `warmup_iterations: 200`, `learning_rate_schedule: "cosine"`, `decay_iterations: 3800`, `minimum_learning_rate_ratio: 0.01`.

### Left Out For Now

If the first stage of the benchmark gains, these options can follow:
- **Window attention**, for attention from block 5 at 1024 pixels: 1.16 times the cost instead of 2.22.
- **Stochastic depth, Mixup and CutMix**: AugReg ([2106.10270](https://arxiv.org/abs/2106.10270), §7) warns against them on small models and short runs.
- **Batch normalization in the attention blocks**, if they learn slowly: LeViT ([2104.01136](https://arxiv.org/abs/2104.01136), Table 5) loses 5.3 points without it.
- **Rotary position embeddings**: harder to export than the position convolution.

---

## 6. DINO Self-Supervised Method

For pre-training a hybrid backbone without labels, `ProjectionHead.method: "dino"` trains it with DINOv2, and `ProjectionHead.dino.gram_anchoring` adds the Gram loss of DINOv3. Both are implemented: the method and its keys are in [Self-Supervised Learning](reference/tasks_reference.md#self-supervised-learning-ssl), the code in the [self-supervised workflow](task%20workflows/self_supervised_workflow.md).

**Decisions**
- DINOv2 first, then one key for the Gram loss (user, 2026-12-21).
- SimCLR and Barlow Twins removed: they collapse too easily (user, 2026-12-22).

**Left to do**: the next launches, in the [self-supervised experiment plan](architecture_benchmarking/self_supervised/experiment_plan.md#stages), then two class tokens to compare with the pooled image token ([To Test Later](architecture_benchmarking/self_supervised/experiment_plan.md#to-test-later)). The Gram loss was never tried on a long run.

### Comparing DINOv2 And DINOv3

Before you turn the Gram loss on, know that it may change little here. The DINOv3 paper ([2508.10104](https://arxiv.org/abs/2508.10104), §1) sees the patches degrade in long runs of models above 300 million parameters, and skips the loss for its smaller models (§5.2). The backbones here are far smaller.

To measure it, continue one run twice from the same iteration, with and without the Gram loss ([Self-Supervised Learning](reference/tasks_reference.md#self-supervised-learning-ssl) gives the settings). Compare the `Gram Loss`, the patch similarity images, and a segmentation or detection training from each backbone. The k-NN accuracy should not move.

### DINO Verification

So that the first curves of a run do not surprise you, these are the results of the short runs of 2026-12-21 and 2026-12-22, on 2,000 synthetic shapes of 64 pixels with 256 prototypes:
- Both DINO losses start near ln(256) = 5.545, the value of a uniform prediction. They fell to 5.17 by iteration 950 with a teacher temperature warm-up of 3,000 iterations. With a warm-up of 500, they fell to 5.40, then rose back to 5.48.
- With the prototype layer of DINOv3, without weight normalization, they stayed at ln(256) for 300 iterations. The layer of DINOv2 is kept.
- The k-NN accuracy did not rise on so few images. It did on ImageNet-100 ([results](architecture_benchmarking/self_supervised/experiment_plan.md#results)).

### Left Out Of The DINO Method

So that nothing DINOv3 changed is forgotten, the table keeps what is not implemented. The user asked for this list on 2026-12-21.

| Left out | Why |
|---|---|
| Register tokens | The hybrid backbone has no extra tokens |
| Rotary position embeddings | The position convolution of the attention blocks gives the positions |
| Class token | The pooled final map is the image token. Two class tokens are to test later (user, 2026-12-29) |
| Stochastic depth | The backbones are small, and `drop_path_rate` is a removed setting |
| High-resolution adaptation | A separate phase after the Gram loss |
| Distillation from a larger teacher | It needs a large trained teacher |
| Text alignment | Out of the scope of the task |
| Meta's weights | Weights trained in this repository only (user, 2026-12-19) |

The smaller differences with the official code are these:
- **Teacher**: one constant momentum, lower during the first updates, instead of a schedule.
- **Optimizer**: no weight decay schedule and no learning rate per layer.
- **Heads**: ReLU instead of GELU, and the same sizes for the DINO and iBOT heads.
- **Views**: cut from the image at the input size, not at its full resolution, with the configured augmentations. The Gram teacher reads enlarged views, not larger crops.
- **Several GPUs**: Sinkhorn-Knopp and KoLeo read the batch of each process on its own.

---

## 7. JEPA Self-Supervised Methods

If you are looking for a method without a teacher, or for a backbone of convolution blocks only, `ProjectionHead.method: "lejepa"` trains it with LeJEPA ([2511.08544](https://arxiv.org/abs/2511.08544)). It is implemented: the method and its keys are in [Self-Supervised Learning](reference/tasks_reference.md#self-supervised-learning-ssl).

**First result** (2026-12-27): on ImageNet-100, the linear probe gives 43.18 % for LeJEPA and 30.28 % for DINO, with one launch of each ([results](architecture_benchmarking/self_supervised/experiment_plan.md#results)).

**Decisions**
- LeJEPA before the other JEPA methods: its loss penalizes the collapse directly, and it needs no attention block.
- JEM next, in place of I-JEPA (user, 2026-12-28).

**Differences with the official code**
- The views are those of DINO, local views included, for a convolution backbone too. To revisit if one learns badly.
- The pooled final map is the image vector.
- No averaged weights for the centre of the views.

**Left to do**: the second launches, the settings of each method, the long runs and the transfer, all in the [self-supervised experiment plan](architecture_benchmarking/self_supervised/experiment_plan.md#stages). Then JEM.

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

**Risks**, to check on ImageNet-100 with the protocol of the [self-supervised experiment plan](architecture_benchmarking/self_supervised/experiment_plan.md). The second and the third are our reading, not statements of the paper:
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
