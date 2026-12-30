# Keypoint Detection Experiment Plan

- **Configurations:** `vision_training/configurations/keypoint_detection/run-<n>.yaml`, one per launch, `run-1.yaml` written before the first launch from `configuration_synthetic_shapes.yaml` and the architecture agreed with the user
- **Dataset:** synthetic keypoint shapes, `${DATA_ROOT}/keypoint_data/synthetic_shapes_benchmark`, generated on the DGX Spark on 2026-12-21 with the seed 0 (`--seed`) so that it can be generated again file for file (512 x 512 images, 250,000 train, 50,000 validation, 10,000 test (cut from 20,000 by the user on 2026-12-21), 2 to 5 objects per image, 3.5 on average, 37 shape types with 0 to 18 keypoints each, 33 of them in the label mapping); `${DATA_ROOT}/keypoint_data/synthetic_shapes`, drawn before the seed, stays for the tutorial run
- **Launch folders:** `hyperparameter_experiments/keypoint_detection/run_<n>` at the repository root

## Table Of Content
- [Strategy](#strategy)
- [Fixed Settings](#fixed-settings)
- [Before Stage 0](#before-stage-0)
  - [The Architecture](#the-architecture)
  - [The Test Split](#the-test-split)
- [Starting Values](#starting-values)
- [Stages](#stages)
- [The Stages](#the-stages)
  - [Stage 0: Reference](#stage-0-reference)
  - [Stage 0b: Grouping Thresholds (evaluation only)](#stage-0b-grouping-thresholds-evaluation-only)
  - [Stage 1: Learning Rate](#stage-1-learning-rate)
  - [Stage 2: Heatmap Sigma](#stage-2-heatmap-sigma)
  - [Stage 3: Tag Loss Weights](#stage-3-tag-loss-weights)
  - [Stage 3b: Tag Loss Weights, Higher Value](#stage-3b-tag-loss-weights-higher-value)
  - [Stage 4: Higher-Resolution Branch](#stage-4-higher-resolution-branch)
  - [Stage 5: Head Hidden Width](#stage-5-head-hidden-width)
  - [Settings Kept](#settings-kept)
- [Launches](#launches)
- [Not Planned](#not-planned)

## Strategy

So that the stages read like those of the detection and instance segmentation benchmarks, the method is the same:

- one parameter changes at a time, and the best value of a stage is kept for all the following stages;
- every value is trained twice, A and B, without random seed, on the DGX Spark: both launches of a pair at the same time when stage 0 shows that two fit in memory with 25 GB left for the other trainings, otherwise one after the other;
- the score of a value is the test OKS mean average precision over the thresholds 0.5 to 0.95 of the averaged weights (`Test_EMA`, OKS `mAP@[0.5:0.95]`, area method) at the last iteration, averaged over its two launches; the mAP by object size, the mean keypoint error and the PCK@0.05 explain the gaps;
- a challenger whose pair mean differs from the best value so far by less than the larger gap between the two launches of either value is a tie, which keeps the earlier value, except in the stages that only make the model cheaper (stages 4 and 5), where a tie keeps the cheaper value;
- every launch is gathered, with its trained and averaged weights, in `hyperparameter_experiments/keypoint_detection/results.csv` by `uv run python -m scripts.evaluation.collect_experiment_results --task keypoint_detection`, one column per evaluation and per setting of the stages below and a mean row per pair;
- a stage that needs code has its code merged right before its pair and reverted when it is not better, unless the user keeps it;
- no stage starts before the user says so.

## Fixed Settings

For every launch to see the same data and be judged the same way, these settings stay fixed (the user's choices of 2026-11-20, the image size, batch, iterations, learning rate schedule and evaluation interval changed on 2026-12-21 for the DGX Spark):

- `number_iterations` 10,000 with `batch_size` 64 images of 384 pixels (`Data.image_settings.size`, the 512 pixel images resized when loaded; 640,000 images, 2.6 passes over the 250,000 training images), the batch and size chosen by the user on 2026-12-21; at 512 pixels the GPU memory, measured on the Spark with one training step (bfloat16 forward pass, backward pass, Adam step, moving average) and one float32 evaluation pass at batches of 2 to 32 test images, grows by 0.47 GiB per image (about 31 GiB for 64 images, 62 GiB for 128), and `run_1` at 384 pixels takes 17.6 GiB on the GPU (18,041 MiB in `nvidia-smi`);
- a constant learning rate from the first iteration (`learning_rate_schedule` "constant", `warmup_iterations` 0), as in the earlier benchmarks;
- the channels capped by the user: at most 16 at the start, then 32 and 64, at most 128 anywhere and never 256, so `HRNet.base_width` 16 with four branches (16, 32, 64, 128 channels at strides 4, 8, 16, 32), not tested;
- one evaluation every 500 iterations (`weight_saving_iterations` 500, `intermediate_weight_saving_iterations` 0), 20 per launch, on the test split as fixed below, and no validation evaluation (`validation_iteration_ratio` 0);
- from `run_2` on, the global metrics only in the console and `Results.txt` (`evaluation.per_class_report` False, the user's choice of 2026-12-22, `run_1` having kept the class and keypoint tables): the scores are the same, and every checkpoint still saves `class_metrics.csv` and `keypoint_metrics.csv`;
- Adam without weight decay, a moving average of the weights with a decay of 0.999;
- the augmentation of `configuration_synthetic_shapes.yaml` (probability 0.4: crop, zoom-out, translation, rotation of at most 5 degrees and the photometric types), one loader worker per loader;
- both flips off: a flip moves the keypoints but never renames them (`augmentations.py`), while the dataset names them on the upright shape (a square's `top_left`, the stick figure's `left_elbow`), so a flipped image would teach wrong names.

## Before Stage 0

Two choices are made with the user before the first launch.

### The Architecture

Before any stage, the architecture is defined together with the user (2026-11-20): the backbone stem, the HRNet stages and the keypoint head, then written into `run-1.yaml`. The HRNet is set by three numbers:

- `base_width` C (16, fixed by the channel cap): the channels of the stride 4 branch, each lower branch having twice those of the branch above (16, 32, 64, 128); the stem before it keeps its 3 x 3 convolutions and max pooling (16, 32 then 64 channels, 512 to 256 to 128 pixels), no strided convolution;
- `modules_per_stage`: one number per stage, each stage adding one lower-resolution branch, so [1, 2, 2] gives 3 stages and the branches at strides 4 and 8 (stage 1), 4 to 16 (stage 2), 4 to 32 (stage 3); each number counts the exchange modules of its stage, where every branch runs its convolutions then receives the features of all the other branches, resized to its own resolution. [1, 4, 3], the counts of HRNet-W32, keeps the same branches with 8 modules instead of 5, so more convolutions and more exchanges;
- `blocks_per_branch`: the pairs of 3 x 3 convolutions every branch runs in every module, 2 in the shipped configuration and 4 in HRNet-W32.

The head reads the stride 4 branch only, its `hidden_width` 3 x 3 convolution (128, the channel cap, instead of the 256 of the shipped configuration) followed by a 1 x 1 convolution giving one heatmap and one tag map per keypoint of every class (243 of each, a count set by the data, not a choice).

### The Test Split

So that an evaluation stays short, the test split is kept small, in one folder named `test` (no `test_10000` or similar): the user cut it to its first 10,000 images on 2026-12-21, before any launch. They equal, file for file and label for label, a test split of 10,000 images generated with the seed 0, every chunk of images being seeded from its first image.

The tutorials read the older `synthetic_shapes` dataset, not this one, so the cut left them as they are; the cut images can be generated again with the seed 0.

## Starting Values

`run-1.yaml` (written on 2026-12-21, run name `KPT_IN-KAR-384_SE-RES-BN-B1x16.2x32.2x64_HRSE-HRRES-HRBN-HR16.1.4.3x2_K243-KH128-HH_MC33`) takes the values of `configuration_synthetic_shapes.yaml`, those of the tutorial run (87.59 % at 6,000 on 1,024 test images, large objects 81.28 % against 93.83 % for the medium ones), with the fixed settings above and the agreed architecture:

| Parameter | Value |
|---|---|
| `learning_rate` | 1e-3 |
| `HRNet` | `base_width` 16 (branches 16, 32, 64, 128), `modules_per_stage` [1, 4, 3] (the module counts of HRNet-W32, 8 exchange modules instead of the 5 of `configuration_synthetic_shapes.yaml`) and `blocks_per_branch` 2, chosen by the user on 2026-12-21 to make the network slightly larger: 4.56 M parameters instead of 2.98 M with the head below |
| `KeypointHead.higher_resolution` | True (heatmaps at stride 2 averaged with those at stride 4) |
| `KeypointHead.hidden_width` | 128 |
| `KeypointHead.heatmap_sigma` | 2 cells |
| `KeypointHead.tag_pull_weight`, `tag_push_weight` | 0.1, 0.1 |
| `KeypointHead.inference` | `keypoint_threshold` 0.1, `tag_threshold` 1.0, 30 candidates per channel |

## Stages

So that the order and the reason of every stage are seen at once, the table lists them; each challenger is one pair of launches, the reference pair being that of the value kept so far:

| Stage | Short name | What changes, and why it may help |
|---|---|---|
| 0 | Reference and preflight | The agreed architecture with the starting values, one pair. Gives the score to beat, the gap between two launches of the same settings (the noise every later gap is judged against), the time of a pair, its memory at a batch of 64 and whether two launches fit at once. |
| 0b | Grouping thresholds (evaluation only) | `keypoint_threshold` 0.05, 0.1, 0.2 and `tag_threshold` 0.5, 1.0, 2.0 on the checkpoints of stage 0, no training. They decide which heatmap peaks become keypoints and which keypoints join the same object; a bad pair of thresholds would hide what later trainings gain. |
| 1 | Learning rate | 1e-3 against 1e-4, 5e-4, 2e-3 and 4e-3, every value in pairs (the user's choice of 2026-12-18), the nearest values 5e-4 and 2e-3 first, then 4e-3 and 1e-4. The first stage of every benchmark: with 10,000 iterations, a higher rate may converge sooner, while a lower one may train the tags more steadily; the 1e-3 of the tutorial run trained a batch of 16, and the batch of 64 may want 2e-3 (square root scaling) to 4e-3 (linear scaling), 4e-3 being tested without a warm-up to guard it, so that an early divergence would show at the first evaluation; 1e-4 covers the case where the batch of 64 trains better slowly. |
| 2 | Heatmap sigma | 2 cells against 1.5 and 3. A narrower Gaussian marks the keypoint more sharply, which may lower the keypoint error (4.5 pixels in the tutorial run) and raise the mAP@0.95 (72.89 %); a wider one gives more positive cells per keypoint and an easier target, which may help the large objects. |
| 3 | Tag loss weights | pull and push 0.1 against 0.5. The large objects score the lowest; their keypoints lie far apart, so their grouping relies most on the tags, which these weights train. A stronger tag loss may group them better, at the risk of a weaker heatmap loss. |
| 3b | Tag loss weights, higher value | pull and push 0.5 against 1.0, added after stage 3 (2026-12-27): 0.5 won clearly and was the highest value tried, so the best value may lie above it. A tie keeps 0.5. |
| 4 | Higher-resolution branch | on against off. The HigherHRNet branch helps the small objects in its paper, but they already score 88.86 % here; turning it off saves its upsampling and refining blocks. A tie keeps it off. |
| 5 | Head hidden width | 128 against 64 channels before the 1 x 1 heatmap and tag convolution. 128 is the channel cap; 64 is cheaper and may suffice for 243 heatmaps and tags. A tie keeps 64. |

The time of a pair, 640,000 training images and 20 evaluations of the test split per launch, is measured by stage 0 on the DGX Spark before the other stages are planned in time; stage 0b only evaluates saved checkpoints.

## The Stages

For a stage to be read without the git-ignored run folders, `keypoint_detection_results.csv` next to this plan is a copy of the `results.csv` of the launches (test OKS mAP@[0.5:0.95] at every evaluation, trained and averaged weights), from which `scripts/evaluation/plot_experiment_comparisons.py` draws the figure of every stage.

### Stage 0: Reference

Before any comparison, the pair of the starting values gives the score to beat. It ended on 2026-12-22 at 23:03:

| Launch | Test_EMA OKS mAP@[0.5:0.95] at 10,000 | Trained weights | Test_EMA mAP@0.95 | Test_EMA PCK@0.05 | Test_EMA mean keypoint error |
|---|---|---|---|---|---|
| `run_1` | 91.91 % | 90.77 % | 79.19 % | 96.03 % | 2.68 pixels |
| `run_2` | 92.26 % | 90.88 % | 79.01 % | 96.10 % | 2.57 pixels |
| Pair | **92.08 %** | 90.82 % | 79.10 % | 96.06 % | 2.62 pixels |

- **Noise:** the two launches are 0.35 points apart, so a later value closer than that to the best one is a tie (Strategy).
- **Still rising:** the pair gained 0.58 points over the last 2,000 iterations.
- **By object size:** the pair reads 90.63 % for the extra small objects, 96.32 % small, 94.14 % medium, 89.29 % large and 77.19 % extra large. The extra large objects are the weak point, which stage 3 (tag weights) addresses.
- **Time:** 7 h 36 min for `run_2` with one other training on the GPU, 10 h 42 min for `run_1` with several.
- **Memory:** a launch takes about 35 GiB of the Spark at its peak, 27 GiB of it on the GPU during the evaluation. Two launches at once would leave about 20 GiB while the ImageNet Tiny training runs, under the 25 GB to keep free, so the launches run one after the other until it ends.

![Keypoint detection, stage 0: Reference](figures/keypoint_detection/stage_0_reference.png)

### Stage 0b: Grouping Thresholds (evaluation only)

Since the two thresholds act after the network, the 10,000 checkpoints of `run_1` and `run_2` were scored again without training, on 2026-12-23. The table gives the Test_EMA OKS mAP@[0.5:0.95] of the pair, and its gap to the reference:

| `keypoint_threshold` | `tag_threshold` 0.5 | `tag_threshold` 1.0 | `tag_threshold` 2.0 |
|---|---|---|---|
| 0.05 | 91.10 % (-0.98 points) | 91.67 % (-0.41 points) | 91.66 % (-0.42 points) |
| 0.1 | 91.38 % (-0.70 points) | **92.08 %** (reference) | 92.08 % (0.00 points) |
| 0.2 | 90.34 % (-1.73 points) | 91.04 % (-1.04 points) | 91.04 % (-1.04 points) |

- **Kept:** 0.1 and 1.0, the values of the trainings. A tag threshold of 2.0 ties with 1.0, so the earlier value stays. Every other pair loses on both launches.
- **Extra large objects:** the best pair gives them 77.25 % against 77.19 %, so the thresholds are not what holds them back.
- **Check:** the thresholds of the trainings give the scores of the runs again within 0.01 points.

`keypoint_detection_stage_0b_results.csv` next to this plan holds every score of every pair, written by the git-ignored `hyperparameter_experiments/keypoint_detection/run_stage_0b_evaluations.py`.

### Stage 1: Learning Rate

To see whether 1e-3 suits the batch of 64, the two nearest values were trained in pairs first, 5e-4 and 2e-3. The stage ended on 2026-12-24 at 06:26:

| `learning_rate` | Launches | Test_EMA OKS mAP@[0.5:0.95] at 10,000 | Pair | Gap to 1e-3 | Trained weights |
|---|---|---|---|---|---|
| 5e-4 | `run_3`, `run_4` | 91.01 %, 91.44 % | 91.22 % | -0.86 points | 90.32 % |
| **1e-3** (kept) | `run_1`, `run_2` | 91.91 %, 92.26 % | **92.08 %** | | 90.82 % |
| 2e-3 | `run_5`, `run_6` | 92.41 %, 91.58 % | 92.00 % | -0.08 points | 90.69 % |

- **5e-4 loses:** its gap is twice the 0.43 points between its two launches, and its pair is behind at every evaluation and on every object size.
- **2e-3 ties:** its pair is 0.08 points below, well inside the 0.83 points between its two launches, so the earlier value stays.
- **2e-3 learns faster at first, then loses its lead:** its pair is ahead by 0.66 points at 500 and by 0.34 at 2,000, and behind from 4,000 on.
- **Not trained:** 4e-3 and 1e-4, the two outer values of the stage. The score is flat from 1e-3 to 2e-3 and already lower at 5e-4, so the user chose to go on to stage 2 (2026-12-24).

![Keypoint detection, stage 1: Learning Rate](figures/keypoint_detection/stage_1_learning_rate.png)

### Stage 2: Heatmap Sigma

Whether a sharper or a wider spot on each keypoint trains better was measured with 1.5 and 3 cells against the 2 cells of the reference. The stage ended on 2026-12-25 at 11:36:

| `heatmap_sigma` | Launches | Test_EMA OKS mAP@[0.5:0.95] at 10,000 | Pair | Gap to 2 cells | Trained weights |
|---|---|---|---|---|---|
| **1.5 cells** (kept) | `run_7`, `run_8` | 92.19 %, 92.23 % | **92.21 %** | +0.13 points | 91.10 % |
| 2 cells | `run_1`, `run_2` | 91.91 %, 92.26 % | 92.08 % | | 90.82 % |
| 3 cells | `run_9`, `run_10` | 91.80 %, 91.32 % | 91.56 % | -0.53 points | 90.01 % |

The other Test_EMA scores of the pairs at 10,000 show where the sigma acts, on the strictest matches and on the smallest objects:

| `heatmap_sigma` | mAP@0.75 | mAP@0.95 | mAP@[0.5:0.95], objects under 1/16 of the image side | mAP@[0.5:0.95], objects of half the image side and above | Mean keypoint error |
|---|---|---|---|---|---|
| 1.5 cells | 91.91 % | 80.59 % | 92.12 % | 77.28 % | 2.65 pixels |
| 2 cells | 92.11 % | 79.10 % | 90.63 % | 77.19 % | 2.62 pixels |
| 3 cells | 91.96 % | 76.28 % | 88.16 % | 77.99 % | 2.66 pixels |

- **3 cells loses:** its gap is a little over the 0.48 points between its two launches, and its pair is behind at every evaluation.
- **1.5 cells ties:** its gap is inside the 0.35 points between the two launches of the reference, so the tie rule alone would keep 2 cells.
- **1.5 cells is more precise:** it gains 1.49 points of mAP@0.95 and 1.49 points on the smallest objects, more than the gaps between launches (at most 0.32 and 0.98 points).
- **1.5 cells is kept by the user's choice (2026-12-25):** an exception to the tie rule, for this precision. `run_7` and `run_8` are the reference pair of the following stages.

![Keypoint detection, stage 2: Heatmap Sigma](figures/keypoint_detection/stage_2_heatmap_sigma.png)

### Stage 3: Tag Loss Weights

Since the large objects score the lowest and depend most on the tags to be grouped, both tag loss weights were raised from 0.1 to 0.5. The reference pair is that of the 1.5 cells kept by stage 2. The stage ended on 2026-12-27 at 11:46:

| `tag_pull_weight`, `tag_push_weight` | Launches | Test_EMA OKS mAP@[0.5:0.95] at 10,000 | Pair | Gap to 0.1 | Trained weights |
|---|---|---|---|---|---|
| 0.1 | `run_7`, `run_8` | 92.19 %, 92.23 % | 92.21 % | | 91.10 % |
| **0.5** (kept) | `run_11`, `run_12` | 95.20 %, 94.98 % | **95.09 %** | +2.88 points | 93.65 % |

The other Test_EMA scores of the pairs at 10,000 show that the gain grows with the size of the objects:

| Test_EMA score | 0.1 | 0.5 | Gap |
|---|---|---|---|
| mAP@0.75 | 91.91 % | 95.68 % | +3.77 points |
| mAP@0.95 | 80.59 % | 84.79 % | +4.20 points |
| mAP@[0.5:0.95], objects under 1/16 of the image side | 92.12 % | 92.82 % | +0.70 points |
| mAP@[0.5:0.95], objects from 1/16 to 1/8 | 96.47 % | 98.09 % | +1.62 points |
| mAP@[0.5:0.95], objects from 1/8 to 1/4 | 94.12 % | 96.64 % | +2.52 points |
| mAP@[0.5:0.95], objects from 1/4 to 1/2 | 89.14 % | 93.01 % | +3.87 points |
| mAP@[0.5:0.95], objects of half the image side and above | 77.28 % | 84.27 % | +6.99 points |
| Mean keypoint error | 2.65 pixels | 1.37 pixels | -1.28 pixels |

- **0.5 wins:** its gap is 13 times the 0.22 points between its two launches, and its pair is ahead at every evaluation.
- **The heatmaps do not suffer:** over the last 500 iterations the heatmap training loss is almost the same for both pairs (0.350 and 0.351), while the push loss before its weight falls by about half (0.093 to 0.048): the tags of different objects are better separated.
- **Next:** 0.5 is the highest value tried, so stage 3b tests 1.0.

![Keypoint detection, stage 3: Tag Loss Weights](figures/keypoint_detection/stage_3_tag_loss_weights.png)

### Stage 3b: Tag Loss Weights, Higher Value

As 0.5 was the highest value tried in stage 3, the best weight could lie above it, so both tag loss weights were doubled to 1.0. The stage ended on 2026-12-28 at 07:00:

| `tag_pull_weight`, `tag_push_weight` | Launches | Test_EMA OKS mAP@[0.5:0.95] at 10,000 | Pair | Gap to 0.5 | Trained weights |
|---|---|---|---|---|---|
| 0.5 | `run_11`, `run_12` | 95.20 %, 94.98 % | 95.09 % | | 93.65 % |
| **1.0** (kept) | `run_13`, `run_14` | 95.44 %, 95.63 % | **95.54 %** | +0.45 points | 94.21 % |

The other Test_EMA scores of the pairs at 10,000 show the same pattern as stage 3, smaller:

| Test_EMA score | 0.5 | 1.0 | Gap |
|---|---|---|---|
| mAP@0.75 | 95.68 % | 96.30 % | +0.62 points |
| mAP@0.95 | 84.79 % | 85.16 % | +0.37 points |
| mAP@[0.5:0.95], objects under 1/16 of the image side | 92.82 % | 92.91 % | +0.08 points |
| mAP@[0.5:0.95], objects of half the image side and above | 84.27 % | 85.01 % | +0.75 points |
| Mean keypoint error | 1.37 pixels | 1.16 pixels | -0.21 pixels |

- **1.0 wins:** its gap is twice the 0.22 points between the two launches of 0.5, the larger launch gap of the two pairs. `run_13` and `run_14` are the reference pair of the following stages.
- **The lead shrinks:** the pair is behind at 500 and 1,000, ahead by 1.76 points at 4,000, then by 0.45 at 10,000. A longer training may narrow it further.
- **The heatmaps train slightly less well:** over the last 500 iterations the heatmap training loss is higher for both launches (0.385 and 0.359 against 0.349 and 0.352 at 0.5). With the shrinking lead, a weight above 1.0 is not planned.

![Keypoint detection, stage 3b: Tag Loss Weights, Higher Value](figures/keypoint_detection/stage_3b_tag_loss_weights_higher_value.png)

### Stage 4: Higher-Resolution Branch

To know whether the model can do without its second, finer heatmaps, the pair of this stage trains without the higher-resolution branch, with the tag weights of 1.0. The stage ended on 2026-12-28 at 16:49:

| `higher_resolution` | Launches | Test_EMA OKS mAP@[0.5:0.95] at 10,000 | Pair | Gap to the branch on | Trained weights |
|---|---|---|---|---|---|
| **True** (kept) | `run_13`, `run_14` | 95.44 %, 95.63 % | **95.54 %** | | 94.21 % |
| False | `run_15`, `run_16` | 93.29 %, 93.37 % | 93.33 % | -2.21 points | 91.49 % |

The other Test_EMA scores of the pairs at 10,000 show that the branch serves precision and small objects only:

| Test_EMA score | Branch on | Branch off | Gap |
|---|---|---|---|
| mAP@0.75 | 96.30 % | 96.35 % | +0.05 points |
| mAP@0.95 | 85.16 % | 71.05 % | -14.11 points |
| mAP@[0.5:0.95], objects under 1/16 of the image side | 92.91 % | 82.96 % | -9.95 points |
| mAP@[0.5:0.95], objects from 1/16 to 1/8 | 98.36 % | 96.16 % | -2.20 points |
| mAP@[0.5:0.95], objects from 1/8 to 1/4 | 97.11 % | 97.11 % | +0.01 points |
| mAP@[0.5:0.95], objects from 1/4 to 1/2 | 93.73 % | 93.79 % | +0.06 points |
| mAP@[0.5:0.95], objects of half the image side and above | 85.01 % | 86.56 % | +1.55 points |
| Mean keypoint error | 1.16 pixels | 1.35 pixels | +0.19 pixels |

- **The branch stays on:** without it the pair loses 11 times the 0.20 points between the two launches of the reference, so this is not a tie.
- **What it costs:** 17.6 GiB on the GPU for a training instead of 10.5 GiB, 8 h 41 min for a pair trained at the same time instead of 5 h 20 min, and 4.56 million parameters instead of 4.37.
- **When to turn it off:** for objects above 1/8 of the image side the scores are the same or better without it, so a task without small objects can save this memory and time.

![Keypoint detection, stage 4: Higher-Resolution Branch](figures/keypoint_detection/stage_4_higher_resolution_branch.png)

### Stage 5: Head Hidden Width

To know whether a narrower head is enough, the pair of this stage trains with a `hidden_width` of 64 channels, with the branch on and the tag weights of 1.0. The stage ended on 2026-12-30 at 08:19:

| `hidden_width` | Launches | Test_EMA OKS mAP@[0.5:0.95] at 10,000 | Pair | Gap to 128 | Trained weights |
|---|---|---|---|---|---|
| **128** (kept) | `run_13`, `run_14` | 95.44 %, 95.63 % | **95.54 %** | | 94.21 % |
| 64 | `run_17`, `run_18` | 95.33 %, 95.29 % | 95.31 % | -0.22 points | 93.84 % |

The other Test_EMA scores of the pairs at 10,000 are close, and not all on the same side:

| Test_EMA score | 128 | 64 | Gap |
|---|---|---|---|
| mAP@0.75 | 96.30 % | 96.08 % | -0.22 points |
| mAP@0.95 | 85.16 % | 84.62 % | -0.54 points |
| mAP@[0.5:0.95], objects under 1/16 of the image side | 92.91 % | 93.06 % | +0.15 points |
| mAP@[0.5:0.95], objects from 1/4 to 1/2 | 93.73 % | 93.36 % | -0.37 points |
| mAP@[0.5:0.95], objects of half the image side and above | 85.01 % | 85.42 % | +0.41 points |
| Mean keypoint error | 1.16 pixels | 1.22 pixels | +0.06 pixels |

- **128 is kept, narrowly:** the exact gap, 0.225 points, is just above the 0.197 points between the two launches of 128, so the rule does not call it a tie. Two launches per value cannot settle a gap this small with certainty.
- **64 learns more slowly:** it is behind by 2.02 points at 3,500, then by 0.22 at 10,000. A longer training may close the gap.
- **64 saves little:** 4.50 million parameters instead of 4.56, and 16.9 GiB on the GPU for a training instead of 17.6 GiB.

![Keypoint detection, stage 5: Head Hidden Width](figures/keypoint_detection/stage_5_head_hidden_width.png)

### Settings Kept

For a later training to start from the result of the benchmark, these are the settings of `run_13` and `run_14`, which raise the Test_EMA OKS mAP@[0.5:0.95] from 92.08 % (stage 0) to 95.54 %. Since 2026-12-30 `configuration_example.yaml` and `configuration_synthetic_shapes.yaml` hold the kept `heatmap_sigma` and tag loss weights, by the user's choice; they were measured on the synthetic shapes only, not on persons:

| Setting | Stage 0 | Kept | Stage |
|---|---|---|---|
| `learning_rate` | 1e-3 | 1e-3 | 1 |
| `KeypointHead.inference` | `keypoint_threshold` 0.1, `tag_threshold` 1.0 | the same | 0b |
| `KeypointHead.heatmap_sigma` | 2 cells | 1.5 cells (a tie, the user's choice) | 2 |
| `KeypointHead.tag_pull_weight`, `tag_push_weight` | 0.1, 0.1 | 1.0, 1.0 | 3, 3b |
| `KeypointHead.higher_resolution` | True | True | 4 |
| `KeypointHead.hidden_width` | 128 | 128 | 5 |

## Launches

To follow which launch of a pair has run, every launch is listed with its folder in `hyperparameter_experiments/keypoint_detection`:

| Launch | Stage | Configuration | Started | Notes |
|---|---|---|---|---|
| `run_1` | 0, A | `run-1.yaml` | 2026-12-21 22:37 | Launched alone, as the user asked; finished on 2026-12-22 at 09:19, after 10 h 42 min (about 2.8 seconds per iteration and 9 minutes per evaluated checkpoint, other trainings sharing the GPU). At 10,000: OKS mAP@[0.5:0.95] 91.91 % with the averaged weights (its score) and 90.77 % with the trained ones, mAP@0.95 79.19 %, PCK@0.05 96.03 %, mean keypoint error 2.68 pixels with the averaged weights |
| `run_2` | 0, B | `run-2.yaml` (the settings of `run-1.yaml`, without the per-class report) | 2026-12-22 15:27 | Launched once another program had left the GPU; finished on 2026-12-22 at 23:03, after 7 h 36 min (about 2 seconds per iteration, one other training sharing the GPU) |
| `run_3` | 1, 5e-4 A | `run-3.yaml` | 2026-12-23 00:06 | `run_3` to `run_6` trained one after the other by `launch_stage.sh` of the launch folder, about 7 h 35 min each, one other training sharing the GPU |
| `run_4` | 1, 5e-4 B | `run-4.yaml` | 2026-12-23 07:33 | Finished at 15:10 |
| `run_5` | 1, 2e-3 A | `run-5.yaml` | 2026-12-23 15:11 | Finished at 22:46 |
| `run_6` | 1, 2e-3 B | `run-6.yaml` | 2026-12-23 22:47 | Finished on 2026-12-24 at 06:26 |
| `run_7` | 2, sigma 1.5 A | `run-7.yaml` | 2026-12-24 06:37 | `run_7` to `run_10` trained one after the other by `launch_stage.sh`, about 7 h 30 min each and 6 h 36 min for the last; finished at 14:09 |
| `run_8` | 2, sigma 1.5 B | `run-8.yaml` | 2026-12-24 14:09 | Finished at 21:34 |
| `run_9` | 2, sigma 3 A | `run-9.yaml` | 2026-12-24 21:35 | Finished on 2026-12-25 at 05:00 |
| `run_10` | 2, sigma 3 B | `run-10.yaml` | 2026-12-25 05:00 | Finished at 11:36 |
| `run_11` | 3, tag weights 0.5 A | `run-11.yaml` (the settings of `run-7.yaml` with both tag weights at 0.5) | 2026-12-27 00:08 | Trained at the same time as `run_12`, by the user's choice, one other training sharing the GPU; 68 GiB of memory available beside it; finished at 11:30, after 11 h 22 min |
| `run_12` | 3, tag weights 0.5 B | `run-12.yaml` | 2026-12-27 00:18 | Started 10 minutes after `run_11` so that their evaluations, which take the most memory, do not overlap; at least 28.5 GiB stayed available through their first evaluations; finished at 11:46 |
| `run_13` | 3b, tag weights 1.0 A | `run-13.yaml` (the settings of `run-11.yaml` with both tag weights at 1.0) | 2026-12-27 22:08 | Trained at the same time as `run_14`; the other training of the GPU was stopped a few minutes after the start; finished on 2026-12-28 at 06:49, after 8 h 41 min |
| `run_14` | 3b, tag weights 1.0 B | `run-14.yaml` | 2026-12-27 22:18 | Started 10 minutes after `run_13`; finished on 2026-12-28 at 07:00 |
| `run_15` | 4, branch off A | `run-15.yaml` (the settings of `run-13.yaml` with `higher_resolution: False`) | 2026-12-28 11:29 | Trained at the same time as `run_16`, a model server using the GPU beside them; finished at 16:47 |
| `run_16` | 4, branch off B | `run-16.yaml` | 2026-12-28 11:30 | Trained at the same time as `run_15`; finished at 16:49 |
| `run_17` | 5, width 64 A | `run-17.yaml` (the settings of `run-13.yaml` with `hidden_width: 64`) | 2026-12-29 12:56 | `run_17` and `run_18` trained one after the other by `launch_stage.sh`, one other training sharing the GPU; finished at 21:50, after 8 h 54 min |
| `run_18` | 5, width 64 B | `run-18.yaml` | 2026-12-29 21:50 | Finished on 2026-12-30 at 08:19, after 10 h 29 min |

## Not Planned

In case a later benchmark wants them, these were left out:

- The HRNet width: fixed at 16 by the channel cap of the user (branches 16 to 128).
- The HRNet depth: part of the architecture agreed before stage 0.
- The left-right and up-down flips: the code moves keypoints without renaming them (Fixed Settings), and renaming them would need the left and right keypoints of every shape, which neither the code nor the dataset describes.
- Another image size: it would change the images seen and the time of a pair together.
- A top-down model (detector then one keypoint head per box): another architecture, not a hyperparameter of this one.
- Sub-pixel decoding of the heatmap peaks: already in the code, every peak moved within its cell by a parabola fitted to the log-heatmap at the peak and its two neighbours on each axis (`compute_peak_offsets` of `vision_training/models/keypoints/keypoint_detector.py`).
