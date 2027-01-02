# Self-Supervised Experiment Plan

- **Configurations:** `vision_training/configurations/self_supervised/run-<n>.yaml`, one per launch, git-ignored; `run-1.yaml` to `run-4.yaml` (stage 0) were written on 2026-12-24 from `configuration_example.yaml`, with the backbone chosen for the comparison
- **Dataset:** ImageNet-100, `${DATA_ROOT}/classifier_data/imagenet-100`: 100 classes of ImageNet-1k, 125,689 training, 1,000 validation and 5,000 test images, written on 2026-12-24
- **Launch folders:** `hyperparameter_experiments/self_supervised/run_<n>` at the repository root
- **Status (2027-01-02):** the first launch of each method is finished: a linear probe of 43.18 % for LeJEPA (`run_2`) and 30.28 % for DINO (`run_1`) ([Results](#results)). The second launches started on 2027-01-02, on the user's go: `run_4` (LeJEPA) is running, then come its two linear probes, `run_3` (DINO) and its two probes ([Launches](#launches)). JEM was chosen on 2026-12-28 as the next method to add to the comparison ([Stages](#stages)); it is not implemented

## Table Of Content
- [Strategy](#strategy)
- [The Dataset](#the-dataset)
- [Fixed Settings](#fixed-settings)
- [Before Stage 0](#before-stage-0)
  - [The Backbone](#the-backbone)
- [Starting Values](#starting-values)
- [Stages](#stages)
- [Scores](#scores)
  - [Linear Probe](#linear-probe)
  - [Few Labels](#few-labels)
  - [Dense Tasks](#dense-tasks)
  - [During A Launch](#during-a-launch)
  - [Time](#time)
- [Launches](#launches)
- [Results](#results)
- [To Test Later](#to-test-later)
- [Not Planned](#not-planned)

## Strategy

So that the comparison says something about DINO and LeJEPA and not about their settings, it follows the method of the other benchmarks:

- both methods train the same backbone on the same images, with the same views, batch size, number of iterations, optimizer and schedule; only `ProjectionHead.method`, the head of the method and its own block differ;
- each method gets the same number of launches to tune its settings (stage 1);
- every value is trained twice, A and B, without random seed;
- the score of a value is the test accuracy of its linear probe ([Linear Probe](#linear-probe)), averaged over its two launches;
- a gap smaller than the larger gap between the two launches of either value is a tie. A tie between two values of a method keeps the earlier value. A tie between the methods keeps the faster one;
- the losses of the two methods are never compared: they are different losses;
- every launch is gathered in `hyperparameter_experiments/self_supervised/results.csv` by `uv run python -m scripts.evaluation.collect_experiment_results --task self_supervised` (k-NN accuracy at every checkpoint, trained and averaged weights, a mean row per pair). When a stage is recorded here, the file is copied next to this plan as `results.csv`;
- no stage starts before the user says so.

## The Dataset

In order to write the dataset again, on this machine or another one, these commands cut it from the ImageNet-1k manifests. No image is copied: the `data` of every split is a link to the images of ImageNet-1k, and nothing is written in the ImageNet-1k folder.

```bash
# ImageNet-100: the three splits of the 100 classes
uv run python -m scripts.data.create_classification_dataset_subset --source_dataset_folder "<DATA_ROOT>/classifier_data/imagenet-1k/manifests" --output_dataset_folder "<DATA_ROOT>/classifier_data/imagenet-100" --class_names_file documentation/architecture_benchmarking/self_supervised/imagenet_100_classes.txt

# Its training split with 1 % of the labels
uv run python -m scripts.data.create_classification_dataset_subset --source_dataset_folder "<DATA_ROOT>/classifier_data/imagenet-100" --output_dataset_folder "<DATA_ROOT>/classifier_data/imagenet-100-labels-1-percent" --splits train --sample_fraction 0.01

# Its training split with 10 % of the labels
uv run python -m scripts.data.create_classification_dataset_subset --source_dataset_folder "<DATA_ROOT>/classifier_data/imagenet-100" --output_dataset_folder "<DATA_ROOT>/classifier_data/imagenet-100-labels-10-percent" --splits train --sample_fraction 0.1
```

| Folder | Split | Images | Images per class |
|---|---|---|---|
| `imagenet-100` | `train` | 125,689 | 744 to 1,290 |
| `imagenet-100` | `validation` | 1,000 | 10 |
| `imagenet-100` | `test` | 5,000 | 50 |
| `imagenet-100-labels-1-percent` | `train` | 1,264 | 7 to 13 |
| `imagenet-100-labels-10-percent` | `train` | 12,569 | 74 to 129 |

- **Classes:** the 100 WordNet identifiers of `imagenet_100_classes.txt`, the list of the paper "Contrastive Multiview Coding" (Tian et al., 2020), also the list of the solo-learn library. All 100 are classes of the ImageNet-1k on disk.
- **Splits:** those of the ImageNet-1k on disk. The test split is the 50 official validation images of every class. The validation split is 10 training images per class, held out, so the training split has 125,689 images where the published ImageNet-100 has 126,689.
- **Labels:** the categories are numbered again from 1 to 100, in the order of ImageNet-1k, and `label_mapping.json` gives the class indices 0 to 99. Every sample keeps its identifier and file name of ImageNet-1k.
- **Few labels:** every class keeps 1 % or 10 % of its own training images, drawn once with the seed 0.
- **Checked on 2026-12-24:** every file of the five manifests exists, every sample is in the folder of its class, the ImageNet-1k manifests have the same SHA-256 before and after, and the three splits load through `ClassificationDataset` as a self-supervised launch reads them (100 classes, no sample without class).

## Fixed Settings

For both methods to see the same data and be judged the same way, these settings are the same in every launch, unless a stage changes one of them:

- `batch_size` 256 images of 256 pixels (`Data.image_settings.size`, aspect ratio kept): 491 iterations for one pass over the training images;
- the views of `configuration_example.yaml`: 2 global views of 256 pixels and 8 local views of 96 pixels per image, with its augmentation types and probabilities;
- AdamW with a weight decay of 0.04, a linear warm-up over the first tenth of the iterations, then a cosine down to a hundredth of the learning rate at the last iteration;
- a moving average of the weights with a decay of 0.994. It is the teacher of DINO. LeJEPA does not read it, and it is evaluated for both methods (`Test_EMA`);
- one checkpoint and test evaluation every tenth of the iterations (`weight_saving_iterations`), no validation batch (`validation_iteration_ratio` 0);
- the k-NN evaluation with 20 neighbours among 100 training images per class (`number_reference_images_per_class`), 10,000 reference images in all, the same at every evaluation;
- each method keeps the head of its paper: `[2048, 2048, 256]` without normalization and 4,096 prototypes for DINO, `[2048, 2048, 128]` with batch normalization for LeJEPA;
- the Gram anchoring of DINO off.

## Before Stage 0

One choice is made with the user before the first launch.

### The Backbone

So that the linear probe has room to separate 100 classes, the comparison trains the third backbone of this table, chosen by the user on 2026-12-24. DINO needs attention blocks, so it is a hybrid backbone for both methods. The parameters were counted on the CPU on 2026-12-24:

| `Backbone.convolutions`, attention from block 4 | Backbone parameters | Representation |
|---|---|---|
| `1x64.2x64.2x64.4x64.5x64.5x64` (the backbone of `configuration_example.yaml`) | 0.87 M | 64 values |
| `1x64.2x64.2x64.4x128.5x128.5x128` | 2.96 M | 128 values |
| **`1x32.2x32.2x64.4x128.5x256.5x256`** (chosen, in `run-1.yaml` to `run-4.yaml`) | 8.83 M | 256 values |
| `1x64.2x64.2x64.4x128.5x256.5x256` | 8.91 M | 256 values |

- **Why this one:** the linear probe reads the representation only. With 64 values for 100 classes, the first backbone may hide a gap between the methods that a wider one shows. The chosen one gives 256 values and keeps its first blocks light, at 32 channels.
- **Heads:** with the chosen backbone, the two heads of DINO hold 6.30 M parameters each and the head of LeJEPA 4.99 M. They are dropped after the training.
- **Published numbers:** the papers train a ResNet-50 with a representation of 2,048 values for 400 passes (83.93 % for LeJEPA, Table 4 of its paper). They are not a target for these backbones.
- **Memory and speed, alone on the GPU at the batch of 256:** DINO takes 51.2 GiB and trains 44 images per second, 16 h 30 for 10,000 iterations with the evaluations. LeJEPA takes 51.0 GiB and trains 51 images per second, about 14 hours. Two launches never fit at once with 25 GB left.

## Starting Values

`run-1.yaml` (DINO) and `run-2.yaml` (LeJEPA) take the values of `configuration_example.yaml` with the fixed settings above and the chosen backbone. `run-3.yaml` and `run-4.yaml` are their second launches. All four pass `check_configuration --check_paths`.

| Parameter | DINO (`run-1.yaml`, `run-3.yaml`) | LeJEPA (`run-2.yaml`, `run-4.yaml`) |
|---|---|---|
| `ProjectionHead.method` | `"dino"` | `"lejepa"` |
| `number_iterations` | 10,000 (20 passes) | 10,000 |
| `learning_rate` | 5e-4 | 5e-4 |
| `warmup_iterations`, `decay_iterations` | 1,000, 9,000 | 1,000, 9,000 |
| `ProjectionHead.fully_connected` | `[2048, 2048, 256]` | `[2048, 2048, 128]` |
| `ProjectionHead.fully_connected_normalization` | `"none"` | `"batch"` |
| Settings of the method | `number_prototypes` 4,096, `teacher_temperature_warmup_iterations` 3,000, `prototype_freeze_iterations` 500 | `regularization_weight` 0.05 |
| Run name | `SSL_IN-KAR-256_SE-RES-ATT4-BN-B1x32.2x32.2x64.4x128.5x256.5x256_PAVG.2048.2048.256_DINO-K4096-L8x96_ADAMW-WD4e-2` | `SSL_IN-KAR-256_SE-RES-ATT4-BN-B1x32.2x32.2x64.4x128.5x256.5x256_PAVG.2048.2048.128-PBN_LEJEPA-W0.05-L8x96_ADAMW-WD4e-2` |

The two schedule settings of DINO follow the length of the launch: the teacher temperature warms up over the first three tenths of the iterations and the prototypes stay at their starting weights for about one pass. `configuration_example.yaml` sets 30,000 and 1,000 for a run of 100,000 iterations and more, which a launch of 10,000 would never leave.

## Stages

To see the order and the reason of every stage at once, the table lists them. Each value is one pair of launches per method:

| Stage | Short name | What runs, and what it gives |
|---|---|---|
| 0 | Speed, memory and reference | The four launches of the starting values, `run_1` (DINO) first and alone, their console giving the speed. It gives the time and the memory of a launch of each method, whether two fit at once with 25 GB left, the gap between two launches of the same settings and the first probe scores. The number of iterations of stage 2 is set from its speed. |
| 1 | Settings of each method | The learning rate first: 5e-4 against 2.5e-4 and 1e-3. Then the setting of each method: `regularization_weight` 0.05 against 0.02 and 0.1 for LeJEPA, `number_prototypes` 4,096 against 1,024 and 16,384 for DINO. 4 challenger pairs per method, 16 launches of 10,000 iterations. Each method keeps its best values. |
| 2 | Long runs | 2 launches per method with its best values, on 300 classes of ImageNet-1k instead of 100 (about 381,000 images, the 100 classes of ImageNet-100 among them, so that the probes stay the same), chosen by the user on 2026-12-25. 49,100 iterations are about 33 passes, unless stage 0 shows that it takes too long. The dataset is written before this stage. One supervised classification run of the same backbone, from random weights, gives the accuracy that labels reach. This stage is the comparison itself. |
| 3 | Transfer | From the backbone of every long run and from random weights: the trainings with 1 % and 10 % of the labels, then one dense task. It shows what the pre-training is for. |

After stage 3, the method that wins becomes the one to train on a larger dataset. JEM, a method trained on the patches only, is the next one to add to this comparison, in place of I-JEPA (user's choice of 2026-12-28). It is not implemented, and its start waits for the user's word ([improving_grade.md, section 7](../../improving_grade.md#jem-as-a-second-step)).

## Scores

So that every launch is judged the same way, the scores are these, in the order they decide.

### Linear Probe

If one wishes to know what a backbone has learned without changing it, a linear probe trains one layer on top of it. It is a classification launch and needs no new code. This was checked on the CPU on 2026-12-24 with a small LeJEPA run.

| Setting | Value |
|---|---|
| `task` | `"classification"`, on the three splits of `imagenet-100` |
| `Backbone` | the backbone of the self-supervised launch, with `pretrained.experiment_folder` its run folder and `pretrained.freeze` True |
| `ClassificationHead` | `global_pooling` "average", `fully_connected` `[]`, `fully_connected_normalization` "none", `dropout_rate` 0.0, `class_weighting` "none" |
| Training | 4,910 iterations (10 passes) at a batch of 256, Adam at 1e-3, the random crop and the left-right flip only |
| Weights read | the averaged weights of the launch when the probe sets `Optimization.exponential_moving_average.activated` True, its trained weights when False |

- **Two probes per launch:** one on the averaged weights (the teacher, for DINO) and one on the trained weights. Both run names are the same, so each probe gets its own `experiment_folder`.
- **Score of a probe:** the test accuracy of its `Test` evaluation at the last iteration, over the 5,000 test images.
- **Score of a launch:** the better of its two probes. Both are reported.
- **Check at stage 0:** on `run_1`, the test accuracy of the probe still rises by about 0.3 points per pass over its last passes. Every launch is compared at the same 10 passes, so the probe keeps this length.
- **Launch files:** `vision_training/configurations/classification/run-probe-<n>-averaged.yaml` and `run-probe-<n>-trained.yaml`, git-ignored, their runs in `hyperparameter_experiments/self_supervised_probes`. Two probes run at once, in about one hour.

### Few Labels

Suppose labels are scarce: the whole network is trained, not frozen, from each backbone on `imagenet-100-labels-1-percent` (1,264 images) and on `imagenet-100-labels-10-percent` (12,569 images), with the validation and test splits of `imagenet-100`. The same training from random weights gives the gain of each pre-training. Stage 3 only.

### Dense Tasks

Should the whole-image scores tie, a dense task separates the methods. LeJEPA has no loss on the patches while DINO has iBOT, so DINO may win there. The task and its dataset are chosen with the user before stage 3.

### During A Launch

To follow a launch before its probes exist, every checkpoint gives the k-NN accuracy and the effective rank of `Test` and `Test_EMA`. They do not decide a stage. A k-NN accuracy that stops rising or an effective rank that falls stops a launch early.

### Time

Every score is given by iterations and by hours. DINO also runs its teacher on the global views, so a LeJEPA step should be faster; stage 0 measures it.

## Launches

To follow which launch has run, every launch is listed with its folder in `hyperparameter_experiments/self_supervised`:

| Launch | Stage | Configuration | Started | Notes |
|---|---|---|---|---|
| `run_1` | 0, DINO A | `run-1.yaml` | 2026-12-25 13:36 | Finished in 16 h 30, sharing the GPU with another training for its first minutes |
| `run_2` | 0, LeJEPA A | `run-2.yaml` | 2026-12-26 08:32 | Finished in 14 h 30, sharing the GPU with other trainings for part of it |
| `run_3` | 0, DINO B | `run-3.yaml` | not yet | The settings of `run-1.yaml`; it follows the probes of `run_4` |
| `run_4` | 0, LeJEPA B | `run-4.yaml` | 2027-01-02 18:26 | Running. The settings of `run-2.yaml`; an ImageNet training shares the GPU at its start, 31 images per second instead of 51 |

In case the second launches are compared with the first ones, these points were checked on 2027-01-02 with the code of `main`:

- **Launch files:** `run-3.yaml` and `run-4.yaml` are valid and give the run names of `run_1` and `run_2`. They differ from `run-1.yaml` and `run-2.yaml` by their `experiment_folder` only.
- **Code:** the self-supervised trainer, losses, model and views have not changed since the first launches. The base trainer and the loaders have, for the knowledge distillation. Their tests pass, and two iterations of `run-4.yaml` and of a probe of `run_1` ran on the CPU at a small batch.
- **Probes:** `run-probe-3-averaged.yaml`, `run-probe-3-trained.yaml` and the two of `run_4` are written from those of `run_1` and `run_2`, with the folders of the new launches.
- **Time:** one launch takes about 51 GiB, so the two run one after the other: about 33 hours with their probes alone on the GPU, more while another training shares it.

## Results

To judge a launch, compare it with the same backbone untrained: its k-NN accuracy was measured on 2026-12-25, with a learning rate close to zero.

| Launch | k-NN, averaged weights | k-NN, trained weights | Effective rank, averaged weights | Linear probe, averaged weights | Linear probe, trained weights |
|---|---|---|---|---|---|
| Untrained | 6.64 % | 6.22 % | 11 | not measured | not measured |
| `run_1` (DINO) | 17.12 % | 17.32 % | 212 | **30.28 %** | 30.12 % |
| `run_2` (LeJEPA) | 30.52 % | 30.30 % | 85 | **43.18 %** | 42.78 % |

- **LeJEPA is ahead by 12.90 points on the linear probe**, with one launch of each method. The gap between two launches of the same settings is not measured yet: `run_3` and `run_4` give it.
- **LeJEPA is ahead at every evaluation:** the k-NN accuracy of its averaged weights passes the final score of DINO (17.12 %) by iteration 3,000 (19.20 %).
- **No collapse:** between iterations 1,000 and 10,000 the effective rank grows from 137 to 212 of 256 values for DINO, and from 49 to 85 for LeJEPA.
- **End of the launches:** the k-NN accuracy of DINO still rises at the last evaluation. That of LeJEPA levels off (30.66 % at iteration 9,000, 30.52 % at 10,000), where the learning rate is almost at its lowest value. The 20 passes of a stage 0 launch are short.

## To Test Later

Should you wonder whether its image token costs DINO part of its score: today that token is the average of the final feature map, where a vision transformer reads a class token. On 2026-12-29 the user asked to test two class tokens later. Neither is implemented, and no launch starts before the user says so.

| Version | The image token | What it adds |
|---|---|---|
| Pooled map (today, `run_1` and `run_3`) | The average of the positions of the final feature map, 64 for a view of 256 pixels | Nothing |
| Learned class token | A learned vector added to the tokens at the first attention block, and read after the last one | One learned vector |
| Class token from the average | The same extra token, started for each image as the average of the tokens that enter the first attention block | No parameter |

- **Why it may help:** with the pooled map, the image loss pulls on every patch token equally, which can make the patches of an image alike. A class token gives the image-level information a place of its own, and DINO was written for one.
- **In the backbone:** the extra token follows the tokens of the map through the attention layers of every attention block. It has no position on the map, so it skips the position convolution and the 2x2 max pooling, and it takes the 1x1 convolution of a block that changes the channel count. The other tasks read the map and leave the token out.
- **Launches:** DINO first, 2 launches per version with the settings of `run_1`, about 70 hours with their probes. They come after the second launches of stage 0, which give the gap between two launches that a version has to beat. LeJEPA can read the same token afterwards.
- **Scores:** the linear probe first, then the patch similarity images of the evaluation, since the patch tokens are where the versions should differ.

## Not Planned

In case a later comparison wants them, these were left out:

- I-JEPA, replaced by JEM as the next method on 2026-12-28, and the other parts of the table "Left Out Of The JEPA Plan" of [improving_grade.md, section 7](../../improving_grade.md#left-out-of-the-jepa-plan).
- The Gram anchoring of DINO: it starts late in a long run (`start_iteration` 100,000 in `configuration_example.yaml`), after these launches end.
- A backbone of convolution blocks only: LeJEPA trains one, DINO does not, so it would not compare the methods.
- The same head for both methods: the head is part of each method.
- Another image size or another number of views: they would change the images seen and the time of a launch together.
- ImageNet-1k: ten times the cost. It comes after this comparison, for the method that wins.
