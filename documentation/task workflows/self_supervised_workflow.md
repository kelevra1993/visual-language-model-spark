# Self-Supervised Workflow

This document follows one self-supervised run from `main()` to the evaluation of a checkpoint: which function runs when, what it receives and what it returns. The **Call Tree Overview** gives the whole run on one page. Each stage then has one step per function, with a short explanation and a **real** output. The steps shared by every task are explained in `classification_workflow.md`. Here they keep a short note; the steps specific to this task (the global and local views, the hidden patches, the targets of the teacher, the DINO, iBOT and KoLeo losses, the optimizer step, the k-NN evaluation, the effective rank) are explained in full.

The examples come from real runs on the CPU, made on 2026-12-22:
- **Stages 1 and 2**: `vision_training/configurations/self_supervised/configuration_synthetic_shapes.yaml` (35 shape classes, 256 pixel images, batch size 128), run folder in a temporary folder.
- **Stages 3, 4 and 5**: the same configuration shortened to 128 pixel images, local views of 64 pixels, batch size 8, 12 iterations, a checkpoint every 6 (an intermediate one every 3), a console summary every 4, a validation batch every 10, no learning rate warm-up, the first 1000 test images, MLflow on, seeded with 0. Stage 5 evaluates on the first 200 test images. After 12 iterations nothing is learned yet, so the metrics are poor on purpose.
- **Gram anchoring**: a 64 pixel run of 2,000 images, resumed twice ([Gram Anchoring](#gram-anchoring)).
- **LeJEPA**: a 64 pixel run of 16 images and 6 iterations on the CPU, made on 2026-12-24 ([LeJEPA Runs](#lejepa-runs)).

## Read This First

The self-supervised task (`task: "self_supervised"`, run name code `SSL`) trains the backbone without labels, with the method of `ProjectionHead.method`. This document follows a DINO run (`method: "dino"`); what a LeJEPA run changes is in [LeJEPA Runs](#lejepa-runs). Every image gives two global views and `number_local_views` smaller local views, drawn by `Data.data_augmentation` (with the hard-coded `SELF_SUPERVISED_AUGMENTATION_STRENGTHS`). The **teacher**, the moving average of the weights, scores the whole global views against the prototypes of its two heads. The **student**, the trained model, sees the global views with some patches hidden and the local views. It learns to give the scores of the teacher: for the image (the two DINO losses) and for the hidden patches (the iBOT loss). The KoLeo loss spreads the images of a batch apart. The labels are read only by the test evaluation: a k-nearest neighbour classification of the test images among a fixed sample of training images, next to the effective rank that watches the collapse.

Choose it to pre-train the backbone on images too many to label, then load it into any task with `Backbone.pretrained` (the two heads are dropped). The new backbone needs the same `attention_starting_block`, or convolution blocks only: it then takes the convolution blocks of the run. Choose CLS when the images are labelled. The task reuses the dataset, loaders and metrics code of CLS. The exported encoder (`image_encoder`) returns L2-normalized representations for similarity searches. The method, its settings and its launch requirements are explained in the [tasks reference](../reference/tasks_reference.md#self-supervised-learning-ssl), its design in [section 6 of improving_grade.md](../improving_grade.md#6-dino-self-supervised-method).

### The Task At A Glance

To find your way in the stages below, this block follows one image from its manifest to its views, the losses, the k-NN evaluation and the export.

```text
<split>/labels.json  {"id": 1, "file_name": "train_000000.png", "category_id": 26}   label_mapping.json {"1": 0, ..}
<split>/data/train_000000.png (512 px) ─► ClassificationDataset(keep_unlabelled_samples=True): read_image, resize 256
   sample {images [3, 256, 256] uint8, labels: class index or -100 (read by the evaluation only), sample_identifiers,
           image_windows [4] float32: the image inside the letterbox bars, [0, 0, 256, 256] for a square image}
DataLoader (batch 128, drop_last for train and validation) ─► prepare_batch: images [128, 3, 256, 256] float32
forward_pass ─► draw_views (float32, autocast off): every activated type drawn per image and per view,
   crops inside the image window
   create_views: 2 global views per image, crops of 32 % to 100 % of the area ─► [256, 3, 256, 256]
      random_solarize and random_black_out on the second global view only
   create_local_views: 8 local views per image, crops of 5 % to 32 %, resized to 96 pixels ─► [1024, 3, 96, 96]
draw_token_masks: [256, 8, 8] masks, half of the global views hiding 10 % to 50 % of their 64 positions, in blocks
teacher = the averaged model, in evaluation mode, without gradient: compute_teacher_targets on the whole global views
   Backbone: InputNormalizer x / 255 - 0.5, 3 ConvolutionBlocks, 3 AttentionBlocks ─► [256, 128, 8, 8]
   ─► image tokens [256, 128] (global_pooling average) and patch tokens [256, 64, 128]
   ─► dino_head on the image tokens, ibot_head on the hidden patch tokens: Linear 1024, 1024, 256, L2 normalization,
      4096 prototypes
   ─► Sinkhorn-Knopp at the teacher temperature (0.04 to 0.07): image_targets [2, 128, 4096], patch_targets [M, 4096]
student = the trained model: compute_dino_losses
   masked global views (mask token at the first attention block) ─► image tokens [256, 128], patch tokens [256, 64, 128]
   local views ─► image tokens [1024, 128]
   dino_global_loss: every global view gives the targets of the other one
   dino_local_loss:  every local view gives the targets of both global views
   ibot_loss:        the M hidden patch tokens give their targets
   koleo_loss:       the image tokens of each global view pushed away from their nearest neighbour of the batch
total_loss = 1/9 dino_global_loss + 8/9 dino_local_loss + 1.0 ibot_loss + 0.2 koleo_loss   (compute_dino_loss_weights)
batch metrics: the four losses and image_token_standard_deviation
   ─► TensorBoard Train every iteration, Validation every 5 (validation_iteration_ratio), console every 10
optimizer step: gradient norm of the backbone and of each head clipped to 3.0, prototypes kept at their starting
   values for 1000 iterations, then the teacher moved towards the student (decay 0.994)
every weight_saving_iterations: test images encoded without views ─► representations [50000, 128] kept on the CPU
   ─► reference training images (50 per class at most, fixed) encoded with the same weights
   ─► k-NN of the labelled test images among them (20 neighbours, weights exp(cosine / 0.07)): k-NN Accuracy,
      Balanced Accuracy, Macro F1, per class precision, recall with its 95 % interval, F1; Effective Rank,
      Representation Standard Deviation
   ─► Results.txt block, Tensorboard/Test, Evaluation/Iteration_<n>/ (class_metrics.csv, Samples/)
   ─► the same for the teacher: Tensorboard/Test_EMA, Evaluation/Iteration_<n>/EMA/
export: InferenceEncoder (image_encoder), images [B, 3, 256, 256] ─► representations [B, 128], L2-normalized
transfer: Backbone.pretrained of any task loads the backbone; the two heads are dropped
```

### Files To Know

Should you need to change one part of the task, this table gives the file holding it and the functions to read first.

| Role | File | Main functions or classes |
|---|---|---|
| Trainer | `vision_training/trainers/self_supervised_trainer.py` | `SelfSupervisedTrainer`: `build_reference_dataloader`, `run_training_step`, `forward_pass`, `apply_optimizer_step`, `predict_batch`, `compute_nearest_neighbour_results`, `compute_evaluation_results`, `build_sample_image` |
| Shared training loop | `vision_training/trainers/base_trainer.py` | `BaseTrainer`: `run_training_iterations`, `run_model_iteration`, `run_test_evaluation` |
| Dataset and loaders | `vision_training/data/classification/classification_dataset.py`, `vision_training/data/loaders.py` | `ClassificationDataset(keep_unlabelled_samples=True)`, `get_classification_dataloaders(self_supervised=True)` |
| Views | `vision_training/data/augmentations.py` | `DataAugmenter.create_views`, `DataAugmenter.create_local_views`, `SELF_SUPERVISED_AUGMENTATION_STRENGTHS`, `SECOND_VIEW_ONLY_TYPES`, `MULTI_CROP_GLOBAL_AREA_RANGE`, `MULTI_CROP_LOCAL_AREA_RANGE` |
| Model and heads | `vision_training/models/self_supervised/self_supervised_model.py`, `vision_training/models/self_supervised/prototype_head.py` | `SelfSupervisedModel` (`represent`, `compute_tokens`, `compute_teacher_targets`, `compute_dino_losses`, `forward`), `PrototypeHead` |
| Masks and schedules | `vision_training/data/token_masks.py`, `vision_training/trainers/dino_schedules.py` | `draw_token_masks`, `compute_teacher_temperature`, `compute_dino_loss_weights`, `compute_ramped_weight`, `count_gram_teacher_updates` |
| Losses | `vision_training/losses/self_supervised_losses.py` | `compute_sinkhorn_knopp_targets`, `compute_dino_loss`, `compute_ibot_loss`, `compute_koleo_loss`, `compute_gram_loss`, `compute_embedding_standard_deviation` |
| Metrics | `vision_training/evaluation/self_supervised/representation_metrics.py`, `vision_training/evaluation/recall_intervals.py` | `select_reference_samples`, `compute_nearest_neighbour_predictions`, `compute_effective_rank`, `compute_clopper_pearson_intervals` |
| Configuration checks, run name | `vision_training/configuration_processing/self_supervised_checks.py`, `vision_training/configuration_processing/run_name.py` | `check_self_supervised_configuration`, `check_projection_head_configuration`, `check_dino_method_configuration`, `check_lejepa_method_configuration`, `check_gram_anchoring_configuration`, `build_self_supervised_sections` |
| Synthetic data | `vision_training/data/synthetic/create_synthetic_dataset.py` | `create_synthetic_dataset`, `build_classification_labels` |
| Export | `vision_training/models/self_supervised/inference_encoder.py`, `vision_training/deployment/export_model.py`, `vision_training/deployment/export_size_estimates.py` | `InferenceEncoder` (model `image_encoder`, input `images`, output `representations`), `export_experiment`, `estimate_export_sizes` |
| Standalone evaluation | `scripts/evaluation/evaluate_checkpoint.py`, `vision_training/evaluation/checkpoint_evaluation.py` | `evaluate_checkpoints`, `summarise_checkpoint_evaluations` |

### Run It

In order to train and evaluate the task on the synthetic shapes from scratch, run these commands from the repository root, once `.env` gives `DATA_ROOT` and `EXPERIMENTS_ROOT`.

```bash
# Create the synthetic dataset of configuration_synthetic_shapes.yaml (500,000 / 50,000 / 50,000 images of 512 pixels)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=classification

# Train: the folders of the configuration come from DATA_ROOT and EXPERIMENTS_ROOT of .env
uv run python -m vision_training.main --configuration_path="vision_training/configurations/self_supervised/configuration_synthetic_shapes.yaml"

# Evaluate every checkpoint into <run>/Checkpoint_Evaluation/ (Step 5.1)
uv run python -m scripts.evaluation.evaluate_checkpoint --experiment_folder <run folder> --iteration all
```

With `diagnosis_modes.view_input_images: True`, the training command shows the views of the training images instead (needs a display). The dataset holds 35 classes, so the chance level of the k-NN accuracy is 1/35 = 2.86 %.

### Configuration Keys To Know First

Before changing the synthetic configuration, this table lists the keys that change the views, the losses or the evaluation the most.

| Key | Synthetic value | Effect |
|---|---|---|
| `ProjectionHead.dino.number_prototypes` | `4096` | prototypes scored by both heads (`K4096`); the DINO losses start near ln(4096) = 8.32 |
| `ProjectionHead.dino.number_local_views`, `local_view_size` | `8`, `96` | local views of every image and their side in pixels (`L8x96`); 0 views trains on the global views only |
| `ProjectionHead.dino.teacher_temperature_warmup_iterations` | `30000` | linear warm-up of the teacher temperature, 0.04 to 0.07 |
| `ProjectionHead.dino.prototype_freeze_iterations` | `1000` | first iterations keeping the prototypes of both heads at their starting weights |
| `ProjectionHead.dino.gram_anchoring.activated` | `False` | True adds the Gram loss from `start_iteration` on ([Gram Anchoring](#gram-anchoring)) |
| `ProjectionHead.global_pooling` | `"average"` | the 128-value image token, also the representation of the k-NN and the export (`PAVG`); `"max"` gives `PMAX` |
| `ProjectionHead.fully_connected` | `[1024, 1024, 256]` | hidden layers of both heads, then their bottleneck size (`PAVG.1024.1024.256`) |
| `ProjectionHead.fully_connected_normalization` | `"none"` | `"layer"` gives `PLN`; batch normalization is refused for DINO |
| `ProjectionHead.method` | `"dino"` | `"lejepa"` trains with LeJEPA and its `ProjectionHead.lejepa` block ([LeJEPA Runs](#lejepa-runs)) |
| `Optimization.exponential_moving_average` | `activated: True`, `decay: 0.994` | the teacher; must be on |
| `Backbone.modules.attention_starting_block` | `4` | must be set (`ATT4`): the mask token replaces the hidden tokens at the first attention block |
| `Data.data_augmentation.activated` | `True` | must be True; its global `probability` is ignored |
| `Data.data_augmentation.types.random_crop` | `activated: True, probability: 1.0` | crop of 32 % to 100 % of the image area for a global view, 5 % to 32 % for a local view, aspect ratio x1/2 to x2, drawn inside the image window (never over the letterbox bars); must be on, at probability 1.0 |
| `ExperimentConfiguration.batch_size` | `128` | N images, so 2N = 256 global views and 8N = 1024 local views per step; at least 2 |
| `ExperimentConfiguration.evaluation.number_neighbours` | `20` | k of the k-NN |
| `ExperimentConfiguration.evaluation.number_reference_images_per_class` | `50` | reference training images per class, the same at every evaluation |

### What A Run Writes

If you are looking for an output of a run, this table gives where it is written.

| Output | Contents |
|---|---|
| `Results.txt` | one block per checkpoint and per weights: `k-NN Accuracy` (headline), `k-NN Balanced Accuracy`, `k-NN Macro F1`, `Effective Rank`, `Representation Standard Deviation`, the k-NN note, and with `per_class_report` the tables `Per Class k-NN Metrics` and `Per Class k-NN Recall` (Step 4.12). Without labelled test image, only the two collapse metrics, `Effective Rank` becoming the headline. |
| `Evaluation/Iteration_<n>/` | `class_metrics.csv` (`class_index,class,samples,precision,recall,recall_lower,recall_upper,f1`) and `Samples/<sample>.png` (Step 4.6); `EMA/` holds the same for the teacher. No confusion matrix, threshold, prediction file, curve or error image. |
| `evaluation_curves.png`, `Evaluation/evaluation_summary.csv` | the curve of the headline metric and one row per evaluated iteration |
| `Input_Samples/` | the two global views and the first 2 local views of the first 10 training and validation images, the first 10 test images whole (Step 2.21) |
| `Tensorboard/Train`, `Validation`, `Test`, `Test_EMA` | the losses in the `Loss` section (`Loss/Total`, `Loss/DINO Global`, `Loss/DINO Local`, `Loss/iBOT`, `Loss/KoLeo`), `Image Token Standard Deviation`, `Learning Rate`; in Test and Test_EMA the 5 global metrics as `Test/<name>` (`Test/k-NN Accuracy`), the per-class k-NN scalars as `Test k-NN <Metric>/<class>` and the sample images as `Test Samples/<sample>` |
| `Weights/Iteration_<n>/model_<n>.pt` | the student with its two heads, the optimizer and the teacher, to resume (90 MB for the synthetic configuration); only the backbone initialises other runs |
| MLflow | `test/<metric>`, `test_class/k-NN <Metric>/<class>`, `test/best_k-NN Accuracy` with the tag `best_iteration`, the same under `test_ema` and `test_ema_class`, and the files above |

### Pitfalls

Suppose a self-supervised run behaves unexpectedly: these behaviours are the first to check.

- **A configuration of the older methods is refused.** `ProjectionHead.simclr` and `ProjectionHead.barlow_twins` were removed with SimCLR and Barlow Twins, and `ProjectionHead.method` takes `"dino"` or `"lejepa"` only (Step 1.5). A run trained with them cannot be resumed, evaluated or exported; its backbone still initialises other runs with `Backbone.pretrained`.
- **Both DINO losses start near ln(`number_prototypes`)**, the loss of a student scoring every prototype equally: 8.32 for 4,096 prototypes. They stay near it during the first hundreds of iterations, then fall ([metrics reference](../reference/metrics_reference.md#dino-losses)).
- **Early checkpoints sit at chance.** The evaluation uses the running statistics of the batch normalization of the convolution blocks (momentum 0.1, `BATCH_NORMALIZATION_MOMENTUM`), far from the data after a few iterations, so the test representations are closer to each other than in training mode (Step 4.9).
- **A local view can miss a small object.** Local crops go down to 5 % of the area: on a small shape such a view holds background only, and the loss pulls it towards the image all the same.
- **The augmentations of the views, the batch size, the learning rate and Gram anchoring give no run name token.** Changing only these resumes the previous folder unless `run_name_suffix` is set. The number and size of the local views have a token (`L8x96`).
- **The k-NN only predicts the classes of its reference images.** A test class without labelled training image is never right (yellow note). The reference images are encoded again at every evaluation, once for the student and once for the teacher: 1,750 for the 35 classes of the synthetic configuration.

### Gram Anchoring

Should you turn `ProjectionHead.dino.gram_anchoring.activated` on, these functions join the training step. The Gram teacher is a frozen copy of the backbone of the teacher, kept by the trainer (`self.gram_teacher`).

| Order | Function | What it does |
|---|---|---|
| Step 2.18 | `get_tracked_metrics()` | adds `gram_loss` (`Gram Loss`) after `koleo_loss` |
| Step 3.9 | `get_loss_weights()` → `compute_ramped_weight()` | weights of `gram_loss` and of `dino_local_loss` for the iteration: 0 and 1 up to `start_iteration`, then a cosine over `GRAM_WEIGHT_RAMP_ITERATIONS` towards `weight` and `local_loss_weight` |
| Step 3.12 | `compute_gram_patch_tokens()` | up to `start_iteration`, returns the patch tokens of the teacher of the step; after it, those of the Gram teacher on the whole global views, enlarged by `teacher_resolution_factor` |
| | `build_gram_teacher()` | at iteration `start_iteration` + 1, copies the backbone of the teacher, or reads the one saved at `teacher_iteration` (`read_teacher_backbone_state()`); stops the training (`TrainingStopError`) when the run resumed later without a saved Gram teacher |
| Step 3.15 | `compute_dino_losses()` → `compute_gram_loss()` | `gram_loss` on the `[2N, grid², C]` patch tokens of the masked global views; with a weight of 0 the student tokens are detached (`train_gram_loss=False`) |
| Step 3.19 | `step_optimizer()` → `refresh_gram_teacher()` | after the update of the teacher, copies its backbone into the Gram teacher when `count_gram_teacher_updates()` gives one more refresh |
| Step 3.5 | `get_extra_checkpoint_state()` | adds `gram_teacher_state` (`backbone_state`, `number_updates`) to the checkpoint |
| Step 2.22 | `load_extra_checkpoint_state()` | restores the Gram teacher of the checkpoint, or leaves it out with a note when the anchoring is off or starts later |

**Example output: a 64 pixel run resumed from its checkpoint of iteration 1,150 with `start_iteration: 1150`, `update_interval: 20`, `maximum_updates: 2`, stopped at 1,180 and resumed to 1,210**
```text
compute_ramped_weight() at iterations 1150, 1151, 1210, 1650, 2150
  gram_loss        0.0       0.000005  0.017713  1.0   2.0
  local views      1.0       0.999999  0.995572  0.75  0.5
We Loaded A Model That Was Previously Saved At Iteration 1150
Gram Anchoring Starts : The Gram Teacher Is The Teacher Of Iteration 1150.
Gram Teacher Refreshed From The Teacher Of Iteration 1170 (Refresh 1 Of 2).
We Loaded A Model That Was Previously Saved At Iteration 1180
Gram Teacher Refreshed From The Teacher Of Iteration 1190 (Refresh 2 Of 2).
Moving Average of Train Gram Loss                      :     0.0162
Moving Average of Valid Gram Loss                      :     0.0158
model_001150.pt  3,617,217 bytes  no gram_teacher_state
model_001160.pt  4,119,063 bytes  gram_teacher_state: backbone_state 57 tensors, number_updates 0
model_001180.pt  4,119,063 bytes  gram_teacher_state: backbone_state 57 tensors, number_updates 1
model_001200.pt  4,119,063 bytes  gram_teacher_state: backbone_state 57 tensors, number_updates 2
```
The Gram teacher adds one copy of the backbone to every checkpoint saved after the start, 14 % here.

### LeJEPA Runs

Say you set `ProjectionHead.method: "lejepa"`: the run follows the same stages, with these steps changed. The method and its settings are in the [tasks reference](../reference/tasks_reference.md#self-supervised-learning-ssl).

| Order | Function | What changes |
|---|---|---|
| Step 1.5 | `check_lejepa_method_configuration()` | replaces `check_dino_method_configuration()`: no teacher and no attention block needed, the Gram anchoring refused, `"batch"` normalization accepted |
| Step 2.4 | `build_self_supervised_sections()` | the method tokens are `LEJEPA-W<weight>-L<views>x<size>`, read from the `lejepa` block |
| Step 2.13 | `build_lejepa_head()` | one `ProjectionHead` on the image tokens (`projection_head`); no `dino_head`, `ibot_head` nor `mask_token` |
| Step 2.18 | `get_tracked_metrics()` | `TRACKED_METRICS["lejepa"]`: `Total Loss`, `Prediction Loss`, `SIGReg Loss`, `Image Token Standard Deviation` |
| Step 3.9 | `get_loss_weights()` | `prediction_loss` weighs 1 - `regularization_weight` and `sigreg_loss` weighs `regularization_weight`, at every iteration |
| Step 3.12 | `forward_pass()` | `draw_views()` as for DINO, then `compute_lejepa_losses(direction_seed=self.current_iteration)`; Steps 3.13 and 3.14 (token masks, teacher targets) do not run |
| Step 3.15 | `compute_lejepa_losses()` | the image tokens of the global then of the local views, one pass of the head, then `compute_prediction_loss()` and `compute_sigreg_loss()` on the `[views, images, values]` embeddings |
| Step 3.19 | `apply_optimizer_step()` | the plain optimizer step: no gradient clipping, no prototype to keep unchanged |

Stages 4 and 5 do not change: the evaluation reads the representations only, so the k-NN, the effective rank and the patch similarity images are those of a DINO run. With the moving average of the weights on, it is evaluated too (`Test_EMA`); the method does not read it.

**Example output: the head panel and an interval of a LeJEPA run** (64 pixel images, batch size 4, head `[64, 64, 16]` with batch normalization)
```text
╭───────────────────────────────────────── LeJEPA Head ──────────────────────────────────────────╮
│ Global    Representation                                  Embedding   SIGReg                   │
│ Pooling   Size             Layers         Normalization   Size        Weight    Local Views    │
│ ────────────────────────────────────────────────────────────────────────────────────────────── │
│ average   64               [64, 64, 16]   batch           16          0.05      2 of 32 pixels │
╰────────────────────────────────────────────────────────────────────────────────────────────────╯

|     Iteration: 4    |      Total Images: 16      |     Interval Images: 8    |   Throughput: 8.9 Images Per Second   |
------------------------------------------------------------------------------------------------------------------------
Moving Average of Train Total Loss                     :     0.1401    -0.0082 Best
Moving Average of Valid Total Loss                     :     0.0824    +0.0004
Moving Average of Train Prediction Loss                :     0.0687    -0.0106 Best
Moving Average of Valid Prediction Loss                :     0.0004    +0.0003
Moving Average of Train SIGReg Loss                    :     1.4965    +0.0362
Moving Average of Valid SIGReg Loss                    :     1.6410    +0.0027
Moving Average of Train Image Token Standard Deviation :     0.4969    +0.0413 Best
Moving Average of Valid Image Token Standard Deviation :     0.0953    +0.0676 Best
```

The validation prediction loss is near 0 here for the reason of the pitfall above on early checkpoints: after 4 iterations the running statistics of the batch normalization are far from the data, so the validation embeddings sit close to each other.

## Table of Contents
- [Read This First](#read-this-first)
- [Call Tree Overview](#call-tree-overview)
- [Stage 1 — Entry Point and Configuration Loading](#stage-1--entry-point-and-configuration-loading)
- [Stage 2 — Trainer Initialization](#stage-2--trainer-initialization)
- [Stage 3 — Training Loop](#stage-3--training-loop)
- [Stage 4 — Test Evaluation of a Checkpoint](#stage-4--test-evaluation-of-a-checkpoint)
- [Stage 5 — Standalone Checkpoint Evaluation (Optional)](#stage-5--standalone-checkpoint-evaluation-optional)

---

## Call Tree Overview

To see the whole run on one page before reading the steps, this tree gives every function in the order it runs.

```text
main()                                          reads --configuration_path, builds the trainer, trains
├── load_experiment_configuration()             load_configuration(), check_configuration_keys(),
│                                               build_label_dictionary(), check_configuration()
│                                               -> check_self_supervised_configuration()
├── get_trainer_class(task)  -> SelfSupervisedTrainer
├── SelfSupervisedTrainer(...)  [STAGE 2]       then build_reference_dataloader() (k-NN reference images)
│   └── BaseTrainer.__init__()
│       ├── get_device() / get_run_name() / DataAugmenter(self_supervised=True) / setup_training_paths()
│       ├── build_dataloaders() -> get_classification_dataloaders(self_supervised=True)
│       │       ClassificationDataset(keep_unlabelled_samples=True), build_native_loader()
│       ├── choose_sample_identifiers()          8 fixed test images
│       ├── build_model() -> SelfSupervisedModel: build_backbone(), global_pooling, build_dino_heads()
│       │       (build_lejepa_head() for a LeJEPA run)
│       ├── initialize_weights()               'Optimization.weight_initialization', "pytorch" here
│       ├── initialise_pretrained_components() / build_optimizer() / MetricTracker.__init__()
│       ├── print_experiment_information() / release_shared_manifests() / print_summary()
│       │       print_export_size_summary()
│       ├── view_input_batches()                only with view_input_images, then exits
│       └── restore_last_model()
└── trainer.run_training_loop() -> run_training_iterations()  [STAGE 3]
    └── for each training_iteration up to number_iterations:
        ├── get_next_batch() -> ClassificationDataset.__getitem__()
        ├── run_training_step(): get_loss_weights() -> compute_dino_loss_weights()
        ├── run_model_iteration(): prepare_batch(), augment_batch() (unchanged), forward_pass()
        │       draw_views() -> DataAugmenter.create_views(), create_local_views()
        │       draw_token_masks() / compute_teacher_temperature()
        │       teacher: compute_teacher_targets() -> compute_tokens(), compute_sinkhorn_knopp_targets()
        │       student: compute_dino_losses() -> compute_tokens(), compute_dino_loss(), compute_ibot_loss(),
        │                compute_koleo_loss(), compute_embedding_standard_deviation()
        ├── training_loss.backward() / track_iteration_metrics()
        ├── step_optimizer() -> apply_optimizer_step() (clipping, frozen prototypes), update of the teacher
        ├── save_model() / validation pass / print_interval_summary()   on their iterations
        └── run_test_evaluation()                on multiples of weight_saving_iterations  -> [STAGE 4]

run_test_evaluation(iteration)  [STAGE 4]       once for the student, once for the teacher
├── for each test batch: predict_batch() (represent(), without the heads), accumulate_evaluation_batch(),
│       save_sample_images()
├── compute_evaluation_results(): compute_effective_rank(), compute_nearest_neighbour_results()
│       encode_reference_images(), compute_nearest_neighbour_predictions(), confusion matrix, recall intervals
└── report_evaluation() -> report_evaluation_results() + track_evaluation() + update_evaluation_curves()

scripts/evaluation/evaluate_checkpoint.py  [STAGE 5]
└── SelfSupervisedTrainer writing in <run>/Checkpoint_Evaluation/, evaluate_checkpoints() -> run_test_evaluation()
```

---

## Stage 1 — Entry Point and Configuration Loading

> The examples below are real outputs of the loader on `vision_training/configurations/self_supervised/configuration_synthetic_shapes.yaml`.

### Step 1.1 — `main()`
The entry point of every task (`classification_workflow.md`, Step 1.1). `parse_configuration_path()` reads `--configuration_path`. `main()` loads the file, looks up the trainer of `ExperimentConfiguration.task` and starts its loop. Loading and construction run inside `read_manifests_once()` (`vision_training/data/manifest_cache.py`), so every `labels.json` is parsed once per launch.

```bash
# Launch the self-supervised run
python -m vision_training.main --configuration_path vision_training/configurations/self_supervised/configuration_synthetic_shapes.yaml
```

### Step 1.2 — `load_experiment_configuration()`
It splits the YAML into the experiment and model dictionaries and converts the types (`1e10` is read as a string). It adds `tracking_root`, `run_name` (None, built in Step 2.4) and `standalone_evaluation_folder` (None for a training, Step 5.2). It adds `label_mode` and `label_dictionary` to `Data` (Step 1.4) and runs the checks (Step 1.5). The task has one section of its own, `ProjectionHead`, holding the layers of the heads, the `method` and one block per method, `dino` and `lejepa`.

**Example: the sections and the converted values**
```text
raw keys:               ['ExperimentConfiguration', 'Optimization', 'Data', 'Backbone', 'ProjectionHead']
raw number_iterations:  '1e10'                       -> after loading: 10000000000
model keys:             ['Optimization', 'Data', 'Backbone', 'ProjectionHead']
task:                   'self_supervised'
learning_rate: 0.0005   batch_size: 128   information_dump: 10   weight_saving_iterations: 250
ProjectionHead:         {'global_pooling': 'average', 'fully_connected': [1024, 1024, 256], 'fully_connected_normalization': 'none',
                         'method': 'dino',
                         'dino': {'number_prototypes': 4096, 'number_local_views': 8, 'local_view_size': 96,
                                  'teacher_temperature_warmup_iterations': 30000, 'prototype_freeze_iterations': 1000,
                                  'gram_anchoring': {'activated': False, 'start_iteration': 100000, 'teacher_iteration': None,
                                                     'weight': 2.0, 'local_loss_weight': 0.5, 'update_interval': 10000,
                                                     'maximum_updates': 3, 'teacher_resolution_factor': 1}},
                         'lejepa': {'regularization_weight': 0.05, 'number_local_views': 8, 'local_view_size': 96}}
```

### Step 1.3 — `load_configuration()`
Plain YAML reader, as for every task: no conversion and no check.

**Example output**
```text
label_mapping: {'mode': 'multi_class', 'mapping_file_path': '.../classifier_data/synthetic_shapes/label_mapping.json'}
```

### Step 1.4 — `build_label_dictionary()`
It reads the mapping file of `Data.label_mapping` (`vision_training/data/label_mapping.py`). There is no background class. The training never reads the labels: they only name the classes of the k-NN evaluation. A configuration read from a run folder takes the classes of its `label_dictionary.json` instead (`read_run_label_dictionary()`, Step 5.2).

**Example output**
```text
label_mode:       multi_class
label_dictionary: {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, ..., 34: 33, 35: 34}
```

### Step 1.5 — `check_configuration()`
The common checks run first, then `check_self_supervised_configuration()` (`vision_training/configuration_processing/self_supervised_checks.py`). This table lists what it checks.

| Part | Checks |
|---|---|
| data | `check_self_supervised_data_configuration()`: `multi_class` label mode, classes 0 to K-1; `Data.data_augmentation.activated` True (its types draw the views); `random_crop` activated, at probability 1.0; no sequence settings (`check_image_task_sequence_settings()`) |
| heads | `check_projection_head_configuration()`: pooling `"average"` or `"max"`, layers (positive integers, bottleneck size last), normalization `"layer"` or `"none"`, or `"batch"` with LeJEPA (`"none"` with the bottleneck layer only). Both blocks are checked whatever the method: `lejepa.regularization_weight` between 0 and 1, at least 2 prototypes, a positive `local_view_size` and `number_local_views` at 0 or more in each block, `teacher_temperature_warmup_iterations` and `prototype_freeze_iterations` at 0 or more |
| Gram anchoring | `check_gram_anchoring_configuration()`: `start_iteration` and `maximum_updates` at 0 or more, `update_interval` at least 1, `teacher_iteration` null or a checkpoint no later than `start_iteration`, the two weights at 0 or more, `teacher_resolution_factor` 1 or 2 |
| method | `ProjectionHead.method` is `"dino"` or `"lejepa"`, then the checks of that method only. `check_dino_method_configuration()`: the moving average of the weights on (the teacher), `Backbone.modules.attention_starting_block` set, a `local_view_size` every pooling halves and at most the image size (`check_local_view_size()`). `check_lejepa_method_configuration()`: the Gram anchoring off, and the same rule for the `local_view_size` of the `lejepa` block |
| batch and evaluation | `check_self_supervised_evaluation_configuration()`: batch size of at least 2; `number_neighbours` and `number_reference_images_per_class` positive integers |

Every error is listed before the program stops.

**Example output: a configuration with three errors** (`python -m vision_training.check_configuration --configuration_path configuration_wrong.yaml`)
```text
Invalid Configuration File : configuration_wrong.yaml
  - 'Data.data_augmentation.types.random_crop.probability' must be 1.0 for the self-supervised task, got 0.5: the random resized crop is drawn for every view.
  - 'Optimization.exponential_moving_average.activated' must be True for the DINO method of the self-supervised task: the moving average of the weights is its teacher.
  - 'ProjectionHead.dino.local_view_size' (100) must be a multiple of 32, 2 to the power of the Backbone pooling layers, like 'Data.image_settings.size'.
```

Before these checks, `check_removed_settings()` refuses removed sections such as `Data.view_augmentation` (its probabilities go to the types of `Data.data_augmentation`), the fixed settings (`resume_training`, `mixed_precision`, `Data.loading`...) and the blocks of the two removed methods: `ProjectionHead.simclr` and `ProjectionHead.barlow_twins`. A `ProjectionHead.method` naming one of them is refused by the head check. It also refuses `Data.grouped_batches`, removed with SimCLR: the batches are always random. `check_unknown_keys()` then refuses keys the task does not read, such as a leftover `ClassificationHead` section.

**Example output: a configuration still holding the blocks of the removed methods, then one naming a removed method**
```text
Invalid Configuration File : configuration_with_removed_blocks.yaml
  - 'ProjectionHead.simclr' was removed: the self-supervised task no longer trains with SimCLR, which collapsed too easily, its methods being "dino" and "lejepa" ('ProjectionHead.method'). Delete it from the configuration file.
  - 'ProjectionHead.barlow_twins' was removed: the self-supervised task no longer trains with Barlow Twins, which collapsed too easily, its methods being "dino" and "lejepa" ('ProjectionHead.method'). Delete it from the configuration file.

Invalid Configuration File : configuration_with_removed_method.yaml
  - 'ProjectionHead.method' must be one of ['dino', 'lejepa'], got 'simclr': SimCLR was removed from the code.
```

`scripts/configuration_processing/convert_fixed_settings.py` removes the two blocks from a file trained with DINO, and adds `method: "dino"` and the `lejepa` block to a file written before LeJEPA; a file trained with SimCLR or Barlow Twins is reported and left as it is ([configuration reference](../reference/configuration_reference.md)).

### Step 1.6 — `get_trainer_class()`
**Example output**
```text
<class 'vision_training.trainers.self_supervised_trainer.SelfSupervisedTrainer'>
```

---

## Stage 2 — Trainer Initialization

> The examples below are real outputs of building the trainer on `vision_training/configurations/self_supervised/configuration_synthetic_shapes.yaml` (256 pixels, batch size 128), run folder in a temporary folder. The construction took 21.4 s on the CPU.

### Step 2.1 — `SelfSupervisedTrainer.__init__()`
Before `BaseTrainer.__init__()`, it stores `self.method` (`ProjectionHead.method`), `self.method_configuration` (the block of that method, with its local views), `self.dino_configuration` (`ProjectionHead.dino`), `self.gram_configuration` (its `gram_anchoring` block), `self.number_neighbours` and `self.number_reference_images_per_class` (from `evaluation`). After it, `build_reference_dataloader()` chooses the reference images of the k-NN with `select_reference_samples()`: in every class, the labelled training images of smallest file name MD5 hash, so the same images whatever the shuffling. Their loader reads them in order, without augmentation. A labelled test split next to a training split without labels stops with a `ValueError`. A test class without labelled training image is announced in yellow. The class attributes `DROPS_LAST_TRAINING_BATCH` (Step 2.19) and `SELF_SUPERVISED_AUGMENTATION` (Step 2.5) inform the shared code.

**Example output**
```text
number_neighbours: 20   number_reference_images_per_class: 50
TASK_NAME: self_supervised   SAMPLE_NAME: Images   COUNTS_FRAMES: False   DROPS_LAST_TRAINING_BATCH: True
SELF_SUPERVISED_AUGMENTATION: True
reference images: 1750 in 14 batches of 128
reference_notes: ['k-NN : 20 neighbours among 1750 labelled training images of 35 classes (50 per class at most)']
```

### Step 2.2 — `BaseTrainer.__init__()`
The constructor of every task (`classification_workflow.md`, Step 2.2).

**Example: the settings it stores**
```text
device: cpu   dtype: torch.float32   input_image_size: 256   batch_size: 128
```

### Step 2.3 — `get_device()`
**Example output**
```text
For Training We Will Be Using device: cpu
```

### Step 2.4 — `get_run_name()` → `build_run_name()`
The run name gives the task (`SSL`), the input, the backbone (`ATT4`: attention blocks from block 4), then the sections of `build_self_supervised_sections()`: `PAVG` (average pooling) with the head layers, `PLN` when the heads are layer-normalized, and `DINO-K<prototypes>-L<views>x<size>`. The optimizer tokens end the name. There is no class count, and Gram anchoring gives no token. A `run_name_suffix` such as `v1` is added at the end; it is needed to start a new folder when only the augmentations of the views, the batch size or the learning rate change.

**Example output**
```text
SSL_IN-KAR-256_SE-RES-ATT4-BN-B1x16.2x32.2x32.2x64.2x64.2x128_PAVG.1024.1024.256_DINO-K4096-L8x96_ADAMW-WD4e-2
```

### Step 2.5 — `DataAugmenter()`
The `DataAugmenter` of every task (`vision_training/data/augmentations.py`), here with `self_supervised=True`. The types keep the flags and probabilities of the configuration and take the hard-coded `SELF_SUPERVISED_AUGMENTATION_STRENGTHS` (a crop of 32 % to 100 % of the area, a colour jitter of x0.6 to x1.2, a hue turned by up to 36 degrees...; table in the [training reference, Data Augmentation](../reference/training_reference.md#data-augmentation)). Two functions draw the views of a batch (Step 3.12):
- `create_views(images, image_windows)` draws the two global views of every image, at the image size, their crop keeping 32 % to 100 % of the area (`MULTI_CROP_GLOBAL_AREA_RANGE`);
- `create_local_views(images, image_windows, number_views, view_size)` draws the local views, their crop keeping 5 % to 32 % of the area (`MULTI_CROP_LOCAL_AREA_RANGE`) and being resized to `view_size` before the other types;
- every activated type is drawn for each view of each image with its own probability; the global `probability` is ignored;
- `random_solarize` and `random_black_out` (`SECOND_VIEW_ONLY_TYPES`) are drawn for the second global view only, never for the first one nor for a local view;
- the random resized crop is drawn inside the window of the image (`image_windows` of the batch), never over the black bars of a letterboxed image;
- the views are computed in float32 with the autocast off, and returned with the augmentation report of every view.

**Example: the settings of the augmenter**
```text
activated: True   probability: 1.0 (ignored by the views)   self_supervised: True
18 of 28 types activated: {'random_crop': 1.0, 'random_left_right_flip': 0.5, 'random_up_down_flip': 0.5,
    'random_rotation': 0.5, 'random_perspective': 0.5, 'brightness_contrast_saturation': 0.8, 'random_hue': 0.8,
    'random_noise': 0.2, 'gray_scale_augment': 0.2, 'random_gamma': 0.3, 'random_linear_illumination': 0.3,
    'random_plasma_shadow': 0.2, 'random_blur': 0.5, 'random_motion_blur': 0.1, 'random_haze': 0.3,
    'random_solarize': 0.2, 'random_black_out': 0.3, 'random_erasing': 0.25}
second global view only: ['random_solarize', 'random_black_out']
crop_area_range: (0.32, 1.0)   crop_aspect_ratio_range: (0.5, 2.0)   brightness_factor_range: (0.6, 1.2)   maximum_hue_shift: 0.1   ...
```

### Step 2.6 — `setup_training_paths()`
It creates the run folder, copies the YAML file as written and writes `label_dictionary.json`; the data record follows once the loaders exist. Before it, `restore_run_label_dictionary()` and `check_resumed_data()` handle a resumed run, as for every task (`classification_workflow.md`, Step 2.6).

**Example: the run folder after the construction** (the configuration is a copy of the shipped file of that day, with its paths written out)
```text
Tensorboard/                    folder
Weights/                        folder
data.json                       17,008,383 bytes
label_dictionary.json           473 bytes
training_configuration.yaml     18,110 bytes
```

### Step 2.7 — `build_dataloaders()`
It calls `get_classification_dataloaders(..., self_supervised=True)` (Step 2.8), merges the categories of the three manifests by identifier and stores `class_names` in class index order. The validation loader is built only when the run reads it (`classification_workflow.md`, Step 2.7); otherwise the validation categories come from its `labels.json`.

**Example output**
```text
class_names: 35 names, ['square', 'circle', 'triangle', 'rectangle', 'pentagon', 'hexagon', ...]
```

### Step 2.8 — `get_classification_dataloaders(self_supervised=True)`

The classification loaders (`vision_training/data/loaders.py`) with three differences: the mode is always `multi_class`, the datasets keep unlabelled images (Step 2.9), and the training and validation loaders drop their last incomplete batch. The unlabelled images of every split are printed in one yellow block.

This table shows the three splits of the synthetic dataset.

| Split | Images | Batches | drop_last |
|---|---|---|---|
| train | 500000 | 3906 | True |
| validation | 50000 | 390 | True |
| test | 50000 | 391 | False |

### Step 2.9 — `ClassificationDataset.__init__()`
The classification dataset (`vision_training/data/classification/classification_dataset.py`) with `keep_unlabelled_samples=True`: an image without a mapped category is kept with the label -100 (`IGNORED_LABEL_INDEX`) and counted in `number_unlabelled_samples`. The other keys of a sample, such as `groups`, are left unread. The kept samples are shuffled once, then packed into `SerializedRecords` (`classification_workflow.md`, Step 2.9). `samples.find_record()` finds a record by its identifier, to name the samples in the evaluation files.

**Example: the manifest and `dataset[0]`**
```text
manifest keys: ['info', 'categories', 'samples']   500000 samples, 35 categories
manifest sample:  {'id': 1, 'file_name': 'train_000000.png', 'category_id': 26}
dataset[0]:       images [3, 256, 256] torch.uint8 in [21, 199]   labels () torch.int64 = 28   sample_identifiers 87426
                  image_windows [4] torch.float32 = [0, 0, 256, 256]
```
`image_windows` is the window [left, top, right, bottom] of the image in the network input (`compute_image_window()`), the whole input for these square images; the views crop inside it.

### Step 2.10 — `build_native_loader()`

The torch DataLoader of the classification: 3906 training batches of 128, `drop_last` True. Every loader has 1 worker (`NUMBER_LOADER_WORKERS`) and pins only on a discrete GPU.

### Step 2.11 — `get_test_sample_classes()` + `choose_sample_identifiers()`
`get_test_sample_classes()` gives the class of every test image (unlabelled images form their own group), so `choose_sample_identifiers()` spreads the 8 sample images over the classes.

**Example output** (the 1000 test images of the Stage 3 run)
```text
sample identifiers:  {3, 8, 13, 18, 19, 23, 37, 43}
                     test_000002, test_000007, test_000012, test_000017, test_000018, test_000022, test_000036, test_000042
                     rectangle, square, hexagon, plus_sign, star, circle, triangle, pentagon     (8 of the 35 classes)
```

### Step 2.12 — `build_model()`
Creates the `SelfSupervisedModel` from the model registry (`TASK_MODEL_CLASSES["self_supervised"]`). Right after it, `initialize_weights()` applies `Optimization.weight_initialization` to the whole model: `"pytorch"` here keeps the weights each layer drew when built, `"he"` draws every convolution and linear layer again; a transferred backbone and a resumed checkpoint replace them.

### Step 2.13 — `SelfSupervisedModel.__init__()`
The model (`vision_training/models/self_supervised/self_supervised_model.py`) is the student. It holds the `backbone` (Step 2.14), the `global_pooling` giving the **image token**, which is also the **representation** kept after training, and what `build_dino_heads()` adds: the `dino_head` scoring the image tokens, the `ibot_head` scoring the patch tokens (Step 2.15) and the `mask_token` hiding a patch from the student. The teacher is a copy of this model, kept by the moving average of the weights (Step 2.17). Its methods:
- `represent()`: backbone then pooling, `[N, 128]`, the only part the evaluation and the export run (Stage 4).
- `compute_tokens(images, token_masks=None)`: the image tokens `[N, 128]` and the patch tokens `[N, h·w, 128]`, the positions of the final feature map. With masks, the mask token replaces the hidden positions at the first attention block.
- `compute_teacher_targets()`: the pass of the teacher (Step 3.14).
- `compute_dino_losses()`: the pass of the student, returning the losses (Step 3.15).
- `forward(input_tensor)`: encodes a batch without views nor loss and returns `{"representations": ...}`.

This table lists the components and their parameters.

| Component | Contents | Parameters |
|---|---|---|
| backbone | Backbone | 647,456 |
| global_pooling | Sequential(AdaptiveAvgPool2d(1), Flatten) | 0 |
| dino_head | PrototypeHead: Linear 128→1024, ReLU, Linear 1024→1024, ReLU, bottleneck Linear 1024→256, 4096 prototypes | 2,496,768 |
| ibot_head | PrototypeHead, the same layers | 2,496,768 |
| mask_token | 64 values, the channels of the first attention block, zero at the start | 64 |
| Total | representation size 128, token grid 8 x 8 | 5,641,056 |

### Step 2.14 — `build_backbone()`
The backbone of every task (`classification_workflow.md`, Step 2.14). `Backbone.print_summary()` traces a zero image and lists the modules of each block: three convolution blocks, then three attention blocks from `Backbone.modules.attention_starting_block: 4` ([Attention Blocks](../reference/training_reference.md#attention-blocks)). The final feature map of a 256 pixel view holds 8 x 8 positions, the patch tokens; a local view of 96 pixels gives 3 x 3.

**Example output: the Backbone Architecture panel** (256 pixels)
```text
╭──────────────────────── Backbone Architecture ─────────────────────────╮
│ Input: 256x256x3 · Normalization: Batch, Layer In The Attention Blocks │
│ Block   Type          Modules                             Output       │
│ ────────────────────────────────────────────────────────────────────   │
│ 1       Convolution   Squeeze-and-Excitation              128x128x16   │
│ 2       Convolution   Squeeze-and-Excitation              64x64x32     │
│ 3       Convolution   Residual Shortcuts,                 32x32x32     │
│                       Squeeze-and-Excitation                           │
│ 4       Attention     Self-Attention (2 Heads),           16x16x64     │
│                       Position Convolution, Channel                    │
│                       Projection                                       │
│ 5       Attention     Self-Attention (2 Heads),           8x8x64       │
│                       Position Convolution                             │
│ 6       Attention     Self-Attention (4 Heads),           8x8x128      │
│                       Position Convolution, Channel                    │
│                       Projection                                       │
╰────────────────────────────────────────────────────────────────────────╯
```

### Step 2.15 — `PrototypeHead.__init__()` and its panel
A head (`PrototypeHead`, built on the `ProjectionHead` of LeJEPA, in `vision_training/models/self_supervised/prototype_head.py`) is a `FullyConnectedBlock` (linear, normalization, ReLU for every size of `fully_connected` but the last), then a plain linear `bottleneck_layer` to the last size. Its output is L2-normalized and compared with the prototypes: a linear layer without bias whose rows are normalized and multiplied by a learned scale (`compute_prototypes()`, scale 1.0 at the start). The head returns one score per prototype. `print_heads_summary()` adds the panel of the two heads: their settings as tables of one row, split in two when they are too wide for one.

**Example output**
```text
╭────────────────────────── DINO And iBOT Heads ───────────────────────────╮
│ Global Pooling   Representation Size   Layers              Normalization │
│ ──────────────────────────────────────────────────────────────────────── │
│ average          128                   [1024, 1024, 256]   none          │
│ Bottleneck Size   Prototypes   Local Views                               │
│ ─────────────────────────────────────────────                            │
│ 256               4 096        8 of 96 pixels                            │
╰──────────────────────────────────────────────────────────────────────────╯
```

### Step 2.16 — `initialise_pretrained_components()`
Only the `Backbone` can come from another run; the two heads are always trained from scratch.

**Example output**
```text
pretrained settings: {'Backbone': None}
```

### Step 2.17 — `build_optimizer()`
**Example output**
```text
AdamW, learning rate 0.0005, 2 parameter groups: 5,626,032 parameters decayed at 0.04, 15,024 not decayed
exponential moving average: ExponentialMovingAverage, decay 0.994
```
`split_weight_decay_groups()` splits every group so that only the weights are decayed, never the biases, the normalization layers nor the parameters of `UNDECAYED_PARAMETER_NAMES`. The `ExponentialMovingAverage` holds the averaged model: the teacher of the training step (Step 3.14), moved towards the student after every optimizer step (Step 3.19) and evaluated as `Test_EMA` (Stage 4).

### Step 2.18 — `get_tracked_metrics()` + `MetricTracker.__init__()`
The tracked metrics are those of `TRACKED_METRICS["dino"]`, the list of the method of the run: the total loss, the four losses of the method and the image token standard deviation. A run without local views does not track `DINO Local Loss`, and a run with `gram_anchoring.activated` also tracks `Gram Loss`. `get_percent_tracked_metrics()` returns an empty list: none of them is a rate. `compute_dino_loss_weights()` gives the weight of every loss in the total and `compute_teacher_temperature()` the temperature of the teacher at an iteration (Step 3.9).

**Example: the tracked metrics, the loss weights and the teacher temperature**
```text
TRACKED_METRICS["dino"]: {'total_loss': 'Total Loss', 'dino_global_loss': 'DINO Global Loss', 'dino_local_loss': 'DINO Local Loss',
                          'ibot_loss': 'iBOT Loss', 'koleo_loss': 'KoLeo Loss', 'image_token_standard_deviation': 'Image Token Standard Deviation'}
get_percent_tracked_metrics(): []
compute_dino_loss_weights(number_local_views=8): {'dino_global_loss': 0.1111111111111111, 'koleo_loss': 0.2, 'ibot_loss': 1.0, 'dino_local_loss': 0.8888888888888888}
compute_teacher_temperature(warmup_iterations=30000) at iterations 1, 15001, 30001: 0.04, 0.055, 0.07
```

### Step 2.19 — `print_experiment_information()` (→ `describe_split()` → `count_split_samples()`)
`describe_split()` counts the images and categories of every manifest. The 3906 iterations per epoch are 500000 / 128 rounded down, since `DROPS_LAST_TRAINING_BATCH` is set (`classification_workflow.md`, Step 2.10). These split lines are the last readers of the manifests shared by `read_manifests_once()`, so `release_shared_manifests()` frees them right after the summary.

**Example output** (shortened)
```text
=== Experiment Launch Information ===
- Run Name                : SSL_IN-KAR-256_SE-RES-ATT4-BN-B1x16.2x32.2x32.2x64.2x64.2x128_PAVG.1024.1024.256_DINO-K4096-L8x96_ADAMW-WD4e-2
- Train Data Folder       : train (500000 images, 35 categories)
- Validation Data Folder  : validation (50000 images, 35 categories)
- Test Data Folder        : test (50000 images, 35 categories)
- Iterations Per Epoch    : 3906
- Batch Size              : 128
- Total Iterations        : 10000000000
- Save And Evaluate Every : 250 iterations
- Save Only Every         : 125 iterations
- Learning Rate           : 0.0005
- Optimizer               : adamw (weight decay 0.04)
- Learning Rate Schedule  : cosine (warm-up 10000 iterations)
- Weight Moving Average   : decay 0.994, evaluated next to the trained weights
- Validation Iter. Ratio  : 5
- MLflow Tracking         : Off
```

### Step 2.20 — `print_summary()` / `print_receptive_field_summary()`
The backbone panel (Step 2.14), the DINO And iBOT Heads panel (Step 2.15) and the receptive field (with `diagnosis_modes.compute_receptive_field`, True in this configuration). Then the Export Sizes panel (`estimate_export_sizes()`, `print_export_size_summary()`, as in `classification_workflow.md`, Step 2.24). The exported encoder (`InferenceEncoder`) holds the backbone and the pooling only, so the exported parameters, the PyTorch weights, the TorchScript and ONNX files and the TensorRT engines leave out the 4,993,600 parameters of the two heads and the mask token. The checkpoint keeps them, with the optimizer and the teacher, to resume.

**Example output: the Export Sizes panel** (estimated on the CPU)
```text
╭────────────────────── Export Sizes ──────────────────────╮
│ Exported Parameters : 647,456 of 5,641,056               │
│                                                          │
│    Format                          Size  Method          │
│    PyTorch FP32 Weights         2.64 MB  ± 1 %           │
│    PyTorch FP16 Weights         1.34 MB  ± 1 %           │
│    TorchScript FP32             2.80 MB  traced          │
│    TorchScript FP16             1.51 MB  ± 2 %           │
│    ONNX                         2.64 MB  ± 3 %           │
│    TensorRT FP32 Engine  3.03 - 4.55 MB  range           │
│    TensorRT FP16 Engine  1.74 - 3.25 MB  range           │
│    Training Checkpoint         90.46 MB  ± 1 %           │
╰────────────────────── 0.8 seconds ───────────────────────╯
```

### Step 2.21 — `view_input_batches()`
Only with `diagnosis_modes.view_input_images`, then the program exits. `augment_input_batch()` draws the views as the training step does (`draw_views()`, Step 3.12) and keeps the two global views and the first 2 local views (`MAXIMUM_DISPLAYED_LOCAL_VIEWS`). `build_input_windows()` shows them as "Global View 1", "Global View 2", "Local View 1 Of 8" and "Local View 2 Of 8" (`get_view_title()`), each next to a panel with the class and, under "View augmentations", the drawn augmentations (`describe_report()`). The input samples written at every launch (`classification_workflow.md`, Step 3.1) draw the training and validation images the same way (`AUGMENTED_INPUT_SPLITS`) and the test images whole. The viewer needs a display and was not run for this document.

### Step 2.22 — `restore_last_model()` → `get_last_checkpoint_iteration()` / `load_model()`
**Example output** (a new run folder)
```text
No Initiation Model Weights Will Be Used...
We Generate A New Model That Will Be Trained From Scratch.
```
A resumed run prints `We Loaded A Model That Was Previously Saved At Iteration <n>` and restores the student, the optimizer and the teacher; `load_extra_checkpoint_state()` restores the Gram teacher when the checkpoint holds one ([Gram Anchoring](#gram-anchoring)).

---

## Stage 3 — Training Loop

> The examples below are real outputs of a CPU run of `configuration_synthetic_shapes.yaml` shortened as said at the top (128 pixel images, local views of 64 pixels, batch size 8, 12 iterations, seeded with 0). Its run name is `SSL_IN-KAR-128_SE-RES-ATT4-BN-B1x16.2x32.2x32.2x64.2x64.2x128_PAVG.1024.1024.256_DINO-K4096-L8x64_ADAMW-WD4e-2`. Its final feature map holds 4 x 4 positions for a global view and 2 x 2 for a local view.

### Step 3.1 — `trainer.run_training_loop()` → `run_training_iterations()`
The loop of every task (`classification_workflow.md`, Step 3.1). Each iteration takes its training step, then saves, validates and prints on the iterations set for each, and evaluates last. This table shows what happens at each iteration of the run.

| Event | Iterations |
|---|---|
| Checkpoint saved | 3, 6, 9, 12 (nothing more after the loop) |
| Validation batch | 10 |
| Console summary | 4, 8, 12 |
| Test evaluation | 6, 12, last in the iteration, the student then the teacher |

### Step 3.2 — `setup_tensorboard_writers()`
**Example: the curves after the run**
```text
Tensorboard/Train/        Loss/Total, Loss/DINO Global, Loss/DINO Local, Loss/iBOT, Loss/KoLeo,
                          Image Token Standard Deviation, Learning Rate                           (iterations 1 to 12)
Tensorboard/Validation/   the same without Learning Rate                                          (iteration 10)
```

### Step 3.3 — `initialize_training_loop_state()` + `MetricTracker.create_trackers()`

The trackers of an interval start at 0: `interval_batches`, `total_loss`, `dino_global_loss`, `dino_local_loss`, `ibot_loss`, `koleo_loss` and `image_token_standard_deviation`.

### Step 3.4 — `start_experiment_tracking()`
A background thread creates the MLflow run in the experiment `self_supervised`, so a slow database never delays the training. Here the message came during the first iteration.

**Example output**
```text
MLflow Run Created In The Experiment 'self_supervised' : b5218f5099d2465893170198bb325837 (Browse : mlflow ui --backend-store-uri sqlite:///.../runs/mlflow.db)
```

### Step 3.5 — `save_model()` → `save_checkpoint()`
Saved right after the training step of iterations 3, 6, 9 and 12 (`classification_workflow.md`, Step 3.6). The checkpoint holds the student with its two heads, the optimizer and, under `exponential_moving_average_state`, the teacher, to resume. With Gram anchoring started, `get_extra_checkpoint_state()` adds `gram_teacher_state`.

**Example: the checkpoints and the keys of the last one**
```text
Weights/Iteration_3/model_000003.pt   90,493,813 bytes     Weights/Iteration_6/model_000006.pt   90,493,813 bytes
Weights/Iteration_9/model_000009.pt   90,493,813 bytes     Weights/Iteration_12/model_000012.pt  90,493,813 bytes
Weights/full-checkpoint               207 bytes: model_checkpoint_path: "Iteration_12", all_model_checkpoint_paths 3, 6, 9, 12
['iteration', 'model_state', 'optimizer_state', 'format_version', 'task', 'run_name', 'label_dictionary',
 'mlflow_run_id', 'pretrained_backbone', 'pretrained_backbone_blocks', 'exponential_moving_average_state']
model_state: 150 tensors   format_version: 2   task: 'self_supervised'   pretrained_backbone: None
pretrained_backbone_blocks: None   mlflow_run_id: 'b5218f5099d2465893170198bb325837'
```

### Step 3.6 — `run_test_evaluation()`
At iterations 6 and 12, last in the iteration (`classification_workflow.md`, Step 3.7). See Stage 4.

### Step 3.7 — `get_next_batch()` → `ClassificationDataset.__getitem__()`
Every image is read with `read_image()` and resized (`classification_workflow.md`, Steps 3.8 and 3.9). A batch that fails to load is dropped and the next one taken. The labels come with the batch but the training never reads them.

**Example: the first batch of the run**
```text
images               [8, 3, 128, 128] torch.uint8 in [0, 255]
labels               [8] torch.int64                  [17, 23, 15, 28, 4, 17, 16, 12]
sample_identifiers   [8] torch.int64                  [466275, 279972, 305152, 103907, 158954, 263938, 15812, 455486]
image_windows        [8, 4] torch.float32             [0, 0, 128, 128] for every image
```

### Step 3.8 — `set_training_mode()`
`model.train()`: the batch normalization of the convolution blocks of the student uses the statistics of the batch (Step 4.9 explains what changes at evaluation). The teacher stays in evaluation mode.

### Step 3.9 — `run_training_step()` → `run_model_iteration()`
`SelfSupervisedTrainer.run_training_step()` first keeps the iteration (`self.current_iteration`, read by the teacher temperature) and the loss weights of the step: `get_loss_weights()` → `compute_dino_loss_weights()`. An image gives 2 pairs of global views and 2 x 8 = 16 pairs of a local view with a global view, so the DINO global loss weighs 2/18 and the DINO local loss 16/18. The iBOT loss weighs 1.0 (`IBOT_LOSS_WEIGHT`) and the KoLeo loss 0.1 for each of the two global views (`KOLEO_LOSS_WEIGHT`). With Gram anchoring the weights change with the iteration ([Gram Anchoring](#gram-anchoring)).

`run_model_iteration()` is the same function for training and validation batches (`classification_workflow.md`, Step 3.11). It sums the losses, each multiplied by its weight, into `total_loss`.

**Example: the first training batch**
```text
loss weights: {'dino_global_loss': 0.1111, 'koleo_loss': 0.2, 'ibot_loss': 1.0, 'dino_local_loss': 0.8889}
dino_global_loss = 8.5167   dino_local_loss = 8.5176   ibot_loss = 4.2552   koleo_loss = 0.9975
total_loss = 0.1111 x 8.5167 + 0.8889 x 8.5176 + 1.0 x 4.2552 + 0.2 x 0.9975 = 12.9721
```

### Step 3.10 — `prepare_batch()`
**Example: before and after**
```text
images         [8, 3, 128, 128] torch.uint8   -> [8, 3, 128, 128] torch.float32
labels         [8] torch.int64                -> [8] torch.int64
image_windows  [8, 4] torch.float32           -> [8, 4] torch.float32, left on the CPU for the views
```

### Step 3.11 — `augment_batch()`
It returns the batch unchanged. The views are drawn in `forward_pass()` (Step 3.12), so the validation batches, which skip `augment_batch()`, get random views too.

### Step 3.12 — `forward_pass()` → `draw_views()`
`forward_pass()` runs the whole step of the method: the views (this step), the token masks (Step 3.13), the targets of the teacher (Step 3.14) and the losses of the student (Step 3.15). `draw_views()` draws the views of the batch:
- `DataAugmenter.create_views(images, image_windows)` gives the first and the second global views, joined into `[2N, 3, H, W]`;
- `DataAugmenter.create_local_views(...)` gives `number_local_views` local views of every image at `local_view_size`, flattened into `[L x N, 3, h, w]`, or nothing when the run has no local view.

Every activated type is drawn for each image and each view. Only the second global view can be solarized or blacked out.

**Example: the views of the first training batch, and the augmentations drawn for three views of one image** (`describe_report()` giving the lines)
```text
global views [16, 3, 128, 128] torch.float32      local views [64, 3, 64, 64] torch.float32
global view 1:
  Geometric :   random_crop : 98x123 pixels (74 % of the area), at top 4 and left 16 pixels
  Photometric : brightness_contrast_saturation : brightness x1.15, contrast x0.78, saturation x0.90; random_hue : hue -25.6 degrees;
                random_blur : 9x9 kernel, sigma 2.5
global view 2:
  Geometric :   random_crop : 95x116 pixels (67 % of the area), at top 1 and left 22 pixels; random_rotation : +5.1 degrees
  Photometric : brightness_contrast_saturation : brightness x0.83, contrast x1.01, saturation x0.88; random_hue : hue -16.0 degrees;
                random_noise : standard deviation 30 levels; random_plasma_shadow : intensity -49 levels, quantity 0.15, roughness 0.61;
                random_blur : 9x9 kernel, sigma 2.5; random_erasing : 28x46 pixels at top 30 and left 63 pixels
local view 1:
  Geometric :   random_crop : 67x56 pixels (23 % of the area), at top 72 and left 61 pixels; random_left_right_flip;
                random_up_down_flip; random_perspective : corners moved by up to 1.6 pixels
  Photometric : brightness_contrast_saturation : brightness x1.11, contrast x0.60, saturation x1.10; random_hue : hue -29.5 degrees;
                random_motion_blur : kernel of 7 pixels, angle 157 degrees, direction -0.15
```
The three reports are those of the first input sample of the launch (`Input_Samples/`), drawn by the same function.

### Step 3.13 — `draw_token_masks()`
So that the student has patches to guess, `draw_token_masks()` (`vision_training/data/token_masks.py`) draws one mask of the final feature map per global view. Half of the views are masked (`MASKED_VIEW_PROBABILITY` 0.5). Each masked view hides between 10 % and 50 % of its positions (`MASK_RATIO_RANGE`), in blocks (`draw_view_mask()`). The other views hide nothing, and the order is shuffled over the batch. The local views are never masked.

**Example: the masks of the first training batch**
```text
draw_token_masks(number_views=16, grid_height=4, grid_width=4) -> [16, 4, 4] torch.bool
hidden positions per view: [6, 0, 0, 0, 2, 5, 0, 0, 2, 0, 6, 0, 3, 7, 0, 4]     8 masked views, 35 hidden positions
first view: [[0, 0, 0, 0],
             [0, 0, 0, 0],
             [0, 1, 1, 1],
             [0, 1, 1, 1]]
```

### Step 3.14 — `compute_teacher_targets()` → `compute_sinkhorn_knopp_targets()`
The teacher is the averaged model (`self.exponential_moving_average.averaged_model`). It sees the whole global views, in evaluation mode and without gradient:
- `compute_teacher_temperature()` gives its temperature for the iteration: 0.04 at the start, 0.07 after `teacher_temperature_warmup_iterations` (`TEACHER_TEMPERATURE_RANGE`).
- `compute_tokens()` gives the image token of every view (the pooled final map) and its patch tokens (the positions of the final map).
- Its `dino_head` scores the image tokens against the prototypes; its `ibot_head` scores the patch tokens at the hidden positions.
- `compute_sinkhorn_knopp_targets()` (`vision_training/losses/self_supervised_losses.py`) turns each set of scores into targets, in float32: the scores are divided by the temperature, then normalized 3 times (`SINKHORN_KNOPP_ITERATIONS`) so that every prototype receives the same total over the batch and the targets of every token sum to 1. No prototype can take every image: this is what keeps the method from collapsing.

It returns the `image_targets`, the `patch_targets` and the `patch_tokens` (read by Gram anchoring only).

**Example: the first training batch**
```text
teacher temperature: 0.04 at iteration 1, 0.040011 at iteration 12          teacher in training mode: False
compute_tokens(images [16, 3, 128, 128]): image tokens [16, 128] torch.bfloat16   patch tokens [16, 16, 128] torch.bfloat16
image_targets [2, 8, 4096] torch.float32   patch_targets [35, 4096] torch.float32   patch_tokens [16, 16, 128] torch.bfloat16
targets of one view of one image: sum 1.0, largest 0.00032            (a uniform target is 1 / 4096 = 0.00024)
total of one prototype over the 16 views: 0.0039 = 16 / 4096
```

### Step 3.15 — `compute_dino_losses()`
The pass of the student (`self.training_model(method_name="compute_dino_losses", ...)`), under the bfloat16 autocast, the losses being computed in float32:
- `compute_tokens(images=global_views, token_masks=token_masks)`: the mask token replaces the hidden positions at the first attention block.
- `compute_tokens(images=local_views)`: the image tokens of the local views, at their own size.
- The `dino_head` scores the image tokens of every view in one pass; the `ibot_head` scores the hidden patch tokens.
- `compute_dino_loss(ignore_same_view=True)` gives `dino_global_loss`: the cross-entropy of each global view of the student with the targets of the other global view. The student scores are divided by 0.1 (`DINO_STUDENT_TEMPERATURE`).
- `compute_dino_loss(ignore_same_view=False)` gives `dino_local_loss`: the cross-entropy of each local view with the targets of both global views.
- `compute_ibot_loss()` gives `ibot_loss`: the cross-entropy of every hidden patch token with its target, averaged inside its view, then over every global view. Half of the views hide nothing, so it starts near half of the DINO losses.
- `compute_koleo_loss()` gives `koleo_loss`, on the image tokens of each global view: minus the logarithm of the distance of every L2-normalized token to its nearest neighbour of the batch. It falls when the images of a batch spread apart.
- With Gram anchoring, `compute_gram_loss()` adds `gram_loss`.

**Example: the tokens of the first training batch**
```text
masked global views [16, 3, 128, 128], masks [16, 4, 4] -> image tokens [16, 128]   patch tokens [16, 16, 128]
local views [64, 3, 64, 64]                             -> image tokens [64, 128]   patch tokens [64, 4, 128] (not read)
dino_head: 80 image tokens -> scores of 4096 prototypes       ibot_head: 35 hidden patch tokens -> scores of 4096 prototypes
```

This table gives some of the 12 training iterations (learning rate 0.0005). The gradient norms were measured for this document before the clipping of Step 3.19: the trainer does not print them.

| Iteration | DINO global loss | DINO local loss | iBOT loss | KoLeo loss | Total loss | Gradient norms (backbone, DINO head, iBOT head) |
|---|---|---|---|---|---|---|
| 1 | 8.5167 | 8.5176 | 4.2552 | 0.9975 | 12.9721 | 8.13, 0.48, 0.23 |
| 4 | 8.4580 | 8.4568 | 4.2272 | 0.3456 | 12.7532 | 7.65, 0.16, 0.11 |
| … | | | | | | |
| 10 | 8.4401 | 8.4408 | 4.2164 | 0.7649 | 12.8101 | 3.95, 0.14, 0.08 |
| 12 | 8.4390 | 8.4390 | 4.2148 | 0.3154 | 12.7169 | 3.39, 0.14, 0.08 |

Both DINO losses stay just above ln(4096) = 8.32, the loss of a student scoring every prototype equally: 12 iterations teach nothing yet.

### Step 3.16 — `compute_embedding_standard_deviation()`
The standard deviation over the batch of every feature of the L2-normalized image tokens of the first global views, averaged over the features and multiplied by the square root of their number. Spread tokens give about 1, collapsed ones 0. It is computed without gradient and only watches the training, as `image_token_standard_deviation`.

**Example: the training batches**
```text
image_token_standard_deviation between 0.41 and 0.75 over the 12 iterations: 0.4130 at iteration 1, 0.7280 at iteration 12
```

### Step 3.17 — `compute_batch_metrics()`
It returns the tracked outputs of the model that are not losses, here `image_token_standard_deviation`, without extra computation.

### Step 3.18 — `training_loss.backward()` + `track_iteration_metrics()` → `MetricTracker.accumulate()` + `log_to_tensorboard()`
The backward pass is queued first. `track_iteration_metrics()` then reads the batch metrics from the device in one transfer, stops a batch whose total loss is NaN or infinite before its optimizer step, adds the metrics to the interval trackers and writes them to `Tensorboard/Train` at every iteration, the losses in the `Loss` section.

### Step 3.19 — `step_optimizer()` → `apply_optimizer_step()`
`step_optimizer()` sets the learning rate of the iteration, calls `apply_optimizer_step()`, then moves the teacher towards the student (`exponential_moving_average.update()`), as for every task with a moving average. The task has its own `apply_optimizer_step()`:
- It clips the gradient norm of each group of `list_gradient_clipping_groups()` to 3.0 (`GRADIENT_CLIPPING_NORM`): the backbone with the mask token, the DINO head, the iBOT head.
- During the first `prototype_freeze_iterations`, it copies the prototypes of both heads (`list_prototype_parameters()`) before the first step and puts them back after every step. The rest of the heads and the backbone train meanwhile.

After the step, `SelfSupervisedTrainer.step_optimizer()` calls `refresh_gram_teacher()`, which does nothing without Gram anchoring.

**Example: the 12 steps of the run**
```text
gradient norm of the backbone before clipping: 8.13, 11.06, 9.64, 7.65, 5.24, 3.66, 5.17, 4.62, 5.14, 3.95, 2.86, 3.39
   -> clipped to 3.0 at every iteration but the 11th; the heads, at 0.48 at most, are never clipped
prototypes: the same values after every step (12 < prototype_freeze_iterations = 1000)
```

### Step 3.20 — validation pass
Every 10 iterations, one validation batch runs through `run_model_iteration()` without gradient, with new random views and masks, the student in evaluation mode.

**Example: the validation batch of iteration 10**
```text
dino_global_loss = 8.4414   dino_local_loss = 8.4406   ibot_loss = 4.2147   koleo_loss = 2.1982   total_loss = 13.0950
image_token_standard_deviation = 0.3830
```
The student runs there on the running statistics of its batch normalization, not settled after 10 iterations (Step 4.9). Its image tokens are closer to each other than those of the training batch of the same iteration (standard deviation 0.3830 against 0.7274), and its KoLeo loss is higher (2.1982 against 0.7649).

### Step 3.21 — `average_trackers()` + `log_interval_metrics()` + `print_interval_summary()` + `report_dropped_batches()`
The interval sums are divided by the number of batches. Batches dropped because their loading failed are counted by split, only when there are some (`classification_workflow.md`, Step 3.24). Every value keeps 4 decimals, none of them being a rate. A value better than every earlier interval is marked "Best", after its change from the previous interval.

**Example output: iteration 4, the first interval**
```text
========================================================================================================================
|     Iteration: 4    |      Total Images: 32      |    Interval Images: 32    |   Throughput: 0.6 Images Per Second   |
------------------------------------------------------------------------------------------------------------------------
Moving Average of Train Total Loss                     :    12.8492
Moving Average of Train DINO Global Loss               :     8.4837
Moving Average of Train DINO Local Loss                :     8.4830
Moving Average of Train iBOT Loss                      :     4.2372
Moving Average of Train KoLeo Loss                     :     0.6446
Moving Average of Train Image Token Standard Deviation :     0.5741
------------------------------------------------------------------------------------------------------------------------
Interval Of 4 Iterations Took 00:00:52.
Validation Iterations In This Interval: 0 (Ratio: Every 10 Training Iterations).
========================================================================================================================
```

**Example output: iteration 12**
```text
========================================================================================================================
|    Iteration: 12    |      Total Images: 96      |    Interval Images: 32    |   Throughput: 0.4 Images Per Second   |
------------------------------------------------------------------------------------------------------------------------
Moving Average of Train Total Loss                     :    12.7429    -0.0368 Best
Moving Average of Valid Total Loss                     :    13.0950
Moving Average of Train DINO Global Loss               :     8.4407    -0.0085 Best
Moving Average of Valid DINO Global Loss               :     8.4414
Moving Average of Train DINO Local Loss                :     8.4407    -0.0078 Best
Moving Average of Valid DINO Local Loss                :     8.4406
Moving Average of Train iBOT Loss                      :     4.2159    -0.0054 Best
Moving Average of Valid iBOT Loss                      :     4.2147
Moving Average of Train KoLeo Loss                     :     0.4312    -0.1181 Best
Moving Average of Valid KoLeo Loss                     :     2.1982
Moving Average of Train Image Token Standard Deviation :     0.7047    +0.0001 Best
Moving Average of Valid Image Token Standard Deviation :     0.3830
------------------------------------------------------------------------------------------------------------------------
Interval Of 4 Iterations Took 00:01:18.
Validation Iterations In This Interval: 1 (Ratio: Every 10 Training Iterations).
========================================================================================================================
```
The interval of iteration 8 holds the two test evaluations of iteration 6, hence its 5 minutes 24 seconds and its throughput of 0.1 images per second. The run shared the CPU with other programs, so the durations only show the order of magnitude.

### Step 3.22 — end of the loop
Iteration 12 is already saved and evaluated, so the loop saves and evaluates nothing more (`classification_workflow.md`, Step 3.25).

**Example output**
```text
Iteration 12 · 1000 Test Images · 2026-12-22 20:12 ═══════════════                      <- the student at iteration 12
...
Iteration 12 · 1000 Test Images · EMA Weights · 2026-12-22 20:13 ╌╌╌╌╌╌╌╌╌              <- the teacher at iteration 12
...
Last Checkpoint Saved At Iteration 12. Exiting Training.
```

---

## Stage 4 — Test Evaluation of a Checkpoint

> The examples below are real outputs of the evaluation of iterations 6 and 12 of the Stage 3 run (1000 test images, batch size 8, `per_class_report: True`). Each checkpoint is evaluated twice: the student, then the teacher (`EMA Weights`).

### Step 4.1 — `run_test_evaluation()`
The evaluation loop of every task (`classification_workflow.md`, Step 4.1). The test images are encoded as they are, without views, as in deployment. Then the k-NN encodes the reference images with the same weights, under its own progress bar `k-NN Reference Images` (`(EMA Weights)` added for the teacher; Step 4.8).

**Example output: the progress bars** (1000 test images and 1750 reference images, batch size 8)
```text
Test Evaluation Iteration 6: 100%|██████████| 125/125
k-NN Reference Images: 100%|██████████| 219/219
Test Evaluation Iteration 6 (EMA Weights): 100%|██████████| 125/125
k-NN Reference Images (EMA Weights): 100%|██████████| 219/219
```

### Step 4.2 — `create_evaluation_accumulator()`
The effective rank and the k-NN need the whole split, so the representations are kept on the CPU until the end of the loop.

**Example: the accumulator at the start and at the end of the loop**
```text
start: {'representations': [], 'labels': [], 'sample_identifiers': []}
end:   125 entries in each list, every representation entry [8, 128] torch.float32
```

### Step 4.3 — `prepare_batch()`
Same function as in training (Step 3.10).

### Step 4.4 — `predict_batch()`
`SelfSupervisedModel.represent(images)`: the backbone and the pooling, on the whole image. The evaluation reads the representations only, so the two heads do not run; `predict_batch()` returns `{"representations": ...}`.

**Example: the first test batch of iteration 6**
```text
images            [8, 3, 128, 128] torch.float32 in [0, 247]
representations   [8, 128] torch.float32 in [-4.3166, 3.5747]        model in training mode: False
```

### Step 4.5 — `accumulate_evaluation_batch()`
Keeps the representations (`.detach().float().cpu()`), labels and identifiers: the representation is what is evaluated.

### Step 4.6 — `save_sample_images()` → `build_sample_image()`
For each fixed test image of Step 2.11, two rows:
- **The image next to two random global views**, drawn by `create_views()`. The caption gives its class (or `unlabelled`) and the cosine similarity of the two view representations (`represent()`, without the heads).
- **Three patch similarity panels** (`build_patch_similarity_row()` → `draw_patch_similarity_maps()`): each colours every position of the final map by its cosine similarity to an outlined reference position, at a quarter, half and three quarters of the diagonal (`PATCH_SIMILARITY_REFERENCE_SHARES`). They show what the dense features of the backbone group together ([metrics reference](../reference/metrics_reference.md#patch-similarity-images)).

The views are drawn from the seed `SAMPLE_VIEWS_SEED` (20000) plus the sample identifier, inside `fork_random_state()` (copies of the Python and PyTorch random states), so every evaluation compares the same views and the training random state is unchanged. `add_caption_bar()` writes the caption in a 24 pixel black bar (`CAPTION_BAR_HEIGHT`).

**Example: the sample images of iteration 12**
```text
two rows of 128 pixels: (256, 384, 3)  ->  with the caption bar: (280, 384, 3)
captions:        'rectangle | Views Similarity 0.998 | Patch Similarities Below', 'square | Views Similarity 0.989 | Patch Similarities Below',
                 'star | Views Similarity 0.880 | Patch Similarities Below', 'pentagon | Views Similarity 0.883 | Patch Similarities Below' ...
files:           Evaluation/Iteration_12/Samples/test_000002.png, test_000007.png, test_000012.png ... (8 images)
                 Evaluation/Iteration_12/EMA/Samples/ holds the same 8 images for the teacher
```
A similarity near 1 here does not mean invariance: the representations of different images are close to each other too at this point (Step 4.9).

### Step 4.7 — `compute_evaluation_results()`
It concatenates the representations and labels of the split, then computes the **effective rank** (Step 4.10) and the **representation standard deviation** (Step 3.16 on the representations) over every test image. With at least one labelled test image it adds the **k-NN metrics** (Step 4.8), the k-NN accuracy being the headline; without, the headline is the effective rank (Step 5.6). The three k-NN metrics are listed in `percent_metrics`, so the report writes them as percentages.

This table gives the global metrics of both checkpoints. With 35 classes, chance is 2.86 %.

| Iteration | Weights | k-NN Accuracy | k-NN Balanced Accuracy | k-NN Macro F1 | Effective Rank | Representation Standard Deviation |
|---|---|---|---|---|---|---|
| 6 | student | 3.00 % | 3.09 % | 2.87 % | 3.1227 | 0.1483 |
| 6 | teacher | 3.90 % | 4.33 % | 3.77 % | 2.7786 | 0.1236 |
| 12 | student | 3.70 % | 3.94 % | 3.61 % | 4.3244 | 0.2236 |
| 12 | teacher | 3.70 % | 3.99 % | 3.73 % | 3.9973 | 0.2220 |

### Step 4.8 — `compute_nearest_neighbour_results()` → `compute_nearest_neighbour_predictions()`

It classifies every labelled test image by its neighbours among the reference images (`vision_training/evaluation/self_supervised/representation_metrics.py`):
- `encode_reference_images()` encodes the reference images of Step 2.1 with the evaluated weights. Test images are never compared with each other, so a split of one image per class (ImageNet-22k) works too.
- The L2-normalized representations are compared by cosine, in chunks of `SIMILARITY_CHUNK_SIZE` (1024) test images.
- The k = min(20, M) nearest reference images vote with weight exp(similarity / 0.07) (`NEAREST_NEIGHBOUR_TEMPERATURE`), summed per class. The class with most votes wins.
- `compute_confusion_matrix()` and `compute_metrics_from_confusion_matrix()` give the metrics (`classification_workflow.md`, Step 4.9), sparse above 1,000 classes (`MAXIMUM_DENSE_CONFUSION_CLASSES`; the dense ImageNet-22k matrix would take 3.8 GB).
- `compute_clopper_pearson_intervals()` gives the exact 95 % interval of every recall (`classification_workflow.md`, Step 4.14); `write_class_metrics_file()` saves `class_metrics.csv`.

**Example: image 0 of the test split at iteration 12, the student** (`test_000000.png`, label 9, rhombus; computed from the checkpoint for this document)
```text
reference representations: [1750, 128] torch.float32
top 20 similarities: all 1.0000
neighbour labels:    [17, 32, 30, 1, 9, 26, 24, 1, 12, 18, 20, 21, 10, 9, 7, 21, 9, 31, 0, 15]
votes:               rhombus 4.80e6 (3 neighbours), circle 3.20e6, hollow_triangle 3.20e6, ...   (exp(1 / 0.07) = 1.6e6 per neighbour)
prediction:          9 (rhombus), right
```
With all similarities at 1.0000 the vote is a plain count: 3 of the 20 neighbours are rhombuses, one more than the circles. Over the 1000 images the vote is right 37 times, the 3.70 % of the table.

### Step 4.9 — why the first checkpoints sit at chance
The test images are encoded in evaluation mode, so the batch normalization of the three convolution blocks uses its running statistics. After 12 iterations they have seen 24 batches at momentum 0.1 (`num_batches_tracked` 24: the global views, then the local views of every step), and the weights have barely moved. The representations of different images stay close to each other.

**Example: one test batch at iteration 12, the student in both modes** (computed from the checkpoint for this document)
```text
evaluation mode (running statistics):  mean pairwise cosine 0.9155   feature standard deviation 0.1834
training mode (batch statistics):      mean pairwise cosine 0.2462   feature standard deviation 0.5711
```
This explains the low effective rank, the views similarities near 1 and the k-NN at chance. It says nothing about a longer run: 12 iterations only show that the code runs. The representations are not positive (the 1000 test representations go from -4.37 to 4.71): the attention blocks end with a layer normalization, not with a ReLU.

### Step 4.10 — `compute_effective_rank()`
The RankMe effective rank of the `[N, F]` representations: the singular values are normalized into a distribution p, and the rank is the exponential of its entropy (`EFFECTIVE_RANK_EPSILON` 1e-12, NaN when not finite). It goes from 1 (one direction) to F (every direction used equally).

**Example: iteration 12, the student** (computed from the checkpoint for this document)
```text
representations:  [1000, 128] in [-4.3659, 4.7057], mean -0.0001
singular values:  316.1046, 91.7995, 26.6596, 16.5721, 12.9497, 8.7785, ...   (sum 507.5572)
p_1 = 316.1046 / 507.5572 = 0.6228   p_2 = 0.1809   p_3 = 0.0525   entropy = 1.4643   effective rank = 4.3244
```
About 4 directions out of 128 carry the representations at this point.

### Step 4.11 — the per-class table and scalars
"Per Class k-NN Metrics" lists every class with its labelled test images, precision, recall and F1, worst F1 first. "Per Class k-NN Recall" (`build_recall_interval_table()`) gives the recall with `95 % Lower` and `95 % Upper`, worst recall first. Each class also gives the scalars `k-NN Precision/<class>`, `k-NN Recall/<class>` and `k-NN F1/<class>`, written to TensorBoard as `Test k-NN Precision/<class>` and so on. `class_metrics.csv` keeps the class order of the label dictionary.

**Example: `Evaluation/Iteration_12/class_metrics.csv`** (36 lines)
```text
class_index,class,samples,precision,recall,recall_lower,recall_upper,f1
0,square,29,0.000000,0.000000,0.000000,0.119445,0.000000
1,circle,37,0.000000,0.000000,0.000000,0.094891,0.000000
2,triangle,26,0.028571,0.038462,0.000973,0.196370,0.032787
...
34,hollow_capsule,35,0.000000,0.000000,0.000000,0.100032,0.000000
```

### Step 4.12 — `report_evaluation()` → `report_evaluation_results()` + `track_evaluation()`
Each time a checkpoint is evaluated, its block goes to the console and `Results.txt`, its scalars and samples to TensorBoard, its metrics and `class_metrics.csv` to MLflow. Then `update_evaluation_curves()` writes its row into `Evaluation/evaluation_summary.csv` and draws `evaluation_curves.png` again.

**Example output: the block of iteration 12, the student** (also appended to `Results.txt`; the file names at the end are clickable links; shortened)
```text
════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
Iteration 12 · 1000 Test Images · 2026-12-22 20:12 ═════════════════════════════════════════════════════════════════════
  k-NN Accuracy                       3.70 %   k-NN Balanced Accuracy   3.94 %
  k-NN Macro F1                       3.61 %   Effective Rank           4.3244
  Representation Standard Deviation   0.2236
  Labelled Test Images : 1000 of 1000

  k-NN : 20 neighbours among 1750 labelled training images of 35 classes (50 per class at most)

  Sample Images : 8 fixed test images

  Per Class k-NN Metrics
   Class                  Samples   Precision    Recall        F1
  ────────────────────────────────────────────────────────────────
   square                      29      0.00 %    0.00 %    0.00 %
   circle                      37      0.00 %    0.00 %    0.00 %
   ...
   hollow_nonagon              19      8.33 %   10.53 %    9.30 %
   nonagon                     21     10.53 %   19.05 %   13.56 %
  k-nearest neighbour classification (20 neighbours) of the labelled test images by labelled training images. Worst F1
  first, ties in class order. — : no labelled test image of the class.

  Per Class k-NN Recall
                                                95 %      95 %
   Class                  Samples    Recall    Lower     Upper
  ─────────────────────────────────────────────────────────────
   square                      29    0.00 %   0.00 %   11.94 %
   ...
   nonagon                     21   19.05 %   5.45 %   41.91 %
  Worst Recall first, ties in class order.
  95 % Lower and Upper : exact (Clopper-Pearson) interval, the counted samples being independent.
  — : no samples of the class.

  - Results : Results.txt
  - Class Metrics : class_metrics.csv
  - Sample Images : Samples
  - Evaluation Curves : evaluation_curves.png
```
The block of the teacher follows with the title `Iteration 12 · 1000 Test Images · EMA Weights · 2026-12-22 20:13`, under a dashed rule.

After the four evaluations, `Tensorboard/Test` and `Tensorboard/Test_EMA` each hold 110 scalars (5 global + 105 per class) at steps 6 and 12, named `Test/k-NN Accuracy` and `Test k-NN Precision/<class>`, and the 8 sample images as `Test Samples/<sample>`. `Evaluation/evaluation_summary.csv` holds one row per iteration and 222 columns: the iteration, the 110 metrics of the student, the same 110 for the teacher with the prefix `ema_`, and `ema_number_updates`. MLflow holds 237 metric keys: 8 for the training, 6 for the validation, the learning rate, and 111 each under `test` and `test_ema` with their classes. The run also sends `Input_Samples/`, `evaluation_curves.png` and `Evaluation/evaluation_summary.csv` to MLflow.

---

## Stage 5 — Standalone Checkpoint Evaluation (Optional)

> The examples below are real outputs of `scripts/evaluation/evaluate_checkpoint.py` on the Stage 3 run (checkpoints 3, 6, 9 and 12), with `--iteration all`, `--batch_size 16` and the first 200 test images as `--test_data_folder` (`test_200`). A second evaluation of iteration 12 uses the same images without categories (`test_unlabelled_200`).

### Step 5.1 — `scripts/evaluation/evaluate_checkpoint.py`
The script of every task (`classification_workflow.md`, Stage 5), set by its arguments: `--experiment_folder` (the run folder, required), `--iteration` (an integer or `all`, the last checkpoint by default), `--test_data_folder`, `--batch_size` (128 by default) and `--track_evaluation` (the `tracking.activated` of the run by default). The task has no `evaluation.error_dumps` section, so `--maximum_error_images_per_class_pair`, `100000` by default, is skipped with a yellow warning unless it is `None`. `--save_predictions`, `--target_precisions`, `--nms_criterion` and `--nms_distance_exponent` are skipped the same way when given. The split needs no labels (Step 5.6). A run trained with SimCLR or Barlow Twins is refused: its `training_configuration.yaml` names a removed method and holds its removed block (Step 1.5).

**Example output: the first line**
```text
maximum_error_images_per_class_pair is skipped: the self_supervised task saves no error image (no 'evaluation.error_dumps' section).
```

### Step 5.2 — trainer construction
The script loads the run's `training_configuration.yaml` with the classes of its `label_dictionary.json`. `point_to_checkpoint_evaluation()` sends the files to `<run name>/Checkpoint_Evaluation/`, or `<run name>/Checkpoint_Evaluation_split_<parent folder>_<split folder>/` for another split such as `test_200`. Then `disable_pretrained_settings()` runs and a `SelfSupervisedTrainer` is built inside `read_manifests_once()`. `tracking_root` keeps the experiments root folder, so the evaluation is tracked in the backend of the run.

**Example output** (shortened)
```text
- Experiment Folder       : Checkpoint_Evaluation_split_doc_run_test_200
- Test Data Folder        : test_200 (200 images, 35 categories)
- Batch Size              : 16
- MLflow Tracking         : sqlite:///.../runs/mlflow.db
```

### Step 5.3 — `get_checkpoint_iterations()`
**Example output**
```text
evaluated_iterations = [12, 9, 6, 3]
```

### Step 5.4 — `evaluate_checkpoints()` → `start_evaluation_tracking()`
The MLflow run `<run name>-evaluation` is created in the backend of the evaluated run and tagged with the training run.

**Example output**
```text
MLflow Run Created In The Experiment 'self_supervised' : 4eb24f3695854283ba7738799b1a526f (Browse : mlflow ui --backend-store-uri sqlite:///.../runs/mlflow.db)
tags: evaluation_of b5218f5099d2465893170198bb325837, evaluated_iterations "12, 9, 6, 3", test_data_folder, best_iteration 12,
      best_iteration_test_ema 6
metrics: 222 keys, 888 rows
```

### Step 5.5 — `summarise_checkpoint_evaluations()`
So that the checkpoint to keep can be chosen, every evaluation adds its row to the `evaluation_summary.csv` of its folder (increasing iteration order, rows of earlier launches kept) and draws `evaluation_curves.png` again. The best checkpoint of the k-NN accuracy is printed after the last one, for the student and for the teacher. The file has the 222 columns of Step 4.12.

**Example output**
```text
Evaluation Summary Of 4 Checkpoints : evaluation_summary.csv
  - Evaluation Curves : evaluation_curves.png
  - Best Checkpoint : iteration 12 (k-NN Accuracy 4.50 %)
  - Best Checkpoint (EMA Weights) : iteration 6 (k-NN Accuracy 4.50 %)

iteration,k-NN Accuracy,k-NN Balanced Accuracy,k-NN Macro F1,Effective Rank,Representation Standard Deviation, ...
3,0.02,0.01868131868131868,0.01696329813976873,1.5613624159088184,0.031186558306217194, ...
...
12,0.045,0.043104831676260245,0.04132859204287776,4.229139068133121,0.22579507529735565, ...
```

### Step 5.6 — `run_test_evaluation()` for each checkpoint
Each checkpoint prints two blocks like Step 4.12. This table gives the global metrics of the four checkpoints on the 200 images.

| Iteration | Weights | k-NN Accuracy | k-NN Balanced Accuracy | k-NN Macro F1 | Effective Rank | Representation Standard Deviation |
|---|---|---|---|---|---|---|
| 12 | student | 4.50 % | 4.31 % | 4.13 % | 4.2291 | 0.2258 |
| 12 | teacher | 3.50 % | 3.12 % | 2.84 % | 3.8782 | 0.2254 |
| 9 | student | 2.00 % | 2.50 % | 1.83 % | 3.9989 | 0.2580 |
| 9 | teacher | 1.50 % | 1.05 % | 1.08 % | 3.7606 | 0.2162 |
| 6 | student | 4.00 % | 3.73 % | 3.50 % | 3.0883 | 0.1548 |
| 6 | teacher | 4.50 % | 4.31 % | 3.91 % | 2.7560 | 0.1290 |
| 3 | student | 2.00 % | 1.87 % | 1.70 % | 1.5614 | 0.0312 |
| 3 | teacher | 1.50 % | 1.65 % | 1.25 % | 1.5418 | 0.0294 |

The effective rank and the spread grow from iteration 3 to 12 (Step 4.9). The k-NN accuracy only moves around chance (2.86 %) on 200 images: one image is 0.50 %.

On the same 200 images without labels (`test_unlabelled_200`), a yellow block counts the 200 samples kept without class (`Samples Without A Single Mapped Category, Kept Without Class`). The k-NN is skipped (`Labelled Test Images : 0 of 200`, `k-NN : skipped, no labelled test image`) and the best checkpoint is chosen by `Effective Rank` (4.2291 at iteration 12, 3.8782 for the teacher). Without labels there is no class table nor `class_metrics.csv`, the samples are captioned `unlabelled`, and the MLflow run has 6 metric keys. This split has its own folder (`Checkpoint_Evaluation_split_doc_run_test_unlabelled_200`), whose `evaluation_summary.csv` holds the row of iteration 12 and 6 columns.
