# Training Reference

Should you need the details of a training run, this reference completes the [Training](../../README.md#training) and [Transfer Between Runs](../../README.md#transfer-between-runs) sections of the README.

## Table Of Content
To find your way in this reference, the sections are:
- [Launching A Run](#launching-a-run)
- [Run Folder](#run-folder)
- [Console Output](#console-output)
- [Stopping And Resuming](#stopping-and-resuming)
- [Distributed Training](#distributed-training)
- [Data Augmentation](#data-augmentation)
- [Viewing The Input Images](#viewing-the-input-images)
- [Viewing The Training Targets](#viewing-the-training-targets)
- [Checking The Anchor Coverage](#checking-the-anchor-coverage)
- [Benchmarking The Speed](#benchmarking-the-speed)
- [TensorBoard Monitoring](#tensorboard-monitoring)
- [Moving Average Of The Weights](#moving-average-of-the-weights)
- [Starting Weights](#starting-weights)
- [Attention Blocks](#attention-blocks)
- [Transfer Between Runs](#transfer-between-runs)
  - [Adding Classes](#adding-classes)
- [Knowledge Distillation](#knowledge-distillation)
  - [Teacher On Every Image](#teacher-on-every-image)
  - [Ignored Boxes And Teacher Metrics](#ignored-boxes-and-teacher-metrics)
  - [Detection Students With And Without Teacher](#detection-students-with-and-without-teacher)
  - [Instance Segmentation Students With And Without Teacher](#instance-segmentation-students-with-and-without-teacher)

## Launching A Run
Before anything starts, the launch checks the configuration and applies fixed loader and memory settings.
- A missing `--configuration_path` file or an invalid configuration stops the program with the list of every problem. Removed settings are refused ([Fixed Settings](configuration_reference.md#fixed-settings)).
- Each loader uses 1 worker and prepares 2 batches. The validation loader exists only when `validation_iteration_ratio` is above 0 (or for the diagnosis modes).
- Batches go to pinned memory only with a discrete CUDA GPU (`uses_pinned_memory` of `vision_training/data/loaders.py`). The DGX Spark shares one memory with the processor.
- Forward passes run in bfloat16; weights and test evaluation stay in float32.
- The launch adds `expandable_segments:True` to `PYTORCH_CUDA_ALLOC_CONF`. Without it, the changing shapes of sequence batches make the allocator reserve more and more memory.

## Run Folder
To find your way in a run, the tree shows what each file holds.

```text
<experiment_folder>/<run name>/
├── training_configuration.yaml        # Configuration of the last start
├── training_configuration_until_iteration_<n>.yaml  # Configuration up to iteration n, kept by a resume that changed it
├── data.json                          # Class counts per split, data folders, SHA-256 of labels.json, list of images
├── data_until_iteration_<n>.json      # Data up to iteration n, kept by a resume whose data changed
├── label_dictionary.json              # Class index of every category, the classes of the run
├── anchor_recall.csv                  # Anchor recall of the training and test objects, first launch (DET, INS)
├── anchor_recall.png                  # The same tables drawn, recalls shaded from red to green (DET, INS)
├── Input_Samples/                     # First 10 samples of every split as fed to the network
│   ├── Training/, Validation/, Test/
│   └── samples.json                   # Source, labels, augmentations and input size of every sample
├── Input_Samples_until_iteration_<n>/ # Kept by a resume that changed the configuration or data
├── Weights/
│   ├── full-checkpoint                # Registry of the saved checkpoints
│   └── Iteration_<n>/model_<n>.pt     # Weights, optimizer state, moving average and metadata
├── Tensorboard/Train/, Validation/, Test/, Test_EMA/
├── Results.txt                        # Report of every evaluated checkpoint
├── evaluation_curves.png              # Headline metric of every evaluation
├── Evaluation/
│   ├── evaluation_summary.csv         # Every test scalar of every evaluated iteration
│   └── Iteration_<n>/[EMA/]           # Evaluation files of iteration n
├── Checkpoint_Evaluation/             # Same layout, written by scripts/evaluation/evaluate_checkpoint.py
├── Checkpoint_Evaluation_split_<name>/ # Same layout, for a split other than the test split
├── Checkpoint_Evaluation_nms_<name>/  # DET or INS run evaluated with another final NMS
└── mlflow_run.json                    # MLflow run, with the tracking on
```

The files work as follows:
- **Checkpoints**: one every `intermediate_weight_saving_iterations` (0 for none), and one evaluated on the test split every `weight_saving_iterations`. `Iteration_<n>` holds n training steps. The evaluation files are listed in [Evaluation Outputs](configuration_reference.md#evaluation-outputs).
- **`evaluation_summary.csv`**: one row per iteration, written by `update_evaluation_curves` (`vision_training/evaluation/evaluation_curves.py`). A checkpoint evaluated again replaces its row.
- **`evaluation_curves.png`**: the headline metric (`Accuracy` for CLS, `mAP@0.5/area` for DET, …) of both weights, the best iteration ringed, the averaging window shaded.
- **`label_dictionary.json`**: the class index of every category, also stored in every checkpoint. Evaluation, export and loading tools read it, so editing the mapping file never changes the classes of a run.
- **`data.json`**: written at the start and sent to MLflow. It lists the classes in index order (background first for DET, INS and SEG), with their categories, keypoint names for KPT, and counts per split.

The excerpt shows two classes of a `data.json`.

```json
"classes": [
  {"class_index": 0, "class_name": "square", "category_ids": [1], "images": {"train": 55540, "validation": 5581, "test": 5543}},
  …
]
```

The table gives what is counted per class in each task.

| Task | Counted per class |
|---|---|
| CLS, SSL | `images`, a multi-label image counting once per class |
| DET, INS, KPT | `images` holding the class, and its `annotations` |
| SEG | `images` whose mask holds the class |
| M2O | `sequences` |
| M2M, SEL | `frames` |
| CMP | `pairs` |

So that a run can be checked against what it was fed, `Input_Samples/` is written before the first iteration of a new run (`BaseTrainer.save_input_samples`, `vision_training/trainers/input_samples.py`).
- **Samples**: the first 10 of every split by identifier (`NUMBER_INPUT_SAMPLES`), the same at every launch. An unreadable sample is recorded with its error.
- **Images**: the windows of the [input viewer](#viewing-the-input-images). Training samples are augmented as by the training step, and the random states restored afterwards. SSL training and validation images show their two global views and their first 2 local views.
- **Resume**: the folder stays as it is when nothing changed. When the configuration or data changed, it is kept as `Input_Samples_until_iteration_<n>` and the samples written again.
- **Cost**: 0.2 to 0.9 seconds for the tiny synthetic runs, 1.0 second at 1024 pixels for detection.

## Console Output
Each time a run starts, the console prints the run name with links to its files, the changes since the last start, the transferred components, the splits, the main settings, the model summary and the Export Sizes. The Export Sizes of launch files can be printed without training them by `scripts/deployment/estimate_export_sizes.py` ([Export Sizes](control_panel_reference.md#export-sizes)). A transferred component shows its source and learning rate:

```text
- Pretrained Backbone     : file:///…/experiments/CLS_IN-KAR-256_…_HFLAT.512.256-HLN-CWB_MC1000
    - Source Iteration    : last saved checkpoint
    - Frozen              : False
    - Norm. Layers Frozen : False
    - Learning Rate       : 0.0005 (multiplier 0.5 x 0.001)
```

- **Every `information_dump` iterations**: the interval averages of samples seen, throughput, losses, metrics and duration. Rates are percentages, `94.03 %`, with their change in points, `+0.52 %`. Values and changes are aligned on their decimal point (`format_metric_line` of `metric_tracking.py`).
- **Dropped batches**: a batch that fails to load is skipped, each distinct error printed once. More than 20 drops among the last 200 fetches of a split (`MAXIMUM_DROPPED_BATCHES_IN_WINDOW`, `DROPPED_BATCH_WINDOW`) stop the training.

```text
Training Batch Dropped : The image cannot be read : <file>
- Dropped Batches Since The Last Summary : Training 2, Validation 1 (their loading failed, see the errors printed above)
```

- **Every `weight_saving_iterations` iterations**: the evaluation report, appended to `Results.txt`, then the `EMA Weights` report. In the console, the classification report writes `Accuracy`, `Balanced Accuracy`, `Macro F1` and `Top-5 Accuracy` as badges: bold black text on a background going from red (0 %) to green (100 %). The rates of its per-class tables are written in the same colours. `Results.txt` stays plain text. The colours of the reports and panels stay when the console goes through `| tee`, and `NO_COLOR=1` turns them off.

The two figures show the launch information and an interval summary.

<p align="center">
  <img src="../../README/experiment_launch_information.png" width="100%" />
</p>

<p align="center">
  <img src="../../README/interval_summary.png" width="100%" />
</p>

## Stopping And Resuming
In case a run has to stop, the rules below say what is saved.

**Stopping**
- Ctrl+C saves a checkpoint of the last step. When this step is a multiple of `weight_saving_iterations` and its test evaluation was not done, the console says so, to evaluate it with [evaluate_checkpoint.py](tools_reference.md#evaluating-checkpoints).
- An iteration fails after 10 failed batch fetches in a row. A batch with a NaN or infinite loss is skipped without optimizer step. More than 5 failing iterations in a row stop the training, with a checkpoint.
- A failed save, a failed test evaluation or a split dropping too many batches stop the training at once: `Critical Error At Iteration <n>, Exiting: <error>`.
- A split giving no batch is refused at launch.

**Resuming**
- Launching the same configuration again continues from the last checkpoint, with its optimizer state. `number_iterations` is the run total: from 5000 with 8000, it trains iterations 5001 to 8000.
- Only settings without a [run name](configuration_reference.md#run-names) token may change; any other change starts a new run folder.
- The run keeps the classes of its `label_dictionary.json`, with a warning when the mapping file now gives others.
- The changed settings are printed, and the previous configuration kept:

```text
- Previous Configuration  : file:///…/training_configuration_until_iteration_72500.yaml
- Changed Settings        : Since Iteration 72500
    - ExperimentConfiguration.learning_rate        : 0.0002 -> 0.0001
    - Backbone.pretrained.learning_rate_multiplier : 0.5 -> 1.0
```

- A `labels.json` whose SHA-256 differs from `data.json` stops the resume, unless `ExperimentConfiguration.allow_data_change_on_resume: true`. The previous record is kept as `data_until_iteration_<n>.json`.

**Restarting**: to train the same settings from scratch, set another `run_name_suffix` or `experiment_folder`, or move the run folder away.

## Distributed Training
Should you need to train one run on several GPUs, on one machine or on two DGX Sparks, launch it with `torchrun`. Every GPU runs one process (`vision_training/trainers/distributed.py`).

```bash
# One machine with 2 GPUs
.venv/bin/torchrun --nproc_per_node=2 --shutdown_timeout=3600 -m vision_training.main --configuration_path="vision_training/configurations/classification/my_configuration.yaml"

# Two DGX Sparks: the same command on each, --node_rank=0 on the first Spark and --node_rank=1 on the second
NCCL_SOCKET_IFNAME=<interface> .venv/bin/torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 --master_addr=<address of the first Spark> --master_port=29500 --shutdown_timeout=3600 -m vision_training.main --configuration_path="vision_training/configurations/classification/my_configuration.yaml"
```

**Batches**
- Every GPU takes the whole `batch_size`. Two GPUs train 2 × `batch_size` samples per step.
- The learning rate, the run name and `number_iterations` stay as configured.
- Every process reads its own share of the training, validation and unlabelled samples, in a new order at every pass. The first process evaluates the whole test split.
- Batch normalization keeps its statistics per GPU, over the whole batch of the GPU. The statistics of the first process are the saved ones.

**Machines**
- Every machine needs the configuration file, the data, the pretrained runs, the teacher run and, to resume, the run folder at the same paths.
- A process finding another checkpoint, other classes or another number of samples stops the launch with the differences.
- The first process alone writes the run folder, TensorBoard, MLflow (`Derived.number_processes`), the console summaries and the checkpoints. The others wait for it.

**Stopping**
- Ctrl+C, or `kill -INT` of `torchrun`, stops every process at the end of the same iteration. The first one saves the last checkpoint.
- `--shutdown_timeout` is the number of seconds `torchrun` waits before killing the processes (30 by default). Set it above the longest test evaluation.
- A NaN or infinite loss in one process skips the step in every process.
- Any other error of one process ends every process: `DistributedTrainingError`. The run resumes from its last checkpoint, which the first process saves when the error is its own.
- A checkpoint resumes on any number of GPUs.
- The diagnosis modes and `evaluate_checkpoint.py` run in a single process.

## Data Augmentation
If one wishes to augment the training images, set `Data.data_augmentation.activated`. `probability` is the share of images augmented, and every type has its own `activated` and `probability`.
- It runs on the device before the forward pass (`vision_training/data/device_image_operations.py`).
- Geometric types move the boxes, masks and keypoints. `random_perspective` and `random_jigsaw` move the image only and are refused for DET, INS, SEG and KPT.
- Photometric types keep the targets, so `random_black_out` and `random_erasing` can hide an object.
- A sequence gets the same draws on all frames, unless `independent_frames` is on ([Sequence Tasks](tasks_reference.md#sequence-tasks-m2o-m2m-cmp-sel)).
- Strengths are fixed in `SUPERVISED_AUGMENTATION_STRENGTHS` and `SELF_SUPERVISED_AUGMENTATION_STRENGTHS` ([SSL views](tasks_reference.md#self-supervised-learning-ssl)). Intensities are levels of [0, 255] images.

The table gives the types whose strength differs between the supervised and self-supervised tasks.

| Type | Supervised tasks | Self-supervised task |
|---|---|---|
| `random_crop` | 75 % to 100 % of each side, same aspect ratio | 32 % to 100 % of the image area for a global view, 5 % to 32 % for a local view, aspect ratio x1/2 to x2, inside the image window (no letterbox bars) |
| `random_rotation` | -5 to 5 degrees | -10 to 10 degrees |
| `brightness_contrast_saturation` | brightness +-40 levels, contrast and saturation x0.7 to x1.0 | all three x0.6 to x1.2 |
| `random_hue` | up to 18 degrees | up to 36 degrees |
| `random_noise` | Gaussian, standard deviation 20 levels | 30 levels |
| `random_plasma_shadow` | fractal shadow, quantity 0 to 0.5, up to 76.5 levels | quantity 0 to 0.3, up to 51 levels |
| `random_haze` | airlight 180 to 255 levels, 20 % to 60 % | 160 to 255 levels, 20 % to 70 % |
| `random_solarize` | pixels at or above 127.5 inverted | at or above 191.25, second global view only |
| `random_black_out` | grid cells blacked out with probability 0.2 | 0.35, second global view only |

The other types have the same strength in both:
- `random_aspect_crop`: 75 % to 100 % of width and height, drawn apart.
- `random_zoom_out`: image shrunk to 50 % to 100 % on a black canvas.
- `random_translation`: up to 25 % of the width, height or both.
- `random_left_right_flip`, `random_up_down_flip`: mirror.
- `random_90_rotation`: -90 or 90 degrees, square images only.
- `random_perspective`: corners moved inwards by up to 5 % of half the side.
- `random_jigsaw`: 2x2 pieces shuffled; size a multiple of 2.
- `clahe_augment`: clip limit 2.0 on 4x4 tiles. `sharp_augment`: unsharp mask, sigma 1.5, strength 3.
- `equalize_histogram_augment`: luminance. `equalize_bgr_histogram_augment`: one channel or all three. An image gets at most one of these two and `clahe_augment`.
- `gray_scale_augment`: grayscale on three channels. `random_colour_augmentation`: blue and red swapped.
- `random_gamma`: 0.8 to 1.25. `random_linear_illumination`: ramp of 12.75 to 38.25 levels.
- `random_blur`: 9x9 Gaussian, sigma 2.5. `random_motion_blur`: line of 5 to 15 pixels, angle 0 to 180 degrees.
- `random_erasing`: black rectangle of 2 % to 15 % of the area.

Should you need to see a type at both strengths, `scripts/data/visualize_augmentation_strengths.py` writes one `<type>.png` per type. `--split_folder` and `--output_folder` are required; the configuration defaults to the synthetic shapes classifier, with 4 images and the seed 0. `--group_key` names the group of a sample that says where its image comes from, so that the images come from different sources.

```bash
# Draw every augmentation type at both strengths on 4 validation images
uv run python -m scripts.data.visualize_augmentation_strengths \
    --split_folder ~/Data/classifier_data/synthetic_shapes/validation --output_folder ~/Data/augmentation_examples
```

## Viewing The Input Images
Before a long training, `ExperimentConfiguration.diagnosis_modes.view_input_images: True` shows what the network receives. It opens a Training and a Validation window, each image with a panel of its targets and drawn augmentations.
- SSL runs show the two global views and the first 2 local views of every image.
- SPACE shows the next samples, ENTER exits without training.
- It needs a display and creates no run folder. Without a display, use the `Input_Samples/` of a run ([Run Folder](#run-folder)).

The figure shows the viewer; the animation shows boxes following the flips, rotations and zoom-outs.

<p align="center">
  <img src="../../README/input_viewer.png" width="100%" />
</p>

<p align="center">
  <img src="../../README/augmented_detection_samples.gif" width="100%" />
</p>
<p align="center"><em>Augmentation draws of <code>object_detection/configuration_example.yaml</code> on one image.</em></p>

## Viewing The Training Targets
Suppose a detector learns badly while its inputs look right: `ExperimentConfiguration.diagnosis_modes.view_training_targets: True` (DET, INS) shows what its losses are computed on. Every training batch is prepared and augmented as in training, then run through the model in training mode with its ground truth (`DetectionTrainer.view_training_targets`). Each image gets one window of three panels, with a strip of mask targets under them for INS:
- **Anchors**: the sampled positive anchors in green, 20 of the sampled negatives in red, the objects in white.
- **Proposals**: the 20 best proposals kept by the proposal filter, in yellow.
- **Sampled RoIs**: the positive RoIs in green, the ground truth boxes added to the proposals dashed, 20 negatives in red.
- **Mask targets** (INS): for every object, its positive RoI with the lowest box IoU. It shows the RoI crop with the target contour, the target (`build_mask_targets`) and the predicted mask of the object class.

The panel counts the anchors, proposals and RoIs, and gives one column per object: positive anchors, best proposal IoU, positive RoIs.
- The weights are those of the last checkpoint of the run when there is one, read only; otherwise the initial weights.
- The sampling is random, as in training, so two launches draw other negatives.
- SPACE shows the next image, ENTER exits without training. It needs a display and creates no run folder.

The figure shows an image of the README instance segmentation run at iteration 6,000.

<p align="center">
  <img src="../../README/training_targets.png" width="100%" />
</p>

Look for objects with few positive anchors (anchor scales or ratios too far from the object) or a low best proposal IoU. Also check the share of positive RoIs against `Detector.number_training_positives`.

## Checking The Anchor Coverage
Suppose a detector misses objects of one size: `ExperimentConfiguration.diagnosis_modes.compute_anchor_coverage: { activated: True, iou_threshold: 0.5 }` (DET, INS) prints, per split, level and object size, the share of objects whose best anchor overlaps them by at least `iou_threshold`, then exits.
- Splits are read from their annotations, no image loaded.
- The best anchor is the grid anchor nearest the object centre for every shape, computed exactly on the CPU.
- Sizes are the side of an object as a share of the input side, in bins that double from Extra Small (under 1/16) to Extra Large (1/2 and above) ([object sizes](metrics_reference.md#ap-and-map-by-object-size)). `Pixels` gives each bin at this input, `Share Of Side` in percent of the input side.
- Recalls are coloured from red (0 %) to green (100 %).
- It writes no file. The first launch of a run measures the training and test splits at `RegionProposal.foreground_iou_threshold.min` into `anchor_recall.csv` and `anchor_recall.png` ([Anchor Recall](metrics_reference.md#anchor-recall)).

The figure shows the console on the synthetic shapes.

<p align="center">
  <img src="../../README/anchor_coverage.png" width="100%" />
</p>
<p align="center"><em>On <code>object_detection/configuration_synthetic_shapes.yaml</code>, the anchors of blocks 5, 6 and 7 cover 64.04 % of the training objects, but 8.11 % of the Extra Small ones (under 1/16 of the side).</em></p>

Read the `All Levels` column size by size. An object under `RegionProposal.foreground_iou_threshold.min` in every level gets only its single best anchor as foreground. Small objects ask for smaller scales on a finer level, large ones for a larger scale, elongated ones for other `aspect_ratios`. The three splits should give close shares.

## Benchmarking The Speed
Before training an architecture, `ExperimentConfiguration.diagnosis_modes.benchmark_speed: True` measures how fast it trains and infers when the data never waits, then exits (`BaseTrainer.benchmark_speed`, `vision_training/trainers/speed_benchmark.py`). It writes nothing to the run folder.
- **Memory**: `limit_process_memory` caps PyTorch at the free memory minus a margin: 40 GB on an integrated GPU (`INTEGRATED_GPU_MEMORY_MARGIN_BYTES`), 2 GB on a discrete one (`DISCRETE_GPU_MEMORY_MARGIN_BYTES`).
- **Largest batch size**: `find_largest_batch_size` doubles, then bisects to within 1/16, up to `MAXIMUM_BENCHMARK_BATCH_SIZE` (2048).
- **Inference**: the last checkpoint is loaded when there is one. Each way of running the model is timed at batch 1, the configured batch and the largest. Two run inside the repository: the test evaluation (`predict_batch`) and the network before export (the reference of the speed-up). Four are served by Triton: the TorchScript file, and the ONNX file on ONNX Runtime CUDA and on TensorRT FP32 and FP16. The ONNX rows need `onnxruntime-gpu`.
- **Training**: `run_training_step` is timed at the configured and largest batch sizes. The training time of `number_iterations` is a lower bound (loading, validation and evaluations left out).
- **Timing**: `measure_iteration_time` warms up 2 seconds, then times 5 windows over 5 seconds. Every cell is the median window. A cell whose windows spread more than 10 % (`UNSTEADY_SPREAD`) gets a `*`.

In order to follow a run, the console opens with a panel listing the numbered steps. Each step then prints one progress line: the batch sizes tried (`64 fits   256 too large`), or each format with its timed batch sizes (`1 done   64 done`).

The report has three panels:
- **What Was Measured**: the GPU, the memory, the batch, the weights and the timing.
- **Training**: one row per batch size, with the milliseconds per step, the samples per second and the peak memory.
- **Inference**: one row per way of running the model and one column per batch size. Batch 1 gives the milliseconds per sample (the latency of one request). The other columns give the samples per second. The last column gives the speed-up over the network before export.

## TensorBoard Monitoring
To follow a run live, open TensorBoard on its folders, listed below.

| Folder | Written | Content |
|---|---|---|
| `Train` | every iteration | losses in the `Loss` section (`Loss/Total`, `Loss/Classification`), other batch metrics under their names (`Accuracy`), `Learning Rate` |
| `Validation` | every `validation_iteration_ratio` iterations, no folder at 0 | the same losses and batch metrics on a validation batch |
| `Test` | every evaluation | test scalars as `Test/<name>` (`Test/Accuracy`) or `Test <name>` for a name with `/` (`Test Precision/<class>`, `Test mAP@0.5/area`), images as `Test Images/<name>` (`Test Images/Confusion Matrix`) and `Test Samples/<sample>` |
| `Test_EMA` | every evaluation, moving average on | the `Test` tags of the averaged weights |

TensorBoard sorts its sections alphabetically, so the training sections come first, every test section last, and a test curve never shares a chart with the training curve of the same name (`tensorboard_tags.py` of `vision_training/tracking/`). `Results.txt`, MLflow (`test/<name>`, `test_class/<name>`) and `evaluation_summary.csv` keep the plain names. `read_test_curves` (`evaluation_curves.py`, used by the scripts reading the test curves) and the control panel read these tags and those of older runs under the plain names; a run resumed across the renaming has its points merged.

## Moving Average Of The Weights
Should you need a model smoothed over its last iterations, `Optimization.exponential_moving_average` keeps an average of the weights next to the trained ones (`ExponentialMovingAverage` of `vision_training/trainers/weight_averaging.py`).
- After every optimizer step: `ema_weights = decay × ema_weights + (1 − decay) × current_weights`, batch normalization statistics included.
- It looks back about 1 / (1 − decay) iterations: about 100 at 0.99, 1,000 at 0.999, 5,000 at 0.9998.
- The n-th update uses min(decay, (1 + n) / (10 + n)), so the random starting weights fade quickly. A run of 15,000 iterations at 0.9998 ends on a decay of 0.9994, about 1,670 iterations.
- It costs the memory of one more model. It is saved in every checkpoint and gives no run name token.
- Validation curves use the trained weights. The [export](tools_reference.md#export) takes the averaged ones with `use_averaged_weights`.

Every test evaluation scores the trained weights, then the averaged ones. The averaged results go to `EMA/` subfolders, `Test_EMA` in TensorBoard, `test_ema/` in MLflow, `ema_` columns of `evaluation_summary.csv`, and the orange curve of `evaluation_curves.png`.

The figure shows how many trained weights one averaged model mixes.

<p align="center">
  <img src="../../README/moving_average_window.png" width="100%" />
</p>
<p align="center"><em>Decay 0.9998, iteration 15,000. Left: share of the average held by every 100 iterations; the warm-up lowered the last decay to 0.9994, so the last 1,668 iterations carry 65 %. Right: the window 1 / (1 − decay) of every update. Drawn by <code>documentation/presentation/figures/plot_moving_average_window.py</code>.</em></p>

## Starting Weights
Suppose a run trains some of its layers from scratch: `Optimization.weight_initialization` chooses their starting weights for the whole model, once (`initialize_weights` of `vision_training/models/components/weight_initialization.py`).
- `"pytorch"` (every shipped configuration): the default weights each layer draws when it is built.
- `"he"`: every convolution and linear layer is drawn again from a normal law of variance 2 / fan_in, the He initialization for ReLU (He et al., 2015), with biases at 0. It is 6 times the variance of the PyTorch default, which matters most for layers without normalization after them.
- The base trainer applies it right after `build_model()`. The components loaded from another run (`pretrained`) then replace their weights, and a resumed run loads its checkpoint, so only the parts trained from scratch keep it.
- Kept as built: the normalization layers (scale 1, shift 0), the attention layers, and the last convolution of the keypoint heads, started at the prior probability (`keep_initialization`).
- It gives no run name token and changes nothing on resume.

## Attention Blocks
Should a backbone mix convolutions and transformer layers, `Backbone.modules.attention_starting_block: k` turns blocks `k` to N into attention blocks. Blocks 1 to `k-1` stay convolution blocks and give the tokens. Section 5 of [improving_grade.md](../improving_grade.md#5-hybrid-attention-blocks-in-the-backbone) says why, which block to start from and which benchmark is still to run.
- Each block of `[layers, channels]` holds `layers` pre-norm layers: `x + Attention(LayerNorm(x))`, then `x + MLP(LayerNorm(x))`.
- Heads have 32 channels (`ATTENTION_HEAD_CHANNELS`). The MLP is 4 times wider, with GELU.
- A 3×3 depthwise position convolution follows the first layer, so the block reads any image size.
- A layer normalization closes the block, then the same 2×2 max pooling as a convolution block.
- A 1×1 convolution changes the channel count when the block starts with another one.
- Every token attends to every token of its map. The first attention block takes at most 4,096 tokens (`MAXIMUM_GLOBAL_ATTENTION_TOKENS`), a 64×64 map.
- `k` is at least 4 (`ATTENTION_MINIMUM_STARTING_BLOCK`). The finer blocks, read by the mask heads and the first decoder levels, stay convolutional.
- The attention layers draw their weights from a truncated normal of standard deviation 0.02 and keep them whatever `weight_initialization`.
- The weight decay leaves out the position convolutions, as it leaves out the positional embeddings (`UNDECAYED_PARAMETER_NAMES`).
- `null` keeps convolution blocks only, as in the shipped configurations of every task but SSL, whose two files set block 4. The run name gets `ATT<k>`.

## Transfer Between Runs
If one wishes to start a component from a trained run, set the `pretrained` block of its section. The table lists the sections that accept one.

| Section | Component | From the tasks |
|---|---|---|
| `Backbone` | backbone | any task |
| `TemporalModel` | temporal module | M2O, M2M, CMP, SEL |
| `ClassificationHead` | classification head, class layer with `class_layer: True` | CLS, M2O, M2M, CMP, SEL |
| `SegmentationDecoder` | U-Net decoder, class layers with `class_layers: True` | SEG |
| `Neck` | feature pyramid or path aggregation neck | DET, INS |
| `RegionProposal` | region proposal heads | DET, INS |
| `Detector` | detection heads, class layers with `class_layers: True` | DET, INS |
| `MaskHead` | mask heads, class layers with `class_layers: True` | INS |
| `HRNet` | high resolution network | KPT |
| `KeypointHead` | heatmap and tag head, keypoint channel layers with `class_layers: True` | KPT |

The settings defining the layers must match, which is checked at launch. The image size may differ, except after `flatten`. The table lists what must match per component.

| Component | Settings that must match |
|---|---|
| Backbone | `input_channels`, `convolutions`, `modules`, `normalization`, `last_max_pooling`; when one backbone's blocks start the other's, the shared blocks are loaded |
| Temporal module | `type`, the channels of the last backbone block, and the settings of the type: `hidden_size` for every type, `number_layers` for all but `attention_pooling`, `bidirectional` for `gru` and `lstm`, `number_heads` and `positional_embedding` for `transformer`, `kernel_size` for `temporal_convolution`; `maximum_sequence_length` for a transformer with positional embedding |
| Classification head | `fully_connected`, `fully_connected_normalization` |
| Temporal module and classification head | `ClassificationHead.global_pooling` when one of the runs uses `flatten`, and the image size when both do |
| Segmentation decoder | `upsampling`, `convolutions`, `modules`, `feature_map_normalization`, the channels of the backbone blocks |
| Neck | `type` (not `none`), `output_channels`, `normalization`, the detection levels and the channels of their backbone blocks |
| Region proposal, detection and mask heads | detection levels and their head settings, anchors per position, `shared` (a run written before it has one head per level), normalization, modules, the same `Neck.type` and, with a neck, `Neck.output_channels`; for the mask heads, also `mask_resolution`, `upsampling` and the finer inputs, with `image_branch_convolutions` at `[0, 0]` since the image branch is not transferred |
| High resolution network | `base_width`, `modules_per_stage`, `blocks_per_branch`, `modules`, `normalization`, channels of the last stem block |
| Keypoint head | `higher_resolution`, `hidden_width`, `HRNet.base_width`; `HRNet.normalization` with a hidden width above 0 or `higher_resolution`; `HRNet.blocks_per_branch` and `HRNet.modules` with `higher_resolution`; with `class_layers: True`, every channel must predict the same keypoint of the same class |

The transfer follows these rules:
- A detection run can initialise an instance segmentation run, whose mask heads train alone with the rest frozen.
- Heads trained behind a neck read its outputs. Load the neck from the same run and iteration (`Neck.pretrained`); otherwise the launch warns that the heads read another neck.
- A deeper backbone starts with the source blocks; its next blocks stay random. `freeze`, `freeze_normalization_parameters` and `learning_rate_multiplier` apply to the loaded blocks only, stored as `pretrained_backbone_blocks` in every checkpoint.
- A backbone with [attention blocks](#attention-blocks) loads its convolution blocks from a convolutional source of any depth. Its attention blocks stay random, as the next blocks of a deeper backbone. A source with attention blocks, a self-supervised run for instance, loads whole into the same backbone. It gives its convolution blocks to a convolutional backbone of any depth, whose next blocks stay random. A backbone starting attention at another block is refused.
- A resumed run does not load the pretrained component again.
- The averaged weights of the source are loaded when it kept a [moving average](#moving-average-of-the-weights) and the new run has one on.
- `experiment_folder: pretrained_models/<name>` names a [published model](../../README.md#pretrained-models), taken from the root of the repository and downloaded by a new run when missing or outdated. It holds one set of weights, the averaged ones when its run kept a moving average, loaded whatever the new run keeps ([details](tools_reference.md#pretrained-models)).
- With `class_layer: False` (the default), a classification head loads its hidden layers only; its class layer stays random. A head without hidden layer needs `class_layer: True`.
- Detection, mask and keypoint heads do the same with `class_layers: False`, so a detector trained on other classes still gives its convolutions.
- The run name tokens are in [Run Names](configuration_reference.md#run-names).

### Adding Classes
Should a new run need more classes than its source, or the same classes in another order, a component loaded with its class layers can still initialise it.
- Every source class must be a class of the new run, compared by name from the `data.json` of both runs.
- When the source classes come first in the same order, append the new classes at the end of the label mapping file.
- Otherwise each source class is found by name, e.g. the 1,000 ImageNet-1k classes among the 21,842 merged ImageNet classes. A missing source class stops the run.
- The other classes keep random rows, which may disturb the source classes at first. The console prints the kept and added classes.
- A source run without class names gives its classes as the first classes of the new run, with a warning.

The table lists the layers moved by class.

| Layer | Section |
|---|---|
| Class layer of the classification head | `ClassificationHead` with `class_layer` |
| Classification and box regression layers of the detection heads | `Detector` with `class_layers` |
| Mask prediction layer of the mask heads | `MaskHead` with `class_layers` |
| Final class layer and deep supervision layers of the decoder | `SegmentationDecoder` with `class_layers` |
| Last heatmap and tag convolutions (same keypoints required, never moved by name) | `KeypointHead` with `class_layers` |

On the synthetic shapes (9 classes extended to 20, stage 14 of `documentation/architecture_benchmarking/classification/experiment_plan.md`), the averaged weights reached 81.90 % accuracy on the new classes at iteration 250, and 99.86 % on the source classes. The trained weights reached 75.13 % and 94.88 %.

## Knowledge Distillation
Should a small model need to work nearly as well as a large one, a trained teacher run teaches it through the `Distillation` section of the classification (CLS), object detection (DET), instance segmentation (INS), sequence classification (M2O), sequence labelling (M2M) and semantic segmentation (SEG) configurations (Hinton et al., 2015, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)).

The student learns the teacher probabilities as follows:
- The teacher runs frozen, in evaluation mode, on the augmented images the student sees, resized to its own input size.
- Both logits are divided by the temperature T. The distillation loss is the KL divergence from the teacher probabilities to the student ones, times T² (`compute_distillation_loss` of `vision_training/losses/distillation_losses.py`).
- A higher T spreads the probabilities, so the student also learns which wrong classes the teacher finds close.
- CLS: the teacher classifies every image of a training batch. With `unlabelled_images_only` True, it classifies the images without labels only, which needs `unlabelled_data_folder`. The distillation loss compares the two on the images it classified. The total loss is (1 − `weight`) × the classification loss of the labelled images + `weight` × the distillation loss.
- CLS with `unlabelled_images_only` True: both losses are means, so the few unlabelled images carry `weight` of the total loss. With 320 labelled and 32 unlabelled images, each unlabelled image weighs 10 times a labelled one at `weight` 0.5.
- M2O: as CLS, on whole sequences. The teacher gets the frames of every sequence, resized to its input size, with their sequence mask. `unlabelled_images_only` True keeps it on the sequences without labels.
- M2M: as M2O, on every frame. The distillation loss compares the two on every real frame of the sequences the teacher classified, the frames without class included and the padding frames left out. The classification loss counts the labelled frames of the labelled sequences.
- M2M: a teacher reading the frames in both directions can teach a causal student, each keeping its own temporal module.
- SEG: as CLS, on every pixel. The pixel logits of the teacher are brought back to the size of the student, then the distillation loss compares the two on every pixel of the images the teacher segmented, the pixels without class included.
- SEG: the cross entropy is multiplied by 1 − `weight` and the distillation loss weighs `weight`. The Dice, Lovász, boundary and deep supervision losses are unchanged.
- DET: the teacher classifies the proposals sampled by the student, background included, each at the level of its best teacher anchor (`TwoStageDetector.classify_proposals`). `detection_classification_loss` is multiplied by 1 − `weight`, the distillation loss weighs `weight`, and the box losses are unchanged.
- DET: with `unlabelled_images_only` True, the teacher runs on the images without labels only, and the two detectors are compared on these images. The uncertain teacher detections can be ignored ([Ignored Boxes And Teacher Metrics](#ignored-boxes-and-teacher-metrics)).
- INS: as DET, with an INS teacher. `mask_loss` keeps its weight, and the masks have no distillation loss ([Instance Segmentation Students With And Without Teacher](#instance-segmentation-students-with-and-without-teacher)).

In case you have images without labels, `unlabelled_data_folder` adds them to the training (required with a teacher on the unlabelled samples only):
- Every image of the folder and its subfolders is read; other files (a `labels.json`, notes) are left out.
- M2O and M2M: every folder holding images is one sequence, its frames in file name order (`frame_2` before `frame_10`). The `data` folder of a sequence split can be given as it is.
- M2O and M2M: a sequence longer than `Data.sequence_settings.maximum_sequence_length` is left out with a red warning. The labelled and unlabelled sequences of a batch are padded to the longest one.
- Every training batch gets `unlabelled_batch_size` of them, resized like the splits and augmented with the labelled images. The folder must hold at least one batch.
- SEG: give a folder of images only, since the masks of a labelled split are image files too. A run trained on tiles (`Data.tiling`) cuts one random tile out of every unlabelled image, like its training images.
- CLS, M2O, M2M and SEG: they get the distillation loss only. For SEG, every pixel of their masks is ignored, so the other losses and the batch metrics count the labelled images alone.
- DET: the teacher detections at or above `pseudo_label_score_threshold` become their boxes, those narrower or lower than 1 pixel (`MINIMUM_BOX_SIDE`) left out. Every loss of the detector trains on them.
- INS: as DET, and the masks of these teacher detections become their masks. Each is pasted inside its box and cut at the `MaskHead.inference.mask_threshold` of the teacher run, so the mask loss trains on them too.
- Validation and test batches never hold them. A validation batch is seen wholly by the teacher, so its distillation loss and agreement are measured on held-out samples.

The teacher must match the student:
- Same task, same class names in the same order (the `data.json` of both runs), same `Data.image_settings.keep_ratio`. The architecture and the image size may differ.
- M2O and M2M: a teacher whose transformer learns frame positions (`TemporalModel.positional_embedding`) needs a `maximum_sequence_length` at least as large as the one of the student. The other temporal modules take any length.
- SEG: both runs train on whole images, or both on tiles (`Data.tiling.activated`). With tiles, both need the same `Data.tiling.scale` and `Data.image_settings.size`, so the teacher sees the tiles of the student as they are.
- It is loaded at every training launch, a resumed run included, so its run folder must stay. A standalone evaluation and the diagnosis modes other than `benchmark_speed` never load it, and the exported student never needs it.
- A teacher run written before the section is converted first ([Fixed Settings](configuration_reference.md#fixed-settings)).

What the run shows:
- The run name gets the `KD` section, `KD-U` for a teacher on the unlabelled samples only, so the two never resume each other's run. The teacher, temperature, weights, scores and unlabelled images give no token, so they can change between two resumptions.
- The console names the teacher, its checkpoint, its input size, the loss weights, the unlabelled folder and the images or sequences the teacher classifies. For DET and INS with an unlabelled folder, it adds the two teacher box scores.
- TensorBoard tracks `Loss/Distillation` and `Teacher Agreement`, the share of the samples the teacher classified (frames for M2M, pixels for SEG, sampled proposals for DET and INS) whose most probable class is the one of the teacher.
- DET and INS also track `Teacher Boxes Per Image`.
- MLflow tags the run with `distillation_teacher`.

The defaults (T = 2, `weight` 0.5, CLS batches of 32 unlabelled images, M2O and M2M batches of 4 unlabelled sequences, SEG batches of 4 unlabelled images, DET and INS batches of 4 with a teacher score of 0.7) are usual starting points, not values tuned on this repository.

### Teacher On Every Image
When choosing which images the teacher classifies in a CLS run, **keep `unlabelled_images_only` False: the teacher on every image, labelled ones included, gave the best results**. It beat the teacher on the images without labels only in both batch compositions tried, and the student without teacher.

The five runs train the same small student (SE-ResNet, 14 MB exported) for 20,000 iterations on 7,053 labelled images of two classes. The teacher is a medium model (39 MB, 96.29 %), with T = 2 and `weight` 0.5, and 500,033 images without labels. Balanced accuracy of the averaged weights on 1,752 test images:

| Teacher classifies | Images per batch (labelled + unlabelled) | Best evaluation | Mean from 15,000 to 20,000 |
|---|---|---|---|
| **Every image (`KD`)** | **160 + 160** | **96.28 %** | **96.10 %** |
| Every image (`KD`) | 320 + 32 | 96.24 % | 95.98 % |
| Images without labels only (`KD-U`) | 160 + 160 | 95.93 % | 95.72 % |
| Images without labels only (`KD-U`) | 320 + 32 | 95.73 % | 95.35 % |
| No teacher | 320 + 0 | 95.49 % | 95.31 % |

- The best student matches its teacher with a file almost three times smaller.
- The mean of the last six evaluations is the fairer comparison, the best one being picked on the same test images.
- A likely reason: on 3,000 random images without labels, the teacher found the rare class on 0.6 % only, so they teach little about it. The labelled images hold the balanced, hard cases.
- Each setting was run once (December 2026). The gaps between the two `KD` runs, and between `KD-U` with 320 + 32 and no teacher, are too small to rank them.

### Ignored Boxes And Teacher Metrics
In case the teacher is unsure of an object of an unlabelled image, `pseudo_label_ignore_score_threshold` keeps it from being trained as background:
- The teacher detections from this score up to `pseudo_label_score_threshold` become ignored boxes.
- A background anchor or proposal with more than half of its area inside an ignored box is never sampled (`ignore_background_targets`). The foreground ones keep their object.
- null trains every region without a confident teacher box as background.

To judge the teacher during a run, two metrics are tracked on every batch:
- `Teacher Agreement`: the share of the compared proposals, background included, whose most probable class is the one of the teacher.
- `Teacher Boxes Per Image`: the teacher boxes given to the unlabelled images of a training batch, per image. On a validation batch, it counts the teacher detections of every image at or above the score.
- Near 0 boxes per unlabelled image, the score is too high for this teacher and the images are trained as empty.

### Detection Students With And Without Teacher
Before setting the distillation of a DET run, **give the teacher a folder of images without labels**. The class probabilities of the teacher with its boxes on unlabelled images gained about 9 points of mAP@0.5 over a run without teacher.

The runs train the same small student (660,967 parameters, 256 pixel images) for 4,000 iterations on batches of 32 synthetic shape images of 35 classes, tested every 1,000 iterations. The teacher is a larger detector at 512 pixels (77.78 % mAP@0.5 on the same test images), with T = 2, `weight` 0.5 and a teacher score of 0.7. Results on 5,000 test images holding 27,448 objects:

| Student | mAP@0.5 at 2,000 | mAP@0.5 at 3,000 | mAP@0.5 at 4,000 | mAP@[0.5:0.95] at 4,000 |
|---|---|---|---|---|
| No teacher | 25.36 % | 33.24 % | 49.51 % | 31.67 % |
| Class probabilities, run 1 | 31.51 % | 48.50 % | 54.04 % | 32.56 % |
| Class probabilities, run 2 | 38.96 % | 50.65 % | 52.45 % | 32.06 % |
| **Class probabilities, 8 unlabelled images per batch, run 1** | 36.05 % | 51.45 % | **56.95 %** | 35.71 % |
| **Class probabilities, 8 unlabelled images per batch, run 2** | 45.52 % | 54.65 % | **60.46 %** | 39.04 % |

- Two runs of one setting differ by 1.6 points of mAP@0.5 at 4,000 iterations, 3.5 points with the unlabelled images, and by 7 to 9 points at 2,000 iterations. A smaller gap ranks nothing.
- At 4,000 iterations the class probabilities gain 3 to 4.5 points over the run without teacher. The unlabelled images add about 5 points, on the means of the two runs.
- The students were still improving at 4,000 iterations. What the teacher brings on a full training was not measured.
- Not measured either: a DET teacher on the images without labels only (`unlabelled_images_only` True). The ignored boxes (`pseudo_label_ignore_score_threshold` 0.3) were only tried on one run of 2,000 iterations, where they changed less than the gap between two runs.
- The unlabelled images are 20,000 other images of the same data, read without their labels.
- The teacher about halves the training speed: about 63 images per second, and 52 with the unlabelled images, against 105 without it. Two runs trained at a time on a GPU shared with another training.
- `Teacher Agreement` ended between 87 % and 89 %, with about 2.15 teacher boxes per image.
- Each setting was run once or twice (December 2026).

In case you think of adding another distillation loss to a detector, three were measured in the same runs, then removed from the repository. None beat the gap between two runs:
- The bounded box regression of Chen et al., 2017 ([Learning Efficient Object Detection Models with Knowledge Distillation](https://proceedings.neurips.cc/paper/2017/file/e1e32e235eee1f970470a3a6658dfdd5-Paper.pdf)), on the foreground proposals: 53.85 % mAP@0.5 at 4,000 iterations.
- The attention transfer of Zagoruyko and Komodakis, 2017 ([Paying More Attention to Attention](https://arxiv.org/abs/1612.03928)), between the feature maps: 55.74 % and 53.05 %, and 55.58 % with the unlabelled images.
- The two together: 54.66 %, and 57.15 % with the unlabelled images.
- The distillation of the objectness of the region proposals, a choice of this repository, slowed the student in proportion to its weight: 41.61 % at 3,000 iterations with a weight of 1.0 and 45.13 % with 0.1, against 48.50 % to 50.65 % without it. At 4,000 iterations it gained nothing (52.83 % and 51.98 %).
- The three together ended at 49.38 %, the level of the run without teacher.

### Instance Segmentation Students With And Without Teacher
Suppose an INS student is to be distilled: **the class probabilities of the teacher are enough**. They gained 8 to 13 points of mask mAP@0.5 over a run without teacher.

The runs train the student of the section above with a mask head (756,727 parameters, 256 pixel images) for 4,000 iterations on batches of 32 synthetic shape images of 35 classes, tested every 1,000 iterations. The teacher is a larger instance segmenter at 512 pixels (88.09 % mask mAP@0.5 on the same test images), with T = 2 and `weight` 0.5. Results on 5,000 test images holding 27,448 objects:

| Student | Mask mAP@0.5 at 2,000 | Mask mAP@0.5 at 3,000 | Mask mAP@0.5 at 4,000 | Mask mAP@[0.5:0.95] at 4,000 | Box mAP@0.5 at 4,000 |
|---|---|---|---|---|---|
| No teacher | 23.30 % | 36.83 % | 46.05 % | 25.54 % | 48.30 % |
| **Class probabilities, run 1** | 33.03 % | 49.76 % | **58.62 %** | 34.22 % | 61.12 % |
| **Class probabilities, run 2** | 29.10 % | 41.44 % | **53.93 %** | 30.50 % | 56.37 % |

- Two runs of one setting differ by 4.7 points of mask mAP@0.5 at 4,000 iterations. A smaller gap ranks nothing.
- The masks follow the boxes: the mask mAP@0.5 is 95 % to 96 % of the box mAP@0.5 in every run.
- The students were still improving at 4,000 iterations. Not measured: a full training, or an INS student with images without labels.
- Each setting was run once or twice (December 2026).

Should you think of adding a distillation loss on the masks, one was measured in the same runs, then removed from the repository. It did not beat the gap between two runs:
- The teacher predicted the masks of the positive sampled proposals of the student. For the class of every proposal, the student learnt its softened mask probabilities pixel by pixel, a choice of this repository.
- With a weight of 1.0, two students ended at 50.66 % and 54.15 % of mask mAP@0.5 at 4,000 iterations. Their mean is 3.9 points under the one of the class probabilities alone (52.40 % against 56.28 %), inside the gap between two runs.
- With a weight of 0.25, one student ended at 56.66 %, between the two class runs.
- The masks stayed at 95 % to 96 % of the box mAP@0.5, and the speed was the same (48.2 images per second against 48.3 for two runs trained side by side).
