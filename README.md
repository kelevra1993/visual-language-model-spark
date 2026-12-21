# Visual Language Model Spark

<p align="center">
  <img src="README/tasks_overview.png" width="100%" />
</p>
<p align="center"><em>One evaluation sample image of every supervised task, from short runs on the synthetic datasets.</em></p>

## Table Of Content
- [Description](#description)
- [Prerequisites](#prerequisites)
- [Quick Start With Synthetic Data](#quick-start-with-synthetic-data)
- [Training](#training)
  - [Launching A Run](#launching-a-run)
  - [Configurations](#configurations)
  - [Run Folder](#run-folder)
  - [Run Names](#run-names)
  - [Stopping And Resuming](#stopping-and-resuming)
  - [Console And TensorBoard](#console-and-tensorboard)
  - [MLflow Tracking](#mlflow-tracking)
  - [Augmentation And Diagnosis Modes](#augmentation-and-diagnosis-modes)
  - [Moving Average Of The Weights](#moving-average-of-the-weights)
  - [Attention Blocks](#attention-blocks)
  - [Transfer Between Runs](#transfer-between-runs)
  - [Pretrained Models](#pretrained-models)
  - [Knowledge Distillation](#knowledge-distillation)
- [Tasks](#tasks)
  - [Label Files](#label-files)
- [Evaluating Checkpoints](#evaluating-checkpoints)
- [Control Panel](#control-panel)
- [Tutorials](#tutorials)
- [Deployment](#deployment)
  - [From A Checkpoint To A Served Model](#from-a-checkpoint-to-a-served-model)
  - [Export](#export)
  - [Input Contract](#input-contract)
  - [Triton Server](#triton-server)
  - [Serving Formats And Precision](#serving-formats-and-precision)
- [Tests](#tests)
- [Repository Structure](#repository-structure)
- [Metrics Explained](#metrics-explained)

## Description
If you are new to the repository, start from its tasks: it trains, evaluates and exports PyTorch models for nine vision tasks, plus a self-supervised task that pre-trains backbones.

| Code | Task | Input | Output |
|---|---|---|---|
| CLS | `classification` | one image | one class (multi-class) or several classes (multi-label) |
| DET | `object_detection` | one image | boxes with their class and score |
| INS | `instance_segmentation` | one image | the boxes of DET and the mask of every object |
| KPT | `keypoint_detection` | one image | the objects of the image with their class, keypoints and score |
| SEG | `semantic_segmentation` | one image | one class per pixel |
| M2O | `sequence_classification` | a sequence of frames | one class per sequence |
| M2M | `sequence_labelling` | a sequence of frames | one class per frame |
| CMP | `sequence_comparison` | a before and an after sequence | one class per pair |
| SEL | `frame_selection` | a sequence of frames | the frames of every wanted class |
| SSL | `self_supervised` | one unlabelled image (two random views of it) | a representation whose backbone initialises the other tasks |

The figure below shows the architecture of every task, all built on one backbone design: convolution blocks, whose deeper blocks can be [attention blocks](#attention-blocks):

<p align="center">
  <img src="README/architectures.png" width="100%" />
</p>

If this README is not enough, see `documentation/`:

| To ... | Read |
|---|---|
| follow a run: run folder, console, resuming, augmentations | [Training reference](documentation/reference/training_reference.md) |
| prepare data: datasets, label formats, losses | [Tasks reference](documentation/reference/tasks_reference.md) |
| set a configuration key or read an output | [Configuration reference](documentation/reference/configuration_reference.md) |
| check a new machine, evaluate, compare, export or serve a model | [Tools reference](documentation/reference/tools_reference.md) |
| pre-train backbones on ImageNet-22k and Open Images V7 | [Pretraining reference](documentation/reference/pretraining_reference.md) |
| understand a metric of the evaluation reports | [Metrics reference](documentation/reference/metrics_reference.md) |
| follow the larger upgrades (attention blocks, distributed training, export parity, machine paths) and their status | [Improving grade](documentation/improving_grade.md) |
| follow the coding rules of the repository | [Coding standards](documentation/coding_standards.md) |

## Prerequisites
To start on a new machine:

```bash
# Install uv, then open a new shell
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install the Python of .python-version
uv python install

# Install the packages of uv.lock (--group datasets adds FiftyOne)
uv sync

# Activate the environment (so that python runs without uv run in front)
source .venv/bin/activate

# Write your data and experiments folders (DATA_ROOT, EXPERIMENTS_ROOT), read by the configurations
cp .env.example .env

# Check the machine, then run every step once on a tiny dataset
uv run python -m vision_training.doctor
uv run python -m scripts.onboarding.run_smoke_pipeline --skip_tensorrt_check
```

## Quick Start With Synthetic Data
In order to check the installation or a configuration within minutes, every task has a synthetic shapes dataset:

```bash
# Classification (CLS): generate its dataset under DATA_ROOT (--quick for a small one, --task=all for every task)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=classification

# Train
uv run python -m vision_training.main --configuration_path="vision_training/configurations/classification/configuration_synthetic_shapes.yaml"
```

Every other task works the same way: generate its dataset with its `--task`, then train with its synthetic configuration:

```bash
# Multi-label classification (CLS)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=multi_label_classification
uv run python -m vision_training.main --configuration_path="vision_training/configurations/classification/configuration_synthetic_counted_shapes.yaml"

# Object detection (DET) and instance segmentation (INS), which share one dataset
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=instance_segmentation
uv run python -m vision_training.main --configuration_path="vision_training/configurations/object_detection/configuration_synthetic_shapes.yaml"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/instance_segmentation/configuration_synthetic_shapes.yaml"

# Keypoint detection (KPT)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=keypoint_detection
uv run python -m vision_training.main --configuration_path="vision_training/configurations/keypoint_detection/configuration_synthetic_shapes.yaml"

# Semantic segmentation (SEG)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=semantic_segmentation
uv run python -m vision_training.main --configuration_path="vision_training/configurations/semantic_segmentation/configuration_synthetic_shapes.yaml"

# Sequence classification (M2O)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=sequence_classification
uv run python -m vision_training.main --configuration_path="vision_training/configurations/sequence_classification/configuration_synthetic_sequences.yaml"

# Sequence labelling (M2M)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=sequence_labelling
uv run python -m vision_training.main --configuration_path="vision_training/configurations/sequence_labelling/configuration_synthetic_sequences.yaml"

# Sequence comparison (CMP)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=sequence_comparison
uv run python -m vision_training.main --configuration_path="vision_training/configurations/sequence_comparison/configuration_synthetic_pairs.yaml"

# Frame selection (SEL)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=frame_selection
uv run python -m vision_training.main --configuration_path="vision_training/configurations/frame_selection/configuration_synthetic_sequences.yaml"

# Self-supervised learning (SSL) on the classification dataset generated above
uv run python -m vision_training.main --configuration_path="vision_training/configurations/self_supervised/configuration_synthetic_shapes.yaml"

# The same dataset with the DINO method, on a backbone ending with attention blocks
uv run python -m vision_training.main --configuration_path="vision_training/configurations/self_supervised/configuration_synthetic_shapes_dino.yaml"

# Self-supervised learning (SSL) on counted shapes, with SimCLR or Barlow Twins
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=self_supervised
uv run python -m vision_training.main --configuration_path="vision_training/configurations/self_supervised/configuration_counted_shapes_simclr.yaml"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/self_supervised/configuration_counted_shapes_barlow_twins.yaml"
```

## Training

### Launching A Run
Once a dataset is ready, start from the example configuration of its task ([several GPUs or two DGX Sparks](documentation/reference/training_reference.md#distributed-training)):

```bash
# Copy vision_training/configurations/<task>/configuration_example.yaml, then set its folders
uv run python -m vision_training.main --configuration_path="vision_training/configurations/classification/my_configuration.yaml"

# Several GPUs of one machine, one process per GPU
uv run torchrun --nproc_per_node=2 --shutdown_timeout=3600 -m vision_training.main --configuration_path="vision_training/configurations/classification/my_configuration.yaml"
```

### Configurations
Every task has a `configuration_example.yaml` and a `configuration_synthetic_*.yaml`, each key explained by its comment ([every key](documentation/reference/configuration_reference.md#configurations)). Four sections are shared by every task:

<p align="center">
  <img src="README/configuration_sections.png" width="100%" />
</p>

```bash
# Check configurations without training, e.g. in a pipeline (exit code 1 when one is invalid)
uv run python -m vision_training.check_configuration --configuration_path="vision_training/configurations/classification/configuration_synthetic_shapes.yaml" --check_paths
```

### Run Folder
Whenever a training starts, it writes to `<experiment_folder>/<run name>/` ([every file](documentation/reference/training_reference.md#run-folder)):

```text
<experiment_folder>/<run name>/
├── training_configuration.yaml        # Configuration of the last start of the run
├── Weights/Iteration_<n>/model_<n>.pt # Checkpoints
├── Tensorboard/                       # Curves
├── Results.txt                        # Report of every evaluated checkpoint
├── Evaluation/                        # Evaluation files and evaluation_summary.csv
└── Checkpoint_Evaluation/             # Evaluations of scripts/evaluation/evaluate_checkpoint.py
```

<p align="center">
  <img src="README/run_folder_schedule.png" width="100%" />
</p>

### Run Names
To keep runs of different settings apart, the run name is built from the configuration: the same settings resume in the same folder, changed ones start a new one ([every token](documentation/reference/configuration_reference.md#run-names)).

<p align="center">
  <img src="README/run_name_decoded.png" width="100%" />
</p>

### Stopping And Resuming
In case a training has to stop, Ctrl+C saves a checkpoint and relaunching the configuration resumes it. `number_iterations` is the run total ([details](documentation/reference/training_reference.md#stopping-and-resuming)).

### Console And TensorBoard
So that a run can be followed live, every evaluation prints its report into `Results.txt` ([console output](documentation/reference/training_reference.md#console-output)).

```bash
# Curves of the run, on http://localhost:6006
uv run tensorboard --logdir <experiment_folder>/<run name>/Tensorboard
```

TensorBoard shows the training and validation curves first, with every loss in the `Loss` section. The test curves and images come last, in the sections starting with `Test` (`Test/Accuracy`, `Test Precision/<class>`, `Test Images/Confusion Matrix`).

<p align="center">
  <img src="README/tensorboard.png" width="100%" />
</p>

### MLflow Tracking
If you are looking for one table of every run, set `ExperimentConfiguration.tracking.activated` ([metrics and tags](documentation/reference/configuration_reference.md#mlflow-tracking)):

```bash
# Runs of the experiment folder, on http://localhost:5000
uv run mlflow ui --backend-store-uri sqlite:///<experiment_folder>/mlflow.db
```

<p align="center">
  <img src="README/mlflow_runs.png" width="100%" />
</p>

### Augmentation And Diagnosis Modes
Suppose a run learns nothing: first look at what the network receives. `Data.data_augmentation` sets the types below ([strengths](documentation/reference/training_reference.md#data-augmentation)).

<p align="center">
  <img src="README/augmentation_types.jpg" width="100%" />
</p>

Four diagnosis modes of `ExperimentConfiguration.diagnosis_modes` exit without training:

| Mode | Use it | Details |
|---|---|---|
| `view_input_images` | before a long run, to see the samples as the network receives them | [Viewing The Input Images](documentation/reference/training_reference.md#viewing-the-input-images) |
| `view_training_targets` (DET, INS) | when a detector learns badly, to see the anchors, proposals and RoIs its losses use | [Viewing The Training Targets](documentation/reference/training_reference.md#viewing-the-training-targets) |
| `compute_anchor_coverage` (DET, INS) | after changing the image size, the detection levels or the anchors | [Checking The Anchor Coverage](documentation/reference/training_reference.md#checking-the-anchor-coverage) |
| `benchmark_speed` | before training an architecture, for its training and serving speed | [Benchmarking The Speed](documentation/reference/training_reference.md#benchmarking-the-speed) |

### Moving Average Of The Weights
If one wishes to score a smoothed model, `Optimization.exponential_moving_average` keeps an average of the weights, evaluated with them ([choosing the decay](documentation/reference/training_reference.md#moving-average-of-the-weights)).

<p align="center">
  <img src="README/moving_average_of_the_weights.png" width="100%" />
</p>
<p align="center"><em>The reference pair of the object detection benchmark: the averaged weights lead the trained ones at every evaluation.</em></p>

### Attention Blocks
Should the deeper blocks of a backbone be transformer layers, give the first of them. The blocks before it stay convolution blocks and give the tokens ([rules and transfer](documentation/reference/training_reference.md#attention-blocks)):

```yaml
Backbone:
  modules:
    # Blocks 5 to the last become attention blocks (ATT5 in the run name), null for convolution blocks only
    attention_starting_block: 5
```

A published ImageNet model with the same blocks still initialises the convolution blocks. The attention blocks start random. No benchmark has compared them with convolution blocks yet ([plan](documentation/improving_grade.md#benchmark-protocol)).

### Transfer Between Runs
To start from a trained component, such as an ImageNet backbone for a detector, give its run in the `pretrained` block of the section ([components and rules](documentation/reference/training_reference.md#transfer-between-runs)):

```yaml
Backbone:
  pretrained:
    # Run folder whose trained backbone initialises this run
    experiment_folder: "/path/to/experiments/CLS_IN-KAR-256_SE-RES-BN-B1x64.2x64.2x64.4x64.5x64.5x64_HFLAT.512.256-HLN-CWB_MC1000"
    # Checkpoint iteration of that run, null for its last saved checkpoint
    iteration: null
    # Keeps the loaded backbone fixed, only the other components learn
    freeze: False
    # Keeps the scale and shift of its normalization layers fixed while its convolutions learn
    freeze_normalization_parameters: False
    # Fine-tunes the loaded backbone ten times slower than the new layers
    learning_rate_multiplier: 0.1
```

<p align="center">
  <img src="README/transfer_between_runs.png" width="100%" />
</p>

### Pretrained Models
If you have no trained runs, start from a shared model. The ImageNet classifiers and Open Images detectors of this repository are in a [shared Google Drive folder](https://drive.google.com/open?id=1KaeAMxuUdO4PqPsHduMyLif8TwhfUScC), one subfolder per task. A new training downloads the model it names, without an account:

```yaml
Backbone:
  pretrained:
    experiment_folder: pretrained_models/imagenet-classification-small
```

| Task | Small | Medium | Large |
|---|---|---|---|
| Classification, ImageNet (21,842 classes) | `imagenet-classification-small` | `imagenet-classification-medium` | `imagenet-classification-large` |
| Object detection, Open Images (601 classes) | `open-images-detection-small` | `open-images-detection-medium` | not trained yet |

The object detection configurations already start from the ImageNet model of their size. A detection model initialises the `Backbone`, `Neck`, `RegionProposal` and `Detector` sections the same way.

Should you train offline, download the models first ([sizes, runs and publishing](pretrained_models/README.md)):

```bash
# Download every shared model into pretrained_models/
uv run python -m scripts.models.download_pretrained_models
```

### Knowledge Distillation
Suppose a small model must work nearly as well as a large trained one. The large run, the teacher, can teach it in a classification (CLS) or object detection (DET) training, on its images and on images without labels. A CLS teacher classifies every training image, or the images without labels only with `unlabelled_images_only` ([how it learns and the rules](documentation/reference/training_reference.md#knowledge-distillation)):

```yaml
Distillation:
  # Trained run of the same task and classes, any architecture or image size
  teacher_experiment_folder: "/path/to/experiments/CLS_IN-KAR-512_SE-RES-BN-B1x64.2x64.2x64.4x64.5x64.5x64_HFLAT.512.256-HLN-CWB_MC35"
  # Its last checkpoint, with its trained weights
  teacher_iteration: null
  teacher_averaged_weights: False
  # Softens the teacher and student probabilities
  temperature: 2.0
  # Weight of the distillation loss, the classification loss weighing 1 - weight
  weight: 0.5
  # Folder of images without labels, a batch of them added to every training batch
  unlabelled_data_folder: "/path/to/unlabelled_images"
  unlabelled_batch_size: 32
  # CLS: True keeps the teacher on the images without labels only (KD-U run name section)
  unlabelled_images_only: False
```

## Tasks
Say you bring your own data: every split is a folder holding its images in `data/` and their labels in `labels.json`, and one `label_mapping.json` turns the categories of the labels into the classes the model predicts, merging or leaving out categories. Then start from the `configuration_example.yaml` of the task.

The table gives what `labels.json` holds for every task. Its reference shows an annotated label file, the configuration sections and the metrics of the task; its workflow follows one run function by function.

| Task | Labels | Details |
|---|---|---|
| CLS | `category_id`, or `category_ids` for multi-label | [reference](documentation/reference/tasks_reference.md#classification-cls) · [workflow](documentation/task%20workflows/classification_workflow.md) |
| DET | COCO boxes | [reference](documentation/reference/tasks_reference.md#object-detection-det) · [workflow](documentation/task%20workflows/object_detection_workflow.md) |
| INS | COCO `segmentation` (polygons or RLE) | [reference](documentation/reference/tasks_reference.md#instance-segmentation-ins) · [workflow](documentation/task%20workflows/instance_segmentation_workflow.md) |
| KPT | COCO `keypoints` | [reference](documentation/reference/tasks_reference.md#keypoint-detection-kpt) · [workflow](documentation/task%20workflows/keypoint_detection_workflow.md) |
| SEG | PNG masks in `masks/` | [reference](documentation/reference/tasks_reference.md#semantic-segmentation-seg) · [workflow](documentation/task%20workflows/semantic_segmentation_workflow.md) |
| M2O | one `category_id` per sequence | [reference](documentation/reference/tasks_reference.md#sequence-classification-m2o) · [workflow](documentation/task%20workflows/sequence_classification_workflow.md) |
| M2M | `frame_category_ids` | [reference](documentation/reference/tasks_reference.md#sequence-labelling-m2m) · [workflow](documentation/task%20workflows/sequence_labelling_workflow.md) |
| CMP | a `before` and an `after` sequence | [reference](documentation/reference/tasks_reference.md#sequence-comparison-cmp) · [workflow](documentation/task%20workflows/sequence_comparison_workflow.md) |
| SEL | the labels of M2M | [reference](documentation/reference/tasks_reference.md#frame-selection-sel) · [workflow](documentation/task%20workflows/frame_selection_workflow.md) |
| SSL | the layout of CLS | [reference](documentation/reference/tasks_reference.md#self-supervised-learning-ssl) · [workflow](documentation/task%20workflows/self_supervised_workflow.md) |

### Label Files
Before a first launch on your own data, write its label files as the examples of your task in its reference show.

## Evaluating Checkpoints
Each time the checkpoints of a run must be scored again (another split, batch size or NMS), run `scripts/evaluation/evaluate_checkpoint.py`. It writes into `<run>/Checkpoint_Evaluation/` and leaves the training files untouched ([details](documentation/reference/tools_reference.md#evaluating-checkpoints)).

```bash
# List every argument with its default
uv run python -m scripts.evaluation.evaluate_checkpoint

# Evaluate every checkpoint of a run with the class thresholds at three precisions
uv run python -m scripts.evaluation.evaluate_checkpoint --experiment_folder ~/Data/<run> --iteration all --target_precisions 0.99 0.95 0.90
```

<p align="center">
  <img src="README/checkpoint_evaluation_folder.png" width="100%" />
</p>

Other tools read a run folder:

| To ... | Script | Details |
|---|---|---|
| draw the figures of a research report | `scripts/evaluation/draw_report_figures.py` | [tools reference](documentation/reference/tools_reference.md#drawing-the-figures-of-a-research-report) |
| score a large unlabelled split | `scripts/evaluation/score_image_split.py` | [tools reference](documentation/reference/tools_reference.md#scoring-a-large-split) |
| compare the launches of a hyperparameter stage | `scripts/evaluation/collect_experiment_results.py`, `compare_best_evaluations.py`, `plot_experiment_comparisons.py` | [tools reference](documentation/reference/tools_reference.md#comparing-launches) |
| cluster near-identical images | `scripts/embedding/cluster_image_embeddings.py` | [tools reference](documentation/reference/tools_reference.md#clustering-image-embeddings) |

## Control Panel
If you would rather work from a browser than from terminals, the control panel creates, checks and launches the configurations of every task, queues the trainings, follows the runs with their curves, evaluations and images, and runs the evaluation, export, inference, serving and dataset tools ([reference](documentation/reference/control_panel_reference.md)).

```bash
# Serve the panel on http://127.0.0.1:8095/
uv run python -m vision_training.control_panel.serve_control_panel

# From another computer: forward its port, then open http://localhost:8095/
ssh -N -L 8095:localhost:8095 <user>@<machine>
```

Its launches run detached from the server: stopping the panel leaves the trainings running. Press **Ctrl K** in the panel to search its pages, runs, launch files and scripts.

<p align="center">
  <img src="README/control_panel.png" width="100%" />
</p>

## Tutorials
If you would rather watch than read, narrated videos cover every task; `tutorials/README.md` explains how to rebuild them.

To watch them, download the [tutorial videos folder](https://drive.google.com/drive/folders/1jWJckDtNZ3AJx_neg4nul87lXXRoeFEj?usp=drive_link) and open its `index.html` in a browser.

<p align="center">
  <img src="README/tutorial_scenes.gif" width="100%" />
</p>

## Deployment
In order to serve a trained run to other programs, read these parts in order: [From A Checkpoint To A Served Model](#from-a-checkpoint-to-a-served-model), then [Export](#export), [Input Contract](#input-contract), [Triton Server](#triton-server) and [Serving Formats](#serving-formats-and-precision).

### From A Checkpoint To A Served Model
The figure below shows the four ways to run the checkpoint of the README classifier:

<p align="center">
  <img src="README/deployment_paths_map.png" width="100%" />
</p>
<p align="center"><em>With the sizes of model.pt, model.onnx and the TensorRT engines built from model.onnx in the Triton image (TensorRT 10.14.1, GB10).</em></p>

#### Triton Inference Server
So that other programs can query the model over the network, Triton serves `served_models/` from a Docker container ([Triton Server](#triton-server)), on HTTP port 8000 and gRPC port 8001.

#### Which One When
To find your way among the serving paths, find your situation in the table: it gives the path to use and the file it runs.

| Your situation | Use | File |
|---|---|---|
| Debugging, evaluating or changing the model | eager, the reference | the checkpoint |
| The program running the model links PyTorch | TorchScript | `model.pt` |
| The most images per second on one known GPU | ONNX with TensorRT FP16, after checking its metric | `model.onnx` |
| No PyTorch, or C# or Java | ONNX Runtime, CPU or GPU | `model.onnx` |
| Many clients or models behind one endpoint | Triton, serving either file; on a known GPU, `model.onnx` with TensorRT FP16 after checking its metric | `model.pt` or `model.onnx` |

### Export
Once a run is ready to be served, `vision_training/deployment/export_model.py` writes it to the Triton model repository as TorchScript and ONNX. It replaces the served models only when every format matches the eager model.

```bash
# List every argument with its default
uv run python -m vision_training.deployment.export_model

# Export iteration 2000 of a run with its averaged weights, TensorRT in FP16
uv run python -m vision_training.deployment.export_model --experiment_folder ~/Data/<run> --iteration 2000 --use_averaged_weights --tensorrt_precision FP16

# Every argument and the values it takes, the default in brackets
#   --experiment_folder <run folder>          the run, with Weights and training_configuration.yaml (required)
#   --iteration <n>                           checkpoint to export (the last saved one)
#   --use_averaged_weights                    export the averaged weights instead of the trained ones
#   --formats torchscript onnx                one or both (both)
#   --repository <folder>                     Triton model repository (vision_training/deployment/triton/served_models)
#   --model_version <n>                       version folder of the models (1)
#   --maximum_batch_size <n>                  largest batch Triton sends (16)
#   --tensorrt_precision FP32 | FP16 | None   TensorRT engine of model.onnx, None for ONNX Runtime CUDA (FP32)
#   --torchscript_precision FP32 | FP16       model.pt, or model_fp16.pt at half the size (FP32)
#   --use_saved_temperature                   classifier: build in the temperature and thresholds saved in the explorer
#   --saved_thresholds_path <json file>       with --use_saved_temperature, another saved thresholds file
#   --test_split_parity                       also score every format, served by Triton, on the whole test split
#   --skip_tensorrt_check                     install without running the TensorRT engine (no Docker or GPU needed)
#   --show_warnings                           show the harmless library warnings
```

<p align="center">
  <img src="README/export_pipeline.png" width="100%" />
</p>

The models go to `vision_training/deployment/triton/served_models/<model name>_<format>/<version>/` with their `config.pbtxt`; their inputs and outputs are in the [tools reference](documentation/reference/tools_reference.md#served-models).

> [!WARNING]
> Before production, consider these two options:
> - `--torchscript_precision FP16`: `model_fp16.pt`, half the size.
> - `--test_split_parity`: every format scored on the whole test split against the eager model ([details](documentation/reference/tools_reference.md#test-split-parity)).

Suppose a classifier reaches its target precision only above a threshold such as 0.999: export it with a logit temperature.

```bash
# Open http://127.0.0.1:8091/, pick a run and an iteration, then press Save Thresholds At This Temperature
uv run python -m scripts.evaluation.serve_temperature_explorer

# Export with the saved temperature and thresholds built into the model
uv run python -m vision_training.deployment.export_model --experiment_folder ~/Data/<run> --iteration 2000 --use_saved_temperature
```

The **Export At T = …** button of the explorer writes to its own repository instead, `<run>/Exports/Iteration_<n>[_EMA]_T<temperature>/` ([details](documentation/reference/tools_reference.md#logit-temperature)).

### Input Contract
If a server has to turn a photo into a model input, it reads the input contract written with the model: `preprocessing.json` next to it and the metadata of `model.onnx` (keys in `vision_training/deployment/input_contract.py`). The contract gives the decoding (BGR, as `cv2.imread`), the resize (`stretch`, `keep_ratio` or `tiles`, with its interpolation), the padding and the layout. A run it cannot describe is not exported.

For example, the README classifier is exported with this `preprocessing.json` (the comments are not in the file):

```jsonc
{
  "input_contract_version": "3",         // version of these keys
  "input_color_order": "BGR",            // channel order, as cv2.imread decodes
  "input_resize": "keep_ratio",          // longest side to input_size, then padded (or stretch, tiles)
  "input_size": "512",                   // side of the square input, in pixels
  "input_interpolation": "linear",       // cv2.INTER_LINEAR (or area, none)
  "input_padding_value": "0",            // value of the padding pixels
  "input_padding_placement": "centred",  // photo centred in the square
  "input_tile_scale": "none",            // scale before cutting tiles, none without tiles
  "input_tile_overlap": "none",          // pixels shared by two tiles, none without tiles
  "input_layout": "NCHW",                // batch, channels, height, width (NTCHW for sequences)
  "input_value_range": "0-255",          // pixels as float32, the normalization is in the model
  "input_image_windows": "none"          // window of the photo sent with it, resized_photo for the detectors
}
```

The figure below shows the three resizes on one photo:

<p align="center">
  <img src="README/input_contract_resizes.png" width="100%" />
</p>
<p align="center"><em>A 640 x 359 photo resized for an input size of 256 (tiles overlapping by 64). Photo: COCO 2017 validation image 288882, Flickr, CC BY 2.0.</em></p>

A client reads and checks the contract of an ONNX file before building its inputs:

```python
import onnxruntime

from vision_training.deployment.input_contract import check_input_contract

# Open the exported model on the CPU
session = onnxruntime.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])

# Read the contract from the ONNX metadata, the same keys as preprocessing.json
input_contract = session.get_modelmeta().custom_metadata_map
print(input_contract["input_resize"], input_contract["input_size"], input_contract["input_color_order"], input_contract["input_layout"])

# Name and shape of the input the contract describes
network_input = session.get_inputs()[0]
print(network_input.name, network_input.shape)

# Fail if a key is missing or has an unknown value
check_input_contract(input_contract=input_contract)

# A value the contract does not allow stops the client, here an RGB channel order
check_input_contract(input_contract={**input_contract, "input_color_order": "RGB"})
```

Run next to the `model.onnx` of the README classifier, it prints:

```text
keep_ratio 512 BGR NCHW
images ['batch', 3, 512, 512]
ValueError: The input contract version 3 cannot describe this input:
input_color_order 'RGB', from the channel order of read_image, is not allowed (allowed: 'BGR')
```

Every key: [tools reference](documentation/reference/tools_reference.md#input-contract). `build_input_from_contract` in `tests/deployment/test_input_contract.py` builds an input from the contract alone.

### Triton Server
To serve every model of `served_models/`, start Triton and keep it running:

```bash
# Go to the Triton folder
cd vision_training/deployment/triton

# Start Triton on ports 8000 (HTTP), 8001 (gRPC) and 8002 (metrics)
docker compose up
```

The figure below shows the path of one request through Triton:

<p align="center">
  <img src="README/triton_request_flow.png" width="100%" />
</p>

Whenever you want to compare in-process and Triton speed, `run_inference.py` sends the images of `vision_training/deployment/inference_data/` both ways, one image per request:

```bash
# Print the throughput of a run in the process and through Triton
uv run python -m vision_training.deployment.run_inference --experiment_folder <run folder>
```

For the README classifier, exported with the defaults and timed while two trainings shared the GPU, the last line of each progress bar reads (`local` is the eager model in the process, the ONNX model runs with TensorRT FP32):

```text
local: 100%|██████████| 1000/1000 [00:22<00:00, 44.15sample/s]
image_classifier_torchscript: 100%|██████████| 1000/1000 [00:15<00:00, 65.23sample/s]
image_classifier_onnx: 100%|██████████| 1000/1000 [00:10<00:00, 93.65sample/s]
```

### Serving Formats And Precision
Before a model goes to production, its serving path and [number format](documentation/reference/tools_reference.md#the-same-values-in-every-format) set its speed, memory and drift from the FP32 model. The numbers come from the [serving benchmark](documentation/architecture_benchmarking/serving_benchmark_plan.md) on the DGX Spark, Triton 26.01; its results per path are in the [tools reference](documentation/reference/tools_reference.md#serving-benchmark-results).

#### What Is Exported Today
If you are looking for what deploys without new code, the table lists what `export_model.py` writes. Inputs and outputs stay float32 whatever the precision.

| Path | File | Computation | Checked by the export |
|---|---|---|---|
| In the process | checkpoint | FP32, TF32 convolutions | the reference |
| TorchScript | `model.pt` | FP32 | yes |
| ONNX Runtime CUDA (`--tensorrt_precision None`) | `model.onnx` | FP32 | yes |
| ONNX with TensorRT FP32 (default) | `model.onnx` | FP32, TF32 allowed | yes, the engine, within 4 times the TF32 difference of the eager model when it misses the tolerances |
| ONNX with TensorRT FP16 | `model.onnx` | FP16 where faster | yes, the engine against eager FP16, after a scan for values above 65,504 |

Triton 26.01 refuses BF16, and native TensorRT engines (`model.plan`) are not implemented.

The figure below follows each file from its Triton configuration to what runs on the GPU:

<p align="center">
  <img src="README/serving_formats.png" width="100%" />
</p>

#### Triton Or The Model In The Process
Suppose several cameras or services query the same model at once. In the process, each call runs alone; Triton queues the calls and batches them.

| Triton gives | It costs |
|---|---|
| Requests arriving within 1 millisecond run as one batch (up to 16) | up to 1 millisecond of waiting |
| Every model of `served_models/` behind one endpoint | GPU memory of every loaded model |
| HTTP and gRPC clients in any language, without PyTorch | a container to run and upgrade |
| Metrics per model on port 8002 | nothing |

The figure below follows the same eight requests in the process without Triton, then through Triton with one instance, as the export writes it, and with two instances, two copies of the model on the GPU:

<p align="center">
  <img src="README/dynamic_batching_batches.png" width="100%" />
</p>

#### TensorRT Or TorchScript And ONNX Runtime CUDA
Whenever latency matters more than a portable file, TensorRT compiles `model.onnx` into an engine for this GPU: layers fused into one kernel, the fastest kernel of each layer timed on the GPU, FP16 where faster (TF32 allowed in "FP32" engines). Its costs:
- **Engines built at the first request**: up to 34 seconds for DET, again for every larger batch, and lost with the container.
- **Engines tied to one GPU and TensorRT version**: `model.onnx` and `model.pt` run on any GPU.
- **A longer export**: the engine check takes about 1 minute for CLS and 11 for DET.

## Tests
After a change to the code, run the tests of `tests/`, whose folders mirror `vision_training/` and `scripts/` and include short trainings of every task on tiny synthetic datasets:

```bash
uv run pytest tests
```

In case you changed a single folder, run its mirror alone, e.g. `uv run pytest tests/configuration_processing`:

<p align="center">
  <img src="README/tests_layout.png" width="100%" />
</p>

## Repository Structure
To find your way in the code, the diagram follows the packages along the path of a training and the tools reading its run folder, and the tree lists where each part lives:

<p align="center">
  <img src="README/repository_layout.png" width="100%" />
</p>

```text
.
├── README.md                          # This documentation file
├── README/                            # Images used in the documentation
├── pyproject.toml, uv.lock            # Dependencies and their locked versions
├── .env.example                       # Template of .env (git-ignored): DATA_ROOT and EXPERIMENTS_ROOT of the machine
├── documentation/
│   ├── architecture_benchmarking/     # Experiment plans, copies of their results, stage figures, experiment_comparisons.yaml
│   ├── presentation/                  # Slide deck of the repository: deck.json, deck.css, one HTML file per slide and the figures made for it
│   ├── reference/                     # Training, tasks, configurations, tools, control panel and pretraining (ImageNet-22k, Open Images V7, order of the S, M and L sizes) in detail
│   ├── task workflows/                # One run of every task followed function by function
│   ├── improving_grade.md             # Plan and status of the larger upgrades: attention blocks, distributed training, export parity, machine paths
│   ├── coding_standards.md            # Coding rules of the repository
│   └── suggestions.md                 # Proposed improvements not implemented yet
├── vision_training/                   # Training framework
│   ├── main.py                        # Entry point of the trainings
│   ├── check_configuration.py         # Check of configuration files without training, for pipelines
│   ├── doctor.py                      # Check of a machine: Python, .env, datasets, pretrained models, Triton
│   ├── configurations/                # Example and synthetic configuration of every task
│   ├── configuration_processing/      # Loading, checks, run names and comparison of the configurations
│   ├── core/                          # Task registry and contracts shared by the tasks
│   ├── data/                          # Datasets of every task, loaders, preprocessing, augmentation, synthetic datasets
│   ├── models/                        # Backbone (convolution and attention blocks), task models, components, transfer between runs and published pretrained models
│   ├── losses/                        # Losses of every task
│   ├── trainers/                      # Base trainer, trainer of every task, checkpoints, moving average, speed benchmark
│   ├── evaluation/                    # Metrics, reports and checkpoint evaluation
│   ├── tracking/                      # MLflow tracking
│   ├── deployment/                    # Export, export size estimates, input contract, Triton server, throughput measurement
│   ├── control_panel/                 # Browser control panel: server, routes of every page, detached jobs, page scripts in static/
│   └── utilities/                     # File, tensor, mask and visualization helpers
├── pretrained_models/                 # Shared pretrained models: manifest.json and README.md tracked, the downloaded models git-ignored
├── scripts/                           # Configuration, data, deployment (serving benchmark, export size check and estimate), embedding, evaluation, model drawing, pretrained model publication and download, and onboarding smoke run scripts
├── tests/                             # Tests, mirroring vision_training/ and scripts/
└── tutorials/                         # Narrated tutorial videos: storyboards, figure scripts, run snapshots, README.md of the build
```

Should you need to change what a task computes, the training code splits into a shared part and one part per task: `base_trainer.py` runs the loop of every task, and the trainer of the task, picked from `ExperimentConfiguration.task` by `vision_training/core/task_registry.py`, fills its hooks.

<p align="center">
  <img src="README/shared_and_task_code.png" width="100%" />
</p>

## Metrics Explained
Whenever you compare two runs, the headline metric of the task picks the best checkpoint. Every metric of the reports is explained in the [metrics reference](documentation/reference/metrics_reference.md).

The table gives the headline metric of each task and what it evaluates:

| Task | Headline metric | What it evaluates |
|---|---|---|
| CLS | `Accuracy` | share of test images whose most probable class is the true one |
| M2O, CMP | `Accuracy` | the same over the test sequences or pairs |
| DET | `mAP@0.5/area` | boxes found and ranked well, a box counting when it overlaps its object at IoU 0.5 |
| INS | `Mask mAP@0.5/area` | the same with masks instead of boxes |
| KPT | `OKS mAP@0.5/area` | keypoints placed close to the true ones, measured by the object keypoint similarity |
| SEG | `Mean IoU` | overlap of the predicted and true pixels of each class, averaged over the classes |
| M2M | `Accuracy` | share of labelled frames given the right class |
| SEL | `<Decoding> Selection Accuracy` | share of the true frames of the wanted classes chosen for their class |
| SSL | `k-NN Accuracy` | share of test images given the right class by the vote of their nearest labelled training images |

## Implementation Plan

To follow the DINO self-supervised method while it is being built, read the stages below; the design, its sources and what is left out are in [section 6 of the improving grade plan](documentation/improving_grade.md#6-dino-self-supervised-method). This section is deleted once the work is verified.

Current behaviour:
- The self-supervised task trains the backbone and a projection head on two views of every image, with the SimCLR or the Barlow Twins loss of `ProjectionHead.method`.
- The moving average of the weights is optional and only scored at the test evaluations.

Needed changes (1 and 2 are done):
1. `vision_training/losses/self_supervised_losses.py`, `vision_training/data/token_masks.py`, `vision_training/data/augmentations.py`, `vision_training/models/components/attention_block.py`, `vision_training/models/backbones/backbone.py`, `vision_training/models/self_supervised/prototype_head.py`, `vision_training/trainers/dino_schedules.py`: the building blocks (losses, block masks, local views, mask token, prototype heads, schedules), each with its tests.
2. `vision_training/models/self_supervised/self_supervised_model.py`, `vision_training/trainers/self_supervised_trainer.py`, `vision_training/configuration_processing/`, `scripts/configuration_processing/convert_fixed_settings.py`, the self-supervised configuration files: the `dino` method, its keys, checks, run name tokens, the teacher read from the averaged model, gradient clipping and the prototype freeze.
3. `vision_training/trainers/self_supervised_trainer.py`, `vision_training/trainers/base_trainer.py`: the `gram_anchoring` key, with the Gram teacher saved in the checkpoints.
4. The patch similarity images of the evaluation, the documentation of the keys and metrics, and a tiny training run of each mode.
