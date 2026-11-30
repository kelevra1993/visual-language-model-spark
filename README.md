# Visual Language Model Spark

<p align="center">
  <img src="README/tasks_overview.png" width="100%" />
</p>
<p align="center"><em>One evaluation sample image of every supervised task, from short runs on the synthetic datasets; the semantic segmentation (9 classes) and sequence labelling samples come from runs trained on 2026-10-21 and 2026-11-15, on the datasets of those days.</em></p>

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
  - [Transfer Between Runs](#transfer-between-runs)
  - [Pretrained Models](#pretrained-models)
- [Tasks](#tasks)
  - [Label Files](#label-files)
- [Evaluating Checkpoints](#evaluating-checkpoints)
- [Tutorials](#tutorials)
- [Deployment](#deployment)
  - [From A Checkpoint To A Served Model](#from-a-checkpoint-to-a-served-model)
  - [Export](#export)
  - [Input Contract](#input-contract)
  - [Triton Server](#triton-server)
  - [Serving Formats And Precision](#serving-formats-and-precision)
- [Tests](#tests)
- [Docker Image](#docker-image)
  - [Building The Image](#building-the-image)
  - [Running A Training](#running-a-training)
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

The figure below shows the architecture of every task, all built on one backbone design:

<p align="center">
  <img src="README/architectures.png" width="100%" />
</p>

If this README is not enough, see `documentation/`:

| To ... | Read |
|---|---|
| follow a run: run folder, console, resuming, augmentations | [Training reference](documentation/reference/training_reference.md) |
| prepare data: datasets, label formats, losses | [Tasks reference](documentation/reference/tasks_reference.md) |
| set a configuration key or read an output | [Configuration reference](documentation/reference/configuration_reference.md) |
| evaluate, compare, export or serve a model | [Tools reference](documentation/reference/tools_reference.md) |
| pre-train backbones on ImageNet-22k and Open Images V7 | [Pretraining reference](documentation/reference/pretraining_reference.md) |
| understand a metric of the evaluation reports | [Metrics reference](documentation/reference/metrics_reference.md) |

## Prerequisites
To start on a new machine:

```bash
# Install uv, then open a new shell
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install the Python of .python-version
uv python install

# Install the packages of uv.lock
uv sync

# Activate the environment (so that python runs without uv run in front)
source .venv/bin/activate
```

## Quick Start With Synthetic Data
In order to check the installation or a configuration within minutes, every task has a synthetic shapes dataset:

```bash
# Classification (CLS): generate its dataset
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=classification --output_folder="$HOME/Data/classifier_data/synthetic_shapes"

# First edit configuration_synthetic_shapes.yaml: experiment_folder, the three data folders and mapping_file_path
# must be your own absolute paths (no ~ nor $HOME), then train
uv run python -m vision_training.main --configuration_path="vision_training/configurations/classification/configuration_synthetic_shapes.yaml"
```

Every other task works the same way: generate its dataset with its `--task`, edit the paths of its synthetic configuration, then train with it:

```bash
# Multi-label classification (CLS)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=multi_label_classification --output_folder="$HOME/Data/classifier_data/synthetic_counted_shapes"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/classification/configuration_synthetic_counted_shapes.yaml"

# Object detection (DET) and instance segmentation (INS), which share one dataset
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=instance_segmentation --output_folder="$HOME/Data/instance_segmentation_data/synthetic_shapes"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/object_detection/configuration_synthetic_shapes.yaml"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/instance_segmentation/configuration_synthetic_shapes.yaml"

# Keypoint detection (KPT)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=keypoint_detection --output_folder="$HOME/Data/keypoint_data/synthetic_shapes"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/keypoint_detection/configuration_synthetic_shapes.yaml"

# Semantic segmentation (SEG)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=semantic_segmentation --output_folder="$HOME/Data/segmentation_data/synthetic_shapes"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/semantic_segmentation/configuration_synthetic_shapes.yaml"

# Sequence classification (M2O)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=sequence_classification --output_folder="$HOME/Data/sequence_data/synthetic_moving_shapes"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/sequence_classification/configuration_synthetic_sequences.yaml"

# Sequence labelling (M2M)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=sequence_labelling --output_folder="$HOME/Data/sequence_data/synthetic_changing_shapes"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/sequence_labelling/configuration_synthetic_sequences.yaml"

# Sequence comparison (CMP)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=sequence_comparison --output_folder="$HOME/Data/sequence_data/synthetic_object_loss_pairs"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/sequence_comparison/configuration_synthetic_pairs.yaml"

# Frame selection (SEL)
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=frame_selection --output_folder="$HOME/Data/sequence_data/synthetic_selected_shapes"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/frame_selection/configuration_synthetic_sequences.yaml"

# Self-supervised learning (SSL) on the classification dataset generated above
uv run python -m vision_training.main --configuration_path="vision_training/configurations/self_supervised/configuration_synthetic_shapes.yaml"

# Self-supervised learning (SSL) on counted shapes, with SimCLR or Barlow Twins
uv run python -m vision_training.data.synthetic.create_synthetic_dataset --task=self_supervised --output_folder="$HOME/Data/self_supervised_data/synthetic_counted_shapes"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/self_supervised/configuration_counted_shapes_simclr.yaml"
uv run python -m vision_training.main --configuration_path="vision_training/configurations/self_supervised/configuration_counted_shapes_barlow_twins.yaml"
```

The figure below shows samples of every synthetic dataset:

<p align="center">
  <img src="README/synthetic_datasets.gif" width="100%" />
</p>
<p align="center"><em>Samples written by <code>create_synthetic_dataset.py</code>, drawn with their <code>labels.json</code> labels; the sequence tiles play their frames.</em></p>

## Training

### Launching A Run
Once a dataset is ready, start from the example configuration of its task:

```bash
# Copy vision_training/configurations/<task>/configuration_example.yaml, fill its folders as absolute paths
uv run python -m vision_training.main --configuration_path="vision_training/configurations/classification/my_configuration.yaml"
```

The figure below numbers the steps of a launch, from the configuration file to the training loop:

<p align="center">
  <img src="README/launch_flow.png" width="100%" />
</p>
<p align="center"><em>The run name decides the folder, and the last checkpoint of that folder decides between a new run and a resume.</em></p>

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

<p align="center">
  <img src="README/resume_rules.png" width="100%" />
</p>

### Console And TensorBoard
So that a run can be followed live, every evaluation prints its report into `Results.txt` ([console output](documentation/reference/training_reference.md#console-output)):

<p align="center">
  <img src="README/evaluation_report.png" width="100%" />
</p>

```bash
# Curves of the run, on http://localhost:6006
uv run tensorboard --logdir <experiment_folder>/<run name>/Tensorboard
```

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
If you have no trained runs, start from a shared model. The training downloads it, no account needed ([list of models](pretrained_models/README.md)):

```yaml
Backbone:
  pretrained:
    experiment_folder: pretrained_models/imagenet-classification-small
```

## Tasks
Say you bring your own data: every split is a folder holding its images in `data/` and their labels in `labels.json`, and one `label_mapping.json` turns the categories of the labels into the classes the model predicts, merging or leaving out categories. Then start from the `configuration_example.yaml` of the task.

<p align="center">
  <img src="README/tasks_dataset_layout.png" width="100%" />
</p>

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

A client only needs `tritonclient` and numpy:

```python
import cv2
import numpy as np
import tritonclient.grpc as triton_client

images = cv2.imread("<synthetic_shapes_folder>/test/data/test_000012.png").transpose(2, 0, 1)[None].astype(np.float32)
client = triton_client.InferenceServerClient(url="localhost:8001")
inference_input = triton_client.InferInput(name="images", shape=list(images.shape), datatype="FP32")
inference_input.set_data_from_numpy(input_tensor=images)
result = client.infer(model_name="image_classifier_onnx", inputs=[inference_input],
                      outputs=[triton_client.InferRequestedOutput(name="class_probabilities")])
print(result.as_numpy(name="class_probabilities").max())
```

#### One Image Through Every Path
Say you want to see the export check on one image: this script runs `test_000012.png`, a hexagon of the CLS synthetic test split, through the eager model, `model.pt` and `model.onnx` after `export_model.py`.

```python
import cv2
import numpy as np
import onnxruntime
import torch

from pathlib import Path

from vision_training.deployment.export_specifications import build_inference_model
from vision_training.models.model_loading import load_trained_model

# One test image of 512 x 512 pixels, the input size, so the keep_ratio resize of the input contract leaves it as it is
images = cv2.imread("<synthetic_shapes_folder>/test/data/test_000012.png").transpose(2, 0, 1)[None].astype(np.float32)
served_models = Path("vision_training/deployment/triton/served_models")

# Eager: the repository code builds the network from the configuration, then loads the checkpoint (TF32 off, as the
# export check runs it)
torch.backends.cudnn.allow_tf32 = False
run_folder = Path("<experiment_folder>/CLS_IN-KAR-512_SE-RES-BN-B1x16.2x32.2x32.2x64.2x64.2x128-PT_HFLAT.128-HLN-CWB_MC35")
model = load_trained_model(configuration_path=run_folder / "training_configuration.yaml", device=torch.device("cuda"),
                           checkpoint_path=run_folder / "Weights/Iteration_2000/model_002000.pt", use_averaged_weights=False)
eager_model = build_inference_model(task="classification", model=model)
with torch.no_grad():
    eager_probabilities = eager_model(images=torch.from_numpy(images).cuda()).cpu().numpy()

# TorchScript: PyTorch alone reads the graph and the weights of model.pt
torchscript_model = torch.jit.load(f=served_models / "image_classifier_torchscript/1/model.pt", map_location="cuda")
with torch.no_grad():
    torchscript_probabilities = torchscript_model(torch.from_numpy(images).cuda()).cpu().numpy()

# ONNX: ONNX Runtime alone reads model.onnx and the weights of model.onnx.data, here on the CPU
session = onnxruntime.InferenceSession(served_models / "image_classifier_onnx/1/model.onnx", providers=["CPUExecutionProvider"])
onnx_probabilities = session.run(output_names=["class_probabilities"], input_feed={"images": images})[0]

print(eager_probabilities.max(), np.abs(torchscript_probabilities - eager_probabilities).max(),
      np.abs(onnx_probabilities - eager_probabilities).max())
```

The serving paths, timed by the [serving benchmark](documentation/architecture_benchmarking/serving_benchmark_plan.md) on the 9-class version of this classifier:

| Path | File | Runs with | Checked by the export | Batch 1 (milliseconds) | Batch 16 (images per second) |
|---|---|---|---|---|---|
| In the process, eager | checkpoint | Python, PyTorch, this repository | reference | 2.2 | 349 |
| In the process, TorchScript | `model.pt` | PyTorch or libtorch | yes | 3.3 | 355 |
| Triton, TorchScript | `model.pt` | Triton | yes | 4.5 | 320 |
| Triton, ONNX Runtime CUDA | `model.onnx` | Triton | yes | 3.6 | 435 |
| Triton, ONNX with TensorRT FP32 | `model.onnx` | Triton, engine tied to one GPU model | yes, the engine | 3.0 | 646 |
| Triton, ONNX with TensorRT FP16 | `model.onnx` | Triton, engine tied to one GPU model | yes, the engine against eager FP16 | 2.5 | 1,215 |

#### Which One When
To find your way among these paths, find your situation in the table: it gives the path to use and the file it runs.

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

With a TensorRT precision, the export also builds and runs the engine in a temporary Triton container, so Docker and a GPU are needed; `--skip_tensorrt_check` skips it. TensorRT runs an FP32 engine with TF32. An FP32 engine missing the FP32 tolerances still passes within 4 times the difference TF32 makes in the eager model on the same batch; the console then reads `Matches The Eager Model Within Its TF32 Roundings`. The keypoint detector and the M2M and SEL tutorial runs pass this way. An FP16 engine is compared with the eager FP16 copy of the network at 100 times the FP32 tolerances; missing them, it passes within 4 times the difference that copy has from the FP32 eager model, compared with the FP32 eager model, and the console reads `Matches The Eager Model Within Its FP16 Roundings`. The FP16 engine of M2M passes this way: FP16 moves its uncertain probabilities by 1e-02 to 3e-02 in the eager model as in the engine.

<p align="center">
  <img src="README/export_pipeline.png" width="100%" />
</p>

The models go to `vision_training/deployment/triton/served_models/<model name>_<format>/<version>/` with their `config.pbtxt`:

| Model name | Inputs | Outputs |
|---|---|---|
| `image_classifier` | `images` [B, 3, S, S] | `class_probabilities` [B, K] |
| `object_detector` | `images` [B, 3, S, S]<br>`image_windows` [B, 4] | `detection_boxes` [B, D, 4]<br>`detection_scores` [B, D]<br>`detection_labels` [B, D]<br>`number_detections` [B] |
| `instance_segmenter` | `images` [B, 3, S, S]<br>`image_windows` [B, 4] | the four outputs of `object_detector`<br>`detection_masks` [B, D, M, M] |
| `keypoint_detector` | `images` [B, 3, S, S] | `candidate_positions` [B, C, N, 2]<br>`candidate_scores` [B, C, N]<br>`candidate_tags` [B, C, N] |
| `semantic_segmenter` | `images` [B, 3, S, S] | `class_map` [B, S, S]<br>`class_probabilities` [B, K, S, S] |
| `sequence_classifier` | `images` [B, T, 3, S, S] | `class_probabilities` [B, K] |
| `sequence_labeller` | `images` [B, T, 3, S, S] | `class_probabilities` [B, T, K] |
| `sequence_comparator` | `before_images` [B, T, 3, S, S]<br>`after_images` [B, T, 3, S, S] | `class_probabilities` [B, K] |
| `frame_selector` | `images` [B, T, 3, S, S] | `class_probabilities` [B, T, K] |
| `image_encoder` | `images` [B, 3, S, S] | `representations` [B, F] |

S is `Data.image_settings.size`, K the number of classes, T the number of frames, D the largest number of detections, M `MaskHead.mask_resolution`, C the heatmap channels, N the candidates per channel and F the size of the representation. Inputs are float32 BGR images in [0, 255]; the normalization is inside the model. Client-side post-processing, the SEL decoder and ensembles: [tools reference](documentation/reference/tools_reference.md#export).

Whenever a client sends a photo to a detector or an instance segmenter, it also sends `image_windows`, the [x1, y1, x2, y2] region of the resized photo in the input (`compute_image_window` of `vision_training/data/preprocessing.py`). The model clips its boxes to it, so no box reaches the padding. The evaluation clips them the same way.

The export also writes two files next to the model:
- `detection_score_thresholds.json` (detectors and instance segmenters): the score threshold built into the model for every class. It is the threshold of `class_thresholds.json` of the exported checkpoint, or `Detector.inference.score_threshold` for a class that never reaches the target precision. When both `Checkpoint_Evaluation/` and `Evaluation/` hold that file, the export takes the one of `Checkpoint_Evaluation/` and names both in a yellow line.
- `keypoint_channels.json` (keypoint detectors): the class, keypoint and skeleton of every heatmap channel, read by `read_keypoint_channels` of `vision_training/deployment/keypoint_deployment.py`.

A detector or instance segmenter exported before 2026-11-27 takes `images` only: the clients of the repository refuse it, export the run again.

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
Before a model goes to production, its serving path and [number format](documentation/reference/tools_reference.md#the-same-values-in-every-format) set its speed, memory and drift from the FP32 model. The numbers come from the [serving benchmark](documentation/architecture_benchmarking/serving_benchmark_plan.md) on the DGX Spark, Triton 26.01.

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

#### Serving Benchmark Results
Should you need to pick a serving path, each cell gives CLS (the README classifier, 512 pixels), DET (run_9, 1024 pixels) and M2M (the sequence labelling tutorial run). The median, or p50, is the time half of the one-image requests stay under. The test metric is the score of the eager model, then the change in points of every other path. Triton rows use the exported configuration; the [tools reference](documentation/reference/tools_reference.md#serving-benchmark) reruns the benchmark.

| Path | One image, median (milliseconds) | Batches of 16 (images per second) | Test metric |
|---|---|---|---|
| In the process, eager PyTorch | CLS 2.2<br>DET 16.0<br>M2M 3.6 | CLS 349<br>DET 11<br>M2M 1,841 | CLS 82.73 % accuracy<br>DET 86.77 % mAP@0.5<br>M2M 77.15 % frame accuracy |
| In the process, TorchScript | CLS 3.3<br>DET 15.6<br>M2M 3.4 | CLS 355<br>DET 11<br>M2M 2,013 | not measured |
| Triton, TorchScript | CLS 4.5<br>DET 24.3<br>M2M 5.9 | CLS 320<br>DET 11<br>M2M 1,788 | CLS 0.00<br>DET 0.00<br>M2M +0.01 |
| Triton, ONNX Runtime CUDA | CLS 3.6<br>DET 19.5<br>M2M 5.3 | CLS 435<br>DET 71<br>M2M 2,207 | CLS 0.00<br>DET +0.01<br>M2M +0.01 |
| Triton, ONNX with TensorRT FP32 | CLS 3.0<br>DET 7.5<br>M2M 4.2 | CLS 646<br>DET 189<br>M2M 3,357 | CLS -0.01<br>DET +0.01<br>M2M 0.00 |
| Triton, ONNX with TensorRT FP16 | CLS 2.5<br>DET 7.7<br>M2M 3.1 | CLS 1,215<br>DET 189<br>M2M 6,249 | CLS -0.03<br>DET +0.21<br>M2M +0.02 |

In short:
- **TensorRT FP16 is the fastest**: 3.5 (CLS), 17 (DET) and 3.4 (M2M) times eager at batch 16, the metric within 0.21 points.
- **FP32 paths match eager** within 0.01 points.
- **TorchScript through Triton is not faster** than eager.

## Tests
After a change to the code, run the tests of `tests/`, whose folders mirror `vision_training/` and `scripts/` and include short trainings of every task on tiny synthetic datasets:

```bash
uv run pytest tests
```

In case you changed a single folder, run its mirror alone, e.g. `uv run pytest tests/configuration_processing`:

<p align="center">
  <img src="README/tests_layout.png" width="100%" />
</p>

## Docker Image
Should a training run in a container, the `Dockerfile` builds the trainer for `linux/amd64` (cloud machines) and `linux/arm64` (DGX Spark). The CUDA libraries come with the torch wheels, so the image starts from Ubuntu 24.04.

### Building The Image
Each time the image is built, the machine builds its own architecture:

```bash
# Build the training image
docker buildx build --platform linux/arm64 --tag vision-trainer:local --load .

# Build the test stage, which runs the tests in the image
docker buildx build --platform linux/arm64 --target test --tag vision-trainer:test --load .
```

So that the cloud machines and the Spark pull the same tag, each architecture is pushed under its own tag, then both are joined:

```bash
# Push the image of this machine, labelled with its commit (on an amd64 machine: linux/amd64 and <tag>-amd64)
docker buildx build --platform linux/arm64 --build-arg GIT_COMMIT="$(git rev-parse HEAD)" --tag <registry>/vision-trainer:<tag>-arm64 --push .

# Join both architectures under one tag
docker buildx imagetools create --tag <registry>/vision-trainer:<tag> <registry>/vision-trainer:<tag>-amd64 <registry>/vision-trainer:<tag>-arm64
```

### Running A Training
Before a training starts in a container, it needs the GPU, shared memory for its loader workers, and the data and run folders mounted at the paths of its configuration:

```bash
# Train with the GPU, the data and run folders mounted, and the configurations of the checkout
docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$HOME/Data:$HOME/Data" -v "$PWD/experiments:$PWD/experiments" \
    -v "$PWD/vision_training/configurations:/app/vision_training/configurations:ro" \
    vision-trainer:local python -m vision_training.main \
    --configuration_path=vision_training/configurations/classification/configuration_synthetic_shapes.yaml
```

Stop it with `docker stop --timeout 120 <container>`, so that the trainer saves its last checkpoint.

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
├── Dockerfile, .dockerignore          # Trainer image (stages uv, base, builder, test, runtime) and the files of its build
├── documentation/
│   ├── architecture_benchmarking/     # Experiment plans, copies of their results, stage figures, experiment_comparisons.yaml
│   ├── presentation/                  # Slide deck of the repository: deck.json, deck.css, one HTML file per slide and the figures made for it
│   ├── reference/                     # Training, tasks, configurations, tools and pretraining (ImageNet-22k, Open Images V7, order of the S, M and L sizes) in detail
│   ├── task workflows/                # One run of every task followed function by function
│   └── suggestions.md                 # Proposed improvements not implemented yet
├── vision_training/                   # Training framework
│   ├── main.py                        # Entry point of the trainings
│   ├── check_configuration.py         # Check of configuration files without training, for pipelines
│   ├── configurations/                # Example and synthetic configuration of every task
│   ├── configuration_processing/      # Loading, checks, run names and comparison of the configurations
│   ├── core/                          # Task registry and contracts shared by the tasks
│   ├── data/                          # Datasets of every task, loaders, preprocessing, augmentation, synthetic datasets
│   ├── models/                        # Backbone, task models, components, transfer between runs and published pretrained models
│   ├── losses/                        # Losses of every task
│   ├── trainers/                      # Base trainer, trainer of every task, checkpoints, moving average, speed benchmark
│   ├── evaluation/                    # Metrics, reports and checkpoint evaluation
│   ├── tracking/                      # MLflow tracking
│   ├── deployment/                    # Export, export size estimates, input contract, Triton server, throughput measurement
│   └── utilities/                     # File, tensor, mask and visualization helpers
├── pretrained_models/                 # Shared pretrained models: manifest.json and README.md tracked, the downloaded models git-ignored
├── scripts/                           # Configuration, data, deployment (serving benchmark, export size check), embedding, evaluation, model drawing and pretrained model publication and download scripts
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
