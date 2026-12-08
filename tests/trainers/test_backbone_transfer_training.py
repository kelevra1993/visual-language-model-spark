"""
Tests of the model transfers through the trainers of vision_training/trainers on a synthetic dataset: the backbone of a
classification run, frozen or fine-tuned at its own learning rate, initialises a new run that trains, saves and resumes
correctly, and a shorter backbone initialises the first blocks of a deeper run, only its loaded blocks being frozen or
fine-tuned at the multiplier, which a resume without the source run keeps. A classification head loaded without its
class layer initialises a run of other classes, only its hidden layers being frozen or fine-tuned at the multiplier.
The neck of a detection run initialises another detection run with its heads, frozen or fine-tuned at the multiplier
in the last optimizer group, a run loading the heads behind a random neck being warned. A new run naming a published
model of the repository ('pretrained_models/<name>') downloads it and starts from its averaged backbone, a resumed run
never reading it again.
"""

import copy
import json
import shutil
import pytest
import torch
import yaml

from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from vision_training.configuration_processing.configuration_loader import load_experiment_configuration
from vision_training.core.task_registry import get_trainer_class
from vision_training.data.synthetic.create_synthetic_dataset import create_synthetic_dataset
from vision_training.models.model_transfer import NORMALIZATION_LAYER_TYPES
from vision_training.models.pretrained_models import write_manifest
from vision_training.trainers.base_trainer import BaseTrainer
from vision_training.trainers.checkpointing import EXPONENTIAL_MOVING_AVERAGE_STATE_KEY
from vision_training.trainers.weight_averaging import AVERAGED_MODEL_STATE_KEY
from tests.fixtures.pretrained_model_fixtures import (LOCAL_DRIVE_FOLDER, move_models_folder, publish_to_local_drive,
                                                      serve_folder)

# Synthetic configuration of every task of the transfer tests
CONFIGURATIONS_FOLDER = Path(__file__).parents[2] / "vision_training" / "configurations"
SYNTHETIC_CONFIGURATION_PATHS = {
    "classification": CONFIGURATIONS_FOLDER / "classification" / "configuration_synthetic_shapes.yaml",
    "sequence_classification": (CONFIGURATIONS_FOLDER / "sequence_classification" /
                                "configuration_synthetic_sequences.yaml"),
    "semantic_segmentation": CONFIGURATIONS_FOLDER / "semantic_segmentation" / "configuration_synthetic_shapes.yaml",
    "object_detection": CONFIGURATIONS_FOLDER / "object_detection" / "configuration_synthetic_shapes.yaml",
    "instance_segmentation": CONFIGURATIONS_FOLDER / "instance_segmentation" / "configuration_synthetic_shapes.yaml",
    "self_supervised": CONFIGURATIONS_FOLDER / "self_supervised" / "configuration_synthetic_shapes.yaml"}

# Image size of the transfer tests and number of frames of their sequences, small enough for a few quick iterations
TRANSFER_IMAGE_SIZE = 64
TRANSFER_NUMBER_FRAMES = 4

# Learning rate of every transfer run, set here so that the expected learning rates of the parameter groups do not
# depend on the learning rate of the synthetic configuration files
TRANSFER_LEARNING_RATE = 1.0e-3

# Image size of the detection tasks, whose anchors must fit in the images, with anchor scales fitting it, and the small
# mask heads of the instance segmentation runs
DETECTION_TRANSFER_IMAGE_SIZE = 256
DETECTION_TRANSFER_ANCHOR_SCALES = {"5": [16, 32, 64], "6": [32, 64, 128], "7": [64, 128, 256]}
DETECTION_TRANSFER_MASK_HEAD = {"roi_align_pool_size": 7, "convolutions": [1, 16]}

# Blocks of the shorter source backbone of the transfer into a deeper backbone, the first 4 of the 6 blocks of the
# synthetic classifier, and the names of their tensors in the backbone state
SHORTER_SOURCE_BLOCKS = 4
LOADED_BLOCK_PREFIXES = tuple(f"convolution_blocks.{block_index}." for block_index in range(SHORTER_SOURCE_BLOCKS))

# Name of the published model of the repository the new run of the published model test names
PUBLISHED_MODEL_NAME = "shapes-classification-small"


def build_transfer_trainer(temporary_directory: Path, dataset_folder: Path, number_iterations: int,
                           pretrained_settings: Dict[str, Dict[str, Any]], configuration_name: str, task: str,
                           label_mapping_path: Optional[Path] = None, moving_average: bool = False,
                           backbone_convolutions: Optional[Dict[str, List[int]]] = None) -> BaseTrainer:
    """
    Writes a copy of the synthetic configuration of a task (synthetic shapes classification, segmentation, object
    detection, instance segmentation or self-supervised learning, or synthetic sequences classification with
    sequences of at most 4 frames) for a quick run on the generated dataset, with the given pretrained settings, and
    builds its trainer exactly like main.py does. The detection tasks run on 256 pixel images with anchors fitting
    them, and the instance segmentation with small mask heads. Another label mapping trains the run on some of the
    classes of the dataset only, the moving average of the weights can be turned on, and the backbone can be given
    other blocks (a shorter source backbone, for instance).

    Args:
        temporary_directory (Path): The pytest temporary directory receiving the configuration and the experiments.
        dataset_folder (Path): The root folder of the generated synthetic dataset.
        number_iterations (int): The number of training iterations of the run.
        pretrained_settings (Dict[str, Dict[str, Any]]): The 'pretrained' settings replaced for the run, by section.
        configuration_name (str): The file name of the written configuration.
        task (str): "classification", "sequence_classification", "semantic_segmentation", "object_detection",
            "instance_segmentation" or "self_supervised".
        label_mapping_path (Optional[Path]): The label mapping of the run, None for the one of the generated dataset.
            Defaults to None.
        moving_average (bool): Whether the run keeps a moving average of its weights. Defaults to False.
        backbone_convolutions (Optional[Dict[str, List[int]]]): The 'Backbone.convolutions' of the run, None for those
            of the synthetic configuration. Defaults to None.

    Returns:
        BaseTrainer: The trainer of the run.
    """
    configuration = yaml.safe_load(stream=SYNTHETIC_CONFIGURATION_PATHS[task].read_text())

    # Run in the temporary directory, on the generated splits, saving at iteration 2 and at the end of the run
    configuration["ExperimentConfiguration"].update({"experiment_folder": str(temporary_directory / "experiments"),
                                                     "train_data_folder": str(dataset_folder / "train"),
                                                     "validation_data_folder": str(dataset_folder / "validation"),
                                                     "test_data_folder": str(dataset_folder / "test"),
                                                     "batch_size": 4, "information_dump": 2,
                                                     "weight_saving_iterations": 4,
                                                     "intermediate_weight_saving_iterations": 2,
                                                     "number_iterations": number_iterations,
                                                     "validation_iteration_ratio": 2,
                                                     "learning_rate": TRANSFER_LEARNING_RATE})
    configuration["ExperimentConfiguration"]["diagnosis_modes"].update({"compute_receptive_field": False,
                                                                        "view_input_images": False})
    # Small images, the detectors taking their own size with anchor scales and mask heads fitted to it
    configuration["Data"]["image_settings"]["size"] = TRANSFER_IMAGE_SIZE
    if "DetectionLevels" in configuration:
        configuration["Data"]["image_settings"]["size"] = DETECTION_TRANSFER_IMAGE_SIZE
        for level, scales in DETECTION_TRANSFER_ANCHOR_SCALES.items():
            configuration["DetectionLevels"][level]["anchors"]["scales"] = scales
    if "MaskHead" in configuration:
        configuration["MaskHead"]["mask_resolution"] = 14
        for level in DETECTION_TRANSFER_ANCHOR_SCALES:
            configuration["DetectionLevels"][level]["mask_head"] = DETECTION_TRANSFER_MASK_HEAD

    # Short sequences, and the label mapping of the generated dataset unless the run is given another one
    if task == "sequence_classification":
        configuration["Data"]["sequence_settings"]["maximum_sequence_length"] = TRANSFER_NUMBER_FRAMES
    if label_mapping_path is None:
        label_mapping_path = dataset_folder / "label_mapping.json"
    configuration["Data"]["label_mapping"]["mapping_file_path"] = str(label_mapping_path)

    # The moving average, the backbone blocks and the pretrained sections asked by the test
    configuration["Optimization"]["exponential_moving_average"]["activated"] = moving_average
    if backbone_convolutions is not None:
        configuration["Backbone"]["convolutions"] = backbone_convolutions
    for section_name, section_settings in pretrained_settings.items():
        configuration[section_name]["pretrained"].update(section_settings)

    # Write the configuration and build its trainer from the loaded file, as main.py does
    configuration_path = temporary_directory / configuration_name
    configuration_path.write_text(data=yaml.safe_dump(data=configuration))
    experiment_configuration, model_configuration = load_experiment_configuration(configuration_path=configuration_path)
    return get_trainer_class(task=task)(experiment_configuration=experiment_configuration,
                                        model_configuration=model_configuration, configuration_path=configuration_path)


def test_trained_backbone_initialises_a_frozen_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the backbone transfer through the trainers: a run initialised by the backbone of another run starts with
    exactly its weights in its own folder (named with PT and FRZ), its frozen backbone keeps its weights and batch
    normalization statistics while its head learns, its checkpoints record the source run, and resuming it does not
    load the source backbone again but keeps it frozen. A run fine-tuning the transferred backbone ten times slower
    gets a second optimizer parameter group, and resuming it with another learning rate multiplier keeps its folder
    and its groups while the backbone learns at the new rate.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainers.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=TRANSFER_IMAGE_SIZE,
                             split_sizes={"train": 8, "validation": 4, "test": 4}, maximum_objects=1,
                             minimum_frames=1, maximum_frames=1, number_workers=2, task="classification")
    no_transfer = {"experiment_folder": None, "iteration": None, "freeze": False, "learning_rate_multiplier": 1.0}

    # Source run trained from random weights, saved at iterations 2 and 3
    source_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                            number_iterations=3, pretrained_settings={"Backbone": no_transfer},
                                            configuration_name="source.yaml", task="classification")
    source_trainer.run_training_loop()
    source_backbone_state = {parameter_name[len("backbone."):]: parameter_value for parameter_name, parameter_value in
                             torch.load(f=source_trainer.weights_directory / "Iteration_3" / "model_000003.pt",
                                        map_location="cpu", weights_only=True)["model_state"].items()
                             if parameter_name.startswith("backbone.")}

    # Frozen run initialised by the source backbone, in its own folder
    frozen_settings = {**no_transfer, "experiment_folder": str(source_trainer.experiment_folder), "freeze": True}
    frozen_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                            number_iterations=3, pretrained_settings={"Backbone": frozen_settings},
                                            configuration_name="frozen.yaml", task="classification")
    assert frozen_trainer.run_name == source_trainer.run_name.replace("2x64.2x128_", "2x64.2x128-PT-FRZ_")
    assert frozen_trainer.pretrained_checkpoint_paths == {
        "Backbone": source_trainer.weights_directory / "Iteration_3" / "model_000003.pt", "ClassificationHead": None}
    for parameter_name, parameter_value in frozen_trainer.model.backbone.state_dict().items():
        assert torch.equal(input=parameter_value.cpu(), other=source_backbone_state[parameter_name])

    # Training changes the head only, the frozen backbone keeping its weights and statistics
    head_state_before = copy.deepcopy(frozen_trainer.model.classification_head.state_dict())
    frozen_trainer.run_training_loop()
    for parameter_name, parameter_value in frozen_trainer.model.backbone.state_dict().items():
        assert torch.equal(input=parameter_value.cpu(), other=source_backbone_state[parameter_name]), parameter_name
    assert any(not torch.equal(input=parameter_value, other=head_state_before[parameter_name])
               for parameter_name, parameter_value in frozen_trainer.model.classification_head.state_dict().items())
    frozen_checkpoint = torch.load(f=frozen_trainer.weights_directory / "Iteration_3" / "model_000003.pt",
                                   map_location="cpu", weights_only=True)
    assert frozen_checkpoint["pretrained_backbone"] == str(source_trainer.experiment_folder)
    assert frozen_checkpoint["pretrained_classification_head"] is None

    # Resuming the frozen run keeps its own weights, without loading the source backbone again
    resumed_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                             number_iterations=1, pretrained_settings={"Backbone": frozen_settings},
                                             configuration_name="frozen.yaml", task="classification")
    assert resumed_trainer.start_iteration == 4 and resumed_trainer.pretrained_checkpoint_paths["Backbone"] is None
    assert "The Pretrained Backbone Is Not Loaded Again" in capsys.readouterr().out
    assert all(not parameter.requires_grad for parameter in resumed_trainer.model.backbone.parameters())

    # Fine-tuning run: the transferred backbone learns ten times slower than the head, saved at iteration 2
    fine_tuning_settings = {**no_transfer, "experiment_folder": str(source_trainer.experiment_folder),
                            "learning_rate_multiplier": 0.1}
    fine_tuning_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                                 number_iterations=2,
                                                 pretrained_settings={"Backbone": fine_tuning_settings},
                                                 configuration_name="fine_tuning.yaml", task="classification")
    assert "-PT_" in fine_tuning_trainer.run_name and "BLR" not in fine_tuning_trainer.run_name
    assert [parameter_group["lr"] for parameter_group in fine_tuning_trainer.optimizer.param_groups] == pytest.approx(
        expected=[1e-3, 1e-4])
    assert len(fine_tuning_trainer.optimizer.param_groups[1]["params"]) == len(
        list(fine_tuning_trainer.model.backbone.parameters()))
    fine_tuning_trainer.run_training_loop()

    # Resuming it with another multiplier keeps its folder and the layout of its optimizer groups, and the backbone
    # learns at the new rate from the next step on
    resumed_fine_tuning_trainer = build_transfer_trainer(
        temporary_directory=tmp_path, dataset_folder=dataset_folder, number_iterations=3,
        pretrained_settings={"Backbone": {**fine_tuning_settings, "learning_rate_multiplier": 1.0}},
        configuration_name="fine_tuning.yaml", task="classification")
    assert resumed_fine_tuning_trainer.run_name == fine_tuning_trainer.run_name
    assert resumed_fine_tuning_trainer.start_iteration == 3
    assert resumed_fine_tuning_trainer.base_learning_rates == pytest.approx(expected=[1e-3, 1e-3])
    resumed_fine_tuning_trainer.run_training_loop()
    resumed_parameter_groups = resumed_fine_tuning_trainer.optimizer.param_groups
    assert len(resumed_parameter_groups) == 2
    assert resumed_parameter_groups[1]["lr"] == pytest.approx(expected=resumed_parameter_groups[0]["lr"])


def list_block_parameter_identifiers(trainer: BaseTrainer, first_block: int, end_block: int) -> Set[int]:
    """
    Gives the identifiers of the parameters of some backbone blocks of a trainer, to tell in which optimizer group
    they learn.

    Args:
        trainer (BaseTrainer): The trainer.
        first_block (int): The first block, indexed from 0.
        end_block (int): The block after the last one, indexed from 0.

    Returns:
        Set[int]: The identifiers of the parameters of the blocks.
    """
    return {id(parameter) for block in list(trainer.model.backbone.convolution_blocks)[first_block:end_block]
            for parameter in block.parameters()}


def test_shorter_backbone_initialises_a_deeper_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies a backbone deeper than its source backbone through the trainers: a run of 6 blocks initialised by the 4
    blocks of another run starts with exactly their weights, its frozen loaded blocks keep their weights and batch
    normalization statistics while its 2 next blocks learn, its checkpoints record the 4 loaded blocks, and resuming it
    once the source run is gone keeps the same blocks frozen. A run fine-tuning the loaded blocks ten times slower with
    fixed normalization parameters puts only them in the backbone group, the next blocks learning at the learning rate
    of the run with their normalization, and resumes with the same groups without its source run.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainers.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=TRANSFER_IMAGE_SIZE,
                             split_sizes={"train": 8, "validation": 4, "test": 4}, maximum_objects=1,
                             minimum_frames=1, maximum_frames=1, number_workers=2, task="classification")
    no_transfer = {"experiment_folder": None, "iteration": None, "freeze": False, "learning_rate_multiplier": 1.0}

    # Source run of the first blocks of the synthetic backbone, saved at iterations 2 and 3
    synthetic_configuration = yaml.safe_load(stream=SYNTHETIC_CONFIGURATION_PATHS["classification"].read_text())
    number_blocks = len(synthetic_configuration["Backbone"]["convolutions"])
    synthetic_blocks = list(synthetic_configuration["Backbone"]["convolutions"].items())
    source_convolutions = dict(synthetic_blocks[:SHORTER_SOURCE_BLOCKS])
    source_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                            number_iterations=3, pretrained_settings={"Backbone": no_transfer},
                                            configuration_name="source.yaml", task="classification",
                                            backbone_convolutions=source_convolutions)
    source_trainer.run_training_loop()
    source_backbone_state = {parameter_name[len("backbone."):]: parameter_value for parameter_name, parameter_value in
                             torch.load(f=source_trainer.weights_directory / "Iteration_3" / "model_000003.pt",
                                        map_location="cpu", weights_only=True)["model_state"].items()
                             if parameter_name.startswith("backbone.")}
    moved_source_folder = tmp_path / "moved_source_run"

    # Frozen deeper run: the loaded blocks hold the source weights and are frozen, the next blocks learn
    frozen_settings = {**no_transfer, "experiment_folder": str(source_trainer.experiment_folder), "freeze": True}
    frozen_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                            number_iterations=3, pretrained_settings={"Backbone": frozen_settings},
                                            configuration_name="deeper_frozen.yaml", task="classification")
    assert "-PT-FRZ_" in frozen_trainer.run_name and frozen_trainer.loaded_backbone_blocks == SHORTER_SOURCE_BLOCKS
    assert len(frozen_trainer.optimizer.param_groups) == 1
    for parameter_name, parameter_value in frozen_trainer.model.backbone.named_parameters():
        assert parameter_value.requires_grad == (not parameter_name.startswith(LOADED_BLOCK_PREFIXES)), parameter_name
    frozen_backbone_before = copy.deepcopy(frozen_trainer.model.backbone.state_dict())
    for tensor_name, tensor_value in source_backbone_state.items():
        assert torch.equal(input=frozen_backbone_before[tensor_name].cpu(), other=tensor_value), tensor_name

    # Training keeps the loaded blocks, statistics included, and changes the next blocks
    frozen_trainer.run_training_loop()
    for tensor_name, tensor_value in frozen_trainer.model.backbone.state_dict().items():
        if tensor_name.startswith(LOADED_BLOCK_PREFIXES):
            assert torch.equal(input=tensor_value, other=frozen_backbone_before[tensor_name]), tensor_name
    assert any(not torch.equal(input=tensor_value, other=frozen_backbone_before[tensor_name])
               for tensor_name, tensor_value in frozen_trainer.model.backbone.state_dict().items()
               if not tensor_name.startswith(LOADED_BLOCK_PREFIXES) and tensor_name.endswith(".weight"))
    frozen_checkpoint = torch.load(f=frozen_trainer.weights_directory / "Iteration_3" / "model_000003.pt",
                                   map_location="cpu", weights_only=True)
    assert frozen_checkpoint["pretrained_backbone_blocks"] == SHORTER_SOURCE_BLOCKS
    console_output = capsys.readouterr().out
    assert (f"Starts With The {SHORTER_SOURCE_BLOCKS} Blocks Of The Pretrained Backbone, Its Blocks "
            f"{SHORTER_SOURCE_BLOCKS + 1} To {number_blocks} Keeping Random Weights" in console_output)
    assert (f"Loaded Blocks       : {SHORTER_SOURCE_BLOCKS} Of {number_blocks}, Blocks {SHORTER_SOURCE_BLOCKS + 1} To "
            f"{number_blocks} Random At The Run Learning Rate" in console_output)

    # Resuming once the source run is gone reads the loaded blocks from the checkpoint and keeps them frozen
    source_trainer.experiment_folder.rename(target=moved_source_folder)
    resumed_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                             number_iterations=1, pretrained_settings={"Backbone": frozen_settings},
                                             configuration_name="deeper_frozen.yaml", task="classification")
    assert resumed_trainer.start_iteration == 4 and resumed_trainer.loaded_backbone_blocks == SHORTER_SOURCE_BLOCKS
    for parameter_name, parameter_value in resumed_trainer.model.backbone.named_parameters():
        assert parameter_value.requires_grad == (not parameter_name.startswith(LOADED_BLOCK_PREFIXES)), parameter_name
    moved_source_folder.rename(target=source_trainer.experiment_folder)

    # Fine-tuning deeper run: the loaded blocks learn ten times slower with fixed normalization parameters, the next
    # blocks at the learning rate of the run with their normalization
    fine_tuning_settings = {**no_transfer, "experiment_folder": str(source_trainer.experiment_folder),
                            "learning_rate_multiplier": 0.1, "freeze_normalization_parameters": True}
    fine_tuning_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                                 number_iterations=2,
                                                 pretrained_settings={"Backbone": fine_tuning_settings},
                                                 configuration_name="deeper_fine_tuning.yaml", task="classification")
    parameter_groups = fine_tuning_trainer.optimizer.param_groups
    assert [parameter_group["lr"] for parameter_group in parameter_groups] == pytest.approx(expected=[1e-3, 1e-4])
    assert {id(parameter) for parameter in parameter_groups[1]["params"]} == list_block_parameter_identifiers(
        trainer=fine_tuning_trainer, first_block=0, end_block=SHORTER_SOURCE_BLOCKS)
    next_block_identifiers = list_block_parameter_identifiers(
        trainer=fine_tuning_trainer, first_block=SHORTER_SOURCE_BLOCKS, end_block=number_blocks)
    assert next_block_identifiers <= {id(parameter) for parameter in parameter_groups[0]["params"]}
    for module_name, module in fine_tuning_trainer.model.backbone.named_modules():
        if isinstance(module, NORMALIZATION_LAYER_TYPES):
            assert all(parameter.requires_grad == (not f"{module_name}.".startswith(LOADED_BLOCK_PREFIXES))
                       for parameter in module.parameters()), module_name
    fine_tuning_trainer.run_training_loop()

    # Resuming it without its source run keeps the layout of its optimizer groups
    source_trainer.experiment_folder.rename(target=moved_source_folder)
    resumed_fine_tuning_trainer = build_transfer_trainer(
        temporary_directory=tmp_path, dataset_folder=dataset_folder, number_iterations=3,
        pretrained_settings={"Backbone": fine_tuning_settings}, configuration_name="deeper_fine_tuning.yaml",
        task="classification")
    assert resumed_fine_tuning_trainer.start_iteration == 3
    resumed_parameter_groups = resumed_fine_tuning_trainer.optimizer.param_groups
    assert [len(parameter_group["params"]) for parameter_group in resumed_parameter_groups] == [
        len(parameter_group["params"]) for parameter_group in parameter_groups]
    resumed_fine_tuning_trainer.run_training_loop()


def test_head_without_class_layer_initialises_a_run_of_other_classes(tmp_path: Path,
                                                                     capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the transfer of a classification head without its class layer ('ClassificationHead.pretrained.class_layer'
    False) through the trainers: a run trained on 2 of the classes of its source run, which the head with its class
    layer cannot initialise, starts with the hidden layers of the source head in its own folder (named with HPT and
    HRCL), its class layer keeping its own initialisation; fine-tuned at the multiplier, the hidden layers form the
    second optimizer group and the class layer learns in the first one at the learning rate of the run, a layout its
    resume keeps; frozen (HFRZ), its hidden layers keep their weights while its class layer learns.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainers.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=TRANSFER_IMAGE_SIZE,
                             split_sizes={"train": 8, "validation": 4, "test": 4}, maximum_objects=1,
                             minimum_frames=1, maximum_frames=1, number_workers=2, task="classification")

    # Source run trained from random weights on every class of the dataset, saved at iterations 2 and 3
    source_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                            number_iterations=3, pretrained_settings={},
                                            configuration_name="source.yaml", task="classification")
    source_trainer.run_training_loop()
    source_head_state = {parameter_name[len("classification_head."):]: parameter_value
                         for parameter_name, parameter_value in
                         torch.load(f=source_trainer.weights_directory / "Iteration_3" / "model_000003.pt",
                                    map_location="cpu", weights_only=True)["model_state"].items()
                         if parameter_name.startswith("classification_head.")}

    # Label mapping merging the categories of the dataset into 2 classes, fewer than the source run predicts, so that
    # every training image keeps a class
    label_mapping = json.loads(s=(dataset_folder / "label_mapping.json").read_text())
    kept_label_mapping = {category: class_index % 2 for category, class_index in label_mapping.items()}
    kept_label_mapping_path = tmp_path / "two_class_label_mapping.json"
    kept_label_mapping_path.write_text(data=json.dumps(obj=kept_label_mapping))
    assert len(source_trainer.list_class_names()) > len(set(kept_label_mapping.values())) == 2

    # Fine-tuning run: hidden layers of the source head ten times slower, class layer at the learning rate of the run
    head_settings = {"experiment_folder": str(source_trainer.experiment_folder), "class_layer": False,
                     "learning_rate_multiplier": 0.1}
    fine_tuning_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                                 number_iterations=2,
                                                 pretrained_settings={"ClassificationHead": head_settings},
                                                 configuration_name="head_fine_tuning.yaml", task="classification",
                                                 label_mapping_path=kept_label_mapping_path)
    assert "-HPT-HRCL_MC2" in fine_tuning_trainer.run_name
    assert "Classification Head : Loaded Without Its Class Layer" in capsys.readouterr().out
    head = fine_tuning_trainer.model.classification_head
    for parameter_name, parameter_value in head.state_dict().items():
        if not parameter_name.startswith("classifier."):
            assert torch.equal(input=parameter_value.cpu(), other=source_head_state[parameter_name]), parameter_name
    assert head.classifier.out_features == 2
    parameter_groups = fine_tuning_trainer.optimizer.param_groups
    assert [parameter_group["lr"] for parameter_group in parameter_groups] == pytest.approx(expected=[1e-3, 1e-4])
    assert {id(parameter) for parameter in parameter_groups[1]["params"]} == {
        id(parameter) for parameter in head.fully_connected_block.parameters()}
    assert {id(parameter) for parameter in head.classifier.parameters()} <= {
        id(parameter) for parameter in parameter_groups[0]["params"]}
    fine_tuning_trainer.run_training_loop()

    # Resuming it keeps its folder and the layout of its optimizer groups
    resumed_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                             number_iterations=3,
                                             pretrained_settings={"ClassificationHead": head_settings},
                                             configuration_name="head_fine_tuning.yaml", task="classification",
                                             label_mapping_path=kept_label_mapping_path)
    assert resumed_trainer.run_name == fine_tuning_trainer.run_name and resumed_trainer.start_iteration == 3
    assert [len(parameter_group["params"]) for parameter_group in resumed_trainer.optimizer.param_groups] == [
        len(parameter_group["params"]) for parameter_group in parameter_groups]
    resumed_trainer.run_training_loop()

    # Frozen run: the hidden layers keep the source weights, the class layer learns
    frozen_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                            number_iterations=2,
                                            pretrained_settings={"ClassificationHead": {**head_settings,
                                                                                        "freeze": True}},
                                            configuration_name="head_frozen.yaml", task="classification",
                                            label_mapping_path=kept_label_mapping_path)
    assert "-HPT-HRCL-HFRZ_MC2" in frozen_trainer.run_name
    assert len(frozen_trainer.optimizer.param_groups) == 1
    frozen_head = frozen_trainer.model.classification_head
    classifier_state_before = copy.deepcopy(frozen_head.classifier.state_dict())
    frozen_trainer.run_training_loop()
    for parameter_name, parameter_value in frozen_head.state_dict().items():
        if not parameter_name.startswith("classifier."):
            assert torch.equal(input=parameter_value.cpu(), other=source_head_state[parameter_name]), parameter_name
    assert all(not torch.equal(input=parameter_value, other=classifier_state_before[parameter_name])
               for parameter_name, parameter_value in frozen_head.classifier.state_dict().items())


def test_trained_neck_initialises_a_detection_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """
    Verifies the transfer of the feature pyramid neck through the detection trainer: a run initialised by the neck,
    the region proposal heads and the detection heads of another run starts with exactly the weights of its neck in its
    own folder (named with NPT and NFRZ), without warning since its heads read the neck they were trained behind; its
    frozen neck keeps its weights and batch normalization statistics while the rest learns, and its checkpoints record
    the source run of the neck. A run fine-tuning the neck ten times slower puts its parameters in the last optimizer
    group, after the group of the detection heads, and a run loading the heads behind a random neck is warned.

    Args:
        tmp_path (Path): The pytest temporary directory.
        capsys (pytest.CaptureFixture): The pytest fixture capturing the console output of the trainers.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=DETECTION_TRANSFER_IMAGE_SIZE,
                             split_sizes={"train": 8, "validation": 4, "test": 4}, maximum_objects=4,
                             minimum_frames=1, maximum_frames=1, number_workers=2, task="object_detection")

    # Source run with the feature pyramid of the synthetic configuration, trained from random weights
    source_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                            number_iterations=3, pretrained_settings={},
                                            configuration_name="source.yaml", task="object_detection")
    assert source_trainer.model_configuration["Neck"]["type"] == "feature_pyramid"
    source_trainer.run_training_loop()
    source_folder = str(source_trainer.experiment_folder)
    source_neck_state = {parameter_name[len("neck."):]: parameter_value for parameter_name, parameter_value in
                         torch.load(f=source_trainer.weights_directory / "Iteration_3" / "model_000003.pt",
                                    map_location="cpu", weights_only=True)["model_state"].items()
                         if parameter_name.startswith("neck.")}
    assert source_neck_state

    # Frozen neck loaded with the heads of the same run, which read the neck they were trained behind
    frozen_settings = {"Neck": {"experiment_folder": source_folder, "freeze": True},
                       "RegionProposal": {"experiment_folder": source_folder},
                       "Detector": {"experiment_folder": source_folder, "class_layers": True}}
    frozen_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                            number_iterations=3, pretrained_settings=frozen_settings,
                                            configuration_name="frozen_neck.yaml", task="object_detection")
    assert "-NFPN32BN-NPT-NFRZ_" in frozen_trainer.run_name
    console_output = capsys.readouterr().out
    assert "Neck Initialised From The Trained Weights Of" in console_output
    assert "- Pretrained Neck" in console_output
    assert "Were Trained Behind The Neck" not in console_output
    frozen_neck = frozen_trainer.model.neck
    for parameter_name, parameter_value in frozen_neck.state_dict().items():
        assert torch.equal(input=parameter_value.cpu(), other=source_neck_state[parameter_name]), parameter_name
    assert all(not parameter.requires_grad for parameter in frozen_neck.parameters())
    # Groups of the first parameters and of the two transferred heads, the frozen neck learning in none
    assert len(frozen_trainer.optimizer.param_groups) == 3

    # Training changes the rest of the model, the frozen neck keeping its weights and batch statistics
    frozen_trainer.run_training_loop()
    for parameter_name, parameter_value in frozen_neck.state_dict().items():
        assert torch.equal(input=parameter_value.cpu(), other=source_neck_state[parameter_name]), parameter_name
    frozen_checkpoint = torch.load(f=frozen_trainer.weights_directory / "Iteration_3" / "model_000003.pt",
                                   map_location="cpu", weights_only=True)
    assert frozen_checkpoint["pretrained_neck"] == source_folder

    # Fine-tuning run: the neck learns ten times slower, in the last group after the one of the detection heads
    fine_tuning_settings = {"Neck": {"experiment_folder": source_folder, "learning_rate_multiplier": 0.1},
                            "Detector": {"experiment_folder": source_folder, "class_layers": True,
                                         "learning_rate_multiplier": 0.5}}
    fine_tuning_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                                 number_iterations=2, pretrained_settings=fine_tuning_settings,
                                                 configuration_name="fine_tuning_neck.yaml", task="object_detection")
    assert "-NFPN32BN-NPT_" in fine_tuning_trainer.run_name
    parameter_groups = fine_tuning_trainer.optimizer.param_groups
    assert [parameter_group["lr"] for parameter_group in parameter_groups] == pytest.approx(
        expected=[1e-3, 5e-4, 1e-4])
    assert {id(parameter) for parameter in parameter_groups[2]["params"]} == {
        id(parameter) for parameter in fine_tuning_trainer.model.neck.parameters()}

    # Heads loaded behind a neck starting from random weights are warned
    capsys.readouterr()
    build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder, number_iterations=2,
                           pretrained_settings={"Detector": {"experiment_folder": source_folder,
                                                             "class_layers": True}},
                           configuration_name="random_neck.yaml", task="object_detection")
    assert ("The Pretrained Detection Heads Were Trained Behind The Neck Of Their Source Run, But The Neck Of This Run "
            "Starts From Random Weights") in capsys.readouterr().out


def test_published_model_is_downloaded_by_a_new_run_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies the published models through the trainers: a new run naming 'pretrained_models/<name>' downloads the
    published model from the shared Google Drive folder (a local folder served over HTTP) and starts with the averaged
    backbone of its source run, although it keeps no moving average itself, while resuming it neither downloads nor
    reads the model again, its folder and the Drive folder being gone.

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture moving the models folder of the repository.
    """
    dataset_folder = tmp_path / "synthetic_shapes"
    create_synthetic_dataset(output_folder=str(dataset_folder), image_size=TRANSFER_IMAGE_SIZE,
                             split_sizes={"train": 8, "validation": 4, "test": 4}, maximum_objects=1,
                             minimum_frames=1, maximum_frames=1, number_workers=2, task="classification")
    no_transfer = {"experiment_folder": None, "iteration": None, "freeze": False, "learning_rate_multiplier": 1.0}

    # Source run keeping a moving average, saved at iterations 2 and 3, published from its last checkpoint
    source_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                            number_iterations=3, pretrained_settings={"Backbone": no_transfer},
                                            configuration_name="source.yaml", task="classification",
                                            moving_average=True)
    source_trainer.run_training_loop()
    model_entry = publish_to_local_drive(run_folder=source_trainer.experiment_folder,
                                         model_name=PUBLISHED_MODEL_NAME, iteration=3,
                                         served_folder=tmp_path / "served")
    assert model_entry["weights"] == "averaged"
    source_checkpoint = torch.load(f=source_trainer.weights_directory / "Iteration_3" / "model_000003.pt",
                                   map_location="cpu", weights_only=True)
    averaged_backbone_state = {
        parameter_name[len("backbone."):]: parameter_value for parameter_name, parameter_value in
        source_checkpoint[EXPONENTIAL_MOVING_AVERAGE_STATE_KEY][AVERAGED_MODEL_STATE_KEY].items()
        if parameter_name.startswith("backbone.")}

    # A new run naming the published model downloads it and starts from its averaged backbone
    published_settings = {**no_transfer, "experiment_folder": f"pretrained_models/{PUBLISHED_MODEL_NAME}"}
    with serve_folder(folder=tmp_path / "served") as storage_url:
        models_folder = move_models_folder(monkeypatch=monkeypatch, repository_root=tmp_path / "repository",
                                           storage_url=storage_url)
        write_manifest(manifest={"drive_folder": LOCAL_DRIVE_FOLDER, "drive_folder_url": None,
                                 "models": {PUBLISHED_MODEL_NAME: model_entry}},
                       manifest_path=models_folder / "manifest.json")
        new_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                             number_iterations=2,
                                             pretrained_settings={"Backbone": published_settings},
                                             configuration_name="published.yaml", task="classification")
    assert new_trainer.pretrained_checkpoint_paths["Backbone"] == \
        models_folder / PUBLISHED_MODEL_NAME / "Weights" / "Iteration_3" / "model_000003.pt"
    for parameter_name, parameter_value in new_trainer.model.backbone.state_dict().items():
        assert torch.equal(input=parameter_value.cpu(), other=averaged_backbone_state[parameter_name])
    new_trainer.run_training_loop()

    # Resuming the run reads its own checkpoint, the model folder and the Drive folder being gone
    shutil.rmtree(path=models_folder / PUBLISHED_MODEL_NAME)
    resumed_trainer = build_transfer_trainer(temporary_directory=tmp_path, dataset_folder=dataset_folder,
                                             number_iterations=1,
                                             pretrained_settings={"Backbone": published_settings},
                                             configuration_name="published.yaml", task="classification")
    assert resumed_trainer.start_iteration == 3 and resumed_trainer.pretrained_checkpoint_paths["Backbone"] is None
    assert not (models_folder / PUBLISHED_MODEL_NAME).exists()
