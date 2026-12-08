"""
Tests of the local inference model of vision_training/deployment/deployment_utilities.py, the network of a trained run
run in the process by run_inference.py, the serving benchmarks and the inference page of the control panel
(control_panel/inference_worker.py): the trained weights of a checkpoint, or the moving average stored next to them,
loaded on the GPU as asked, the averaged weights of a checkpoint saved without them refused, and the weights choice
passed on to the decoding of a frame selector so that it reads the thresholds of the evaluation of those weights. The
run is a tiny classifier of 32 pixel inputs and 3 classes written in the temporary folder of the test.
"""

import json
import pytest
import torch

from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple

from vision_training.configuration_processing.configuration_loader import load_experiment_configuration
from vision_training.data.data_record import CLASSES_RECORD_KEY, DATA_RECORD_FILE_NAME
from vision_training.deployment import deployment_utilities
from vision_training.deployment.deployment_utilities import load_decoding_settings, load_local_inference_model
from vision_training.models.model_registry import MODEL_DTYPE, TASK_MODEL_CLASSES
from vision_training.trainers.checkpointing import get_checkpoint_file, save_checkpoint
from vision_training.trainers.weight_averaging import ExponentialMovingAverage
from tests.deployment.test_deployment_utilities import write_test_experiment

# Iteration of the checkpoint of the test runs, and the class names of their data record, one per class of the label
# mapping written by write_test_experiment
TEST_ITERATION = 3
TEST_CLASS_NAMES = ["class_0", "class_1", "class_2"]

# Spread of the noise moving the trained weights away from their average, small enough to keep the outputs finite
TRAINED_WEIGHT_NOISE = 0.1

requires_cuda = pytest.mark.skipif(condition=not torch.cuda.is_available(),
                                   reason="The local inference model runs on the GPU.")


def write_averaged_classifier_run(run_folder: Path, keep_average: bool) -> Tuple[Dict[str, torch.Tensor],
                                                                                 Dict[str, torch.Tensor]]:
    """
    Writes the run folder of a tiny trained classifier as the trainers save it, for the local inference model and the
    inference sessions of the control panel: the synthetic classification configuration with 32 pixel inputs and 3
    classes, one checkpoint whose trained weights differ from the moving average stored next to them (or a checkpoint
    without average), and the record of its data naming its classes.

    Args:
        run_folder (Path): The run folder to create.
        keep_average (bool): True to store the moving average of the weights in the checkpoint.

    Returns:
        Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]: The saved state of the trained weights and that of the
            averaged weights, on the CPU.
    """
    write_test_experiment(experiment_folder=run_folder, task="classification")
    _, model_configuration = load_experiment_configuration(
        configuration_path=run_folder / "training_configuration.yaml")

    # Average started from the seeded weights, then the trained weights moved away from it
    torch.manual_seed(seed=0)
    model = TASK_MODEL_CLASSES["classification"](configuration=model_configuration, device=torch.device("cpu"),
                                                 dtype=MODEL_DTYPE)
    moving_average = ExponentialMovingAverage(model=model, decay=0.999)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(other=TRAINED_WEIGHT_NOISE * torch.randn_like(input=parameter))
    save_checkpoint(weights_directory=run_folder / "Weights", iteration=TEST_ITERATION, model=model,
                    optimizer=torch.optim.Adam(params=model.parameters()), metadata={"task": "classification"},
                    exponential_moving_average_state=moving_average.state_dict() if keep_average else None)

    # Classes of the data record written by BaseTrainer.save_data_record
    class_records = [{"class_index": class_index, "class_name": class_name, "category_ids": [class_index]}
                     for class_index, class_name in enumerate(TEST_CLASS_NAMES)]
    (run_folder / DATA_RECORD_FILE_NAME).write_text(data=json.dumps(obj={CLASSES_RECORD_KEY: class_records}))
    return ({name: tensor.clone() for name, tensor in model.state_dict().items()},
            {name: tensor.clone() for name, tensor in moving_average.averaged_model.state_dict().items()})


@requires_cuda
@pytest.mark.parametrize(argnames="use_averaged_weights", argvalues=[False, True])
def test_local_inference_model_holds_the_chosen_weights(tmp_path: Path, use_averaged_weights: bool) -> None:
    """
    Verifies that the local inference model of a checkpoint holds its trained weights, or the moving average stored
    next to them when asked, in evaluation mode, and that a classifier gets no frame selection decoding.

    Args:
        tmp_path (Path): The pytest temporary folder holding the run.
        use_averaged_weights (bool): Whether the moving average of the weights is loaded.
    """
    run_folder = tmp_path / "CLS_TEST"
    trained_state, averaged_state = write_averaged_classifier_run(run_folder=run_folder, keep_average=True)
    inference_model, specification = load_local_inference_model(experiment_folder=run_folder, iteration=TEST_ITERATION,
                                                                use_averaged_weights=use_averaged_weights)
    assert not inference_model.training
    assert [model_input["name"] for model_input in specification["inputs"]] == ["images"]

    # Every tensor equal to the chosen weights, some of them different from the other weights
    expected_state, other_state = (averaged_state, trained_state) if use_averaged_weights else (trained_state,
                                                                                                averaged_state)
    loaded_state = {name: tensor.cpu() for name, tensor in inference_model.model.state_dict().items()}
    assert set(loaded_state) == set(expected_state)
    assert [name for name, tensor in expected_state.items() if not torch.equal(input=loaded_state[name],
                                                                               other=tensor)] == []
    assert any(not torch.equal(input=loaded_state[name], other=tensor) for name, tensor in other_state.items())
    assert load_decoding_settings(experiment_folder=run_folder, iteration=TEST_ITERATION,
                                  inference_model=inference_model, use_averaged_weights=use_averaged_weights) is None


@requires_cuda
def test_averaged_weights_of_a_checkpoint_without_average_are_refused(tmp_path: Path) -> None:
    """
    Verifies that the averaged weights asked for a checkpoint saved without a moving average stop the loading with the
    reason, instead of silently loading the trained weights.

    Args:
        tmp_path (Path): The pytest temporary folder holding the run.
    """
    run_folder = tmp_path / "CLS_TEST"
    write_averaged_classifier_run(run_folder=run_folder, keep_average=False)
    with pytest.raises(expected_exception=ValueError, match="has no moving average of the weights"):
        load_local_inference_model(experiment_folder=run_folder, iteration=TEST_ITERATION, use_averaged_weights=True)


@pytest.mark.parametrize(argnames="use_averaged_weights", argvalues=[False, True])
def test_frame_selection_decoding_reads_the_evaluation_of_the_loaded_weights(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch,
                                                                            use_averaged_weights: bool) -> None:
    """
    Verifies that the decoding settings of a frame selection run are built for the checkpoint and weights of the loaded
    model, so that its thresholds come from the evaluation of the averaged weights when those are loaded (the reading
    of the 'EMA' subfolder itself is tested in test_frame_selection_deployment.py). The run configuration is replaced
    by a frame selection one and build_decoding_settings by a stand-in answering its arguments.

    Args:
        tmp_path (Path): The pytest temporary folder holding the run.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture replacing the configuration loader and the builder.
        use_averaged_weights (bool): Whether the loaded model holds the moving average of the weights.
    """
    run_folder = tmp_path / "FRS_TEST"
    write_averaged_classifier_run(run_folder=run_folder, keep_average=True)
    monkeypatch.setattr(target=deployment_utilities, name="load_experiment_configuration",
                        value=lambda configuration_path: ({"task": "frame_selection"}, {"Data": {}}))
    monkeypatch.setattr(target=deployment_utilities, name="build_decoding_settings",
                        value=lambda **arguments: arguments)

    # Stand-in inference model of a frame selector, its unselected class the first one
    inference_model = SimpleNamespace(model=SimpleNamespace(get_unselected_class_index=lambda: 0))
    decoding_arguments = load_decoding_settings(experiment_folder=run_folder, iteration=TEST_ITERATION,
                                                inference_model=inference_model,
                                                use_averaged_weights=use_averaged_weights)
    assert decoding_arguments["use_averaged_weights"] is use_averaged_weights
    assert decoding_arguments["checkpoint_path"] == get_checkpoint_file(weights_directory=run_folder / "Weights",
                                                                        iteration=TEST_ITERATION)
    assert decoding_arguments["experiment_folder"] == run_folder
