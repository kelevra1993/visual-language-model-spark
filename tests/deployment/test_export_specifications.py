"""
Tests of the model exports of vision_training/deployment/export_model.py and export_specifications.py: the TorchScript
and ONNX exports of the recurrent comparison model and of the comparison model with sequence normalization match the
eager model, a second recurrent export keeps its dynamic frames, the ONNX outputs of the bidirectional sequence labeller
and frame selector keep their dynamic frames, the comparisons of the segmenter and keypoint detector outputs report
their differences, the ONNX export of the keypoint detector computes every output with a node of a single output and
never casts its top-k indices to floats (the graph TensorRT serves in FP32 and FP16), the inference models match the
training path on full sequences, the logit temperature of the classifier softens its probabilities in the eager model
and both exports, the exports of the detector keep its DIoU-NMS, its greedy NMS beyond the size at which batched_nms
changes its algorithm and its selection of the proposals level by level, its ONNX suppressions see the boxes of the
image only, the exports of the instance segmenter keep the finer inputs of its mask heads and the mask head shared by
its levels, the exports of both keep the region proposal and detection heads shared by the levels, the ONNX export
keeps none of the debugging metadata of the exporter but the metadata of the model, and the FP16 TorchScript export of every task holds its convolution, linear and attention weights in FP16 with everything else
in FP32, its FP32 inputs and outputs following the eager model, a model on the CPU being refused.
"""

import numpy as np
import onnx
import onnxruntime
import pytest
import torch

from pathlib import Path
from torch import nn
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tests import testing_utilities
from vision_training.deployment.export_formats import (HALF_PRECISION_MODULE_TYPES, RECURRENT_MODULE_TYPES,
                                                       FullPrecisionRecurrentLayer, convert_to_half_precision,
                                                       export_onnx, export_torchscript, find_fixed_dynamic_dimensions,
                                                       hide_known_export_warnings, list_graph_metadata_holders,
                                                       restore_dynamic_output_frames, strip_exporter_metadata)
from vision_training.deployment.export_model import scale_half_precision_tolerances
from vision_training.deployment.export_specifications import (FRAME_OUTPUT_TASKS, TASK_INPUT_NAMES,
                                                              build_inference_model, compare_keypoints,
                                                              compare_segmentations,
                                                              convert_outputs_to_numpy, create_random_inputs,
                                                              get_export_specification, match_detections)
from vision_training.deployment.input_contract import write_onnx_input_contract
from vision_training.models.model_registry import TASK_MODEL_CLASSES
from vision_training.models.components.attention_block import AttentionBlock
from vision_training.models.task_model import TaskModel
from tests.models.instance_segmentation.test_instance_segmenter import MIXED_MASK_HEAD_SETTINGS
from tests.testing_utilities import build_test_model as build_test_detector, build_whole_input_windows
from tests.fixtures.configuration_fixtures import (get_classification_model_configuration,
                                                   get_detection_model_configuration,
                                                   get_keypoint_model_configuration,
                                                   get_segmentation_model_configuration,
                                                   get_self_supervised_model_configuration,
                                                   get_sequence_comparison_model_configuration,
                                                   get_sequence_model_configuration)

# Largest batch size of the test exports, above the batch sizes of the traced and checked batches
TEST_MAXIMUM_BATCH_SIZE = 4

# Test models of the FP16 TorchScript export, one per task: temporal module, fusion and pooling of build_test_model,
# None for the detectors of tests/testing_utilities.py
HALF_PRECISION_CASES = [("classification", None, None, "flatten"), ("semantic_segmentation", None, None, "average"),
                        ("sequence_classification", "lstm", None, "average"),
                        ("frame_selection", "gru", None, "average"),
                        ("sequence_labelling", "transformer", None, "average"),
                        ("sequence_comparison", "gru", "cross_attention", "average"),
                        ("self_supervised", None, None, "average"), ("keypoint_detection", None, None, "average"),
                        ("object_detection", None, None, None), ("instance_segmentation", None, None, None)]
# Tasks whose FP16 export moves a few candidates of the test model against FP32, below the share of the check
HALF_PRECISION_TIED_CANDIDATE_TASKS = ["keypoint_detection"]
# Detection tasks whose untrained test detectors fill their last detection slots with boxes of tied scores, which
# the FP16 roundings choose among (compare_detections_above_tied_cut)
HALF_PRECISION_TIED_CUT_TASKS = ["object_detection", "instance_segmentation"]


def build_test_model(task: str, temporal_type: Optional[str], fusion_type: Optional[str], global_pooling: str,
                     pre_activation: bool = False, attention: bool = False) -> TaskModel:
    """
    Builds a small untrained model of a task on the CPU, in evaluation mode, with seeded weights: bidirectional
    recurrent modules, a causal transformer for the sequence labeller, the selection settings of the frame selector,
    and a keypoint head with its higher resolution branch giving heatmaps and tags of a trained scale, its backbone
    with an attention block as its last block when asked.

    Args:
        task (str): "classification", "semantic_segmentation", "sequence_classification", "sequence_labelling",
            "sequence_comparison", "frame_selection", "self_supervised" or "keypoint_detection".
        temporal_type (Optional[str]): The temporal module of the sequence models, None for the classifier, the
            segmenter, the self-supervised model and the keypoint detector.
        fusion_type (Optional[str]): The fusion of the members of the comparison model, None for the other tasks.
        global_pooling (str): The reduction of the final feature map, "average" or "max", or "flatten" for the
            classifier only.
        pre_activation (bool): Whether the residual shortcuts of the backbone of the classifier use the pre-activation
            placement (residual_nets_v2).
        attention (bool): Whether block 4, the last block of the backbone of the fixtures (32 channels, an 8x8 map at 64
            pixels), is an attention block, for every task but the keypoint detection, whose backbone has 3 blocks.

    Returns:
        TaskModel: The model of the task.
    """
    # Seed the weights and take the test configuration of the task, the classifier with the pooling and shortcuts asked
    torch.manual_seed(seed=0)
    if task == "semantic_segmentation":
        configuration, device, dtype = get_segmentation_model_configuration(upsampling="transposed")
    elif task == "self_supervised":
        configuration, device, dtype = get_self_supervised_model_configuration(method="simclr",
                                                                               global_pooling=global_pooling)
    elif task == "keypoint_detection":
        configuration, device, dtype = get_keypoint_model_configuration(higher_resolution=True, hidden_width=16)
    elif temporal_type is None:
        configuration, device, dtype = get_classification_model_configuration(output_mode="multi_class")
        configuration["ClassificationHead"]["global_pooling"] = global_pooling
        configuration["Backbone"]["modules"]["residual_nets_v2"] = pre_activation
    else:
        # The sequence models: bidirectional recurrent modules, a causal transformer for the labeller, and the
        # selection settings read by the frame selector
        if task == "sequence_comparison":
            configuration, device, dtype = get_sequence_comparison_model_configuration(temporal_type=temporal_type,
                                                                                       fusion_type=fusion_type)
        else:
            configuration, device, dtype = get_sequence_model_configuration(temporal_type=temporal_type)
        configuration["TemporalModel"]["bidirectional"] = temporal_type in ["gru", "lstm"]
        configuration["TemporalModel"]["causal"] = task == "sequence_labelling" and temporal_type == "transformer"
        configuration["Selection"] = {"unselected_category": "unselected", "decoding": "hungarian",
                                      "frames_per_class": 1, "selection_loss_weight": 1.0}
    if attention:
        configuration["Backbone"]["modules"]["attention_starting_block"] = 4
    # Build the model of the task in evaluation mode, so that the exports trace its inference behaviour
    model = TASK_MODEL_CLASSES[task](configuration=configuration, device=device, dtype=dtype).eval()

    # The keypoint head starts with heatmaps of about 1e-5, below every tolerance, so both of its final convolutions,
    # behind the 3x3 hidden convolutions, are drawn at a trained scale
    if task == "keypoint_detection":
        nn.init.normal_(tensor=model.keypoint_head["prediction_convolution"][-1].weight, mean=0.0, std=25.0)
        nn.init.normal_(tensor=model.keypoint_head["higher_resolution_branch"].heatmap_head[-1].weight, mean=0.0,
                        std=25.0)
    return model


@pytest.mark.parametrize(argnames=("task", "temporal_type", "fusion_type", "global_pooling", "pre_activation",
                                   "attention"),
                         argvalues=[("sequence_comparison", "gru", "cross_attention", "average", False, False),
                                    ("classification", None, None, "flatten", False, True),
                                    ("semantic_segmentation", None, None, "average", False, True),
                                    ("sequence_labelling", "transformer", None, "average", False, True),
                                    ("frame_selection", "gru", None, "average", False, True),
                                    ("self_supervised", None, None, "average", False, True)])
def test_exports_match_the_eager_model(tmp_path: Path, task: str, temporal_type: Optional[str],
                                       fusion_type: Optional[str], global_pooling: str, pre_activation: bool,
                                       attention: bool) -> None:
    """
    Verifies the TorchScript and ONNX exports of the inference model of the recurrent comparison model with cross
    attention, and of the models of the other tasks with an attention block in their backbone: both keep the input
    names of the specification and reproduce the eager outputs on a batch of another size than the traced one and with
    other numbers of frames, so that Triton can batch requests and receive sequences of any length. The before and
    after members of the comparison model are checked with different numbers of frames.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task (str): The task of the exported model.
        temporal_type (Optional[str]): The temporal module of the sequence models, None for the classifier and the
            segmenter.
        fusion_type (Optional[str]): The fusion of the members of the comparison model, None for the other tasks.
        global_pooling (str): The reduction of the final feature map of the model.
        pre_activation (bool): Whether the classifier uses pre-activation residual shortcuts.
        attention (bool): Whether the last block of the backbone is an attention block.
    """
    hide_known_export_warnings()
    inference_model = build_inference_model(task=task, model=build_test_model(task=task, temporal_type=temporal_type,
                                                                              fusion_type=fusion_type,
                                                                              global_pooling=global_pooling,
                                                                              pre_activation=pre_activation,
                                                                              attention=attention))
    assert any(isinstance(module, AttentionBlock) for module in inference_model.modules()) == attention
    specification = get_export_specification(task=task, inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))

    # The inputs follow the forward arguments, the members of the comparison holding 3 and 2 of the 4 traced frames
    assert list(check_inputs) == TASK_INPUT_NAMES[task]
    if task == "sequence_comparison":
        assert [input_batch.shape[1] for input_batch in example_inputs.values()] == [4, 4]
        assert [input_batch.shape[1] for input_batch in check_inputs.values()] == [3, 2]

    # One vector of class probabilities per sample, or per frame for the sequence labeller and the frame selector, a
    # class map and the class probabilities of every pixel for the segmenter, the representation of every image, or
    # the 5 candidates of the 7 heatmap channels of every image for the keypoint detector
    check_shape = specification["inputs"][0]["check_shape"]
    if task == "semantic_segmentation":
        assert [output.shape for output in reference_outputs] == [(3, 64, 64), (3, 3, 64, 64)]
    elif task == "self_supervised":
        assert reference_outputs[0].shape == (3, 32)
    elif task == "keypoint_detection":
        assert check_shape == [3, 3, 64, 64]
        assert [output.shape for output in reference_outputs] == [(3, 7, 5, 2), (3, 7, 5), (3, 7, 5)]
    else:
        expected_shape = (check_shape[0], check_shape[1], 3) if task in FRAME_OUTPUT_TASKS else (3, 3)
        assert reference_outputs[0].shape == expected_shape

    # TorchScript export, traced on the example batch, keeping the input names as the names of its arguments, and run
    # on the check batch with the inputs passed by name
    export_torchscript(inference_model=inference_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    torchscript_model = torch.jit.load(str(tmp_path / "model.pt"))
    assert [argument.name for argument in torchscript_model.forward.schema.arguments[1:]] == TASK_INPUT_NAMES[task]
    with torch.no_grad():
        torchscript_outputs = convert_outputs_to_numpy(outputs=torchscript_model(**check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=torchscript_outputs,
                                            **specification["comparison_tolerances"]) == []

    # ONNX export with dynamic batch (and frames), run by ONNX Runtime on the check batch with the inputs passed by name
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [session_input.name for session_input in session.get_inputs()] == TASK_INPUT_NAMES[task]
    onnx_outputs = session.run(None, {input_name: input_batch.numpy()
                                      for input_name, input_batch in check_inputs.items()})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []


def test_classifier_exports_divide_the_logits_by_the_logit_temperature(tmp_path: Path) -> None:
    """
    Verifies the logit temperature of the inference classifier: it divides the class logits before the softmax,
    softening the probabilities without changing the predicted class, the TorchScript and ONNX exports reproduce the
    softened probabilities and hold the temperature (a buffer of the traced module, a named constant of the ONNX
    graph), and a temperature that is not a finite number above 0 (0, infinite, NaN) is refused.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    hide_known_export_warnings()
    model = build_test_model(task="classification", temporal_type=None, fusion_type=None, global_pooling="average")
    inference_model = build_inference_model(task="classification", model=model)
    specification = get_export_specification(task="classification", inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))

    # Probabilities at the temperature 1 (those of the classifier) and at the temperature 3
    with torch.no_grad():
        class_logits = model(input_tensor=check_inputs["images"])["class_logits"]
        model_probabilities = inference_model(**check_inputs)
        inference_model.set_logit_temperature(logit_temperature=3.0)
        softened_probabilities = inference_model(**check_inputs)
    assert torch.allclose(input=model_probabilities, other=torch.softmax(input=class_logits, dim=-1), atol=1e-7)
    assert torch.allclose(input=softened_probabilities, other=torch.softmax(input=class_logits / 3.0, dim=-1),
                          atol=1e-7)
    assert torch.equal(input=softened_probabilities.argmax(dim=1), other=model_probabilities.argmax(dim=1))
    assert (softened_probabilities.max(dim=1).values < model_probabilities.max(dim=1).values).all()

    # Both exports traced at the temperature 3 reproduce the softened probabilities on another batch size
    reference_outputs = convert_outputs_to_numpy(outputs=softened_probabilities)
    export_torchscript(inference_model=inference_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    torchscript_model = torch.jit.load(str(tmp_path / "model.pt"))
    assert float(torchscript_model.logit_temperature) == 3.0
    with torch.no_grad():
        torchscript_outputs = convert_outputs_to_numpy(outputs=torchscript_model(**check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=torchscript_outputs,
                                            **specification["comparison_tolerances"]) == []
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    onnx_temperatures = [float(onnx.numpy_helper.to_array(tensor=initializer))
                         for initializer in onnx.load(str(tmp_path / "model.onnx")).graph.initializer
                         if "logit_temperature" in initializer.name]
    assert onnx_temperatures == [3.0]
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {name: batch.numpy() for name, batch in check_inputs.items()})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []

    # A temperature that is not a finite number above 0 is refused (an infinite one would flatten every probability),
    # the temperature of the model being kept
    for refused_temperature in [0.0, float("inf"), float("nan")]:
        with pytest.raises(expected_exception=ValueError, match="must be a finite number above 0"):
            inference_model.set_logit_temperature(logit_temperature=refused_temperature)
    assert float(inference_model.logit_temperature) == 3.0


def test_detector_exports_keep_the_distance_nms(tmp_path: Path) -> None:
    """
    Verifies the TorchScript and ONNX exports of the inference detector whose final NMS is DIoU-NMS
    ('Detector.nms_criterion' "distance_iou" with the exponent 0.6, suppress_every_pair_by_distance):
    both reproduce the detections of the eager inference detector on a batch of another size than the traced one, and
    these detections differ from those of the greedy NMS on the same weights, so that the exported graphs run DIoU-NMS.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    hide_known_export_warnings()
    inference_models = {nms_criterion: build_inference_model(task="object_detection", model=build_test_detector(
        dtype=torch.float32, nms_criterion=nms_criterion, nms_distance_exponent=0.6))
        for nms_criterion in ["iou", "distance_iou"]}
    inference_model = inference_models["distance_iou"]
    specification = get_export_specification(task="object_detection", inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))

    # Detections of DIoU-NMS, different from those of the greedy NMS of the same detector
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))
        greedy_outputs = convert_outputs_to_numpy(outputs=inference_models["iou"](**check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=greedy_outputs,
                                            **specification["comparison_tolerances"]) != []

    # TorchScript export, traced on the example batch and run on the check batch
    export_torchscript(inference_model=inference_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    with torch.no_grad():
        torchscript_outputs = convert_outputs_to_numpy(outputs=torch.jit.load(str(tmp_path / "model.pt"))(
            **check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=torchscript_outputs,
                                            **specification["comparison_tolerances"]) == []

    # Dynamo ONNX export with a dynamic batch, run by ONNX Runtime on the check batch
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {name: batch.numpy() for name, batch in check_inputs.items()})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []


def test_instance_segmenter_exports_keep_the_fine_inputs_of_the_mask_heads(tmp_path: Path) -> None:
    """
    Verifies the TorchScript and ONNX exports of the inference instance segmenter whose mask heads read every finer
    input (the image branch on the crop of the input image, backbone skips at the pool size and at the mask
    resolution, fusion convolutions, and the doubled features of the pool of 5 resized to the fine features): both
    reproduce the detections and masks of the eager inference segmenter on a batch of another size than the traced
    one, and these masks differ from those of the same weights without fine inputs, so that the exported graphs run
    them.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    hide_known_export_warnings()
    fine_input_settings = {"MaskHead": {**MIXED_MASK_HEAD_SETTINGS["MaskHead"], "skip_blocks_at_pool_size": [4],
                                        "image_branch_convolutions": [2, 8], "skip_blocks_at_mask_resolution": [0, 2],
                                        "fusion_convolutions": [1, 16]},
                           "level_mask_heads": MIXED_MASK_HEAD_SETTINGS["level_mask_heads"]}
    inference_model = build_inference_model(task="instance_segmentation", model=build_test_detector(
        dtype=torch.float32, instance_segmentation=True, mask_head_settings=fine_input_settings))
    specification = get_export_specification(task="instance_segmentation", inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))

    # Masks of the fine inputs, different from those of the same detector without them
    plain_model = build_inference_model(task="instance_segmentation", model=build_test_detector(
        dtype=torch.float32, instance_segmentation=True, mask_head_settings=MIXED_MASK_HEAD_SETTINGS))
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))
        plain_outputs = convert_outputs_to_numpy(outputs=plain_model(**check_inputs))
    assert not np.allclose(reference_outputs[4], plain_outputs[4], atol=1e-2)

    # TorchScript export, traced on the example batch and run on the check batch
    export_torchscript(inference_model=inference_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    with torch.no_grad():
        torchscript_outputs = convert_outputs_to_numpy(outputs=torch.jit.load(str(tmp_path / "model.pt"))(
            **check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=torchscript_outputs,
                                            **specification["comparison_tolerances"]) == []

    # Dynamo ONNX export with a dynamic batch, run by ONNX Runtime on the check batch
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {name: batch.numpy() for name, batch in check_inputs.items()})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []


def test_instance_segmenter_exports_keep_the_mask_head_shared_by_the_levels(tmp_path: Path) -> None:
    """
    Verifies the TorchScript and ONNX exports of the inference instance segmenter whose single mask head is shared by
    the levels ('MaskHead.shared'), which pools every detection from every level, keeps the pooled features of its own
    level and runs the head once, with the image branch and fusion convolutions of design A: both exports reproduce
    the detections and masks of the eager inference segmenter on a batch of another size than the traced one.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    hide_known_export_warnings()
    shared_settings = {"MaskHead": {**MIXED_MASK_HEAD_SETTINGS["MaskHead"], "shared": True,
                                    "image_branch_convolutions": [2, 8], "fusion_convolutions": [1, 16]},
                       "level_mask_heads": {level_key: {"roi_align_pool_size": 5, "convolutions": [2, 32]}
                                            for level_key in MIXED_MASK_HEAD_SETTINGS["level_mask_heads"]}}
    inference_model = build_inference_model(task="instance_segmentation", model=build_test_detector(
        dtype=torch.float32, instance_segmentation=True, mask_head_settings=shared_settings))
    assert inference_model.shared_mask_head and list(inference_model.mask_heads_dictionary) == ["shared"]
    specification = get_export_specification(task="instance_segmentation", inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))
    assert int(reference_outputs[3].sum()) > 0 and float(reference_outputs[4].max()) > 0.0

    # TorchScript export, traced on the example batch and run on the check batch
    export_torchscript(inference_model=inference_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    with torch.no_grad():
        torchscript_outputs = convert_outputs_to_numpy(outputs=torch.jit.load(str(tmp_path / "model.pt"))(
            **check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=torchscript_outputs,
                                            **specification["comparison_tolerances"]) == []

    # Dynamo ONNX export with a dynamic batch, run by ONNX Runtime on the check batch
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {name: batch.numpy() for name, batch in check_inputs.items()})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []


@pytest.mark.parametrize(argnames="task", argvalues=["object_detection", "instance_segmentation"])
def test_exports_keep_the_region_proposal_and_detection_heads_shared_by_the_levels(tmp_path: Path, task: str) -> None:
    """
    Verifies the TorchScript and ONNX exports of the inference detector, and of the inference instance segmenter whose
    mask head is shared too, whose region proposal head ('RegionProposal.shared') is applied to the map of every level
    with the anchors of that level and whose detection head ('Detector.shared') pools every proposal from every level,
    keeps the pooled features of its own level and runs once: both exports reproduce the detections (and masks) of the
    eager inference model on a batch of another size than the traced one.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task (str): "object_detection" or "instance_segmentation".
    """
    hide_known_export_warnings()
    instance_segmentation = task == "instance_segmentation"
    mask_head_settings = {"MaskHead": {**MIXED_MASK_HEAD_SETTINGS["MaskHead"], "shared": True},
                          "level_mask_heads": {level_key: {"roi_align_pool_size": 7, "convolutions": [2, 32]}
                                               for level_key in MIXED_MASK_HEAD_SETTINGS["level_mask_heads"]}}
    inference_model = build_inference_model(task=task, model=build_test_detector(
        dtype=torch.float32, instance_segmentation=instance_segmentation, neck_type="path_aggregation",
        proposal_selection="per_level", shared_region_proposal=True, shared_detector=True,
        mask_head_settings=mask_head_settings if instance_segmentation else None))
    assert inference_model.shared_region_proposal and inference_model.shared_detector
    assert list(inference_model.region_proposer_dictionary) == list(inference_model.detector_heads_dictionary) == \
        ["shared"]
    specification = get_export_specification(task=task, inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))
    assert int(reference_outputs[3].sum()) > 0

    # TorchScript export, traced on the example batch and run on the check batch
    export_torchscript(inference_model=inference_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    with torch.no_grad():
        torchscript_outputs = convert_outputs_to_numpy(outputs=torch.jit.load(str(tmp_path / "model.pt"))(
            **check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=torchscript_outputs,
                                            **specification["comparison_tolerances"]) == []

    # Dynamo ONNX export with a dynamic batch, run by ONNX Runtime on the check batch
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {input_name: check_inputs[input_name].numpy() for input_name in check_inputs})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []


@pytest.mark.parametrize(argnames="task", argvalues=["object_detection", "instance_segmentation"])
def test_detector_exports_with_attention_blocks_match_the_eager_model(tmp_path: Path, task: str) -> None:
    """
    Verifies the TorchScript and ONNX exports of the inference detector and instance segmenter whose backbone has
    attention blocks from block 5, the first detection level (a 32x32 map of 1024 tokens at 512 pixels), the heads and
    the mask heads reading their outputs: both exports reproduce the detections (and masks) of the eager inference
    model on a batch of another size than the traced one, the attention of every token to every token included.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task (str): "object_detection" or "instance_segmentation".
    """
    hide_known_export_warnings()
    inference_model = build_inference_model(task=task, model=build_test_detector(
        dtype=torch.float32, instance_segmentation=task == "instance_segmentation", attention_starting_block=5))
    assert sum(isinstance(module, AttentionBlock) for module in inference_model.modules()) == 5
    specification = get_export_specification(task=task, inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))
    assert int(reference_outputs[3].sum()) > 0

    # TorchScript export, traced on the example batch and run on the check batch
    export_torchscript(inference_model=inference_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    with torch.no_grad():
        torchscript_outputs = convert_outputs_to_numpy(outputs=torch.jit.load(str(tmp_path / "model.pt"))(
            **check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=torchscript_outputs,
                                            **specification["comparison_tolerances"]) == []

    # Dynamo ONNX export with a dynamic batch, run by ONNX Runtime on the check batch
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {input_name: check_inputs[input_name].numpy() for input_name in check_inputs})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []


def test_detector_exports_keep_the_greedy_nms_of_many_boxes(tmp_path: Path) -> None:
    """
    Verifies the TorchScript and ONNX exports of the inference detector whose greedy final NMS gets more than the 4000
    coordinates per image from which batched_nms of torchvision loops over the groups on the CPU (250 proposals kept
    of 300, 5 classes, 5000 coordinates per image): the dynamo ONNX export of the dynamic batch goes through, the
    groups being suppressed in a single call (suppress_stacked_groups: moved apart in TorchScript, one
    NonMaxSuppression batch per group in ONNX), and both exports reproduce the detections of the eager inference
    detector on a batch of another size than the traced one. Before, the export stopped on the loop over the
    classes, as the export of a detector of 35 classes on the GPU did from 3 images on.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    hide_known_export_warnings()
    model = build_test_detector(dtype=torch.float32)
    model.region_proposal_filter.inference_pre_nms_proposals = 300
    model.region_proposal_filter.inference_post_nms_proposals = 250
    inference_model = build_inference_model(task="object_detection", model=model)
    specification = get_export_specification(task="object_detection", inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))

    # TorchScript export, traced on the example batch and run on the check batch
    export_torchscript(inference_model=inference_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    with torch.no_grad():
        torchscript_outputs = convert_outputs_to_numpy(outputs=torch.jit.load(str(tmp_path / "model.pt"))(
            **check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=torchscript_outputs,
                                            **specification["comparison_tolerances"]) == []

    # Dynamo ONNX export with a dynamic batch, run by ONNX Runtime on the check batch
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {name: batch.numpy() for name, batch in check_inputs.items()})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []


def test_detector_exports_keep_the_proposal_selection_per_level(tmp_path: Path) -> None:
    """
    Verifies the TorchScript and ONNX exports of the inference detector selecting its proposals level by level
    ('RegionProposal.proposal_selection' "per_level"): both reproduce the detections of the eager inference detector on
    a batch of another size than the traced one, and these detections differ from those of the selection over all the
    levels on the same weights, so that the exported graphs run the loop over the levels. The inference keeps 20
    proposals before the suppression, of all the anchors or of every level, so that the selection over all the levels
    gives fewer than the 50 proposals kept after it.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    hide_known_export_warnings()
    inference_models = {}
    for proposal_selection in ["joint", "per_level"]:
        model = build_test_detector(dtype=torch.float32, proposal_selection=proposal_selection)
        model.region_proposal_filter.inference_pre_nms_proposals = 20
        inference_models[proposal_selection] = build_inference_model(task="object_detection", model=model)
    inference_model = inference_models["per_level"]
    specification = get_export_specification(task="object_detection", inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))

    # Detections of the selection level by level, different from those of the selection over all the levels
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))
        joint_outputs = convert_outputs_to_numpy(outputs=inference_models["joint"](**check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=joint_outputs,
                                            **specification["comparison_tolerances"]) != []

    # TorchScript export, traced on the example batch and run on the check batch
    export_torchscript(inference_model=inference_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    with torch.no_grad():
        torchscript_outputs = convert_outputs_to_numpy(outputs=torch.jit.load(str(tmp_path / "model.pt"))(
            **check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=torchscript_outputs,
                                            **specification["comparison_tolerances"]) == []

    # Dynamo ONNX export with a dynamic batch, run by ONNX Runtime on the check batch
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {name: batch.numpy() for name, batch in check_inputs.items()})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []


def test_detector_onnx_suppression_keeps_the_boxes_in_the_image(tmp_path: Path) -> None:
    """
    Verifies that the ONNX export of the greedy detector gives its NonMaxSuppression nodes (the proposals and the
    detections) the boxes of the image only, one ONNX batch per group, without the offsets of the groups moved apart,
    which a TensorRT FP16 engine overflowed beyond 65,504 from the second image of a batch of the detection benchmark
    detector (35 classes at 1024 pixels), and still reproduces the detections of the eager inference detector.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    hide_known_export_warnings()
    inference_model = build_inference_model(task="object_detection", model=build_test_detector(dtype=torch.float32))
    specification = get_export_specification(task="object_detection", inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_images = torch.rand(size=(TEST_MAXIMUM_BATCH_SIZE,) + tuple(example_inputs["images"].shape[1:]),
                              generator=torch.Generator().manual_seed(2)) * 255.0
    check_inputs = {"images": check_images, "image_windows": build_whole_input_windows(images=check_images)}
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)

    # Boxes reaching every suppression added to the outputs of the graph
    model_proto = onnx.load(f=str(tmp_path / "model.onnx"))
    suppression_boxes = [node.input[0] for node in model_proto.graph.node if node.op_type == "NonMaxSuppression"]
    assert len(suppression_boxes) == 2
    for boxes_name in suppression_boxes:
        model_proto.graph.output.append(onnx.helper.make_tensor_value_info(name=boxes_name,
                                                                          elem_type=onnx.TensorProto.FLOAT, shape=None))
    onnx.save(proto=model_proto, f=str(tmp_path / "model_with_suppression_boxes.onnx"))

    # Every box of the batch of the largest size stays within the image, in as many batches as groups, and the
    # detections are those of the eager detector
    session = onnxruntime.InferenceSession(str(tmp_path / "model_with_suppression_boxes.onnx"),
                                           providers=["CPUExecutionProvider"])
    outputs = session.run(None, {name: batch.numpy() for name, batch in check_inputs.items()})
    image_size = inference_model.input_image_size
    proposal_boxes, detection_boxes = outputs[-2:]
    assert proposal_boxes.shape[0] == TEST_MAXIMUM_BATCH_SIZE
    assert (detection_boxes.shape[0] % TEST_MAXIMUM_BATCH_SIZE == 0
            and detection_boxes.shape[0] > TEST_MAXIMUM_BATCH_SIZE)
    for boxes in [proposal_boxes, detection_boxes]:
        assert boxes.min() >= 0.0 and boxes.max() <= image_size
    assert specification["compare_outputs"](reference=reference_outputs, candidate=outputs[:len(reference_outputs)],
                                            **specification["comparison_tolerances"]) == []


def test_onnx_export_keeps_no_exporter_metadata(tmp_path: Path) -> None:
    """
    Verifies that the ONNX export of a classifier keeps none of the debugging metadata of the dynamo exporter: no
    metadata on the graph, its nodes, values and weights, and no absolute path of the repository in the graph file
    (the stack traces of the nodes held them), while the input contract written into the metadata of the model after
    the export stays, and the exported model still reproduces the eager probabilities.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    hide_known_export_warnings()
    inference_model = build_inference_model(task="classification", model=build_test_model(
        task="classification", temporal_type=None, fusion_type=None, global_pooling="average"))
    specification = get_export_specification(task="classification", inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    model_path = tmp_path / "model.onnx"
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=model_path,
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    write_onnx_input_contract(model_path=model_path, input_contract={"input_layout": "NCHW"})

    # No metadata left on any element of the graph, nor the path of the repository in the file
    model_proto = onnx.load(f=str(model_path), load_external_data=False)
    assert sum(len(holder.metadata_props) for holder in list_graph_metadata_holders(graph=model_proto.graph)) == 0
    repository_path = Path(__file__).resolve().parents[2]
    assert str(repository_path).encode() not in model_path.read_bytes()
    assert {entry.key: entry.value for entry in model_proto.metadata_props} == {"input_layout": "NCHW"}

    # The stripped file still runs and gives the eager probabilities
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**example_inputs))
    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {"images": example_inputs["images"].numpy()})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []


def test_exporter_metadata_stripping_keeps_the_model_metadata() -> None:
    """
    Verifies that strip_exporter_metadata empties the metadata of the nodes, values, weights and graph, those of the
    graph nested in the branch of a node included, counts the removed entries, and keeps the metadata of the model,
    where the input contract is stored.
    """
    # A graph with metadata on a node, a value, a weight and the graph, a nested branch graph, and model metadata
    nested_node = onnx.helper.make_node(op_type="Identity", inputs=["x"], outputs=["y"])
    nested_node.metadata_props.add(key="pkg.torch.onnx.stack_trace", value="File \"/home/user/model.py\"")
    nested_graph = onnx.helper.make_graph(nodes=[nested_node], name="branch", inputs=[], outputs=[
        onnx.helper.make_tensor_value_info(name="y", elem_type=onnx.TensorProto.FLOAT, shape=[1])])
    node = onnx.helper.make_node(op_type="If", inputs=["condition"], outputs=["z"], then_branch=nested_graph,
                                 else_branch=nested_graph)
    node.metadata_props.add(key="namespace", value="model/backbone")
    weight = onnx.helper.make_tensor(name="x", data_type=onnx.TensorProto.FLOAT, dims=[1], vals=[1.0])
    weight.metadata_props.add(key="pkg.torch.onnx.original_node_name", value="p_weight")
    graph = onnx.helper.make_graph(nodes=[node], name="main", initializer=[weight], inputs=[
        onnx.helper.make_tensor_value_info(name="condition", elem_type=onnx.TensorProto.BOOL, shape=[])], outputs=[
        onnx.helper.make_tensor_value_info(name="z", elem_type=onnx.TensorProto.FLOAT, shape=[1])])
    graph.input[0].metadata_props.add(key="pkg.torch.export.graph_signature.InputSpec.kind", value="USER_INPUT")
    graph.metadata_props.add(key="pkg.torch.export.ExportedProgram.graph_signature", value="# inputs")
    model_proto = onnx.helper.make_model(graph=graph)
    model_proto.metadata_props.add(key="input_layout", value="NCHW")

    # Six entries removed, one in each of the two copies of the branch graph, and the model metadata kept
    assert strip_exporter_metadata(model_proto=model_proto) == 6
    assert sum(len(holder.metadata_props) for holder in list_graph_metadata_holders(graph=model_proto.graph)) == 0
    assert [(entry.key, entry.value) for entry in model_proto.metadata_props] == [("input_layout", "NCHW")]


def test_segmentation_comparison_reports_the_differences() -> None:
    """
    Verifies that the comparison of the segmenter outputs accepts a few pixels of tied classes taking the other class,
    and reports class maps disagreeing on more pixels and class probabilities beyond the tolerance.
    """
    class_maps = np.zeros(shape=(1, 40, 50), dtype=np.int64)
    class_probabilities = np.full(shape=(1, 2, 40, 50), fill_value=0.5, dtype=np.float32)

    # One pixel of 2000 taking the other class is accepted, one in ten is reported
    almost_equal_maps = class_maps.copy()
    almost_equal_maps[0, 0, 0] = 1
    assert compare_segmentations(reference=[class_maps, class_probabilities],
                                 candidate=[almost_equal_maps, class_probabilities], tolerance=1e-4,
                                 minimum_equal_share=0.999) == []
    different_maps = class_maps.copy()
    different_maps[0, :4] = 1
    different_probabilities = class_probabilities + 0.01
    assert compare_segmentations(reference=[class_maps, class_probabilities],
                                 candidate=[different_maps, different_probabilities], tolerance=1e-4,
                                 minimum_equal_share=0.999) == ["class probabilities differ by up to 1.00e-02",
                                                                "class maps agree on 90.000% of the pixels only"]


def test_keypoint_comparison_reports_the_differences() -> None:
    """
    Verifies that the comparison of the keypoint detector outputs accepts one candidate of 200 moved by a tied
    maximum with another tag, the zero-score candidates filling a channel at other cells with other tags and a tied
    cell becoming a maximum in the exported model only, which shifts the ranks of the following candidates, and
    reports more moved candidates, candidate tags and scores beyond their tolerances, and outputs of another shape.
    """
    positions = np.zeros(shape=(4, 10, 5, 2), dtype=np.float32)
    scores = np.full(shape=(4, 10, 5), fill_value=0.5, dtype=np.float32)
    tags = np.zeros(shape=(4, 10, 5), dtype=np.float32)
    tolerances = {"position_tolerance": 1e-2, "score_tolerance": 1e-4, "tag_tolerance": 1e-3,
                  "minimum_equal_share": 0.95}

    # One candidate of 200 moved by a whole heatmap cell with another tag is accepted
    almost_equal_positions, almost_equal_tags = positions.copy(), tags.copy()
    almost_equal_positions[0, 0, 0], almost_equal_tags[0, 0, 0] = [4.0, 0.0], 1.0
    assert compare_keypoints(reference=[positions, scores, tags],
                             candidate=[almost_equal_positions, scores, almost_equal_tags], **tolerances) == []

    # The zero-score candidates after the first two of every channel, tied, may come at other cells with other tags
    filled_scores, filled_positions, filled_tags = scores.copy(), positions.copy(), tags.copy()
    filled_scores[:, :, 2:], filled_positions[:, :, 2:], filled_tags[:, :, 2:] = 0.0, 4.0, 1.0
    assert compare_keypoints(reference=[positions, filled_scores, tags],
                             candidate=[filled_positions, filled_scores, filled_tags], **tolerances) == []

    # A tied cell becoming a maximum in one channel of the exported model only shifts the ranks of the candidates
    # after it, the last one leaving the top-k, and is accepted although the scores at every rank differ
    ranked_positions = np.stack(arrays=[np.arange(5) * 4.0, np.zeros(shape=5)], axis=-1).astype(np.float32)
    ranked_positions = np.broadcast_to(array=ranked_positions, shape=positions.shape).copy()
    ranked_scores = np.broadcast_to(array=np.linspace(start=0.5, stop=0.1, num=5), shape=scores.shape).copy()
    inserted_positions, inserted_scores, inserted_tags = ranked_positions.copy(), ranked_scores.copy(), tags.copy()
    inserted_positions[0, 0, 2:], inserted_scores[0, 0, 2:] = ranked_positions[0, 0, 1:4], ranked_scores[0, 0, 1:4]
    inserted_positions[0, 0, 1], inserted_scores[0, 0, 1], inserted_tags[0, 0, 1] = [2.0, 0.0], 0.45, 1.0
    assert compare_keypoints(reference=[ranked_positions, ranked_scores, tags],
                             candidate=[inserted_positions, inserted_scores, inserted_tags], **tolerances) == []

    # One candidate in four moved and one in four with another tag are reported, with the shifted scores
    different_positions, different_tags = positions.copy(), tags.copy()
    different_positions[0], different_tags[1] = 4.0, 0.01
    assert compare_keypoints(reference=[positions, scores, tags],
                             candidate=[different_positions, scores + 0.01, different_tags], **tolerances) == [
        "candidate scores differ by up to 1.00e-02",
        "candidate positions and tags agree on 50.0% of the candidates only"]

    # Outputs of another shape are reported before any value is compared
    assert compare_keypoints(reference=[positions, scores, tags], candidate=[positions[:, :9], scores, tags],
                             **tolerances) == ["candidate position shapes differ: (4, 10, 5, 2) vs (4, 9, 5, 2)"]


def test_keypoint_onnx_export_gives_tensorrt_every_output(tmp_path: Path) -> None:
    """
    Verifies that the ONNX export of the keypoint detector is a graph that ONNX Runtime's TensorRT execution provider
    serves whole, in FP32 and FP16. Every graph output comes from a node of a single output: the provider of Triton
    25.01 and 26.01 (ONNX Runtime 1.20.1 and 1.23.2) leaves out of its engine a graph output that is one of several
    outputs of a node when the other outputs feed more nodes than the node has outputs, which the top-k values beside
    the indices read by the peak refinement were, so that Triton crashed (signal 11) reading the missing scores. No
    Cast turns the top-k indices into floats, as the floor division of torch.div did: they reach 65,535 on the 256 x
    256 heatmaps of a 512 pixel detector, above the largest value of an FP16 engine.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    hide_known_export_warnings()
    inference_model = build_inference_model(task="keypoint_detection", model=build_test_model(
        task="keypoint_detection", temporal_type=None, fusion_type=None, global_pooling="average"))
    specification = get_export_specification(task="keypoint_detection", inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    model_path = tmp_path / "model.onnx"
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=model_path,
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    model_proto = onnx.load(f=str(model_path), load_external_data=False)

    # Every graph output is the only output of the node computing it
    producers = {node_output: node for node in model_proto.graph.node for node_output in node.output}
    assert {graph_output.name: len(producers[graph_output.name].output) for graph_output in
            model_proto.graph.output} == {"candidate_positions": 1, "candidate_scores": 1, "candidate_tags": 1}

    # The top-k indices are only read by integer and gather operators, never cast to floats
    top_k_nodes = [node for node in model_proto.graph.node if node.op_type == "TopK"]
    assert len(top_k_nodes) == 1
    index_readers = [node.op_type for node in model_proto.graph.node if top_k_nodes[0].output[1] in node.input]
    assert index_readers and "Cast" not in index_readers


def test_second_recurrent_export_keeps_dynamic_frames(tmp_path: Path) -> None:
    """
    Verifies that exporting a recurrent sequence model twice to ONNX in the same process keeps the number of frames
    dynamic in both files: the second export must not reuse the decomposition of the GRU cached by the first one with
    its sizes, which would write a fixed number of frames.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    hide_known_export_warnings()
    inference_model = build_inference_model(task="sequence_classification", model=build_test_model(
        task="sequence_classification", temporal_type="gru", fusion_type=None, global_pooling="average"))
    specification = get_export_specification(task="sequence_classification", inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))

    # Both exports keep their dynamic dimensions and reproduce the eager model with one frame less than traced
    for export_index in range(2):
        model_path = tmp_path / f"model_{export_index}.onnx"
        export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=model_path,
                    specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
        assert find_fixed_dynamic_dimensions(model_proto=onnx.load(f=str(model_path)),
                                             specification=specification) == []
        session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        onnx_outputs = session.run(None, {name: batch.numpy() for name, batch in check_inputs.items()})
        assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                                **specification["comparison_tolerances"]) == []


@pytest.mark.parametrize(argnames=("task", "temporal_type"),
                         argvalues=[("sequence_labelling", "lstm"), ("sequence_labelling", "gru"),
                                    ("frame_selection", "gru")])
def test_frame_outputs_of_the_onnx_export_keep_dynamic_frames(tmp_path: Path, task: str, temporal_type: str) -> None:
    """
    Verifies that the ONNX export of the bidirectional sequence labeller and frame selector declares the frames of
    their output with the frame dimension of their input, where the dynamo export writes the traced frames after the
    recurrent layer (Triton then refusing the model against the dynamic frames of its config.pbtxt), and that the
    dimension check of the export reports an output frame axis left fixed.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task (str): The sequence task with one output row per frame.
        temporal_type (str): The bidirectional recurrent module of the model.
    """
    hide_known_export_warnings()
    inference_model = build_inference_model(task=task, model=build_test_model(
        task=task, temporal_type=temporal_type, fusion_type=None, global_pooling="average"))
    specification = get_export_specification(task=task, inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    model_path = tmp_path / "model.onnx"
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=model_path,
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)

    # The output takes the batch and frame dimensions of the input, and a second restore changes nothing
    model_proto = onnx.load(f=str(model_path))
    input_dimensions = model_proto.graph.input[0].type.tensor_type.shape.dim
    output_dimensions = model_proto.graph.output[0].type.tensor_type.shape.dim
    assert [dimension.dim_param or dimension.dim_value for dimension in output_dimensions] == [
        input_dimensions[0].dim_param, input_dimensions[1].dim_param, specification["outputs"][0]["dimensions"][1]]
    assert restore_dynamic_output_frames(model_proto=model_proto, specification=specification) == []

    # An output frame axis fixed again is reported by the check, then restored with the intermediate shapes dropped
    output_dimensions[1].dim_value = 4
    assert find_fixed_dynamic_dimensions(model_proto=model_proto, specification=specification) == [
        "axis 1 of the output 'class_probabilities' is fixed to 4"]
    assert restore_dynamic_output_frames(model_proto=model_proto, specification=specification) == [
        "class_probabilities axis 1: 4"]
    assert output_dimensions[1].dim_param == input_dimensions[1].dim_param
    assert len(model_proto.graph.value_info) == 0


@pytest.mark.parametrize(argnames=("task", "temporal_type"), argvalues=[("sequence_labelling", "transformer")])
def test_inference_path_matches_the_training_path_on_full_sequences(task: str, temporal_type: str) -> None:
    """
    Verifies that the path of the sequence models without sequence mask, run by the inference models, gives the
    predictions of the masked path used in training and evaluation when every frame of the sequences is real.

    Args:
        task (str): The sequence task of the model.
        temporal_type (str): The temporal module of the model.
    """
    model = build_test_model(task=task, temporal_type=temporal_type, fusion_type=None, global_pooling="average")
    frames = torch.rand(size=(2, 4, 3, 64, 64), generator=torch.Generator().manual_seed(3)) * 255.0
    with torch.no_grad():
        masked_probabilities = model(input_tensor=frames, sequence_mask=torch.ones(size=(2, 4), dtype=torch.bool))[
            "class_probabilities"]
        inference_probabilities = build_inference_model(task=task, model=model)(images=frames)
    assert torch.allclose(input=inference_probabilities, other=masked_probabilities, atol=1e-6)


@pytest.mark.parametrize(argnames=("temporal_type", "fusion_type"), argvalues=[("transformer", "cross_attention")])
def test_inference_comparator_matches_the_training_path_on_full_sequences(temporal_type: str, fusion_type: str) -> None:
    """
    Verifies that the inference comparator, which encodes and summarises every member on its own without sequence
    masks, gives the predictions of the masked path used in training and evaluation, which runs both members as one
    batch, when every frame of both members is real.

    Args:
        temporal_type (str): The temporal module of the model.
        fusion_type (str): The fusion of the members of the model.
    """
    model = build_test_model(task="sequence_comparison", temporal_type=temporal_type, fusion_type=fusion_type,
                             global_pooling="average")
    before_frames = torch.rand(size=(2, 4, 3, 64, 64), generator=torch.Generator().manual_seed(4)) * 255.0
    after_frames = torch.rand(size=(2, 4, 3, 64, 64), generator=torch.Generator().manual_seed(5)) * 255.0
    full_mask = torch.ones(size=(2, 4), dtype=torch.bool)
    with torch.no_grad():
        masked_probabilities = model(before_images=before_frames, after_images=after_frames, before_mask=full_mask,
                                     after_mask=full_mask)["class_probabilities"]
        inference_probabilities = build_inference_model(task="sequence_comparison", model=model)(
            before_images=before_frames, after_images=after_frames)
    assert torch.allclose(input=inference_probabilities, other=masked_probabilities, atol=1e-6)


@pytest.mark.parametrize(argnames=("task", "normalization_scope"), argvalues=[("sequence_comparison", "pair")])
def test_sequence_normalization_exports_match_the_eager_model(tmp_path: Path, task: str,
                                                              normalization_scope: Optional[str]) -> None:
    """
    Verifies the exports of the sequence models whose backbone uses sequence normalization: the statistics of every
    sequence (or of every pair, with the pair scope of the comparator) are computed in the exported graphs too, which
    reproduce the eager probabilities on batches of another size and with other numbers of frames than traced, the
    before and after members of the comparator having different numbers of frames.

    Args:
        tmp_path (Path): The pytest temporary directory.
        task (str): "sequence_classification" or "sequence_comparison".
        normalization_scope (Optional[str]): The scope of the statistics of the comparator, None for the classifier.
    """
    # A seeded sequence model whose backbone normalizes its feature maps with the statistics of every sequence
    hide_known_export_warnings()
    torch.manual_seed(seed=0)
    if task == "sequence_comparison":
        configuration, device, dtype = get_sequence_comparison_model_configuration(temporal_type="gru",
                                                                                   fusion_type="difference")
        configuration["Fusion"]["sequence_normalization_scope"] = normalization_scope
    else:
        configuration, device, dtype = get_sequence_model_configuration(temporal_type="gru")
    configuration["Backbone"]["normalization"]["feature_map_normalization"] = "sequence"
    model = TASK_MODEL_CLASSES[task](configuration=configuration, device=device, dtype=dtype).eval()
    inference_model = build_inference_model(task=task, model=model)
    # Trace with the example shape and compare on the check shape, of another batch size and number of frames
    specification = get_export_specification(task=task, inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                          generator=torch.Generator().manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=torch.device("cpu"),
                                        generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))

    # TorchScript export, run with the inputs passed by name
    export_torchscript(inference_model=inference_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    with torch.no_grad():
        torchscript_outputs = convert_outputs_to_numpy(
            outputs=torch.jit.load(str(tmp_path / "model.pt"))(**check_inputs))
    assert specification["compare_outputs"](reference=reference_outputs, candidate=torchscript_outputs,
                                            **specification["comparison_tolerances"]) == []

    # ONNX export with dynamic batch and frames
    export_onnx(inference_model=inference_model, example_inputs=example_inputs, output_path=tmp_path / "model.onnx",
                specification=specification, maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE)
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {input_name: input_batch.numpy()
                                      for input_name, input_batch in check_inputs.items()})
    assert specification["compare_outputs"](reference=reference_outputs, candidate=onnx_outputs,
                                            **specification["comparison_tolerances"]) == []


def compare_detections_above_tied_cut(reference: Sequence[np.ndarray], candidate: Sequence[np.ndarray],
                                      tied_score_band: float, box_tolerance: float, score_tolerance: float,
                                      mask_tolerance: Optional[float] = None) -> List[str]:
    """
    Compares the detections of the FP32 eager detector with those of its FP16 export in the FP16 TorchScript export
    test, leaving out the detections tied with the last kept one. The untrained test detectors give nearly uniform
    scores, so that once every one of their maximum_detections slots is filled, the boxes whose scores lie within
    'tied_score_band' of the last kept score are many and the FP16 roundings choose which of them fill the last slots.
    Every other detection of either model must have a detection of the same label, a score within the tolerance, and a
    box (and mask) within the tolerances in the other model, paired by match_detections as in the check of the export.

    Args:
        reference (Sequence[np.ndarray]): The FP32 eager boxes, scores, labels, numbers of detections (and masks).
        candidate (Sequence[np.ndarray]): The FP16 export outputs, in the same order.
        tied_score_band (float): The largest score difference with the last kept detection of a tied detection.
        box_tolerance (float): The largest accepted box coordinate difference in pixels.
        score_tolerance (float): The largest score difference of two paired detections.
        mask_tolerance (Optional[float]): The largest accepted mask probability difference, None for the detector.

    Returns:
        List[str]: A description of every mismatch, empty when the outputs agree.
    """
    mismatches = []
    if not np.array_equal(reference[3].reshape(-1), candidate[3].reshape(-1)):
        mismatches.append(f"numbers of detections differ: {reference[3].tolist()} vs {candidate[3].tolist()}")

    # Detections of every image of each model above its tie band paired with any detection of the other model
    for image_index in range(reference[0].shape[0]):
        for model_name, first, second in [("FP32", reference, candidate), ("FP16", candidate, reference)]:
            scores, number_detections = first[1][image_index], int(first[3].reshape(-1)[image_index])
            compared = np.arange(scores.shape[0]) < number_detections
            if number_detections == scores.shape[0]:
                compared &= scores > scores[number_detections - 1] + tied_score_band
            paired_indices = match_detections(
                reference_detections=[first[0][image_index][compared], scores[compared],
                                      first[2][image_index][compared]],
                candidate_detections=[second[0][image_index], second[1][image_index], second[2][image_index]],
                score_tolerance=score_tolerance)
            if (paired_indices < 0).any():
                mismatches.append(f"image {image_index}: {int((paired_indices < 0).sum())} {model_name} detections "
                                  f"without a detection of the same label and score")
                continue

            # Boxes, and masks of the instance segmenter, of the paired detections
            box_difference = np.abs(first[0][image_index][compared] - second[0][image_index][paired_indices]).max(
                initial=0.0)
            if box_difference > box_tolerance:
                mismatches.append(f"image {image_index}: {model_name} box difference {box_difference:.2e} pixels")
            if mask_tolerance is not None:
                mask_difference = np.abs(first[4][image_index][compared] - second[4][image_index][paired_indices]).max(
                    initial=0.0)
                if mask_difference > mask_tolerance:
                    mismatches.append(f"image {image_index}: {model_name} mask difference {mask_difference:.2e}")
    return mismatches


def get_detection_model_configuration_on_gpu(**keyword_arguments: Any) -> Tuple[Dict[str, Any], torch.device,
                                                                                torch.dtype]:
    """
    Stand-in for get_detection_model_configuration giving the configuration of the detector test models on the GPU,
    where the FP16 TorchScript export runs, the detector building its anchors on the device of its configuration.

    Args:
        **keyword_arguments (Any): The arguments of get_detection_model_configuration.

    Returns:
        Tuple[Dict[str, Any], torch.device, torch.dtype]: The configuration, the GPU and the precision.
    """
    configuration, _, dtype = get_detection_model_configuration(**keyword_arguments)
    return configuration, torch.device("cuda"), dtype


@pytest.mark.skipif(condition=not torch.cuda.is_available(), reason="The FP16 network runs on the GPU.")
@pytest.mark.parametrize(argnames=("task", "temporal_type", "fusion_type", "global_pooling"),
                         argvalues=HALF_PRECISION_CASES)
def test_half_precision_torchscript_exports_keep_float32_inputs_and_outputs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str, temporal_type: Optional[str],
        fusion_type: Optional[str], global_pooling: Optional[str]) -> None:
    """
    Verifies the FP16 TorchScript export of every task (convert_to_half_precision): the copy holds its convolution,
    linear and attention weights in FP16 and every other weight and buffer in FP32, its recurrent layers running in
    FP32 behind FullPrecisionRecurrentLayer, the eager model staying FP32; the traced file keeps the input names, takes
    the FP32 inputs and returns outputs of the types of the eager model, matching the eager FP16 copy and the FP32
    eager model within the tolerances of the FP16 random batch check of the export (but a few tied candidates of the
    untrained keypoint detector, and the detections tied with the last kept one of the untrained detectors, against
    FP32).

    Args:
        tmp_path (Path): The pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): Turns TF32 off for the FP32 reference, as the export does, and builds the
            detectors on the GPU.
        task (str): The task of the exported model.
        temporal_type (Optional[str]): The temporal module of the sequence models, None for the other tasks.
        fusion_type (Optional[str]): The fusion of the members of the comparison model, None for the other tasks.
        global_pooling (Optional[str]): The reduction of the final feature map, None for the detectors.
    """
    hide_known_export_warnings()
    monkeypatch.setattr(target=torch.backends.cudnn, name="allow_tf32", value=False)
    monkeypatch.setattr(target=torch.backends.cuda.matmul, name="allow_tf32", value=False)
    device = torch.device("cuda")

    # Test model of the task on the GPU, the detectors built there from their configuration
    if task in ["object_detection", "instance_segmentation"]:
        monkeypatch.setattr(target=testing_utilities, name="get_detection_model_configuration",
                            value=get_detection_model_configuration_on_gpu)
        model = build_test_detector(dtype=torch.float32, instance_segmentation=task == "instance_segmentation")
    else:
        model = build_test_model(task=task, temporal_type=temporal_type, fusion_type=fusion_type,
                                 global_pooling=global_pooling).to(device)
    inference_model = build_inference_model(task=task, model=model)
    specification = get_export_specification(task=task, inference_model=inference_model)
    example_inputs = create_random_inputs(specification=specification, shape_name="example_shape",
                                          maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=device,
                                          generator=torch.Generator(device="cuda").manual_seed(1))
    check_inputs = create_random_inputs(specification=specification, shape_name="check_shape",
                                        maximum_batch_size=TEST_MAXIMUM_BATCH_SIZE, device=device,
                                        generator=torch.Generator(device="cuda").manual_seed(2))
    half_precision_model = convert_to_half_precision(inference_model=inference_model,
                                                     input_names=TASK_INPUT_NAMES[task])

    # FP16 weights in the tensor core layers of the copy only, every floating buffer in FP32, the eager model in FP32
    assert all(parameter.dtype == torch.float32 for parameter in inference_model.parameters())
    for module in half_precision_model.modules():
        expected_dtype = torch.float16 if isinstance(module, HALF_PRECISION_MODULE_TYPES) else torch.float32
        assert all(parameter.dtype == expected_dtype for parameter in module.parameters(recurse=False))
    assert all(buffer.dtype == torch.float32 for buffer in half_precision_model.buffers() if buffer.is_floating_point())
    assert any(parameter.dtype == torch.float16 for parameter in half_precision_model.parameters())

    # Every recurrent layer of the eager model behind its FP32 wrapper in the copy
    wrapped_layers = [module.recurrent_layer for module in half_precision_model.modules()
                      if isinstance(module, FullPrecisionRecurrentLayer)]
    assert all(isinstance(layer, RECURRENT_MODULE_TYPES) for layer in wrapped_layers)
    number_recurrent_layers = sum(isinstance(module, RECURRENT_MODULE_TYPES) for module in inference_model.modules())
    assert len(wrapped_layers) == number_recurrent_layers

    # Traced file with the input names of the task, run on FP32 inputs of another batch size (and numbers of frames)
    export_torchscript(inference_model=half_precision_model, example_inputs=example_inputs,
                       output_path=tmp_path / "model.pt")
    traced_model = torch.jit.load(str(tmp_path / "model.pt"), map_location=device)
    assert [argument.name for argument in traced_model.forward.schema.arguments[1:]] == TASK_INPUT_NAMES[task]
    with torch.no_grad():
        reference_outputs = convert_outputs_to_numpy(outputs=inference_model(**check_inputs))
        half_precision_outputs = convert_outputs_to_numpy(outputs=half_precision_model(**check_inputs))
        traced_outputs = convert_outputs_to_numpy(outputs=traced_model(**check_inputs))

    # Outputs of the types of the eager model, matching the eager FP16 copy as the random batch check of the export
    # requires, and the FP32 eager model within the same tolerances
    assert [output.dtype for output in traced_outputs] == [output.dtype for output in reference_outputs]
    half_precision_tolerances = scale_half_precision_tolerances(
        comparison_tolerances=specification["comparison_tolerances"])
    assert specification["compare_outputs"](reference=half_precision_outputs, candidate=traced_outputs,
                                            **half_precision_tolerances) == []
    # The detections tied with the last kept one of the untrained detectors left out, within the score tolerance of the
    # FP32 check: the FP16 one, 100 times wider, exceeds the spread of all their scores
    if task in HALF_PRECISION_TIED_CUT_TASKS:
        float32_mismatches = compare_detections_above_tied_cut(
            reference=reference_outputs, candidate=traced_outputs,
            tied_score_band=specification["comparison_tolerances"]["score_tolerance"], **half_precision_tolerances)
    else:
        float32_mismatches = specification["compare_outputs"](reference=reference_outputs, candidate=traced_outputs,
                                                              **half_precision_tolerances)
    # The FP16 roundings tie neighbouring cells of the flat heatmaps of the untrained keypoint detector, moving a few
    # candidates (about 6 % of them against FP32), the scores of the candidates found at the same position agreeing
    if task in HALF_PRECISION_TIED_CANDIDATE_TASKS:
        assert all(mismatch.endswith("of the candidates only") for mismatch in float32_mismatches)
    else:
        assert float32_mismatches == []


def test_half_precision_conversion_refuses_a_model_on_the_cpu() -> None:
    """
    Verifies that the FP16 conversion refuses an inference model on the CPU, whose FP16 weights would meet FP32 inputs
    without the CUDA autocast that casts them.
    """
    inference_model = build_inference_model(task="classification", model=build_test_model(
        task="classification", temporal_type=None, fusion_type=None, global_pooling="average"))
    with pytest.raises(expected_exception=ValueError, match="on the GPU"):
        convert_to_half_precision(inference_model=inference_model, input_names=TASK_INPUT_NAMES["classification"])
