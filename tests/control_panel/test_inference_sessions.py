"""
Tests of the inference sessions of the control panel (vision_training/control_panel/inference_sessions.py) and of their
worker process (inference_worker.py), behind the inference page, with the tiny classifier run of
tests/deployment/test_local_inference_model.py written in the temporary folder. On the GPU: the worker announces its
model (checkpoint, weights, classes and the thresholds of the evaluation of those weights) or the error of its
loading, answers a prediction on a folder of images with its drawn images, answers an unknown command or a redraw of a
task without score threshold with an error without ending, and ends when its standard input closes; the manager
reuses the live session of the same run, checkpoint and weights, refuses a session beyond MAXIMUM_LIVE_SESSIONS,
sends the requests of the page to the worker of the trained or averaged weights, and stops a session with its worker
and images. On the CPU: a session is refused below the memory margin the training queue keeps for the trainings.
"""

import json
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest
import torch

from pathlib import Path
from typing import Any, Dict, Iterator, List

from vision_training.control_panel import inference_sessions
from vision_training.control_panel.inference_sessions import InferenceSessionManager
from vision_training.control_panel.job_manager import get_job_manager
from vision_training.control_panel.panel_server import PanelContext, PanelError
from vision_training.trainers.base_trainer import AVERAGED_WEIGHTS_FOLDER_NAME, EVALUATION_FOLDER_NAME
from vision_training.trainers.checkpointing import get_checkpoint_file
from tests.deployment.test_local_inference_model import (TEST_CLASS_NAMES, TEST_ITERATION,
                                                         write_averaged_classifier_run)

REPOSITORY_ROOT = Path(__file__).parents[2]

# Name of the run of the tests, and the class threshold of the evaluation of its averaged weights
RUN_NAME = "CLS_TEST"
AVERAGED_CLASS_THRESHOLD = 0.5

# Longest wait for a worker to load its model (Python, PyTorch and CUDA started), and to end once its input closes
LOAD_TIMEOUT_SECONDS = 300
END_TIMEOUT_SECONDS = 60

requires_cuda = pytest.mark.skipif(condition=not torch.cuda.is_available(),
                                   reason="The inference worker runs the model on the GPU.")


@pytest.fixture
def inference_manager(tmp_path: Path) -> Iterator[InferenceSessionManager]:
    """
    Gives an inference session manager whose state folder is a temporary folder, the training queue paused so that no
    test can launch a training, and no memory margin so that a session starts whatever the trainings running on the
    machine take; every session still alive is stopped at the end of the test.

    Args:
        tmp_path (Path): The pytest temporary folder, holding the state folder, the runs and the images.

    Yields:
        InferenceSessionManager: The manager.
    """
    state_folder = tmp_path / "state"
    state_folder.mkdir()
    context = PanelContext(repository_root=REPOSITORY_ROOT, python_executable=Path(sys.executable),
                           experiments_roots=[tmp_path], readable_roots=[tmp_path], state_folder=state_folder,
                           host="127.0.0.1", port=0)
    get_job_manager(context=context).write_settings(settings={"queue_paused": True,
                                                              "minimum_available_memory_gigabytes": 0.0})
    manager = InferenceSessionManager(context=context)
    yield manager
    manager.stop_all_sessions()


def write_averaged_thresholds(run_folder: Path) -> Path:
    """
    Writes the class thresholds of the evaluation of the averaged weights of the checkpoint of the test run, in the
    'EMA' subfolder of its iteration folder as the trainers write it, the trained weights having no evaluation.

    Args:
        run_folder (Path): The run folder.

    Returns:
        Path: The written 'class_thresholds.json'.
    """
    iteration_folder_name = get_checkpoint_file(weights_directory=run_folder / "Weights",
                                                iteration=TEST_ITERATION).parent.name
    thresholds_path = run_folder / EVALUATION_FOLDER_NAME / iteration_folder_name / AVERAGED_WEIGHTS_FOLDER_NAME / \
        "class_thresholds.json"
    thresholds_path.parent.mkdir(parents=True)
    thresholds_path.write_text(data=json.dumps(obj={
        "target_precision": 0.99, "classes": {class_name: {"threshold": AVERAGED_CLASS_THRESHOLD, "recall": 0.5}
                                              for class_name in TEST_CLASS_NAMES}}))
    return thresholds_path


def write_test_images(image_folder: Path, number_images: int) -> List[str]:
    """
    Writes images of random colours, not square so that the letterboxing of the worker is exercised.

    Args:
        image_folder (Path): The folder to create.
        number_images (int): The number of images.

    Returns:
        List[str]: The image names, in name order.
    """
    image_folder.mkdir(parents=True)
    random_generator = np.random.default_rng(seed=0)
    image_names = [f"image_{image_index:03d}.png" for image_index in range(number_images)]
    for image_name in image_names:
        cv2.imwrite(filename=str(image_folder / image_name),
                    img=random_generator.integers(low=0, high=256, size=(40, 56, 3), dtype=np.uint8))
    return image_names


def build_folder_request(image_folder: Path, result_folder: Path, request_identifier: int) -> Dict[str, Any]:
    """
    Builds the prediction request the panel sends a worker for the images of a folder (route_predict), at the score
    threshold the panel gives the tasks without one.

    Args:
        image_folder (Path): The folder of the images.
        result_folder (Path): The folder receiving the drawn images.
        request_identifier (int): The identifier of the request.

    Returns:
        Dict[str, Any]: The request.
    """
    return {"command": "predict", "request_identifier": request_identifier, "result_identifier": result_folder.name,
            "result_folder": str(result_folder),
            "source": {"kind": "folder", "folder": str(image_folder), "maximum_count": 8, "search_subfolders": False},
            "drawing": {"score_threshold": 0.0, "use_class_thresholds": False}}


def start_worker(run_folder: Path, use_averaged_weights: bool, log_path: Path) -> subprocess.Popen:
    """
    Starts an inference worker the way the session manager does, its log written to a file of the test.

    Args:
        run_folder (Path): The run folder.
        use_averaged_weights (bool): Whether the moving average of the weights is loaded.
        log_path (Path): The log of the worker.

    Returns:
        subprocess.Popen: The worker, its standard input and output opened as text.
    """
    command = [sys.executable, "-m", "vision_training.control_panel.inference_worker", "--run_folder", str(run_folder),
               "--iteration", str(TEST_ITERATION)] + (["--use_averaged_weights"] if use_averaged_weights else [])
    with open(log_path, "w") as log_file:
        return subprocess.Popen(args=command, cwd=REPOSITORY_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=log_file, text=True)


def exchange_message(worker: subprocess.Popen, request: Dict[str, Any], log_path: Path) -> Dict[str, Any]:
    """
    Sends a request to a worker, or none, and reads its next JSON line, failing with the log of the worker when it
    ends without answering.

    Args:
        worker (subprocess.Popen): The worker.
        request (Dict[str, Any]): The request, empty to only read the next message (the first one, after loading).
        log_path (Path): The log of the worker.

    Returns:
        Dict[str, Any]: The message.
    """
    if request:
        worker.stdin.write(json.dumps(obj=request) + "\n")
        worker.stdin.flush()
    line = worker.stdout.readline()
    assert line, f"The worker ended without answering. Its log:\n{log_path.read_text()}"
    return json.loads(s=line)


def wait_until_loaded(manager: InferenceSessionManager, session_identifier: str) -> Dict[str, Any]:
    """
    Waits until the worker of a session has loaded its model or failed, as the page polls the list of the sessions.

    Args:
        manager (InferenceSessionManager): The manager.
        session_identifier (str): The session.

    Returns:
        Dict[str, Any]: The description of the session.
    """
    session = manager.get_session(session_identifier=session_identifier)
    deadline = time.time() + LOAD_TIMEOUT_SECONDS
    while session.status == "loading" and time.time() < deadline:
        time.sleep(0.5)
    return session.describe()


@requires_cuda
def test_worker_answers_requests_until_its_input_closes(tmp_path: Path) -> None:
    """
    Verifies the protocol of the worker of the averaged weights: its first message describes the loaded checkpoint
    and weights with the thresholds of the evaluation of those weights, a prediction on a folder answers every image
    with its drawn image and its classes, an unknown command and a redraw of a classifier are answered with an error
    without ending the worker, and the worker ends normally once its standard input closes.

    Args:
        tmp_path (Path): The pytest temporary folder holding the run, the images and the results.
    """
    run_folder = tmp_path / RUN_NAME
    write_averaged_classifier_run(run_folder=run_folder, keep_average=True)
    thresholds_path = write_averaged_thresholds(run_folder=run_folder)
    image_names = write_test_images(image_folder=tmp_path / "images", number_images=2)
    log_path = tmp_path / "worker.log"
    worker = start_worker(run_folder=run_folder, use_averaged_weights=True, log_path=log_path)
    try:
        # Model of the averaged weights described, with the thresholds of their evaluation
        ready_message = exchange_message(worker=worker, request={}, log_path=log_path)
        assert ready_message["event"] == "ready", ready_message
        model = ready_message["model"]
        assert {name: model[name] for name in ["task", "run_name", "iteration", "use_averaged_weights",
                                               "class_names"]} == {
            "task": "classification", "run_name": RUN_NAME, "iteration": TEST_ITERATION, "use_averaged_weights": True,
            "class_names": TEST_CLASS_NAMES}
        assert model["thresholds"]["file"] == str(thresholds_path)
        assert model["thresholds"]["classes"] == [AVERAGED_CLASS_THRESHOLD] * len(TEST_CLASS_NAMES)

        # Every image of the folder predicted and drawn into the result folder, its classes with their thresholds
        result_folder = tmp_path / "results" / "result_0001"
        answer = exchange_message(worker=worker, request=build_folder_request(
            image_folder=tmp_path / "images", result_folder=result_folder, request_identifier=1), log_path=log_path)
        assert (answer["request_identifier"], answer["status"]) == (1, "ok"), answer
        items = answer["answer"]["items"]
        assert [item["name"] for item in items] == image_names
        for item in items:
            assert Path(item["image_path"]).parent == result_folder and Path(item["image_path"]).is_file()
            assert item["original_size"] == [56, 40]
            top_classes = item["prediction"]["top_classes"]
            assert sorted(top_class["class_name"] for top_class in top_classes) == TEST_CLASS_NAMES
            assert abs(sum(top_class["probability"] for top_class in top_classes) - 1.0) < 1e-4
            assert {top_class["threshold"] for top_class in top_classes} == {AVERAGED_CLASS_THRESHOLD}

        # Requests the worker cannot answer, each answered with its reason, the worker still answering
        for request_identifier, request, expected_message in [
                (2, {"command": "evaluate"}, "Unknown command 'evaluate'"),
                (3, {"command": "redraw", "result_identifier": "result_0001", "drawing": {}},
                 "no score threshold to redraw at")]:
            answer = exchange_message(worker=worker, request={**request, "request_identifier": request_identifier},
                                      log_path=log_path)
            assert (answer["request_identifier"], answer["status"]) == (request_identifier, "error")
            assert expected_message in answer["message"] and answer["traceback"]

        # Standard input closed as by a stopped session or an ended panel: the worker ends by itself
        worker.stdin.close()
        assert worker.wait(timeout=END_TIMEOUT_SECONDS) == 0
    finally:
        if worker.poll() is None:
            worker.kill()


@requires_cuda
def test_worker_reports_a_model_it_cannot_load(tmp_path: Path) -> None:
    """
    Verifies that a worker asked for the averaged weights of a checkpoint saved without them answers the error of its
    loading as its first message, with its traceback, and exits with code 1.

    Args:
        tmp_path (Path): The pytest temporary folder holding the run.
    """
    run_folder = tmp_path / RUN_NAME
    write_averaged_classifier_run(run_folder=run_folder, keep_average=False)
    log_path = tmp_path / "worker.log"
    worker = start_worker(run_folder=run_folder, use_averaged_weights=True, log_path=log_path)
    try:
        failed_message = exchange_message(worker=worker, request={}, log_path=log_path)
        assert failed_message["event"] == "failed"
        assert "has no moving average of the weights" in failed_message["message"] and failed_message["traceback"]
        assert worker.wait(timeout=END_TIMEOUT_SECONDS) == 1
    finally:
        if worker.poll() is None:
            worker.kill()


@requires_cuda
def test_sessions_are_reused_answer_and_stop_with_their_worker(tmp_path: Path,
                                                               inference_manager: InferenceSessionManager,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies the sessions of the trained and averaged weights of one checkpoint: a second start of the same run,
    checkpoint and weights reuses the live session, a third session beyond MAXIMUM_LIVE_SESSIONS is refused, each
    session answers the requests of the page with the probabilities of its own weights, and a stopped session ends its
    worker, deletes its images, keeps its log and refuses further requests.

    Args:
        tmp_path (Path): The pytest temporary folder holding the run, the images and the state folder.
        inference_manager (InferenceSessionManager): The manager.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture lowering the number of live sessions.
    """
    run_folder = tmp_path / RUN_NAME
    write_averaged_classifier_run(run_folder=run_folder, keep_average=True)
    write_test_images(image_folder=tmp_path / "images", number_images=2)
    monkeypatch.setattr(target=inference_sessions, name="MAXIMUM_LIVE_SESSIONS", value=2)

    # One session per weights, the same run, checkpoint and weights answered by the live session
    started = {use_averaged_weights: inference_manager.start_session(
        run_folder=run_folder, iteration=None, use_averaged_weights=use_averaged_weights)
        for use_averaged_weights in [False, True]}
    assert [started[use_averaged_weights]["reused"] for use_averaged_weights in [False, True]] == [False, False]
    reused = inference_manager.start_session(run_folder=run_folder, iteration=None, use_averaged_weights=False)
    assert reused["reused"] and reused["session_identifier"] == started[False]["session_identifier"]
    with pytest.raises(expected_exception=PanelError, match="the most at once"):
        inference_manager.start_session(run_folder=run_folder, iteration=TEST_ITERATION, use_averaged_weights=False)

    # Same images through both sessions, each with the probabilities of its own weights
    probabilities = {}
    for use_averaged_weights, description in started.items():
        loaded = wait_until_loaded(manager=inference_manager, session_identifier=description["session_identifier"])
        assert loaded["status"] == "ready", loaded
        assert (loaded["iteration"], loaded["model"]["use_averaged_weights"]) == (TEST_ITERATION, use_averaged_weights)
        session = inference_manager.get_session(session_identifier=description["session_identifier"])
        answer = inference_manager.send_request(session=session, request=build_folder_request(
            image_folder=tmp_path / "images", result_folder=session.folder / "results" / "result_0001",
            request_identifier=0))
        probabilities[use_averaged_weights] = [sorted((top_class["class_index"], top_class["probability"])
                                                      for top_class in item["prediction"]["top_classes"])
                                               for item in answer["items"]]
    assert probabilities[False] != probabilities[True]

    # Stopped session: worker ended, images deleted, log kept, requests refused
    session = inference_manager.get_session(session_identifier=started[False]["session_identifier"])
    inference_manager.stop_session(session=session, reason="stopped by the test", status="stopped")
    assert session.process.poll() is not None and not session.folder.exists()
    assert "Session stopped: stopped by the test." in session.log_path.read_text()
    assert [description["status"] for description in inference_manager.list_sessions()] == ["ready", "stopped"]
    with pytest.raises(expected_exception=PanelError, match="The session is stopped, not ready."):
        inference_manager.send_request(session=session, request={"command": "predict"})


def test_session_below_the_memory_margin_is_refused(tmp_path: Path,
                                                    inference_manager: InferenceSessionManager) -> None:
    """
    Verifies that no worker starts while the available memory is below the margin the training queue keeps for the
    trainings, so that loading a model on the page never takes the memory of a running training.

    Args:
        tmp_path (Path): The pytest temporary folder holding the state folder.
        inference_manager (InferenceSessionManager): The manager.
    """
    get_job_manager(context=inference_manager.context).write_settings(
        settings={"minimum_available_memory_gigabytes": 1.0e6})
    with pytest.raises(expected_exception=PanelError, match="below the margin of 1000000 GB"):
        inference_manager.start_session(run_folder=tmp_path / RUN_NAME, iteration=None, use_averaged_weights=False)
    assert inference_manager.list_sessions() == []
