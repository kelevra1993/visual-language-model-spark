"""
Inference worker of the control panel: one process per inference session of the inference page, started by
inference_sessions.py with the run, checkpoint and weights of the session, which loads the trained model once on the GPU
(load_local_inference_model of deployment/deployment_utilities.py: the inference model of its task as exported, with the
score thresholds of the evaluation of the checkpoint for the detectors, and the saved temperature for the classifiers)
and then answers the requests of the page as JSON lines: the images uploaded from the browser, the images of a folder of
the machine or samples of the test split of the run, preprocessed like the deployment (preprocess_image,
compute_image_window), run through the model one image (or sequence, or pair) at a time with its milliseconds measured,
decoded for the task (boxes and keypoints mapped back to the original image, the class map restored to it, the frames of
a sequence captioned) and drawn with the drawing functions of the evaluation samples (utilities/visualization.py) into
PNG files of the session folder, which the page shows. A detection, instance segmentation or keypoint result is redrawn
at another score threshold without running the model again. The requests come on the standard input and the answers
leave on the original standard output, everything the repository prints going to the standard error, the log of the
session; the worker ends when its standard input closes, the panel stopping or ending.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback

from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO, Tuple

import cv2
import numpy as np
import torch

from vision_training.check_configuration import SPLIT_IMAGE_FOLDER_NAME
from vision_training.configuration_processing.configuration_loader import load_experiment_configuration
from vision_training.data.preprocessing import (compute_image_window, preprocess_image, read_image,
                                                restore_boxes_to_original_image,
                                                restore_prediction_to_original_image)
from vision_training.data.sequence.sequence_pair_dataset import PAIR_MEMBERS
from vision_training.deployment.deployment_utilities import (load_decoding_settings, load_local_inference_model,
                                                             run_local_inference)
from vision_training.deployment.detection_deployment import build_class_score_thresholds
from vision_training.deployment.export_model import read_saved_temperature
from vision_training.deployment.export_specifications import (IMAGE_WINDOWS_INPUT_NAME, SEQUENCE_TASKS,
                                                              TASK_INPUT_NAMES, create_random_inputs)
from vision_training.deployment.frame_selection_deployment import THRESHOLDS_FILE_NAME
from vision_training.evaluation.checkpoint_evaluation import find_evaluation_file
from vision_training.evaluation.classification.temperature_explorer import SAVED_THRESHOLDS_FILE_NAME
from vision_training.models.detection.inference_detector import InferenceDetector
from vision_training.models.instance_segmentation.mask_operations import paste_instance_masks
from vision_training.models.keypoints.keypoint_detector import build_keypoint_channel_table
from vision_training.models.keypoints.keypoint_grouping import group_keypoint_candidates
from vision_training.models.model_transfer import read_source_class_names
from vision_training.models.sequence.frame_selection_decoding import (NO_FRAME, get_wanted_class_indices,
                                                                      run_frame_selection)
from vision_training.trainers.checkpointing import get_checkpoint_iteration, get_checkpoint_path
from vision_training.trainers.classification_trainer import MULTI_LABEL_THRESHOLD
from vision_training.utilities.os_utilities import get_image_paths
from vision_training.utilities.visualization import (CORRECT_PREDICTION_COLOUR, KEYPOINT_SIDE_COLOURS,
                                                     add_bounding_boxes, add_caption_bar, build_class_colours,
                                                     build_frame_grid, convert_image_to_array, draw_keypoint_objects,
                                                     draw_legend_bar, find_keypoint_side, overlay_instance_masks,
                                                     overlay_segmentation_mask)

# Longest side of the drawn images in pixels: the original image scaled into this range, so that the captions and
# lines drawn at the sizes of the evaluation samples stay readable on large photos and on small images alike
DISPLAY_SIDE_RANGE = (512, 768)

# Lowest score of the detections returned by the detectors and instance segmenters of the sessions, below the
# thresholds of the evaluation, so that the score threshold of the page can go lower without running the model again
MINIMUM_DETECTION_SCORE = 0.05

# Most images (image tasks) or sequences and pairs (sequence tasks) of one request
MAXIMUM_IMAGES_PER_REQUEST = 64
MAXIMUM_SEQUENCES_PER_REQUEST = 8

# Classes listed per image, sequence or pair, the most probable first
TOP_CLASS_COUNT = 5

# Largest side of a frame on the frame grids of the sequence tasks, and the frames per row of the grids
FRAME_THUMBNAIL_SIZE = 256
FRAME_GRID_COLUMNS = 5

# Results kept per session (their drawn images and their predictions, redrawn at another threshold), the older ones
# deleted with their folder
KEPT_RESULT_COUNT = 4

# Detection masks pasted into the drawn image at once, bounding the memory of the pasting
MASK_PASTE_CHUNK_SIZE = 8

# PNG compression level of the drawn images, fast to write since they are deleted with their result
PNG_COMPRESSION_LEVEL = 1

# BGR colours of the captions: a decision without class threshold, and a most probable class below its threshold
NEUTRAL_CAPTION_COLOUR = (255, 255, 255)
BELOW_THRESHOLD_COLOUR = (0, 165, 255)

# Tasks whose results are redrawn at another score threshold
THRESHOLD_TASKS = ["object_detection", "instance_segmentation", "keypoint_detection"]

# Terminal codes of the messages of the repository: the OSC 8 links of format_path_link (their target kept) and the
# colour and style codes
TERMINAL_LINK_PATTERN = re.compile(pattern="\x1b]8;;(?:file://)?([^\x1b\x07]*)(?:\x1b\\\\|\x07)"
                                           ".*?\x1b]8;;(?:\x1b\\\\|\x07)")
TERMINAL_STYLE_PATTERN = re.compile(pattern="\x1b\\[[0-9;]*m")


def remove_terminal_codes(text: str) -> str:
    """
    Turns an error message of the repository into plain text for the page: every link of format_path_link replaced
    by the full path it points to, and the colour and style codes removed.

    Args:
        text (str): The message, with terminal codes.

    Returns:
        str: The plain message.
    """
    return TERMINAL_STYLE_PATTERN.sub(repl="", string=TERMINAL_LINK_PATTERN.sub(repl=r"\1", string=text))


def write_message(protocol_output: TextIO, message: Dict[str, Any]) -> None:
    """
    Writes one answer to the panel as a JSON line on the protocol output (the original standard output of the worker),
    flushed at once so that the session manager reads it while the worker waits for the next request.

    Args:
        protocol_output (TextIO): The protocol output.
        message (Dict[str, Any]): The JSON-able answer.
    """
    protocol_output.write(json.dumps(obj=message) + "\n")
    protocol_output.flush()


def compute_display_size(image_height: int, image_width: int) -> Tuple[int, int]:
    """
    Gives the size of the drawn version of an image, its longest side brought into DISPLAY_SIDE_RANGE with its aspect
    ratio kept, so that the boxes, masks and captions drawn on it read the same on every image of a result.

    Args:
        image_height (int): The height of the original image in pixels.
        image_width (int): The width of the original image in pixels.

    Returns:
        Tuple[int, int]: The height and width of the drawn image in pixels.
    """
    longest_side = max(image_height, image_width)
    display_longest_side = min(max(longest_side, DISPLAY_SIDE_RANGE[0]), DISPLAY_SIDE_RANGE[1])
    scale = display_longest_side / longest_side
    return max(1, int(round(image_height * scale))), max(1, int(round(image_width * scale)))


def convert_to_json_number(value: float) -> Optional[float]:
    """
    Turns a number of the predictions into a JSON number, NaN and infinite values (a keypoint not found) becoming null.

    Args:
        value (float): The number.

    Returns:
        Optional[float]: The number, None when it is not finite.
    """
    return float(value) if np.isfinite(value) else None


def stack_drawing_parts(parts: List[np.ndarray]) -> np.ndarray:
    """
    Stacks drawn parts of an answer image one above the other (the frame grids of the before and after members of a
    pair), the narrower ones padded with gray on their right as add_caption_bar pads its images.

    Args:
        parts (List[np.ndarray]): The [H, W, 3] uint8 BGR parts, in order from the top.

    Returns:
        np.ndarray: The stacked [sum of H, max W, 3] uint8 BGR image.
    """
    width = max(part.shape[1] for part in parts)
    padded_parts = []
    for part in parts:
        padded_part = np.full(shape=(part.shape[0], width, 3), fill_value=128, dtype=np.uint8)
        padded_part[:, :part.shape[1]] = part
        padded_parts.append(padded_part)
    return np.concatenate(padded_parts, axis=0)


class InferenceWorker:
    """
    Model of one inference session and the requests it answers: the trained run loaded once on the GPU with the
    settings of its task (classes, thresholds, input size), the decoding and drawing of every task, and the results
    of the last requests kept for their redrawing.
    """

    def __init__(self, run_folder: Path, iteration: Optional[int], use_averaged_weights: bool) -> None:
        """
        Loads the trained model of the session into the inference model of its task, with the thresholds its export
        would build in, and runs it once on random inputs so that the first image of the page is timed like the next
        ones.

        Args:
            run_folder (Path): The run folder, holding 'training_configuration.yaml' and 'Weights'.
            iteration (Optional[int]): The checkpoint iteration, None for the last saved one.
            use_averaged_weights (bool): True to load the moving average of the weights instead of the trained ones.

        Raises:
            ValueError: If the run is a semantic segmentation trained on tiles, if the averaged weights are asked for a
                checkpoint without them, or if the class names or thresholds of the run do not match its model.
        """
        load_start = time.perf_counter()
        self.run_folder = run_folder
        self.use_averaged_weights = use_averaged_weights
        self.device = torch.device("cuda")
        configuration_path = run_folder / "training_configuration.yaml"
        self.experiment_configuration, self.model_configuration = load_experiment_configuration(
            configuration_path=configuration_path)
        self.task = self.experiment_configuration["task"]
        image_settings = self.model_configuration["Data"]["image_settings"]
        self.image_size = image_settings["size"]
        self.keep_ratio = image_settings["keep_ratio"]

        # A run trained on tiles is refused as by load_inference_inputs: its model takes tiles of the scaled image
        if self.task == "semantic_segmentation" and self.model_configuration["Data"]["tiling"]["activated"]:
            raise ValueError(f"The run {run_folder.name} was trained on tiles (Data.tiling.activated): its model takes "
                             f"one tile of the image scaled by Data.tiling.scale, a photo needing many, and the "
                             f"inference page only letterboxes whole images.")

        # Trained or averaged weights of the checkpoint in the inference model of the task, as exported, the iteration
        # read once so that a checkpoint saved meanwhile by a running training is not mixed in
        self.checkpoint_path = get_checkpoint_path(experiment_folder=run_folder, iteration=iteration)
        self.iteration = get_checkpoint_iteration(checkpoint_path=self.checkpoint_path)
        self.inference_model, self.specification = load_local_inference_model(
            experiment_folder=run_folder, iteration=self.iteration, use_averaged_weights=use_averaged_weights)
        self.class_names = read_source_class_names(source_folder=run_folder)
        self.prepare_task_settings()

        # One untimed call, while CUDA initialises, so that the first image of the page is timed like the others
        random_inputs = create_random_inputs(specification=self.specification, shape_name="example_shape",
                                             maximum_batch_size=1, device=self.device, generator=None)
        run_local_inference(inputs={name: tensor.cpu().numpy() for name, tensor in random_inputs.items()},
                            inference_model=self.inference_model, decoding_settings=None)
        self.load_seconds = time.perf_counter() - load_start
        self.test_split: Optional[Dict[str, Any]] = None
        self.results: Dict[str, Dict[str, Any]] = {}

    def prepare_task_settings(self) -> None:
        """
        Reads the settings the decoding and drawing of the task need: the class colours, the score thresholds of the
        detectors (those of the evaluation, the returned detections going down to MINIMUM_DETECTION_SCORE), the
        thresholds of the classifiers and sequence models (with the temperature saved from the temperature explorer
        for a classifier), the grouping settings and channels of the keypoint detector, the mask threshold of the
        instance segmenter and the decoding of the frame selector.

        Raises:
            ValueError: If the task has classes and the run records none, or not one per class of its model.
        """
        self.thresholds: Optional[Dict[str, Any]] = None
        self.decoding_settings: Optional[Dict[str, Any]] = None
        number_classes = getattr(self.inference_model, "number_classes", None)
        if self.task != "self_supervised":
            if self.class_names is None:
                raise ValueError(f"The run {self.run_folder.name} records no class names in its data.json.")
            if number_classes is not None and len(self.class_names) != number_classes:
                raise ValueError(f"The data.json of {self.run_folder.name} names {len(self.class_names)} classes, "
                                 f"its model predicts {number_classes}.")
            self.class_colours = build_class_colours(number_classes=len(self.class_names))

        # Detectors: the thresholds of the evaluation (built in by load_local_inference_model) recorded, the model
        # then keeping every detection from the floor
        if isinstance(self.inference_model, InferenceDetector):
            self.thresholds = build_class_score_thresholds(
                thresholds_path=find_evaluation_file(experiment_folder=self.run_folder,
                                                     checkpoint_path=self.checkpoint_path,
                                                     use_averaged_weights=self.use_averaged_weights,
                                                     file_name=THRESHOLDS_FILE_NAME),
                configured_score_threshold=self.inference_model.score_threshold,
                number_classes=self.inference_model.number_classes)
            self.configured_score_threshold = float(self.inference_model.score_threshold)
            self.minimum_score = min([MINIMUM_DETECTION_SCORE, self.configured_score_threshold] +
                                     [class_record["score_threshold"] for class_record in self.thresholds["classes"]])
            self.inference_model.set_class_score_thresholds(
                class_score_thresholds=[self.minimum_score] * (self.inference_model.number_classes - 1))
            if self.task == "instance_segmentation":
                self.mask_threshold = float(self.model_configuration["MaskHead"]["inference"]["mask_threshold"])

        # Keypoint detector: the grouping settings of its evaluation and the channel of every keypoint of every class
        if self.task == "keypoint_detection":
            inference_configuration = self.model_configuration["KeypointHead"]["inference"]
            self.keypoint_threshold = float(inference_configuration["keypoint_threshold"])
            self.tag_threshold = float(inference_configuration["tag_threshold"])
            self.configured_score_threshold = float(inference_configuration["object_score_threshold"])
            self.keypoint_categories = {int(class_index): definition for class_index, definition
                                        in self.model_configuration["Data"]["keypoint_categories"].items()}
            channel_table, _ = build_keypoint_channel_table(keypoint_categories=self.keypoint_categories)
            self.channel_table = channel_table.numpy().astype(np.int64)

        # Classifier: the temperature and thresholds saved from the temperature explorer, as its export with
        # use_saved_temperature, otherwise the thresholds of the evaluation at a temperature of 1
        if self.task == "classification":
            saved_thresholds_path = find_evaluation_file(experiment_folder=self.run_folder,
                                                         checkpoint_path=self.checkpoint_path,
                                                         use_averaged_weights=self.use_averaged_weights,
                                                         file_name=SAVED_THRESHOLDS_FILE_NAME)
            if saved_thresholds_path is not None:
                logit_temperature = read_saved_temperature(saved_thresholds_path=saved_thresholds_path,
                                                           number_classes=self.inference_model.number_classes)
                self.inference_model.set_logit_temperature(logit_temperature=logit_temperature)
                self.thresholds = self.read_class_thresholds(thresholds_path=saved_thresholds_path,
                                                             logit_temperature=logit_temperature)
        if self.task in ["classification", "sequence_classification", "sequence_comparison", "sequence_labelling"] \
                and self.thresholds is None:
            thresholds_path = find_evaluation_file(experiment_folder=self.run_folder,
                                                   checkpoint_path=self.checkpoint_path,
                                                   use_averaged_weights=self.use_averaged_weights,
                                                   file_name=THRESHOLDS_FILE_NAME)
            if thresholds_path is not None:
                self.thresholds = self.read_class_thresholds(thresholds_path=thresholds_path, logit_temperature=1.0)

        # Frame selector: the decoding of its Triton ensembles, with the thresholds of the evaluation (None for the
        # other tasks)
        self.decoding_settings = load_decoding_settings(experiment_folder=self.run_folder, iteration=self.iteration,
                                                        inference_model=self.inference_model,
                                                        use_averaged_weights=self.use_averaged_weights)

    def read_class_thresholds(self, thresholds_path: Path, logit_temperature: float) -> Dict[str, Any]:
        """
        Reads the class thresholds of the evaluation of the checkpoint of a classifier or sequence model (the
        'class_thresholds.json' of the evaluation, or the thresholds saved from the temperature explorer), the
        probability from which every class reaches the target precision, null for a class that never reaches it.

        Args:
            thresholds_path (Path): The thresholds file, its classes listed in class index order.
            logit_temperature (float): The logit temperature the thresholds were found at, 1 for the evaluation.

        Returns:
            Dict[str, Any]: The 'file', 'logit_temperature', 'target_precision' and 'classes' (one threshold or None
                per class, in class index order).

        Raises:
            ValueError: If the file does not list the classes of the run in their order.
        """
        thresholds = json.loads(s=thresholds_path.read_text())
        class_entries = list(thresholds["classes"].items())
        if [class_name for class_name, _ in class_entries] != self.class_names:
            raise ValueError(f"{thresholds_path} lists the classes {[name for name, _ in class_entries]}, the run "
                             f"{self.run_folder.name} has {self.class_names}.")
        return {"file": str(thresholds_path), "logit_temperature": logit_temperature,
                "target_precision": thresholds["target_precision"],
                "classes": [None if class_threshold is None else float(class_threshold["threshold"])
                            for _, class_threshold in class_entries]}

    def describe_model(self) -> Dict[str, Any]:
        """
        Describes the loaded model for the page: its run, checkpoint and weights, its task and input, its classes
        and the thresholds the page offers or shows.

        Returns:
            Dict[str, Any]: The description, JSON-able.
        """
        description = {"task": self.task, "run_folder": str(self.run_folder), "run_name": self.run_folder.name,
                       "iteration": self.iteration, "checkpoint_path": str(self.checkpoint_path),
                       "use_averaged_weights": self.use_averaged_weights, "image_size": self.image_size,
                       "keep_ratio": self.keep_ratio, "class_names": self.class_names,
                       "input_names": TASK_INPUT_NAMES[self.task], "sequence_task": self.task in SEQUENCE_TASKS,
                       "load_seconds": self.load_seconds, "thresholds": self.thresholds,
                       "maximum_images": MAXIMUM_SEQUENCES_PER_REQUEST if self.task in SEQUENCE_TASKS
                       else MAXIMUM_IMAGES_PER_REQUEST}
        if self.task in SEQUENCE_TASKS:
            description["maximum_sequence_length"] = self.inference_model.maximum_sequence_length
        if self.task == "classification":
            description["output_mode"] = self.inference_model.output_mode
        if self.task in THRESHOLD_TASKS:
            description["score_threshold"] = {"configured": self.configured_score_threshold,
                                              "minimum": self.minimum_score if self.task != "keypoint_detection"
                                              else 0.0}
        if self.task == "instance_segmentation":
            description["mask_threshold"] = self.mask_threshold
        if self.task == "keypoint_detection":
            description["grouping"] = {"keypoint_threshold": self.keypoint_threshold,
                                       "tag_threshold": self.tag_threshold}
        if self.task == "self_supervised":
            description["representation_size"] = self.inference_model.representation_size
        if self.decoding_settings is not None:
            description["decoding"] = {"decoding": self.decoding_settings["decoding"],
                                       "frames_per_class": self.decoding_settings["frames_per_class"]}
        return description

    def read_test_split(self) -> Dict[str, Any]:
        """
        Reads the test split of the run from its data record (data.json), once per session: the folder of its images
        and their names, grouped by sequence (the first folder of their name) for the sequence tasks, and by member
        (the second folder) for the pairs of the comparison.

        Returns:
            Dict[str, Any]: 'image_folder' and 'samples', each a {'name', 'members'} with the image paths of every
                member (one member for the image tasks and the sequences, two for the pairs).

        Raises:
            ValueError: If the run records no test split.
            FileNotFoundError: If the image folder of the test split no longer exists.
        """
        if self.test_split is not None:
            return self.test_split
        data_record = json.loads(s=(self.run_folder / "data.json").read_text())
        if data_record["splits"]["test"] is None:
            raise ValueError(f"The run {self.run_folder.name} records no test split in its data.json.")
        test_record = data_record["splits"]["test"]
        image_folder = Path(test_record["data_folder"]) / SPLIT_IMAGE_FOLDER_NAME
        if not image_folder.is_dir():
            raise FileNotFoundError(f"The image folder of the test split recorded in the data.json of the run, "
                                    f"{image_folder}, does not exist.")

        # One sample per image, or per sequence and pair, the frames in the order of the record
        samples: Dict[str, Dict[str, List[Path]]] = {}
        for image_name in test_record["images"]:
            name_parts = Path(image_name).parts
            if self.task not in SEQUENCE_TASKS:
                samples[image_name] = {"": [image_folder / image_name]}
                continue
            member_name = name_parts[1] if self.task == "sequence_comparison" else ""
            samples.setdefault(name_parts[0], {}).setdefault(member_name, []).append(image_folder / image_name)
        member_order = PAIR_MEMBERS if self.task == "sequence_comparison" else [""]
        self.test_split = {"image_folder": str(image_folder),
                           "samples": [{"name": name, "members": [members[member] for member in member_order]}
                                       for name, members in samples.items()]}
        return self.test_split

    def build_folder_sequence(self, folder: Path, name: str) -> Dict[str, Any]:
        """
        Turns a folder of frames into one sample of a sequence task: its images in name order as one sequence, or for
        the comparison the images of its 'before' and 'after' subfolders, or the first and second halves of its images
        as load_inference_inputs splits them.

        Args:
            folder (Path): The folder of the frames.
            name (str): The name of the sample on the page.

        Returns:
            Dict[str, Any]: The sample, 'name' and the image paths of its 'members'.
        """
        if self.task == "sequence_comparison" and all((folder / member).is_dir() for member in PAIR_MEMBERS):
            return {"name": name, "members": [get_image_paths(folder=folder / member) for member in PAIR_MEMBERS]}
        frames = get_image_paths(folder=folder)
        return {"name": name, "members": self.split_members(frames=frames)}

    def split_members(self, frames: List[Path]) -> List[List[Path]]:
        """
        Splits the frames of one sample into the members of the task, as load_inference_inputs does: the whole list
        for the sequence tasks, the first half (rounded up) and the second half for the comparison.

        Args:
            frames (List[Path]): The frame paths, in order.

        Returns:
            List[List[Path]]: The frames of every member.

        Raises:
            ValueError: If there are fewer frames than members.
        """
        number_members = len(TASK_INPUT_NAMES[self.task])
        if len(frames) < number_members:
            raise ValueError(f"The {self.task} task needs at least {number_members} images, got {len(frames)}.")
        member_length = (len(frames) + number_members - 1) // number_members
        return [frames[member_start:member_start + member_length]
                for member_start in range(0, len(frames), member_length)]

    def resolve_samples(self, source: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Turns the source of a request into the samples the model runs on, each with its name on the page and the image
        paths of its members: the uploaded files (written by the panel, one image each, or all of them one sequence
        for the sequence tasks), the images of a folder (one sequence per subfolder for the sequence tasks when the
        folder holds no image), or random samples of the test split of the run.

        Args:
            source (Dict[str, Any]): The 'kind' ('files', 'folder' or 'test_split') with its 'files' (each 'path'
                and 'name', in the order of the names), its 'folder', 'maximum_count' and 'search_subfolders', or its
                'count' and 'seed'.

        Returns:
            List[Dict[str, Any]]: The samples, 'name' and 'members'.

        Raises:
            ValueError: If the source is unknown or gives no sample.
        """
        sequence_task = self.task in SEQUENCE_TASKS
        maximum_count = MAXIMUM_SEQUENCES_PER_REQUEST if sequence_task else MAXIMUM_IMAGES_PER_REQUEST

        # Files uploaded from the page, in the order of their names
        if source["kind"] == "files":
            if sequence_task:
                frames = [Path(uploaded_file["path"]) for uploaded_file in source["files"]]
                return [{"name": f"{len(frames)} uploaded frames", "members": self.split_members(frames=frames)}]
            return [{"name": uploaded_file["name"], "members": [[Path(uploaded_file["path"])]]}
                    for uploaded_file in source["files"][:MAXIMUM_IMAGES_PER_REQUEST]]

        # Images of a folder of the machine, the first ones in name order
        if source["kind"] == "folder":
            folder = Path(source["folder"])
            requested_count = min(int(source["maximum_count"]), maximum_count)
            if not sequence_task:
                paths = get_image_paths(folder=folder, search_subfolders=bool(source["search_subfolders"]))
                return [{"name": str(path.relative_to(folder)), "members": [[path]]}
                        for path in paths[:requested_count]]
            if get_image_paths_or_none(folder=folder) is not None or \
                    all((folder / member).is_dir() for member in PAIR_MEMBERS):
                return [self.build_folder_sequence(folder=folder, name=folder.name)]
            subfolders = sorted(path for path in folder.iterdir() if path.is_dir())[:requested_count]
            if not subfolders:
                raise ValueError(f"The folder {folder} holds neither images nor sequence folders.")
            return [self.build_folder_sequence(folder=subfolder, name=subfolder.name) for subfolder in subfolders]

        # Random samples of the test split, drawn again with another seed
        if source["kind"] == "test_split":
            test_samples = self.read_test_split()["samples"]
            requested_count = min(int(source["count"]), maximum_count, len(test_samples))
            random_generator = np.random.default_rng(seed=int(source["seed"]))
            sample_indices = sorted(random_generator.choice(a=len(test_samples), size=requested_count,
                                                            replace=False).tolist())
            return [test_samples[sample_index] for sample_index in sample_indices]
        raise ValueError(f"Unknown source kind {source['kind']!r}, expected files, folder or test_split.")

    def prepare_image(self, image_path: Path) -> Dict[str, Any]:
        """
        Reads an image and preprocesses it like load_inference_inputs (preprocess_image to the square network input,
        compute_image_window giving the part holding the image), with its drawn version at the display size.

        Args:
            image_path (Path): The image file.

        Returns:
            Dict[str, Any]: The 'original_size' (height, width), the float32 [3, S, S] 'network_image', the [4]
                'image_window' and the uint8 'display_image'.
        """
        original_image = read_image(image_path=image_path)
        image_height, image_width = original_image.shape[:2]
        network_image = preprocess_image(image=original_image, image_size=self.image_size, keep_ratio=self.keep_ratio)
        image_window = compute_image_window(image_height=image_height, image_width=image_width,
                                            image_size=self.image_size, keep_ratio=self.keep_ratio)
        display_height, display_width = compute_display_size(image_height=image_height, image_width=image_width)
        display_image = cv2.resize(src=original_image, dsize=(display_width, display_height),
                                   interpolation=cv2.INTER_AREA if display_width < image_width else cv2.INTER_LINEAR)
        return {"original_size": (image_height, image_width),
                "network_image": network_image.transpose(2, 0, 1).astype(np.float32), "image_window": image_window,
                "display_image": display_image}

    def predict(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Answers a prediction request (build_result), the folder of a request that fails (with the images uploaded for
        it) deleted, since no kept result holds it.

        Args:
            request (Dict[str, Any]): The 'result_identifier', the 'result_folder', the 'source' (resolve_samples)
                and the 'drawing' settings ('score_threshold', 'use_class_thresholds').

        Returns:
            Dict[str, Any]: The result (describe_result).
        """
        try:
            return self.build_result(request=request)
        except Exception:
            shutil.rmtree(path=request["result_folder"], ignore_errors=True)
            raise

    def build_result(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs a prediction request: the samples of its source run through the model one at a time, decoded and drawn
        into the result folder, the similarity of the representations of the self-supervised task computed between
        them, and the result kept for its redrawing (the oldest one deleted beyond KEPT_RESULT_COUNT).

        Args:
            request (Dict[str, Any]): The 'result_identifier', the 'result_folder', the 'source' and the 'drawing'.

        Returns:
            Dict[str, Any]: The 'result_identifier', the 'items' and, for the self-supervised task, the 'similarity'
                of every pair of samples (describe_result).

        Raises:
            ValueError: If the source gives no image.
        """
        samples = self.resolve_samples(source=request["source"])
        if not samples:
            raise ValueError("The source gives no image.")
        result_folder = Path(request["result_folder"])
        result_folder.mkdir(parents=True, exist_ok=True)

        # Every sample run alone, as a deployed model receives it, with its milliseconds
        items = []
        for sample_index, sample in enumerate(samples):
            if self.task in SEQUENCE_TASKS:
                item = self.predict_sequence(members=sample["members"])
            else:
                item = self.predict_image(image_path=sample["members"][0][0])
            item.update({"index": sample_index, "name": sample["name"],
                         "source_paths": [str(path) for member in sample["members"] for path in member],
                         "version": 0})
            items.append(item)

        # Cosine similarity of the L2 normalized representations of every pair of samples
        result = {"result_identifier": request["result_identifier"], "result_folder": result_folder, "items": items,
                  "drawing": request["drawing"]}
        if self.task == "self_supervised":
            representations = np.stack([item["representation"] for item in items])
            result["similarity"] = (representations @ representations.T).tolist()
            self.describe_nearest_samples(items=items, similarity=np.array(result["similarity"]))

        # Drawn images of the samples, then the result kept, the oldest result deleted with its folder
        for item in items:
            self.draw_item(item=item, drawing=request["drawing"], result_folder=result_folder)
        self.results[request["result_identifier"]] = result
        while len(self.results) > KEPT_RESULT_COUNT:
            oldest_identifier = next(iter(self.results))
            shutil.rmtree(path=self.results.pop(oldest_identifier)["result_folder"], ignore_errors=True)
        return self.describe_result(result=result)

    def describe_nearest_samples(self, items: List[Dict[str, Any]], similarity: np.ndarray) -> None:
        """
        Names, for the representation of every sample of a self-supervised request, the most similar other sample of
        the request and their cosine similarity, written in its caption and on the page.

        Args:
            items (List[Dict[str, Any]]): The items of the request, their 'prediction' completed in place.
            similarity (np.ndarray): The [N, N] cosine similarity of the representations.
        """
        for item_index, item in enumerate(items):
            if len(items) < 2:
                item["prediction"]["nearest"] = None
                continue
            other_similarities = similarity[item_index].copy()
            other_similarities[item_index] = -np.inf
            nearest_index = int(np.argmax(other_similarities))
            item["prediction"]["nearest"] = {"name": items[nearest_index]["name"],
                                             "cosine_similarity": float(other_similarities[nearest_index])}

    def predict_image(self, image_path: Path) -> Dict[str, Any]:
        """
        Runs the model on one image of an image task and decodes its outputs for the task, the milliseconds of the
        preprocessing and of the model (the transfers to and from the GPU included) measured.

        Args:
            image_path (Path): The image file.

        Returns:
            Dict[str, Any]: The item: its prepared image, 'timing', 'original_size', the decoded 'prediction' and the
                arrays its drawing reads.
        """
        preprocessing_start = time.perf_counter()
        prepared_image = self.prepare_image(image_path=image_path)
        inputs = {"images": prepared_image["network_image"][None]}
        if IMAGE_WINDOWS_INPUT_NAME in TASK_INPUT_NAMES[self.task]:
            inputs[IMAGE_WINDOWS_INPUT_NAME] = prepared_image["image_window"][None]
        model_start = time.perf_counter()
        outputs = run_local_inference(inputs=inputs, inference_model=self.inference_model, decoding_settings=None)
        model_end = time.perf_counter()
        item = {"display_image": prepared_image["display_image"], "original_size": prepared_image["original_size"],
                "timing": {"preprocessing_milliseconds": 1000.0 * (model_start - preprocessing_start),
                           "model_milliseconds": 1000.0 * (model_end - model_start)}}

        # Outputs of the image of the batch of one, decoded for the task
        image_height, image_width = prepared_image["original_size"]
        if self.task in ["object_detection", "instance_segmentation"]:
            item.update(self.decode_detections(outputs=outputs, image_height=image_height, image_width=image_width))
        elif self.task == "keypoint_detection":
            item.update(self.decode_keypoints(outputs=outputs, image_height=image_height, image_width=image_width))
        elif self.task == "semantic_segmentation":
            item.update(self.decode_segmentation(outputs=outputs, image_height=image_height, image_width=image_width,
                                                 image_window=prepared_image["image_window"]))
        elif self.task == "self_supervised":
            representation = outputs[0][0].astype(np.float64)
            item["representation"] = representation
            item["prediction"] = {"representation_size": int(representation.shape[0]),
                                  "norm": float(np.linalg.norm(representation)),
                                  "first_values": [float(value) for value in representation[:8]]}
        else:
            item["prediction"] = self.decode_class_probabilities(probabilities=outputs[0][0])
        return item

    def decode_class_probabilities(self, probabilities: np.ndarray) -> Dict[str, Any]:
        """
        Decodes the class probabilities of an image, sequence or pair: its most probable classes with their threshold
        of the evaluation (None without thresholds, or for a class that never reaches the target precision) and
        whether they reach it, and for a multi-label classifier the classes reaching MULTI_LABEL_THRESHOLD, as its
        evaluation samples decide them.

        Args:
            probabilities (np.ndarray): The [K] class probabilities.

        Returns:
            Dict[str, Any]: 'top_classes' (class_index, class_name, probability, threshold, reaches_threshold) and,
                for a multi-label classifier, 'predicted_classes'.
        """
        top_classes = []
        for class_index in np.argsort(-probabilities, kind="stable")[:TOP_CLASS_COUNT].tolist():
            threshold = None if self.thresholds is None else self.thresholds["classes"][class_index]
            top_classes.append({"class_index": class_index, "class_name": self.class_names[class_index],
                                "probability": float(probabilities[class_index]), "threshold": threshold,
                                "reaches_threshold": None if threshold is None
                                else bool(probabilities[class_index] >= threshold)})
        prediction = {"top_classes": top_classes}
        if self.task == "classification" and self.inference_model.output_mode != "multi_class":
            prediction["predicted_classes"] = [
                {"class_index": class_index, "class_name": self.class_names[class_index],
                 "probability": float(probabilities[class_index])}
                for class_index in np.flatnonzero(probabilities >= MULTI_LABEL_THRESHOLD).tolist()]
        return prediction

    def decode_detections(self, outputs: List[np.ndarray], image_height: int, image_width: int) -> Dict[str, Any]:
        """
        Keeps the valid detections of a detector or instance segmenter (every detection from the minimum score of the
        session), their boxes mapped back from the network input to the original image (restore_boxes_to_original_image,
        the inverse of the letterbox the image window describes), with the M x M mask of every detection.

        Args:
            outputs (List[np.ndarray]): The boxes, scores, labels, numbers of detections (and masks) of the model.
            image_height (int): The height of the original image.
            image_width (int): The width of the original image.

        Returns:
            Dict[str, Any]: The 'boxes' [D, 4] in original image pixels, 'scores' [D], 'labels' [D] and 'masks'
                [D, M, M] (None for the detector).
        """
        number_detections = int(outputs[3].reshape(-1)[0])
        boxes = restore_boxes_to_original_image(bounding_boxes=outputs[0][0, :number_detections],
                                                image_width=image_width, image_height=image_height,
                                                image_size=self.image_size, keep_ratio=self.keep_ratio)
        return {"boxes": boxes, "scores": outputs[1][0, :number_detections].astype(np.float64),
                "labels": outputs[2][0, :number_detections].astype(np.int64),
                "masks": outputs[4][0, :number_detections] if self.task == "instance_segmentation" else None}

    def decode_keypoints(self, outputs: List[np.ndarray], image_height: int, image_width: int) -> Dict[str, Any]:
        """
        Groups the keypoint candidates of an image into objects with the grouping of the evaluation (every object
        kept, the page threshold filtering them when drawn), their keypoints mapped back to the original image, each
        keypoint restored as a box of no size by restore_boxes_to_original_image.

        Args:
            outputs (List[np.ndarray]): The candidate positions, scores and tags of the model.
            image_height (int): The height of the original image.
            image_width (int): The width of the original image.

        Returns:
            Dict[str, Any]: The 'labels' [D], 'scores' [D], 'keypoints' [D, K, 2] in continuous original image pixels
                (NaN for the keypoints not found) and 'keypoint_scores' [D, K] of the objects.
        """
        grouped_objects = group_keypoint_candidates(
            candidate_positions=outputs[0][0], candidate_scores=outputs[1][0], candidate_tags=outputs[2][0],
            channel_table=self.channel_table, keypoint_threshold=self.keypoint_threshold,
            tag_threshold=self.tag_threshold, object_score_threshold=0.0)
        keypoints = grouped_objects["keypoints"].astype(np.float64)
        flat_keypoints = keypoints.reshape(-1, 2)
        restored_keypoints = restore_boxes_to_original_image(
            bounding_boxes=np.concatenate([flat_keypoints, flat_keypoints], axis=1), image_width=image_width,
            image_height=image_height, image_size=self.image_size, keep_ratio=self.keep_ratio)[:, :2]
        return {"labels": grouped_objects["labels"], "scores": grouped_objects["scores"].astype(np.float64),
                "keypoints": restored_keypoints.reshape(keypoints.shape),
                "keypoint_scores": grouped_objects["keypoint_scores"]}

    def decode_segmentation(self, outputs: List[np.ndarray], image_height: int, image_width: int,
                            image_window: np.ndarray) -> Dict[str, Any]:
        """
        Restores the class map of a segmenter to the original image (restore_prediction_to_original_image, the padding
        cut off and the map resized with the nearest pixel centres) and measures the share of every class and the
        mean probability of the predicted class over the image.

        Args:
            outputs (List[np.ndarray]): The class map and class probabilities of the model.
            image_height (int): The height of the original image.
            image_width (int): The width of the original image.
            image_window (np.ndarray): The [4] window of the image in the network input.

        Returns:
            Dict[str, Any]: The [H, W] 'class_map' of the original image and the 'prediction' ('class_shares' of the
                painted classes, most present first, and the 'mean_confidence').
        """
        class_map = restore_prediction_to_original_image(prediction=torch.from_numpy(outputs[0][0]),
                                                         original_height=image_height, original_width=image_width,
                                                         keep_ratio=self.keep_ratio).numpy()
        pixel_counts = np.bincount(class_map.ravel(), minlength=len(self.class_names))
        left, top, right, bottom = [int(round(float(coordinate))) for coordinate in image_window]
        confidence = outputs[1][0].max(axis=0)[top:bottom, left:right]
        class_shares = [{"class_index": class_index, "class_name": self.class_names[class_index],
                         "share": float(pixel_counts[class_index] / class_map.size)}
                        for class_index in np.argsort(-pixel_counts, kind="stable").tolist()
                        if pixel_counts[class_index] > 0]
        return {"class_map": class_map,
                "prediction": {"class_shares": class_shares, "mean_confidence": float(confidence.mean())}}

    def predict_sequence(self, members: List[List[Path]]) -> Dict[str, Any]:
        """
        Runs the model on one sequence (or pair of sequences) of a sequence task: every frame preprocessed like the
        images, the members of the sample stacked as the inputs of the task, the frame selection decoded after the
        network like its Triton ensembles, and the frame thumbnails kept for the frame grids.

        Args:
            members (List[List[Path]]): The frame paths of every member (one, two for the comparison).

        Returns:
            Dict[str, Any]: The item: its 'thumbnails' of every member, 'timing', 'frame_counts', the decoded
                'prediction' and the per-frame arrays its drawing reads.

        Raises:
            ValueError: If the sample does not hold one member per input of the task, or a member is longer than the
                maximum sequence length of the training.
        """
        input_names = TASK_INPUT_NAMES[self.task]
        if len(members) != len(input_names):
            raise ValueError(f"The {self.task} task takes {len(input_names)} members, the sample gives {len(members)}.")
        maximum_sequence_length = self.inference_model.maximum_sequence_length
        if max(len(member) for member in members) > maximum_sequence_length:
            raise ValueError(f"A sequence of {max(len(member) for member in members)} frames is longer than the "
                             f"maximum sequence length of the training ({maximum_sequence_length}).")

        # Frames of every member preprocessed, with a thumbnail of every network input for the frame grids
        preprocessing_start = time.perf_counter()
        inputs, thumbnails = {}, []
        thumbnail_size = min(self.image_size, FRAME_THUMBNAIL_SIZE)
        for input_name, member in zip(input_names, members):
            frames = [self.prepare_frame(image_path=frame_path) for frame_path in member]
            inputs[input_name] = np.stack(frames)[None]
            thumbnails.append(np.stack([cv2.resize(src=frame.transpose(1, 2, 0).clip(min=0, max=255).astype(np.uint8),
                                                   dsize=(thumbnail_size, thumbnail_size),
                                                   interpolation=cv2.INTER_AREA) for frame in frames]))
        model_start = time.perf_counter()
        outputs = run_local_inference(inputs=inputs, inference_model=self.inference_model, decoding_settings=None)
        model_end = time.perf_counter()
        item = {"thumbnails": thumbnails, "frame_counts": [len(member) for member in members],
                "timing": {"preprocessing_milliseconds": 1000.0 * (model_start - preprocessing_start),
                           "model_milliseconds": 1000.0 * (model_end - model_start)}}

        # One prediction per sequence or pair, or per frame for the labeller and the selector
        probabilities = outputs[0][0]
        if self.task in ["sequence_classification", "sequence_comparison"]:
            item["prediction"] = self.decode_class_probabilities(probabilities=probabilities)
            return item
        frame_classes = probabilities.argmax(axis=1)
        item["frame_classes"] = frame_classes
        item["frame_probabilities"] = probabilities.max(axis=1)
        item["prediction"] = {"frames": [{"frame": frame_index, "class_name": self.class_names[int(class_index)],
                                          "probability": float(item["frame_probabilities"][frame_index])}
                                         for frame_index, class_index in enumerate(frame_classes.tolist())]}
        if self.task == "frame_selection":
            item["prediction"]["selections"] = self.decode_frame_selection(probabilities=probabilities)
        return item

    def prepare_frame(self, image_path: Path) -> np.ndarray:
        """
        Reads and preprocesses one frame of a sequence like load_inference_inputs, the float32 [3, S, S] network input.

        Args:
            image_path (Path): The frame file.

        Returns:
            np.ndarray: The float32 [3, S, S] BGR frame in [0, 255].
        """
        frame = preprocess_image(image=read_image(image_path=image_path), image_size=self.image_size,
                                 keep_ratio=self.keep_ratio)
        return frame.transpose(2, 0, 1).astype(np.float32)

    def decode_frame_selection(self, probabilities: np.ndarray) -> List[Dict[str, Any]]:
        """
        Decodes the frames chosen for every wanted class of a frame selector with run_frame_selection, the function of
        its Triton decoder, with the decoding settings of the run.

        Args:
            probabilities (np.ndarray): The [T, K] class probabilities of every frame.

        Returns:
            List[Dict[str, Any]]: One {'class_name', 'frames' (with 'frame', 'probability', 'low_confidence')} per
                wanted class, NO_FRAME slots left out.
        """
        selection = run_frame_selection(probabilities=probabilities, decoding_settings=self.decoding_settings)
        wanted_class_indices = get_wanted_class_indices(
            number_classes=probabilities.shape[1],
            unselected_class_index=self.decoding_settings["unselected_class_index"])
        selections = []
        for wanted_index, class_index in enumerate(wanted_class_indices):
            chosen_frames = [{"frame": int(frame), "probability": float(probability), "low_confidence": bool(low)}
                             for frame, probability, low in zip(selection["selected_frames"][wanted_index],
                                                                selection["selected_probabilities"][wanted_index],
                                                                selection["low_confidence"][wanted_index])
                             if int(frame) != NO_FRAME]
            selections.append({"class_name": self.class_names[class_index], "frames": chosen_frames})
        return selections

    def draw_item(self, item: Dict[str, Any], drawing: Dict[str, Any], result_folder: Path) -> None:
        """
        Draws the prediction of an item with the drawing of its task into a new PNG version of its image, the previous
        version deleted, with the milliseconds of the drawing.

        Args:
            item (Dict[str, Any]): The item, its 'image_path', 'version' and 'timing' updated in place.
            drawing (Dict[str, Any]): The 'score_threshold' and 'use_class_thresholds' of the page.
            result_folder (Path): The folder of the drawn images of the result.
        """
        drawing_start = time.perf_counter()
        if self.task in ["object_detection", "instance_segmentation"]:
            image = self.draw_detections(item=item, drawing=drawing)
        elif self.task == "keypoint_detection":
            image = self.draw_keypoints(item=item, drawing=drawing)
        elif self.task == "semantic_segmentation":
            image = self.draw_segmentation(item=item)
        elif self.task == "self_supervised":
            nearest = item["prediction"]["nearest"]
            nearest_text = "" if nearest is None else (f", nearest {nearest['name']} cosine "
                                                       f"{nearest['cosine_similarity']:.3f}")
            image = add_caption_bar(image=item["display_image"],
                                    caption=f"Representation of {item['prediction']['representation_size']} values, "
                                            f"norm {item['prediction']['norm']:.3f}{nearest_text}")
        elif self.task in SEQUENCE_TASKS:
            image = self.draw_sequence(item=item)
        else:
            image = self.draw_classes(image=item["display_image"], prediction=item["prediction"])

        # New version of the image file, so that the page reloads it, the previous one deleted
        previous_path = item.get("image_path")
        item["version"] += 1
        image_path = result_folder / f"{item['index']:03d}_v{item['version']}.png"
        cv2.imwrite(filename=str(image_path), img=image, params=[cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION_LEVEL])
        if previous_path is not None:
            Path(previous_path).unlink(missing_ok=True)
        item["image_path"] = str(image_path)
        item["image_size"] = [int(image.shape[1]), int(image.shape[0])]
        item["timing"]["drawing_milliseconds"] = 1000.0 * (time.perf_counter() - drawing_start)

    def draw_classes(self, image: np.ndarray, prediction: Dict[str, Any]) -> np.ndarray:
        """
        Captions an image (or a frame grid) with its most probable class and probability, in green when it reaches
        its threshold of the evaluation, in orange when it does not, in white without thresholds, or with the classes
        of a multi-label classifier.

        Args:
            image (np.ndarray): The [H, W, 3] uint8 BGR image.
            prediction (Dict[str, Any]): The decoded classes (decode_class_probabilities).

        Returns:
            np.ndarray: The captioned image.
        """
        if "predicted_classes" in prediction:
            caption = ", ".join(f"{predicted['class_name']} {predicted['probability']:.3f}"
                                for predicted in prediction["predicted_classes"]) or "no class reaches 0.5"
            return add_caption_bar(image=image, caption=caption, caption_colour=NEUTRAL_CAPTION_COLOUR)
        top_class = prediction["top_classes"][0]
        caption = f"{top_class['class_name']} {top_class['probability']:.3f}"
        caption_colour = NEUTRAL_CAPTION_COLOUR
        if self.thresholds is not None:
            if top_class["threshold"] is None:
                caption += " (no threshold reaches the target precision)"
                caption_colour = BELOW_THRESHOLD_COLOUR
            else:
                caption += f" (threshold {top_class['threshold']:.3f})"
                caption_colour = CORRECT_PREDICTION_COLOUR if top_class["reaches_threshold"] else \
                    BELOW_THRESHOLD_COLOUR
        return add_caption_bar(image=image, caption=caption, caption_colour=caption_colour)

    def find_kept_detections(self, item: Dict[str, Any], drawing: Dict[str, Any]) -> np.ndarray:
        """
        Gives the detections (or keypoint objects) drawn at the settings of the page: those reaching the threshold of
        their class in the evaluation, or the single score threshold of the page.

        Args:
            item (Dict[str, Any]): The item, with its 'scores' and 'labels'.
            drawing (Dict[str, Any]): The 'score_threshold' and 'use_class_thresholds' of the page.

        Returns:
            np.ndarray: The [D] flags of the kept detections.
        """
        if drawing["use_class_thresholds"] and self.task != "keypoint_detection":
            class_thresholds = np.array([self.configured_score_threshold] + [
                class_record["score_threshold"] for class_record in self.thresholds["classes"]])
            return item["scores"] >= class_thresholds[item["labels"]]
        return item["scores"] >= float(drawing["score_threshold"])

    def draw_detections(self, item: Dict[str, Any], drawing: Dict[str, Any]) -> np.ndarray:
        """
        Draws the kept detections of an image on its display version as the detection sample images do: the masks of
        the instance segmentation pasted into their boxes and painted in the colour of their class
        (overlay_instance_masks), the boxes captioned with their class and score (add_bounding_boxes), a legend bar of
        the classes drawn and a caption bar counting the detections, and lists every detection for the page.

        Args:
            item (Dict[str, Any]): The item, with its decoded detections, its 'prediction' updated in place.
            drawing (Dict[str, Any]): The 'score_threshold' and 'use_class_thresholds' of the page.

        Returns:
            np.ndarray: The drawn image.
        """
        image = item["display_image"].copy()
        display_height, display_width = image.shape[:2]
        image_height, image_width = item["original_size"]
        kept = self.find_kept_detections(item=item, drawing=drawing)
        display_boxes = item["boxes"] * np.array([display_width / image_width, display_height / image_height] * 2)
        kept_boxes, kept_labels, kept_scores = display_boxes[kept], item["labels"][kept], item["scores"][kept]

        # Masks of the kept detections pasted into their boxes at the display size, a few at a time, painted first
        if item["masks"] is not None and kept.any():
            kept_masks = torch.from_numpy(item["masks"][kept].astype(np.float32))
            kept_box_tensor = torch.from_numpy(kept_boxes)
            binary_masks = np.concatenate([
                (paste_instance_masks(masks=kept_masks[chunk_start:chunk_start + MASK_PASTE_CHUNK_SIZE],
                                      boxes=kept_box_tensor[chunk_start:chunk_start + MASK_PASTE_CHUNK_SIZE],
                                      image_height=display_height, image_width=display_width)
                 >= self.mask_threshold).numpy() for chunk_start in range(0, len(kept_masks), MASK_PASTE_CHUNK_SIZE)])
            image = overlay_instance_masks(image=image, instance_masks=binary_masks, labels=kept_labels,
                                           class_colours=self.class_colours)

        # Boxes of every class in its colour, captioned with their class and score
        drawn_class_indices = sorted(set(kept_labels.tolist()))
        for class_index in drawn_class_indices:
            class_mask = kept_labels == class_index
            add_bounding_boxes(bounding_boxes=kept_boxes[class_mask], image=image,
                               input_image_size=max(display_height, display_width),
                               color=tuple(int(component) for component in self.class_colours[class_index]),
                               captions=[f"{self.class_names[class_index]} {score:.2f}"
                                         for score in kept_scores[class_mask].tolist()])

        # Legend of the classes drawn and caption of the threshold used
        legend_bar = draw_legend_bar(width=display_width, legend_entries=[
            (self.class_names[class_index], tuple(self.class_colours[class_index].tolist()))
            for class_index in drawn_class_indices])
        threshold_text = "the class thresholds of the evaluation" if drawing["use_class_thresholds"] else \
            f"score >= {float(drawing['score_threshold']):.2f}"
        item["prediction"] = {"kept_count": int(kept.sum()), "returned_count": int(kept.shape[0]),
                              "detections": [{"class_name": self.class_names[int(label)], "score": float(score),
                                              "box": [round(float(coordinate), 1) for coordinate in box],
                                              "kept": bool(kept_flag)}
                                             for label, score, box, kept_flag in zip(item["labels"], item["scores"],
                                                                                     item["boxes"], kept)]}
        return add_caption_bar(image=np.concatenate([image, legend_bar], axis=0),
                               caption=f"{int(kept.sum())} detections at {threshold_text}")

    def draw_keypoints(self, item: Dict[str, Any], drawing: Dict[str, Any]) -> np.ndarray:
        """
        Draws the kept keypoint objects of an image on its display version as the keypoint sample images do
        (draw_keypoint_objects: the skeleton in the colour of the class, the keypoints coloured by their side), with
        a legend of the sides and classes and a caption counting the objects, and lists every object for the page.

        Args:
            item (Dict[str, Any]): The item, with its grouped objects, its 'prediction' updated in place.
            drawing (Dict[str, Any]): The 'score_threshold' of the page.

        Returns:
            np.ndarray: The drawn image.
        """
        image = item["display_image"]
        display_height, display_width = image.shape[:2]
        image_height, image_width = item["original_size"]
        kept = self.find_kept_detections(item=item, drawing=drawing)
        display_keypoints = item["keypoints"] * np.array([display_width / image_width, display_height / image_height])
        kept_labels, kept_scores = item["labels"][kept], item["scores"][kept]
        drawn_image = draw_keypoint_objects(
            image=image, keypoints=display_keypoints[kept], visibilities=None, labels=kept_labels,
            keypoint_categories=self.keypoint_categories, class_colours=self.class_colours,
            captions=[f"{self.class_names[label]} {score:.2f}" for label, score in zip(kept_labels.tolist(),
                                                                                         kept_scores.tolist())])

        # Legend of the keypoint sides of the drawn classes, then of the classes
        drawn_class_indices = sorted(set(kept_labels.tolist()))
        drawn_sides = {find_keypoint_side(keypoint_name=keypoint_name) for class_index in drawn_class_indices
                       for keypoint_name in self.keypoint_categories[class_index]["keypoints"]}
        legend_entries = [(side_name, side_colour) for side_name, side_colour in KEYPOINT_SIDE_COLOURS.items()
                          if side_name in drawn_sides]
        legend_entries += [(self.class_names[class_index], tuple(self.class_colours[class_index].tolist()))
                           for class_index in drawn_class_indices]
        legend_bar = draw_legend_bar(width=display_width, legend_entries=legend_entries)

        # Objects listed with their found keypoints
        objects = []
        for label, score, object_keypoints, kept_flag in zip(item["labels"].tolist(), item["scores"].tolist(),
                                                             item["keypoints"], kept.tolist()):
            keypoint_names = self.keypoint_categories[label]["keypoints"]
            found_keypoints = [{"name": keypoint_name, "x": convert_to_json_number(value=keypoint[0]),
                                "y": convert_to_json_number(value=keypoint[1])}
                               for keypoint_name, keypoint in zip(keypoint_names, object_keypoints)
                               if np.isfinite(keypoint).all()]
            objects.append({"class_name": self.class_names[label], "score": float(score), "kept": bool(kept_flag),
                            "keypoint_count": len(keypoint_names), "keypoints": found_keypoints})
        item["prediction"] = {"kept_count": int(kept.sum()), "returned_count": int(kept.shape[0]),
                              "objects": objects}
        return add_caption_bar(image=np.concatenate([drawn_image, legend_bar], axis=0),
                               caption=f"{int(kept.sum())} objects at score >= "
                                       f"{float(drawing['score_threshold']):.2f}")

    def draw_segmentation(self, item: Dict[str, Any]) -> np.ndarray:
        """
        Paints the class map of an image over its display version as the segmentation sample images do
        (overlay_segmentation_mask), with a legend bar of the painted classes and a caption of their number.

        Args:
            item (Dict[str, Any]): The item, with its restored 'class_map'.

        Returns:
            np.ndarray: The drawn image.
        """
        image = item["display_image"]
        display_height, display_width = image.shape[:2]
        display_class_map = cv2.resize(src=item["class_map"].astype(np.int32), dsize=(display_width, display_height),
                                       interpolation=cv2.INTER_NEAREST_EXACT)
        painted_image = overlay_segmentation_mask(image=image, class_map=display_class_map,
                                                  class_colours=self.class_colours)
        painted_indices = [class_share["class_index"] for class_share in item["prediction"]["class_shares"]
                           if class_share["class_index"] > 0]
        legend_bar = draw_legend_bar(width=display_width, legend_entries=[
            (self.class_names[class_index], tuple(self.class_colours[class_index].tolist()))
            for class_index in painted_indices])
        return add_caption_bar(image=np.concatenate([painted_image, legend_bar], axis=0),
                               caption=f"{len(painted_indices)} classes painted, mean confidence "
                                       f"{item['prediction']['mean_confidence']:.3f}")

    def draw_sequence(self, item: Dict[str, Any]) -> np.ndarray:
        """
        Lays out the frames of a sequence (or of the two members of a pair, the before member above the after member)
        on frame grids as the sequence sample images do (build_frame_grid), every frame captioned with its class and
        probability for the labeller and the selector (the chosen frames of the selector marked with '*'), under a
        caption of the prediction of the sequence or pair.

        Args:
            item (Dict[str, Any]): The item, with its 'thumbnails' and decoded prediction.

        Returns:
            np.ndarray: The drawn image.
        """
        # Captions of the frames: their class for the labeller and the selector, the chosen frames of the selector
        # marked
        frame_captions = None
        if "frame_classes" in item:
            chosen_frames = {chosen["frame"] for selection in item["prediction"].get("selections", [])
                             for chosen in selection["frames"]}
            frame_captions = [("* " if frame_index in chosen_frames else "") +
                              f"{self.class_names[int(class_index)]} {item['frame_probabilities'][frame_index]:.2f}"
                              for frame_index, class_index in enumerate(item["frame_classes"].tolist())]

        # One frame grid per member, the members of a pair named above their grid
        grids = []
        for member_index, thumbnails in enumerate(item["thumbnails"]):
            frames = torch.from_numpy(thumbnails).permute(0, 3, 1, 2)
            grid = convert_image_to_array(image=build_frame_grid(
                frames=frames, sequence_mask=torch.ones(size=(frames.shape[0],), dtype=torch.bool),
                frame_captions=frame_captions, number_columns=min(FRAME_GRID_COLUMNS, frames.shape[0])))
            if self.task == "sequence_comparison":
                grid = add_caption_bar(image=grid, caption=f"{PAIR_MEMBERS[member_index].capitalize()}: "
                                                           f"{thumbnails.shape[0]} frames")
            grids.append(grid)
        image = stack_drawing_parts(parts=grids)

        # Caption of the sequence or pair, or of the frame classes
        if "top_classes" in item["prediction"]:
            return self.draw_classes(image=image, prediction=item["prediction"])
        class_counts: Dict[str, int] = {}
        for frame in item["prediction"]["frames"]:
            class_counts[frame["class_name"]] = class_counts.get(frame["class_name"], 0) + 1
        caption = ", ".join(f"{class_name} x{count}" for class_name, count in
                            sorted(class_counts.items(), key=lambda entry: -entry[1]))
        if self.task == "frame_selection":
            caption = "* chosen frames; " + caption
        return add_caption_bar(image=image, caption=caption)

    def redraw(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Draws the items of a kept result again at other settings of the page (a detection, instance segmentation or
        keypoint result at another score threshold, or at the class thresholds of the evaluation), without running
        the model again.

        Args:
            request (Dict[str, Any]): The 'result_identifier' and the 'drawing' settings.

        Returns:
            Dict[str, Any]: The result (describe_result) with its new images.

        Raises:
            ValueError: If the result is no longer kept, or the task draws no threshold.
        """
        if self.task not in THRESHOLD_TASKS:
            raise ValueError(f"The {self.task} task has no score threshold to redraw at.")
        if request["result_identifier"] not in self.results:
            raise ValueError(f"The result {request['result_identifier']} is no longer kept (the last "
                             f"{KEPT_RESULT_COUNT} are): run the images again.")
        result = self.results[request["result_identifier"]]
        result["drawing"] = request["drawing"]
        for item in result["items"]:
            self.draw_item(item=item, drawing=request["drawing"], result_folder=result["result_folder"])
        return self.describe_result(result=result)

    def describe_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Gives the JSON answer of a result: every item with its name, source images, drawn image, size, milliseconds
        and decoded prediction, the arrays kept for the redrawing left out, with the mean milliseconds of the model.

        Args:
            result (Dict[str, Any]): The kept result.

        Returns:
            Dict[str, Any]: The 'result_identifier', 'task', 'drawing', 'items', 'mean_model_milliseconds' and, for
                the self-supervised task, 'similarity'.
        """
        items = [{"index": item["index"], "name": item["name"], "source_paths": item["source_paths"],
                  "image_path": item["image_path"], "image_size": item["image_size"],
                  "original_size": None if "original_size" not in item else [int(item["original_size"][1]),
                                                                             int(item["original_size"][0])],
                  "frame_counts": item.get("frame_counts"), "timing": item["timing"],
                  "prediction": item["prediction"]} for item in result["items"]]
        model_milliseconds = [item["timing"]["model_milliseconds"] for item in result["items"]]
        description = {"result_identifier": result["result_identifier"], "task": self.task,
                       "drawing": result["drawing"], "items": items,
                       "mean_model_milliseconds": float(np.mean(model_milliseconds))}
        if "similarity" in result:
            description["similarity"] = result["similarity"]
        return description


def get_image_paths_or_none(folder: Path) -> Optional[List[Path]]:
    """
    Lists the images of a folder with get_image_paths, None when it holds none, so that a folder of sequence
    subfolders is told apart from a folder of frames.

    Args:
        folder (Path): The folder.

    Returns:
        Optional[List[Path]]: The sorted image paths, None without image.
    """
    try:
        return get_image_paths(folder=folder)
    except FileNotFoundError:
        return None


def answer_requests(worker: InferenceWorker, protocol_output: TextIO) -> None:
    """
    Answers the requests of the panel one after the other until the standard input closes (the session stopped, or
    the panel ended): every line a JSON request with its 'request_identifier' and 'command' ('predict' or 'redraw'),
    every answer a JSON line with the same identifier, an error of one request answered with its message and
    traceback without ending the worker.

    Args:
        worker (InferenceWorker): The loaded worker.
        protocol_output (TextIO): The protocol output.
    """
    for line in sys.stdin:
        request = json.loads(s=line)
        try:
            if request["command"] == "predict":
                answer = worker.predict(request=request)
            elif request["command"] == "redraw":
                answer = worker.redraw(request=request)
            else:
                raise ValueError(f"Unknown command {request['command']!r}, expected predict or redraw.")
            write_message(protocol_output=protocol_output, message={
                "request_identifier": request["request_identifier"], "status": "ok", "answer": answer})
        except Exception as error:
            error_text = "".join(traceback.format_exception(error))
            print(f"Request {request['request_identifier']} failed:\n{error_text}", file=sys.stderr, flush=True)
            write_message(protocol_output=protocol_output, message={
                "request_identifier": request["request_identifier"], "status": "error",
                "message": remove_terminal_codes(text=f"{type(error).__name__}: {error}"),
                "traceback": remove_terminal_codes(text=error_text)})


def parse_worker_arguments(arguments: List[str]) -> argparse.Namespace:
    """
    Reads the run, checkpoint and weights of the session from the command line written by inference_sessions.py.

    Args:
        arguments (List[str]): The command line arguments, without the script name.

    Returns:
        argparse.Namespace: 'run_folder', 'iteration' (None for the last checkpoint) and 'use_averaged_weights'.
    """
    parser = argparse.ArgumentParser(
        prog="python -m vision_training.control_panel.inference_worker",
        description="Inference worker of an inference session of the control panel: loads a trained run once and "
                    "answers JSON line requests on its standard input. Started by the panel, not by hand.")
    parser.add_argument("--run_folder", type=Path, required=True, help="Run folder of the session.")
    parser.add_argument("--iteration", type=int, default=None,
                        help="Checkpoint iteration (default: the last saved checkpoint).")
    parser.add_argument("--use_averaged_weights", action="store_true",
                        help="Loads the moving average of the weights stored in the checkpoint.")
    return parser.parse_args(args=arguments)


def main() -> None:
    """
    Starts the worker of a session: the standard output kept for the answers and everything else printed sent to the
    standard error (the log of the session), the model loaded and its description sent as the first line ('ready'),
    or the error of the loading sent ('failed') before the worker exits with code 1, then the requests answered.
    """
    worker_arguments = parse_worker_arguments(arguments=sys.argv[1:])

    # The original standard output carries the answers only, the prints of the repository going to the log
    protocol_output = os.fdopen(os.dup(sys.stdout.fileno()), mode="w", buffering=1)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    # Model loaded once, its failure (a configuration that cannot be read stops the loader with SystemExit) answered
    try:
        worker = InferenceWorker(run_folder=worker_arguments.run_folder, iteration=worker_arguments.iteration,
                                 use_averaged_weights=worker_arguments.use_averaged_weights)
    except (Exception, SystemExit) as error:
        error_text = "".join(traceback.format_exception(error))
        print(f"The model cannot be loaded:\n{error_text}", file=sys.stderr, flush=True)
        message = f"{type(error).__name__}: {error}" if not isinstance(error, SystemExit) else \
            "The configuration of the run cannot be loaded (its problems are in the log of the session)."
        write_message(protocol_output=protocol_output, message={
            "event": "failed", "message": remove_terminal_codes(text=message),
            "traceback": remove_terminal_codes(text=error_text)})
        sys.exit(1)
    print(f"Model of {worker.run_folder.name} loaded in {worker.load_seconds:.1f} seconds (iteration "
          f"{worker.iteration}).", file=sys.stderr, flush=True)
    write_message(protocol_output=protocol_output, message={"event": "ready", "model": worker.describe_model()})
    answer_requests(worker=worker, protocol_output=protocol_output)


if __name__ == "__main__":
    main()
