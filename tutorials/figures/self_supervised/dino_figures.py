"""
DINO figures of the self-supervised series of the tutorial videos (chapters 4 to 6), made by
tutorials/figures/self_supervised/figures.py without any trained run, from the code of the repository and the DINO
launch file of tutorial_sources.yaml (repository file self_supervised_dino_configuration): the sizes of a training
step (views, tokens, parameters), the two global views and the local views of the star as a training step draws them,
the token masks of a batch of global views, a made-up batch of teacher scores before and after the Sinkhorn-Knopp
normalization, two made-up batches of image tokens with their KoLeo loss, the teacher temperature and the weights of
the Gram anchoring along the iterations, the weights of the losses, the panels printed at launch, a made-up final map
whose patch similarities drift from those of its Gram teacher, and the patch similarity row of the star for the
untrained model of the launch file. The facts are named dino.*; the curves of a trained DINO run join them once such
a run is listed in tutorial_sources.yaml.
"""

import math
import random

import cv2
import numpy as np
import torch

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from tutorial_builder.figure_context import read_thread_count
from tutorial_builder.layout import CARD_COLOUR, NAMED_COLOURS
from tutorials.figures.figure_utilities import find_repository_file, round_fact
from tutorials.figures.foundations.listings import capture_printed_text
from tutorials.figures.object_detection.proposal_selection import make_axis_ticks
from tutorials.figures.self_supervised.ssl_sources import find_sample, read_images, read_test_samples
from tutorials.figures.self_supervised.view_figures import write_image
from vision_training.configuration_processing.configuration_loader import load_configuration
from vision_training.data.augmentations import MULTI_CROP_GLOBAL_AREA_RANGE, NUMBER_VIEWS, DataAugmenter
from vision_training.data.token_masks import MASK_RATIO_RANGE, MASKED_VIEW_PROBABILITY, draw_token_masks
from vision_training.losses.self_supervised_losses import (compute_gram_loss, compute_koleo_loss,
                                                           compute_patch_similarities,
                                                           compute_sinkhorn_knopp_targets)
from vision_training.models.self_supervised.self_supervised_model import SelfSupervisedModel
from vision_training.trainers.dino_schedules import (GRAM_WEIGHT_RAMP_ITERATIONS, TEACHER_TEMPERATURE_RANGE,
                                                     compute_dino_loss_weights, compute_ramped_weight,
                                                     compute_teacher_temperature, count_gram_teacher_updates)
from vision_training.trainers.self_supervised_trainer import METHOD_TRACKED_METRICS, SelfSupervisedTrainer
from vision_training.utilities.tensor_utilities import fork_random_state

# Name of the DINO launch file under 'repository_files' of tutorial_sources.yaml
DINO_CONFIGURATION_KEY = "self_supervised_dino_configuration"

# Test image whose views and patch similarities the figures draw: the star of the sample images of the series
STAR_SAMPLE_NAME = "test_000000.png"

# Seeds of the draws of the figures, so that a build draws the views, masks, scores and weights of the previous one
VIEWS_SEED = 2
MASKS_SEED = 7
MODEL_SEED = 0
SCORES_SEED = 3

# Global views of the batch whose token masks the masks scene draws, four images with their two views
MASK_EXAMPLE_VIEWS = 8

# Made-up batch of the Sinkhorn-Knopp scene: tokens, prototypes, spread of their scores, and the lead every token
# gives the first prototype, the start of a collapse onto it
EXAMPLE_TOKENS = 6
EXAMPLE_PROTOTYPES = 4
EXAMPLE_SCORE_SPREAD = 0.05
EXAMPLE_FAVOURITE_LEAD = 0.08

# Made-up batches of the KoLeo scene: the angles in degrees of image tokens of unit length in a plane, one batch with
# crowded pairs and one spread over the circle, and the side in pixels of the panel drawing each batch
KOLEO_CROWDED_ANGLES = [0.0, 12.0, 100.0, 114.0, 230.0]
KOLEO_SPREAD_ANGLES = [10.0, 80.0, 150.0, 225.0, 300.0]
KOLEO_PANEL_SIZE = 420
KOLEO_CIRCLE_RADIUS = 160
KOLEO_TOKEN_RADIUS = 11

# Made-up final map of the Gram scene: the vectors of two positions on an object and of two positions on the
# background, as the Gram teacher holds them and as a student whose positions have drifted towards one another does
GRAM_EXAMPLE_POSITIONS = ["object A", "object B", "background A", "background B"]
GRAM_EXAMPLE_TEACHER_TOKENS = [[1.0, 0.1, 0.0], [0.9, 0.2, 0.1], [0.1, 1.0, 0.0], [0.2, 0.9, 0.1]]
GRAM_EXAMPLE_STUDENT_TOKENS = [[1.0, 0.6, 0.0], [0.9, 0.7, 0.1], [0.6, 1.0, 0.0], [0.7, 0.9, 0.1]]

# Room left right of the longest bar of the parameters scene for its value label, as a factor of the largest count
PARAMETER_BAR_HEADROOM = 1.3

# Steps of the weight curves of the Gram anchoring within the ramp, and iterations drawn before and after it, as
# shares of the ramp
GRAM_CURVE_STEPS = 20
GRAM_CURVE_SHARE_BEFORE = 0.5
GRAM_CURVE_SHARE_AFTER = 1.0


def read_dino_configuration() -> Dict[str, Any]:
    """
    Reads the DINO launch file of the repository, whose settings the DINO chapters show and whose model and views the
    figures build, as it is written (its '${DATA_ROOT}' paths are not read: no figure opens its data folders).

    Returns:
        Dict[str, Any]: The configuration, with its ExperimentConfiguration, Optimization, Data and model sections.
    """
    return load_configuration(configuration_path=find_repository_file(file_key=DINO_CONFIGURATION_KEY))


def build_dino_model(configuration: Dict[str, Any]) -> SelfSupervisedModel:
    """
    Builds the untrained model of the DINO launch file on the CPU, in evaluation mode, with fixed random weights: the
    figures read its sizes and its launch panels, and draw the patch similarities of its final map before any training.

    Args:
        configuration (Dict[str, Any]): The configuration of the DINO launch file.

    Returns:
        SelfSupervisedModel: The model with its DINO and iBOT heads.
    """
    torch.set_num_threads(read_thread_count())
    with fork_random_state(device=torch.device("cpu")):
        torch.manual_seed(seed=MODEL_SEED)
        model = SelfSupervisedModel(configuration=configuration, device=torch.device("cpu"), dtype=torch.float32)
    return model.eval()


def count_parameters(module: torch.nn.Module) -> int:
    """
    Counts the parameters of a part of the DINO model, for the scene comparing the backbone with its two heads.

    Args:
        module (torch.nn.Module): The backbone or a head.

    Returns:
        int: The number of parameters.
    """
    return sum(parameter.numel() for parameter in module.parameters())


def describe_dino_sizes(configuration: Dict[str, Any], model: SelfSupervisedModel) -> Dict[str, Any]:
    """
    Gives the sizes of a training step of the DINO launch file the narration quotes: the views of a batch, the tokens
    of a global and of a local view, the hidden tokens of a masked view, the parameters of the backbone and of the
    heads, the loss of a student scoring every prototype equally, and the weights of the losses.

    Args:
        configuration (Dict[str, Any]): The configuration of the DINO launch file.
        model (SelfSupervisedModel): The model of the launch file.

    Returns:
        Dict[str, Any]: The facts, named dino.*.
    """
    dino_configuration = configuration["ProjectionHead"]["dino"]
    batch_size = int(configuration["ExperimentConfiguration"]["batch_size"])
    image_size = int(configuration["Data"]["image_settings"]["size"])
    number_local_views = int(dino_configuration["number_local_views"])
    local_view_size = int(dino_configuration["local_view_size"])

    # Tokens of a global view, and of a local view sent through the backbone at its own size
    global_token_count = model.token_grid_size ** 2
    with torch.no_grad():
        _, local_patch_tokens = model.compute_tokens(images=torch.zeros(size=(1, 3, local_view_size,
                                                                              local_view_size)))
    local_token_count = int(local_patch_tokens.shape[1])
    facts = {"dino.views_per_image": NUMBER_VIEWS + number_local_views,
             "dino.global_views_per_batch": NUMBER_VIEWS * batch_size,
             "dino.local_views_per_batch": number_local_views * batch_size,
             "dino.student_views_per_batch": (NUMBER_VIEWS + number_local_views) * batch_size,
             "dino.global_grid_size": int(model.token_grid_size), "dino.global_token_count": global_token_count,
             "dino.local_grid_size": int(round(math.sqrt(local_token_count))),
             "dino.local_token_count": local_token_count,
             "dino.backbone_stride": image_size // int(model.token_grid_size),
             "dino.representation_size": int(model.representation_size),
             "dino.patch_channels": int(local_patch_tokens.shape[2]),
             "dino.mask_token_channels": int(model.mask_token.shape[0]),
             "dino.clipping_group_count": len(model.list_gradient_clipping_groups()),
             "dino.student_pixel_ratio": round_fact(
                 value=1.0 + number_local_views * local_view_size ** 2 / (NUMBER_VIEWS * image_size ** 2)),
             "dino.uniform_loss": round_fact(value=math.log(int(dino_configuration["number_prototypes"])))}

    # Hidden tokens of a masked view at both ends of the mask ratio range, and masked views of a batch
    facts["dino.masks.minimum_hidden_tokens"] = int(global_token_count * MASK_RATIO_RANGE[0])
    facts["dino.masks.maximum_hidden_tokens"] = int(global_token_count * MASK_RATIO_RANGE[1])
    facts["dino.masks.masked_views_per_batch"] = int(NUMBER_VIEWS * batch_size * MASKED_VIEW_PROBABILITY)

    # Map of the first attention block, where the mask token enters: every pooling before it halves the view, and a
    # hidden position of the final map covers a square of its positions
    attention_starting_block = int(configuration["Backbone"]["modules"]["attention_starting_block"])
    mask_block_grid_size = image_size // 2 ** (attention_starting_block - 1)
    facts["dino.masks.block_grid_size"] = mask_block_grid_size
    facts["dino.masks.block_positions_per_token"] = (mask_block_grid_size // int(model.token_grid_size)) ** 2

    # Parameters of the backbone the run keeps and of the two heads it throws away
    backbone_parameters = count_parameters(module=model.backbone)
    head_parameters = count_parameters(module=model.dino_head)
    facts.update({"dino.parameters.backbone": backbone_parameters, "dino.parameters.head": head_parameters,
                  "dino.parameters.heads_over_backbone": round_fact(
                      value=(head_parameters + count_parameters(module=model.ibot_head)) / backbone_parameters),
                  "dino.parameters.bar_maximum": PARAMETER_BAR_HEADROOM * max(backbone_parameters, head_parameters)})

    # Weights of the four losses, and the pairs of views behind those of the two DINO losses
    loss_weights = compute_dino_loss_weights(number_local_views=number_local_views)
    bar_names = ["dino_global_loss", "dino_local_loss", "ibot_loss", "koleo_loss"]
    facts.update({f"dino.weights.{name}": round_fact(value=loss_weights[name]) for name in bar_names})
    facts.update({"dino.weights.bar_values": [round_fact(value=loss_weights[name]) for name in bar_names],
                  "dino.weights.bar_names": [METHOD_TRACKED_METRICS["dino"][name] for name in bar_names],
                  "dino.tracked_metric_names": list(METHOD_TRACKED_METRICS["dino"].values()),
                  "dino.weights.bar_labels": [f"{loss_weights[name]:.2f}" for name in bar_names],
                  "dino.weights.global_pair_count": NUMBER_VIEWS * (NUMBER_VIEWS - 1),
                  "dino.weights.local_pair_count": NUMBER_VIEWS * number_local_views,
                  "dino.weights.pair_count": NUMBER_VIEWS * (NUMBER_VIEWS - 1) + NUMBER_VIEWS * number_local_views})
    return facts


def make_dino_view_figures(output_folder: Path, image: torch.Tensor, configuration: Dict[str, Any]) -> Dict[str, Any]:
    """
    Writes the star with the views a DINO training step draws for it into dino/views/: its two global views at the
    image size (SelfSupervisedTrainer.draw_dino_views: create_views with MULTI_CROP_GLOBAL_AREA_RANGE) and its local
    views at their own size (create_local_views), drawn by the augmenter of the launch file from a fixed seed.

    Args:
        output_folder (Path): The figures folder of the series.
        image (torch.Tensor): The [1, 3, H, W] float BGR star in [0, 255].
        configuration (Dict[str, Any]): The configuration of the DINO launch file.

    Returns:
        Dict[str, Any]: The number of local views written, named dino.views.local_view_count.
    """
    dino_configuration = configuration["ProjectionHead"]["dino"]
    augmenter = DataAugmenter(augmentation_configuration=configuration["Data"]["data_augmentation"],
                              self_supervised=True)
    image_windows = torch.tensor(data=[[0.0, 0.0, image.shape[-1], image.shape[-2]]], dtype=torch.float32)

    # Global views, then local views, from one seed, the random state of the build being left as it was
    with fork_random_state(device=torch.device("cpu")):
        torch.manual_seed(seed=VIEWS_SEED)
        random.seed(VIEWS_SEED)
        first_view, second_view, _, _ = augmenter.create_views(images=image, image_windows=image_windows,
                                                               crop_area_range=MULTI_CROP_GLOBAL_AREA_RANGE)
        local_views, _ = augmenter.create_local_views(images=image, image_windows=image_windows,
                                                      number_views=int(dino_configuration["number_local_views"]),
                                                      view_size=int(dino_configuration["local_view_size"]))

    # One file per view, the local views numbered from 1
    views_folder = output_folder / "dino" / "views"
    for name, view in [("star_image", image), ("star_global_1", first_view), ("star_global_2", second_view)]:
        write_image(image=view, output_path=views_folder / f"{name}.png")
    for view_index, local_view in enumerate(local_views):
        write_image(image=local_view, output_path=views_folder / f"star_local_{view_index + 1}.png")
    return {"dino.views.local_view_count": int(local_views.shape[0])}


def make_mask_facts(grid_size: int) -> Dict[str, Any]:
    """
    Draws the token masks of a batch of MASK_EXAMPLE_VIEWS global views with draw_token_masks, the function of the
    training step, from a fixed seed, as the grids the masks scene shows: half of the views keep every position, and
    every other one hides its own share of the final map in blocks.

    Args:
        grid_size (int): The side of the final feature map of a global view.

    Returns:
        Dict[str, Any]: The grids (rows of 0 and 1, 1 for a hidden position), the hidden positions of every view and
            the numbers of views and of masked views, named dino.masks.*.
    """
    with fork_random_state(device=torch.device("cpu")):
        random.seed(MASKS_SEED)
        masks = draw_token_masks(number_views=MASK_EXAMPLE_VIEWS, grid_height=grid_size, grid_width=grid_size)
    hidden_counts = [int(mask.sum()) for mask in masks]
    return {"dino.masks.grids": [mask.int().tolist() for mask in masks], "dino.masks.hidden_counts": hidden_counts,
            "dino.masks.hidden_labels": [f"{count} hidden" if count else "whole" for count in hidden_counts],
            "dino.masks.example_views": MASK_EXAMPLE_VIEWS,
            "dino.masks.example_masked_views": sum(count > 0 for count in hidden_counts)}


def make_sinkhorn_facts() -> Dict[str, Any]:
    """
    Makes the worked example of the Sinkhorn-Knopp scene: made-up scores of EXAMPLE_TOKENS tokens for
    EXAMPLE_PROTOTYPES prototypes, every token leaning towards the first prototype, turned into targets by a plain
    softmax and by compute_sinkhorn_knopp_targets of the repository at the starting teacher temperature. The totals
    every prototype receives over the batch show what the normalization changes.

    Returns:
        Dict[str, Any]: The softmax targets, the balanced targets and their totals per prototype, named
            dino.sinkhorn.*.
    """
    temperature = TEACHER_TEMPERATURE_RANGE[0]
    generator = torch.Generator().manual_seed(SCORES_SEED)
    scores = EXAMPLE_SCORE_SPREAD * torch.randn(size=(EXAMPLE_TOKENS, EXAMPLE_PROTOTYPES), generator=generator)
    scores[:, 0] += EXAMPLE_FAVOURITE_LEAD

    # Targets of a plain softmax, and of the normalization giving every prototype the same total
    softmax_targets = torch.softmax(input=scores / temperature, dim=1)
    balanced_targets = compute_sinkhorn_knopp_targets(teacher_logits=scores, temperature=temperature)
    softmax_totals = softmax_targets.sum(dim=0)
    balanced_totals = balanced_targets.sum(dim=0)
    return {"dino.sinkhorn.token_count": EXAMPLE_TOKENS, "dino.sinkhorn.prototype_count": EXAMPLE_PROTOTYPES,
            "dino.sinkhorn.softmax_targets": [[round(value, 2) for value in row] for row in softmax_targets.tolist()],
            "dino.sinkhorn.balanced_targets": [[round(value, 2) for value in row]
                                               for row in balanced_targets.tolist()],
            "dino.sinkhorn.softmax_totals": [round(value, 2) for value in softmax_totals.tolist()],
            "dino.sinkhorn.balanced_totals": [round(value, 2) for value in balanced_totals.tolist()],
            "dino.sinkhorn.softmax_total_labels": [f"{value:.2f}" for value in softmax_totals.tolist()],
            "dino.sinkhorn.balanced_total_labels": [f"{value:.2f}" for value in balanced_totals.tolist()],
            "dino.sinkhorn.first_softmax_total": round_fact(value=softmax_totals[0]),
            "dino.sinkhorn.equal_total": round_fact(value=EXAMPLE_TOKENS / EXAMPLE_PROTOTYPES),
            "dino.sinkhorn.total_maximum": float(EXAMPLE_TOKENS),
            "dino.sinkhorn.token_labels": [f"token {token_index + 1}" for token_index in range(EXAMPLE_TOKENS)],
            "dino.sinkhorn.prototype_labels": [f"P{prototype_index + 1}"
                                               for prototype_index in range(EXAMPLE_PROTOTYPES)]}


def draw_koleo_panel(normalized_tokens: torch.Tensor, neighbour_indices: List[int]) -> np.ndarray:
    """
    Draws a made-up batch of the KoLeo scene: the unit circle, every image token as a dot on it, and the segment
    joining it to its nearest neighbour, the distance the KoLeo loss takes the logarithm of.

    Args:
        normalized_tokens (torch.Tensor): The [Tokens, 2] image tokens of unit length.
        neighbour_indices (List[int]): The index of the nearest neighbour of every token.

    Returns:
        np.ndarray: The [KOLEO_PANEL_SIZE, KOLEO_PANEL_SIZE, 3] BGR panel.
    """
    panel = np.full(shape=(KOLEO_PANEL_SIZE, KOLEO_PANEL_SIZE, 3), fill_value=CARD_COLOUR[::-1], dtype=np.uint8)
    centre = KOLEO_PANEL_SIZE // 2
    cv2.circle(img=panel, center=(centre, centre), radius=KOLEO_CIRCLE_RADIUS, color=NAMED_COLOURS["dim"][::-1],
               thickness=2, lineType=cv2.LINE_AA)

    # Tokens in pixels, the vertical axis of the image pointing down
    positions = [(int(round(centre + KOLEO_CIRCLE_RADIUS * float(token[0]))),
                  int(round(centre - KOLEO_CIRCLE_RADIUS * float(token[1])))) for token in normalized_tokens]
    for token_index, neighbour_index in enumerate(neighbour_indices):
        cv2.line(img=panel, pt1=positions[token_index], pt2=positions[neighbour_index],
                 color=NAMED_COLOURS["yellow"][::-1], thickness=3, lineType=cv2.LINE_AA)
    for position in positions:
        cv2.circle(img=panel, center=position, radius=KOLEO_TOKEN_RADIUS, color=NAMED_COLOURS["blue"][::-1],
                   thickness=-1, lineType=cv2.LINE_AA)
    return panel


def make_koleo_figures(output_folder: Path) -> Dict[str, Any]:
    """
    Makes the worked example of the KoLeo scene into dino/koleo/: two made-up batches of image tokens of unit length
    in a plane, one with crowded pairs and one spread over the circle, each drawn with the segments to the nearest
    neighbours and scored by compute_koleo_loss of the repository.

    Args:
        output_folder (Path): The figures folder of the series.

    Returns:
        Dict[str, Any]: The number of tokens, and for each batch its KoLeo loss and its smallest and largest distance
            to a nearest neighbour, named dino.koleo.*.

    Raises:
        OSError: If a panel cannot be written.
    """
    facts = {"dino.koleo.token_count": len(KOLEO_CROWDED_ANGLES)}
    figures_folder = output_folder / "dino" / "koleo"
    figures_folder.mkdir(parents=True, exist_ok=True)
    for batch_name, angles in [("crowded", KOLEO_CROWDED_ANGLES), ("spread", KOLEO_SPREAD_ANGLES)]:
        radians = torch.deg2rad(input=torch.tensor(data=angles, dtype=torch.float32))
        tokens = torch.stack(tensors=[torch.cos(input=radians), torch.sin(input=radians)], dim=1)

        # Nearest neighbour of every token and its distance, the token itself left out
        distances = torch.cdist(x1=tokens, x2=tokens)
        distances.fill_diagonal_(fill_value=float("inf"))
        neighbour_distances, neighbour_indices = distances.min(dim=1)
        panel_path = figures_folder / f"{batch_name}_batch.png"
        if not cv2.imwrite(filename=str(panel_path), img=draw_koleo_panel(
                normalized_tokens=tokens, neighbour_indices=neighbour_indices.tolist())):
            raise OSError(f"The figure {panel_path} could not be written.")
        facts.update({f"dino.koleo.{batch_name}_loss": round_fact(value=compute_koleo_loss(embeddings=tokens)),
                      f"dino.koleo.{batch_name}_smallest_distance": round_fact(value=neighbour_distances.min()),
                      f"dino.koleo.{batch_name}_largest_distance": round_fact(value=neighbour_distances.max())})
    return facts


def make_gram_example_facts() -> Dict[str, Any]:
    """
    Makes the worked example of the Gram scene: a made-up final map of four positions, two on an object and two on
    the background, whose patch similarities (compute_patch_similarities) tell the object from the background for the
    Gram teacher and no longer do for a student whose positions drifted towards one another, with the Gram loss
    between them (compute_gram_loss).

    Returns:
        Dict[str, Any]: The names of the positions, both similarity matrices and the loss, named dino.gram_example.*.
    """
    teacher_tokens = torch.tensor(data=[GRAM_EXAMPLE_TEACHER_TOKENS], dtype=torch.float32)
    student_tokens = torch.tensor(data=[GRAM_EXAMPLE_STUDENT_TOKENS], dtype=torch.float32)
    teacher_similarities = compute_patch_similarities(patch_tokens=teacher_tokens)[0]
    student_similarities = compute_patch_similarities(patch_tokens=student_tokens)[0]
    return {"dino.gram_example.positions": GRAM_EXAMPLE_POSITIONS,
            "dino.gram_example.position_count": len(GRAM_EXAMPLE_POSITIONS),
            "dino.gram_example.teacher_similarities": [[round(value, 2) for value in row]
                                                       for row in teacher_similarities.tolist()],
            "dino.gram_example.student_similarities": [[round(value, 2) for value in row]
                                                       for row in student_similarities.tolist()],
            "dino.gram_example.teacher_cross_similarity": round_fact(value=teacher_similarities[0, 2]),
            "dino.gram_example.student_cross_similarity": round_fact(value=student_similarities[0, 2]),
            "dino.gram_example.loss": round_fact(value=compute_gram_loss(student_patch_tokens=student_tokens,
                                                                         teacher_patch_tokens=teacher_tokens))}


def make_decimal_ticks(values: List[float], decimals: int) -> List[Dict[str, Any]]:
    """
    Gives the ticks of an axis of a curve scene holding temperatures or loss weights, labelled with their decimals,
    so that the axes follow the constants of the code instead of numbers typed in the storyboard.

    Args:
        values (List[float]): The values of the ticks.
        decimals (int): The decimals of their labels.

    Returns:
        List[Dict[str, Any]]: The value and label of every tick.
    """
    return [{"value": float(value), "label": f"{value:.{decimals}f}"} for value in values]


def describe_teacher_temperature(warmup_iterations: int) -> Dict[str, Any]:
    """
    Gives the curve of the teacher temperature of the launch file over twice its warm-up, from
    compute_teacher_temperature: the line from its starting value to its final value, then the plateau.

    Args:
        warmup_iterations (int): 'ProjectionHead.dino.teacher_temperature_warmup_iterations' of the launch file.

    Returns:
        Dict[str, Any]: The points, ranges and ticks of the curve and its value half-way, named dino.temperature.*.
    """
    last_iteration = 2 * warmup_iterations
    half_iteration = warmup_iterations // 2
    points = [[iteration, round_fact(value=compute_teacher_temperature(iteration=iteration,
                                                                       warmup_iterations=warmup_iterations))]
              for iteration in [1, half_iteration, warmup_iterations, warmup_iterations + 1, last_iteration]]
    starting_temperature, final_temperature = TEACHER_TEMPERATURE_RANGE
    margin = (final_temperature - starting_temperature) / 3
    return {"dino.temperature.points": points, "dino.temperature.iteration_range": [0, last_iteration],
            "dino.temperature.iteration_ticks": make_axis_ticks(maximum=last_iteration, step=half_iteration,
                                                                in_percent=False),
            "dino.temperature.value_range": [starting_temperature - margin, final_temperature + margin],
            "dino.temperature.value_ticks": make_decimal_ticks(values=[starting_temperature, points[1][1],
                                                                       final_temperature], decimals=3),
            "dino.temperature.half_iteration": half_iteration, "dino.temperature.half_value": points[1][1]}


def describe_gram_schedule(configuration: Dict[str, Any]) -> Dict[str, Any]:
    """
    Gives the schedule of the Gram anchoring of the launch file, read from the functions the trainer calls: the
    weights of the Gram loss and of the DINO loss of the local views around the start (compute_ramped_weight), the
    weight the local views end with among the losses, and the iterations at which the Gram teacher is refreshed
    (count_gram_teacher_updates).

    Args:
        configuration (Dict[str, Any]): The configuration of the DINO launch file.

    Returns:
        Dict[str, Any]: The points, ranges and ticks of the two curves, the first trained iteration, the end of the
            ramp, the weights half-way and the refresh iterations, named dino.gram.*.
    """
    gram_configuration = configuration["ProjectionHead"]["dino"]["gram_anchoring"]
    start_iteration = int(gram_configuration["start_iteration"])
    final_weights = {"gram": float(gram_configuration["weight"]),
                     "local": float(gram_configuration["local_loss_weight"])}
    starting_weights = {"gram": 0.0, "local": 1.0}

    # Both weights from before the start to after the end of the ramp
    first_iteration = start_iteration - int(GRAM_CURVE_SHARE_BEFORE * GRAM_WEIGHT_RAMP_ITERATIONS)
    last_iteration = start_iteration + int((1.0 + GRAM_CURVE_SHARE_AFTER) * GRAM_WEIGHT_RAMP_ITERATIONS)
    curve_iterations = list(range(first_iteration, last_iteration + 1,
                                  GRAM_WEIGHT_RAMP_ITERATIONS // GRAM_CURVE_STEPS))
    facts = {f"dino.gram.{name}_points": [[iteration, round_fact(value=compute_ramped_weight(
        iteration=iteration, start_iteration=start_iteration, starting_weight=starting_weights[name],
        final_weight=final_weights[name]))] for iteration in curve_iterations] for name in final_weights}
    half_iteration = start_iteration + GRAM_WEIGHT_RAMP_ITERATIONS // 2
    facts.update({"dino.gram.iteration_range": [first_iteration, last_iteration],
                  "dino.gram.iteration_ticks": [{"value": iteration, "label": f"{iteration:,}"} for iteration in
                                                [start_iteration, start_iteration + GRAM_WEIGHT_RAMP_ITERATIONS,
                                                 last_iteration]],
                  "dino.gram.weight_range": [0.0, 1.1 * max(1.0, final_weights["gram"])],
                  "dino.gram.weight_ticks": make_decimal_ticks(
                      values=sorted({0.0, final_weights["local"], 1.0, final_weights["gram"]}), decimals=1),
                  "dino.gram.first_iteration": start_iteration + 1,
                  "dino.gram.ramp_end_iteration": start_iteration + GRAM_WEIGHT_RAMP_ITERATIONS,
                  "dino.gram.half_iteration": half_iteration})
    for name in final_weights:
        facts[f"dino.gram.half_{name}_weight"] = round_fact(value=compute_ramped_weight(
            iteration=half_iteration, start_iteration=start_iteration, starting_weight=starting_weights[name],
            final_weight=final_weights[name]))

    # Weight of the local views among the losses once the ramp has ended, against its weight before the start
    number_local_views = int(configuration["ProjectionHead"]["dino"]["number_local_views"])
    facts["dino.gram.final_local_loss_weight"] = round_fact(value=compute_dino_loss_weights(
        number_local_views=number_local_views, local_loss_weight=final_weights["local"],
        gram_loss_weight=final_weights["gram"])["dino_local_loss"])

    # Iterations at which the number of refreshes due rises: the Gram teacher becomes the teacher of that iteration
    update_interval = int(gram_configuration["update_interval"])
    maximum_updates = int(gram_configuration["maximum_updates"])
    refresh_iterations = [
        iteration for iteration in range(start_iteration + 1, start_iteration + (maximum_updates + 1) *
                                         update_interval + 1)
        if count_gram_teacher_updates(iteration=iteration, start_iteration=start_iteration,
                                      update_interval=update_interval, maximum_updates=maximum_updates) >
        count_gram_teacher_updates(iteration=iteration - 1, start_iteration=start_iteration,
                                   update_interval=update_interval, maximum_updates=maximum_updates)]
    facts.update({"dino.gram.refresh_iterations": refresh_iterations,
                  "dino.gram.refresh_labels": [f"{iteration:,}" for iteration in refresh_iterations],
                  "dino.gram.last_refresh_iteration": refresh_iterations[-1]})
    return facts


def write_launch_panels(output_folder: Path, model: SelfSupervisedModel) -> None:
    """
    Writes the panels the model of the launch file prints at the start of a run, the backbone with its attention
    blocks and the DINO and iBOT heads, into dino/listings/launch_panels.txt, the listing of the heads scene.

    Args:
        output_folder (Path): The figures folder of the series.
        model (SelfSupervisedModel): The model of the launch file.
    """
    listing_path = output_folder / "dino" / "listings" / "launch_panels.txt"
    listing_path.parent.mkdir(parents=True, exist_ok=True)
    listing_path.write_text(data=capture_printed_text(printing_function=model.print_summary), encoding="utf-8")


def make_patch_similarity_figure(output_folder: Path, image: torch.Tensor,
                                 model: SelfSupervisedModel) -> Dict[str, Any]:
    """
    Writes the patch similarity row of the star for the untrained model of the launch file into
    dino/patch_similarity/star_untrained.png, drawn by SelfSupervisedTrainer.build_patch_similarity_row itself (called
    on a stand-in holding the model and its precision, the two attributes it reads), so that the scene shows what the
    second row of a DINO sample image looks like before any training.

    Args:
        output_folder (Path): The figures folder of the series.
        image (torch.Tensor): The [1, 3, H, W] float BGR star in [0, 255].
        model (SelfSupervisedModel): The untrained model of the launch file, in evaluation mode.

    Returns:
        Dict[str, Any]: The number of maps of the row and its size in pixels, named dino.patch_similarity.*.

    Raises:
        OSError: If the figure cannot be written.
    """
    with torch.no_grad():
        similarity_row = SelfSupervisedTrainer.build_patch_similarity_row(
            SimpleNamespace(model=model, dtype=torch.float32), image=image)
    figure_path = output_folder / "dino" / "patch_similarity" / "star_untrained.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(filename=str(figure_path), img=similarity_row):
        raise OSError(f"The figure {figure_path} could not be written.")
    return {"dino.patch_similarity.map_count": similarity_row.shape[1] // image.shape[-1],
            "dino.patch_similarity.row_width": int(similarity_row.shape[1]),
            "dino.patch_similarity.row_height": int(similarity_row.shape[0])}


def make_dino_figures(output_folder: Path, run_folder: Path) -> Dict[str, Any]:
    """
    Makes every DINO figure of the series into the dino/ subfolder of its output folder and gives their facts. The
    run folder only gives the star of its test split: the model, the views and the schedules come from the DINO launch
    file and the code.

    Args:
        output_folder (Path): The figures folder of the series.
        run_folder (Path): The folder of the self-supervised run of the series, whose test split holds the star.

    Returns:
        Dict[str, Any]: The facts, named dino.*.
    """
    configuration = read_dino_configuration()
    model = build_dino_model(configuration=configuration)
    image_settings = configuration["Data"]["image_settings"]
    samples, _ = read_test_samples(run_folder=run_folder)
    star = read_images(samples=[find_sample(samples=samples, file_name=STAR_SAMPLE_NAME)],
                       image_size=int(image_settings["size"]), keep_ratio=bool(image_settings["keep_ratio"]))
    write_launch_panels(output_folder=output_folder, model=model)
    return {**describe_dino_sizes(configuration=configuration, model=model),
            **make_dino_view_figures(output_folder=output_folder, image=star, configuration=configuration),
            **make_mask_facts(grid_size=int(model.token_grid_size)),
            **make_sinkhorn_facts(),
            **make_koleo_figures(output_folder=output_folder),
            **make_gram_example_facts(),
            **describe_teacher_temperature(warmup_iterations=int(
                configuration["ProjectionHead"]["dino"]["teacher_temperature_warmup_iterations"])),
            **describe_gram_schedule(configuration=configuration),
            **make_patch_similarity_figure(output_folder=output_folder, image=star, model=model)}
