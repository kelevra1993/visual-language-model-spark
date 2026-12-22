"""
Facts of the evaluation chapter of the self-supervised series of the tutorial videos (chapter 2), made by
tutorials/figures/self_supervised/figures.py without any trained run: a made-up vote of the k-nearest neighbour
evaluation, a test image with five reference images of two classes at chosen cosine similarities, classified by
compute_nearest_neighbour_predictions of the repository itself, with the weight every neighbour gets from
NEAREST_NEIGHBOUR_TEMPERATURE, so that the vote scene shows why the nearest neighbours decide and not their number.
The facts are named vote.*.
"""

import math
from typing import Any, Dict

import torch

from tutorials.figures.figure_utilities import round_fact
from vision_training.evaluation.self_supervised.representation_metrics import (NEAREST_NEIGHBOUR_TEMPERATURE,
                                                                               compute_nearest_neighbour_predictions)

# Made-up vote of the vote scene: the classes of the example, and the neighbours of the test image, nearest first,
# each with its class and its cosine similarity to the test image. The stars are fewer and nearer
VOTE_CLASS_NAMES = ["star", "circle"]
VOTE_NEIGHBOURS = [("star", 0.95), ("star", 0.90), ("circle", 0.88), ("circle", 0.86), ("circle", 0.70)]

# Colours of the bars of the vote scene, by class
VOTE_CLASS_COLOURS = {"star": "blue", "circle": "violet"}

# Decimals kept by the share of the weight of a class, a whole percentage in the narration
VOTE_SHARE_DECIMALS = 2


def make_vote_example_facts() -> Dict[str, Any]:
    """
    Classifies the made-up test image of VOTE_NEIGHBOURS with the function of the evaluation and gives what the vote
    scene draws: the share of the total weight every neighbour brings, the share and the number of neighbours of every
    class, the predicted class, and how many times the nearest neighbour weighs the farthest one. The test image and
    its neighbours are unit vectors of a plane, each neighbour at the angle whose cosine is its similarity.

    Returns:
        Dict[str, Any]: The facts, named vote.*.
    """
    # The test image along the first axis, every reference image at the angle of its similarity
    query = torch.tensor(data=[[1.0, 0.0]])
    references = torch.tensor(data=[[similarity, math.sqrt(1.0 - similarity ** 2)]
                                    for _, similarity in VOTE_NEIGHBOURS])
    reference_labels = torch.tensor(data=[VOTE_CLASS_NAMES.index(class_name) for class_name, _ in VOTE_NEIGHBOURS])
    predicted_label = int(compute_nearest_neighbour_predictions(
        query_representations=query, reference_representations=references, reference_labels=reference_labels,
        number_neighbours=len(VOTE_NEIGHBOURS), number_classes=len(VOTE_CLASS_NAMES))[0])

    # Weight of every neighbour as the vote computes it, as a share of the total weight
    weights = [math.exp(similarity / NEAREST_NEIGHBOUR_TEMPERATURE) for _, similarity in VOTE_NEIGHBOURS]
    shares = [weight / sum(weights) for weight in weights]
    facts = {"vote.neighbour_count": len(VOTE_NEIGHBOURS), "vote.prediction": VOTE_CLASS_NAMES[predicted_label],
             "vote.shares": [round_fact(value=share) for share in shares],
             "vote.labels": [f"{class_name} · {similarity:.2f}" for class_name, similarity in VOTE_NEIGHBOURS],
             "vote.share_labels": [f"{share * 100:.0f} %" for share in shares],
             "vote.colours": [VOTE_CLASS_COLOURS[class_name] for class_name, _ in VOTE_NEIGHBOURS],
             "vote.nearest_similarity": VOTE_NEIGHBOURS[0][1], "vote.farthest_similarity": VOTE_NEIGHBOURS[-1][1],
             "vote.weight_ratio": round_fact(value=weights[0] / weights[-1])}

    # Neighbours and share of the weight of every class
    for class_name in VOTE_CLASS_NAMES:
        class_shares = [share for share, (neighbour_class, _) in zip(shares, VOTE_NEIGHBOURS)
                        if neighbour_class == class_name]
        facts[f"vote.{class_name}_count"] = len(class_shares)
        facts[f"vote.{class_name}_share"] = round(sum(class_shares), VOTE_SHARE_DECIMALS)
    return facts
