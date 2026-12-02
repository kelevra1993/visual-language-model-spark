"""
Tests of vision_training/evaluation/detection/region_recall.py, the anchor recall measured at the first launch of the
object detection and instance segmentation runs (and on every split by the anchor coverage diagnosis mode) and the
proposal recall of every evaluated checkpoint: the boxes of an instance segmentation split read from the segmentation,
the best anchor overlaps of every level, the rows and table of anchor_recall.csv on the five object sizes relative to
the network input (with their sides in pixels and their share of the input area, the recalls graded from red to
green), and the proposal recall of the valid proposals only, with its rows, scalars and table, the tables writing the
recalls as percentages and the counts as they are.
"""

import json
import pytest
import torch

from pathlib import Path

from vision_training.data.detection.coco_dataset import CocoDetectionDataset
from vision_training.evaluation.detection.region_recall import (
    accumulate_proposal_recall, compute_best_anchor_overlaps, create_proposal_recall_accumulator,
    describe_proposal_selection, gather_object_boxes,
    summarise_anchor_recall, summarise_proposal_recall)
from vision_training.evaluation.report_formatting import build_table_renderables, render_report_text
from vision_training.models.detection.anchors import Anchors
from vision_training.models.detection.box_operations import get_intersection_over_union


def test_best_anchor_overlaps_of_every_level() -> None:
    """
    Verifies that every object gets the overlap of its best anchor in every level, equal to the highest overlap with
    every anchor of the level, the anchors being in float32 like those of the model (MODEL_DTYPE).
    """
    object_boxes = torch.tensor(data=[[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 36.0, 36.0], [50.0, 2.0, 63.0, 30.0]])
    level_anchor_generators = {
        3: Anchors(scales=[8.0, 16.0], aspect_ratios=[0.5, 1.0, 2.0], input_image_size=64, feature_map_size=8,
                   dtype=torch.float32, device=torch.device("cpu")),
        4: Anchors(scales=[32.0], aspect_ratios=[1.0], input_image_size=64, feature_map_size=2, dtype=torch.float32,
                   device=torch.device("cpu"))}
    best_anchor_overlaps = compute_best_anchor_overlaps(object_boxes=object_boxes,
                                                        level_anchor_generators=level_anchor_generators)
    assert sorted(best_anchor_overlaps) == [3, 4]
    for level, anchor_generator in level_anchor_generators.items():
        expected_overlaps = get_intersection_over_union(boxes_1=object_boxes, boxes_2=anchor_generator.anchors.float())
        assert best_anchor_overlaps[level].dtype == torch.float32
        assert torch.allclose(input=best_anchor_overlaps[level], other=expected_overlaps.max(dim=1).values, atol=1e-6)

    # Without objects, every level gives an empty overlap tensor
    empty_overlaps = compute_best_anchor_overlaps(object_boxes=torch.zeros(size=(0, 4)),
                                                  level_anchor_generators=level_anchor_generators)
    assert all(level_overlaps.shape == (0,) for level_overlaps in empty_overlaps.values())


def test_anchor_recall_rows_and_table() -> None:
    """
    Verifies the rows of anchor_recall.csv and the console table on a 400 pixel network input: the recall of every
    level alone, and of all the levels together where an object is covered by its best anchor of any level, for all
    the objects and every size, a 10 x 10 object (side 1/40 of the input) falling under 1/16 and a 100 x 100 one
    (side exactly 1/4) in the size starting at 1/4, the table giving the sides of every size in pixels and its share
    of the input area, its recalls written as percentages graded from red to green and the counts as integers.
    """
    anchor_recall = summarise_anchor_recall(
        best_anchor_overlaps={4: torch.tensor(data=[0.1, 0.75]), 3: torch.tensor(data=[0.8, 0.2])},
        object_areas=torch.tensor(data=[100.0, 10000.0]), image_side=400, intersection_over_union_threshold=0.7,
        split_name="Validation", threshold_setting="ExperimentConfiguration.diagnosis_modes.compute_anchor_coverage")
    empty_recalls = {"count": 0, "recall_block_3": None, "recall_block_4": None, "recall_all_levels": None}
    assert anchor_recall["rows"] == [
        {"objects": "all", "count": 2, "recall_block_3": 0.5, "recall_block_4": 0.5, "recall_all_levels": 1.0},
        {"objects": "under_1_16", "count": 1, "recall_block_3": 1.0, "recall_block_4": 0.0,
         "recall_all_levels": 1.0},
        {"objects": "1_16_to_1_8", **empty_recalls}, {"objects": "1_8_to_1_4", **empty_recalls},
        {"objects": "1_4_to_1_2", "count": 1, "recall_block_3": 0.0, "recall_block_4": 1.0,
         "recall_all_levels": 1.0},
        {"objects": "1_2_and_above", **empty_recalls}]

    # The table shows the same values under the displayed names, the levels in block order, every size with its
    # sides in pixels of the 400 pixel input and as a share of the input side, all the objects an empty line above
    table = anchor_recall["table"]
    assert table["title"] == "Anchor Recall Of The Validation Objects"
    assert table["columns"] == ["Objects", "Pixels", "Share Of Side", "Count", "Block 3", "Block 4", "All Levels"]
    assert table["rows"][0] == ["All Objects", "", "", 2, 0.5, 0.5, 1.0]
    assert [row[:3] for row in table["rows"][1:]] == [
        ["Extra Small", "< 25", "< 6.25 %"], ["Small", "25-50", "6.25-12.5 %"],
        ["Medium", "50-100", "12.5-25 %"], ["Large", "100-200", "25-50 %"],
        ["Extra Large", ">= 200", ">= 50 %"]]
    assert table["section_breaks"] == [1]
    assert "0.7 (ExperimentConfiguration.diagnosis_modes.compute_anchor_coverage)" in table["legend"]
    assert "(400 pixels)" in table["legend"]
    assert not table["per_class"]

    # The recalls of the console table written as percentages graded by colour, the count of objects as an integer
    assert table["percent_columns"] == ["Block 3", "Block 4", "All Levels"]
    assert table["graded_columns"] == table["percent_columns"]
    table_lines = render_report_text(renderables=build_table_renderables(table=table)).splitlines()
    assert next(line for line in table_lines if line.strip().startswith("All Objects")).split()[2:] == [
        "2", "50.00", "%", "50.00", "%", "100.00", "%"]


def test_proposal_recall_of_the_valid_proposals() -> None:
    """
    Verifies the proposal recall of three test images: the padding copy of a proposal never covers an object, an
    image without any valid proposal leaves its object uncovered, an image without objects only counts its proposals,
    and the summary gives the recall at 0.5 and 0.75 of all the objects, of every size and of the proposals of every
    level, the mean valid proposals per image, the scalars of the defined values and the table of the report, whose
    recalls are written as percentages, the counts of objects and proposals keeping their values.
    """
    proposal_accumulator = create_proposal_recall_accumulator(levels=[4, 3], image_side=400)

    # An object under 1/16 of the 400 pixel input found exactly by a block 3 proposal, whose padding copy is labelled
    # block 4, and another one overlapped by 0.625 by a block 4 proposal
    accumulate_proposal_recall(
        proposal_accumulator=proposal_accumulator,
        proposal_boxes=torch.tensor(data=[[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]]),
        proposal_levels=torch.tensor(data=[3, 4, 4]), valid_proposal_mask=torch.tensor(data=[True, False, True]),
        ground_truth_boxes=torch.tensor(data=[[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 66.0, 60.0]]))
    assert torch.allclose(proposal_accumulator["best_overlaps"][0],
                          torch.tensor(data=[[1.0, 1.0, 0.0], [0.625, 0.0, 0.625]]))

    # An object of side 1/4 of the input without any valid proposal, then an image without objects and one valid
    # proposal
    accumulate_proposal_recall(
        proposal_accumulator=proposal_accumulator, proposal_boxes=torch.tensor(data=[[0.0, 0.0, 10.0, 10.0]]),
        proposal_levels=torch.tensor(data=[3]), valid_proposal_mask=torch.tensor(data=[False]),
        ground_truth_boxes=torch.tensor(data=[[0.0, 0.0, 100.0, 100.0]]))
    accumulate_proposal_recall(
        proposal_accumulator=proposal_accumulator, proposal_boxes=torch.tensor(data=[[0.0, 0.0, 10.0, 10.0]]),
        proposal_levels=torch.tensor(data=[3]), valid_proposal_mask=torch.tensor(data=[True]),
        ground_truth_boxes=torch.zeros(size=(0, 4)))
    assert proposal_accumulator["level_proposals"] == {3: 2, 4: 1} and proposal_accumulator["images"] == 3

    # Rows of proposal_recall.csv: all the objects, every size, then the proposals of every level alone
    proposal_recall = summarise_proposal_recall(proposal_accumulator=proposal_accumulator)
    assert proposal_recall["rows"] == [
        {"group": "all", "objects": 3, "recall_50": pytest.approx(expected=2 / 3),
         "recall_75": pytest.approx(expected=1 / 3), "proposals_per_image": pytest.approx(expected=1.0)},
        {"group": "under_1_16", "objects": 2, "recall_50": 1.0, "recall_75": 0.5, "proposals_per_image": None},
        *[{"group": group, "objects": 0, "recall_50": None, "recall_75": None, "proposals_per_image": None}
          for group in ["1_16_to_1_8", "1_8_to_1_4"]],
        {"group": "1_4_to_1_2", "objects": 1, "recall_50": 0.0, "recall_75": 0.0, "proposals_per_image": None},
        {"group": "1_2_and_above", "objects": 0, "recall_50": None, "recall_75": None,
         "proposals_per_image": None},
        {"group": "block_3", "objects": 3, "recall_50": pytest.approx(expected=1 / 3),
         "recall_75": pytest.approx(expected=1 / 3), "proposals_per_image": pytest.approx(expected=2 / 3)},
        {"group": "block_4", "objects": 3, "recall_50": pytest.approx(expected=1 / 3), "recall_75": 0.0,
         "proposals_per_image": pytest.approx(expected=1 / 3)}]

    # Scalars of the defined values only, and the table of the report with the displayed names
    scalars = proposal_recall["scalars"]
    assert scalars["Proposal Recall@0.5/all"] == pytest.approx(expected=2 / 3)
    assert scalars["Proposals Per Image/block_4"] == pytest.approx(expected=1 / 3)
    assert "Proposal Recall@0.5/1_16_to_1_8" not in scalars and "Proposals Per Image/under_1_16" not in scalars
    table = proposal_recall["table"]
    assert table["title"] == "Proposal Recall" and not table["per_class"]
    assert table["columns"] == ["Objects", "Pixels", "Share Of Side", "Count", "Recall@0.5", "Recall@0.75",
                                "Proposals\nPer Image"]
    assert [row[:3] for row in table["rows"]] == [
        ["All Objects", "", ""], ["Extra Small", "< 25", "< 6.25 %"], ["Small", "25-50", "6.25-12.5 %"],
        ["Medium", "50-100", "12.5-25 %"], ["Large", "100-200", "25-50 %"],
        ["Extra Large", ">= 200", ">= 50 %"], ["Block 3 Proposals", "", ""], ["Block 4 Proposals", "", ""]]
    assert table["section_breaks"] == [1, 6]

    # The recalls of the report written as percentages, the objects as a count, the proposals per image with one
    # decimal, left empty for the sizes, and an empty line between all the objects, the sizes and the blocks
    assert table["percent_columns"] == ["Recall@0.5", "Recall@0.75"]
    assert [row[-1] for row in table["rows"]] == ["1.0", "", "", "", "", "", "0.7", "0.3"]
    table_lines = render_report_text(renderables=build_table_renderables(table=table)).splitlines()
    all_objects_index = next(index for index, line in enumerate(table_lines) if line.strip().startswith("All Objects"))
    assert table_lines[all_objects_index].split()[2:] == ["3", "66.67", "%", "33.33", "%", "1.0"]
    assert table_lines[all_objects_index + 1].strip() == "" and table_lines[all_objects_index + 7].strip() == ""
    assert table_lines[all_objects_index + 8].strip().startswith("Block 3 Proposals")


def test_instance_segmentation_object_boxes_come_from_the_segmentation(tmp_path: Path) -> None:
    """
    Verifies that the boxes of the training objects of an instance segmentation split, whose annotations have no
    'bbox', are read from their segmentation, without any image file being read.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    labels_file = tmp_path / "labels.json"
    labels_file.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "square.png", "width": 80, "height": 80}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
                         "segmentation": [[10.0, 20.0, 30.0, 20.0, 30.0, 50.0, 10.0, 50.0]]},
                        {"id": 2, "image_id": 1, "category_id": 1, "iscrowd": 0,
                         "segmentation": {"size": [80, 80], "counts": [80 * 40 + 5, 10, 80 * 40 - 15]}}],
        "categories": [{"id": 1, "name": "first"}]}))
    dataset = CocoDetectionDataset(data_directory=str(tmp_path / "missing"), labels_file=str(labels_file),
                                   image_size=80, keep_ratio=True, label_mode="multi_class", label_dictionary={1: 1},
                                   load_instance_masks=True, shuffle=False)
    object_boxes = gather_object_boxes(dataset=dataset)
    assert torch.equal(object_boxes, torch.tensor(data=[[10.0, 20.0, 30.0, 50.0], [40.0, 5.0, 41.0, 15.0]]))


@pytest.mark.parametrize(argnames=["per_level", "expected_selection"], argvalues=[
    (False, "No Score: Top 500 Proposals, NMS 0.7, Top 250 Per Image"),
    (True, "No Score: Top 500 Proposals Per Level, NMS 0.7, Top 250 Per Image")])
def test_proposal_recall_names_its_proposals(per_level: bool, expected_selection: str) -> None:
    """
    Verifies that the proposal recall names, in brackets after its title, the proposals it is computed from: no score,
    the raw proposals kept before the non-maximum suppression (per level with the 'per_level' selection), its overlap
    and the proposals kept per image after it.

    Args:
        per_level (bool): Whether the raw proposals are counted per level.
        expected_selection (str): The expected description.
    """
    selection = describe_proposal_selection(pre_nms_proposals=500, post_nms_proposals=250, nms_iou_threshold=0.7,
                                            per_level=per_level)
    assert selection == expected_selection
    proposal_accumulator = create_proposal_recall_accumulator(levels=[3], image_side=64.0)
    proposal_recall = summarise_proposal_recall(proposal_accumulator=proposal_accumulator, selection=selection)
    assert proposal_recall["table"]["title"] == f"Proposal Recall [{expected_selection}]"


def test_proposal_recall_without_size_report() -> None:
    """
    Verifies that without the size report ('evaluation.size_report') the proposal recall table keeps the row of all
    the objects only, without the columns of the sides, the section breaks and the legend lines of the sizes and
    levels, while the rows of proposal_recall.csv and the scalars keep every size and level.
    """
    proposal_accumulator = create_proposal_recall_accumulator(levels=[3, 4], image_side=400)
    accumulate_proposal_recall(
        proposal_accumulator=proposal_accumulator,
        proposal_boxes=torch.tensor(data=[[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]]),
        proposal_levels=torch.tensor(data=[3, 4]), valid_proposal_mask=torch.tensor(data=[True, True]),
        ground_truth_boxes=torch.tensor(data=[[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 66.0, 60.0]]))
    full_recall = summarise_proposal_recall(proposal_accumulator=proposal_accumulator)
    short_recall = summarise_proposal_recall(proposal_accumulator=proposal_accumulator, size_report=False)
    assert short_recall["table"]["columns"] == ["Objects", "Count", "Recall@0.5", "Recall@0.75", "Proposals\nPer Image"]
    assert short_recall["table"]["rows"] == [["All Objects"] + full_recall["table"]["rows"][0][3:]]
    assert short_recall["table"]["section_breaks"] == []
    assert short_recall["table"]["legend"] == ("Share of the test objects overlapped by a proposal of the region "
                                               "proposal network by at least the IoU.")
    assert short_recall["rows"] == full_recall["rows"] and short_recall["scalars"] == full_recall["scalars"]
    assert len(full_recall["table"]["rows"]) == 1 + 5 + 2


def test_proposal_recall_thresholds_follow_the_detection_map() -> None:
    """
    Verifies that the stricter proposal recall uses the 0.75 overlap of the mAP@0.75 of the detections, so that the
    proposal recall and the detection tables read column against column: an object overlapped by 0.72 by its only
    proposal counts at 0.5 but not at 0.75, which a threshold of 0.7 would have counted.
    """
    proposal_accumulator = create_proposal_recall_accumulator(levels=[3], image_side=400)

    # One object of 100 x 100 pixels and one proposal covering its top 72 rows, an overlap of 0.72
    accumulate_proposal_recall(
        proposal_accumulator=proposal_accumulator, proposal_boxes=torch.tensor(data=[[0.0, 0.0, 100.0, 72.0]]),
        proposal_levels=torch.tensor(data=[3]), valid_proposal_mask=torch.tensor(data=[True]),
        ground_truth_boxes=torch.tensor(data=[[0.0, 0.0, 100.0, 100.0]]))
    proposal_recall = summarise_proposal_recall(proposal_accumulator=proposal_accumulator)

    # Found at 0.5, missed at 0.75, in the rows, the scalars and the columns of the report
    assert proposal_recall["rows"][0]["recall_50"] == 1.0 and proposal_recall["rows"][0]["recall_75"] == 0.0
    assert proposal_recall["scalars"]["Proposal Recall@0.75/all"] == 0.0
    assert "Recall@0.75" in proposal_recall["table"]["columns"]
