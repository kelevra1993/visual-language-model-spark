"""
Tests of scripts/deployment/estimate_export_sizes.py, which the Export Sizes page of the control panel runs: the
configurations of the repository are estimated on the CPU one after the other into a JSON file, an invalid
configuration is reported with its problems and without sizes, and a missing file stops the script before any estimate.
"""

import json

import pytest

from pathlib import Path

from scripts.deployment.estimate_export_sizes import estimate_export_sizes_of_configurations

CONFIGURATIONS_FOLDER = Path(__file__).parents[3] / "vision_training" / "configurations"
CLASSIFICATION_CONFIGURATION_PATH = CONFIGURATIONS_FOLDER / "classification" / "configuration_synthetic_shapes.yaml"
DETECTION_CONFIGURATION_PATH = CONFIGURATIONS_FOLDER / "object_detection" / "configuration_synthetic_shapes.yaml"


def test_estimates_are_written_for_every_configuration(tmp_path: Path, synthetic_data_root: Path) -> None:
    """
    The classifier and the detector get the size of every format, their checkpoint larger than their FP32 weights and
    their FP16 weights about half of them; a configuration with an unknown optimizer gets its problem instead of sizes;
    the JSON file is complete.

    Args:
        tmp_path (Path): Folder of the JSON file and of the invalid configuration.
        synthetic_data_root (Path): The label mapping files of the synthetic datasets, read by the
            synthetic configurations.
    """
    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text(CLASSIFICATION_CONFIGURATION_PATH.read_text().replace('optimizer: "adam"',
                                                                                  'optimizer: "rmsprop"'))
    output_json = tmp_path / "estimates.json"
    records = estimate_export_sizes_of_configurations(
        configuration_paths=[CLASSIFICATION_CONFIGURATION_PATH, DETECTION_CONFIGURATION_PATH, invalid_path],
        output_json=output_json, threads=2)
    written = json.loads(output_json.read_text())
    assert written["complete"] is True and written["records"] == json.loads(json.dumps(records))
    for record, task in zip(records[:2], ["classification", "object_detection"]):
        sizes = {row["label"]: row["lowest_bytes"] for row in record["rows"]}
        assert record["task"] == task and record["errors"] == [] and record["exported_parameters"] > 0
        assert sizes["Training Checkpoint"] > sizes["PyTorch FP32 Weights"]
        assert sizes["PyTorch FP16 Weights"] == pytest.approx(sizes["PyTorch FP32 Weights"] / 2, rel=0.05)
    assert records[2]["rows"] == [] and "rmsprop" in records[2]["errors"][0]


def test_missing_configuration_stops_before_any_estimate(tmp_path: Path) -> None:
    """
    A configuration file that does not exist raises before the first estimate, so that no JSON file is written.

    Args:
        tmp_path (Path): Folder of the JSON file.
    """
    with pytest.raises(FileNotFoundError):
        estimate_export_sizes_of_configurations(configuration_paths=[CLASSIFICATION_CONFIGURATION_PATH,
                                                                     tmp_path / "missing.yaml"],
                                                output_json=tmp_path / "estimates.json", threads=1)
    assert not (tmp_path / "estimates.json").exists()
