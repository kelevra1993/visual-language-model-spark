"""
Tests of the machine paths of the configurations (vision_training/configuration_processing/environment_paths.py): the
'.env' reader (comments, quotes, malformed lines refused with their numbers), the replacement of the '${NAME}'
placeholders of every path setting (literal paths, null values and published models kept, values that are not
absolute once replaced refused, a missing '.env' or variable reported once per variable with the settings using it, a
placeholder outside the path settings refused), the configuration loader replacing them before the paths are used, a
resumed run comparing its folders once replaced, and the tracked configurations of vision_training/configurations,
whose path settings all start with a placeholder.
"""

import json
import pytest
import yaml

from pathlib import Path
from typing import Any, Dict

from vision_training.configuration_processing import environment_paths
from vision_training.configuration_processing.configuration_loader import prepare_experiment_configuration
from vision_training.configuration_processing.configuration_values import ConfigurationError
from vision_training.configuration_processing.environment_paths import (FOLDER_SETTING_KEY_PATHS,
                                                                        expand_configuration_paths,
                                                                        expand_path_settings,
                                                                        find_placeholders_outside_path_settings,
                                                                        read_environment_file)
from vision_training.trainers.base_trainer import BaseTrainer
from vision_training.trainers.checkpointing import get_checkpoint_file, update_checkpoint_registry

# Tracked configurations of every task, and the classification configuration the loader tests copy
CONFIGURATIONS_FOLDER = Path(__file__).parents[2] / "vision_training" / "configurations"
TRACKED_CONFIGURATION_PATHS = sorted(CONFIGURATIONS_FOLDER.glob(pattern="*/configuration_*.yaml"))
CLASSIFICATION_CONFIGURATION_PATH = CONFIGURATIONS_FOLDER / "classification" / "configuration_synthetic_shapes.yaml"

# Variables written in the '.env' files of the tests
TEST_DATA_ROOT = "/test/data"
TEST_EXPERIMENTS_ROOT = "/test/experiments"

# Label mapping file of the loader tests, the COCO category identifiers 1 to 4 taken as the classes 0 to 3
TEST_LABEL_MAPPING = {"1": 0, "2": 1, "3": 2, "4": 3}


def write_environment_file(folder: Path, text: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    Writes a '.env' file in a test folder and points the loader at it, in place of the file of the test session.

    Args:
        folder (Path): The temporary folder of the test.
        text (str): The content of the file.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture restoring the module attribute after the test.

    Returns:
        Path: The written file.
    """
    environment_file_path = folder / ".env"
    environment_file_path.write_text(data=text, encoding="utf-8")
    monkeypatch.setattr(target=environment_paths, name="ENVIRONMENT_FILE_PATH", value=environment_file_path)
    return environment_file_path


def build_path_configuration() -> Dict[str, Any]:
    """
    Builds a configuration holding every kind of path setting: placeholders in the experiment and data folders, the
    label mapping file, the distillation folders and the pretrained source run of the backbone, a literal path in the
    temporal model, a published model in the classification head, and null values.

    Returns:
        Dict[str, Any]: The configuration, its sections as top-level keys.
    """
    return {"ExperimentConfiguration": {"experiment_folder": "${EXPERIMENTS_ROOT}/experiments",
                                        "train_data_folder": "${DATA_ROOT}/shapes/train",
                                        "validation_data_folder": "${DATA_ROOT}/shapes/validation",
                                        "test_data_folder": "/literal/shapes/test",
                                        "run_name_suffix": None,
                                        "tracking": {"activated": True, "tracking_uri": "${EXPERIMENTS_ROOT}/mlruns"}},
            "Data": {"label_mapping": {"mode": "multi_class",
                                       "mapping_file_path": "${DATA_ROOT}/shapes/label_mapping.json"}},
            "Distillation": {"teacher_experiment_folder": "${EXPERIMENTS_ROOT}/teacher",
                             "unlabelled_data_folder": None},
            "Backbone": {"pretrained": {"experiment_folder": "${EXPERIMENTS_ROOT}/pretrained/run"}},
            "TemporalModel": {"pretrained": {"experiment_folder": "/literal/run"}},
            "ClassificationHead": {"pretrained": {"experiment_folder": "pretrained_models/imagenet-classification"}}}


def test_environment_file_reads_comments_quotes_and_empty_values(tmp_path: Path) -> None:
    """
    The reader leaves out the blank and comment lines, takes a quoted value without its quotes (spaces allowed inside),
    keeps an '=' inside the value and gives an empty string for 'NAME='.
    """
    environment_file_path = tmp_path / ".env"
    environment_file_path.write_text(data="# Datasets\n\nDATA_ROOT=/data/root\n  EXPERIMENTS_ROOT = \"/runs/my runs\"\n"
                                          "SINGLE='/single'\nTRACKING=http://host:5000/?a=b\nEMPTY=\n",
                                     encoding="utf-8")

    variables = read_environment_file(environment_file_path=environment_file_path)

    assert variables == {"DATA_ROOT": "/data/root", "EXPERIMENTS_ROOT": "/runs/my runs", "SINGLE": "/single",
                         "TRACKING": "http://host:5000/?a=b", "EMPTY": ""}


def test_environment_file_refuses_every_malformed_line_with_its_number(tmp_path: Path) -> None:
    """
    A line without '=', an 'export' prefix, a name given twice, an unclosed quote and an unquoted value holding a space
    (an inline comment) are all refused at once, each with its line number, so that a typing mistake never leaves a path
    unset or wrong.
    """
    environment_file_path = tmp_path / ".env"
    environment_file_path.write_text(data="DATA_ROOT\nexport EXPERIMENTS_ROOT=/runs\nA=/a\nA=/b\nB=\"/b\n"
                                          "C=/c # comment\n", encoding="utf-8")

    with pytest.raises(ConfigurationError) as error:
        read_environment_file(environment_file_path=environment_file_path)

    assert [problem.split(":")[0] for problem in error.value.errors] == [
        f"{environment_file_path} line {line_number}" for line_number in [1, 2, 4, 5, 6]]
    assert "expected NAME=value" in error.value.errors[0]
    assert "without 'export'" in error.value.errors[1]
    assert "set twice" in error.value.errors[2]
    assert "opens a quote" in error.value.errors[3]
    assert "holds a space" in error.value.errors[4]


def test_path_placeholders_are_replaced_and_literal_paths_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Every path setting holding a placeholder takes the value of '.env', the tracking URI included, while a literal path,
    a published model 'pretrained_models/<name>' and the null values stay as written.
    """
    write_environment_file(folder=tmp_path, monkeypatch=monkeypatch,
                           text=f"DATA_ROOT={TEST_DATA_ROOT}\nEXPERIMENTS_ROOT={TEST_EXPERIMENTS_ROOT}\n")
    configuration = build_path_configuration()

    problems = expand_configuration_paths(configuration=configuration, strict=True)

    experiment_configuration = configuration["ExperimentConfiguration"]
    assert problems == []
    assert experiment_configuration["experiment_folder"] == f"{TEST_EXPERIMENTS_ROOT}/experiments"
    assert experiment_configuration["train_data_folder"] == f"{TEST_DATA_ROOT}/shapes/train"
    assert experiment_configuration["validation_data_folder"] == f"{TEST_DATA_ROOT}/shapes/validation"
    assert experiment_configuration["test_data_folder"] == "/literal/shapes/test"
    assert experiment_configuration["tracking"]["tracking_uri"] == f"{TEST_EXPERIMENTS_ROOT}/mlruns"
    assert configuration["Data"]["label_mapping"]["mapping_file_path"] == f"{TEST_DATA_ROOT}/shapes/label_mapping.json"
    assert configuration["Distillation"] == {"teacher_experiment_folder": f"{TEST_EXPERIMENTS_ROOT}/teacher",
                                             "unlabelled_data_folder": None}
    assert configuration["Backbone"]["pretrained"]["experiment_folder"] == f"{TEST_EXPERIMENTS_ROOT}/pretrained/run"
    assert configuration["TemporalModel"]["pretrained"]["experiment_folder"] == "/literal/run"
    assert configuration["ClassificationHead"]["pretrained"]["experiment_folder"] == \
        "pretrained_models/imagenet-classification"


def test_missing_environment_file_is_reported_once_per_variable(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Without '.env', every variable is reported once with every setting using it and the command creating the file, the
    values keeping their placeholders; the lenient mode returns the same problems instead of raising.
    """
    monkeypatch.setattr(target=environment_paths, name="ENVIRONMENT_FILE_PATH", value=tmp_path / ".env")
    configuration = build_path_configuration()

    with pytest.raises(ConfigurationError) as error:
        expand_configuration_paths(configuration=configuration, strict=True)
    lenient_problems = expand_configuration_paths(configuration=build_path_configuration(), strict=False)

    assert len(error.value.errors) == 2
    assert error.value.errors == lenient_problems
    experiments_problem = next(problem for problem in error.value.errors if "${EXPERIMENTS_ROOT}" in problem)
    for key_path in ["ExperimentConfiguration.experiment_folder", "ExperimentConfiguration.tracking.tracking_uri",
                     "Distillation.teacher_experiment_folder", "Backbone.pretrained.experiment_folder"]:
        assert f"'{key_path}'" in experiments_problem
    assert "run 'cp .env.example .env'" in experiments_problem
    assert configuration["ExperimentConfiguration"]["train_data_folder"] == "${DATA_ROOT}/shapes/train"


@pytest.mark.parametrize(argnames="environment_text, expected_problem", argvalues=[
    (f"EXPERIMENTS_ROOT={TEST_EXPERIMENTS_ROOT}\n", "${DATA_ROOT}, which is not set in"),
    (f"DATA_ROOT=\nEXPERIMENTS_ROOT={TEST_EXPERIMENTS_ROOT}\n", "${DATA_ROOT}, which is empty in"),
    (f"DATA_ROOT=~/Data\nEXPERIMENTS_ROOT={TEST_EXPERIMENTS_ROOT}\n", "not an absolute path")])
def test_unset_empty_and_relative_variables_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        environment_text: str, expected_problem: str) -> None:
    """
    A variable missing from '.env', empty in it, or holding a relative path (here '~/Data', '~' not being expanded)
    is refused, so that a training never reads or writes a folder relative to where it was launched.
    """
    write_environment_file(folder=tmp_path, text=environment_text, monkeypatch=monkeypatch)

    with pytest.raises(ConfigurationError) as error:
        expand_configuration_paths(configuration=build_path_configuration(), strict=True)

    assert any(expected_problem in problem for problem in error.value.errors), error.value.errors


def test_relative_uri_and_malformed_placeholders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The tracking URI may become a server address, not an absolute path, while a placeholder that does not hold a
    variable name and an unclosed '${' are refused.
    """
    write_environment_file(folder=tmp_path, text="SERVER=http://tracking:5000\nDATA_ROOT=/data\n",
                           monkeypatch=monkeypatch)
    configuration = {"ExperimentConfiguration": {"tracking": {"tracking_uri": "${SERVER}"},
                                                 "train_data_folder": "${DATA ROOT}/train",
                                                 "test_data_folder": "${DATA_ROOT/test"}}

    problems = expand_path_settings(configuration=configuration,
                                    environment=read_environment_file(environment_file_path=tmp_path / ".env"))

    assert configuration["ExperimentConfiguration"]["tracking"]["tracking_uri"] == "http://tracking:5000"
    assert len(problems) == 2
    assert "'${DATA ROOT}', which is not a placeholder of a variable name" in problems[0]
    assert "without its closing" in problems[1]


def test_placeholders_outside_the_path_settings_are_refused() -> None:
    """
    A placeholder written in a setting that is not a path setting is refused, nothing replacing it, while those of the
    path settings are not reported.
    """
    configuration = build_path_configuration()
    configuration["ExperimentConfiguration"]["run_name_suffix"] = "${SUFFIX}"
    configuration["Backbone"]["convolutions"] = [{"name": "${BLOCK}"}]

    problems = find_placeholders_outside_path_settings(configuration=configuration)

    assert len(problems) == 2
    assert problems[0].startswith("'ExperimentConfiguration.run_name_suffix' holds '${SUFFIX}'")
    assert problems[1].startswith("'Backbone.convolutions[0].name' holds '${BLOCK}'")


def write_placeholder_configuration(folder: Path) -> Path:
    """
    Writes the synthetic classification configuration with its paths under the variables of '.env', its label mapping
    file written under the data root of the test, so that the loader reads it once the placeholders are replaced.

    Args:
        folder (Path): The temporary folder of the test, the data root and the experiments root of its '.env'.

    Returns:
        Path: The written configuration.
    """
    configuration = yaml.safe_load(stream=CLASSIFICATION_CONFIGURATION_PATH.read_text(encoding="utf-8"))
    experiment_configuration = configuration["ExperimentConfiguration"]
    experiment_configuration["experiment_folder"] = "${EXPERIMENTS_ROOT}/experiments"
    for split_name in ["train", "validation", "test"]:
        experiment_configuration[f"{split_name}_data_folder"] = f"${{DATA_ROOT}}/shapes/{split_name}"
    configuration["Data"]["label_mapping"]["mapping_file_path"] = "${DATA_ROOT}/shapes/label_mapping.json"
    (folder / "data" / "shapes").mkdir(parents=True)
    (folder / "data" / "shapes" / "label_mapping.json").write_text(
        data=json.dumps(obj=TEST_LABEL_MAPPING), encoding="utf-8")
    configuration_path = folder / "configuration.yaml"
    configuration_path.write_text(data=yaml.safe_dump(data=configuration), encoding="utf-8")
    return configuration_path


def test_loader_replaces_the_placeholders_before_using_the_paths(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The configuration loader replaces the placeholders before converting the folders, copying the experiments root of
    the tracking and reading the label mapping file, which it would not find under the placeholder.
    """
    write_environment_file(folder=tmp_path, text=f"DATA_ROOT={tmp_path / 'data'}\nEXPERIMENTS_ROOT={tmp_path}\n",
                           monkeypatch=monkeypatch)

    experiment_configuration, model_configuration = prepare_experiment_configuration(
        configuration_path=write_placeholder_configuration(folder=tmp_path))

    assert experiment_configuration["experiment_folder"] == tmp_path / "experiments"
    assert experiment_configuration["tracking_root"] == tmp_path / "experiments"
    assert experiment_configuration["train_data_folder"] == tmp_path / "data" / "shapes" / "train"
    assert model_configuration["Data"]["label_mapping"]["mapping_file_path"] == \
        str(tmp_path / "data" / "shapes" / "label_mapping.json")
    assert "label_dictionary" in model_configuration["Data"]


def test_loader_without_environment_file_names_the_template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Without '.env', the loader refuses a configuration holding placeholders with the command creating the file from
    its template, before it looks for the label mapping file.
    """
    configuration_path = write_placeholder_configuration(folder=tmp_path)
    monkeypatch.setattr(target=environment_paths, name="ENVIRONMENT_FILE_PATH", value=tmp_path / ".env")

    with pytest.raises(ConfigurationError) as error:
        prepare_experiment_configuration(configuration_path=configuration_path)

    assert len(error.value.errors) == 2
    assert all("run 'cp .env.example .env'" in problem for problem in error.value.errors)


@pytest.mark.parametrize(argnames="configuration_path", argvalues=TRACKED_CONFIGURATION_PATHS,
                         ids=[f"{path.parent.name}/{path.name}" for path in TRACKED_CONFIGURATION_PATHS])
def test_tracked_configurations_hold_no_machine_path(configuration_path: Path) -> None:
    """
    Every tracked configuration writes its folders and files under '${DATA_ROOT}' or '${EXPERIMENTS_ROOT}' and holds no
    path of a home folder, so that it runs on another machine once its '.env' is written.
    """
    configuration = yaml.safe_load(stream=configuration_path.read_text(encoding="utf-8"))

    assert "/home/" not in configuration_path.read_text(encoding="utf-8")
    for key_path in FOLDER_SETTING_KEY_PATHS:
        parent = environment_paths.find_setting_parent(configuration=configuration, key_path=key_path)
        if parent is None or key_path[-1] not in parent or parent[key_path[-1]] is None:
            continue
        value = parent[key_path[-1]]
        if key_path[0] in ["ExperimentConfiguration", "Data", "Distillation"]:
            assert value.startswith(("${DATA_ROOT}/", "${EXPERIMENTS_ROOT}/")), (".".join(key_path), value)
        else:
            assert value.startswith(("${EXPERIMENTS_ROOT}/", "pretrained_models/")), (".".join(key_path), value)


def test_tracked_configuration_count() -> None:
    """
    The tracked configurations checked above are the 29 launch files of the task folders, so that a file moved out of
    the pattern is noticed.
    """
    assert len(TRACKED_CONFIGURATION_PATHS) == 29


def test_resumed_run_with_placeholders_reports_no_changed_setting(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A run saved by a start with literal folders and resumed with the same folders written as placeholders reports no
    changed setting and archives no configuration, while a folder that really moved is reported.
    """
    write_environment_file(folder=tmp_path, monkeypatch=monkeypatch,
                           text=f"DATA_ROOT={TEST_DATA_ROOT}\nEXPERIMENTS_ROOT={TEST_EXPERIMENTS_ROOT}\n")
    weights_directory = tmp_path / "run" / "Weights"
    get_checkpoint_file(weights_directory=weights_directory, iteration=10).parent.mkdir(parents=True)
    get_checkpoint_file(weights_directory=weights_directory, iteration=10).write_bytes(data=b"weights")
    update_checkpoint_registry(weights_directory=weights_directory, iteration=10)

    # Saved configuration with literal folders, launched one with the placeholders of the tracked file
    current_configuration = yaml.safe_load(stream=CLASSIFICATION_CONFIGURATION_PATH.read_text(encoding="utf-8"))
    saved_configuration = yaml.safe_load(stream=CLASSIFICATION_CONFIGURATION_PATH.read_text(encoding="utf-8"))
    expand_configuration_paths(configuration=saved_configuration, strict=True)
    current_path, saved_path = tmp_path / "current.yaml", tmp_path / "run" / "training_configuration.yaml"
    current_path.write_text(data=yaml.safe_dump(data=current_configuration), encoding="utf-8")
    saved_path.write_text(data=yaml.safe_dump(data=saved_configuration), encoding="utf-8")

    changes = BaseTrainer.compare_with_saved_configuration(self=None, initial_configuration_path=current_path,
                                                           saved_configuration_path=saved_path,
                                                           weights_directory=weights_directory)
    assert changes["changed_settings"] == [] and changes["archived_configuration_path"] is None

    # The data root of .env moved: the three data folders are reported as changed
    write_environment_file(folder=tmp_path, text=f"DATA_ROOT=/moved/data\nEXPERIMENTS_ROOT={TEST_EXPERIMENTS_ROOT}\n",
                           monkeypatch=monkeypatch)
    changes = BaseTrainer.compare_with_saved_configuration(self=None, initial_configuration_path=current_path,
                                                           saved_configuration_path=saved_path,
                                                           weights_directory=weights_directory)
    assert {"ExperimentConfiguration.train_data_folder", "Data.label_mapping.mapping_file_path"} <= \
        {key_path for key_path, _, _ in changes["changed_settings"]}
