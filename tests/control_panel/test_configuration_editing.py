"""
Tests of the configuration editing of the control panel (vision_training/control_panel/configuration_files.py): the
settings of a launch file are read line by line with their comments and their sections, and an edit replaces the
value of its line alone, the comments, the indentation and the other lines kept, so that the configurations page and
the sweeps never rewrite a launch file the way a YAML dump would.
"""

import pytest
import sys
import yaml

from pathlib import Path

from vision_training.control_panel.configuration_files import (BACKUP_FOLDER_NAME, normalize_number_text,
                                                               parse_setting_lines, replace_setting_values,
                                                               route_restore_backup, route_update_settings)
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest

CLASSIFICATION_CONFIGURATION_PATH = (Path(__file__).parents[2] / "vision_training" / "configurations" /
                                     "classification" / "configuration_synthetic_shapes.yaml")

# Small launch file with a description, a section, a nested section, a value with an inline comment, a quoted value
# holding a '#', choices in its comment and a block list
EXAMPLE_TEXT = """# Description of the file.
ExperimentConfiguration:
  # Learning rate of the optimizer.
  learning_rate: 1.0e-3  # inline comment
  # Mode, "constant" or "cosine".
  schedule: "constant"
  label: "a # b"
Data:
  image_settings:
    size: 256
  classes:
    - circle
    - square
"""


def test_parse_setting_lines_reads_sections_values_comments_and_blocks() -> None:
    """
    The settings are listed in the order of the file with their dotted keys, the comments above them, the choices
    quoted in their comments, and a setting followed by list items is a block, not a section.
    """
    parsed = parse_setting_lines(text=EXAMPLE_TEXT)
    settings = {setting["key"]: setting for setting in parsed["settings"]}
    assert parsed["description"] == "Description of the file."
    assert settings["ExperimentConfiguration"]["kind"] == "section"
    assert settings["ExperimentConfiguration.learning_rate"]["value"] == pytest.approx(1.0e-3)
    assert settings["ExperimentConfiguration.learning_rate"]["comment"] == "Learning rate of the optimizer."
    assert settings["ExperimentConfiguration.schedule"]["choices"] == ["constant", "cosine"]
    assert settings["ExperimentConfiguration.label"]["value"] == "a # b"
    assert settings["Data.image_settings.size"]["depth"] == 2
    assert settings["Data.classes"]["kind"] == "block"


def test_replace_setting_values_changes_only_the_edited_lines() -> None:
    """
    An edit changes the value of its line, keeps its inline comment and indentation, and leaves every other line as
    it was.
    """
    new_text = replace_setting_values(text=EXAMPLE_TEXT, changes={"ExperimentConfiguration.learning_rate": "3e-4",
                                                                  "Data.image_settings.size": "512"})
    old_lines, new_lines = EXAMPLE_TEXT.splitlines(), new_text.splitlines()
    changed_lines = [(old_line, new_line) for old_line, new_line in zip(old_lines, new_lines) if old_line != new_line]
    assert changed_lines == [("  learning_rate: 1.0e-3  # inline comment", "  learning_rate: 3.0e-4 # inline comment"),
                             ("    size: 256", "    size: 512")]
    assert yaml.safe_load(new_text)["Data"]["image_settings"]["size"] == 512


@pytest.mark.parametrize(argnames="typed, written", argvalues=[("3e-4", "3.0e-4"), ("1e3", "1.0e+3"),
                                                              ("-2.5E-3", "-2.5E-3"), ("1.5e3", "1.5e+3"),
                                                              ("0.001", "0.001"), ("\"1e3\"", "\"1e3\""),
                                                              ("constant", "constant")])
def test_normalize_number_text_writes_numbers_pyyaml_reads_as_numbers(typed: str, written: str) -> None:
    """
    A number typed in scientific notation, which PyYAML would read as a text, is written with a dot in its mantissa
    and a sign in its exponent; a quoted text and every other value are kept.

    Args:
        typed (str): The value typed.
        written (str): The value written.
    """
    assert normalize_number_text(value_text=typed) == written
    if written[0] != "\"" and written != "constant":
        assert isinstance(yaml.safe_load(written), float)


@pytest.mark.parametrize(argnames="changes", argvalues=[{"ExperimentConfiguration": "1"}, {"Data.classes": "[a]"},
                                                        {"Unknown.setting": "1"},
                                                        {"ExperimentConfiguration.schedule": "\"open"},
                                                        {"ExperimentConfiguration.schedule": "a\nb"}])
def test_replace_setting_values_refuses_sections_blocks_unknown_keys_and_invalid_values(changes: dict) -> None:
    """
    A section, a block list, an unknown key, a value that is not valid YAML or that spans two lines is refused.

    Args:
        changes (dict): The refused change.
    """
    with pytest.raises(PanelError):
        replace_setting_values(text=EXAMPLE_TEXT, changes=changes)


def test_replace_setting_values_on_a_launch_file_of_the_repository() -> None:
    """
    On a real launch file, every value read back after an edit is the new one and the file parses as before
    otherwise.
    """
    text = CLASSIFICATION_CONFIGURATION_PATH.read_text()
    new_text = replace_setting_values(text=text, changes={"ExperimentConfiguration.learning_rate": "5e-4",
                                                          "ExperimentConfiguration.batch_size": "8"})
    old_configuration, new_configuration = yaml.safe_load(text), yaml.safe_load(new_text)
    assert new_configuration["ExperimentConfiguration"]["learning_rate"] == pytest.approx(5e-4)
    assert new_configuration["ExperimentConfiguration"]["batch_size"] == 8
    old_configuration["ExperimentConfiguration"].update({"learning_rate": 5e-4, "batch_size": 8})
    assert new_configuration == old_configuration
    assert len(new_text.splitlines()) == len(text.splitlines())


def test_restore_backup_writes_the_backup_back_and_keeps_the_replaced_file(tmp_path: Path) -> None:
    """
    Restoring a backup from the Backups tab writes it back over its launch file and backs the replaced file up, so
    that the restore can be undone; a file outside the backups folder and a backup of another launch file of the same
    name (another task folder) are refused.

    Args:
        tmp_path (Path): The folder of the launch file and the state folder of the panel.
    """
    configuration_path = tmp_path / "configurations" / "example.yaml"
    configuration_path.parent.mkdir()
    configuration_path.write_text(EXAMPLE_TEXT)
    context = PanelContext(repository_root=tmp_path, python_executable=Path(sys.executable), experiments_roots=[],
                           readable_roots=[tmp_path], state_folder=tmp_path / "state", host="127.0.0.1", port=0)

    # A first save leaves the original text as a backup, then the restore brings it back
    saved = route_update_settings(request=PanelRequest(path="/api/configurations/update", query={}, body={
        "path": str(configuration_path), "changes": {"Data.image_settings.size": "512"}}, context=context))
    assert "size: 512" in configuration_path.read_text()
    restored = route_restore_backup(request=PanelRequest(path="/api/configurations/restore_backup", query={}, body={
        "path": str(configuration_path), "backup": saved["backup"]}, context=context))
    assert configuration_path.read_text() == EXAMPLE_TEXT
    assert "size: 512" in Path(restored["backup"]).read_text()
    assert len(list((tmp_path / "state" / BACKUP_FOLDER_NAME).glob("*.yaml"))) == 2

    # A file outside the backups folder is refused and the launch file left as it is
    foreign_path = tmp_path / "configurations" / "other_example.yaml"
    foreign_path.write_text(EXAMPLE_TEXT.replace("256", "128"))
    with pytest.raises(PanelError, match="is not a backup"):
        route_restore_backup(request=PanelRequest(path="/api/configurations/restore_backup", query={}, body={
            "path": str(configuration_path), "backup": str(foreign_path)}, context=context))

    # A backup of a launch file of the same name in another folder is refused
    same_name_path = tmp_path / "other_task" / "example.yaml"
    same_name_path.parent.mkdir()
    same_name_path.write_text(EXAMPLE_TEXT.replace("256", "64"))
    other_saved = route_update_settings(request=PanelRequest(path="/api/configurations/update", query={}, body={
        "path": str(same_name_path), "changes": {"Data.image_settings.size": "32"}}, context=context))
    with pytest.raises(PanelError, match="was not recorded as a backup"):
        route_restore_backup(request=PanelRequest(path="/api/configurations/restore_backup", query={}, body={
            "path": str(configuration_path), "backup": other_saved["backup"]}, context=context))
    assert configuration_path.read_text() == EXAMPLE_TEXT
