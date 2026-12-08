"""
Tests of the scripts page of the control panel: the parser of a script is described by running it in a process of its
own until it parses its arguments (vision_training/control_panel/argument_introspection.py), and the values of the
form are written back as the command line of the script (build_arguments of tool_catalog.py), so that every form
follows the parser of its script.
"""

import argparse
import json
import os
import subprocess
import sys

import pytest

from pathlib import Path

from vision_training.control_panel.argument_introspection import DESCRIPTION_MARKER, describe_action
from vision_training.control_panel.panel_server import PanelError
from vision_training.control_panel.tool_catalog import build_arguments

REPOSITORY_ROOT = Path(__file__).parents[2]

# Script described by the introspection test, which would fail loudly if it ran past the parsing of its arguments
EXAMPLE_SCRIPT = '''"""Example script."""
import argparse

parser = argparse.ArgumentParser(description="Example script.")
parser.add_argument("--experiment_folder", type=str, required=True, help="Run folder.")
parser.add_argument("--iterations", type=int, nargs="+", default=[1], help="Iterations, default %(default)s.")
parser.add_argument("--split", choices=["test", "validation"], default="test")
parser.add_argument("--verbose", action="store_true")
parser.add_argument("--parity", action=argparse.BooleanOptionalAction, default=True)
arguments = parser.parse_args()
raise RuntimeError("The script ran past the parsing of its arguments.")
'''


def build_example_parser() -> argparse.ArgumentParser:
    """
    Builds the parser of EXAMPLE_SCRIPT, for the tests of build_arguments without a process.

    Returns:
        argparse.ArgumentParser: The parser.
    """
    parser = argparse.ArgumentParser(description="Example script.")
    parser.add_argument("--experiment_folder", type=str, required=True, help="Run folder.")
    parser.add_argument("--iterations", type=int, nargs="+", default=[1], help="Iterations, default %(default)s.")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--parity", action=argparse.BooleanOptionalAction, default=True)
    return parser


def describe_parser(parser: argparse.ArgumentParser) -> dict:
    """
    Describes a parser as argument_introspection.py prints it.

    Args:
        parser (argparse.ArgumentParser): The parser.

    Returns:
        dict: The description with its 'arguments'.
    """
    return {"arguments": [description for action in parser._actions
                          if (description := describe_action(parser=parser, action=action)) is not None]}


def test_introspection_describes_a_script_without_running_it(tmp_path: Path) -> None:
    """
    The introspection of a module prints the description of its parser (flags, kinds, defaults, choices, the help
    with its default filled in) and stops the script before its body runs.

    Args:
        tmp_path (Path): Folder of the example module.
    """
    (tmp_path / "example_panel_script.py").write_text(EXAMPLE_SCRIPT)
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(REPOSITORY_ROOT)])}
    completed = subprocess.run(args=[sys.executable, "-m", "vision_training.control_panel.argument_introspection",
                                     "example_panel_script"], cwd=REPOSITORY_ROOT, env=environment,
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    description_lines = [line for line in completed.stdout.splitlines() if line.startswith(DESCRIPTION_MARKER)]
    description = json.loads(description_lines[0][len(DESCRIPTION_MARKER):])
    arguments = {argument["dest"]: argument for argument in description["arguments"]}
    assert description["description"] == "Example script."
    assert list(arguments) == ["experiment_folder", "iterations", "split", "verbose", "parity"]
    assert arguments["experiment_folder"]["required"] is True
    assert arguments["iterations"]["help"] == "Iterations, default [1]."
    assert arguments["split"]["choices"] == ["test", "validation"]
    assert arguments["verbose"]["kind"] == "store_true"
    assert arguments["parity"]["kind"] == "boolean_optional"


def test_build_arguments_writes_the_command_line_of_the_form() -> None:
    """
    Values become their options, several values follow one option, a flag turned on is written alone, a boolean set
    to its default is left out and set against it gives its negative flag, an empty value keeps the default.
    """
    parser_description = describe_parser(parser=build_example_parser())
    arguments = build_arguments(parser_description=parser_description,
                                values={"experiment_folder": "/runs/a b", "iterations": "1000 2000", "split": "",
                                        "verbose": True, "parity": False})
    assert arguments == ["--experiment_folder", "/runs/a b", "--iterations", "1000", "2000", "--verbose",
                         "--no-parity"]
    parsed = build_example_parser().parse_args(args=arguments)
    assert parsed.iterations == [1000, 2000] and parsed.parity is False and parsed.split == "test"
    assert build_arguments(parser_description=parser_description,
                           values={"experiment_folder": "/runs/a", "parity": True}) == ["--experiment_folder",
                                                                                         "/runs/a"]


@pytest.mark.parametrize(argnames="values", argvalues=[{"experiment_folder": ""},
                                                       {"experiment_folder": "/runs/a", "split": "train"}])
def test_build_arguments_refuses_missing_required_and_unknown_choices(values: dict) -> None:
    """
    A required argument left empty and a value that is not one of the choices are refused before any launch.

    Args:
        values (dict): The values of the form.
    """
    with pytest.raises(PanelError):
        build_arguments(parser_description=describe_parser(parser=build_example_parser()), values=values)
