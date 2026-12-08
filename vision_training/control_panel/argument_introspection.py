"""
Reads the command line arguments of a script of the repository without running it, for the tools page of the control
panel (tool_catalog.py): run as a module in a process of its own, it starts the script as 'python -m <module>' would,
stops it when it parses its arguments and prints the description of its parser as JSON (every argument with its flags,
help, default, choices, number of values and type), so that the panel builds the form of every script from the script
itself and never drifts from it.
"""

import argparse
import json
import runpy
import sys

from typing import Any, Dict, List, Optional

# Marker of the JSON line printed, read by the panel among what the script may print while it is imported
DESCRIPTION_MARKER = "PARSER_DESCRIPTION_JSON:"


class ParserCaptured(Exception):
    """
    Raised in place of the parsing of the arguments of the script, to stop it once its parser is described.
    """


def describe_value(value: Any) -> Any:
    """
    Writes a default or a choice of an argument as JSON can hold it (paths and other objects as their text).

    Args:
        value (Any): The value.

    Returns:
        Any: The value, or its text.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [describe_value(value=item) for item in value]
    return str(value)


def describe_action(parser: argparse.ArgumentParser, action: argparse.Action) -> Optional[Dict[str, Any]]:
    """
    Describes one argument of a parser for the form of the tools page: its flags, its help with the default filled
    in, its default, whether it is required, its choices, its number of values, its kind (a value, a flag turned on or
    off, a boolean with its negative flag) and the name of its type.

    Args:
        parser (argparse.ArgumentParser): The parser.
        action (argparse.Action): The argument.

    Returns:
        Optional[Dict[str, Any]]: The description, None for the help argument.
    """
    if isinstance(action, argparse._HelpAction):
        return None
    if isinstance(action, argparse.BooleanOptionalAction):
        kind = "boolean_optional"
    elif isinstance(action, argparse._StoreTrueAction):
        kind = "store_true"
    elif isinstance(action, argparse._StoreFalseAction):
        kind = "store_false"
    else:
        kind = "value"
    help_text = action.help or ""
    if "%(" in help_text:
        help_text = parser._get_formatter()._expand_help(action)
    type_name = getattr(action.type, "__name__", None) if action.type is not None else "str"
    return {"dest": action.dest, "option_strings": list(action.option_strings), "help": help_text, "kind": kind,
            "default": describe_value(value=action.default), "required": bool(action.required),
            "choices": describe_value(value=list(action.choices)) if action.choices is not None else None,
            "nargs": action.nargs if isinstance(action.nargs, (str, int)) or action.nargs is None
            else str(action.nargs),
            "type": type_name, "metavar": describe_value(value=action.metavar)}


def capture_parser(parser: argparse.ArgumentParser, *args: Any, **keyword_arguments: Any) -> None:
    """
    Replaces the parsing of the arguments: prints the description of the parser and stops the script.

    Args:
        parser (argparse.ArgumentParser): The parser of the script.
        *args (Any): The arguments of the parsing, ignored.
        **keyword_arguments (Any): The keyword arguments of the parsing, ignored.

    Raises:
        ParserCaptured: Always, to stop the script.
    """
    arguments = [description for action in parser._actions
                 if (description := describe_action(parser=parser, action=action)) is not None]
    print(DESCRIPTION_MARKER + json.dumps(obj={"prog": parser.prog, "description": parser.description or "",
                                               "epilog": parser.epilog or "", "arguments": arguments}), flush=True)
    raise ParserCaptured()


def introspect_module(module_name: str) -> int:
    """
    Starts a script as 'python -m <module>' would, with the parsing of its arguments replaced by capture_parser.

    Args:
        module_name (str): The module of the script.

    Returns:
        int: 0 when the parser was described, 1 when the script ended without parsing arguments.
    """
    argparse.ArgumentParser.parse_args = capture_parser
    argparse.ArgumentParser.parse_known_args = capture_parser

    # The scripts printing their help when given no argument are captured there instead
    argparse.ArgumentParser.print_help = capture_parser
    sys.argv = [module_name]
    try:
        runpy.run_module(mod_name=module_name, run_name="__main__", alter_sys=True)
    except ParserCaptured:
        return 0
    return 1


if __name__ == "__main__":
    # The module described, given as the only argument (read before argparse is replaced)
    module_arguments: List[str] = sys.argv[1:]
    if len(module_arguments) != 1:
        print("Usage: python -m vision_training.control_panel.argument_introspection <module>", file=sys.stderr)
        sys.exit(2)
    sys.exit(introspect_module(module_name=module_arguments[0]))
