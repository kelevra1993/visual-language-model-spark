"""
Tools page of the control panel: every script of the repository taking command line arguments (the modules of
vision_training/ and scripts/ building an argparse parser and run as '__main__'), grouped by category, each described
by its own parser (argument_introspection.py, run in a process of its own and cached in the state folder until the
script changes), so that the page builds its form from the script and launches it as a job with the values typed in.
The ImageNet download and the scripts the panel serves itself (the temperature explorer, the panel) are left out.
"""

import json
import re
import shlex
import subprocess
import threading

from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List, Optional

from vision_training.control_panel.argument_introspection import DESCRIPTION_MARKER
from vision_training.control_panel.job_manager import get_job_manager
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest

# Folders searched for scripts, relative to the repository
SCRIPT_FOLDERS = ["vision_training", "scripts"]

# Scripts left out: the ImageNet download (its dataset folders are never touched from the panel), the servers run by
# the services page, the panel itself and its helpers
EXCLUDED_MODULES = {"vision_training.data.classification.imagenet_download",
                    "scripts.evaluation.serve_temperature_explorer"}
EXCLUDED_PREFIXES = ("vision_training.control_panel.",)

# Category of every folder of scripts, the first matching prefix giving it
CATEGORY_PREFIXES = [("vision_training.main", "Training"), ("vision_training.check_configuration", "Configurations"),
                     ("scripts.configuration_processing", "Configurations"), ("vision_training.data", "Data"),
                     ("scripts.data", "Data"), ("scripts.evaluation", "Evaluation"),
                     ("scripts.embedding", "Evaluation"),
                     ("vision_training.deployment", "Deployment"), ("scripts.deployment", "Deployment"),
                     ("scripts.models", "Models")]

# Scripts that publish outside the machine, launched only after a confirmation of the page
OUTWARD_MODULES = {"scripts.models.publish_pretrained_model"}

# Parallel introspections at the first listing, the file of the cache in the state folder and its lock
INTROSPECTION_WORKERS = 6
CACHE_FILE_NAME = "tool_catalog_cache.json"
CATALOG_LOCK = threading.Lock()

# A script: it builds a parser and runs as '__main__'
PARSER_PATTERN = re.compile(pattern=r"argparse\.ArgumentParser\(|ArgumentParser\(")
MAIN_PATTERN = re.compile(pattern=r"^if __name__ == [\"']__main__[\"']:", flags=re.MULTILINE)


def find_script_modules(repository_root: Path) -> List[Dict[str, Any]]:
    """
    Finds the scripts of the repository taking arguments, with their module name, category and file.

    Args:
        repository_root (Path): The repository.

    Returns:
        List[Dict[str, Any]]: 'module', 'category', 'path' and 'modified', sorted by category and module.
    """
    scripts = []
    for folder_name in SCRIPT_FOLDERS:
        for script_path in (repository_root / folder_name).rglob("*.py"):
            module = ".".join(script_path.relative_to(repository_root).with_suffix("").parts)
            if module in EXCLUDED_MODULES or module.startswith(EXCLUDED_PREFIXES) or "__pycache__" in module:
                continue
            text = script_path.read_text(errors="replace")
            if PARSER_PATTERN.search(string=text) is None or MAIN_PATTERN.search(string=text) is None:
                continue
            category = next((name for prefix, name in CATEGORY_PREFIXES if module.startswith(prefix)), "Other")
            scripts.append({"module": module, "category": category, "path": str(script_path),
                            "modified": script_path.stat().st_mtime})
    return sorted(scripts, key=lambda script: (script["category"], script["module"]))


def introspect_script(context: PanelContext, module: str) -> Dict[str, Any]:
    """
    Describes the parser of a script by running argument_introspection.py on it in a process of its own.

    Args:
        context (PanelContext): The context of the panel.
        module (str): The module of the script.

    Returns:
        Dict[str, Any]: The parser description ('prog', 'description', 'epilog', 'arguments'), or 'error' with the
            output of a script that could not be described.
    """
    completed = subprocess.run(args=[str(context.python_executable), "-m",
                                     "vision_training.control_panel.argument_introspection", module],
                               cwd=context.repository_root, capture_output=True, text=True, timeout=180)
    for line in completed.stdout.splitlines():
        if line.startswith(DESCRIPTION_MARKER):
            return json.loads(line[len(DESCRIPTION_MARKER):])
    return {"error": (completed.stdout + completed.stderr)[-4000:] or f"exit code {completed.returncode}"}


def build_catalog(context: PanelContext) -> List[Dict[str, Any]]:
    """
    Gives every script with the description of its parser, the descriptions cached in the state folder and made again
    only for the scripts changed since (several at once at the first listing).

    Args:
        context (PanelContext): The context of the panel.

    Returns:
        List[Dict[str, Any]]: The scripts of find_script_modules with their 'parser' and the 'outward' flag.
    """
    cache_path = context.state_folder / CACHE_FILE_NAME
    with CATALOG_LOCK:
        cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
        scripts = find_script_modules(repository_root=context.repository_root)
        stale_modules = [script["module"] for script in scripts
                         if cache.get(script["module"], {}).get("modified") != script["modified"] or
                         "error" in cache.get(script["module"], {}).get("parser", {"error": ""})]
        with ThreadPoolExecutor(max_workers=INTROSPECTION_WORKERS) as executor:
            futures = {module: executor.submit(introspect_script, context=context, module=module)
                       for module in stale_modules}
            parsers = {module: future.result() for module, future in futures.items()}
        for script in scripts:
            if script["module"] in parsers:
                cache[script["module"]] = {"modified": script["modified"], "parser": parsers[script["module"]]}
        cache_path.write_text(json.dumps(obj=cache))
    return [{**script, "parser": cache[script["module"]]["parser"], "outward": script["module"] in OUTWARD_MODULES}
            for script in scripts]


def build_arguments(parser_description: Dict[str, Any], values: Dict[str, Any]) -> List[str]:
    """
    Writes the command line arguments of a script from the values of its form: a flag for a boolean argument turned on
    (or its negative flag), the option followed by its values otherwise, an empty value leaving the argument to its
    default.

    Args:
        parser_description (Dict[str, Any]): The parser of the script (argument_introspection.py).
        values (Dict[str, Any]): The values of the form, keyed by argument destination: a boolean for the flags, a
            text (or a list of texts for the arguments taking several values).

    Returns:
        List[str]: The arguments, in the order of the parser.

    Raises:
        PanelError: If a required argument is empty or a value is not one of its choices.
    """
    arguments: List[str] = []
    for argument in parser_description["arguments"]:
        value = values.get(argument["dest"])
        option = argument["option_strings"][0] if argument["option_strings"] else None
        if argument["kind"] in ["store_true", "store_false"]:
            if value is True:
                arguments.append(option)
            continue
        if argument["kind"] == "boolean_optional":
            if value is not None and value != "" and bool(value) != bool(argument["default"]):
                arguments.append(option if value else argument["option_strings"][1])
            continue

        # Values of the argument: several for the arguments taking a list, one otherwise
        if isinstance(value, list):
            items = [str(item).strip() for item in value if str(item).strip()]
        elif value is None or str(value).strip() == "":
            items = []
        elif argument["nargs"] in ["+", "*"] or isinstance(argument["nargs"], int):
            items = shlex.split(str(value))
        else:
            items = [str(value).strip()]
        if not items:
            if argument["required"]:
                raise PanelError(message=f"The argument {option or argument['dest']} is required.")
            continue
        if argument["choices"] is not None:
            for item in items:
                if item not in [str(choice) for choice in argument["choices"]]:
                    raise PanelError(message=f"The value {item!r} of {option or argument['dest']} is not one of "
                                             f"{argument['choices']}.")
        if option is not None:
            arguments.append(option)
        arguments += items
    return arguments


def find_tool(context: PanelContext, module: str) -> Dict[str, Any]:
    """
    Finds a script of the catalog with its parser.

    Args:
        context (PanelContext): The context of the panel.
        module (str): The module.

    Returns:
        Dict[str, Any]: The catalog entry.

    Raises:
        PanelError: If the module is not a script of the catalog, or its parser could not be described.
    """
    tool = next((entry for entry in build_catalog(context=context) if entry["module"] == module), None)
    if tool is None:
        raise PanelError(message=f"No script {module} in the catalog.", status=HTTPStatus.NOT_FOUND)
    if "error" in tool["parser"]:
        raise PanelError(message=f"The arguments of {module} could not be read: {tool['parser']['error']}")
    return tool


def route_list_tools(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers every script of the repository with the description of its arguments.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'tools'.
    """
    return {"tools": build_catalog(context=request.context)}


def route_tool_command(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the command a form would launch, shown under the form so that it can be copied to a terminal.

    Args:
        request (PanelRequest): The request, with 'module' and 'values' in the body.

    Returns:
        Dict[str, Any]: 'arguments' and 'command' (one line, quoted for a shell, run from the repository root).
    """
    tool = find_tool(context=request.context, module=request.require_body(name="module"))
    arguments = build_arguments(parser_description=tool["parser"], values=request.require_body(name="values"))
    return {"arguments": arguments,
            "command": shlex.join([".venv/bin/python", "-m", tool["module"]] + arguments)}


def route_launch_tool(request: PanelRequest) -> Dict[str, Any]:
    """
    Launches a script with the values of its form as a job; a script publishing outside the machine needs 'confirmed'.

    Args:
        request (PanelRequest): The request, with 'module', 'values' and optional 'confirmed', 'title', 'kind' and
            'related' in the body.

    Returns:
        Dict[str, Any]: The job description.

    Raises:
        PanelError: If an outward script is launched without confirmation.
    """
    tool = find_tool(context=request.context, module=request.require_body(name="module"))
    if tool["outward"] and not request.body.get("confirmed", False):
        raise PanelError(message=f"{tool['module']} publishes outside this machine; confirm the launch.")
    arguments = build_arguments(parser_description=tool["parser"], values=request.require_body(name="values"))
    command = [str(request.context.python_executable), "-m", tool["module"]] + arguments
    title: Optional[str] = request.body.get("title")
    return get_job_manager(context=request.context).launch_job(
        kind=request.body.get("kind", tool["category"].lower()), title=title or tool["module"].split(".")[-1],
        command=command, related={**request.body.get("related", {}), "module": tool["module"]})


ROUTES = {("GET", "/api/tools/list"): route_list_tools,
          ("POST", "/api/tools/command"): route_tool_command,
          ("POST", "/api/tools/launch"): route_launch_tool}
