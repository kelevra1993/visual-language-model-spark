"""
Configuration files of the control panel: the launch files of every task (vision_training/configurations and the
tutorial run configurations) listed by task and folder, read as text and as a list of settings with the comment written
above each one, edited setting by setting (the value of its line replaced, every comment kept) or as a whole text,
created from another file, checked as a training would load them (the run name and the run folder they give, whether
that run exists and where it would resume), compared with another configuration (a launch file with the saved
configuration of a run), and launched as a training, at once or through the training queue (job_manager.py); the
saved configuration of a run is relaunched from a copy in '<state folder>/resume_configurations/' to resume it. Every
overwritten file is first copied to '<state folder>/configuration_backups/', from where it can be restored.
"""

import io
import re
import shutil
import subprocess
import time

from contextlib import redirect_stdout
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from vision_training.configuration_processing.configuration_changes import (find_changed_settings,
                                                                            format_setting_value)
from vision_training.configuration_processing.configuration_loader import (load_configuration,
                                                                           prepare_experiment_configuration)
from vision_training.configuration_processing.configuration_values import ConfigurationError
from vision_training.configuration_processing.run_name import build_run_name
from vision_training.control_panel.job_manager import get_job_manager
from vision_training.control_panel.panel_server import PanelContext, PanelError, PanelRequest, check_readable_path
from vision_training.control_panel.run_discovery import (ACTIVE_RUN_SECONDS, RUN_CONFIGURATION_FILE_NAME,
                                                         check_run_folder, find_last_activity)
from vision_training.trainers.checkpointing import get_checkpoint_iterations

# Folders of the launch files, relative to the repository, and the folders of backups left out
LAUNCH_FILE_FOLDERS = ["vision_training/configurations", "tutorials/run_configurations"]
SKIPPED_FOLDER_NAMES = {"previous_configurations", "__pycache__"}

# Folders of the copies of the overwritten files and of the saved configurations of the resumed runs, in the state
# folder
BACKUP_FOLDER_NAME = "configuration_backups"
RESUME_FOLDER_NAME = "resume_configurations"

# Line of a setting ('<indent><key>: <value> # <comment>'), a comment line and an item of a block list
SETTING_LINE_PATTERN = re.compile(pattern=r"^(?P<indent>\s*)(?P<key>[A-Za-z0-9_.\-]+):(?P<rest>.*)$")
COMMENT_LINE_PATTERN = re.compile(pattern=r"^\s*#\s?(?P<text>.*)$")
BLOCK_ITEM_PATTERN = re.compile(pattern=r"^\s*-\s")

# Task of a launch file, read without loading it
TASK_PATTERN = re.compile(pattern=r"^\s+task:\s*\"?([a-z_]+)\"?", flags=re.MULTILINE)

# Quoted choices named in the comment of a setting, offered as suggestions by the form
QUOTED_CHOICE_PATTERN = re.compile(pattern=r"\"([A-Za-z0-9_\-.]+)\"")

# Number in scientific notation, which PyYAML (YAML 1.1) reads as a text unless its mantissa has a dot and its exponent
# a sign ('3e-4' is a text, '3.0e-4' a number)
SCIENTIFIC_NUMBER_PATTERN = re.compile(pattern=r"^(?P<mantissa>[-+]?[0-9]+(\.[0-9]*)?)[eE](?P<exponent>[-+]?[0-9]+)$")


def split_inline_comment(text: str) -> Tuple[str, str]:
    """
    Splits the part of a line after 'key:' into its value and its inline comment, a '#' inside quotes belonging to the
    value.

    Args:
        text (str): The text after the colon.

    Returns:
        Tuple[str, str]: The value text (stripped) and the comment (with its '#', empty without one).
    """
    quote_character = None
    for index, character in enumerate(text):
        if quote_character is not None:
            if character == quote_character:
                quote_character = None
        elif character in "\"'":
            quote_character = character
        elif character == "#" and (index == 0 or text[index - 1] in " \t"):
            return text[:index].strip(), text[index:]
    return text.strip(), ""


def parse_setting_lines(text: str) -> Dict[str, Any]:
    """
    Reads the settings of a configuration text line by line, with the comment written above each one, so that the form
    shows every setting with its explanation and an edit replaces the value of its line alone. A setting without value
    on its line is a section (its settings follow, indented) or a block list or mapping (its items follow, edited as
    text). Values are parsed as YAML.

    Args:
        text (str): The configuration text.

    Returns:
        Dict[str, Any]: 'description' (the comment lines above the first setting) and 'settings', in the order of the
            file: 'key' (dotted path), 'name', 'depth', 'line_index', 'kind' ('section', 'value' or 'block'),
            'value_text', 'value' (parsed, None for a section), 'comment' and 'choices' (quoted words of the comment).
    """
    settings: List[Dict[str, Any]] = []
    pending_comments: List[str] = []
    description_lines: List[str] = []
    section_stack: List[Tuple[int, str]] = []
    for line_index, line in enumerate(text.splitlines()):
        comment_match = COMMENT_LINE_PATTERN.match(string=line)
        if not line.strip():
            continue
        if comment_match is not None:
            pending_comments.append(comment_match.group("text"))
            continue

        # An item of a block list turns the setting above into a block edited as text
        if BLOCK_ITEM_PATTERN.match(string=line):
            if settings and settings[-1]["kind"] in ["section", "block"]:
                settings[-1]["kind"] = "block"
            pending_comments = []
            continue
        setting_match = SETTING_LINE_PATTERN.match(string=line)
        if setting_match is None:
            pending_comments = []
            continue
        if not settings and not section_stack:
            description_lines, pending_comments = pending_comments, []

        # Sections closed by a setting indented as much as they are
        indent = len(setting_match.group("indent"))
        while section_stack and section_stack[-1][0] >= indent:
            section_stack.pop()
        name = setting_match.group("key")
        key = ".".join([section_name for _, section_name in section_stack] + [name])
        value_text, _ = split_inline_comment(text=setting_match.group("rest"))
        comment = " ".join(pending_comments).strip()
        pending_comments = []

        # A setting without value opens a section; a nested mapping inside a block item stays part of its block
        if settings and settings[-1]["kind"] == "block" and indent > settings[-1]["indent"] and \
                key.startswith(settings[-1]["key"] + "."):
            continue
        if not value_text:
            settings.append({"key": key, "name": name, "depth": len(section_stack), "indent": indent,
                             "line_index": line_index, "kind": "section", "value_text": "", "value": None,
                             "comment": comment, "choices": []})
            section_stack.append((indent, name))
            continue
        try:
            value = yaml.safe_load(value_text)
        except yaml.YAMLError:
            value = value_text
        settings.append({"key": key, "name": name, "depth": len(section_stack), "indent": indent,
                         "line_index": line_index, "kind": "value", "value_text": value_text,
                         "value": value if isinstance(value, (str, int, float, bool, list, type(None))) else value_text,
                         "comment": comment,
                         "choices": list(dict.fromkeys(QUOTED_CHOICE_PATTERN.findall(string=comment)))})

    # A section whose lines turned out to be a block list is not a section
    return {"description": " ".join(description_lines).strip(), "settings": settings}


def normalize_number_text(value_text: str) -> str:
    """
    Writes a number typed in scientific notation the way PyYAML reads it as a number ('3e-4' as '3.0e-4', '1e3' as
    '1.0e+3'), so that a value typed in the configurations page or swept by a sweep reaches the training as a number
    and not as a text; every other value is returned as it was typed.

    Args:
        value_text (str): The value, as YAML text.

    Returns:
        str: The value, its scientific notation readable by PyYAML.
    """
    match = SCIENTIFIC_NUMBER_PATTERN.match(string=value_text.strip())
    if match is None or not isinstance(yaml.safe_load(value_text), str):
        return value_text
    mantissa, exponent = match.group("mantissa"), match.group("exponent")
    mantissa = mantissa if "." in mantissa else f"{mantissa}.0"
    exponent = exponent if exponent[0] in "+-" else f"+{exponent}"
    return f"{mantissa}e{exponent}"


def replace_setting_values(text: str, changes: Dict[str, str]) -> str:
    """
    Replaces the values of settings in a configuration text, each on its own line, the indentation and the inline
    comment kept (a number in scientific notation written so that PyYAML reads a number, normalize_number_text), and
    checks that the result is still valid YAML holding the new values.

    Args:
        text (str): The configuration text.
        changes (Dict[str, str]): The new value of every changed setting, as YAML text, keyed by dotted key.

    Returns:
        str: The new text.

    Raises:
        PanelError: If a setting is not a value of the file, a new value is not valid YAML, or the result does not
            parse.
    """
    lines = text.splitlines(keepends=True)
    settings = {setting["key"]: setting for setting in parse_setting_lines(text=text)["settings"]}
    for key, typed_value_text in changes.items():
        value_text = normalize_number_text(value_text=typed_value_text)
        setting = settings.get(key)
        if setting is None or setting["kind"] != "value":
            raise PanelError(message=f"The setting '{key}' is not a value of the file (sections and block lists are "
                                     f"edited as text).")
        if "\n" in value_text:
            raise PanelError(message=f"The value of '{key}' must hold on one line, got {value_text!r}.")
        try:
            yaml.safe_load(value_text)
        except yaml.YAMLError as error:
            raise PanelError(message=f"The value of '{key}' is not valid YAML: {error}.") from error
        line = lines[setting["line_index"]]
        line_ending = "\n" if line.endswith("\n") else ""
        match = SETTING_LINE_PATTERN.match(string=line.rstrip("\n"))
        _, inline_comment = split_inline_comment(text=match.group("rest"))
        new_line = f"{match.group('indent')}{match.group('key')}: {value_text}"
        lines[setting["line_index"]] = f"{new_line} {inline_comment}{line_ending}" if inline_comment \
            else f"{new_line}{line_ending}"
    new_text = "".join(lines)
    try:
        yaml.safe_load(new_text)
    except yaml.YAMLError as error:
        raise PanelError(message=f"The edited file would not parse: {error}.") from error
    return new_text


def list_launch_files(repository_root: Path) -> List[Dict[str, Any]]:
    """
    Lists the launch files of the repository with their task, folder and modification time, read without loading them,
    so that the configurations page groups them by task.

    Args:
        repository_root (Path): The repository.

    Returns:
        List[Dict[str, Any]]: 'path', 'name', 'folder' (relative to the repository), 'task' ('unknown' when the file
            names none) and 'modified', sorted by folder and name.
    """
    launch_files = []
    for launch_folder_name in LAUNCH_FILE_FOLDERS:
        for configuration_path in sorted((repository_root / launch_folder_name).rglob("*.yaml")):
            if SKIPPED_FOLDER_NAMES & set(configuration_path.parts):
                continue
            text = configuration_path.read_text(errors="replace")
            if "ExperimentConfiguration:" not in text:
                continue
            task_match = TASK_PATTERN.search(string=text)
            launch_files.append({"path": str(configuration_path), "name": configuration_path.name,
                                 "folder": str(configuration_path.parent.relative_to(repository_root)),
                                 "task": task_match.group(1) if task_match else "unknown",
                                 "modified": configuration_path.stat().st_mtime})
    return launch_files


def check_configuration_path(path_text: str, context: PanelContext, must_exist: bool = True) -> Path:
    """
    Checks a configuration path a page names: a YAML file within the readable folders.

    Args:
        path_text (str): The path, absolute.
        context (PanelContext): The context of the panel.
        must_exist (bool): Refuse a missing file.

    Returns:
        Path: The path.

    Raises:
        PanelError: If it is not a YAML file of the readable folders, or missing when it must exist.
    """
    path = check_readable_path(path=Path(path_text).expanduser(), context=context)
    if path.suffix not in [".yaml", ".yml"]:
        raise PanelError(message=f"Expected a .yaml file, got {path}.")
    if must_exist and not path.is_file():
        raise PanelError(message=f"No configuration file {path}.", status=HTTPStatus.NOT_FOUND)
    return path


def back_up_file(path: Path, context: PanelContext) -> Optional[Path]:
    """
    Copies a file about to be overwritten to the backups folder of the state folder, named after its time (to the
    microsecond, so that two saves in one second keep both) and name, its path recorded in a '.source' file beside it
    since launch files of several task folders share one name, so that an edit made from the panel can be undone.

    Args:
        path (Path): The file.
        context (PanelContext): The context of the panel.

    Returns:
        Optional[Path]: The backup, None when the file does not exist yet.
    """
    if not path.is_file():
        return None
    backup_folder = context.state_folder / BACKUP_FOLDER_NAME
    backup_folder.mkdir(parents=True, exist_ok=True)
    backup_path = backup_folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}_{path.name}"
    shutil.copy2(src=path, dst=backup_path)
    backup_source_path(backup_path=backup_path).write_text(str(path.resolve()))
    return backup_path


def backup_source_path(backup_path: Path) -> Path:
    """
    Names the file recording the launch file a backup copies, read by the Backups tab to list the backups of one file
    and by the restore to refuse a backup of another file of the same name.

    Args:
        backup_path (Path): The backup.

    Returns:
        Path: The '<backup>.source' file beside it.
    """
    return backup_path.with_name(f"{backup_path.name}.source")


def describe_launch(configuration_path: Path) -> Dict[str, Any]:
    """
    Loads a configuration as a training would (prepare_experiment_configuration) and describes the run it would train:
    its run name and folder, whether that run exists, the checkpoint it would resume from and its last activity, so
    that a launch that resumes a run (or collides with a running one) is seen before it starts. The problems of an
    invalid file are returned instead.

    Args:
        configuration_path (Path): The configuration file.

    Returns:
        Dict[str, Any]: 'valid', 'errors', 'task', 'run_name', 'run_folder', 'run_exists', 'last_checkpoint',
            'number_iterations', 'active' (a training wrote to the run within ACTIVE_RUN_SECONDS) and 'console'
            (what the loading printed).
    """
    console = io.StringIO()
    try:
        with redirect_stdout(new_target=console):
            experiment_configuration, model_configuration = prepare_experiment_configuration(
                configuration_path=configuration_path)
            run_name = build_run_name(experiment_configuration=experiment_configuration,
                                      model_configuration=model_configuration)
    except ConfigurationError as error:
        return {"valid": False, "errors": list(error.errors), "console": console.getvalue()}
    except (KeyError, ValueError, TypeError, FileNotFoundError, yaml.YAMLError) as error:
        return {"valid": False, "errors": [f"{type(error).__name__}: {error}"], "console": console.getvalue()}
    run_folder = Path(experiment_configuration["experiment_folder"]) / run_name
    run_exists = (run_folder / "training_configuration.yaml").is_file()
    checkpoint_iterations = get_checkpoint_iterations(weights_directory=run_folder / "Weights") \
        if (run_folder / "Weights").is_dir() else []
    last_activity = find_last_activity(run_folder=run_folder) if run_exists else None
    return {"valid": True, "errors": [], "task": experiment_configuration["task"], "run_name": run_name,
            "run_folder": str(run_folder), "run_exists": run_exists,
            "last_checkpoint": checkpoint_iterations[-1] if checkpoint_iterations else None,
            "number_iterations": float(experiment_configuration["number_iterations"]),
            "active": last_activity is not None and time.time() - last_activity < ACTIVE_RUN_SECONDS,
            "console": console.getvalue()}


def route_list_configurations(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the launch files of the repository, grouped by the page by task and folder.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'files' (list_launch_files).
    """
    return {"files": list_launch_files(repository_root=request.context.repository_root)}


def route_read_configuration(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers a configuration file as text and as its list of settings with their comments.

    Args:
        request (PanelRequest): The request, with the 'path' of the file.

    Returns:
        Dict[str, Any]: 'path', 'text', 'description', 'settings' and 'modified'.
    """
    path = check_configuration_path(path_text=request.require_query(name="path"), context=request.context)
    text = path.read_text()
    return {"path": str(path), "text": text, "modified": path.stat().st_mtime, **parse_setting_lines(text=text)}


def route_update_settings(request: PanelRequest) -> Dict[str, Any]:
    """
    Changes settings of a configuration file, line by line, after backing the file up; the file is refused when it
    changed on disk since the page read it ('modified' of the body), so that an edit made elsewhere is never lost.

    Args:
        request (PanelRequest): The request, with 'path', 'changes' (dotted key to YAML text) and 'modified'.

    Returns:
        Dict[str, Any]: The file read again (route_read_configuration) with the 'backup' path.

    Raises:
        PanelError: If the file changed since it was read (409).
    """
    path = check_configuration_path(path_text=request.require_body(name="path"), context=request.context)
    if "modified" in request.body and abs(path.stat().st_mtime - float(request.body["modified"])) > 1e-6:
        raise PanelError(message=f"The file {path.name} changed on disk since the page read it; reload it.",
                         status=HTTPStatus.CONFLICT)
    new_text = replace_setting_values(text=path.read_text(), changes=request.require_body(name="changes"))
    backup_path = back_up_file(path=path, context=request.context)
    path.write_text(new_text)
    return {"path": str(path), "text": new_text, "modified": path.stat().st_mtime, "backup": str(backup_path),
            **parse_setting_lines(text=new_text)}


def route_save_text(request: PanelRequest) -> Dict[str, Any]:
    """
    Writes a configuration file from its whole text (the text editor of the page), after checking that it parses and
    backing the previous file up. A new file is created when 'create' is set, refused when it exists.

    Args:
        request (PanelRequest): The request, with 'path', 'text', and optional 'create' and 'modified'.

    Returns:
        Dict[str, Any]: The file read again with the 'backup' path.

    Raises:
        PanelError: If the text does not parse, the file exists when created, or changed since it was read.
    """
    create = bool(request.body.get("create", False))
    path = check_configuration_path(path_text=request.require_body(name="path"), context=request.context,
                                    must_exist=not create)
    text = request.require_body(name="text")
    if create and path.exists():
        raise PanelError(message=f"The file {path} already exists.", status=HTTPStatus.CONFLICT)
    if not create and "modified" in request.body and abs(path.stat().st_mtime - float(request.body["modified"])) > 1e-6:
        raise PanelError(message=f"The file {path.name} changed on disk since the page read it; reload it.",
                         status=HTTPStatus.CONFLICT)
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise PanelError(message=f"The text does not parse as YAML: {error}.") from error
    if not isinstance(parsed, dict) or "ExperimentConfiguration" not in parsed:
        raise PanelError(message="The text must hold an 'ExperimentConfiguration' section.")
    backup_path = None if create else back_up_file(path=path, context=request.context)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return {"path": str(path), "text": text, "modified": path.stat().st_mtime,
            "backup": str(backup_path) if backup_path else None, **parse_setting_lines(text=text)}


def route_describe_launch(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers whether a configuration file loads as a training would load it, and the run it would train.

    Args:
        request (PanelRequest): The request, with the 'path' of the file.

    Returns:
        Dict[str, Any]: The description of describe_launch.
    """
    path = check_configuration_path(path_text=request.require_query(name="path"), context=request.context)
    return describe_launch(configuration_path=path)


def route_check_paths(request: PanelRequest) -> Dict[str, Any]:
    """
    Runs vision_training/check_configuration.py with '--check_paths' on a configuration file, in a process of its own:
    every folder, label file and pretrained checkpoint a new training reads must exist (the published pretrained
    models named by the file being downloaded first).

    Args:
        request (PanelRequest): The request, with the 'path' of the file in the body.

    Returns:
        Dict[str, Any]: 'valid' (exit code 0) and 'output'.
    """
    path = check_configuration_path(path_text=request.require_body(name="path"), context=request.context)
    completed = subprocess.run(args=[str(request.context.python_executable), "-m",
                                     "vision_training.check_configuration",
                                     f"--configuration_path={path}", "--check_paths"],
                               cwd=request.context.repository_root, capture_output=True, text=True, timeout=600)
    return {"valid": completed.returncode == 0, "output": completed.stdout + completed.stderr}


def route_compare_configurations(request: PanelRequest) -> Dict[str, Any]:
    """
    Compares two configuration files setting by setting (a launch file with another, or with the saved configuration
    of a run), as the trainer compares the configurations of a resumed run.

    Args:
        request (PanelRequest): The request, with the 'first' and 'second' paths.

    Returns:
        Dict[str, Any]: 'changes', one per differing setting: 'key', 'first' and 'second' (the value of each file,
            '<absent>' when absent).
    """
    first_path = check_configuration_path(path_text=request.require_query(name="first"), context=request.context)
    second_path = check_configuration_path(path_text=request.require_query(name="second"), context=request.context)
    changed_settings = find_changed_settings(previous_configuration=load_configuration(configuration_path=first_path),
                                             current_configuration=load_configuration(configuration_path=second_path))
    return {"changes": [{"key": key, "first": format_setting_value(value=first_value),
                         "second": format_setting_value(value=second_value)}
                        for key, first_value, second_value in changed_settings]}


def route_launch_training(request: PanelRequest) -> Dict[str, Any]:
    """
    Launches a training from a configuration file, at once or through the training queue, after checking that the
    file loads; a run written to by a training within ACTIVE_RUN_SECONDS is refused unless 'force' is set, since two
    trainings of one run folder would overwrite each other's checkpoints.

    Args:
        request (PanelRequest): The request, with 'path' and optional 'queue' and 'force' in the body.

    Returns:
        Dict[str, Any]: 'job' (the launched job) or 'queued' (the queue entry), and the 'launch' description.

    Raises:
        PanelError: If the file does not load, or its run is active without 'force'.
    """
    path = check_configuration_path(path_text=request.require_body(name="path"), context=request.context)
    launch = describe_launch(configuration_path=path)
    if not launch["valid"]:
        raise PanelError(message="The configuration does not load: " + " | ".join(launch["errors"]))
    if launch["active"] and not request.body.get("force", False):
        raise PanelError(message=f"The run {launch['run_name']} was written to less than "
                                 f"{ACTIVE_RUN_SECONDS:.0f} seconds ago: a training may be running on it.",
                         status=HTTPStatus.CONFLICT)
    manager = get_job_manager(context=request.context)
    title = f"Training {launch['run_name']}"
    related = {"run_folder": launch["run_folder"], "task": launch["task"]}
    if request.body.get("queue", False):
        return {"queued": manager.add_to_queue(configuration_path=path, title=title, related=related),
                "launch": launch}
    return {"job": manager.launch_training(configuration_path=path, title=title, related=related), "launch": launch}


def route_describe_run_launch(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers what relaunching a run from its saved configuration would do: the run it trains (its own folder) and the
    checkpoint it resumes from, shown before the resume button launches it.

    Args:
        request (PanelRequest): The request, with the 'run' folder.

    Returns:
        Dict[str, Any]: The description of describe_launch for the saved configuration of the run.
    """
    run_folder = check_run_folder(path_text=request.require_query(name="run"), context=request.context)
    return describe_launch(configuration_path=run_folder / RUN_CONFIGURATION_FILE_NAME)


def route_resume_run(request: PanelRequest) -> Dict[str, Any]:
    """
    Resumes the training of a run from its saved configuration: the configuration is copied to
    '<state folder>/resume_configurations/' (the trainer replaces the saved configuration of the run at every launch,
    which it cannot do with the file it reads) and launched, once checked to give the same run folder, at once or
    through the queue; a run active within ACTIVE_RUN_SECONDS is refused unless 'force' is set.

    Args:
        request (PanelRequest): The request, with the 'run' folder and optional 'queue' and 'force' in the body.

    Returns:
        Dict[str, Any]: 'job' or 'queued', and the 'launch' description.

    Raises:
        PanelError: If the saved configuration no longer loads, gives another run folder, or the run is active.
    """
    context = request.context
    run_folder = check_run_folder(path_text=request.require_body(name="run"), context=context)
    copy_folder = context.state_folder / RESUME_FOLDER_NAME
    copy_folder.mkdir(parents=True, exist_ok=True)
    copy_path = copy_folder / f"{run_folder.name[:150]}_{datetime.now():%Y%m%d-%H%M%S}.yaml"
    shutil.copy2(src=run_folder / RUN_CONFIGURATION_FILE_NAME, dst=copy_path)
    launch = describe_launch(configuration_path=copy_path)
    if not launch["valid"]:
        raise PanelError(message="The saved configuration of the run does not load (convert it with "
                                 "scripts/configuration_processing/convert_fixed_settings.py): " +
                                 " | ".join(launch["errors"]))
    if Path(launch["run_folder"]).resolve() != run_folder.resolve():
        raise PanelError(message=f"The saved configuration gives the run folder {launch['run_folder']}, not "
                                 f"{run_folder}: the run name rules changed since the run was trained.")
    if launch["active"] and not request.body.get("force", False):
        raise PanelError(message=f"The run {launch['run_name']} was written to less than {ACTIVE_RUN_SECONDS:.0f} "
                                 f"seconds ago: a training may be running on it.", status=HTTPStatus.CONFLICT)
    manager = get_job_manager(context=context)
    title = f"Resume {launch['run_name']}"
    related = {"run_folder": str(run_folder), "task": launch["task"]}
    if request.body.get("queue", False):
        return {"queued": manager.add_to_queue(configuration_path=copy_path, title=title, related=related),
                "launch": launch}
    return {"job": manager.launch_training(configuration_path=copy_path, title=title, related=related),
            "launch": launch}


def route_list_backups(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the backups of the configuration files overwritten from the panel, the newest first.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'backups' with 'path', 'name', 'modified' and 'source' (the launch file copied, None for a
            backup made before the sources were recorded).
    """
    backup_folder = request.context.state_folder / BACKUP_FOLDER_NAME
    backups = sorted(backup_folder.glob("*.yaml"), reverse=True) if backup_folder.is_dir() else []
    return {"backups": [{"path": str(path), "name": path.name, "modified": path.stat().st_mtime,
                         "source": backup_source_path(backup_path=path).read_text().strip()
                         if backup_source_path(backup_path=path).is_file() else None} for path in backups]}


def route_restore_backup(request: PanelRequest) -> Dict[str, Any]:
    """
    Writes a backup of the Backups tab back over its configuration file, the current file backed up first so that the
    restore can itself be undone from the same tab.

    Args:
        request (PanelRequest): The request, with the 'path' of the configuration and the 'backup' to restore.

    Returns:
        Dict[str, Any]: The file read again with the 'backup' path of the file it replaced.

    Raises:
        PanelError: If the backup is not in the backups folder of the panel, was not recorded from this file (another
            file of the same name, or a backup older than the recorded sources), or does not parse.
    """
    path = check_configuration_path(path_text=request.require_body(name="path"), context=request.context)
    backup_folder = (request.context.state_folder / BACKUP_FOLDER_NAME).resolve()
    backup_path = Path(request.require_body(name="backup")).expanduser().resolve()
    if backup_path.parent != backup_folder or not backup_path.is_file():
        raise PanelError(message=f"{backup_path} is not a backup in {backup_folder}.")
    source_path = backup_source_path(backup_path=backup_path)
    if not source_path.is_file() or source_path.read_text().strip() != str(path):
        raise PanelError(message=f"{backup_path.name} was not recorded as a backup of {path}; open it and copy its "
                                 f"text instead.")
    text = backup_path.read_text()
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise PanelError(message=f"The backup {backup_path.name} does not parse as YAML: {error}.") from error
    if not isinstance(parsed, dict) or "ExperimentConfiguration" not in parsed:
        raise PanelError(message=f"The backup {backup_path.name} holds no 'ExperimentConfiguration' section.")
    replaced_backup_path = back_up_file(path=path, context=request.context)
    path.write_text(text)
    return {"path": str(path), "text": text, "modified": path.stat().st_mtime, "backup": str(replaced_backup_path),
            **parse_setting_lines(text=text)}


ROUTES = {("GET", "/api/configurations/list"): route_list_configurations,
          ("GET", "/api/configurations/read"): route_read_configuration,
          ("POST", "/api/configurations/update"): route_update_settings,
          ("POST", "/api/configurations/save"): route_save_text,
          ("GET", "/api/configurations/describe"): route_describe_launch,
          ("POST", "/api/configurations/check_paths"): route_check_paths,
          ("GET", "/api/configurations/compare"): route_compare_configurations,
          ("POST", "/api/configurations/launch"): route_launch_training,
          ("GET", "/api/configurations/backups"): route_list_backups,
          ("POST", "/api/configurations/restore_backup"): route_restore_backup,
          ("GET", "/api/configurations/describe_run"): route_describe_run_launch,
          ("POST", "/api/configurations/resume_run"): route_resume_run}
