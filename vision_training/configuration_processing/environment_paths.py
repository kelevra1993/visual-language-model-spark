"""
Machine paths of the configurations, read from the '.env' file of the repository root: the path settings of a
configuration (experiment folder, data folders, label mapping file, distillation folders, pretrained source runs and
tracking URI) may hold '${NAME}' placeholders, replaced by the value of NAME in '.env', so that the tracked
configurations of vision_training/configurations run on every machine without editing their paths ('.env.example'
lists the variables they use, DATA_ROOT and EXPERIMENTS_ROOT). The configuration loader (configuration_loader.py)
replaces them before the paths are used and refuses a placeholder it cannot replace; the control panel, the trainer
comparing the configuration of a resumed run and the scripts reading saved configurations replace them as well. Only
'.env' is read, never the environment of the process, and a literal path without a placeholder is left as written.
"""

import re

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vision_training.configuration_processing.common_checks import PRETRAINED_COMPONENT_NAMES
from vision_training.configuration_processing.configuration_values import ConfigurationError

# Repository root, holding the git-ignored '.env' of the machine and its tracked template '.env.example'
REPOSITORY_ROOT = Path(__file__).absolute().parents[2]
ENVIRONMENT_FILE_NAME = ".env"
ENVIRONMENT_TEMPLATE_NAME = ".env.example"
ENVIRONMENT_FILE_PATH = REPOSITORY_ROOT / ENVIRONMENT_FILE_NAME

# Placeholder of a path setting, '${NAME}', and the names a variable may take (letters, digits and underscores, not
# starting with a digit)
PLACEHOLDER_PATTERN = re.compile(pattern=r"\$\{([^}]*)\}")
VARIABLE_NAME_PATTERN = re.compile(pattern=r"[A-Za-z_][A-Za-z0-9_]*")

# Settings holding a folder or a file, which must be absolute paths once their placeholders are replaced, and settings
# holding a URI (an MLflow server or a local folder), replaced without that check
FOLDER_SETTING_KEY_PATHS = [("ExperimentConfiguration", "experiment_folder"),
                            ("ExperimentConfiguration", "train_data_folder"),
                            ("ExperimentConfiguration", "validation_data_folder"),
                            ("ExperimentConfiguration", "test_data_folder"),
                            ("Data", "label_mapping", "mapping_file_path"),
                            ("Distillation", "teacher_experiment_folder"),
                            ("Distillation", "unlabelled_data_folder")] + \
                           [(section_name, "pretrained", "experiment_folder")
                            for section_name in PRETRAINED_COMPONENT_NAMES]
URI_SETTING_KEY_PATHS = [("ExperimentConfiguration", "tracking", "tracking_uri")]


def read_environment_file(environment_file_path: Path) -> Dict[str, str]:
    """
    Reads the variables of a '.env' file, the machine paths that the placeholders of the configurations stand for
    (expand_configuration_paths), with the standard library alone: one 'NAME=value' per line, blank lines and lines
    starting with '#' left out, a value written between matching single or double quotes taken without them. A
    malformed line is refused rather than skipped, so that a typing mistake never leaves a path unset or wrong.

    Args:
        environment_file_path (Path): The '.env' file.

    Returns:
        Dict[str, str]: The value of every variable, an empty string for 'NAME=' with nothing after it.

    Raises:
        FileNotFoundError: If the file does not exist.
        ConfigurationError: Listing every malformed line with its number: a line without '=', a name that is not
            letters, digits and underscores, a name given twice, an unclosed quote or an unquoted value holding a
            space (an inline comment, or a path with a space that must be quoted).
    """
    variables, problems = {}, []
    for line_number, line in enumerate(environment_file_path.read_text(encoding="utf-8").splitlines(), start=1):
        # Blank lines and comment lines carry no variable
        stripped_line = line.strip()
        if not stripped_line or stripped_line.startswith("#"):
            continue
        location = f"{environment_file_path} line {line_number}"

        # Name and value on both sides of the first '=', the name a valid variable name given once
        name, separator, value = stripped_line.partition("=")
        name, value = name.strip(), value.strip()
        if not separator:
            problems.append(f"{location}: expected NAME=value, got '{stripped_line}'.")
            continue
        if VARIABLE_NAME_PATTERN.fullmatch(string=name) is None:
            problems.append(f"{location}: '{name}' is not a variable name (letters, digits and underscores, not "
                            f"starting with a digit, without 'export').")
            continue
        if name in variables:
            problems.append(f"{location}: {name} is set twice.")
            continue

        # A quoted value is taken between its quotes, an unquoted one must hold no space
        if value[:1] in ["\"", "'"]:
            if len(value) < 2 or value[-1] != value[0]:
                problems.append(f"{location}: the value of {name} opens a quote it does not close.")
                continue
            value = value[1:-1]
        elif any(character.isspace() for character in value):
            problems.append(f"{location}: the value of {name} holds a space: quote it, and write comments on their own "
                            f"line.")
            continue
        variables[name] = value

    if problems:
        raise ConfigurationError(errors=problems)
    return variables


def load_repository_environment() -> Optional[Dict[str, str]]:
    """
    Reads the '.env' file of the repository root (ENVIRONMENT_FILE_PATH), the file every reader of the configurations
    takes the values of their placeholders from.

    Returns:
        Optional[Dict[str, str]]: The value of every variable, None when the repository has no '.env' file.

    Raises:
        ConfigurationError: If a line of the file is malformed (read_environment_file).
    """
    if not ENVIRONMENT_FILE_PATH.is_file():
        return None
    return read_environment_file(environment_file_path=ENVIRONMENT_FILE_PATH)


def replace_placeholders(value: str, environment: Optional[Dict[str, str]]) -> Tuple[str, List[str], List[str]]:
    """
    Replaces the '${NAME}' placeholders of one setting by the values of the '.env' variables, a placeholder that cannot
    be replaced being kept as written and named in the returned lists, so that the caller reports every problem of a
    configuration at once.

    Args:
        value (str): The value of the setting, as written in the configuration.
        environment (Optional[Dict[str, str]]): The variables of '.env', None when the repository has none.

    Returns:
        Tuple[str, List[str], List[str]]: The value with every replaceable placeholder replaced, the names of the
            variables missing from '.env' or empty in it (every name when there is no '.env'), and the placeholders
            that do not hold a variable name (e.g. '${}' or '${DATA ROOT}').
    """
    pieces, missing_names, invalid_placeholders, position = [], [], [], 0
    for match in PLACEHOLDER_PATTERN.finditer(string=value):
        # Text before the placeholder kept as written
        name = match.group(1)
        pieces.append(value[position:match.start()])
        position = match.end()

        # The placeholder replaced by its variable, or kept so that the value still shows it
        if VARIABLE_NAME_PATTERN.fullmatch(string=name) is None:
            invalid_placeholders.append(match.group(0))
            pieces.append(match.group(0))
        elif environment is None or name not in environment or not environment[name]:
            missing_names.append(name)
            pieces.append(match.group(0))
        else:
            pieces.append(environment[name])
    pieces.append(value[position:])
    return "".join(pieces), missing_names, invalid_placeholders


def find_setting_parent(configuration: Dict[str, Any], key_path: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
    """
    Finds the section holding a path setting, so that its value is replaced in place, or None when the configuration
    has no such section (the task does not read it, or the configuration checker reports the missing key).

    Args:
        configuration (Dict[str, Any]): The configuration, its sections as top-level keys.
        key_path (Tuple[str, ...]): The keys leading to the setting, e.g. ('Data', 'label_mapping',
            'mapping_file_path').

    Returns:
        Optional[Dict[str, Any]]: The dictionary holding the last key, None when a section on the way is missing or is
            not a dictionary.
    """
    section = configuration
    for key in key_path[:-1]:
        if not isinstance(section, dict) or key not in section:
            return None
        section = section[key]
    return section if isinstance(section, dict) else None


def describe_missing_variable(name: str, key_paths: List[str], environment: Optional[Dict[str, str]]) -> str:
    """
    Writes the problem of a variable that the path settings use and '.env' does not give, telling the reader the
    command or the line that fixes it.

    Args:
        name (str): The variable name.
        key_paths (List[str]): The dotted key paths of the settings using it.
        environment (Optional[Dict[str, str]]): The variables of '.env', None when the repository has none.

    Returns:
        str: The problem, one line.
    """
    # The settings named, with the verb agreeing with their number
    settings = ", ".join(f"'{key_path}'" for key_path in key_paths)
    verb = "uses" if len(key_paths) == 1 else "use"
    if environment is None:
        return (f"{settings} {verb} ${{{name}}}, but there is no {ENVIRONMENT_FILE_NAME} file at "
                f"{ENVIRONMENT_FILE_PATH}: run 'cp {ENVIRONMENT_TEMPLATE_NAME} {ENVIRONMENT_FILE_NAME}' in the "
                f"repository root and set {name} to an absolute path.")
    state = "is empty in" if name in environment else "is not set in"
    return (f"{settings} {verb} ${{{name}}}, which {state} {ENVIRONMENT_FILE_PATH}: set {name} to an absolute path "
            f"(see {ENVIRONMENT_TEMPLATE_NAME}).")


def holds_path_placeholder(configuration: Dict[str, Any]) -> bool:
    """
    Tells whether a path setting of a configuration holds a '${', so that '.env' is only read for the configurations
    that need it and a configuration of literal paths never depends on it.

    Args:
        configuration (Dict[str, Any]): The configuration, its sections as top-level keys.

    Returns:
        bool: True when at least one path setting is a string holding '${'.
    """
    for key_path in FOLDER_SETTING_KEY_PATHS + URI_SETTING_KEY_PATHS:
        parent = find_setting_parent(configuration=configuration, key_path=key_path)
        if parent is not None and key_path[-1] in parent and isinstance(parent[key_path[-1]], str) and \
                "${" in parent[key_path[-1]]:
            return True
    return False


def expand_path_settings(configuration: Dict[str, Any], environment: Optional[Dict[str, str]]) -> List[str]:
    """
    Replaces, in place, the '${NAME}' placeholders of every path setting of a configuration by the values of '.env':
    the folders and files of FOLDER_SETTING_KEY_PATHS, which must then be absolute, and the URIs of
    URI_SETTING_KEY_PATHS. Values that are not strings (null, a number) and literal paths without a placeholder are
    left untouched, and so is a value whose placeholders cannot all be replaced.

    Args:
        configuration (Dict[str, Any]): The configuration, its sections as top-level keys ('ExperimentConfiguration',
            'Data', 'Distillation', the model sections); updated in place.
        environment (Optional[Dict[str, str]]): The variables of '.env', None when the repository has none.

    Returns:
        List[str]: One problem per variable missing or empty (with every setting using it), per invalid placeholder,
            per unclosed '${' and per value that is not an absolute path once replaced; empty when every placeholder
            was replaced.
    """
    missing_variables: Dict[str, List[str]] = {}
    problems = []
    for key_path, must_be_absolute in [(key_path, True) for key_path in FOLDER_SETTING_KEY_PATHS] + \
                                      [(key_path, False) for key_path in URI_SETTING_KEY_PATHS]:
        # Only the string values of the sections the configuration holds
        parent = find_setting_parent(configuration=configuration, key_path=key_path)
        if parent is None or key_path[-1] not in parent or not isinstance(parent[key_path[-1]], str) or \
                "$" not in parent[key_path[-1]]:
            continue
        dotted_key_path = ".".join(key_path)
        written_value = parent[key_path[-1]]
        expanded_value, missing_names, invalid_placeholders = replace_placeholders(value=written_value,
                                                                                   environment=environment)

        # Every problem of the value, which then keeps its placeholders as written
        for name in missing_names:
            if dotted_key_path not in missing_variables.setdefault(name, []):
                missing_variables[name].append(dotted_key_path)
        problems += [f"'{dotted_key_path}' holds '{placeholder}', which is not a placeholder of a variable name "
                     f"(letters, digits and underscores)." for placeholder in invalid_placeholders]
        if missing_names or invalid_placeholders:
            continue
        if "${" in expanded_value:
            problems.append(f"'{dotted_key_path}' holds a '${{' without its closing '}}': '{written_value}'.")
            continue
        if must_be_absolute and "${" in written_value and not Path(expanded_value).is_absolute():
            problems.append(f"'{dotted_key_path}' is '{expanded_value}' once its placeholders are replaced, not an "
                            f"absolute path: the variables of {ENVIRONMENT_FILE_NAME} must hold absolute paths ('~' "
                            f"and '$HOME' are not expanded).")
            continue
        parent[key_path[-1]] = expanded_value

    return [describe_missing_variable(name=name, key_paths=key_paths, environment=environment)
            for name, key_paths in missing_variables.items()] + problems


def find_placeholders_outside_path_settings(configuration: Any, key_prefix: str = "") -> List[str]:
    """
    Lists the settings outside the path settings whose value holds a '${NAME}' placeholder, which no reader replaces:
    a placeholder written in another setting would be read as it is, e.g. a run name holding '${', so the loader
    refuses it.

    Args:
        configuration (Any): The configuration, or one of its sections or values, after expand_path_settings.
        key_prefix (str): The dotted key path of the given section, empty for the whole configuration.

    Returns:
        List[str]: One problem per setting holding a placeholder that is not a path setting.
    """
    path_key_paths = {".".join(key_path) for key_path in FOLDER_SETTING_KEY_PATHS + URI_SETTING_KEY_PATHS}
    if isinstance(configuration, dict):
        return [problem for key, value in configuration.items()
                for problem in find_placeholders_outside_path_settings(
                    configuration=value, key_prefix=f"{key_prefix}.{key}" if key_prefix else str(key))]
    if isinstance(configuration, list):
        return [problem for index, value in enumerate(configuration)
                for problem in find_placeholders_outside_path_settings(configuration=value,
                                                                       key_prefix=f"{key_prefix}[{index}]")]
    if isinstance(configuration, str) and "${" in configuration and key_prefix not in path_key_paths:
        return [f"'{key_prefix}' holds '{configuration}', but only the path settings (the experiment, data, "
                f"teacher and pretrained source folders, the label mapping file and the tracking URI) replace their "
                f"'${{NAME}}' placeholders."]
    return []


def expand_configuration_paths(configuration: Dict[str, Any], strict: bool) -> List[str]:
    """
    Replaces the placeholders of the path settings of a configuration by the values of the '.env' file of the
    repository root, the entry point of every reader of a configuration: strictly for the configuration loader and the
    scripts, which need the paths and refuse a configuration they cannot complete, leniently for the control panel and
    the comparison of the configuration of a resumed run, which keep an unreplaceable placeholder as written.

    Args:
        configuration (Dict[str, Any]): The configuration, its sections as top-level keys; updated in place.
        strict (bool): Raise on any problem, including a placeholder in a setting that is not a path setting, instead
            of returning the problems.

    Returns:
        List[str]: The problems (empty when every placeholder was replaced), only returned when strict is False.

    Raises:
        ConfigurationError: If strict is True and a placeholder cannot be replaced or sits outside the path settings,
            or if a path setting holds a placeholder and '.env' holds a malformed line (whatever strict).
    """
    # The '.env' file read only when a path setting holds a placeholder
    if holds_path_placeholder(configuration=configuration):
        problems = expand_path_settings(configuration=configuration, environment=load_repository_environment())
    else:
        problems = []
    if not strict:
        return problems
    problems += find_placeholders_outside_path_settings(configuration=configuration)
    if problems:
        raise ConfigurationError(errors=problems)
    return []
