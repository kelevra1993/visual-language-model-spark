"""
Control panel of the repository: a local web application, opened at http://127.0.0.1:<port>/, from which every step
the repository does is run and followed without a terminal: the configuration files of every task created, edited,
checked and launched (alone or through the training queue), the runs browsed with their curves, speed, evaluations,
images and configuration, TensorBoard, MLflow and the temperature explorer started on them, the checkpoints evaluated,
exported and run on images, the Triton server started and queried, the datasets created and browsed, and every script
of the repository launched from a form built from its own arguments. Every launch is a job running detached from the
panel (job_manager.py), so that a stopped or restarted panel leaves the trainings running. Run as a script, the port,
the experiments folders, the folders the pages may read and the state folder given as arguments
(parse_control_panel_arguments), each with a default; from another computer, an SSH tunnel to the port opens the panel.
"""

import argparse
import sys

from pathlib import Path
from typing import List

from vision_training.configuration_processing.environment_paths import load_repository_environment
from vision_training.control_panel.panel_server import ControlPanelServer, PanelContext
from vision_training.control_panel.run_discovery import find_default_experiments_roots

# Repository root, the folder the jobs run in, and the Python of its environment
REPOSITORY_ROOT = Path(__file__).absolute().parents[2]

# Local port, next to the inference explorer of the ficha repositories (8090) and the temperature explorer (8091)
DEFAULT_PORT = 8095

# Folder of the jobs, the queue and the settings of the panel, outside the repository so that a checkout change keeps
# them
DEFAULT_STATE_FOLDER = Path.home() / ".cache" / "vision_training_control_panel"


def find_default_readable_roots() -> List[Path]:
    """
    Lists the folders the pages may read when none is given: the home folder, and the DATA_ROOT of '.env' when it lies
    outside it, so that the datasets of the tracked configurations are browsed on a machine whose data sit on another
    disk without listing them at launch.

    Returns:
        List[Path]: The home folder, followed by DATA_ROOT when '.env' sets it outside the home folder.

    Raises:
        ConfigurationError: If '.env' holds a malformed line.
    """
    readable_roots = [Path.home()]
    environment = load_repository_environment()
    if environment is not None and "DATA_ROOT" in environment and environment["DATA_ROOT"]:
        data_root = Path(environment["DATA_ROOT"])
        if data_root.is_absolute() and not data_root.resolve().is_relative_to(Path.home().resolve()):
            readable_roots.append(data_root)
    return readable_roots


def serve_control_panel(port: int, host: str, experiments_roots: List[Path], readable_roots: List[Path],
                        state_folder: Path) -> None:
    """
    Serves the control panel until the script is stopped, the jobs it launched running on.

    Args:
        port (int): The local port.
        host (str): The address listened on, 127.0.0.1 so that only this machine (or an SSH tunnel) reaches it.
        experiments_roots (List[Path]): The experiments folders searched for runs.
        readable_roots (List[Path]): The folders whose files the pages may read, the repository and the experiments
            folders added.
        state_folder (Path): The folder of the jobs, the queue and the settings.
    """
    state_folder.mkdir(parents=True, exist_ok=True)
    readable_folders = list(dict.fromkeys([REPOSITORY_ROOT] + experiments_roots + readable_roots + [state_folder]))
    context = PanelContext(repository_root=REPOSITORY_ROOT, python_executable=Path(sys.executable),
                           experiments_roots=experiments_roots, readable_roots=[folder.resolve()
                                                                               for folder in readable_folders],
                           state_folder=state_folder, host=host, port=port)
    server = ControlPanelServer(context=context)
    print(f"Control panel at http://{host}:{port}/ (state folder {state_folder}); from another computer: "
          f"ssh -N -L {port}:localhost:{port} <user>@<this machine>", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Control panel stopped; its jobs keep running.", flush=True)
    finally:
        server.server_close()


def parse_control_panel_arguments(arguments: List[str]) -> argparse.Namespace:
    """
    Reads the port, the address, the experiments folders, the readable folders and the state folder of the panel from
    the command line, each with a default so that a launch without argument serves this machine on DEFAULT_PORT.

    Args:
        arguments (List[str]): The command line arguments, without the script name.

    Returns:
        argparse.Namespace: The arguments of serve_control_panel.
    """
    parser = argparse.ArgumentParser(
        prog="uv run python -m vision_training.control_panel.serve_control_panel",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Serves the control panel of the repository: configurations, trainings, runs, evaluations,\n"
                    "exports, inference, serving, datasets and every script, in the browser.",
        epilog="Example, on another port with one more experiments folder:\n"
               "  uv run python -m vision_training.control_panel.serve_control_panel --port 8096 \\\n"
               "      --experiments_roots ~/Data/<experiments>")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help="Local port of the panel, opened at http://127.0.0.1:<port>/ (default: %(default)s).")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Address listened on; 127.0.0.1 keeps the panel to this machine and its SSH tunnels "
                             "(default: %(default)s).")
    parser.add_argument("--experiments_roots", type=Path, nargs="+", default=None,
                        help="Experiments folders searched for runs (default: the folders of the repository root and "
                             "of the EXPERIMENTS_ROOT of .env whose name holds 'experiments' and the experiment "
                             "folders of the launch files).")
    parser.add_argument("--readable_roots", type=Path, nargs="+", default=None,
                        help="Folders whose files (images, datasets, logs) the pages may read, besides the "
                             "repository and the experiments folders (default: the home folder, and the DATA_ROOT of "
                             ".env when it lies outside it).")
    parser.add_argument("--state_folder", type=Path, default=DEFAULT_STATE_FOLDER,
                        help="Folder of the jobs, the training queue and the settings of the panel (default: "
                             "%(default)s).")
    parsed_arguments = parser.parse_args(args=arguments)

    # A '~' left by the shell after '=' points to the home folder, as in the other scripts of the repository
    if parsed_arguments.experiments_roots is None:
        parsed_arguments.experiments_roots = find_default_experiments_roots(repository_root=REPOSITORY_ROOT)
    if parsed_arguments.readable_roots is None:
        parsed_arguments.readable_roots = find_default_readable_roots()
    parsed_arguments.experiments_roots = [root.expanduser() for root in parsed_arguments.experiments_roots]
    parsed_arguments.readable_roots = [root.expanduser() for root in parsed_arguments.readable_roots]
    parsed_arguments.state_folder = parsed_arguments.state_folder.expanduser()
    return parsed_arguments


if __name__ == "__main__":
    # Settings read from the command line, this machine served on DEFAULT_PORT when none is given
    control_panel_arguments = parse_control_panel_arguments(arguments=sys.argv[1:])
    serve_control_panel(port=control_panel_arguments.port, host=control_panel_arguments.host,
                        experiments_roots=control_panel_arguments.experiments_roots,
                        readable_roots=control_panel_arguments.readable_roots,
                        state_folder=control_panel_arguments.state_folder)
