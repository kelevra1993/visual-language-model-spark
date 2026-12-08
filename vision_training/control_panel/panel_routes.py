"""
Routes of the control panel shared by every page: the description of the panel (its page scripts, the repository
checkout, the SSH tunnel command for another computer), the folder browser behind every path field of the forms, and
the reading of a text file (a Results.txt, a report, a JSON record) within the folders the panel may read.
"""

import os
import socket
import subprocess

from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List

from vision_training.control_panel.panel_server import STATIC_FOLDER, PanelError, PanelRequest, check_readable_path

# Entries listed at most per folder of the browser, and the bytes of a text file sent at most
MAXIMUM_BROWSER_ENTRIES = 2000
MAXIMUM_TEXT_BYTES = 4 * 1024 * 1024


def read_git_description(repository_root: Path) -> Dict[str, str]:
    """
    Describes the checkout of the repository the jobs run in: its branch, its commit and whether it holds changes.

    Args:
        repository_root (Path): The repository.

    Returns:
        Dict[str, str]: 'branch', 'commit' and 'changed_files' (the count, as text), empty values without git.
    """
    commands = {"branch": ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                "commit": ["git", "log", "-1", "--format=%h %s"],
                "changed_files": ["git", "status", "--porcelain", "--untracked-files=no"]}
    description = {}
    for name, command in commands.items():
        completed = subprocess.run(args=command, cwd=repository_root, capture_output=True, text=True, timeout=10)
        output = completed.stdout.strip() if completed.returncode == 0 else ""
        description[name] = str(len(output.splitlines())) if name == "changed_files" else output
    return description


def route_panel_information(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers what the page needs to start: its page scripts (every file of 'static/pages/', loaded in name order), the
    machine and the checkout, and the SSH tunnel command opening the panel from another computer.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'page_scripts', 'hostname', 'port', 'repository_root', 'state_folder', 'python', 'git',
            'tunnel_command' and 'experiments_roots'.
    """
    context = request.context
    hostname = socket.gethostname()
    page_scripts = sorted(f"pages/{path.name}" for path in (STATIC_FOLDER / "pages").glob("*.js"))
    return {"page_scripts": page_scripts, "hostname": hostname, "port": context.port,
            "repository_root": str(context.repository_root), "state_folder": str(context.state_folder),
            "python": str(context.python_executable),
            "git": read_git_description(repository_root=context.repository_root),
            "tunnel_command": f"ssh -N -L {context.port}:localhost:{context.port} {os.environ.get('USER', 'user')}@"
                              f"{hostname}",
            "experiments_roots": [str(root) for root in context.experiments_roots],
            "readable_roots": [str(root) for root in context.readable_roots]}


def route_browse_folder(request: PanelRequest) -> Dict[str, Any]:
    """
    Lists a folder for the path fields of the forms: its subfolders and its files (of the given extensions), so that a
    configuration, a run folder, a dataset split or an image folder is picked without typing its path.

    Args:
        request (PanelRequest): The request, with the 'path' of the folder (the home folder when empty) and optional
            'extensions' (comma-separated, e.g. '.yaml,.yml').

    Returns:
        Dict[str, Any]: 'path', 'parent' (None at a readable root), 'folders' and 'files' (name, size, modified),
            'truncated' when the folder holds more than MAXIMUM_BROWSER_ENTRIES entries.

    Raises:
        PanelError: If the path is not a readable folder.
    """
    path_text = request.query.get("path") or str(Path.home())
    folder = check_readable_path(path=Path(path_text).expanduser(), context=request.context)
    if not folder.is_dir():
        raise PanelError(message=f"No folder {folder}.", status=HTTPStatus.NOT_FOUND)
    extensions = [extension.strip().lower() for extension in request.query.get("extensions", "").split(",")
                  if extension.strip()]
    folders: List[Dict[str, Any]] = []
    files: List[Dict[str, Any]] = []
    entries = sorted(os.scandir(folder), key=lambda entry: entry.name.lower())
    for entry in entries[:MAXIMUM_BROWSER_ENTRIES]:
        if entry.name.startswith("."):
            continue
        try:
            if entry.is_dir():
                folders.append({"name": entry.name, "modified": entry.stat().st_mtime})
            elif not extensions or Path(entry.name).suffix.lower() in extensions:
                entry_status = entry.stat()
                files.append({"name": entry.name, "size": entry_status.st_size, "modified": entry_status.st_mtime})
        except OSError:
            continue
    is_root = folder in request.context.readable_roots
    return {"path": str(folder), "parent": None if is_root else str(folder.parent), "folders": folders,
            "files": files, "truncated": len(entries) > MAXIMUM_BROWSER_ENTRIES}


def route_read_text(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the content of a text file of the readable folders, its end when it is larger than MAXIMUM_TEXT_BYTES.

    Args:
        request (PanelRequest): The request, with the 'path' of the file.

    Returns:
        Dict[str, Any]: 'path', 'text', 'size' and 'truncated'.

    Raises:
        PanelError: If the file does not exist.
    """
    path = check_readable_path(path=Path(request.require_query(name="path")), context=request.context)
    if not path.is_file():
        raise PanelError(message=f"No file {path}.", status=HTTPStatus.NOT_FOUND)
    size = path.stat().st_size
    with open(path, "rb") as text_file:
        if size > MAXIMUM_TEXT_BYTES:
            text_file.seek(size - MAXIMUM_TEXT_BYTES)
        text = text_file.read().decode(errors="replace")
    return {"path": str(path), "text": text, "size": size, "truncated": size > MAXIMUM_TEXT_BYTES}


ROUTES = {("GET", "/api/panel/information"): route_panel_information,
          ("GET", "/api/panel/browse"): route_browse_folder,
          ("GET", "/api/panel/text"): route_read_text}
