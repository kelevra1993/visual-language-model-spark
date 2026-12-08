"""
Documentation page of the control panel: the Markdown files of the repository (the README, the references, the task
workflows, the benchmark plans) listed by folder and sent as text for the page to render, so that what every script
and setting does is read next to the forms that launch them. The images and links of a document are resolved by the
page relative to its folder.
"""

from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List

from vision_training.control_panel.panel_server import PanelError, PanelRequest

# Folders of the documents, relative to the repository, besides the README at its root
DOCUMENTATION_FOLDERS = ["documentation", "tutorials", "vision_training"]

# Folders never searched (environments, caches, the copies of the runs)
SKIPPED_FOLDER_NAMES = {".venv", "node_modules", "__pycache__", "run_snapshots", ".git"}


def list_documents(repository_root: Path) -> List[Dict[str, Any]]:
    """
    Lists the Markdown documents of the repository with their folder and title (their first heading).

    Args:
        repository_root (Path): The repository.

    Returns:
        List[Dict[str, Any]]: 'path' (relative to the repository), 'folder', 'title' and 'size', the README first.
    """
    paths = [repository_root / "README.md"]
    for folder_name in DOCUMENTATION_FOLDERS:
        paths += sorted(path for path in (repository_root / folder_name).rglob("*.md")
                        if not SKIPPED_FOLDER_NAMES & set(path.relative_to(repository_root).parts))
    documents = []
    for path in paths:
        if not path.is_file():
            continue
        title = next((line.lstrip("#").strip() for line in path.read_text(errors="replace").splitlines()
                      if line.startswith("#")), path.stem)
        relative_path = path.relative_to(repository_root)
        documents.append({"path": str(relative_path), "folder": str(relative_path.parent), "title": title,
                          "size": path.stat().st_size})
    return documents


def route_list_documents(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the Markdown documents of the repository.

    Args:
        request (PanelRequest): The request.

    Returns:
        Dict[str, Any]: 'documents' and the 'repository_root' the paths are relative to.
    """
    return {"documents": list_documents(repository_root=request.context.repository_root),
            "repository_root": str(request.context.repository_root)}


def route_read_document(request: PanelRequest) -> Dict[str, Any]:
    """
    Answers the text of a Markdown document of the repository.

    Args:
        request (PanelRequest): The request, with the 'path' of the document relative to the repository.

    Returns:
        Dict[str, Any]: 'path', 'absolute_path' and 'text'.

    Raises:
        PanelError: If the path leaves the repository or is not a Markdown file.
    """
    repository_root = request.context.repository_root.resolve()
    path = (repository_root / request.require_query(name="path")).resolve()
    if repository_root not in path.parents or path.suffix != ".md" or not path.is_file():
        raise PanelError(message=f"No Markdown document {request.query['path']} in the repository.",
                         status=HTTPStatus.NOT_FOUND)
    return {"path": str(path.relative_to(repository_root)), "absolute_path": str(path), "text": path.read_text()}


ROUTES = {("GET", "/api/documentation/list"): route_list_documents,
          ("GET", "/api/documentation/read"): route_read_document}
