"""
HTTP layer of the control panel (serve_control_panel.py): the server holding the panel context (the repository, the
experiments folders, the state folder of the jobs and the managers of the jobs and services), the request handler
answering the page files of 'static/', the files of the machine shown by the pages (images, logs, figures) and the JSON
routes registered by the modules of the panel (ROUTE_MODULES), each module listing its routes in a 'ROUTES'
dictionary keyed by method and path. A route is a module-level function receiving a PanelRequest and returning a JSON
value, a FileResponse or a TextResponse; a PanelError gives the page its message with a client error status.
"""

import importlib
import json
import mimetypes
import threading
import traceback

from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

# Folder of the page files (index.html, the style sheet, the core script and one script per page in 'pages/')
STATIC_FOLDER = Path(__file__).absolute().parent / "static"

# Modules of the panel whose 'ROUTES' dictionary is served, imported once when the server starts
ROUTE_MODULES = ["vision_training.control_panel.panel_routes",
                 "vision_training.control_panel.job_manager",
                 "vision_training.control_panel.system_status",
                 "vision_training.control_panel.run_discovery",
                 "vision_training.control_panel.run_details",
                 "vision_training.control_panel.evaluation_explorer",
    "vision_training.control_panel.detection_explorer",
                 "vision_training.control_panel.configuration_files",
                 "vision_training.control_panel.configuration_sweeps",
                 "vision_training.control_panel.export_size_explorer",
                 "vision_training.control_panel.machine_resources",
                 "vision_training.control_panel.tool_catalog",
                 "vision_training.control_panel.services",
                 "vision_training.control_panel.dataset_browser",
                 "vision_training.control_panel.inference_sessions",
                 "vision_training.control_panel.serving",
                 "vision_training.control_panel.documentation_pages"]

# Largest JSON body accepted (a configuration file or an image sent for inference, base64 encoded)
MAXIMUM_BODY_BYTES = 64 * 1024 * 1024


class PanelError(Exception):
    """
    Refusal of a request by a route of the panel, its message shown by the page: a missing or wrong parameter, a file
    outside the allowed folders, a job that cannot be stopped.
    """

    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        """
        Keeps the message and the status of the refusal.

        Args:
            message (str): The reason of the refusal, shown by the page.
            status (HTTPStatus): The HTTP status of the answer (default: 400).
        """
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass
class FileResponse:
    """
    A file of the machine sent as the answer of a route (an image of a run, a figure, a log), its media type guessed
    from its name unless given.
    """
    path: Path
    content_type: Optional[str] = None


@dataclass
class TextResponse:
    """
    A text built by a route and sent as it is (an HTML page, a CSV export), with its media type.
    """
    text: str
    content_type: str = "text/plain; charset=utf-8"


@dataclass
class PanelContext:
    """
    State shared by every route of the panel: the repository the jobs run in and its Python, the experiments folders
    searched for runs, the folders whose files the pages may read, the state folder (jobs, settings, notes) and the
    managers created by the modules when the server starts (keyed by name in 'managers').
    """
    repository_root: Path
    python_executable: Path
    experiments_roots: List[Path]
    readable_roots: List[Path]
    state_folder: Path
    host: str
    port: int
    managers: Dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class PanelRequest:
    """
    A request received by a route: its path, the parameters of its query (one value each), its JSON body (empty for a
    GET) and the context of the panel.
    """
    path: str
    query: Dict[str, str]
    body: Dict[str, Any]
    context: PanelContext

    def require_query(self, name: str) -> str:
        """
        Reads a parameter the route cannot answer without, so that a page calling it wrongly is told which one.

        Args:
            name (str): The name of the query parameter.

        Returns:
            str: Its value.

        Raises:
            PanelError: If the parameter is missing.
        """
        if name not in self.query:
            raise PanelError(message=f"Missing query parameter '{name}' for {self.path}.")
        return self.query[name]

    def require_body(self, name: str) -> Any:
        """
        Reads a key of the JSON body the route cannot answer without.

        Args:
            name (str): The key of the body.

        Returns:
            Any: Its value.

        Raises:
            PanelError: If the key is missing.
        """
        if name not in self.body:
            raise PanelError(message=f"Missing key '{name}' in the body of {self.path}.")
        return self.body[name]


def check_readable_path(path: Path, context: PanelContext) -> Path:
    """
    Resolves a path a page asks to read and refuses one outside the readable folders of the panel (the repository, the
    experiments folders and the data folders given at launch), so that the file route never serves the rest of the
    machine even when a link is forged.

    Args:
        path (Path): The requested path, absolute.
        context (PanelContext): The context of the panel, giving the readable folders.

    Returns:
        Path: The resolved path.

    Raises:
        PanelError: If the path is relative or outside every readable folder (403).
    """
    if not path.is_absolute():
        raise PanelError(message=f"Expected an absolute path, got {path}.")
    resolved_path = path.resolve()
    for readable_root in context.readable_roots:
        if resolved_path == readable_root or readable_root in resolved_path.parents:
            return resolved_path
    raise PanelError(message=f"The path {path} is outside the folders the panel may read "
                             f"({', '.join(str(root) for root in context.readable_roots)}).",
                     status=HTTPStatus.FORBIDDEN)


def load_routes() -> Dict[Tuple[str, str], Callable[[PanelRequest], Any]]:
    """
    Gathers the routes of every module of ROUTE_MODULES, so that each part of the panel declares its own routes next
    to its code and the server answers all of them.

    Returns:
        Dict[Tuple[str, str], Callable[[PanelRequest], Any]]: The route function of every (method, path).

    Raises:
        ValueError: If two modules declare the same route.
    """
    routes: Dict[Tuple[str, str], Callable[[PanelRequest], Any]] = {}
    for module_name in ROUTE_MODULES:
        module = importlib.import_module(name=module_name)
        for route_key, route_function in module.ROUTES.items():
            if route_key in routes:
                raise ValueError(f"The route {route_key} is declared twice, the second time by {module_name}.")
            routes[route_key] = route_function
    return routes


class ControlPanelServer(ThreadingHTTPServer):
    """
    Local server of the control panel: one thread per request, the context shared by every route and the routes of
    every module of ROUTE_MODULES.
    """

    daemon_threads = True

    def __init__(self, context: PanelContext) -> None:
        """
        Starts listening on the host and port of the context and loads the routes.

        Args:
            context (PanelContext): The context of the panel.
        """
        super().__init__(server_address=(context.host, context.port), RequestHandlerClass=ControlPanelHandler)
        self.context = context
        self.routes = load_routes()


class ControlPanelHandler(BaseHTTPRequestHandler):
    """
    Answers the requests of the pages: '/' and the files of 'static/', '/files?path=' for a readable file of the
    machine, and the JSON routes of the modules ('/api/...').
    """

    server: ControlPanelServer

    def send_body(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        """
        Answers a request with a body of the given type, never cached so that a reloaded page shows the current files.

        Args:
            status (HTTPStatus): The status of the answer.
            body (bytes): The body.
            content_type (str): The media type of the body.
        """
        self.send_response(code=status)
        self.send_header(keyword="Content-Type", value=content_type)
        self.send_header(keyword="Content-Length", value=str(len(body)))
        self.send_header(keyword="Cache-Control", value="no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status: HTTPStatus, content: Any) -> None:
        """
        Answers a request with a JSON body, the paths and other values JSON cannot hold written as text.

        Args:
            status (HTTPStatus): The status of the answer.
            content (Any): The body of the answer.
        """
        self.send_body(status=status, body=json.dumps(obj=content, default=str).encode(encoding="utf-8"),
                       content_type="application/json")

    def send_file(self, path: Path, content_type: Optional[str]) -> None:
        """
        Answers a request with the content of a file, its media type guessed from its name when not given.

        Args:
            path (Path): The file.
            content_type (Optional[str]): Its media type, None to guess it.

        Raises:
            PanelError: If the file does not exist (404).
        """
        if not path.is_file():
            raise PanelError(message=f"No file {path}.", status=HTTPStatus.NOT_FOUND)
        guessed_type = mimetypes.guess_type(url=str(path))[0] or "application/octet-stream"
        if guessed_type.startswith("text/") or guessed_type in ["application/javascript", "application/json"]:
            guessed_type += "; charset=utf-8"
        self.send_body(status=HTTPStatus.OK, body=path.read_bytes(), content_type=content_type or guessed_type)

    def read_query(self) -> Dict[str, str]:
        """
        Reads the parameters of the query of the request, keeping the last value of a repeated one.

        Returns:
            Dict[str, str]: The value of every parameter.
        """
        parsed_query = parse_qs(qs=urlparse(url=self.path).query, keep_blank_values=True)
        return {name: values[-1] for name, values in parsed_query.items()}

    def read_json_body(self) -> Dict[str, Any]:
        """
        Reads the JSON body of a POST request, empty when the request has none.

        Returns:
            Dict[str, Any]: The body.

        Raises:
            PanelError: If the body is too large, not JSON or not an object.
        """
        body_length = int(self.headers.get("Content-Length", "0"))
        if body_length > MAXIMUM_BODY_BYTES:
            raise PanelError(message=f"The body of {body_length} bytes is larger than {MAXIMUM_BODY_BYTES} bytes.")
        if body_length == 0:
            return {}
        try:
            body = json.loads(self.rfile.read(body_length))
        except json.JSONDecodeError as error:
            raise PanelError(message=f"The body is not JSON: {error}.") from error
        if not isinstance(body, dict):
            raise PanelError(message="The body must be a JSON object.")
        return body

    def answer_route(self, method: str) -> None:
        """
        Answers a request: a JSON route of the modules, a readable file, or a page file, the refusals of the routes
        with their message and status and any other error with its traceback, printed in the server console too.

        Args:
            method (str): "GET" or "POST".
        """
        path = urlparse(url=self.path).path
        try:
            # Routes of the modules of the panel
            route_function = self.server.routes.get((method, path))
            if route_function is not None:
                request = PanelRequest(path=path, query=self.read_query(),
                                       body=self.read_json_body() if method == "POST" else {},
                                       context=self.server.context)
                result = route_function(request)
                if isinstance(result, FileResponse):
                    self.send_file(path=result.path, content_type=result.content_type)
                elif isinstance(result, TextResponse):
                    self.send_body(status=HTTPStatus.OK, body=result.text.encode(encoding="utf-8"),
                                   content_type=result.content_type)
                else:
                    self.send_json(status=HTTPStatus.OK, content=result)
                return

            # A readable file of the machine, an image of a run or a figure of an evaluation
            if method == "GET" and path == "/files":
                file_path = check_readable_path(path=Path(self.read_query().get("path", "")),
                                                context=self.server.context)
                self.send_file(path=file_path, content_type=None)
                return

            # The page files, the index for '/' and any route of the pages (the router of the page reads the hash)
            if method == "GET" and not path.startswith("/api/"):
                relative_path = "index.html" if path in ["/", ""] else path.lstrip("/")
                static_path = (STATIC_FOLDER / relative_path).resolve()
                if STATIC_FOLDER not in static_path.parents:
                    raise PanelError(message=f"No page file {path}.", status=HTTPStatus.NOT_FOUND)
                self.send_file(path=static_path, content_type=None)
                return
            raise PanelError(message=f"Unknown route {method} {path}.", status=HTTPStatus.NOT_FOUND)
        except PanelError as error:
            self.send_json(status=error.status, content={"error": error.message})
        except (BrokenPipeError, ConnectionResetError):
            # The page went away before the answer: nothing to answer
            return
        except (Exception, SystemExit) as error:
            # A failure of the code a route calls (a configuration loader exiting on a refused file included) is shown
            # by the page with its traceback, the server answering the next requests
            error_text = "".join(traceback.format_exception(error))
            print(f"Error answering {method} {path}:\n{error_text}", flush=True)
            self.send_json(status=HTTPStatus.INTERNAL_SERVER_ERROR,
                           content={"error": f"{type(error).__name__}: {error}", "traceback": error_text})

    def do_GET(self) -> None:
        """
        Answers a GET request (answer_route).
        """
        self.answer_route(method="GET")

    def do_POST(self) -> None:
        """
        Answers a POST request (answer_route).
        """
        self.answer_route(method="POST")

    def log_message(self, message_format: str, *args: Any) -> None:
        """
        Keeps the console of the server to the errors, without a line for every request of the pages, which poll the
        jobs and the machine every few seconds.

        Args:
            message_format (str): The format of the request line.
            *args (Any): Its values.
        """
