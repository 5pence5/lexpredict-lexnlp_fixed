"""Build the contract explorer, or run it on this computer.

    python explorer.py                                  # open the samples
    python explorer.py --text a.txt --result a.json     # open your own result
    python explorer.py --live                           # run the 3.0 core on files you open
    python explorer.py --engine package.module:function # or any other extractor
    python explorer.py --build out.html                 # write one self-contained page

The engine function takes the contract text and returns a result in the
extraction/1 format, as a dict or as an object with a to_dict() method.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dates import Timeline, core_timeline, with_timeline
from reading import CORE, Library, ReadError
from worth import core_review, with_review

HERE = Path(__file__).resolve().parent
ORDER = ("terpene-supply", "storefront-hosting", "content-licence")
MAX_BODY = 40_000_000
# The page is one file, may only talk to this server, and no other page may frame it.
POLICY = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}


def read_text(path: Path) -> str:
    """Read text without changing line endings, so positions stay exact."""
    with path.open(encoding="utf-8", newline="") as handle:
        return handle.read()


def edited(folder: Path) -> str:
    """Return a sample's newer version: its text with the changes listed in edits.json."""
    text = read_text(folder / "contract.txt")
    for old, new in json.loads(read_text(folder / "edits.json"))["edits"]:
        if text.count(old) != 1:
            raise ValueError(f"This must occur once in {folder.name}: {old!r}")
        text = text.replace(old, new)
    return text


def load_comparison(folder: Path) -> dict[str, Any] | None:
    """Return the newer version and its recorded comparison, when there is one."""
    recorded = folder / "compare.json"
    if not recorded.is_file():
        return None
    return {
        "about": json.loads(read_text(folder / "edits.json"))["about"],
        "text": edited(folder),
        "result": json.loads(read_text(recorded)),
    }


def load_samples() -> list[dict[str, Any]]:
    """Return every sample as the page expects it."""
    samples = []
    for name in ORDER:
        folder = HERE / "samples" / name
        result = json.loads(read_text(folder / "result.json"))
        live = folder / "live.json"
        samples.append(
            {
                "key": name,
                "title": result["sample"]["title"],
                "text": read_text(folder / "contract.txt"),
                "result": result,
                # Real extractor output, when some has been recorded.
                "live": json.loads(read_text(live)) if live.is_file() else None,
                "compare": load_comparison(folder),
            }
        )
    return samples


def build_page() -> str:
    """Return the whole explorer as one HTML page with no outside requests."""
    web = HERE / "web"
    # "</" would end the script element early; "\u003c" means the same in JSON.
    data = json.dumps(load_samples(), ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    page = read_text(web / "index.html")
    for name in ("style.css", "core.js", "app.js"):
        page = page.replace("/*{{" + name + "}}*/", read_text(web / name))
    return page.replace("{{samples}}", data)


def load_engine(name: str) -> Callable[[str], Any]:
    """Import package.module:function."""
    module, _, function = name.partition(":")
    if not function:
        raise SystemExit("--engine needs the form package.module:function")
    found: Callable[[str], Any] = getattr(importlib.import_module(module), function)
    return found


def core_engine() -> Callable[[str], Any]:
    """Return the 3.0 core's extract() with every plug-in it finds."""
    sys.path.insert(0, str(HERE.parent))
    try:
        core = importlib.import_module(CORE)
    except ModuleNotFoundError as error:
        raise SystemExit(
            f"--live needs the 3.0 core ({CORE}), which is not in this copy yet"
        ) from error
    return lambda text: core.extract(text, locale="en")


def core_comparer() -> Callable[[str, str], Any] | None:
    """Return the 3.0 core's version comparison, or None when this copy has none."""
    try:
        found: Callable[[str, str], Any] = importlib.import_module(f"{CORE}.compare").compare
    except ModuleNotFoundError:
        return None
    return found


def make_handler(
    opened: list[dict[str, Any]],
    engine: Callable[[str], Any] | None,
    comparer: Callable[[str, str], Any] | None = None,
    library: Library | None = None,
    timeline: Timeline | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Return a request handler for one run."""

    class Handler(BaseHTTPRequestHandler):
        timeout = 60  # seconds without a byte, so that a stuck sender does not hold a thread

        def reply(self, body: str, kind: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            data = body.encode("utf-8", "surrogatepass")
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", POLICY)
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def reply_json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            self.reply(json.dumps(value), "application/json", status)

        def is_local(self) -> bool:
            """Refuse other host names, so a website cannot reach this server by DNS rebinding."""
            host = self.headers.get("Host", "").lower()
            return (
                host.rpartition(":")[0] if host[-1:].isdigit() and ":" in host else host
            ) in LOCAL_HOSTS

        def do_GET(self) -> None:
            if not self.is_local():
                self.reply_json({"error": "Open this page as localhost."}, HTTPStatus.FORBIDDEN)
            elif self.path.partition("?")[0] in ("/", "/index.html"):
                self.reply(build_page(), "text/html")
            elif self.path == "/api/status":
                self.reply_json(
                    {
                        "engine": engine is not None,
                        "compare": comparer is not None,
                        "dates": timeline is not None,
                        "reads": sorted(library.readers) if library else [],
                        "install": library.missing if library else {},
                        "opened": opened,
                    }
                )
            else:
                self.reply_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = self.headers.get("Content-Length", "")
            tasks: dict[str, tuple[Callable[..., Any] | None, tuple[str, ...]]] = {
                "/api/extract": (engine, ("text",)),
                "/api/compare": (comparer, ("old", "new")),
                "/api/dates": (timeline, ("text", "events", "start")),
                "/api/read": (library.read if library else None, ("name", "data")),
            }
            run, names = tasks.get(self.path, (None, ()))
            if run is None:
                self.reply_json({"error": "No extractor is connected."}, HTTPStatus.NOT_FOUND)
            # A web page elsewhere cannot send this content type without permission.
            elif not self.is_local() or self.headers.get_content_type() != "application/json":
                self.reply_json({"error": "Refused"}, HTTPStatus.FORBIDDEN)
            elif not length.isdecimal() or not length.isascii() or int(length) > MAX_BODY:
                self.reply_json(
                    {"error": "The contract is too large."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE
                )
            else:
                self.work(run, names, int(length))

        def work(self, run: Callable[..., Any], names: tuple[str, ...], length: int) -> None:
            """Run the extractor, the comparison or a reader on what was sent."""
            try:
                body = json.loads(self.rfile.read(length))
                texts = [body[name] for name in names]
                if not all(isinstance(text, str) for text in texts):
                    raise TypeError
            except (ValueError, KeyError, TypeError, RecursionError):
                self.reply_json(
                    {"error": "Expected a JSON object with the contract text."},
                    HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                result = run(*texts)
                self.reply_json(result.to_dict() if hasattr(result, "to_dict") else result)
            except ReadError as error:
                self.reply_json({"error": str(error)}, HTTPStatus.UNPROCESSABLE_ENTITY)
            except Exception as error:
                # The message may quote the contract, so only the type is passed on.
                self.reply_json(
                    {"error": f"The extractor failed ({type(error).__name__})."},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            """Keep the terminal quiet."""

    return Handler


def open_file(
    path: Path,
    result: Path | None,
    engine: Callable[[str], Any] | None,
    library: Library | None,
) -> dict[str, Any]:
    """Return one contract from the command line as the page expects it."""
    if library and path.suffix.lower() in library.readers:
        try:
            read = library.open(path.name, path.read_bytes())
        except ReadError as error:
            raise SystemExit(str(error)) from error
    else:
        read = {"text": read_text(path), "notes": [], "lines": False}
    entry = {"key": "own-1", "title": path.stem, "found": result is None, **read}
    if result:
        entry["result"] = json.loads(read_text(result))
    elif engine:
        found = engine(read["text"])
        entry["result"] = found.to_dict() if hasattr(found, "to_dict") else found
    return entry


def main() -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--text", type=Path, help="a contract as UTF-8 text, or a Word or PDF file with --live"
    )
    parser.add_argument("--result", type=Path, help="its extraction/1 result")
    parser.add_argument("--engine", help="extractor to connect, as package.module:function")
    parser.add_argument("--live", action="store_true", help="connect the 3.0 core")
    parser.add_argument(
        "--build", type=Path, metavar="FILE", help="write one self-contained page and stop"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args()
    if args.build:
        args.build.parent.mkdir(parents=True, exist_ok=True)
        args.build.write_text(build_page(), encoding="utf-8", newline="")
        print(f"Wrote {args.build}")
        return 0
    engine = load_engine(args.engine) if args.engine else core_engine() if args.live else None
    comparer = core_comparer() if args.live else None
    timeline = core_timeline() if args.live and not args.engine else None
    review = core_review() if args.live and not args.engine else None
    if engine and review:
        engine = with_review(engine, review)
    if engine and timeline:
        engine = with_timeline(engine, timeline)
    library = Library() if args.live else None
    if library and engine:
        engine = library.whole(engine)
        comparer = library.whole(comparer) if comparer else None
    opened: list[dict[str, Any]] = []
    if args.text:
        if not (args.result or engine):
            parser.error("--text needs --result, --live or --engine")
        opened.append(open_file(args.text, args.result, engine, library))
    elif args.result:
        parser.error("--result needs --text")
    # Bound to this computer only: contracts are confidential.
    try:
        server = ThreadingHTTPServer(
            ("127.0.0.1", args.port), make_handler(opened, engine, comparer, library, timeline)
        )
    except OSError as error:
        raise SystemExit(
            f"Port {args.port} is not available ({error.strerror}). Try --port 0."
        ) from error
    address = f"http://localhost:{server.server_port}/"
    print(f"Contract explorer: {address}  (Ctrl+C stops it)")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
