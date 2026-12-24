"""Reads a file in a process of its own, so that a hostile one can do no harm.

PDFium is written in C++. A file made to break it can use up all memory, or end
the whole process, and Python cannot catch that. The result comes back as JSON,
not as a pickle, because a process that was taken over could send anything. This
is no sandbox: such a process could still do what the user who runs it may do.
"""

from __future__ import annotations

import dataclasses
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from typing import IO, Any, Final

from lexnext.core.document import Annotation, Block, Document, Label, Origin
from lexnext.core.model import Issue


@dataclasses.dataclass(frozen=True, slots=True)
class Limits:
    """What reading one file may use, at most."""

    seconds: float = 3600
    """For the whole file. A scan can take several seconds a page."""
    page_seconds: float = 120
    """For opening the file, and then for each page."""
    memory: int = 4_000_000_000
    """In bytes. It has no effect on Windows and macOS, which offer no such limit."""


_START: Final = (
    "import json, sys; sys.path[:] = json.loads(sys.argv[1]);"
    "from lexnext.readers.pdf._apart import serve; serve()"
)


_LONGEST_ANSWER: Final = 1 << 30
"""In bytes. A longer answer is cut, and so refused."""


class _Blind:
    """Stands in for an OCR engine when a file is only tried out."""

    name = "none"

    def read(self, picture: Any) -> list[Any]:  # noqa: ARG002
        """See nothing."""
        return []


def read_apart(data: bytes, options: dict[str, Any], limits: Limits) -> dict[str, Any]:
    """Send a file to a new process. Return its answer, or the reason why there is none."""
    head = json.dumps({**options, "memory": limits.memory}).encode()
    try:
        process = subprocess.Popen(  # noqa: S603 - our own interpreter and a fixed program
            [sys.executable, "-P", "-c", _START, json.dumps(sys.path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            # Each arena of a thread takes 64 MB of addresses, which count as memory here.
            env={**os.environ, "MALLOC_ARENA_MAX": "2"},
        )
    except (OSError, ValueError) as error:
        message = "cannot start a process to read the file in; limits=None reads it in this one"
        raise RuntimeError(message) from error
    lines: queue.Queue[bytes] = queue.Queue()
    threads = [
        threading.Thread(target=_send, args=(process.stdin, len(head).to_bytes(4) + head + data)),
        threading.Thread(target=_receive, args=(process.stdout, lines)),
    ]
    for thread in threads:
        thread.daemon = True
        thread.start()
    try:
        return _wait(lines, limits)
    finally:
        process.kill()
        process.wait()
        for thread in threads:
            thread.join()


def _send(pipe: IO[bytes], data: bytes) -> None:
    try:
        with pipe:
            pipe.write(data)
    except OSError:  # it stopped before it had read everything
        return


def _receive(pipe: IO[bytes], lines: queue.Queue[bytes]) -> None:
    with pipe:
        while line := pipe.readline(_LONGEST_ANSWER):
            lines.put(line)
    lines.put(b"")


def _wait(lines: queue.Queue[bytes], limits: Limits) -> dict[str, Any]:
    """Wait for the answer. An empty line only says that one more page is done."""
    end = time.monotonic() + limits.seconds
    while True:
        left = min(limits.page_seconds, end - time.monotonic())
        try:
            line = lines.get(timeout=max(0.0, left))
        except queue.Empty:
            return {"error": "pdf.too_slow"}
        if not line:
            return {"error": "pdf.crashed"}
        if line != b"\n":
            try:
                answer: dict[str, Any] = json.loads(line)
            except ValueError:  # it ended in the middle of the line
                return {"error": "pdf.crashed"}
            return answer


def serve() -> None:
    """Read the file on the standard input, and write the document to the standard output."""
    from .ocr import OcrMissingError  # noqa: PLC0415
    from .reader import PdfMissingError, PdfReadError, read_here  # noqa: PLC0415

    # A library that prints something must not get in between.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    size = int.from_bytes(sys.stdin.buffer.read(4))
    options = json.loads(sys.stdin.buffer.read(size))
    _limit_memory(options.pop("memory"))
    only_try = options.pop("only_try")

    def page_done() -> None:
        out.write(b"\n")
        out.flush()

    answer: dict[str, Any]
    try:
        data = sys.stdin.buffer.read()
        engine = _Blind() if only_try else None
        document = read_here(data, **options, engine=engine, page_done=page_done)
        answer = {"tried": True} if only_try else {"document": _as_json(document)}
    except PdfReadError as error:
        answer = {"error": error.code, "message": str(error)}
    except (PdfMissingError, OcrMissingError, ValueError) as error:
        answer = {"error": type(error).__name__, "message": str(error)}
    except ImportError as error:
        message = f"install the extra 'ocr' to read scanned pages ({error})"
        answer = {"error": "OcrMissingError", "message": message}
    except Exception:
        answer = {"error": "pdf.crashed"}
    out.write(json.dumps(answer).encode() + b"\n")
    out.flush()


def _limit_memory(size: int) -> None:
    try:
        import resource  # noqa: PLC0415
    except ImportError:  # Windows
        return
    try:
        resource.setrlimit(resource.RLIMIT_AS, (size, size))
    except (OSError, ValueError):  # macOS
        return


def _as_json(document: Document) -> dict[str, Any]:
    out: dict[str, Any] = {"text": document.text, "metadata": document.metadata}
    for name in ("blocks", "annotations", "origins", "issues"):
        out[name] = [dataclasses.asdict(item) for item in getattr(document, name)]
    return out


def document_from(data: dict[str, Any], source_id: str | None) -> Document:
    """Build the document from its JSON form."""
    return Document(
        data["text"],
        source_id,
        blocks=tuple(_block(b) for b in data["blocks"]),
        annotations=tuple(
            Annotation(**{**a, "attributes": _pairs(a["attributes"])}) for a in data["annotations"]
        ),
        origins=tuple(
            Origin(**{**o, "attributes": _pairs(o["attributes"])}) for o in data["origins"]
        ),
        issues=tuple(Issue(**i) for i in data["issues"]),
        metadata=_pairs(data["metadata"]),
    )


def _block(data: dict[str, Any]) -> Block:
    label = data["label"]
    if label is not None:
        label = Label(**{**label, "value": tuple(label["value"])})
    return Block(**{**data, "label": label, "attributes": _pairs(data["attributes"])})


def _pairs(items: Sequence[Sequence[Any]]) -> tuple[tuple[str, Any], ...]:
    return tuple((name, value) for name, value in items)
