"""Reads a file in a process of its own, so that a hostile one can do no harm.

PDFium is written in C++. A file made to break it can use up all memory, or end
the whole process, and Python cannot catch that. The result comes back as JSON,
not as a pickle, because a process that was taken over could send anything.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from collections.abc import Sequence
from typing import Any, Final

from lexnext.core.document import Annotation, Block, Document, Label, Origin
from lexnext.core.model import Issue


@dataclasses.dataclass(frozen=True, slots=True)
class Limits:
    """What reading one file may use, at most."""

    seconds: float = 120
    memory: int = 3_000_000_000
    """In bytes. It has no effect on Windows and macOS, which offer no such limit."""


_START: Final = (
    "import json, sys; sys.path[:] = json.loads(sys.argv[1]);"
    "from lexnext.readers.pdf._apart import serve; serve()"
)


def read_apart(data: bytes, options: dict[str, Any], limits: Limits) -> dict[str, Any]:
    """Send a file to a new process. Return its answer, or the reason why there is none."""
    head = json.dumps({**options, "memory": limits.memory}).encode()
    command = [sys.executable, "-c", _START, json.dumps(sys.path)]
    try:
        done = subprocess.run(  # noqa: S603 - our own interpreter and a fixed program
            command,
            input=len(head).to_bytes(4) + head + data,
            capture_output=True,
            timeout=limits.seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"error": "pdf.too_slow"}
    if done.returncode:
        return {"error": "pdf.crashed"}
    answer: dict[str, Any] = json.loads(done.stdout)
    return answer


def serve() -> None:
    """Read the file on the standard input, and write the document to the standard output."""
    from .ocr import OcrMissingError  # noqa: PLC0415
    from .reader import PdfMissingError, PdfReadError, read_pdf  # noqa: PLC0415

    size = int.from_bytes(sys.stdin.buffer.read(4))
    options = json.loads(sys.stdin.buffer.read(size))
    _limit_memory(options.pop("memory"))
    answer: dict[str, Any]
    try:
        answer = {"document": _as_json(read_pdf(sys.stdin.buffer.read(), **options))}
    except PdfReadError as error:
        answer = {"error": error.code, "message": str(error)}
    except (PdfMissingError, OcrMissingError, ValueError) as error:
        answer = {"error": type(error).__name__, "message": str(error)}
    except MemoryError:
        answer = {"error": "pdf.crashed"}
    sys.stdout.write(json.dumps(answer))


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
