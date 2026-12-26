"""Reads a file in a process of its own, so that a bad one cannot take the program with it.

A hostile file can freeze what reads it, use up all memory, or crash a library written in C,
and Python cannot catch that. Each reader names the function that does its work, and this module
knows nothing of file formats. The result comes back as JSON, not as a pickle, because a process
that was taken over could send anything. This is no sandbox: such a process could still do what
the user who runs it may do.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import IO, Any, Final

from lexnext.core.document import Annotation, Block, Document, Label, Origin
from lexnext.core.model import Issue

type Answer = dict[str, Any]
type Work = Callable[[bytes, dict[str, Any], Callable[[], None]], Answer]
"""Takes the file, the options, and a function to call now and then as a sign of life. It turns
the errors it expects into an answer. Any other error is reported as ``CRASHED``."""

TOO_SLOW: Final = "too_slow"
CRASHED: Final = "crashed"

_START: Final = (
    "import json, sys; sys.path[:] = json.loads(sys.argv[1]);"
    "from lexnext.readers._apart import serve; serve(sys.argv[2])"
)
_LONGEST_ANSWER: Final = 1 << 30
"""In bytes. A longer answer is cut, and so refused."""


def read_apart(
    work: str,
    data: bytes,
    options: dict[str, Any],
    *,
    seconds: float,
    memory: int,
    pause: float | None = None,
) -> Answer:
    """Send a file to a new process. Return its answer, or ``{"error": ...}`` with the reason.

    ``work`` is a :data:`Work` as ``module:function``. The process is stopped after ``seconds``,
    or after ``pause`` seconds without a sign of life. ``memory`` is in bytes, on Linux only.
    """
    interval = seconds if pause is None else pause
    for name, value in (("seconds", seconds), ("pause", interval)):
        if isinstance(value, bool) or not 0 < value <= threading.TIMEOUT_MAX:
            raise ValueError(f"{name} must be positive and at most {threading.TIMEOUT_MAX:g}")
    if type(memory) is not int or not 0 < memory <= sys.maxsize:
        raise ValueError("memory must be a positive whole number of bytes within system limits")
    head = json.dumps({"options": options, "memory": memory}).encode()
    try:
        process = subprocess.Popen(  # noqa: S603 - our own interpreter and a fixed program
            [sys.executable, "-P", "-c", _START, json.dumps(sys.path), work],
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
        threading.Thread(target=_send, args=(process.stdin, len(head).to_bytes(4) + head, data)),
        threading.Thread(target=_receive, args=(process.stdout, lines)),
    ]
    for thread in threads:
        thread.daemon = True
        thread.start()
    try:
        return _wait(lines, seconds, interval)
    finally:
        process.kill()
        process.wait()
        for thread in threads:
            thread.join()


def _send(pipe: IO[bytes], header: bytes, data: bytes) -> None:
    try:
        with pipe:
            pipe.write(header)
            pipe.write(data)
    except OSError:  # it stopped before it had read everything
        return


def _receive(pipe: IO[bytes], lines: queue.Queue[bytes]) -> None:
    try:
        with pipe:
            while line := pipe.readline(_LONGEST_ANSWER):
                lines.put(line)
    except OSError:
        pass  # a broken pipe has the same meaning as an early end
    finally:
        lines.put(b"")


def _wait(lines: queue.Queue[bytes], seconds: float, pause: float) -> Answer:
    """Wait for the answer. An empty line is only a sign of life."""
    end = time.monotonic() + seconds
    while True:
        left = min(pause, end - time.monotonic())
        try:
            line = lines.get(timeout=max(0.0, left))
        except queue.Empty:
            return {"error": TOO_SLOW}
        if not line.endswith(b"\n"):
            return {"error": CRASHED}
        if line != b"\n":
            try:
                answer: Answer = json.loads(line)
            except (ValueError, RecursionError):
                return {"error": CRASHED}
            return answer if isinstance(answer, dict) else {"error": CRASHED}


def serve(name: str) -> None:
    """Do the work on the file on the standard input. Write its answer to the standard output."""
    # A library that prints something must not get in between.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    size = int.from_bytes(sys.stdin.buffer.read(4))
    head = json.loads(sys.stdin.buffer.read(size))
    module, _, function = name.partition(":")
    work: Work = getattr(importlib.import_module(module), function)
    _limit_memory(head["memory"])

    def alive() -> None:
        out.write(b"\n")
        out.flush()

    try:
        answer = work(sys.stdin.buffer.read(), head["options"], alive)
        line = json.dumps(answer, separators=(",", ":")).encode()
    except Exception:  # running out of memory too
        line = json.dumps({"error": CRASHED}).encode()
    out.write(line)
    out.write(b"\n")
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


def as_json(document: Document) -> dict[str, Any]:
    """Return a document as plain data."""
    # There can be an origin for every word. Send the constructor arguments
    # without recursively copying every coordinate and attribute pair.
    return {
        "text": document.text,
        "metadata": document.metadata,
        "blocks": [dataclasses.asdict(b) for b in document.blocks],
        "annotations": [
            (a.kind, a.start, a.end, a.text, dict(a.attributes)) for a in document.annotations
        ],
        "origins": [(o.start, o.end, o.locator, dict(o.attributes)) for o in document.origins],
        "issues": [dataclasses.asdict(i) for i in document.issues],
    }


def document_from(data: dict[str, Any], source_id: str | None) -> Document:
    """Build the document from what :func:`as_json` made of it."""
    return Document(
        data["text"],
        source_id,
        blocks=tuple(_block(b) for b in data["blocks"]),
        annotations=tuple(Annotation(*a) for a in data["annotations"]),
        origins=tuple(Origin(*o) for o in data["origins"]),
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
