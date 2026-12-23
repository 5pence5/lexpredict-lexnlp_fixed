"""Run a tool over documents in its own Python, one document at a time.

Tools run as separate programs and speak JSON lines. That keeps their
dependencies and licences apart from this package, and means one hang or
crash costs one document instead of the run.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .datasets import canonical
from .scoring import Document, Prediction

ADAPTERS = Path(__file__).with_name("adapters")


def adapter_names() -> list[str]:
    return sorted(path.stem.removeprefix("run_") for path in ADAPTERS.glob("run_*.py"))


@dataclass
class Result:
    id: str
    predictions: list[Prediction]
    seconds: float
    error: str | None = None


class ToolError(RuntimeError):
    """The tool could not start, or does not offer this task."""


class _Tool:
    def __init__(self, command: Sequence[str], environment: dict[str, str]):
        self._process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=environment
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self._process.stdout
        for line in self._process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def receive(self, timeout: float) -> dict | None:
        """Return the next message, or None if the tool ended. Raises queue.Empty on timeout."""
        line = self._lines.get(timeout=timeout)
        return None if line is None else json.loads(line)

    def send(self, message: dict) -> None:
        assert self._process.stdin
        self._process.stdin.write(json.dumps(message) + "\n")
        self._process.stdin.flush()

    def close(self) -> None:
        self._process.kill()
        self._process.wait()


def _start(command: Sequence[str], environment: dict[str, str], timeout: float) -> _Tool:
    tool = _Tool(command, environment)
    try:
        hello = tool.receive(timeout)
    except queue.Empty:
        hello = {"error": f"not ready after {timeout:.0f} seconds"}
    if not hello or "error" in hello:
        tool.close()
        raise ToolError((hello or {}).get("error", "the tool stopped while starting; see its messages above"))
    return tool


def _work(
    command: Sequence[str], environment: dict[str, str], documents: Sequence[Document], timeout: float, kind: str
) -> list[Result]:
    results = []
    tool: _Tool | None = None
    try:
        for document in documents:
            tool = tool or _start(command, environment, 300)
            try:
                tool.send({"text": document.text, "region": document.region})
                reply = tool.receive(timeout)
                error = "the tool stopped" if reply is None else reply.get("error")
            except queue.Empty:
                reply, error = None, f"no answer after {timeout:.0f} seconds"
            except BrokenPipeError:
                reply, error = None, "the tool stopped"
            if reply is None:
                tool.close()
                tool = None
            reply = reply or {}
            predictions = [
                Prediction(start, end, None if value is None else canonical(value, kind), *confidence)
                for start, end, value, *confidence in reply.get("spans", [])
            ]
            results.append(Result(document.id, predictions, reply.get("seconds", timeout), error))
    finally:
        if tool:
            tool.close()
    return results


def run(
    adapter: str,
    capability: str,
    language: str,
    documents: Sequence[Document],
    python: str,
    source: str | None = None,
    workers: int = 1,
    timeout: float = 60,
) -> list[Result]:
    """Run ``adapter`` on every document and return results in document order.

    ``source`` is put first on the tool's import path, to score a checkout
    without installing it. A failed document counts as no predictions.
    """
    script = Path(adapter) if adapter.endswith(".py") else ADAPTERS / f"run_{adapter}.py"
    if not script.exists():
        raise ToolError(f"unknown adapter {adapter!r}; choose from {', '.join(adapter_names())} or give a .py file")
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    paths = [str(ADAPTERS)] + ([str(Path(source).resolve())] if source else [])
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    command = [python, str(script), capability, language]
    # Longest first, dealt out in turn, so workers finish together.
    order = sorted(range(len(documents)), key=lambda i: -len(documents[i].text))
    shards = [order[i::workers] for i in range(workers) if order[i::workers]]
    with ThreadPoolExecutor(max_workers=max(1, len(shards))) as pool:
        done = pool.map(
            lambda shard: _work(command, environment, [documents[i] for i in shard], timeout, capability), shards
        )
        results = {i: r for shard, part in zip(shards, done, strict=True) for i, r in zip(shard, part, strict=True)}
    return [results[i] for i in range(len(documents))]
