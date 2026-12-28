"""Runs many documents on several processes.

Each worker holds one engine. The parent hands a worker new documents only
when it is idle, so neither side can block the other on a full pipe. Workers
that crash or run too long are replaced, and only the document they were
working on is affected.
"""

from __future__ import annotations

import contextlib
import math
import multiprocessing
import os
import pickle
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, wait
from typing import Any, Final

from lexnext.core.api import default_engine
from lexnext.core.document import Document
from lexnext.core.engine import Engine, Options
from lexnext.core.errors import (
    ConfigurationError,
    DocumentTimeoutError,
    WorkerCrashError,
    WorkerStartError,
)
from lexnext.core.model import Issue
from lexnext.core.result import ExtractionResult
from lexnext.core.values import ValueCodec

_READY: Final = "ready"
_OK: Final = "ok"
_ERROR: Final = "error"
_CHUNK_CHARACTERS: Final = 200_000


def usable_cpus() -> int:
    """Return how many processors this process may use."""
    return os.process_cpu_count() or 1


def extract_many(
    documents: Iterable[str | Document],
    *,
    locale: str | None = None,
    workers: int | None = None,
    max_pending: int | None = None,
    timeout: float | None = None,
    engine_factory: Callable[[], Engine] = default_engine,
    **options: Any,
) -> Iterator[ExtractionResult]:
    """Run :func:`lexnext.extract` on many documents and yield results in input order.

    Args:
        documents: Read lazily, at most ``max_pending`` ahead.
        locale: As for ``extract()``.
        workers: Number of processes. ``None`` means every usable processor.
            ``1`` runs in this process, unless ``timeout`` is set.
        max_pending: How many documents may be read but not yet yielded.
            ``None`` means twice the workers. Raise it for many small documents.
        timeout: Seconds one document may take. A slower one is stopped. Loading that
            plug-ins do in their ``load()`` method does not count.
        engine_factory: Builds the engine inside each worker. Must be importable.
        options: As for ``extract()``, except ``engine``.

    With ``on_error="collect"``, a crash or timeout becomes an issue on that
    document. Otherwise it raises. Closing the iterator stops the workers.

    Finished results are handed over before the next document is read, but the
    source is read in this thread: while it waits, so does everything else.

    """
    if isinstance(documents, (str, Document)):
        raise TypeError("extract_many() needs several documents; use extract() for one")
    if "engine" in options:
        raise TypeError("pass engine_factory to extract_many(), not engine")
    count = usable_cpus() if workers is None else workers
    pending = 2 * count if max_pending is None else max_pending
    if count < 1 or pending < 1:
        raise ValueError("workers and max_pending must be at least 1")
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be positive and finite")
    choice: dict[str, Any] = {
        name: options.pop(name) for name in ("kinds", "extractors") if name in options
    }
    checked = Options(**options)
    arguments: dict[str, Any] = {"locale": locale, **choice, **options}
    if count == 1 and timeout is None:
        return _in_process(documents, engine_factory, arguments)
    return _Pool(count, pending, timeout, engine_factory, arguments, checked).run(documents)


def _in_process(
    documents: Iterable[str | Document],
    engine_factory: Callable[[], Engine],
    arguments: dict[str, Any],
) -> Iterator[ExtractionResult]:
    engine = engine_factory()
    for document in documents:
        yield engine.extract(document, **arguments)


def _worker(
    connection: Connection,
    started: Any,
    engine_factory: Callable[[], Engine],
    arguments: dict[str, Any],
) -> None:
    try:
        engine = engine_factory()
        choice = (arguments.get("kinds"), arguments.get("extractors"))
        if arguments["locale"] is None:
            engine.check_names(*choice)
            engine.load()
        else:
            engine.load(engine.plan(arguments["locale"], *choice))
    except Exception as error:
        connection.send((_ERROR, -1, _portable(error)))
        return
    connection.send((_READY, -1, engine.codec if _is_portable(engine.codec) else None))
    with contextlib.suppress(EOFError, KeyboardInterrupt):
        while (work := connection.recv()) is not None:
            for index, document in work:
                started.value = time.monotonic()
                message: tuple[str, int, Any]
                try:
                    result = engine.extract(document, **arguments)
                    message = (
                        _OK,
                        index,
                        (
                            result.extractions,
                            result.relations,
                            result.issues,
                            result.locale,
                            result.settings,
                        ),
                    )
                except Exception as error:
                    message = (_ERROR, index, _portable(error))
                started.value = 0.0
                try:
                    connection.send(message)
                except (pickle.PicklingError, AttributeError, TypeError) as error:
                    # Nothing was written: the message is pickled before it is sent.
                    problem = ConfigurationError(
                        "results cannot be sent between processes "
                        f"({type(error).__name__}); value classes must be defined at the top "
                        "level of an importable module"
                    )
                    connection.send((_ERROR, index, (problem, None)))


def _is_portable(value: object) -> bool:
    try:
        pickle.loads(pickle.dumps(value))  # noqa: S301 - our own bytes
    except Exception:
        return False
    return True


def _portable(error: Exception) -> tuple[Exception, BaseException | None]:
    """Return an error and its cause in a form that survives pickling, which drops causes."""
    cause = error.__cause__
    return (
        error if _is_portable(error) else WorkerCrashError(f"failed with {type(error).__name__}"),
        cause if cause is not None and _is_portable(cause) else None,
    )


@dataclass(slots=True, eq=False)
class _Slot:
    process: Any
    connection: Connection
    started: Any
    ready: bool = False
    work: deque[tuple[int, Document]] = field(default_factory=deque)


class _Pool:
    def __init__(
        self,
        workers: int,
        max_pending: int,
        timeout: float | None,
        engine_factory: Callable[[], Engine],
        arguments: dict[str, Any],
        options: Options,
    ) -> None:
        self.workers = workers
        self.max_pending = max_pending
        self.chunk = max(1, max_pending // (2 * workers))
        self.timeout = timeout
        self.engine_factory = engine_factory
        self.arguments = arguments
        self.collect = options.on_error == "collect"
        self.context = multiprocessing.get_context("spawn")
        self.slots: list[_Slot] = []
        self.queue: deque[tuple[int, Document]] = deque()
        self.done: dict[int, ExtractionResult | Exception] = {}
        self.codec: ValueCodec | None = None
        self.idle_deaths = 0

    def _start(self) -> _Slot:
        parent, child = self.context.Pipe()
        started = self.context.RawValue("d", 0.0)
        process = self.context.Process(
            target=_worker,
            args=(child, started, self.engine_factory, self.arguments),
            daemon=True,
        )
        try:
            process.start()
        except Exception:
            parent.close()
            raise
        finally:
            child.close()  # So that the parent notices when the worker dies.
        return _Slot(process, parent, started)

    def _stop(self, slot: _Slot) -> None:
        slot.connection.close()
        if slot.process.is_alive():
            slot.process.kill()
        slot.process.join()
        slot.process.close()

    def run(self, documents: Iterable[str | Document]) -> Iterator[ExtractionResult]:
        source = iter(documents)
        source_error: Exception | None = None
        exhausted = False
        read = yielded = 0
        try:
            while True:
                while yielded in self.done:
                    outcome = self.done.pop(yielded)
                    if isinstance(outcome, Exception):
                        raise outcome
                    yielded += 1
                    yield outcome
                if not exhausted and read - yielded < self.max_pending:
                    # Whatever was read before a failing source is still finished.
                    try:
                        value = next(source)
                        document = value if isinstance(value, Document) else Document(value)
                    except StopIteration:
                        exhausted = True
                    except Exception as error:
                        exhausted, source_error = True, error
                    else:
                        self.queue.append((read, document))
                        read += 1
                    waiting = exhausted or read - yielded >= self.max_pending
                    if len(self.queue) >= self.chunk or waiting:
                        self._dispatch()
                    self._receive(block=False)
                    continue
                if read == yielded:
                    if source_error is not None:
                        raise source_error
                    return
                self._dispatch()
                self._receive(block=True)
        finally:
            for slot in self.slots:
                self._stop(slot)
            self.slots.clear()

    def _dispatch(self) -> None:
        idle = [slot for slot in self.slots if slot.ready and not slot.work]
        for slot in idle:
            if not self.queue:
                break
            characters = 0
            while self.queue and len(slot.work) < self.chunk and characters < _CHUNK_CHARACTERS:
                item = self.queue.popleft()
                characters += len(item[1].text)
                slot.work.append(item)
            try:
                slot.connection.send(list(slot.work))
            except OSError:
                # It died while it was idle, so no document is to blame.
                self.queue.extendleft(reversed(slot.work))
                slot.work.clear()
                self.idle_deaths += 1
                if self.idle_deaths > 10 * self.workers:
                    raise WorkerCrashError("workers keep dying while they are idle") from None
                self._lost(slot, None)
        # A failed send may have removed the last worker. Replace it before waiting.
        starting = sum(not slot.ready for slot in self.slots)
        missing = min(self.workers - len(self.slots), len(self.queue) - starting)
        for _ in range(missing):
            self.slots.append(self._start())

    def _receive(self, *, block: bool) -> None:
        by_connection = {slot.connection: slot for slot in self.slots}
        for connection in wait(list(by_connection), self._patience() if block else 0):
            slot = by_connection[connection]  # type: ignore[index]
            try:
                message = slot.connection.recv()
            except (EOFError, OSError):
                self._lost(slot, None)
                continue
            self._accept(slot, message)
        if self.timeout is not None:
            now = time.monotonic()
            for slot in list(self.slots):
                started = slot.started.value
                if started and now - started > self.timeout and not slot.connection.poll():
                    self._lost(slot, DocumentTimeoutError("a document took too long"))

    def _patience(self) -> float | None:
        if self.timeout is None:
            return None
        now = time.monotonic()
        limits = [
            started + self.timeout - now for slot in self.slots if (started := slot.started.value)
        ]
        # A worker may start its document just after this look at the clock.
        return max(0.001, min([*limits, self.timeout, 1.0]))

    def _accept(self, slot: _Slot, message: tuple[str, int, Any]) -> None:
        status, index, payload = message
        if status == _ERROR:
            payload, payload.__cause__ = payload
        if status == _READY:
            slot.ready = True
            if self.codec is None:
                self.codec = payload or self.engine_factory().codec
            return
        if index < 0:
            raise payload
        _, document = slot.work.popleft()
        if status == _ERROR:
            self.done[index] = payload
            return
        extractions, relations, issues, locale, settings = payload
        codec = self.codec or ValueCodec()
        self.done[index] = ExtractionResult(
            document, extractions, relations, issues, locale, codec, settings
        )

    def _lost(self, slot: _Slot, reason: Exception | None) -> None:
        """Replace a dead or stuck worker. Only its current document is given up."""
        self.slots.remove(slot)
        was_ready, work = slot.ready, slot.work
        if reason is None:
            slot.process.join(timeout=5)
        code = slot.process.exitcode
        self._stop(slot)
        if not was_ready:
            raise WorkerStartError(
                f"a worker stopped while starting (exit code {code}); engine_factory must be "
                "importable, and scripts need an 'if __name__ == \"__main__\":' guard"
            )
        if not work:
            return
        index, document = work.popleft()
        self.queue.extendleft(reversed(work))
        if reason is None:
            reason = WorkerCrashError(f"a worker died on document {index} (exit code {code})")
            issue = Issue("worker_crashed", "the worker process died on this document")
        else:
            reason = DocumentTimeoutError(f"document {index} took longer than {self.timeout} s")
            issue = Issue("timeout", "stopped: the document took longer than the time limit")
        if self.collect:
            self.done[index] = ExtractionResult(document, (), (), (issue,))
        else:
            self.done[index] = reason
