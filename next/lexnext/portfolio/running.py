# SPDX-License-Identifier: MIT
"""Reads many files at once, each in a process that may crash without harm.

The engine's own batches take documents that are already open. Here opening the file is
the slow and dangerous part, so it happens in the worker too. A worker that crashes or
takes too long is replaced, and only the file it was reading is given up.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import multiprocessing
import os
import signal
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any, Final, final

import lexnext
from lexnext._output import check_output
from lexnext.core.api import default_engine
from lexnext.core.batch import usable_cpus
from lexnext.core.document import Document
from lexnext.core.engine import Engine
from lexnext.core.errors import WorkerStartError
from lexnext.core.language import guess_language
from lexnext.files import open_document
from lexnext.review import CHECKS, NEEDS
from lexnext.review import review as review_contract

from .cells import Row, row_from_json, row_to_json
from .files import Listed, Listing, list_contracts
from .journal import Journal
from .reading import KINDS, READING_VERSION, read_row

LANGUAGE: Final = "en"
_MOST_BYTES: Final = 500_000_000
_START_LIMIT: Final = 300.0


@dataclass(frozen=True, slots=True)
class Portfolio:
    """The rows of all contracts, in the order of the files."""

    rows: tuple[Row, ...]
    listing: Listing
    read_now: int = 0
    """How many files were read in this run. The others that were read were known already."""


@dataclass(frozen=True, slots=True)
class Progress:
    """How far a run is."""

    done: int
    total: int
    row: Row


def read_contracts(
    paths: Sequence[str | Path],
    *,
    locale: str = LANGUAGE,
    workers: int | None = None,
    timeout: float = 900.0,
    journal: str | Path | None = None,
    review: bool = True,
    on_progress: Callable[[Progress], None] | None = None,
) -> Portfolio:
    """Read every contract in ``paths`` and return one row for each.

    A file that cannot be read gets a row that says why. It never stops the others.

    Args:
        paths: Folders, which are read with everything below them, and files.
        locale: English, with the country when it is known: ``en-GB`` reads 03/04/2020 as
            3 April and "$" as the contract says. Plain ``en`` is read as American.
        workers: Number of processes. ``None`` means every usable processor.
        timeout: Seconds that one file may take. A scan takes about 2 seconds a page.
        journal: A file that remembers finished contracts. Give the same one again to go on
            after a stop, or to read only what is new. It holds passages of the contracts.
        review: Whether to look for risks and gaps too. That makes reading the text, though
            not the opening of the files, take about twice as long.
        on_progress: Called after each file, in this process.

    Scripts need an ``if __name__ == "__main__":`` guard, as with ``extract_many``.
    """
    if locale.split("-", maxsplit=1)[0].lower() != LANGUAGE:
        raise ValueError("only English contracts can be read; pass en, or en with a country")
    count = usable_cpus() if workers is None else workers
    if count < 1:
        raise ValueError("workers must be at least 1")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    listing = list_contracts(paths)
    where = None if journal is None else Path(journal)
    if where is not None:
        check_output(where, (item.path for item in listing.files))
    with Journal(where, _settings(locale, review)) as book:
        run = _Run(listing.files, book, _Pool(count, timeout, locale, review), on_progress)
        rows = run.rows()
        book.close(keep=run.contents)
    return Portfolio(rows, listing, run.read_now)


def _kinds(review: bool) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*KINDS, *NEEDS))) if review else KINDS


def _settings(locale: str, review: bool) -> str:
    """Name everything that can change a row, so that old rows are not mixed with new ones."""
    engine = default_engine()
    plan = engine.plan(locale, _kinds(review), None)
    versions = sorted(f"{step.spec.id} {step.spec.version}" for step in plan.steps)
    asked = [*_kinds(review), *(sorted(CHECKS) if review else ())]
    text = json.dumps([lexnext.__version__, READING_VERSION, locale, review, asked, versions])
    return hashlib.sha256(text.encode()).hexdigest()


@final
class _Run:
    def __init__(
        self,
        files: Sequence[Listed],
        book: Journal,
        pool: _Pool,
        on_progress: Callable[[Progress], None] | None,
    ) -> None:
        self.files: Final = files
        self.book: Final = book
        self.pool: Final = pool
        self.on_progress: Final = on_progress
        self.read_now = 0
        self.done: Final[dict[int, Row]] = {}
        self._first: Final[dict[str, int]] = {}
        self._same: Final[dict[int, int]] = {}
        self._content: Final[dict[int, str]] = {}

    @property
    def contents(self) -> list[str]:
        """The contents worth keeping: files that were read, wholly or in part."""
        good = (i for i in self._first.values() if self.done[i].status != "failed")
        return [self._content[i] for i in sorted(good)]

    def rows(self) -> tuple[Row, ...]:
        crashed: list[int] = []
        for index, answer in self.pool.run(self._to_read()):
            if answer.crashed:
                crashed.append(index)
            else:
                self._read(index, answer.row)
        # What crashed may only have run out of memory next to the others: try it alone.
        self.pool.workers = 1
        for index, answer in self.pool.run((i, self.files[i]) for i in sorted(crashed)):
            self._read(index, answer.row)
        for index, first in self._same.items():
            original = self.done[first]
            name = self.files[index].name
            self._finish(index, replace(original, file=name, same_as=original.file))
        return tuple(self.done[i] for i in range(len(self.files)))

    def _to_read(self) -> Iterator[tuple[int, Listed]]:
        """Yield the files that are not known yet, and settle the others."""
        for index, listed in enumerate(self.files):
            if listed.problem is not None:
                self._finish(index, Row(listed.name, "failed", problems=(listed.problem,)))
                continue
            try:
                content = _fingerprint(listed.path)
            except (OSError, ValueError) as error:
                self._finish(index, Row(listed.name, "failed", problems=(_say(error),)))
                continue
            if content in self._first:
                self._same[index] = self._first[content]
                continue
            self._first[content] = index
            self._content[index] = content
            if known := self.book.get(content):
                self._finish(index, replace(known, file=listed.name))
            else:
                yield index, listed

    def _read(self, index: int, row: Row) -> None:
        row = replace(row, file=self.files[index].name)
        if row.status != "failed":  # failures are tried again next time
            self.read_now += 1
            self.book.add(self._content[index], row)
        self._finish(index, row)

    def _finish(self, index: int, row: Row) -> None:
        self.done[index] = row
        if self.on_progress is not None:
            self.on_progress(Progress(len(self.done), len(self.files), row))


def _fingerprint(path: Path) -> str:
    if path.stat().st_size > _MOST_BYTES:
        raise ValueError("larger than 500 MB, so it was not read")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return f"{digest}{path.suffix.lower()}"


def _say(error: BaseException) -> str:
    """Put an error in one line for the person who ran this."""
    if isinstance(error, OSError) and error.strerror:
        return error.strerror
    return " ".join(str(error).split()) or type(error).__name__


# -- in the worker -------------------------------------------------------------------


def read_file(path: str | Path, name: str, *, locale: str = LANGUAGE, review: bool = True) -> Row:
    """Read one file in this process and return its row. Problems are in the row."""
    try:
        document = open_document(path)
        return _row(document, name, locale, default_engine(), review)
    except MemoryError:
        return Row(name, "failed", problems=("it needs more memory than there is",))
    except Exception as error:
        return Row(name, "failed", problems=(_say(error),))


def _row(document: Document, name: str, locale: str, engine: Engine, review: bool) -> Row:
    issues = tuple(issue.message for issue in document.issues)
    if not document.text.strip():
        return Row(name, "failed", problems=("no text was found in it", *issues))
    language = guess_language(document.text)
    if language not in (None, LANGUAGE):
        said = f"it seems to be written in another language ({language}); only English is read"
        return Row(name, "failed", problems=(said, *issues))
    result = engine.extract(document, locale=locale, kinds=_kinds(review), on_error="collect")
    found = failed = None
    if review:
        try:
            found = review_contract(result)
        except Exception as error:  # the columns are worth having without it
            failed = f"risks and gaps were not looked for: {_say(error)}"
    row = read_row(result, name, day_first=_day_first(locale), review=found)
    if failed:
        row = replace(row, problems=(*row.problems, failed))
    if language is None:
        doubt = "too little plain English to be sure that it is a contract in English"
        row = replace(row, problems=(doubt, *row.problems))
    return row


def _day_first(locale: str) -> bool:
    """Return whether the country writes the day before the month."""
    _, _, country = locale.partition("-")
    return country.upper() not in ("", "US", "PH")


type _Read = Callable[..., Row]


def _serve(connection: Connection, locale: str, review: bool, read: _Read) -> None:
    """Answer one file at a time until the other side goes away."""
    if hasattr(os, "setsid"):
        # A group of its own, so that the readers it starts can be stopped with it.
        with contextlib.suppress(OSError):
            os.setsid()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    engine = default_engine()
    engine.load(engine.plan(locale, _kinds(review), None))
    with contextlib.suppress(EOFError, OSError):
        connection.send_bytes(b"ready")
        while True:
            path, name = json.loads(connection.recv_bytes())
            row = read(os.fsdecode(bytes.fromhex(path)), name, locale=locale, review=review)
            connection.send_bytes(json.dumps(row_to_json(row)).encode())


# -- in the parent -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Answer:
    row: Row
    crashed: bool = False


@dataclass(slots=True, eq=False)
class _Slot:
    process: Any
    connection: Connection
    since: float = field(default_factory=time.monotonic)
    ready: bool = False
    work: tuple[int, Listed] | None = None


@final
class _Pool:
    def __init__(
        self,
        workers: int,
        timeout: float,
        locale: str,
        review: bool = True,
        read: _Read = read_file,
    ) -> None:
        self.workers = workers
        self.timeout: Final = timeout
        self.locale: Final = locale
        self.review: Final = review
        self.read: Final = read
        self._context: Final = multiprocessing.get_context("spawn")
        self._slots: Final[list[_Slot]] = []

    def run(self, files: Iterable[tuple[int, Listed]]) -> Iterator[tuple[int, _Answer]]:
        """Yield answers as they come. The files are asked for one by one."""
        source = iter(files)
        waiting: deque[tuple[int, Listed]] = deque()
        more = True
        try:
            while True:
                while more and len(waiting) <= self.workers:
                    if (item := next(source, None)) is None:
                        more = False
                    else:
                        waiting.append(item)
                self._hand_out(waiting)
                if not waiting and not any(slot.work for slot in self._slots):
                    return
                yield from self._collect()
        finally:
            for slot in self._slots:
                _stop(slot)
            self._slots.clear()

    def _hand_out(self, waiting: deque[tuple[int, Listed]]) -> None:
        for slot in list(self._slots):
            if not waiting:
                return
            if slot.ready and slot.work is None:
                index, listed = waiting[0]
                order = [os.fsencode(listed.path).hex(), listed.name]
                try:
                    slot.connection.send_bytes(json.dumps(order).encode())
                except OSError:  # it died while idle, so no file is to blame
                    self._slots.remove(slot)
                    _stop(slot)
                    continue
                waiting.popleft()
                slot.work, slot.since = (index, listed), time.monotonic()
        starting = sum(not slot.ready for slot in self._slots)
        for _ in range(min(self.workers - len(self._slots), len(waiting) - starting)):
            self._slots.append(self._start())

    def _start(self) -> _Slot:
        ours, theirs = self._context.Pipe()
        work = (theirs, self.locale, self.review, self.read)
        process = self._context.Process(target=_serve, args=work, daemon=True)
        try:
            process.start()
        finally:
            theirs.close()  # so that we notice when it dies
        return _Slot(process, ours)

    def _collect(self) -> Iterator[tuple[int, _Answer]]:
        now = time.monotonic()
        busy = [slot for slot in self._slots if slot.work or not slot.ready]
        patience = min((slot.since + self._limit(slot) - now for slot in busy), default=0.0)
        by_connection = {slot.connection: slot for slot in busy}
        for connection in wait(list(by_connection), max(0.0, min(patience, _START_LIMIT))):
            slot = by_connection[connection]  # type: ignore[index]
            if (answer := self._receive(slot)) is not None:
                yield answer
        now = time.monotonic()
        for slot in [s for s in busy if s in self._slots and (s.work or not s.ready)]:
            if now - slot.since > self._limit(slot) and not slot.connection.poll():
                said = f"stopped: it took longer than {self.timeout:g} seconds"
                if (lost := self._lose(slot, said, crashed=False)) is not None:
                    yield lost

    def _limit(self, slot: _Slot) -> float:
        return self.timeout if slot.ready else _START_LIMIT

    def _receive(self, slot: _Slot) -> tuple[int, _Answer] | None:
        try:
            data = slot.connection.recv_bytes()
        except (EOFError, OSError):
            return self._lose(slot, "the reader crashed on this file", crashed=True)
        if not slot.ready:
            slot.ready = True
            return None
        assert slot.work is not None  # noqa: S101 - it only speaks when it is asked
        index, _ = slot.work
        slot.work = None
        return index, _Answer(row_from_json(json.loads(data)))

    def _lose(self, slot: _Slot, said: str, *, crashed: bool) -> tuple[int, _Answer] | None:
        """Give up a worker, and the file it was reading."""
        self._slots.remove(slot)
        _stop(slot)
        if not slot.ready:
            raise WorkerStartError(
                "a process could not start reading; scripts need an "
                "'if __name__ == \"__main__\":' guard"
            )
        if slot.work is None:
            return None
        index, listed = slot.work
        return index, _Answer(Row(listed.name, "failed", problems=(said,)), crashed)


def _stop(slot: _Slot) -> None:
    slot.connection.close()
    if hasattr(os, "killpg") and slot.ready and slot.process.pid:
        with contextlib.suppress(OSError):
            os.killpg(slot.process.pid, signal.SIGKILL)
    if slot.process.is_alive():
        slot.process.kill()
    slot.process.join()
    slot.process.close()


__all__ = ["Portfolio", "Progress", "read_contracts", "read_file"]
