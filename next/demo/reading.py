"""Read the contract files a person opens, with the 3.0 core's own readers."""

from __future__ import annotations

import base64
import functools
import importlib
import importlib.util
from collections import Counter
from collections.abc import Callable
from pathlib import PurePath
from typing import Any

CORE = "lexnext"  # The core's placeholder import name.
# File ending: module and function. A reader that this copy lacks is not offered.
READERS = {".docx": ("readers.word", "read_docx"), ".pdf": ("readers.pdf", "read_pdf")}
# What a reader needs besides the core, and how to get it.
NEEDS = {".pdf": "pypdfium2"}
# A page is stopped after a minute and a file after half an hour: a long scan needs time.
LIMITS = {"seconds": 1800, "page_seconds": 60}
REASONS = {
    "pdf.password": "it needs a password. Save a copy without one and open that",
    "pdf.damaged": "it is damaged or is not a PDF",
    "pdf.too_slow": "it took too long",
    "pdf.crashed": "it is damaged in a way that stops the PDF reader, or it needs too much memory",
}
KEPT = 20


class ReadError(Exception):
    """A file could not be read. The message is for the person and holds no contract text."""


class Library:
    """The files opened in one run, kept in memory only.

    The page works with plain text. A reader also knows the clauses, tables and
    numbering, so the extractors get the whole document whenever its text comes back.
    """

    def __init__(self) -> None:
        self.readers: dict[str, Callable[[bytes], Any]] = {}
        self.missing: dict[str, str] = {}
        self._documents: dict[str, Any] = {}
        for ending, (module, function) in READERS.items():
            try:
                found = importlib.import_module(f"{CORE}.{module}")
            except ModuleNotFoundError:
                continue
            part = NEEDS.get(ending)
            if part and importlib.util.find_spec(part) is None:
                self.missing[ending] = part
            else:
                read = getattr(found, function)
                # The Word reader's own limits are short enough.
                self.readers[ending] = with_limits(read, found) if ending == ".pdf" else read

    def read(self, name: str, data: str) -> dict[str, Any]:
        """Read a file sent as base64. Return its text and what the person should know."""
        try:
            return self.open(name, base64.b64decode(data, validate=True))
        except ValueError as error:
            raise ReadError("The file did not arrive whole. Try again.") from error

    def open(self, name: str, data: bytes) -> dict[str, Any]:
        """Read the bytes of a file."""
        ending = PurePath(name).suffix.lower()
        if part := self.missing.get(ending):
            raise ReadError(f"To open {ending} files, run: python -m pip install {part}")
        reader = self.readers.get(ending)
        if reader is None:
            raise ReadError("This kind of file cannot be read here.")
        try:
            document = reader(data)
        except Exception as error:
            text = reason(error)
            raise ReadError(f"This file was not read: {text.rstrip('.')}.") from error
        if not document.text.strip():
            raise ReadError(" ".join(["No text was found in this file.", *notes(document)]))
        self._documents[document.text] = document
        while len(self._documents) > KEPT:
            del self._documents[next(iter(self._documents))]
        # A reader ends every paragraph with one line break; plain text files use blank lines.
        return {
            "text": document.text,
            "notes": notes(document),
            "lines": True,
            "pages": pages(document),
            "doubtful": doubtful(document),
        }

    def whole(self, run: Callable[..., Any]) -> Callable[..., Any]:
        """Return ``run`` with each text replaced by its document, when there is one."""
        return lambda *texts: run(*(self._documents.get(text, text) for text in texts))


def with_limits(read: Callable[..., Any], module: Any) -> Callable[[bytes], Any]:
    """Return ``read`` with a time limit, when the reader has limits."""
    if not hasattr(module, "Limits"):
        return read
    return functools.partial(read, limits=module.Limits(**LIMITS))


def reason(error: Exception) -> str:
    """Say why a file could not be read, without repeating anything from the file."""
    code = getattr(error, "code", None)
    if known := REASONS.get(str(code)):
        return known
    # The Word reader's errors carry a plain message without contract text.
    message = getattr(error, "message", None) if code else None
    return str(message or f"it could not be opened ({type(error).__name__})")


def pages(document: Any) -> list[list[int]]:
    """Return where each page starts in the text, as [position, page number]."""
    starts: dict[int, int] = {}
    for origin in getattr(document, "origins", ()):
        page = dict(origin.attributes).get("page")
        if isinstance(page, int):
            starts[page] = min(origin.start, starts.get(page, origin.start))
    return sorted([start, page] for page, start in starts.items())


def doubtful(document: Any) -> list[list[int]]:
    """Return the words that were probably misread in a scan, as [start, end]."""
    marks = (note for note in document.annotations if note.kind == "reading.doubtful")
    return sorted([mark.start, mark.end] for mark in marks)


def notes(document: Any) -> list[str]:
    """Say what is in the file but not in the text."""
    kinds = Counter(note.kind.partition(".")[0] for note in document.annotations)
    found = []
    if changes := kinds["revision"]:
        found.append(f"Tracked changes: {changes}. The text shows all of them accepted.")
    if comments := kinds["comment"]:
        found.append(f"Comments left out of the text: {comments}.")
    messages = dict.fromkeys(str(issue.message).rstrip(".") for issue in document.issues)
    return found + [f"{message[:1].upper()}{message[1:]}." for message in messages]
