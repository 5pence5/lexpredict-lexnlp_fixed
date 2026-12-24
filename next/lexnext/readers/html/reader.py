# SPDX-License-Identifier: MIT
"""Reads a web page, such as a filing from EDGAR, into a ``Document``."""

from __future__ import annotations

import codecs
import html
import re
from pathlib import Path
from typing import BinaryIO, Final

from lexnext import Annotation, Block, CoreError, Document, Issue

from .look import PLAIN, Look
from .parse import Event, PageParser

type Source = str | Path | bytes | BinaryIO

MAX_BYTES: Final = 100_000_000
_MESSAGES: Final = {
    "html.too_deep": "some elements are nested too deeply, so their layout was not read",
    "html.hidden_text": "the page has words that a browser does not show; they were left out",
    "html.struck_text": "some words are struck out; they are in the text, marked emphasis.strike",
    "html.guessed_encoding": "the page does not say how it was encoded, so cp1252 was used",
    "html.no_text": "the page has no text",
}
_LOOKS: Final = ("bold", "italic", "underline", "double_underline", "strike")
_CHARSET: Final = re.compile(rb"(?i)<meta[^>]{0,200}?charset\s{0,9}=\s{0,9}[\"']?([\w:.-]{1,40})")
_WRAPPER: Final = re.compile(rb"\s{0,99}(?:-----BEGIN|<(?:SEC-DOCUMENT|DOCUMENT)>)")
_MARKUP: Final = re.compile(
    r"(?i)<(?:!doctype\s|(?:html|head|body|title|meta|p|div|br|hr|h[1-6]|font|span|pre|center"
    r"|t[dr]|[uo]l|li|b|i|u|strike|del|ins|em|strong|script|style|a)(?:\s[^<>]*)?/?>)"
)
_EDGAR_TAG: Final = re.compile(r"(?i)</?(?:page|table|caption|s|c|fn|f\d+)>")
_PARAGRAPH: Final = re.compile(r"\S[^\n]*(?:\n[^\S\n]*\S[^\n]*)*")
_SPACE: Final = re.compile(r"[ \t\r\n\f\xa0]+")
_ODD: Final = re.compile("[\0\x01-\x08\x0b\x0e-\x1f\u00ad]")
_GLUED: Final = ("$", "€", "£", "¥", "(")  # tables keep the sign of an amount in its own cell
_CLOSES: Final = (")", "%")


class HtmlReadError(CoreError, ValueError):
    """The file cannot be read as a web page. ``code`` says why."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return self.message


def read_html(source: Source, *, encoding: str | None = None) -> Document:
    """Read a web page: its text, paragraphs, headings and tables, and how words are printed.

    ``source`` is a path, the bytes of the page, or a file opened in binary mode. ``encoding``
    overrides what the page says about itself.

    Words that are struck out stay in the text, with the annotation ``emphasis.strike``.
    Nothing in the page is run, and no address in it is opened.

    Raises ``HtmlReadError`` when it is too large or is no text at all. Smaller problems are
    listed in ``Document.issues``.
    """
    name = None
    if isinstance(source, str | Path):
        name = Path(source).name
        if Path(source).stat().st_size > MAX_BYTES:
            raise _too_large()
        data = Path(source).read_bytes()
    else:
        data = source if isinstance(source, bytes) else source.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise _too_large()
    codes: set[str] = set()
    text = _decode(_unwrapped(data), encoding, codes)
    if not _MARKUP.search(text):
        return _plain(text, name, codes)
    parser = PageParser()
    parser.feed(text)
    parser.close()
    writer = _Writer()
    for event in parser.events:
        writer.take(event)
    codes |= parser.codes
    if any(a.kind == "emphasis.strike" for a in writer.annotations):
        codes.add("html.struck_text")
    if not writer.position:
        codes.add("html.no_text")
    title = _SPACE.sub(" ", parser.title).strip()
    return Document(
        "".join(writer.parts),
        name,
        blocks=tuple(writer.finished()),
        annotations=tuple(sorted(writer.annotations, key=lambda a: (a.start, a.end, a.kind))),
        issues=tuple(Issue(code, _MESSAGES[code]) for code in sorted(codes)),
        metadata=(("title", title),) if title else (),
    )


def _plain(text: str, name: str | None, codes: set[str]) -> Document:
    """Read a filing that is plain text: its line ends are part of it, as in a text file."""
    text = (
        _ODD.sub("", html.unescape(_EDGAR_TAG.sub("", text)))
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    text = "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")
    if not text:
        codes.add("html.no_text")
    blocks = tuple(
        Block(f"html:p{n}", "paragraph", m.start(), m.end())
        for n, m in enumerate(_PARAGRAPH.finditer(text), 1)
    )
    issues = tuple(Issue(code, _MESSAGES[code]) for code in sorted(codes))
    return Document(text, name, blocks=blocks, issues=issues)


def _too_large() -> HtmlReadError:
    return HtmlReadError("html.too_large", f"the page is larger than {MAX_BYTES // 10**6} MB")


def _unwrapped(data: bytes) -> bytes:
    """Take off the lines that EDGAR puts before a page in a complete submission file."""
    if not _WRAPPER.match(data):
        return data
    start = data.find(b"<TEXT>")
    if start < 0:
        return data
    end = data.find(b"</TEXT>", start)
    return data[start + 6 : end if end >= 0 else len(data)]


def _decode(data: bytes, encoding: str | None, codes: set[str]) -> str:
    if encoding is None:
        for mark, name in (
            (codecs.BOM_UTF8, "utf-8-sig"),
            (codecs.BOM_UTF16_LE, "utf-16"),
            (codecs.BOM_UTF16_BE, "utf-16"),
        ):
            if data.startswith(mark):
                encoding = name
                break
    if encoding is None and b"\0" in data[:1000]:
        raise HtmlReadError("html.not_text", "the file is not a web page")
    said = None if encoding else _CHARSET.search(data, 0, 4096)
    if said:
        encoding = _known(said[1].decode("ascii"))
    if encoding is None:
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            codes.add("html.guessed_encoding")
            encoding = "cp1252"
    return data.decode(encoding, errors="replace")


def _known(name: str) -> str | None:
    """Return the encoding a browser uses for a name in the page."""
    try:
        found = codecs.lookup(name).name
        b"a".decode(found)
    except (LookupError, ValueError):
        return None
    if found in {"iso8859-1", "ascii"}:
        return "cp1252"
    return None if found.startswith(("utf-16", "utf-32", "utf-7", "unicode", "raw")) else found


class _Writer:
    """Writes the text once, from left to right, with the blocks and marks in it."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.position = 0
        self.annotations: list[Annotation] = []
        self._blocks: list[Block] = []
        self._open: list[tuple[Event, str]] = []
        self._tables: list[tuple[str, bool]] = []  # its id, and whether it is running text
        self._parents: list[str] = []
        self._gap = ""  # what goes before the next word
        self._last = ""  # the last character
        self._start = -1  # of the paragraph
        self._heading = 0
        self._row = 0  # where the row of a table that is running text began
        self._joined = False  # the next words go on after the number in the cell before
        self._marks: dict[str, tuple[int, int]] = {}
        self._starts: dict[str, int] = {}
        self._count = 0

    def take(self, event: Event) -> None:
        if event.what == "text":
            self._text(event)
        elif event.what == "line":
            self._gap = _wider(self._gap, " " if self._in_cell() else "\n")
        elif event.what == "end":
            if self._open:
                self._end(*self._open.pop())
        else:
            self._begin(event)

    def _in_cell(self) -> bool:
        return bool(self._tables) and not self._tables[-1][1]

    def _begin(self, event: Event) -> None:
        id_ = ""
        if event.what in {"block", "heading"}:
            self._break()
            self._heading = event.size
        elif event.what == "table":
            self._joined = False
            self._break()
            if not event.layout:
                id_ = self._reserve("table")
                self._parents.append(id_)
            self._tables.append((id_, event.layout))
        elif self._in_cell():
            self._finish_paragraph()
            id_ = self._reserve("row" if event.what == "row" else "cell")
            self._parents.append(id_)
            if event.what == "row":
                self._gap = _wider(self._gap, "\n")
            elif self._gap in {"", " "} and self._last:
                self._gap = "\t"
        elif event.what == "row":
            self._joined = False
            self._break()
            self._row = self.position
        elif self.position > self._row:
            self._join_cells()
        self._open.append((event, id_))

    def _join_cells(self) -> None:
        """Go on with the paragraph: the cell before this one held its number."""
        last = self._blocks[-1] if self._blocks else None
        if self._start < 0 and last is not None and last.end == self.position:
            if last.kind.startswith("table"):
                return  # a whole table stands before this one, and stays as it is
            self._start = self._blocks.pop().start
        self._gap = "\t"
        self._joined = True

    def _end(self, event: Event, id_: str) -> None:
        if event.what in {"block", "heading"}:
            self._break()
            self._heading = 0
            return
        if event.what == "table" and self._tables:
            self._tables.pop()
        if not id_:
            if event.what != "cell":
                self._joined = False
                self._break()
            return
        self._finish_paragraph()
        self._parents.remove(id_)
        start = self._starts.pop(id_, None)
        if start is not None:
            kind = "table" if event.what == "table" else f"table.{event.what}"
            wide = (("columns", event.size),) if event.what == "cell" and event.size > 1 else ()
            self._blocks.append(Block(id_, kind, start, self.position, self._parent(), None, wide))
        if event.what == "table":
            self._break()

    def _parent(self) -> str | None:
        return self._parents[-1] if self._parents else None

    def _reserve(self, name: str) -> str:
        self._count += 1
        return f"html:{name}{self._count}"

    def _break(self) -> None:
        if self._in_cell():
            self._gap = _wider(self._gap, " ")
        elif not self._joined:
            self._finish_paragraph()
            self._gap = "\n\n"

    def _finish_paragraph(self) -> None:
        for name in tuple(self._marks):
            self._finish_mark(name)
        if self._start >= 0 and self.position > self._start and not self._in_cell():
            heading = (("level", self._heading),) if self._heading else ()
            kind = "heading" if self._heading else "paragraph"
            id_ = self._reserve("p")
            self._blocks.append(
                Block(id_, kind, self._start, self.position, self._parent(), None, heading)
            )
        self._start = -1

    def _finish_mark(self, name: str) -> None:
        start, end = self._marks.pop(name)
        self.annotations.append(Annotation(f"emphasis.{name}", start, end))

    def _text(self, event: Event) -> None:
        text = _ODD.sub("", event.text)
        if event.keeps_space and not event.generated:
            text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
            self._write(text, event.look)
            return
        if not event.generated:
            text = _SPACE.sub(" ", text)
        body = text.strip(" ")
        if text[:1] == " " or not body:
            self._gap = _wider(self._gap, " " if text else "")
        if not body:
            return
        if self._last in {"\t", "\n"} and self._gap == " ":
            self._gap = ""
        self._write(body, event.look)
        if text[-1:] == " ":
            self._gap = " "

    def _write(self, text: str, look: Look) -> None:
        if not text:
            return
        gap = self._gap if self._last else ""
        self._joined = False
        if gap == "\t" and self._in_cell() and (self._last in _GLUED or text[0] in _CLOSES):
            gap = ""
        self._gap = ""
        if gap:
            self.parts.append(gap)
            self.position += len(gap)
        start = self.position
        if self._start < 0:
            self._start = start
        for id_ in self._parents:
            self._starts.setdefault(id_, start)
        self.parts.append(text)
        self.position += len(text)
        self._last = text[-1]
        if look is PLAIN and not self._marks:
            return
        for name in _LOOKS:
            if getattr(look, name):
                begun = self._marks.get(name)
                self._marks[name] = (start if begun is None else begun[0], self.position)
            elif name in self._marks:
                self._finish_mark(name)

    def finished(self) -> list[Block]:
        self._finish_paragraph()
        return sorted(self._blocks, key=lambda b: (b.start, -b.end))


def _wider(one: str, two: str) -> str:
    return max(one, two, key=("", " ", "\t", "\n", "\n\n").index)
