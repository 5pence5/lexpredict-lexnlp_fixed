"""One contract in memory: its text, its clauses, and what was found in it."""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Final, final

from lexnext import Annotation, Document, ExtractionResult, extract
from lexnext.compare import Comparison, compare
from lexnext.core.document import Intervals
from lexnext.extractors.terms import Analysis, analyze
from lexnext.files import _read_text
from lexnext.graph import ContractGraph, FactPicker, build_graph, facts_from_result
from lexnext.review import Review, review
from lexnext.search import ClauseSearch
from lexnext.structure.outline import is_one_of, outline

from .folders import Folders, RefusedError
from .quotes import QuoteText
from .show import Item, cut, lean, one_line

MOST_CHARACTERS: Final = 3_000_000
_KEPT: Final = 8
PDF_SECONDS: Final = 300
"""For one PDF. Every other call waits that long."""
PDF_PAGE_SECONDS: Final = 60
_WORD: Final = re.compile(
    r"^(?:the\s+)?(?:clauses?|sections?|articles?|paragraphs?|paras?\.?|§+|no\.?)\s*", re.IGNORECASE
)
_PAGE: Final = re.compile(r"\bpage=(\d+)")
type _Edition = tuple[Path, str]


@dataclass(frozen=True, slots=True)
class Place:
    """A clause or attachment."""

    start: int
    end: int
    label: str
    """Its number with its parents, such as ``4.2(a)`` or ``Schedule 1, 3``."""
    heading: str
    depth: int


def _key(label: str) -> str:
    """Return a clause number without the ways to write it that make no difference."""
    parts = [_WORD.sub("", part.strip()) for part in label.split(",")]
    return ",".join(re.sub(r"\s+|\.$", "", part).casefold() for part in parts)


@final
class Contract:
    """A contract that was read once. Everything else is worked out when first needed."""

    def __init__(
        self,
        name: str,
        document: Document,
        locale: str | None = None,
        *,
        version: str | None = None,
    ) -> None:
        """Take a document and the name to call it by."""
        self.name: Final = name
        self.document: Final = document
        self.text: Final = document.text
        self.version: Final = version or document.sha256[:8]
        self._locale: Final = locale

    @cached_property
    def result(self) -> ExtractionResult:
        """Everything the extractors found."""
        return extract(self.document, locale=self._locale, on_error="collect")

    @cached_property
    def graph(self) -> ContractGraph:
        """Who must do what, by when."""
        return build_graph(facts_from_result(self.result))

    @cached_property
    def picker(self) -> FactPicker:
        """Finds facts for a question."""
        return FactPicker(self.result)

    @cached_property
    def terms(self) -> Analysis:
        """Defined terms and references."""
        return analyze(self.document)

    @cached_property
    def review(self) -> Review:
        """What is worth a second look."""
        return review(self.result)

    @cached_property
    def search(self) -> ClauseSearch:
        """Finds clauses by their words."""
        return ClauseSearch(keep=1)

    @cached_property
    def places(self) -> tuple[Place, ...]:
        """The clauses and attachments, in order, each before its own sub-clauses."""
        found = outline(self.document)
        out: list[Place] = []
        depths: dict[str, int] = {}
        homes: dict[str, str] = {}  # the attachment that each block stands in
        blocks = [
            b for b in found.blocks if b.label and is_one_of(b.kind, ("clause", "attachment"))
        ]
        for block in sorted(blocks, key=lambda b: (b.start, -b.end)):
            assert block.label is not None  # noqa: S101 - for the type checker
            label = one_line(block.label.full or block.label.text)
            above = block.parent or ""
            home = homes.get(above, "")
            depths[block.id] = depths.get(above, -1) + 1
            if block.kind.startswith("attachment"):
                homes[block.id] = label
            elif home:
                homes[block.id] = home
                if not label.casefold().startswith(home.casefold()):
                    label = f"{home}, {label}"
            heads = (c for c in found.children(block.id) if c.kind == "heading")
            head = next((self.text[c.start : c.end] for c in heads), "")
            out.append(
                Place(block.start, block.end, label, cut(one_line(head), 120)[0], depths[block.id])
            )
        return tuple(out)

    @cached_property
    def quote_text(self) -> QuoteText:
        """The words for checking quotes and their positions in this edition."""
        return QuoteText(self)

    @cached_property
    def _index(self) -> Intervals[Place]:
        return Intervals(self.places)

    @cached_property
    def _strikes(self) -> Intervals[Annotation]:
        return Intervals(a for a in self.document.annotations if a.kind == "emphasis.strike")

    def struck(self, start: int, end: int) -> Item:
        """Show the struck words inside a passage and their original positions."""
        marks = self._strikes.overlapping(start, end)
        if not marks:
            return {}
        shown = []
        for mark in marks[:20]:
            a, b = max(mark.start, start), min(mark.end, end)
            words, left_out = cut(one_line(self.text[a:b]), 160)
            shown.append(lean(at=[a, b], quote=words, cut=True if left_out else None))
        return lean(struck=shown, more_struck=len(marks) - 20 if len(marks) > 20 else None)

    def place_of(self, start: int, end: int) -> Place | None:
        """Return the smallest clause that holds a passage."""
        holding = reversed(self._index.containing(start, end))
        return min(holding, key=lambda p: p.end - p.start, default=None)

    def places_named(self, label: str) -> tuple[Place, ...]:
        """Return the clauses with a number, or with a heading of those words."""
        wanted = _key(label)
        found = tuple(p for p in self.places if _key(p.label) == wanted)
        words = one_line(label).casefold()
        return found or tuple(p for p in self.places if p.heading.casefold().rstrip(".") == words)

    def quote(self, start: int, end: int, *, longest: int | None = None) -> Item:
        """Return a passage with its position, its clause and, in a PDF, its page."""
        whole = one_line(self.text[start:end])
        words, left_out = cut(whole, longest) if longest else cut(whole)
        place = self.place_of(start, end)
        return lean(
            quote=words,
            cut=True if left_out else None,
            at=[start, end],
            clause=place.label if place else None,
            page=self.page(start, end),
            **self.struck(start, end),
        )

    def page(self, start: int, end: int) -> int | None:
        """Return the page of a PDF on which a passage starts."""
        if not any(o.locator.startswith("pdf:") for o in self.document.origins[:1]):
            return None
        for origin in self.document.origins_of(start, end):
            if match := _PAGE.search(origin.locator):
                return int(match[1])
        return None


class PdfRefusedError(RefusedError):
    """A PDF cannot be read, and trying again would not help."""


def _open(path: Path, data: bytes) -> Document:
    """Read a file. A PDF gets much less time than it would in a program of one's own."""
    suffix = path.suffix.lower()
    if suffix == ".docx":
        from lexnext.readers.word import read_docx  # noqa: PLC0415 - only for Word

        return replace(read_docx(data), source_id=str(path))
    if suffix in (".htm", ".html"):
        from lexnext.readers.html import read_html  # noqa: PLC0415 - only for HTML

        return replace(read_html(data), source_id=str(path))
    if suffix != ".pdf":
        return Document(_read_text(lambda: data, path.name, "utf-8"), str(path))
    from lexnext.readers.pdf import (  # noqa: PLC0415 - only for this
        Limits,
        PdfMissingError,
        PdfReadError,
        read_pdf,
    )

    try:
        document = read_pdf(data, limits=Limits(seconds=PDF_SECONDS, page_seconds=PDF_PAGE_SECONDS))
        return replace(document, source_id=str(path))
    except PdfMissingError as error:
        raise RefusedError(str(error)) from None
    except PdfReadError as error:
        raise PdfRefusedError(str(error)) from None


type _Compared = tuple[Contract, Contract, Comparison]


@final
class Shelf:
    """Opens contracts from the allowed folders, and keeps the last few in memory.

    Not for several threads at once. :class:`~lexnext.mcp.Toolbox` sees to that.
    """

    def __init__(self, folders: Folders, locale: str | None = None) -> None:
        """Take the allowed folders, and the language and country when they are known."""
        self.folders: Final = folders
        self.locale: Final = locale
        self._kept: Final[OrderedDict[_Edition, Contract]] = OrderedDict()
        self._failed: Final[OrderedDict[_Edition, str]] = OrderedDict()
        # One ordered pair of editions, or one Word file with tracked changes.
        self._last: tuple[tuple[_Edition, ...], _Compared] | None = None

    def get(self, name: str) -> Contract:
        """Return a contract, read again when the file has changed."""
        return self._load(name)[1]

    def _load(self, name: str) -> tuple[_Edition, Contract]:
        path, data = self.folders.read(name)
        digest = hashlib.sha256(data).hexdigest()
        key = (path, digest)
        if key not in self._kept:
            if key in self._failed:  # it may have taken minutes, so do not try again
                self._failed.move_to_end(key)
                raise RefusedError(self._failed[key])
            try:
                document = self._fit(_open(path, data))
            except PdfRefusedError as error:
                self._failed[key] = str(error)
                if len(self._failed) > _KEPT:
                    self._failed.popitem(last=False)
                raise
            contract = Contract(self.folders.name(path), document, self.locale, version=digest[:8])
            self._keep(key, contract)
        self._kept.move_to_end(key)
        return key, self._kept[key]

    def compare(self, old: str, new: str) -> _Compared:
        """Compare two files."""
        before, first = self._load(old)
        after, second = self._load(new)
        key = (before, after)
        if self._last is None or self._last[0] != key:
            self._last = key, (first, second, compare(first.document, second.document))
        return self._last[1]

    def redline(self, name: str) -> _Compared:
        """Compare a Word file before its tracked changes with the same file after them."""
        from lexnext.readers.word import read_versions  # noqa: PLC0415 - only for this

        path, data = self.folders.read(name)
        if path.suffix.lower() != ".docx":
            raise RefusedError(
                "only a Word file can hold tracked changes; name the older version in old"
            )
        digest = hashlib.sha256(data).hexdigest()
        key = ((path, digest),)
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        versions = read_versions(data)
        shown = self.folders.name(path)
        version = digest[:8]
        first = Contract(shown, self._fit(versions.old), self.locale, version=f"{version}-before")
        second = Contract(shown, self._fit(versions.new), self.locale, version=version)
        formatted = any(a.kind == "revision.format" for a in versions.new.annotations)
        if first.text == second.text and not formatted:
            raise RefusedError(
                "this file has no tracked changes to the text; name the older version in old"
            )
        changes = compare(versions.old, versions.new, same=versions.same)
        if first.text == second.text and not changes.changes:
            raise RefusedError(
                "this file has tracked formatting changes only; check those changes in Word"
            )
        self._last = key, (first, second, changes)
        return self._last[1]

    def _keep(self, key: _Edition, contract: Contract) -> None:
        for known in [k for k in self._kept if k[0] == key[0]]:
            del self._kept[known]
        self._kept[key] = contract
        while len(self._kept) > _KEPT:
            self._kept.popitem(last=False)

    @staticmethod
    def _fit(document: Document) -> Document:
        if len(document.text) > MOST_CHARACTERS:
            raise RefusedError(f"the text is longer than {MOST_CHARACTERS:,} characters")
        if not document.text.strip():
            raise RefusedError("no text could be read from this file; it may be a scan")
        return document
