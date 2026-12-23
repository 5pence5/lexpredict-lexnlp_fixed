"""Reads a file with tracked changes as two contracts, with what they share and who did what."""

from __future__ import annotations

import os
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import accumulate, groupby
from typing import Protocol

from lexnext import Annotation, Document
from lexnext.readers.word.package import Source
from lexnext.readers.word.reader import read_docx


class Stretch(Protocol):
    """Anything with a start and an end in a text, such as the spans of a comparison."""

    @property
    def start(self) -> int:
        """The first character."""
        ...

    @property
    def end(self) -> int:
        """The place after the last character."""
        ...


@dataclass(frozen=True, slots=True)
class Same:
    """Words that no tracked change touched: ``old.text[old:old+length] == new.text[new:...]``."""

    old: int
    new: int
    length: int


@dataclass(frozen=True, slots=True)
class Versions:
    """A contract before and after its tracked changes."""

    old: Document
    new: Document
    same: tuple[Same, ...]
    """What both have in common, in the order of ``new``. Numbers that Word computes are not
    in it, because a change elsewhere can alter them."""
    _index: tuple[_Index, _Index] = field(repr=False, compare=False)

    def changes(self, old: Stretch | None, new: Stretch | None) -> tuple[Annotation, ...]:
        """Return the tracked changes behind a difference between the two versions.

        ``old`` and ``new`` say where the difference is, and either may be ``None``. Each result
        is a ``revision.*`` annotation with ``author`` and ``date`` among its attributes. The same
        change is given once, also when both versions show it.
        """
        near = [
            (index, place, index.near(place.start, place.end))
            for index, place in zip(self._index, (old, new), strict=True)
            if place is not None
        ]
        found: dict[tuple[object, ...], Annotation] = {}
        for shown in (True, False):  # Words taken out here matter only if none here changed.
            for index, place, changes in near:
                for change in changes:
                    here = change.start < place.end and place.start < change.end
                    if here if shown else change.start == change.end:
                        words = change.text or index.words(change)
                        found.setdefault((change.kind, *change.attributes, words), change)
            if found:
                break
        return tuple(found.values())


class _Index:
    """Finds the tracked changes at a place without looking at all of them."""

    def __init__(self, document: Document) -> None:
        self._text = document.text
        found = (a for a in document.annotations if a.kind.startswith("revision."))
        self._changes = sorted(found, key=lambda a: (a.start, a.end))
        self._starts = [a.start for a in self._changes]
        self._reach = list(accumulate((a.end for a in self._changes), max))

    def words(self, change: Annotation) -> str:
        """Return the words of a change that are in the text."""
        return self._text[change.start : change.end]

    def near(self, start: int, end: int) -> list[Annotation]:
        """Return the changes that touch these words, in order."""
        near: list[Annotation] = []
        for at in range(bisect_right(self._starts, end) - 1, -1, -1):
            if self._reach[at] < start:
                break
            if self._changes[at].end >= start:
                near.append(self._changes[at])
        return near[::-1]


def read_versions(source: Source) -> Versions:
    """Read a ``.docx`` with tracked changes as the contract before them and the one after."""
    if not isinstance(source, str | os.PathLike | bytes | bytearray | memoryview):
        source = source.read()  # A stream can be read only once.
    old, new = read_docx(source, revisions="original"), read_docx(source)
    return Versions(old, new, tuple(_shared(old, new)), (_Index(old), _Index(new)))


def _shared(old: Document, new: Document) -> Iterator[Same]:
    """Match the characters of both texts that come from the same place in the file."""
    before = {key: list(group) for key, group in groupby(_pieces(old), key=lambda p: p[0])}
    out: list[Same] = []
    for key, group in groupby(_pieces(new), key=lambda p: p[0]):
        waiting = before.get(key, [])
        at = 0
        for _, offset, start, length in group:
            while at < len(waiting) and waiting[at][1] + waiting[at][3] <= offset:
                at += 1
            for _, other, place, size in waiting[at:]:
                if other >= offset + length:
                    break
                first = max(offset, other)
                last = min(offset + length, other + size)
                out.append(Same(place + first - other, start + first - offset, last - first))
    return _joined(sorted(out, key=lambda s: s.new), old.text, new.text)


def _pieces(document: Document) -> list[tuple[str, int, int, int]]:
    """Return locator, offset in the run, start and length of all text that is in the file."""
    out = []
    for origin in document.origins:
        offset = dict(origin.attributes).get("offset")
        if isinstance(offset, int):
            out.append((origin.locator, offset, origin.start, origin.end - origin.start))
    return sorted(out)


def _joined(stretches: Iterable[Same], old: str, new: str) -> Iterator[Same]:
    """Join stretches with nothing between them, or the same line end or tab, in both texts."""
    last: Same | None = None
    for item in stretches:
        if last is not None:
            gap = old[last.old + last.length : item.old]
            between = new[last.new + last.length : item.new]
            if last.old + last.length <= item.old and gap == between and not gap.strip():
                last = Same(last.old, last.new, item.new + item.length - last.new)
                continue
            yield last
        last = item
    if last is not None:
        yield last


__all__ = ["Same", "Versions", "read_versions"]
