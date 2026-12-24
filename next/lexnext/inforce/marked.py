# SPDX-License-Identifier: MIT
"""The wording in force with every added and removed word marked."""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from .history import AppliedChange, OpenPoint, Version, spans_by_document, where_removed

_WORD = re.compile(r"\s+|[$€£]?\d[\d,.]*\d|[$€£]?\d|\w+|[^\w\s]")
_MOST_WORDS = 3000  # above this a replaced passage is marked as a whole
_ALIKE = 0.3  # less than this in common: showing single words would confuse


@dataclass(frozen=True, slots=True)
class Run:
    """A stretch of text. Removed words are not part of the wording in force."""

    kind: Literal["same", "added", "removed"]
    text: str
    change: AppliedChange | None = None


@dataclass(frozen=True, slots=True)
class Marked:
    """Runs in order, with the open points that belong in front of a run."""

    runs: tuple[tuple[Run, tuple[OpenPoint, ...]], ...]


@dataclass(frozen=True, slots=True)
class _Span:
    start: int
    end: int
    change: AppliedChange


def word_changes(before: str, after: str) -> list[tuple[str, int, int]] | None:
    """Compare two wordings: removed words, and the range of ``after`` that is new.

    ``None`` means that they are too long or too different for that.
    """
    a, b = _WORD.findall(before), _WORD.findall(after)
    if len(a) > _MOST_WORDS or len(b) > _MOST_WORDS:
        return None
    match = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if match.quick_ratio() < _ALIKE or match.ratio() < _ALIKE:
        return None
    starts = [0]
    for word in b:
        starts.append(starts[-1] + len(word))
    return [
        ("".join(a[i:j]), starts[k], starts[n])
        for tag, i, j, k, n in match.get_opcodes()
        if tag != "equal"
    ]


def mark(version: Version) -> Marked:
    """Mark what the amendments added and removed."""
    added: list[_Span] = []
    removed: dict[int, list[tuple[str, AppliedChange]]] = {}

    def gone(at: int, text: str, change: AppliedChange) -> None:
        if text.strip():
            removed.setdefault(at, []).append((text, change))

    for c in version.changes:
        if c.at is None:
            place = where_removed(version, c.number)
            if place is not None:
                gone(place, c.before, c)
            continue
        start, end = c.at
        intact = version.text[start:end] == c.after
        words = word_changes(c.before, c.after) if intact and c.before.strip() else None
        if words is None:
            gone(start, c.before, c)
            added += [
                _Span(a, b, c)
                for a, b, doc in spans_by_document(version, start, end)
                if doc == c.amendment
            ]
            continue
        for text, a, b in words:
            gone(start + a, text, c)
            if a < b:
                added.append(_Span(start + a, start + b, c))
    points: dict[int, list[OpenPoint]] = {}
    for p in version.unclear:
        if p.at is not None:
            points.setdefault(p.at[0], []).append(p)
    return Marked(tuple(_runs(version.text, added, removed, points)))


def _runs(
    text: str,
    added: list[_Span],
    removed: dict[int, list[tuple[str, AppliedChange]]],
    points: dict[int, list[OpenPoint]],
) -> Iterator[tuple[Run, tuple[OpenPoint, ...]]]:
    cuts = sorted({0, len(text), *removed, *points, *(x for s in added for x in (s.start, s.end))})
    begins: dict[int, list[_Span]] = {}
    for s in added:
        begins.setdefault(s.start, []).append(s)
    open_spans: list[_Span] = []
    for n, at in enumerate(cuts):
        notes = tuple(points.get(at, ()))
        for words, change in removed.get(at, ()):
            yield Run("removed", words, change), notes
            notes = ()
        if n + 1 == len(cuts):
            if notes:
                yield Run("same", ""), notes
            break
        open_spans = [s for s in open_spans if s.end > at] + begins.get(at, [])
        # A later change inside the words of an earlier one is the shorter span.
        inner = min(open_spans, key=lambda s: s.end - s.start, default=None)
        piece = text[at : cuts[n + 1]]
        yield Run("added" if inner else "same", piece, inner.change if inner else None), notes
