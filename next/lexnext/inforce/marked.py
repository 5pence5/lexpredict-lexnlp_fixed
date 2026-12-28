# SPDX-License-Identifier: MIT
"""The wording in force with every added and removed word marked."""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from .history import AppliedChange, OpenPoint, Version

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
    if before == after:
        return []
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


def _removed(version: Version) -> dict[int, list[tuple[str, AppliedChange]]]:
    """Place the missing parts of the signed contract in their original order."""
    parts = []
    for c, change in zip(version.changes, version.consolidated.changes, strict=True):
        offset = 0
        for doc, start, end in change.before:
            # A later amendment can remove words supplied by an earlier one.
            # Only the signed words belong in the text when all edits are rejected.
            if doc == version.contract:
                parts.append((start, c.before[offset : offset + end - start], c))
            offset += end - start
    kept = iter(s for s in version.consolidated.segments if s.doc == version.contract)
    following = next(kept, None)
    removed: dict[int, list[tuple[str, AppliedChange]]] = {}
    at = 0
    for start, text, change_made in sorted(parts, key=lambda p: p[0]):
        while following and following.source < start:
            at = following.end
            following = next(kept, None)
        removed.setdefault(at, []).append((text, change_made))
    return removed


def _detail(
    span: _Span,
    text: str,
    added: list[_Span],
    removed: dict[int, list[tuple[str, AppliedChange]]],
) -> bool:
    """Mark changed words in one replacement, keeping any adjacent deletions in order."""
    gone = removed.get(span.start)
    if not gone:
        return False
    index = 0
    if len(gone) > 1:
        try:
            index = gone.index((span.change.before, span.change))
        except ValueError:
            return False
    before, by = gone[index]
    words = word_changes(before, text[span.start : span.end])
    if words is None:
        return False
    removed[span.start] = gone[:index]
    for old, a, b in words:
        if old:
            removed.setdefault(span.start + a, []).append((old, by))
        if a < b:
            added.append(_Span(span.start + a, span.start + b, span.change))
    if index + 1 < len(gone):
        removed.setdefault(span.end, []).extend(gone[index + 1 :])
    return True


def mark(version: Version) -> Marked:
    """Mark the difference between the signed wording and the wording in force."""
    added: list[_Span] = []
    removed = _removed(version)
    boundaries = {s.start for s in version.consolidated.segments if s.doc == version.contract}
    boundaries.add(len(version.text))
    for c, change in zip(version.changes, version.consolidated.changes, strict=True):
        for start, end in change.written:
            span = _Span(start, end, c)
            # Keep overlapping edits separate. Only align words when there is
            # a single run of new text between surviving parts of the contract.
            if end not in boundaries or not _detail(span, version.text, added, removed):
                added.append(span)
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
    begins = {s.start: s for s in added}
    active: _Span | None = None
    for n, at in enumerate(cuts):
        notes = tuple(points.get(at, ()))
        for words, change in removed.get(at, ()):
            yield Run("removed", words, change), notes
            notes = ()
        if n + 1 == len(cuts):
            if notes:
                yield Run("same", ""), notes
            break
        if active is None or active.end <= at:
            active = begins.get(at)
        piece = text[at : cuts[n + 1]]
        yield Run("added" if active else "same", piece, active.change if active else None), notes
