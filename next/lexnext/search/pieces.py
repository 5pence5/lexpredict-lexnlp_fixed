# SPDX-License-Identifier: MIT
"""Cuts a contract into the pieces that search ranks, and links them to each other."""

from __future__ import annotations

import itertools
import re
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from lexnext.core.model import Span
from lexnext.extractors.terms import Analysis, Clause

LARGE: Final = 1200
_PARAGRAPH: Final = re.compile(r"\n[ \t\xa0\r]*\n\s*")
_SENTENCE: Final = re.compile(r"(?<=[.;:])[\"\u201d\u2019)]*\s+(?=[\"\u201c\u2018(A-Z0-9])")
_WORD: Final = re.compile(r"\w\w+")
_FULL_DEFINITIONS: Final = ("means", "includes", "row")


@dataclass(frozen=True, slots=True)
class Piece:
    """A sub-clause or paragraph, with where it stands in the contract."""

    span: Span
    path: str
    """Titles of the clauses it is in, and the words that introduce a list."""
    clause: str | None
    """The id of the innermost clause."""
    top: str | None
    """The id of the outermost clause."""


def cut(text: str, analysis: Analysis) -> list[Span]:
    """Cut at clauses, paragraphs and definitions, and long pieces at sentences."""
    cuts = {0, len(text)}
    for clause in analysis.clauses:
        cuts |= {clause.start, clause.end}
    cuts |= {match.end() for match in _PARAGRAPH.finditer(text)}
    cuts |= {d.body[0] for d in analysis.definitions if d.kind in _FULL_DEFINITIONS}
    out: list[Span] = []
    places = sorted(cuts)
    waiting: int | None = None
    for start, end in itertools.pairwise(places):
        first = start if waiting is None else waiting
        # A number or a title on its own goes with what follows it.
        if len(_WORD.findall(text, first, end)) < 5 and end < len(text):
            waiting = first
            continue
        waiting = None
        for a, b in _sentences(text, first, end):
            piece = _trim(text, a, b)
            if piece is not None:
                out.append(piece)
    return out


def _sentences(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    while end - start > LARGE:
        stops = [m.end() for m in _SENTENCE.finditer(text, start + 400, min(end, start + LARGE))]
        if stops:
            stop = stops[-1]
        else:
            space = text.rfind(" ", start + 400, start + LARGE)
            stop = space + 1 if space >= 0 else start + LARGE
        if end - stop < 150:
            break
        yield start, stop
        start = stop
    yield start, end


def _trim(text: str, start: int, end: int) -> Span | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return Span(start, end) if start < end else None


def place(text: str, analysis: Analysis, spans: Sequence[Span]) -> list[Piece]:
    """Say for each span which clauses it is in."""
    clauses = analysis.clauses
    by_id = {clause.id: clause for clause in clauses}
    starts = [clause.start for clause in clauses]
    first_child: dict[str, int] = {}
    for clause in clauses:
        if clause.parent:
            known = first_child.get(clause.parent, clause.start)
            first_child[clause.parent] = min(known, clause.start)
    out = []
    for span in spans:
        index = bisect_right(starts, span.start + 3) - 1
        here = clauses[index] if index >= 0 else None
        while here is not None and here.end <= span.start:
            here = by_id.get(here.parent or "")
        chain: list[Clause] = []
        while here is not None:
            chain.append(here)
            here = by_id.get(here.parent or "")
        path = [part for clause in chain for part in _named(text, clause, span, first_child)]
        out.append(
            Piece(
                span,
                " > ".join(reversed(path)),
                chain[0].id if chain else None,
                chain[-1].id if chain else None,
            )
        )
    return out


def _named(text: str, clause: Clause, span: Span, first_child: dict[str, int]) -> Iterator[str]:
    """Yield the words that introduce a list, then the title. The caller turns them round."""
    child = first_child.get(clause.id)
    title = clause.heading
    if child is not None and span.start >= child:
        start = title[1] if title else clause.label_end
        if words := " ".join(text[start:child].split()).strip(" .:-"):
            yield words[-220:]
    if title and not span.start <= title[0] < span.end:
        yield " ".join(text[title[0] : title[1]].split())[:220]


@dataclass(frozen=True, slots=True)
class Links:
    """Which piece leans on which. Pairs are (piece, what it leans on)."""

    definitions: tuple[tuple[int, int, str], ...]
    """The third item is the defined term."""
    references: tuple[tuple[int, int, str], ...]
    """The third item is the label, such as "5.1(b)"."""


def link(analysis: Analysis, spans: Sequence[Span]) -> Links:
    """Link pieces to the definitions they use and the clauses they point to."""
    starts = [span.start for span in spans]

    def covered(start: int, end: int) -> range:
        """Return the numbers of the pieces from the one at ``start`` up to ``end``."""
        first = max(0, bisect_right(starts, start) - 1)
        if first < len(spans) and spans[first].end <= start:
            first += 1
        return range(first, bisect_right(starts, max(start, end - 1)))

    definitions = {d.id: d for d in analysis.definitions}
    clauses = {c.id: c for c in analysis.clauses}
    used: dict[tuple[int, int], str] = {}
    for use in analysis.uses:
        definition = definitions[use.definition]
        for source in covered(use.start, use.end)[:1]:
            for target in covered(*definition.body):
                if source != target:
                    used.setdefault((source, target), definition.term)
    pointed: dict[tuple[int, int], str] = {}
    for reference in analysis.references:
        if reference.this:
            continue
        for source in covered(reference.start, reference.end)[:1]:
            for name in reference.targets:
                clause = clauses.get(name)
                if clause is None:
                    continue
                # A whole schedule is too much to call "what this leans on".
                for target in covered(clause.start, clause.end)[:8]:
                    if source != target:
                        pointed.setdefault((source, target), reference.label)
    return Links(
        tuple((a, b, term) for (a, b), term in used.items()),
        tuple((a, b, label) for (a, b), label in pointed.items()),
    )
