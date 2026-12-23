# SPDX-License-Identifier: MIT
"""Finds every clause that bears on a question, and those it leans on."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Final, Literal, Protocol, final

from lexnext.core.document import Document
from lexnext.core.model import Span
from lexnext.extractors.terms import Analysis, analyze

from .pieces import Links, Piece, cut, link, place
from .words import WordIndex, legal_words, terms

type Reason = Literal["words", "model", "definition", "reference", "nearby"]

_LEGAL: Final = 0.3
_SAME_CLAUSE: Final = 0.15
_NEXT_TO: Final = 0.15
_LEANS_ON: Final = 0.05
_WIDE_CLAUSE: Final = 40
"""A top clause with more pieces than this says little about each of them."""


class Ranker(Protocol):
    """A model that reads a question with a passage. It must run on this machine."""

    def scores(self, question: str, passages: Sequence[str]) -> Sequence[float]:
        """Return one number for each passage, higher when it is needed for the answer."""
        ...


@dataclass(frozen=True, slots=True)
class Hit:
    """A clause worth reading for the question."""

    span: Span
    score: float
    """Only for comparing hits of one question. It is not a probability."""
    path: str
    """The titles above it, such as "Fees > Late payment"."""
    reason: Reason
    """Why it is here: its own words, the model, or a link from a better hit."""
    detail: str = ""
    """The defined term or the clause number, when a link brought it in."""


@dataclass(frozen=True, slots=True)
class _Indexed:
    pieces: tuple[Piece, ...]
    links: Links
    passages: tuple[str, ...]
    words: WordIndex


@final
class ClauseSearch:
    """Searches one contract at a time. Threads may share it.

    Without a ranker it uses words, clause structure and links, and needs nothing
    installed. Work on a contract is kept for the next question about it.
    Nothing is sent anywhere, and only the text given is read.
    """

    def __init__(self, ranker: Ranker | None = None, *, keep: int = 4, most: int = 600) -> None:
        """``keep`` is how many contracts to remember; ``most``, how many pieces the ranker reads.

        In a longer contract the ranker reads the best ones by words.
        """
        if keep < 1 or most < 1:
            raise ValueError("keep and most must be at least 1")
        self._ranker: Final = ranker
        self._keep: Final = keep
        self._most: Final = most
        self._known: Final[OrderedDict[str, _Indexed]] = OrderedDict()
        self._lock: Final = Lock()

    def __repr__(self) -> str:
        return f"ClauseSearch(ranker={self._ranker!r})"

    def search(
        self,
        source: str | Document,
        question: str,
        *,
        limit: int | None = 10,
        characters: int | None = None,
    ) -> list[Hit]:
        """Return the clauses to read, best first.

        ``limit`` is the most hits, ``characters`` the most text in all of them. A
        clause that does not fit is passed over, and shorter ones may follow it.
        An empty list means that no word was shared, not that the contract is silent.
        """
        known = self._index(source)
        scores, reasons = self._score(known, question)
        hits: list[Hit] = []
        used = 0
        for index in sorted(range(len(scores)), key=lambda i: (-scores[i], i)):
            if scores[index] <= 0 or (limit is not None and len(hits) >= limit):
                break
            piece = known.pieces[index]
            if characters is not None and used + len(piece.span) > characters:
                continue
            used += len(piece.span)
            hits.append(Hit(piece.span, scores[index], piece.path, *reasons[index]))
        return hits

    def scores(self, text: str, spans: Sequence[Span], query: str) -> list[float]:
        """Score any pieces of ``text``: 0 for nothing to do with it, higher is better.

        A span gets the score of the best clause that it holds or is part of. A
        clause only partly inside counts for the part that is.
        """
        known = self._index(text)
        scores, _ = self._score(known, query)
        first = 0
        order = sorted(range(len(spans)), key=lambda i: spans[i].start)
        found: dict[int, float] = {}
        for number in order:
            span = spans[number]
            while first < len(known.pieces) and known.pieces[first].span.end <= span.start:
                first += 1
            best = 0.0
            for index in range(first, len(known.pieces)):
                piece = known.pieces[index].span
                if piece.start >= span.end:
                    break
                shared = min(piece.end, span.end) - max(piece.start, span.start)
                smaller = min(len(piece), len(span)) or 1
                best = max(best, scores[index] * min(1.0, shared / smaller))
            found[number] = best
        return [found[number] for number in range(len(spans))]

    def _index(self, source: str | Document) -> _Indexed:
        text = source if isinstance(source, str) else source.text
        # The blocks of a reader change the clauses, so the text alone is not the key.
        blocks = "" if isinstance(source, str) else repr(source.blocks)
        key = f"{len(text)}:{text}{blocks}"
        with self._lock:
            if key in self._known:
                self._known.move_to_end(key)
                return self._known[key]
        made = _index(text, analyze(source))
        with self._lock:
            self._known[key] = made
            while len(self._known) > self._keep:
                self._known.popitem(last=False)
        return made

    def _score(
        self, known: _Indexed, question: str
    ) -> tuple[list[float], list[tuple[Reason, str]]]:
        own = known.words.scores(terms(question))
        legal = known.words.scores(legal_words(question))
        base = _scaled([a + _LEGAL * b for a, b in zip(own, legal, strict=True)])
        scores, reasons = _spread(known, base)
        if self._ranker is None or not base:
            return scores, reasons
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[: self._most]
        read = self._ranker.scores(question, [known.passages[i] for i in ranked])
        if len(read) != len(ranked):
            raise ValueError("the ranker must return one score for each passage")
        low, high = min(read), max(read)
        width = (high - low) or 1.0
        final = [0.0] * len(scores)
        for index, value in zip(ranked, read, strict=True):
            final[index] = max(1e-9, (value - low) / width)
            reasons[index] = ("model", "")
        return final, reasons


def _index(text: str, analysis: Analysis) -> _Indexed:
    spans = cut(text, analysis)
    pieces = tuple(place(text, analysis, spans))
    passages = tuple(
        (f"{p.path}\n" if p.path else "") + " ".join(text[p.span.start : p.span.end].split())
        for p in pieces
    )
    return _Indexed(pieces, link(analysis, spans), passages, WordIndex(passages))


def _scaled(values: Sequence[float]) -> list[float]:
    top = max(values, default=0.0) or 1.0
    return [value / top for value in values]


def _spread(known: _Indexed, base: Sequence[float]) -> tuple[list[float], list[tuple[Reason, str]]]:
    """Let good clauses lift what stands beside them and what they lean on."""
    count = len(base)
    scores = list(base)
    best: list[tuple[float, Reason, str]] = [(value, "words", "") for value in base]

    def lift(index: int, by: float, reason: Reason, detail: str = "") -> None:
        scores[index] += by
        if by > best[index][0]:
            best[index] = (by, reason, detail)

    groups: dict[str, list[int]] = {}
    for index, piece in enumerate(known.pieces):
        if piece.top is not None:
            groups.setdefault(piece.top, []).append(index)
    for members in groups.values():
        if len(members) < _WIDE_CLAUSE:
            top = max(base[i] for i in members)
            for index in members:
                lift(index, _SAME_CLAUSE * top, "nearby")
    for index in range(count):
        beside = max(base[index - 1] if index else 0.0, base[index + 1] if index + 1 < count else 0)
        lift(index, _NEXT_TO * beside, "nearby")

    brought: dict[tuple[int, Reason], tuple[float, str]] = {}
    for source, target, term in known.links.definitions:
        _keep_best(brought, (target, "definition"), base[source], term)
    for source, target, label in known.links.references:
        _keep_best(brought, (target, "reference"), base[source], label)
        _keep_best(brought, (source, "reference"), base[target], label)
    for (index, reason), (value, detail) in brought.items():
        lift(index, _LEANS_ON * value, reason, detail)
    return scores, [(reason, detail) for _, reason, detail in best]


def _keep_best(
    into: dict[tuple[int, Reason], tuple[float, str]],
    key: tuple[int, Reason],
    value: float,
    detail: str,
) -> None:
    if value > into.get(key, (0.0, ""))[0]:
        into[key] = (value, detail)
