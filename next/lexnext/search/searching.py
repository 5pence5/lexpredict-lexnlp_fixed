# SPDX-License-Identifier: MIT
"""Finds every clause that bears on a question, and those it leans on."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Final, Literal, Protocol, final

from lexnext.core.document import Annotation, Block, Document
from lexnext.core.model import Span
from lexnext.core.reading import continuous
from lexnext.extractors.terms import analyze

from .pieces import Links, Piece, cut, link, place
from .words import WordIndex, legal_words, terms

type Reason = Literal["words", "model", "definition", "reference", "nearby"]
type _Incoming = dict[tuple[int, Reason], list[tuple[int, str]]]

_LEGAL: Final = 0.3
_WIDE_CLAUSE: Final = 40
"""A top clause with more pieces than this says little about each of them."""


@dataclass(frozen=True, slots=True)
class _Weights:
    """How much of a good clause's score goes to its neighbours."""

    clause: float
    beside: float
    definition: float
    reference: float


_BY_WORDS: Final = _Weights(0.15, 0.15, 0.05, 0.05)
_BY_MODEL: Final = _Weights(0.5, 0.5, 0.5, 0.5)
_WORDS_BESIDE_MODEL: Final = 0.5
_SPREAD: Final = 1.5
"""A model's scores are divided by this, so that the best few all count as good."""


class Ranker(Protocol):
    """A model that reads a question with a passage. It must run on this machine."""

    def scores(self, question: str, passages: Sequence[str]) -> Sequence[float]:
        """Return one finite number for each passage, higher when it helps answer the question."""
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
class _Key:
    """Text identifies likely matches. The reader's structure must also agree."""

    text: str
    # Repeated questions can compare these immutable tuples by identity.
    # Hashing or printing every block on every question would scan the contract again.
    blocks: tuple[Block, ...] = field(default=(), hash=False)
    annotations: tuple[Annotation, ...] = field(default=(), hash=False)


@dataclass(frozen=True, slots=True)
class _Indexed:
    pieces: tuple[Piece, ...]
    breaks: frozenset[int]
    groups: tuple[tuple[int, ...], ...]
    incoming: _Incoming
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
        self._known: Final[OrderedDict[_Key, _Indexed]] = OrderedDict()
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
        An empty list says nothing about whether the contract is silent.
        """
        if (
            not question.strip()
            or (limit is not None and limit <= 0)
            or (characters is not None and characters <= 0)
        ):
            return []
        known = self._index(source)
        scores, reasons = self._score(known, question)
        hits: list[Hit] = []
        used = 0
        for index in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
            if scores[index] <= 0 or (limit is not None and len(hits) >= limit):
                break
            piece = known.pieces[index]
            if characters is not None and used + len(piece.span) > characters:
                continue
            used += len(piece.span)
            hits.append(Hit(piece.span, scores[index], piece.path, *reasons[index]))
        return hits

    def scores(self, text: str | Document, spans: Sequence[Span], query: str) -> list[float]:
        """Score any pieces of ``text``: 0 for nothing to do with it, higher is better.

        A span gets the score of the best clause that it holds or is part of. A
        clause only partly inside counts for the part that is.
        """
        if not query.strip() or not any(spans):
            return [0.0] * len(spans)
        known = self._index(text)
        scores, _ = self._score(known, query)
        first = 0
        order = sorted(range(len(spans)), key=lambda i: spans[i].start)
        found = [0.0] * len(spans)
        for number in order:
            span = spans[number]
            if not span:
                continue
            while first < len(known.pieces) and known.pieces[first].span.end <= span.start:
                first += 1
            best = 0.0
            for index in range(first, len(known.pieces)):
                piece = known.pieces[index].span
                if piece.start >= span.end:
                    break
                if scores[index] <= best:
                    continue
                shared = min(piece.end, span.end) - max(piece.start, span.start)
                smaller = min(len(piece), len(span))
                best = max(best, scores[index] * (shared / smaller))
            found[number] = best
        return found

    def _index(self, source: str | Document) -> _Indexed:
        # Blocks affect the outline, emphasis can turn a phrase into a definition.
        key = (
            _Key(source)
            if isinstance(source, str)
            else _Key(source.text, source.blocks, source.annotations)
        )
        with self._lock:
            if key in self._known:
                self._known.move_to_end(key)
                return self._known[key]
        made = _index(source)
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
        scores, reasons = _spread(known, base, _BY_WORDS)
        if self._ranker is None or not base:
            return scores, reasons
        chosen = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[: self._most]
        read = self._ranker.scores(question, [known.passages[i] for i in chosen])
        if len(read) != len(chosen):
            raise ValueError("the ranker must return one score for each passage")
        if not all(math.isfinite(value) for value in read):
            raise ValueError("the ranker must return finite scores")
        best = max(read)
        steps = [-_FAR] * len(base)
        good = [0.0] * len(base)
        for index, value in zip(chosen, read, strict=True):
            steps[index] = max(-_FAR, (float(value) - float(best)) / _SPREAD)
            good[index] = _squash(steps[index] + 2)
        lifted, reasons = _spread(known, good, _BY_MODEL, "model")
        final = [0.0] * len(base)
        for i, step in enumerate(steps):
            # A score floor is no evidence. Unread pieces need a word match or
            # a link from a passage the model did read.
            if good[i] == 0 and reasons[i][0] == "model":
                if base[i] == 0:
                    continue
                reasons[i] = ("words", "")
            final[i] = _squash(step + _WORDS_BESIDE_MODEL * base[i] + lifted[i] - good[i])
        return final, reasons


_FAR: Final = 30.0


def _squash(value: float) -> float:
    return 1 / (1 + math.exp(-value))


def _index(source: str | Document) -> _Indexed:
    # Titles, clause numbers and links are local to a continuous run of pages.
    # Score the resulting passages together so that the budget and ranks still
    # belong to the whole contract.
    sections: Iterable[tuple[int, str | Document]] = (
        ((0, source),) if isinstance(source, str) else continuous(source)
    )
    pieces: list[Piece] = []
    groups: list[tuple[int, ...]] = []
    incoming: _Incoming = {}
    breaks = {0}
    for start, section in sections:
        analysis = analyze(section, faults=False)
        spans = cut(analysis.text, analysis)
        first = len(pieces)
        by_clause: dict[str, list[int]] = {}
        for piece in place(analysis.text, analysis, spans):
            if piece.top is not None:
                by_clause.setdefault(piece.top, []).append(len(pieces))
            if start:
                span = Span(start + piece.span.start, start + piece.span.end)
                pieces.append(replace(piece, span=span))
            else:
                pieces.append(piece)
        breaks.add(len(pieces))
        groups.extend(tuple(group) for group in by_clause.values() if len(group) < _WIDE_CLAUSE)
        incoming.update(_incoming(link(analysis, spans), first))
    text = source if isinstance(source, str) else source.text
    passages = tuple(
        (f"{p.path}\n" if p.path else "") + " ".join(text[p.span.start : p.span.end].split())
        for p in pieces
    )
    return _Indexed(
        tuple(pieces), frozenset(breaks), tuple(groups), incoming, passages, WordIndex(passages)
    )


def _incoming(links: Links, first: int) -> _Incoming:
    """Group the clauses that can lift a hit. Keep the first link in case of a tie."""
    incoming: _Incoming = {}
    for source, target, term in links.definitions:
        incoming.setdefault((first + target, "definition"), []).append((first + source, term))
    for source, target, label in links.references:
        incoming.setdefault((first + target, "reference"), []).append((first + source, label))
        incoming.setdefault((first + source, "reference"), []).append((first + target, label))
    return incoming


def _scaled(values: Sequence[float]) -> list[float]:
    top = max(values, default=0.0) or 1.0
    return [value / top for value in values]


def _spread(
    known: _Indexed, base: Sequence[float], weights: _Weights, own: Reason = "words"
) -> tuple[list[float], list[tuple[Reason, str]]]:
    """Let good clauses lift what stands beside them and what they lean on."""
    count = len(base)
    scores = list(base)
    best = list(base)
    reasons: list[tuple[Reason, str]] = [(own, "")] * count

    def lift(index: int, by: float, reason: Reason, detail: str = "") -> None:
        scores[index] += by
        if by > best[index]:
            best[index] = by
            reasons[index] = (reason, detail)

    for members in known.groups:
        top = max(map(base.__getitem__, members))
        if top:
            for index in members:
                lift(index, weights.clause * top, "nearby")
    for index in range(count):
        beside = max(
            base[index - 1] if index not in known.breaks else 0.0,
            base[index + 1] if index + 1 not in known.breaks else 0.0,
        )
        if beside:
            lift(index, weights.beside * beside, "nearby")

    for (index, reason), links in known.incoming.items():
        value, detail = 0.0, ""
        for source, name in links:
            if base[source] > value:
                value, detail = base[source], name
        if value:
            weight = weights.definition if reason == "definition" else weights.reference
            lift(index, weight * value, reason, detail)
    return scores, reasons
