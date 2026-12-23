"""Labels every clause of a contract by type, or says that it does not know."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Final

from lexnext import (
    Block,
    Candidate,
    Context,
    Document,
    ExtractorSpec,
    LazyResource,
    Span,
    TextView,
)

from .captions import types_of
from .model import ClauseModel
from .segment import Clause, find_caption, split_clauses
from .taxonomy import TYPES

UNKNOWN: Final = "unknown"
_SHORTEST: Final = 5
_SHORTEST_IN_SENTENCE: Final = 8
_LONG: Final = 2400
# Chosen on development contracts. At each threshold about half the labels are right.
HEADING_BONUS: Final = 0.3
THRESHOLD: Final = -0.5
SENTENCE_THRESHOLD: Final = -0.1
_MOST: Final = 4
_SENTENCE_END: Final = re.compile(r"(?<=[.;:])\s+")
_SHORTEST_SENTENCE: Final = 60


@dataclass(frozen=True, slots=True)
class ClauseValue:
    """What a clause is about."""

    name: str
    """The type, such as ``governing_law``, or ``unknown``."""
    title: str
    """The type for people, such as ``Governing law``."""
    number: str | None = None
    """The number of the clause as printed, such as ``12.3``."""
    heading: str | None = None
    """The heading of the clause as printed."""


@dataclass(frozen=True, slots=True)
class Judgement:
    """The outcome for one clause: its types with scores, best first."""

    chosen: tuple[tuple[str, float], ...]
    """Empty when nothing fits well enough."""
    runners_up: tuple[tuple[str, float], ...]
    from_heading: frozenset[str]


def judge(scores: dict[str, float], heading: str | None) -> Judgement:
    """Decide on types from the scores of the text and the words of the heading."""
    named = (types_of(heading) if heading else None) or frozenset()
    total = {kind: score + HEADING_BONUS * (kind in named) for kind, score in scores.items()}
    ranked = sorted(total.items(), key=lambda item: (-item[1], item[0]))
    chosen = [item for item in ranked[:_MOST] if item[1] >= THRESHOLD]
    return Judgement(tuple(chosen), tuple(ranked[len(chosen) : len(chosen) + 3]), named)


def _sentences(text: str, start: int, end: int) -> Iterator[Span]:
    """Yield the sentences and list items of a clause, joined where they are short."""
    low = start
    for gap in _SENTENCE_END.finditer(text, start, end):
        if gap.start() - low >= _SHORTEST_SENTENCE:
            yield Span(low, gap.start())
            low = gap.end()
    if low < end:
        yield Span(low, end)


def _read_block(document: Document, block: Block) -> Clause:
    text, start = document.text, block.start
    label = block.label.text if block.label else None
    if label and text.startswith(label, start):
        start += len(label)
    while start < block.end and (text[start].isspace() or text[start] in ".):"):
        start += 1
    for child in document.children(block.id):
        if child.kind == "heading":
            heading = " ".join(text[child.start : child.end].split())
            return Clause(block.start, block.end, max(start, child.end), label, heading or None)
    heading_found, body = find_caption(text, start, block.end)
    return Clause(block.start, block.end, body, label, heading_found)


def _from_blocks(document: Document) -> Iterator[Clause]:
    """Yield the clauses a reader found, at the level that has its own subject.

    A long clause, or one with a sub-clause that has a heading, is split into
    its sub-clauses. Otherwise sub-clauses stay with their parent.
    """
    known = {block.id for block in document.blocks_of("clause")}
    waiting = [b for b in document.blocks_of("clause") if b.parent not in known]
    waiting.reverse()
    while waiting:
        block = waiting.pop()
        below = [b for b in document.children(block.id) if b.id in known]
        if below and (
            block.end - block.start > _LONG
            or any(_read_block(document, b).caption is not None for b in below)
        ):
            waiting.extend(reversed(below))
            # Words before the first sub-clause can be a clause of their own.
            opening = replace(_read_block(document, block), end=below[0].start)
            if opening.body < opening.end:
                yield opening
        else:
            yield _read_block(document, block)


def clauses_of(document: Document) -> Iterator[Clause]:
    """Yield the clauses of a document, from its structure or else from its text."""
    found = _from_blocks(document) if document.blocks_of("clause") else split_clauses(document.text)
    for clause in found:
        start, end = clause.start, clause.end
        while start < end and document.text[start].isspace():
            start += 1
        while end > start and document.text[end - 1].isspace():
            end -= 1
        body = min(clause.body, end)
        while body < end and document.text[body].isspace():
            body += 1
        if start < end:
            yield replace(clause, start=start, end=end, body=body)


class ClauseExtractor:
    """Labels each clause with its types.

    A clause can have several types. When none is likely enough it is labelled
    ``clause.unknown``, with the nearest types as alternatives.
    """

    spec = ExtractorSpec(
        id="clauses.linear",
        version="1.0.0",
        kinds=frozenset({f"clause.{kind}" for kind in (*TYPES, UNKNOWN)}),
        locales=frozenset({"en"}),
        nested=True,
    )

    def __init__(self, model: LazyResource[ClauseModel] | None = None) -> None:
        self._model = model or LazyResource(ClauseModel.bundled)

    def load(self) -> None:
        """Load the model now instead of on first use."""
        self._model.get()

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:
        """Return one candidate for each type of each clause."""
        for clause in clauses_of(context.document):
            yield from self._label(view, clause)

    def _label(self, view: TextView, clause: Clause) -> Iterator[Candidate]:
        model = self._model.get()
        scored = model.score(view.text, clause.body, clause.end)
        if len(scored.words) < _SHORTEST:
            return
        scores = dict(zip(model.types, scored.scores, strict=True))
        result = judge(scores, clause.caption)

        def value(kind: str) -> ClauseValue:
            title = TYPES[kind][0] if kind in TYPES else "Unknown"
            return ClauseValue(kind, title, clause.label, clause.caption)

        nearest = tuple(value(kind) for kind, _ in result.runners_up)
        for kind, score in result.chosen:
            reasons = model.reasons(scored, model.types.index(kind))
            yield Candidate(
                kind=f"clause.{kind}",
                start=clause.start,
                end=clause.end,
                value=value(kind),
                alternatives=nearest,
                raw_score=score,
                rule_id="text+heading" if kind in result.from_heading else "text",
                evidence=tuple(Span(start, end) for start, end in reasons),
            )
        inside = self._inside(view.text, clause, {kind for kind, _ in result.chosen})
        for kind, (score, sentence) in inside.items():
            yield Candidate(
                kind=f"clause.{kind}",
                start=clause.start,
                end=clause.end,
                value=value(kind),
                raw_score=score,
                rule_id="sentence",
                evidence=(sentence,),
            )
        if not result.chosen and not inside:
            yield Candidate(
                kind=f"clause.{UNKNOWN}",
                start=clause.start,
                end=clause.end,
                value=value(UNKNOWN),
                alternatives=nearest,
                raw_score=-result.runners_up[0][1],
                rule_id="text",
            )

    def _inside(self, text: str, clause: Clause, known: set[str]) -> dict[str, tuple[float, Span]]:
        """Find types that one sentence of the clause is about, with that sentence."""
        model = self._model.get()
        found: dict[str, tuple[float, Span]] = {}
        sentences = list(_sentences(text, clause.body, clause.end))
        if len(sentences) < 2:
            return found
        for sentence in sentences:
            scored = model.score(text, sentence.start, sentence.end)
            if len(scored.words) < _SHORTEST_IN_SENTENCE:
                continue
            for kind, score in zip(model.types, scored.scores, strict=True):
                if (
                    score >= SENTENCE_THRESHOLD
                    and kind not in known
                    and (kind not in found or score > found[kind][0])
                ):
                    found[kind] = (score, sentence)
        return dict(sorted(found.items()))
