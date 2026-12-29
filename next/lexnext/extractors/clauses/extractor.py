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
from lexnext.structure.furniture import without_furniture

from .captions import form_lines, types_of
from .model import ClauseModel, Reading, Scored
from .needs import may_be, names_itself
from .segment import Clause, find_caption, plain, split_clauses, split_unnumbered
from .taxonomy import TYPES

UNKNOWN: Final = "unknown"
_SHORTEST: Final = 5
SHORTEST_IN_SENTENCE: Final = 8
_LONG: Final = 2400
# Chosen on development contracts. At each threshold about half the labels are right.
HEADING_BONUS: Final = 0.3
THRESHOLD: Final = -0.4
SENTENCE_THRESHOLD: Final = 0.3
_MOST: Final = 4
_SENTENCE_END: Final = re.compile(r"(?<=[.;:])\s+")
_OWN_NUMBER: Final = re.compile(r"[0-9]+\.[0-9A-Z]")
_SHORTEST_SENTENCE: Final = 60
_LONGEST_SENTENCE: Final = 1500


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


@dataclass(frozen=True, slots=True)
class Scores:
    """The scores of one clause and of each of its sentences."""

    whole: Scored
    sentences: Iterable[tuple[Span, Scored]] = ()
    """Empty for a clause of one sentence."""


@dataclass(frozen=True, slots=True)
class Limits:
    """How high a score must be. They belong to one model."""

    whole: float = THRESHOLD
    sentence: float = SENTENCE_THRESHOLD
    heading: float = HEADING_BONUS
    """Added when the heading names the type."""
    lone: tuple[tuple[float, float], ...] = ((0.7, 0.1), (0.5, -0.2))
    """The least score when one word gives this share of the reasons, highest share first.

    Below it such labels were right less than half the time. A heading that names the
    type makes up for it.
    """

    def asks(self, share: float) -> float:
        """Return the least score for a type whose reasons lean this much on one word."""
        return next((least for most, least in self.lone if share >= most), self.whole)


LIMITS: Final = Limits()
"""Those of the word model in the package."""


def judge(scores: dict[str, float], heading: str | None, limits: Limits = LIMITS) -> Judgement:
    """Decide on types from the scores of the text and the words of the heading."""
    named = (types_of(heading) if heading else None) or frozenset()
    total = {kind: score + limits.heading * (kind in named) for kind, score in scores.items()}
    ranked = sorted(total.items(), key=lambda item: (-item[1], item[0]))
    chosen = [item for item in ranked[:_MOST] if item[1] >= limits.whole]
    return Judgement(tuple(chosen), tuple(ranked[len(chosen) : len(chosen) + 3]), named)


def sentences_of(text: str, start: int, end: int) -> Iterator[Span]:
    """Yield the sentences and list items of a clause.

    Short ones are joined, and very long ones are cut between words.
    """
    low = start
    for stop in (*(gap.start() for gap in _SENTENCE_END.finditer(text, start, end)), end):
        while stop - low > _LONGEST_SENTENCE:
            cut = text.rfind(" ", low + _SHORTEST_SENTENCE, low + _LONGEST_SENTENCE)
            if cut == -1:
                cut = low + _LONGEST_SENTENCE
            yield from _span(text, low, cut)
            low = cut
        if stop - low >= _SHORTEST_SENTENCE or stop == end:
            yield from _span(text, low, stop)
            low = stop


def _span(text: str, start: int, end: int) -> Iterator[Span]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        yield Span(start, end)


def _read_block(document: Document, block: Block, text: str) -> Clause:
    """Return a clause block with its number and heading. ``text`` is the plain text."""
    start = block.start
    label = block.label.text if block.label else None
    if label and text.startswith(label, start):
        after = text[start + len(label) : start + len(label) + 2]
        # In "A party shall", "A" is a word even when the clause is lettered A.
        if not (label.isalpha() and after[:1] == " " and after[1:].islower()):
            start += len(label)
    while start < block.end and (text[start].isspace() or text[start] in ".):"):
        start += 1
    for child in document.children(block.id):
        if child.kind == "heading" and child.start <= start < child.end:
            heading = " ".join(text[child.start : child.end].split())
            return Clause(block.start, block.end, child.end, label, heading or None)
    heading_found, body = find_caption(text, start, block.end)
    return Clause(block.start, block.end, body, label, heading_found)


def _from_blocks(document: Document, text: str) -> Iterator[Clause]:
    """Yield the clauses a reader found, at the level that has its own subject.

    A clause is split into its sub-clauses and the words between them when it is
    long, or when a sub-clause has a heading or a number such as 6.2. Otherwise,
    as with items (a) and (b), they stay with their parent. Text
    outside every clause is split like plain text.
    """
    below: dict[str | None, list[Block]] = {}
    ids = {block.id for block in document.blocks_of("clause")}
    for block in document.blocks_of("clause"):
        parent = block.parent
        while parent is not None and parent not in ids:
            parent = document.block(parent).parent
        below.setdefault(parent, []).append(block)
    for blocks in below.values():
        blocks.sort(key=lambda b: (b.start, -b.end))

    def between(start: int, end: int, owner: Clause | None) -> Iterator[Clause]:
        for piece in split_unnumbered(text, start, end):
            if owner is None:
                yield piece
            else:
                heading = piece.caption or owner.caption
                yield replace(piece, label=owner.label, caption=heading)

    def walk(blocks: list[Block], start: int, end: int, owner: Clause | None) -> Iterator[Clause]:
        position = start
        for block in blocks:
            if block.start > position:
                yield from between(position, block.start, owner)
            clause = _read_block(document, block, text)
            if owner is not None and clause.caption is None:
                clause = replace(clause, caption=owner.caption)
            inner = below.get(block.id, [])
            headed = any(_read_block(document, b, text).caption is not None for b in inner)
            numbered = any(b.label and _OWN_NUMBER.match(b.label.text) for b in inner)
            if inner and (block.end - block.start > _LONG or headed or numbered):
                yield from walk(inner, clause.body, block.end, clause)
            else:
                yield clause
            position = max(position, block.end)
        if end > position:
            yield from between(position, end, owner)

    yield from walk(below.get(None, []), 0, len(text), None)


def clauses_of(document: Document) -> Iterator[Clause]:
    """Yield the clauses of a document, from its structure or else from its text."""
    text = without_furniture(plain(document.text))
    found = _from_blocks(document, text) if document.blocks_of("clause") else split_clauses(text)
    for clause in found:
        for span in _span(text, clause.start, clause.end):
            body = min(max(clause.body, span.start), span.end)
            while body < span.end and text[body].isspace():
                body += 1
            yield replace(clause, start=span.start, end=span.end, body=body)


class ClauseExtractor:
    """Labels each clause with its types.

    A clause can have several types. When none is likely enough it is labelled
    ``clause.unknown``, with the nearest types as alternatives.
    """

    spec = ExtractorSpec(
        id="clauses.linear",
        version="1.4.0",
        kinds=frozenset({f"clause.{kind}" for kind in (*TYPES, UNKNOWN)}),
        locales=frozenset({"en"}),
        nested=True,
    )

    limits: Limits = LIMITS

    def __init__(self, model: LazyResource[ClauseModel] | None = None) -> None:
        self._model = model or LazyResource(ClauseModel.bundled)

    def load(self) -> None:
        """Load the model now instead of on first use."""
        self._model.get()

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:
        """Return one candidate for each type of each clause."""
        clauses = list(clauses_of(context.document))
        text = without_furniture(view.text)
        for clause, found in zip(clauses, self._read(text, clauses), strict=True):
            yield from self._label(text, clause, found)

    def _read(self, text: str, clauses: list[Clause]) -> Iterator[Scores]:
        """Score each clause and its sentences."""
        model = self._model.get()
        for clause in clauses:
            reading = Reading(model, text, clause.body, clause.end)
            yield Scores(reading.score(), self._read_sentences(reading, clause))

    def _read_sentences(self, reading: Reading, clause: Clause) -> Iterator[tuple[Span, Scored]]:
        """Score each sentence, only when asked."""
        sentences = list(sentences_of(reading.text, clause.body, clause.end))
        if len(sentences) > 1:
            for sentence in sentences:
                part = reading.between(sentence.start, sentence.end)
                if len(part.words) >= SHORTEST_IN_SENTENCE:
                    yield sentence, Scored(reading.model.weigh(part), part)

    def _label(self, text: str, clause: Clause, found: Scores) -> Iterator[Candidate]:
        model, scored = self._model.get(), found.whole
        short = len(scored.part.words) < _SHORTEST
        lines = form_lines(text, clause.start, clause.end)
        if short and clause.label is None and not lines and not types_of(clause.caption or ""):
            return  # a page number, a stray word or a line of a form
        scores = dict(zip(model.types, scored.scores, strict=True))
        result = self._sift(text, clause, scored, judge(scores, clause.caption, self.limits))

        def value(kind: str) -> ClauseValue:
            title = TYPES[kind][0] if kind in TYPES else "Unknown"
            return ClauseValue(kind, title, clause.label, clause.caption)

        if short and result.from_heading:
            # Too few words to judge, so the heading decides.
            for kind in sorted(result.from_heading):
                yield Candidate(
                    kind=f"clause.{kind}",
                    start=clause.start,
                    end=clause.end,
                    value=value(kind),
                    rule_id="heading",
                )
            return
        if short and lines:
            for kind, line in lines.items():
                yield self._from_line(clause, value(kind), line)
            return
        if short:
            result = Judgement(
                (), tuple(sorted(scores.items(), key=lambda s: -s[1])[:3]), result.from_heading
            )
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
        inside = {} if short else self._inside(found, {kind for kind, _ in result.chosen}, text)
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
        chosen = {kind for kind, _ in result.chosen}
        others = {k: line for k, line in lines.items() if k not in chosen and k not in inside}
        for kind, line in others.items():
            yield self._from_line(clause, value(kind), line)
        if not result.chosen and not inside and not others:
            yield Candidate(
                kind=f"clause.{UNKNOWN}",
                start=clause.start,
                end=clause.end,
                value=value(UNKNOWN),
                alternatives=nearest,
                raw_score=max(-result.runners_up[0][1], -self.limits.whole),
                rule_id="text",
            )

    def _sift(self, text: str, clause: Clause, scored: Scored, result: Judgement) -> Judgement:
        """Drop the types that rest on one word, or that lack a word they cannot do without."""
        if not self.limits.lone:
            return result
        model = self._model.get()
        most = max(least for _, least in self.limits.lone)
        kept: list[tuple[str, float]] = []
        dropped: list[tuple[str, float]] = []
        for kind, score in result.chosen:
            fits = may_be(kind, text, clause.body, clause.end, clause.caption)
            if (
                fits
                and kind not in result.from_heading
                and score < most
                and not names_itself(kind, text, clause.start, clause.end)
            ):
                share = model.leaning(scored, model.types.index(kind))
                fits = score >= self.limits.asks(share)
            (kept if fits else dropped).append((kind, score))
        if not dropped:
            return result
        others = sorted((*dropped, *result.runners_up), key=lambda item: (-item[1], item[0]))
        return Judgement(tuple(kept), tuple(others[:3]), result.from_heading)

    @staticmethod
    def _from_line(clause: Clause, value: ClauseValue, line: tuple[int, int]) -> Candidate:
        return Candidate(
            kind=f"clause.{value.name}",
            start=clause.start,
            end=clause.end,
            value=value,
            rule_id="line",
            evidence=(Span(*line),),
        )

    def _inside(self, scores: Scores, known: set[str], text: str) -> dict[str, tuple[float, Span]]:
        """Find types that one sentence of the clause is about, with that sentence."""
        types = self._model.get().types
        found: dict[str, tuple[float, Span]] = {}
        for sentence, scored in scores.sentences:
            for kind, score in zip(types, scored.scores, strict=True):
                if (
                    score >= self.limits.sentence
                    and kind not in known
                    and (
                        not self.limits.lone
                        or may_be(kind, text, sentence.start, sentence.end, None)
                    )
                    and (kind not in found or score > found[kind][0])
                ):
                    found[kind] = (score, sentence)
        return dict(sorted(found.items()))
