"""Where to look again: the few passages most likely to hold an answer.

A small model often overlooks a clause in a long text and finds it when shown
that clause and little else. The passages are chosen by the words they share
with the question, and by facts that other extractors found, when the caller
gives them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from lexnext.ai.fields import FieldType
from lexnext.ai.reading import Passage, cost, relevance
from lexnext.core.model import Extraction, Span, kind_matches
from lexnext.core.views import TextView

type Fact = Extraction[object]

FOCUS_TOKENS: Final = 1500
"""The most text shown when looking again. Little enough to read closely."""
_FOCUS_SHARE: Final = 3
"""It is also at most one part in this many of the whole, or the closer look would not be one."""
_MOST_LISTED: Final = 12
_LONGEST_LISTED: Final = 120

_KINDS_FOR_TYPE: Final[dict[FieldType, tuple[str, ...]]] = {
    "date": ("date",),
    "duration": ("duration", "deadline"),
    "money": ("money", "payment"),
    "percent": ("percent",),
}
_KINDS_FOR_WORDS: Final = tuple(
    (re.compile(pattern, re.IGNORECASE), kinds)
    for pattern, kinds in (
        (r"\b(?:when|dates?|dated|signed|expires?|expiry|effect(?:ive)?)\b", ("date",)),
        (
            r"\b(?:how\s+long|how\s+much\s+notice|notice|periods?|terms?|days|months|years|"
            r"renew\w*|deadlines?|expires?|expiry)\b",
            ("duration", "deadline"),
        ),
        (
            r"\b(?:how\s+much(?!\s+(?:notice|time))|amounts?|fees?|prices?|costs?|pay\w*|"
            r"money|caps?|limits?|limited|salary|rent)\b",
            ("money", "payment"),
        ),
        (r"\b(?:percent\w*|rates?|interest|share)\b", ("percent",)),
        (r"\b(?:who|whom|whose|part(?:y|ies)\s+to)\b", ("party",)),
        (r"\b(?:restrict\w*|prohibit\w*|forbid\w*|not\s+allowed|compet\w+)\b", ("prohibition",)),
    )
)


def kinds_for(question: str, field_type: FieldType | None = None) -> tuple[str, ...]:
    """Return the kinds of fact that could answer a question or fill a field."""
    if field_type is not None and field_type in _KINDS_FOR_TYPE:
        return _KINDS_FOR_TYPE[field_type]
    kinds = [k for pattern, some in _KINDS_FOR_WORDS if pattern.search(question) for k in some]
    return tuple(dict.fromkeys(kinds))


@dataclass(frozen=True, slots=True)
class Lead:
    """A fact in the text as the model sees it."""

    kind: str
    span: Span


def leads(view: TextView, facts: Iterable[Fact]) -> tuple[Lead, ...]:
    """Place facts in the view. One whose place was changed by masking is dropped."""
    placed = []
    for fact in facts:
        if fact.end > len(view.document.text) or (
            view.document.text[fact.start : fact.end] != fact.text
        ):
            raise ValueError("these facts were found in another document")
        span = view.to_view(fact.span)
        if span is not None and len(span):
            placed.append(Lead(fact.kind, span))
    return tuple(placed)


def focus(
    text: str,
    passages: Sequence[Passage],
    query: str,
    useful: Sequence[Lead],
) -> tuple[Passage, ...]:
    """Choose the passages to look at again, in the order of the document."""
    sizes = [cost(text, passage) for passage in passages]
    budget = min(FOCUS_TOKENS, sum(sizes) // _FOCUS_SHARE)
    scores = relevance(text, passages, query)
    best = max(scores, default=0.0) or 1.0
    ranked = []
    for index, (passage, score) in enumerate(zip(passages, scores, strict=True)):
        # A fact of the right kind counts as half of the best match on words. More facts
        # of the same kind add nothing, or a table of dates would always win.
        kinds = {lead.kind.split(".")[0] for lead in useful if passage.span.overlaps(lead.span)}
        ranked.append((-(score / best + 0.5 * min(len(kinds), 2)), index))
    chosen: set[int] = set()
    used = 0
    for score, index in sorted(ranked):
        if score < 0 and (not chosen or used + sizes[index] <= budget):
            chosen.add(index)
            used += sizes[index]
    return tuple(passages[i] for i in sorted(chosen))


def useful_leads(found: Iterable[Lead], kinds: Sequence[str]) -> tuple[Lead, ...]:
    """Return the facts of these kinds."""
    return tuple(lead for lead in found if any(kind_matches(k, lead.kind) for k in kinds))


def listed(text: str, shown: Sequence[Passage], useful: Sequence[Lead]) -> tuple[str, ...]:
    """Describe the facts in the passages shown, for the instructions."""
    lines: dict[str, None] = {}
    for passage in shown:
        for lead in useful:
            if passage.span.contains(lead.span):
                words = " ".join(text[lead.span.start : lead.span.end].split())
                if len(words) <= _LONGEST_LISTED:
                    lines[f"[{passage.number}] {lead.kind.split('.')[0]}: {words}"] = None
    return tuple(lines)[:_MOST_LISTED]
