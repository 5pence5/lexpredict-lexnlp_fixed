# SPDX-License-Identifier: MIT
"""Read the local scope of 'failure to meet these requirements'."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Final

from . import previous
from .facts import Clause, Facts, Range
from .intervals import Smallest, Within

CAUSE: Final = re.compile(
    r"\s*(?P<event>(?:(?:continual|continued|repeated|persistent)\s+)?failure\s+to\s+"
    r"(?:meet|satisfy|comply\s+with|observe)\s+these\s+(?:requirements|standards))\b",
    re.I,
)
_RESULT: Final = re.compile(
    r"\s+(?:may|will|shall|can|could)\s+"
    r"(?:result\s+in|lead\s+to|give\s+rise\s+to|be\s+grounds\s+for)\s+",
    re.I,
)
_DENIED_BENEFIT: Final = r"not\s+to\s+(?:provide|grant|allow)\s+(?:reimbursement|payment|benefits)"
_ADVERSE: Final = re.compile(
    r"\b(?:suspension|termination|revocation|removal|exclusion|loss|penalt(?:y|ies)|damages"
    rf"|sanctions?|forfeiture|disqualification|withholding|denial|{_DENIED_BENEFIT})\b",
    re.I,
)
_QUALIFIED: Final = re.compile(
    r"\b(?:unless|except|subject\s+to|if|without|no|never|other\s+than|provided\s+that"
    rf"|(?!{_DENIED_BENEFIT}\b)not|waiver|avoidance|relief|release|reduction|reversal)\b",
    re.I,
)
_MEET: Final = re.compile(
    r"\W*(?:(?:[\w-]+\s+){0,5}(?:must|shall|will)\s+)?"
    r"(?:meet|comply\s+with|satisfy|observe|follow|be\s+in\s+accordance\s+with)"
    r"\s+(?:(?!to\b|about\b|for\b|on\b|discuss\b|report\b)[\w-]+\s+){0,12}"
    r"(?:standards|requirements)\b",
    re.I,
)
_BELOW: Final = re.compile(
    r"\bin\s+addition\s+to\s+(?:the\s+)?(?:time\s+)?standards\s+"
    r"(?:set\s+(?:out|forth)|listed|specified)\s+below\b",
    re.I,
)
_INTRO: Final = re.compile(
    r"\.?\s*(?P<lead>(?:the\s+)?(?:applicable\s+)?time\s+standards\s+(?:are|include)\s*:)",
    re.I,
)
_NUMBER: Final = re.compile(r"\(?(\d{1,4})[.)]\s+")


def in_item(text: str, clause: Clause, action: Range) -> bool:
    """Only the numbered sentence belongs to the list, not prose appended to its last item."""
    number = _NUMBER.match(text, *clause.range)
    return bool(number and text.find(".", number.end(), action[0]) < 0)


@dataclass(frozen=True, slots=True)
class Claim:
    """The event and immediate duties it points to."""

    trigger: Range
    before: Range
    duties: tuple[str, ...]

    def timetable(self, text: str, end: int, children: Sequence[Clause]) -> Range | None:
        """Follow a forward reference only into an explicitly titled, consecutive list."""
        if len(children) < 2 or not _BELOW.search(text, *self.before):
            return None
        intro = _INTRO.match(text, end)
        if not intro:
            return None
        after = intro.end()
        for i, clause in enumerate(children, 1):
            number = _NUMBER.match(text, *clause.range)
            if (
                not number
                or int(number[1]) != i
                or clause.start < after
                or text[after : clause.start].strip()
            ):
                return None
            after = clause.end
        return intro.span("lead")


class Index:
    """Index only the promises to meet standards, on first use."""

    def __init__(self, facts: Facts, bound: Mapping[str, Iterable[str]]) -> None:
        self.facts = facts
        self.bound = bound

    @cached_property
    def _sources(self) -> Within[str]:
        return Within(
            (*where, n.id)
            for n in self.facts.norms
            if n.kind == "obligation"
            and not n.exceptions
            and _MEET.match(self.facts.text, *(where := n.action or n.range))
        )

    @cached_property
    def _homes(self) -> Smallest[str]:
        return Smallest([(c.start, c.end, c.id) for c in reversed(self.facts.clauses)])

    @cached_property
    def _qualified(self) -> set[Range]:
        """Keep a separately tagged condition or denial even in the text-only pass."""
        out = set()
        for n in self.facts.norms:
            if not (cue := CAUSE.match(self.facts.text, *n.range)):
                continue
            trigger = cue.span("event")
            if (
                n.kind not in {"right", "permission", "obligation"}
                or n.exceptions
                or any(c != trigger for c in n.conditions)
            ):
                out.add(trigger)
        return out

    def read(self, cause: re.Match[str], end: int) -> Claim | None:
        """Require a positive consequence and a single preceding set of requirements."""
        text = self.facts.text
        result = _RESULT.match(text, cause.end(), end)
        if not result or not _ADVERSE.search(text, result.end(), end):
            return None
        if _QUALIFIED.search(text, result.end(), end):
            return None
        trigger = cause.span("event")
        a, b = previous.sentence(text, trigger[0])
        if a >= b or trigger in self._qualified:
            return None
        home = self._homes.around(*trigger)
        if self.facts.clauses and (not home or self._homes.around(a, b) != home):
            return None
        duties = tuple(
            key for start, stop, key in self._sources.overlapping(a, b) if a <= start and stop <= b
        )
        if not duties or len({p for key in duties for p in self.bound.get(key, ())}) > 1:
            return None
        return Claim(trigger, (a, b), duties)
