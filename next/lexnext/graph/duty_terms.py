# SPDX-License-Identifier: MIT
"""Read terms whose definitions identify duties by a clause reference."""

from __future__ import annotations

import re
from typing import Final

from .facts import Facts, Range, Term
from .intervals import Within

_CITES: Final = re.compile(
    r"\b(?:clause|section|paragraph|article|schedule|exhibit)s?\s+[\d(]", re.I
)
_DATE: Final = re.compile(r"\b(?:due\s+date|payment\s+(?:date|deadline))\s*$", re.I)
_BY: Final = re.compile(r"\b(?:by|on|before|after|later\s+than)\s+(?:the\s+)?$", re.I)
_PAYS: Final = re.compile(
    r"\b(?:date|day|time)\s+(?:on|by|before)\s+which\s+(?P<who>[^,.;:]{1,80}?)\s+"
    r"(?:must|shall|is\s+required\s+to)\s+(?:pay|remit)\b",
    re.I,
)
_EXCEPT: Final = re.compile(
    r"\b(?:except|other\s+than|excluding|unless|without|provided\s+that|subject\s+to|notice|interest)\b",
    re.I,
)
_LINK: Final = re.compile(
    r"\b(?:under|in\s+accordance\s+with|pursuant\s+to|set\s+(?:out|forth)\s+in"
    r"|specified\s+in|required\s+by)\s+$",
    re.I,
)
_BREAK: Final = re.compile(r"[.;,]|\b(?:shall|will|may|must)\b", re.I)


class Index:
    """Look up cross-referenced terms once for both the graph and its answers."""

    def __init__(self, facts: Facts) -> None:
        self.text = facts.text
        self.dates = Within(
            (start, end, term)
            for term in facts.terms
            if _DATE.search(term.term) and _CITES.search(facts.text, *term.range)
            for start, end in term.uses
        )

    def deadlines(self, place: Range) -> list[tuple[int, int, Term]]:
        """Find 'by the Due Date' when the date points to another clause."""
        return [
            (a, b, term)
            for a, b, term in self.dates.overlapping(*place)
            if place[0] <= a and b <= place[1] and _BY.search(self.text, max(place[0], a - 30), a)
        ]

    def due_by(self, trigger: Range, end: int) -> bool:
        """Limit a deadline to the failure, leaving the time for the remedy alone."""
        for start, _, _ in self.deadlines((trigger[0], min(end, trigger[1] + 40))):
            if start <= trigger[1] or not _BREAK.search(self.text, trigger[1], start):
                return True
        return False

    def payer(self, date: Term, reference: Range) -> Range | None:
        """Find the party owing a payment that the definition locates by reference."""
        match = _PAYS.search(self.text, *date.range)
        if not match or _EXCEPT.search(self.text, *date.range):
            return None
        citations = list(_CITES.finditer(self.text, *date.range))
        if len(citations) != 1:
            return None
        if reference[0] >= citations[0].end() or reference[1] <= citations[0].start():
            return None
        if not _LINK.search(self.text, match.end(), citations[0].start()):
            return None
        return match.span("who")
