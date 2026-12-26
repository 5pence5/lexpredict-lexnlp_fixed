# SPDX-License-Identifier: MIT
"""Read terms whose definitions identify duties by a clause reference."""

from __future__ import annotations

import re
from typing import Final

from .facts import Facts, Range, Term
from .intervals import Within
from .words import NO_FAILURE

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
_NOUN: Final = r"(?:obligations|duties|undertakings|covenants|requirements|restrictions)"
_GROUP: Final = re.compile(rf"\b{_NOUN}\s*$", re.I)
_FAILURE: Final = re.compile(
    r"\b(?:(?:any|an?|the)\s+)?(?:(?:material|serious)\s+)?"
    r"(?:breach(?:es|ed)?|violat(?:es?|ed|ion)|breaks?"
    r"|(?:fail(?:s|ure|ed)?\s+to|does\s+not)\s+(?:perform|comply\s+with|meet|fulfill?))"
    r"\s+(?:(?:any|all|each|one|of|the|its|a|an)\s+){0,5}$",
    re.I,
)
_IF: Final = re.compile(r"\b(?:if|where|when|should)\s+[^,.;]{1,75}$", re.I)
_NARROW: Final = re.compile(
    r"\s+(?:as\s+to|relating\s+to|regarding|concerning|in\s+respect\s+of|"
    r"to\s+the\s+extent|insofar\s+as|(?:under|in)\s+(?:clause|section|paragraph|article)s?)\b",
    re.I,
)
_ITEM: Final = r"\d{1,8}(?:\.\d{1,8})*(?:\([a-z0-9]+\))*"
_SECTION: Final = r"(?:clauses?|sections?|paragraphs?|articles?)"
_MEMBERS: Final = re.compile(
    r"(?:^|\b(?:means?|comprises?|defined\s+as"
    r"|(?P<inline>compl(?:y|ies)\s+with|observes?|performs?))\s+)"
    r"(?:(?:the|all|of|each|its|their|our|your)\s+){0,4}"
    rf"{_NOUN}(?:\s+and\s+(?:acknowledgements?|acknowledgments?|{_NOUN}))?\s+"
    r"(?:set\s+(?:forth|out)\s+in|contained\s+in|under|imposed\s+by|specified\s+in|in)\s+"
    rf"{_SECTION}\s+(?P<first>{_ITEM})"
    rf"(?:\s+(?:to|through)\s+(?P<last>{_ITEM})"
    rf"|(?P<more>(?:\s*(?:,(?:\s*(?:and|or))?|\band\b|\bor\b)\s*(?:{_SECTION}\s+)?{_ITEM})*))",
    re.I,
)


def labels(text: str, term: Term, count: int) -> set[str]:
    """Read a list or numeric range only if all its members can be accounted for."""
    said = text[term.start : term.end]
    members = _MEMBERS.search(said)
    if not members:
        return set()
    tail = re.sub(r"[\W_]+", " ", said[members.end() :]).strip().casefold()
    name = re.sub(r"[\W_]+", " ", term.term).strip().casefold()
    if tail not in {"", "inclusive", name, f"inclusive {name}"}:
        return set()
    if members["inline"] and not tail.endswith(name):
        return set()
    first = members["first"]
    if not (last := members["last"]):
        return {first, *re.findall(_ITEM, members["more"], re.I)}
    stem, dot, left = first.rpartition(".")
    prefix, _, right = last.rpartition(".")
    if stem != prefix or not left.isdecimal() or not right.isdecimal():
        return set()
    if int(right) - int(left) + 1 != count:
        return set()
    return {f"{stem}{dot}{n}" for n in range(int(left), int(right) + 1)}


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
        self.groups = Within(
            (start, end, term)
            for term in facts.terms
            if _GROUP.search(term.term) and _CITES.search(facts.text, *term.range)
            for start, end in term.uses
        )

    def invoked(self, place: Range) -> list[tuple[int, int, Term]]:
        """Find a defined set of duties that is said to have been broken."""
        mentions = self.groups.overlapping(*place)
        for a, b, _ in mentions:
            before = max(place[0], a - 160)
            if place[0] <= a and b <= place[1] and _FAILURE.search(self.text, before, a):
                return mentions
        return []

    def failure(self, place: Range, use: Range) -> Range | None:
        """Keep the named failure and its subject, ending before the remedy."""
        if _NARROW.match(self.text, use[1], place[1]) or NO_FAILURE.search(
            self.text, place[0], use[0]
        ):
            return None
        found = _FAILURE.search(self.text, place[0], use[0])
        if not found:
            return None
        lead = _IF.search(self.text, place[0], found.start())
        return (lead or found).start(), use[1]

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
