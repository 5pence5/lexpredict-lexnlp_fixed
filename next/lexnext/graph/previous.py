# SPDX-License-Identifier: MIT
"""Read the shared language that makes a list of items into promises."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from lexnext.structure.labels import readings

from .facts import Clause, Norm, Range

_PREVIOUS: Final = re.compile(
    r"(?:(?:(?:if|when|where)\s+)?(?P<actor>[\w'\u2019-]+(?:\s+[\w'\u2019-]+){0,5})"
    r"\s+breach(?:es|ed)|(?:(?:on|upon|following|in\s+the\s+event\s+of|if\s+there\s+is)\s+)?"
    r"(?:(?:a|any|the)\s+)?(?:breach|violation)\s+of)\s+(?:any\s+of\s+)?(?:the\s+)?"
    r"(?:foregoing|preceding|above|aforesaid)\s+"
    r"(?:(?P<both>representations\s+(?:and|or)\s+)?(?P<warranty>warranties)|covenants)"
    r"(?=\s*[,.;)]?\s*$)",
    re.I,
)
_LEAD: Final = re.compile(
    r"\b(?:(?P<both>represents?\s+and\s+)?(?P<warranty>warrants?)|covenants?)\s+"
    r"that\s+(?:[\w'\u2019-]+\s+){1,6}?(?P<force>shall|will|must)(?:\s+(?P<ban>not))?\s*:",
    re.I,
)
_UNCERTAIN: Final = re.compile(
    r"\b(?:not|no|neither|if|or|would|could|might|may|unless|without|purported"
    r"|third[\s-]part(?:y|ies))\b",
    re.I,
)
_ITEM: Final = re.compile(r"[:,;]\s*(?:(?:and|or)\s+)?\(([a-z0-9]{1,6})\)\s*", re.I)
_LABEL: Final = re.compile(r"\([a-z0-9]{1,6}\)", re.I)
_LIMIT: Final = 5000
_ASSURE: Final = re.compile(
    r"\s*(?:\d+(?:\.\d+)*[.)]?\s+)?(?P<lead>(?P<who>[\w-]+(?:\s+[\w-]+){0,4}?)"
    r"\s+(?:must|shall)\s+ensure\s+that\s+[^.;:]{1,250}:)\s*",
    re.I,
)
_NUMBER: Final = re.compile(r"\s*(?:\(([a-z\d]{1,6})\)|([a-z\d]{1,6})[.)])\s+", re.I)
_JOIN: Final = re.compile(r"[,;]\s*(and\s+)?$", re.I)


@dataclass(frozen=True, slots=True)
class Assurance:
    """An undertaking to ensure that each of several assertions is true."""

    lead: Range
    who: Range
    starts: frozenset[int]


def assurance(text: str, section: Clause, items: list[Clause]) -> Assurance | None:
    """Require a direct, consecutively numbered list with an explicit final 'and'."""
    if len(items) < 2:
        return None
    items = sorted(items, key=lambda c: c.start)
    opening = _ASSURE.fullmatch(text, section.start, items[0].start)
    if not opening or _UNCERTAIN.search(opening[0]):
        return None
    starts = set()
    style = None
    for index, item in enumerate(items, 1):
        number = _NUMBER.match(text, *item.range)
        if item.heading or not number:
            return None
        values = readings(number[1] or number[2])
        if index == 1:
            style = next((name for name, n in values if n == 1), None)
        if not style or (style, index) not in values:
            return None
        if index < len(items):
            end = items[index].start
            join = _JOIN.search(text, max(item.start, end - 20), end)
            if not join or bool(join[1]) != (index == len(items) - 1):
                return None
            if text[item.end : join.start()].strip():
                return None
        starts.add(number.end())
    return Assurance(opening.span("lead"), opening.span("who"), frozenset(starts))


@dataclass(frozen=True, slots=True)
class Promises:
    """The shared words of force and the first word following each label."""

    lead: Range
    speaker: Range
    trigger: Range
    actor: Range | None
    starts: frozenset[int]
    kind: str


def sentence(text: str, before: int) -> Range:
    """Find the preceding sentence without its full stop or surrounding spaces."""
    start = max(0, before - _LIMIT)
    end = start + len(text[start:before].rstrip().removesuffix(".").rstrip())
    # Stay in the last sentence. An older list may belong to another party.
    start = max(start, text.rfind(".", start, end) + 1)
    start += len(text[start:end]) - len(text[start:end].lstrip())
    return start, end


def promises(text: str, remedy: Norm, trigger: Range) -> Promises | None:
    """Accept a matching, uninterrupted list in the sentence before the remedy."""
    mention = _PREVIOUS.match(text, *trigger)
    if (
        not mention
        or remedy.exceptions
        or (remedy.bearer and _UNCERTAIN.search(text, *remedy.bearer))
        or (mention["actor"] and _UNCERTAIN.search(text, *mention.span("actor")))
    ):
        return None
    start, end = sentence(text, remedy.start)
    lead = _LEAD.search(text, start, end)
    if (
        not lead
        or lead.start() <= start
        or _UNCERTAIN.search(text, start, lead.start("force"))
        or bool(lead["warranty"]) != bool(mention["warranty"])
        or (mention["both"] and not lead["both"])
        or _LEAD.search(text, lead.end(), end)
    ):
        return None
    items = list(_ITEM.finditer(text, lead.end() - 1, end))
    # Nested items can use a second numbering scheme without punctuation.
    if (
        len(items) < 2
        or items[0].start() != lead.end() - 1
        or len(_LABEL.findall(text, lead.end(), end)) != len(items)
    ):
        return None
    style = next((name for name, n in readings(items[0][1]) if n == 1), None)
    if not style or any((style, i) not in readings(m[1]) for i, m in enumerate(items, 1)):
        return None
    return Promises(
        (start, lead.end()),
        (start, start + len(text[start : lead.start()].rstrip())),
        (trigger[0], mention.end()),
        mention.span("actor") if mention["actor"] else None,
        frozenset(m.end() for m in items),
        "prohibition" if lead["ban"] else "obligation",
    )
