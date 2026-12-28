# SPDX-License-Identifier: MIT
"""Keep time limits mentioned in a condition separate from the time to act."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace
from typing import Final

from .facts import Deadline, Norm, Range

_REQUEST: Final = re.compile(
    r"(?i:(?:on|upon)\s+(?:the\s+)?(?:(?:written|first|reasonable)\s+)?"
    r"(?:request|(?P<demand>demand)))(?:\s+(?i:by|of|from)\s+(?i:the\s+)?"
    r"[A-Z][\w'\u2019-]*(?:\s+[A-Z][\w'\u2019-]*){0,4})?\b"
)
_FOLLOWS: Final = re.compile(r"\s+(?P<condition>where|when|once)\b", re.I)


def on_demand(text: str, norm: Norm, limit: Deadline) -> bool:
    """Recognize a demand that states when a right may be exercised."""
    if (
        norm.kind not in ("permission", "right")
        or limit.relation != "on"
        or limit.date is not None
        or limit.value is not None
        or limit.range not in norm.conditions
    ):
        return False
    match = _REQUEST.fullmatch(text, *limit.range)
    if not match or not match["demand"]:
        return False
    # "Pike may suspend if Orla fails to pay on demand" can split
    # just before "on demand". It still qualifies the payment.
    for start, end in (*norm.conditions, *norm.exceptions):
        if start < limit.start and (end >= limit.start or text[end : limit.start].isspace()):
            return False
    return True


def trim_demands(text: str, norms: tuple[Norm, ...], deadlines: list[Deadline]) -> None:
    """Stop an event at the next condition or at the action that resumes after it."""
    cuts: set[int] | None = None
    requests: set[Range] = set()
    for i, limit in enumerate(deadlines):
        if limit.relation != "on" or limit.date or limit.value is not None:
            continue
        match = _REQUEST.match(text, *limit.range)
        if not match:
            continue
        end = match.end()
        if end == limit.end:
            continue
        if cuts is None:
            cuts = {a for n in norms for a, _ in n.conditions}
            requests = {r for n in norms for r in n.conditions}
        next_condition = _FOLLOWS.match(text, end, limit.end)
        if match.span() not in requests and (
            not next_condition or next_condition.start("condition") not in cuts
        ):
            continue
        trigger = limit.trigger
        if trigger:
            if trigger[0] >= end:
                continue
            trigger = trigger[0], min(trigger[1], end)
        deadlines[i] = replace(limit, end=end, trigger=trigger)


# Stop at the resumed action. "To the Supplier" can be the end of a
# period trigger. A date can itself contain a comma, as in "by May 1, 2027".
_INSERT: Final = re.compile(
    r"\b(?:fail(?:s|ed|ure)?|refuse[ds]?|neglect(?:s|ed)?)\s*+,\s*+(?:even\s++)?"
    r"(?P<time>(?:within|by|after|before)\s++"
    r"(?:[^,.;:!?]|(?<=\d),(?=\s{0,8}\d{4}\b)){1,180}?)(?<!\s)"
    r"(?:\s*+,\s*+|\s++)to\s++(?:pay|remedy|cure|file|deliver|return|provide|supply|submit|give|send|"
    r"notify|repair|perform|report|correct|respond|comply|replace|complete)\b",
    re.I,
)
_LIST: Final = re.compile(r"\b(?:where|if)\s*:", re.I)
_OTHER_ACTION: Final = re.compile(
    r"\b(?:must|shall|may(?=\s+[a-z])|will|should|but|however)\b", re.I
)
_NEGATED: Final = re.compile(r"\b(?:not|never|no)\s*$|n['\u2019]t\s*$", re.I)
# For a phrase with no associated Deadline, require an explicit period
# or deadline. This excludes "within its rights" and "by agreeing".
_NAMED: Final = re.compile(
    r"within\s+(?:(?:the|an?|such)\s+)?"
    r"(?:(?:applicable|required|specified|prescribed|agreed|permitted|cure|remedy|grace|notice)\s+)"
    r"{0,3}(?:period|time\s+limit)"
    r"(?:\s+(?:specified|allowed|prescribed|set|fixed|determined)\s+(?:by|under|in)"
    r"(?:\s+[\w-]+){1,5})?|(?:before|by)\s+(?:the\s+)?(?:applicable\s+)?deadline",
    re.I,
)


def interruptions(text: str, norm: Norm) -> Iterator[tuple[Range, Range, str]]:
    """Locate an insertion in a condition or in an explicitly introduced list of failures."""
    if norm.kind not in ("permission", "right") and not (norm.conditions or norm.exceptions):
        return
    if text.find(",", norm.start, norm.end) < 0:
        return
    intro = (
        _LIST.search(text, norm.action[0], norm.end)
        if norm.kind in ("permission", "right") and norm.action
        else None
    )
    for match in _INSERT.finditer(text, norm.start, norm.end):
        if _OTHER_ACTION.search(text, *match.span("time")):
            continue
        for kind, places in (("unless", norm.exceptions), ("if", norm.conditions)):
            parent = next(
                (p for p in places if p[0] <= match.start() and match.end() <= p[1]), None
            )
            if parent:
                yield match.span("time"), parent, kind
                break
        else:
            # Flattened list boundaries may be lost. Quote only the failed
            # action itself and mark it for review, never the whole list.
            if (
                intro
                and intro.end() <= match.start()
                and not _NEGATED.search(text, max(0, match.start() - 32), match.start())
            ):
                yield match.span("time"), match.span(), "failure"


def named_period(text: str, place: Range) -> bool:
    """Recognize a qualitative period without inferring a duration."""
    return bool(_NAMED.fullmatch(text, *place))
