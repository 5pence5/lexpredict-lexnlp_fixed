"""Turns time limits found by a trained model into the same results as the rules give.

A model is good at seeing that "in advance of the hire" is a time limit and at
where the starting event ends. It gives no numbers that can be trusted. So the
model says where, and the rules read the amount, the direction and the limit
from the contract's own words. Nothing here needs a model to be installed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Final, Literal

from lexnext import Candidate, DurationValue, Part
from lexnext.core.document import Intervals

from .events import event_type
from .plugin import EventPeriod, deadline
from .quantities import Quantity, find_quantities
from .scan import Limit, Link, Relation, link_period
from .spans import SpanRelation
from .timeline import duration
from .trigger import event_at, trim

type FindRelation = Literal[
    "within", "before", "after", "by", "on", "at_least_before", "during", "until"
]


@dataclass(frozen=True, slots=True)
class TimeFind:
    """A time limit as a model marks it. Positions are offsets into the text."""

    start: int
    end: int
    relation: FindRelation
    event: tuple[int, int] | None = None
    """The words for what the time is counted from or to."""
    score: float | None = None


# All that is left of a time limit when a model loses the rest: "after", "on the", "before you".
_OPENING_ONLY: Final = re.compile(
    r"(?P<event>(?:(?:promptly|immediately|only|not)\s+)?"
    r"(?:after|before|prior(?:\s+to)?|until|till|upon|on|at|from|during|while|once|following|by))"
    r"(?:\s+(?:the|an?|its|his|her|their|our|your|such|each|any|that|this|you|we|it|to))?\s*",
    re.IGNORECASE,
)
_TO: Final = re.compile(r"\s+(?:to\s+)?")
_NOTICE: Final = re.compile(r"\bnoti(?:ce|fication)\b|\bnotify", re.IGNORECASE)
_REPEATS: Final = re.compile(
    r"(?:(?:bi|semi)[\s-]?)?(?:daily|weekly|monthly|quarterly|annually|yearly|annual)\b"
    r"|\b(?:every|each)\b(?!\s+party)|\bonce\s+an?\b|\bat\s+all\s+times\b",
    re.IGNORECASE,
)
_WITHOUT_AMOUNT: Final[dict[FindRelation, tuple[Relation, Limit]]] = {
    "within": ("after", "prompt"),
    "before": ("before", "prompt"),
    "at_least_before": ("before", "prompt"),
    "by": ("by", "max"),
    "after": ("after", "prompt"),
}
_WITH_AMOUNT: Final[dict[FindRelation, tuple[Relation, Limit]]] = {
    "within": ("after", "max"),
    "before": ("before", "exact"),
    "at_least_before": ("before", "min"),
    "by": ("by", "max"),
    "after": ("after", "min"),
    "on": ("after", "exact"),
    "during": ("after", "exact"),
    "until": ("after", "exact"),
}
_PERIOD: Final[dict[FindRelation, SpanRelation]] = {
    "during": "during",
    "until": "until",
    "on": "upon",
    "after": "after",
}


def read_finds(text: str, finds: Iterable[TimeFind]) -> list[Candidate]:
    """Return a result for each find that says something the rules can read.

    A bare date ("by 1 May 2020") and a time that repeats ("monthly") give no
    result here, because other results already hold them in full. Deadlines
    from here carry no ``anchored_to`` link. A find that is only an opening
    word ("after") is completed with the event that follows it.
    """
    amounts = Intervals(find_quantities(text))
    return [
        found for find in finds if (found := _read(text, _whole(text, find), amounts)) is not None
    ]


def _whole(text: str, find: TimeFind) -> TimeFind:
    """Complete a find that stops right after its opening word."""
    opening = _OPENING_ONLY.fullmatch(text, find.start, find.end)
    if opening is None:
        return find
    gap = _TO.match(text, opening.end("event"))
    event = event_at(text, gap.end()) if gap else None
    if event is None or event[1] <= find.end:
        return find
    return replace(find, end=event[1], event=event)


def _read(text: str, find: TimeFind, amounts: Intervals[Quantity]) -> Candidate | None:
    event = trim(text, *find.event) if find.event else None
    inside = [
        q
        for q in amounts.overlapping(find.start, find.end)
        if find.start <= q.start
        and q.end <= find.end
        and not (event and event[0] < q.end and q.start < event[1])
    ]
    if inside:
        return _counted(text, find, inside[0], event)
    if _REPEATS.search(text, find.start, event[0] if event else find.end):
        return None
    if find.relation in ("during", "until", "on") or (find.relation == "after" and event):
        return _tied(text, find, event) if event else None
    if find.relation == "by" and event is None:
        return None
    relation, limit = _WITHOUT_AMOUNT[find.relation]
    if find.relation == "at_least_before" and event is None:
        relation = "notice"
    stop = event[0] if event and event[0] > find.start else find.end
    cue = trim(text, find.start, stop)
    if cue is None:
        return None
    return _result(text, find, cue, Link(relation, limit, event, "model-cue"), None)


def _counted(
    text: str, find: TimeFind, amount: Quantity, event: tuple[int, int] | None
) -> Candidate:
    """Read "30 days" by the rules, and take the event from the model."""
    link = link_period(text, amount)
    if link is None:
        relation, limit = _WITH_AMOUNT[find.relation]
        if find.relation == "at_least_before" and (
            event is None or _NOTICE.search(text, amount.end, event[0])
        ):
            relation = "notice"
        link = Link(relation, limit, event, "model-amount")
    else:
        link = replace(link, trigger=event or link.trigger, rule=f"model-{link.rule}")
    return _result(text, find, (amount.start, amount.end), link, amount)


def _tied(text: str, find: TimeFind, event: tuple[int, int]) -> Candidate:
    relation = _PERIOD[find.relation]
    return Candidate(
        kind="period.event",
        start=min(find.start, event[0]),
        end=max(find.end, event[1]),
        value=EventPeriod(relation, event_type(" ".join(text[slice(*event)].split()))),
        raw_score=find.score,
        rule_id=f"model-event-{relation}",
        parts=(Part("trigger", *event),),
    )


def _result(
    text: str, find: TimeFind, span: tuple[int, int], link: Link, amount: Quantity | None
) -> Candidate:
    lengths: tuple[DurationValue | None, DurationValue | None] = (None, None)
    if amount is not None:
        low = duration(amount, amount.low) if amount.low is not None else None
        lengths = (duration(amount), low)
    return replace(deadline(text, span, link, lengths, ()), raw_score=find.score)
