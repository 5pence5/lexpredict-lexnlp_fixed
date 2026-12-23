"""Plugs dates, durations, recurring times and deadlines into the core."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

from lexnext import (
    Candidate,
    Context,
    DateValue,
    DurationValue,
    ExtractorSpec,
    Part,
    RangeValue,
    Registry,
    TextView,
)

from .contract import read_contract_time
from .events import EventType, Role, event_type, role_of
from .scan import Limit, Link, Relation, TimeScan, scan
from .timeline import duration

# Every result contains one of these.
_TRIGGERS = frozenset(
    [
        "hour",
        "day",
        "week",
        "month",
        "quarter",
        "year",
        "annu",
        "fortnight",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "jan.",
        "feb.",
        "mar.",
        "apr.",
        "jun.",
        "jul.",
        "aug.",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "prompt",
        "immediate",
        "forthwith",
        "soon",
        "delay",
        "later",
        "before",
        "prior",
        "by",
        "/",
        "-",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        ".",
    ]
)


@dataclass(frozen=True, slots=True)
class DeadlineRule:
    """A deadline: how long, in which direction, and from what."""

    relation: Relation
    """``after`` or ``before`` the trigger, ``by`` it, or a period of ``notice``."""
    limit: Limit
    """``max``: no more than the offset. ``min``: at least it. ``prompt``: no number given."""
    offset: DurationValue | None = None
    """``None`` when the text gives no number, or a blank one."""
    offset_min: DurationValue | None = None
    """The shorter end of a range."""
    event: EventType | None = None
    """What kind of event the trigger is. ``None`` when the text does not name it."""
    role: Role = "performance"
    inclusive: bool = False
    """Whether the day of the event counts."""


@dataclass(frozen=True, slots=True)
class RecurrenceValue:
    """A time that repeats every ``interval`` ``unit``s."""

    interval: int
    unit: Literal["hour", "day", "week", "month", "quarter", "year"]


@dataclass(frozen=True, slots=True)
class BusinessDayValue:
    """A contract's definition of Business Day."""

    calendars: tuple[str, ...]
    """Built-in calendars that must all be open."""
    unknown_places: tuple[str, ...] = ()
    """Places it names that have no built-in calendar."""


@dataclass(frozen=True, slots=True)
class RollValue:
    """What happens to a due date that is not a Business Day."""

    roll: Literal["next", "previous", "modified_next"]
    scope: Literal["payment", "notice", "any"]


class TimeExtractor:
    """Finds structured time in contracts written in English."""

    spec = ExtractorSpec(
        id="deadlines.time",
        version="1.0.0",
        kinds=frozenset(
            {
                "date",
                "date.effective",
                "duration",
                "recurrence",
                "deadline",
                "calendar.business_day",
                "calendar.roll",
            }
        ),
        locales=frozenset({"en"}),
        triggers=_TRIGGERS,
        nested=True,
    )

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:  # noqa: ARG002
        """Return everything about time in the text."""
        text = view.text
        found = scan(text)
        yield from self._facts(text, found)
        for item in found.periods:
            quantity = item.quantity
            value: DurationValue | RangeValue | None = duration(quantity)
            low = duration(quantity, quantity.low) if quantity.low is not None else None
            if low is not None and isinstance(value, DurationValue):
                value = RangeValue(low, value)
            attributes: dict[str, str | int | bool | None] = {}
            if quantity.calendar:
                attributes["calendar_days"] = True
            if quantity.conflict is not None:
                attributes["words_say"] = str(quantity.conflict)
            yield Candidate(
                kind="duration",
                start=quantity.start,
                end=quantity.end,
                value=value,
                rule_id="quantity",
                attributes=attributes,
            )
            if item.link is not None:
                yield _deadline(
                    text, quantity.start, quantity.end, item.link, duration(quantity), low
                )
        for cue in found.cues:
            yield _deadline(text, cue.start, cue.end, cue.link, None, None)

    def _facts(self, text: str, found: TimeScan) -> Iterator[Candidate]:
        contract = read_contract_time(text, found.dates)
        effective = {
            d.date_start for d in contract.defined_dates if d.term.lower() == "effective date"
        }
        for mention in found.dates:
            yield Candidate(
                kind="date.effective" if mention.start in effective else "date",
                start=mention.start,
                end=mention.end,
                value=mention.value,
                alternatives=mention.alternatives,
                rule_id="date",
            )
        for repeat in found.recurring:
            yield Candidate(
                kind="recurrence",
                start=repeat.start,
                end=repeat.end,
                value=RecurrenceValue(repeat.interval, repeat.unit),  # type: ignore[arg-type]
                rule_id="recurring",
            )
        for definition in contract.business_days:
            yield Candidate(
                kind="calendar.business_day",
                start=definition.start,
                end=definition.end,
                value=BusinessDayValue(definition.calendars, definition.unknown_places),
                rule_id="definition",
            )
        for rule in contract.rolls:
            yield Candidate(
                kind="calendar.roll",
                start=rule.start,
                end=rule.end,
                value=RollValue(rule.roll, rule.scope),
                rule_id="roll",
            )


def _deadline(
    text: str,
    start: int,
    end: int,
    link: Link,
    offset: DurationValue | None,
    low: DurationValue | None,
) -> Candidate:
    parts = [Part("offset", start, end)]
    event: EventType | None = None
    outer = (start, end)
    if link.trigger is not None:
        parts.append(Part("trigger", *link.trigger))
        event = event_type(" ".join(text[slice(*link.trigger)].split()))
        if link.trigger[0] >= start:
            outer = (start, max(end, link.trigger[1]))
    role = role_of(
        link.relation, link.limit, text[max(0, start - 200) : start], text[end : end + 200]
    )
    return Candidate(
        kind="deadline",
        start=outer[0],
        end=outer[1],
        value=DeadlineRule(
            relation=link.relation,
            limit=link.limit,
            offset=offset,
            offset_min=low,
            event=event,
            role=role,
            inclusive=link.inclusive,
        ),
        rule_id=link.rule,
        parts=tuple(parts),
    )


def register(registry: Registry) -> None:
    """Add the extractor and its value types."""
    registry.add_value("deadline.rule", DeadlineRule)
    registry.add_value("deadline.recurrence", RecurrenceValue)
    registry.add_value("deadline.business_day", BusinessDayValue)
    registry.add_value("deadline.roll", RollValue)
    registry.add(TimeExtractor())


__all__ = [
    "BusinessDayValue",
    "DateValue",
    "DeadlineRule",
    "RecurrenceValue",
    "RollValue",
    "TimeExtractor",
    "register",
]
