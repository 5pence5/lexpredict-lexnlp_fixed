"""Plugs dates, durations, recurring times and deadlines into the core."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Final, Literal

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
from lexnext import Link as ResultLink

from .asides import Aside, aside_at, find_asides
from .contract import ContractTime, DefinedDate, names_this_date, read_contract_time
from .events import EventType, Role, event_type, is_payment_time, role_of
from .gaps import ShortText, shorten
from .lookup import Definitions, dates_starting
from .quantities import Quantity
from .scan import Limit, Link, Relation, TimeScan, scan
from .signing import signing_dates
from .spans import SpanRelation, find_spans
from .timeline import duration

# Every result contains one of these.
_TRIGGERS = frozenset(
    [
        "second",
        "minute",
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
class EventPeriod:
    """A time tied to an event and to no amount of time: "until the Closing"."""

    relation: SpanRelation
    """``during`` a period, ``until`` or ``from`` an event, ``after`` or ``upon`` it.
    ``during_and_after`` runs on when the period is over."""
    event: EventType
    """What kind of event or period it is."""


@dataclass(frozen=True, slots=True)
class DeadlineRule:
    """A deadline: how long, in which direction, and from what."""

    relation: Relation
    """``after`` or ``before`` the trigger, ``by`` it, or a period of ``notice``."""
    limit: Limit
    """For dates, ``max`` sets a last day, ``min`` a first day and ``exact`` the day itself.
    For lengths, ``max`` means at most the offset and ``min`` at least it.
    ``prompt`` gives no number.
    """
    offset: DurationValue | None = None
    """``None`` when the text gives no number, or a blank one."""
    offset_min: DurationValue | None = None
    """The shorter end of a range."""
    event: EventType | None = None
    """What kind of event the trigger is. ``None`` when the text does not name it."""
    role: Role = "performance"
    inclusive: bool = False
    """Whether the day of the event counts."""


_INTERVAL: Final = re.compile(
    r"(?:every|each)\s+(?=(?!one\b|1\b)(?:\d|[a-z-]+\s*(?:\(\d+\)\s*)?(?:hour|day|week|month|quarter|year)s))",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RecurrenceValue:
    """A time that repeats every ``interval`` ``unit``s."""

    interval: int
    unit: Literal["hour", "day", "week", "month", "quarter", "year"]
    times: int = 1
    """How often in each interval: 2 for "twice a year"."""


@dataclass(frozen=True, slots=True)
class BusinessDayValue:
    """A contract's definition of Business Day."""

    calendars: tuple[str, ...]
    """Built-in calendars that must all be open."""
    unknown_places: tuple[str, ...] = ()
    """Places it names that have no built-in calendar."""
    weekend: tuple[int, ...] = (5, 6)
    """Weekdays that are never business days. Monday is 0."""
    notes: tuple[str, ...] = ()
    """What the calendars leave out of the definition. Empty when they match it fully."""


@dataclass(frozen=True, slots=True)
class RollValue:
    """What happens to a due date that is not a Business Day."""

    roll: Literal["next", "previous", "modified_next"]
    scope: Literal["payment", "notice", "any"]
    subject: str | None = None
    """The one date the clause is about. ``None`` for any due date."""


_LIMITS: Final = frozenset({"deadline", "period.lookback", "period.event"})


class TimeExtractor:
    """Finds structured time in contracts written in English."""

    spec = ExtractorSpec(
        id="deadlines.time",
        version="1.18.0",
        kinds=frozenset(
            {
                "date",
                "date.effective",
                "date.agreement",
                "date.signature",
                "duration",
                "recurrence",
                "deadline",
                "period.lookback",
                "period.event",
                "calendar.business_day",
                "calendar.roll",
            }
        ),
        locales=frozenset({"en"}),
        relations=frozenset({"anchored_to"}),
        triggers=_TRIGGERS,
        nested=True,
    )

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:
        """Return everything about time in the text."""
        short = shorten(view.text)
        for found in self._read(short.text, context):
            yield _moved(found, short) if short.starts else found

    def _read(self, text: str, context: Context) -> Iterator[Candidate]:
        limits = not context.wanted.isdisjoint(_LIMITS)
        found = scan(text, day_first=_day_first(context.locale), cues=limits)
        contract = read_contract_time(text, found.dates, found.periods)
        asides = find_asides(text)
        yield from self._facts(text, contract, found, asides)
        defined = Definitions(contract.defined_dates)
        for item in found.periods:
            if contract.in_roll(item.quantity.start):
                continue  # "it is due on the first Business Day before that day"
            quantity = item.quantity
            value: DurationValue | RangeValue | None = duration(quantity)
            low = duration(quantity, quantity.low) if quantity.low is not None else None
            if low is not None and isinstance(value, DurationValue):
                value = RangeValue(
                    low,
                    value,
                    low_inclusive=not quantity.lower_open,
                    high_inclusive=not quantity.upper_open,
                )
            attributes: dict[str, str | int | bool | None] = {}
            if value is None:
                attributes["unit"] = quantity.unit  # "[***] days": the number is blank
            if quantity.choices:
                attributes["choices"] = ", ".join(str(n) for n in quantity.choices)
            if quantity.calendar:
                attributes["calendar_days"] = True
            if quantity.conflict is not None:
                attributes["words_say"] = str(quantity.conflict)
            if quantity.clear:
                attributes["clear_days"] = True
            if quantity.mixed:
                attributes["mixed_units"] = True  # "1 month and 10 days" has no single count
            if quantity.unresolved_from is not None:
                attributes["check_limits"] = True
            yield Candidate(
                kind="duration",
                start=quantity.start,
                end=quantity.end,
                value=value,
                rule_id="quantity",
                attributes=attributes,
            )
            if limits and item.link is not None and not aside_at(asides, quantity.start):
                complete = quantity.unresolved_from is None
                yield deadline(
                    text,
                    (quantity.limit_start, quantity.end),
                    item.link,
                    (duration(quantity), low) if complete else (None, None),
                    _anchors(text, item.link, contract, found, defined),
                    quantity=quantity if complete else None,
                )
        if not limits:
            return
        for cue in found.cues:
            if aside_at(asides, cue.start):
                continue  # what a drafting note, a sample or an old letter says binds nobody
            anchors = _anchors(text, cue.link, contract, found, defined)
            yield deadline(text, (cue.start, cue.end), cue.link, (None, None), anchors)
        for span in find_spans(text, _reaches(found)):
            if aside_at(asides, span.start):
                continue
            yield Candidate(
                kind="period.event",
                start=span.start,
                end=span.end,
                value=EventPeriod(
                    span.relation, event_type(" ".join(text[slice(*span.event)].split()))
                ),
                rule_id=f"event-{span.relation}",
                parts=(Part("trigger", *span.event),),
                attributes=_payment(text, span.start, span.end) if span.relation == "upon" else {},
            )

    def _facts(
        self, text: str, contract: ContractTime, found: TimeScan, asides: list[Aside]
    ) -> Iterator[Candidate]:
        effective = {
            d.date_start for d in contract.defined_dates if d.term.lower() == "effective date"
        }
        own = contract.agreement_date
        made = own.mention.start if own is not None and own.made else None
        starts = contract.start_date
        if not effective and starts is not None and starts.start != made:
            effective.add(starts.start)
        if own is not None and own.effective and not effective:
            effective.add(own.mention.start)
        signing = signing_dates(text, found.dates)
        for mention in found.dates:
            both = mention.start == made and mention.start in effective
            notes: dict[str, str | int | bool | None] = {"effective": True} if both else {}
            if own is not None and own.signed and mention.start == made:
                notes["signed"] = True  # the last date beside a signature
            if mention.calendar:
                notes["calendar"] = mention.calendar
            if (aside := aside_at(asides, mention.start)) and aside.why == "example":
                notes["example"] = True  # a sample value in a form
            signed = mention.start in signing
            kind = (
                "date.agreement"
                if mention.start == made
                else "date.effective"
                if mention.start in effective
                else "date.signature"
                if signed
                else "date"
            )
            dated = Candidate(
                kind=kind,
                start=mention.start,
                end=mention.end,
                value=mention.value,
                alternatives=mention.alternatives,
                rule_id="date",
                attributes=notes,
                key=_date_key(mention.start),
            )
            yield dated
            if signed and kind != "date.signature":
                # The day of a signature is often the date of the contract too: return both.
                yield replace(dated, kind="date.signature", key=None, attributes={})
        for repeat in found.recurring:
            yield Candidate(
                kind="recurrence",
                start=repeat.start,
                end=repeat.end,
                value=RecurrenceValue(repeat.interval, repeat.unit, repeat.times),  # type: ignore[arg-type]
                rule_id="recurring",
                attributes={"role": "name"}
                if _describes(text, repeat.start, repeat.end)
                else _payment(text, repeat.start, repeat.end)
                if _ADVERB.fullmatch(text, repeat.start, repeat.end)
                else {},
            )
            if written := _INTERVAL.match(text, repeat.start, repeat.end):
                yield Candidate(  # the "six months" in "every six months"
                    kind="duration",
                    start=written.end(),
                    end=repeat.end,
                    value=DurationValue(Decimal(repeat.interval), repeat.unit),
                    rule_id="interval",
                )
        for definition in contract.business_days:
            yield Candidate(
                kind="calendar.business_day",
                start=definition.start,
                end=definition.end,
                value=BusinessDayValue(
                    definition.calendars,
                    definition.unknown_places,
                    definition.weekend,
                    definition.notes,
                ),
                rule_id="definition",
            )
        for rule in contract.rolls:
            yield Candidate(
                kind="calendar.roll",
                start=rule.start,
                end=rule.end,
                value=RollValue(rule.roll, rule.scope, rule.subject),
                rule_id="roll",
            )


# "monthly" and "each month", but not the "annual" of "annual report"
_ADVERB: Final = re.compile(
    r"[\w\s-]*(?:ly|days)|(?:each|every|the|on|first|last|\d).*", re.IGNORECASE | re.DOTALL
)
_NAMES_IT: Final = re.compile(
    r"\s+(?!(?:in|on|by|for|to|at|during|and|or|commencing|beginning|starting|as|upon|within|from|after|until|"
    r"through\w*|via|with|of|thereafter|if|unless|subject|based|under|when|following|over|instal\w+|intervals?|pro)\b)\w",
    re.IGNORECASE,
)


def _describes(text: str, start: int, end: int) -> bool:
    """Return whether a word such as "annual" only describes the thing after it.

    "The annual funding agreement" sets no time. "Annual payments of $5" does.
    """
    word = text[start:end]
    return (
        re.fullmatch(r"[\w-]+", word) is not None
        and _NAMES_IT.match(text, end) is not None
        and _PAID_OR_SENT.match(text, end) is None
    )


_PAID_OR_SENT: Final = re.compile(
    r"\s+(?:\w+\s+){0,2}(?:payments?|instal(?:l)?ments?|fees?|rent|premiums?|reports?|statements?|invoices?|"
    r"returns?|deliver\w+|meetings?|reviews?|audits?|inspections?|accounts|contributions?)\b",
    re.IGNORECASE,
)


def _payment(text: str, start: int, end: int) -> dict[str, str | int | bool | None]:
    """Mark "monthly in arrears" and "at the Closing" where they say when money is paid."""
    if _NAMES_IT.match(text, end) or not is_payment_time(text, start, end):
        return {}
    return {"role": "payment"}


def _moved(found: Candidate, short: ShortText) -> Candidate:
    """Put a result back where it stands in the text with its long gaps."""
    return replace(
        found,
        start=short.start(found.start),
        end=short.end(found.end),
        parts=tuple(
            replace(part, start=short.start(part.start), end=short.end(part.end))
            for part in found.parts
        ),
    )


def _day_first(locale: str) -> bool:
    """Return whether 03/04/2020 is 3 April there. Plain "en" is read as American."""
    region = locale.replace("_", "-").upper().split("-")[1:]
    return bool(region) and region[-1] not in ("US", "PH", "CA")


def _date_key(start: int) -> str:
    return f"date-{start}"


def _anchors(
    text: str,
    link: Link,
    contract: ContractTime,
    found: TimeScan,
    defined: Definitions[DefinedDate],
) -> tuple[ResultLink, ...]:
    """Link a deadline to the calendar date in the contract that it is counted from.

    That is the date in its own words ("after March 2, 2020"), or the one its
    defined term stands for. A term with more than one date gets no link.
    """
    if link.trigger is None:
        return ()
    start, end = link.trigger
    words = " ".join(text[start:end].split())
    if event_type(words) == "choice":
        return ()  # the one date in "the earlier of Closing and June 30" need not win
    starts = [d.start for d in dates_starting(found.dates, start, end) if d.end <= end]
    rule = "written-date"
    if not starts:
        starts = [d.date_start for d in defined.matching(words)]
        rule = "defined-date"
    if not starts and contract.agreement_date and names_this_date(words):
        rule, starts = "agreement-date", [contract.agreement_date.mention.start]
    if len(starts) != 1:
        return ()
    return (ResultLink(kind="anchored_to", key=_date_key(starts[0]), rule_id=rule),)


def _reaches(found: TimeScan) -> Iterator[tuple[int, int]]:
    """Return where each deadline lies, with its event."""
    links = [(p.quantity.start, p.quantity.end, p.link) for p in found.periods]
    links += [(c.start, c.end, c.link) for c in found.cues]
    for start, end, link in links:
        if link is None or link.trigger is None:
            yield start, end
        else:
            yield min(start, link.trigger[0]), max(end, link.trigger[1])


def deadline(
    text: str,
    span: tuple[int, int],
    link: Link,
    lengths: tuple[DurationValue | None, DurationValue | None],
    anchors: tuple[ResultLink, ...],
    *,
    quantity: Quantity | None = None,
) -> Candidate:
    """Return a deadline. ``span`` is its amount or cue, ``lengths`` its offset and shorter end."""
    start, end = span
    offset, low = lengths
    parts = [Part("offset", start, end)]
    event: EventType | None = None
    outer = (start, end)
    if link.trigger is not None:
        parts.append(Part("trigger", *link.trigger))
        if link.rule == "alternative-date":
            event = "choice"
        elif link.rule in ("by-date", "on-date", "before-date", "not-before-date"):
            event = "date"
        else:
            event = event_type(" ".join(text[slice(*link.trigger)].split()))
        if link.trigger[0] >= start:
            outer = (start, max(end, link.trigger[1]))
    if link.bounds:
        last = link.bounds[1]
        parts.append(Part("end", last.start, last.end))
        outer = (start, last.end)
    trigger_end = link.trigger[1] if link.trigger else 0
    role = role_of(text, (start, end), trigger_end, link.relation, link.limit)
    attributes: dict[str, str | int | bool | None] = {}
    if quantity and quantity.lower_open:
        attributes["lower_open"] = True
    if quantity and quantity.upper_open:
        attributes["upper_open"] = True
    if quantity and quantity.clear:
        attributes["clear_days"] = True
    if quantity and quantity.conflict is not None:
        attributes["words_say"] = str(quantity.conflict)
    return Candidate(
        kind="period.lookback" if role == "lookback" else "deadline",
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
        attributes=attributes,
        parts=tuple(parts),
        links=anchors,
    )


def register(registry: Registry) -> None:
    """Add the extractor and its value types."""
    registry.add_value("deadline.rule", DeadlineRule)
    registry.add_value("deadline.event_period", EventPeriod)
    registry.add_value("deadline.recurrence", RecurrenceValue)
    registry.add_value("deadline.business_day", BusinessDayValue)
    registry.add_value("deadline.roll", RollValue)
    registry.add(TimeExtractor())


__all__ = [
    "BusinessDayValue",
    "DateValue",
    "DeadlineRule",
    "EventPeriod",
    "RecurrenceValue",
    "RollValue",
    "TimeExtractor",
    "deadline",
    "register",
]
