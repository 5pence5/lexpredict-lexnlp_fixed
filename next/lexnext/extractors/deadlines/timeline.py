"""Turning a contract's deadlines into calendar dates.

>>> from datetime import date
>>> text = (
...     'This Agreement is dated as of March 2, 2020 (the "Effective Date"). '
...     "The Supplier shall deliver the plan within 10 Business Days after the Effective Date "
...     "and shall pay each invoice within 30 days after receipt of the invoice."
... )
>>> for entry in timeline(text, {"receipt of the invoice": date(2020, 5, 1)}):
...     print(entry.meaning, entry.due.date)
latest 2020-03-16
latest 2020-05-31
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import Decimal
from typing import Final, Literal

from lexnext.core.values import DurationValue

from .calendars import BusinessCalendar
from .compute import DueDate, count_from
from .contract import ContractTime, Roll, plain_date, read_contract_time
from .events import event_type, role_of
from .quantities import Quantity
from .scan import CueItem, PeriodItem, TimeScan, scan

type Meaning = Literal["latest", "earliest", "on"]


@dataclass(frozen=True, slots=True)
class TimelineEntry:
    """One deadline, with its date if every input is known."""

    start: int
    end: int
    trigger: str | None
    """The event as the contract words it."""
    meaning: Meaning
    """Whether ``due`` is the latest day, the earliest day or the very day."""
    due: DueDate | None
    window_start: DueDate | None = None
    """The other end, when the text gives a range."""
    missing: str | None = None
    """Why there is no date."""


_MEANING: Final[dict[tuple[str, str], Meaning]] = {
    ("after", "max"): "latest",
    ("after", "min"): "earliest",
    ("before", "min"): "latest",
    ("before", "max"): "earliest",
    ("after", "range"): "latest",
    ("before", "range"): "latest",
    ("by", "max"): "latest",
}
_LEAD: Final = re.compile(
    r"(?:(?:the|such)\s+)?(?:(?:expir(?:ation|y)|end|close|completion)\s+of\s+)?(?:(?:the|a|such)\s+)?(?:(?:date|day)\s+(?:that|which)\s+is\s+)?(?:period\s+of\s+)?",
    re.IGNORECASE,
)
_CYCLE: Final = re.compile(
    r"(?:the\s+)?(?:end|close|last\s+day)\s+of\s+(?:each|every)\s+(?:calendar\s+)?(?P<unit>month|quarter|year)\b",
    re.IGNORECASE,
)
_FISCAL: Final = re.compile(r"\bfiscal|\bcontract\b", re.IGNORECASE)
_MAX_DEPTH: Final = 4


def duration(quantity: Quantity, count: Decimal | None = None) -> DurationValue | None:
    """Return a quantity as a core value, or ``None`` when its number is blank."""
    number = quantity.count if count is None else count
    return None if number is None else DurationValue(number, quantity.unit, quantity.business)


@dataclass(frozen=True, slots=True)
class _Resolver:
    text: str
    found: TimeScan
    contract: ContractTime
    events: tuple[tuple[str, date], ...]
    calendar: BusinessCalendar | None
    roll: Roll | None

    def event_dates(
        self, start: int, end: int, window: tuple[date, date] | None, depth: int = 0
    ) -> tuple[list[tuple[date, tuple[str, ...]]], str | None]:
        """Return the possible days of an event, or the reason there are none."""
        words = " ".join(self.text[start:end].split())
        lowered = words.lower()
        for name, day in self.events:
            if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", lowered):
                return [(day, (f'"{name}" was given as {day.isoformat()}',))], None
        kind = event_type(words)
        if kind == "choice":
            return [], "depends on which of several events comes first or last"
        for mention in self.found.dates:
            if start <= mention.start <= start + 4 and mention.end <= end:
                day_or_none = plain_date(mention.value) if mention.value else None
                if day_or_none is None:
                    return [], "the date is incomplete"
                return [(day_or_none, ())], None
        for defined in self.contract.defined_dates:
            if re.fullmatch(
                rf"(?:the\s+)?(?:date\s+of\s+the\s+)?{re.escape(defined.term.lower())}(?:\s+(?:hereof|of\s+this\s+\w+))?",
                lowered,
            ):
                day_or_none = plain_date(defined.date)
                if day_or_none is not None:
                    return [
                        (
                            day_or_none,
                            (f'the contract sets "{defined.term}" as {day_or_none.isoformat()}',),
                        )
                    ], None
        lead = _LEAD.match(self.text, start)
        inner_start = lead.end() if lead else start
        for item in self.found.periods:
            if item.quantity.start == inner_start and item.link and depth < _MAX_DEPTH:
                inner = self.period(item, window, depth + 1)
                days = [(e.due.date, (*e.due.steps, *e.due.assumptions)) for e in inner if e.due]
                if days:
                    return days, None
                return [], inner[0].missing
        if (cycle := _CYCLE.match(lowered)) and not _FISCAL.search(lowered):
            if window is None:
                return [], "repeats; give a window of dates to list each one"
            return [(day, ()) for day in _period_ends(cycle["unit"], *window)], None
        return [], "the date of the event is not known"

    def _roll_for(self, item: PeriodItem) -> Roll | None:
        if self.roll is not None:
            return self.roll
        if item.link is None:
            return None
        start, end = item.quantity.start, item.quantity.end
        role = role_of(
            item.link.relation,
            item.link.limit,
            self.text[max(0, start - 200) : start],
            self.text[end : end + 200],
        )
        for rule in self.contract.rolls:
            if rule.scope in ("any", role):
                return rule.roll
        return None

    def period(
        self, item: PeriodItem, window: tuple[date, date] | None, depth: int = 0
    ) -> list[TimelineEntry]:
        link, quantity = item.link, item.quantity
        if link is None:
            return []
        trigger = " ".join(self.text[slice(*link.trigger)].split()) if link.trigger else None
        meaning = _MEANING.get((link.relation, link.limit), "on")
        if link.relation == "notice":
            meaning = "earliest"
        end = max(quantity.end, link.trigger[1]) if link.trigger else quantity.end
        blank = TimelineEntry(quantity.start, end, trigger, meaning, None)
        length = duration(quantity)
        if length is None:
            return [replace(blank, missing="the length of the period is blank")]
        if link.trigger is None:
            return [replace(blank, missing="the text does not name the event")]
        days, reason = self.event_dates(*link.trigger, window, depth)
        if not days:
            return [replace(blank, missing=reason)]
        calendar, notes = self._calendar(length)
        roll = self._roll_for(item)
        if link.relation == "before" or meaning == "earliest" or length.business:
            roll = None  # moving these dates would shorten a notice period, or does nothing
        entries = []
        for day, why in days:
            try:
                due = self._count(day, length, item, calendar, roll)
                other = None
                if quantity.low is not None and (low := duration(quantity, quantity.low)):
                    # "60 to 30 days before": the longer period gives the earlier day.
                    other = self._count(day, low, item, calendar, None)
                    if other.date > due.date:
                        due, other = other, due
            except (ValueError, OverflowError) as error:
                entries.append(replace(blank, missing=str(error)))
                continue
            due = replace(due, steps=(*why, *due.steps), assumptions=(*notes, *due.assumptions))
            entries.append(replace(blank, due=due, window_start=other))
        return entries

    def _count(
        self,
        day: date,
        length: DurationValue,
        item: PeriodItem,
        calendar: BusinessCalendar | None,
        roll: Roll | None,
    ) -> DueDate:
        assert item.link is not None  # noqa: S101  # callers have checked
        return count_from(
            day,
            length,
            "before" if item.link.relation == "before" else "after",
            calendar=calendar,
            roll=roll,
            include_event_day=item.link.inclusive,
        )

    def _calendar(self, length: DurationValue) -> tuple[BusinessCalendar | None, tuple[str, ...]]:
        if self.calendar is not None:
            return self.calendar, ()
        if not self.contract.business_days:
            return None, ()
        rule = self.contract.business_days[0]
        if rule.unknown_places and length.business:
            places = ", ".join(rule.unknown_places)
            return rule.calendar(), (f"holidays in {places} are not included",)
        return rule.calendar(), ()

    def cue(self, item: CueItem, window: tuple[date, date] | None) -> list[TimelineEntry]:
        if item.link.limit == "prompt" or item.link.trigger is None:
            return []
        trigger = " ".join(self.text[slice(*item.link.trigger)].split())
        blank = TimelineEntry(item.start, item.link.trigger[1], trigger, "latest", None)
        days, reason = self.event_dates(*item.link.trigger, window)
        if not days:
            return [replace(blank, missing=reason)]
        return [
            replace(blank, due=DueDate(day, (*why, f"due by {day.isoformat()}"), ()))
            for day, why in days
        ]


def _period_ends(unit: str, first: date, last: date) -> list[date]:
    step = {"month": 1, "quarter": 3, "year": 12}[unit]
    ends = []
    for index in range(first.year * 12 + first.month - 1, last.year * 12 + last.month):
        if (index + 1) % step == 0:
            year, month = divmod(index, 12)
            day = date(year, month + 1, _last_day(year, month + 1))
            if first <= day <= last:
                ends.append(day)
    return ends


def _last_day(year: int, month: int) -> int:
    following = date(year + month // 12, month % 12 + 1, 1)
    return date.fromordinal(following.toordinal() - 1).day


def timeline(
    text: str,
    events: Mapping[str, date] | None = None,
    *,
    calendar: BusinessCalendar | None = None,
    roll: Roll | None = None,
    window: tuple[date, date] | None = None,
) -> tuple[TimelineEntry, ...]:
    """Return every deadline in the text, dated where possible.

    Args:
        text: The contract.
        events: Days on which events happened, by the words the contract uses,
            such as ``{"receipt of the invoice": date(2026, 5, 1)}``. A day
            applies to every trigger that contains its words, longest first.
        calendar: Which days are business days. The contract's own definition
            is used when this is left out, and weekends only when it has none.
        roll: What happens to due dates that are not business days. The
            contract's own clause is used when this is left out.
        window: First and last day for deadlines that repeat.

    Returns:
        One entry per deadline, or one per occurrence when it repeats. An entry
        without a date says what is missing.
    """
    found = scan(text)
    given = sorted(
        ((" ".join(name.lower().split()), day) for name, day in (events or {}).items()),
        key=lambda pair: -len(pair[0]),
    )
    if any(not name for name, _ in given):
        raise ValueError("an event needs a name")
    resolver = _Resolver(
        text, found, read_contract_time(text, found.dates), tuple(given), calendar, roll
    )
    entries = [entry for item in found.periods for entry in resolver.period(item, window)]
    entries += [entry for item in found.cues for entry in resolver.cue(item, window)]
    return tuple(sorted(entries, key=lambda e: (e.start, _day(e))))


def _day(entry: TimelineEntry) -> str:
    if entry.due is None:
        return ""
    day = entry.due.date
    return (day.date() if isinstance(day, datetime) else day).isoformat()
