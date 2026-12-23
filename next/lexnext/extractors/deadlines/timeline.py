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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from functools import partial
from typing import Final, Literal

from lexnext.core.values import DurationValue

from .calendars import BusinessCalendar, get_calendar
from .compute import DueDate, add_months, count_from, roll_date, unknown_years
from .contract import ContractTime, Roll, plain_date, read_contract_time
from .dates import DateMention
from .events import event_type, role_of
from .gaps import shorten
from .quantities import NTH, Quantity, read_count
from .scan import CueItem, Link, PeriodItem, TimeScan, scan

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
    r"(?:(?:the|such)\s+)?(?:(?:expir(?:ation|y)|end|close|completion|lapse)\s+of\s+)?(?:(?:the|a|such)\s+)?(?:(?:date|day)\s+(?:that|which)\s+is\s+)?(?:period\s+of\s+)?(?:the\s+)?",
    re.IGNORECASE,
)
_CYCLE: Final = re.compile(
    r"(?:the\s+)?(?:end|close|last\s+day)\s+of\s+(?:each|every)\s+(?:calendar\s+)?(?P<unit>month|quarter|year)"
    r"(?:\s+(?:during|of)\s+the\s+term)?",
    re.IGNORECASE,
)
_NOT_CALENDAR: Final = re.compile(r"\bof\s+the\s+term", re.IGNORECASE)
_PERIOD_OF: Final = re.compile(
    r"(?:the\s+)?(?:end|close|last\s+day)\s+of\s+the\s+(?:calendar\s+)?(?P<unit>month|quarter|year)\s+"
    r"(?:in|during)\s+which\s+",
    re.IGNORECASE,
)
_DAY_BESIDE: Final = re.compile(
    r"(?:the\s+)?(?:date|day)\s+(?:immediately\s+)?(?P<side>before|preceding|prior\s+to|after|following)\s+",
    re.IGNORECASE,
)
_DAY_OF_NEXT: Final = re.compile(
    rf"(?:the\s+)?(?P<nth>{NTH}|last)\s+(?:day\s+)?of\s+the\s+(?:calendar\s+)?month\s+(?:immediately\s+)?"
    r"(?:following|after)\s+(?:the\s+month\s+(?:in|during)\s+which\s+)?",
    re.IGNORECASE,
)
# What may stand around an event's name without changing the day: "the date of the", "by the Buyer".
_BEFORE_NAME: Final = re.compile(
    r"(?:the\s+)?(?:(?:actual\s+)?(?:date|day|time)\s+(?:of|on\s+which|that|when)\s+)?(?:(?:occurrence|date)\s+of\s+)?"
    r"(?:(?:the|its|their|his|her|any|such|a|an|each)\s+)?(?:[\w.&-]+(?:\s+[\w.&-]+)?['\u2019]s?\s+)?",
    re.IGNORECASE,
)
_AFTER_NAME: Final = re.compile(
    r"(?:\s+date)?(?:\s*$|\s*,|\s+(?:of|by|from|to|under|pursuant|hereof|hereunder|thereof|in\s+accordance|in\s+respect|"
    r"with\s+respect|is|has|are|have|was|occurs?|takes|therefor|relating|specified|described|set\s+forth)\b"
    r"(?!\s+occur|.*\band\b))",
    re.IGNORECASE,
)
_MAX_DEPTH: Final = 4


def duration(quantity: Quantity, count: Decimal | None = None) -> DurationValue | None:
    """Return a quantity as a core value, or ``None`` when its number is blank."""
    number = quantity.count if count is None else count
    return None if number is None else DurationValue(number, quantity.unit, quantity.business)


@dataclass(frozen=True, slots=True)
class _Day:
    """One possible day of an event."""

    date: date
    steps: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


type _Days = tuple[list[_Day], str | None]
_UNKNOWN: Final = "the date of the event is not known"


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
    ) -> _Days:
        """Return the possible days of an event, or the reason there are none."""
        if depth > _MAX_DEPTH:
            return [], _UNKNOWN
        words = " ".join(self.text[start:end].split())
        for name, day in self.events:
            if words.lower().removeprefix("the ") == name.removeprefix("the "):
                return [_given(name, day)], None
        if event_type(words) == "choice":
            return [], "depends on which of several events comes first or last"
        for attempt in (self._counted, self._beside):
            if (days := attempt(start, end, window, depth)) is not None:
                return days
        partly = None
        for name, day in self.events:
            for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", words, re.IGNORECASE):
                if _BEFORE_NAME.fullmatch(words[: match.start()]) and _AFTER_NAME.match(
                    words[match.end() :]
                ):
                    return [_given(name, day)], None
                partly = partly or name
        if (days := self._written(start, end) or self._defined(words, window, depth)) is not None:
            return days
        cycle = _CYCLE.fullmatch(words)
        if cycle and not _NOT_CALENDAR.search(words):
            if window is None:
                return [], "repeats; give a window of dates to list each one"
            ends = [_Day(day) for day in _period_ends(cycle["unit"].lower(), *window)]
            return ends, None if ends else "does not occur in the window"
        if partly:
            return [], f'the event is more than "{partly}"; give a day for the full words'
        return [], _UNKNOWN

    def _counted(
        self, start: int, end: int, window: tuple[date, date] | None, depth: int
    ) -> _Days | None:
        """Read "the expiration of 60 days following receipt"."""
        lead = _LEAD.match(self.text, start)
        inner_start = lead.end() if lead else start
        for item in self.found.periods:
            if inner_start == item.quantity.start and item.quantity.end <= end and item.link:
                return self._from_period(item, window, depth)
        return None

    def _from_period(self, item: PeriodItem, window: tuple[date, date] | None, depth: int) -> _Days:
        inner = self.period(item, window, depth + 1)
        days = [_Day(e.due.date, e.due.steps, e.due.assumptions) for e in inner if e.due]
        return days, None if days else (inner[0].missing if inner else _UNKNOWN)

    def _beside(
        self, start: int, end: int, window: tuple[date, date] | None, depth: int
    ) -> _Days | None:
        """Read days that are named by their place next to an event."""
        text = self.text
        change: Callable[[date], date]
        if match := _PERIOD_OF.match(text, start, end):
            unit = match["unit"].lower()
            place, change = f"the end of that {unit}", partial(_period_end, unit)
        elif match := _DAY_OF_NEXT.match(text, start, end):
            nth = 31 if match["nth"].lower() == "last" else int(read_count(match["nth"])[0] or 0)
            if not 1 <= nth <= 31:
                return None
            place = f"day {nth} of the next month" if nth < 31 else "the end of the next month"
            change = partial(_day_of_next_month, nth)
        elif match := _DAY_BESIDE.match(text, start, end):
            sign = 1 if match["side"].lower() in ("after", "following") else -1
            place = "the day after" if sign > 0 else "the day before"
            change = partial(_move, sign)
        else:
            return None
        days, reason = self.event_dates(match.end(), end, window, depth + 1)
        moved = []
        for day in days:
            result = change(day.date)
            step = f"{place} is {result.isoformat()}"
            moved.append(replace(day, date=result, steps=(*day.steps, step)))
        return moved, reason

    def _written(self, start: int, end: int) -> _Days | None:
        """Read a calendar date that is the whole event."""
        for mention in self.found.dates:
            before, after = self.text[start : mention.start], self.text[mention.end : end]
            if (
                start <= mention.start <= start + 4
                and mention.end <= end
                and before.strip().lower() in ("", "the")
                and re.fullmatch(r"\W*", after)
            ):
                day = plain_date(mention.value) if mention.value else None
                if day is None:
                    return [], "the date is incomplete"
                return [_Day(day, (), _other_reading(mention, self.text))], None
        return None

    def _defined(self, words: str, window: tuple[date, date] | None, depth: int) -> _Days | None:
        """Look up a term that the contract sets to a date."""

        def named(term: str) -> bool:
            return (
                re.fullmatch(
                    rf"(?:the\s+)?(?:date\s+of\s+the\s+)?{re.escape(term)}(?:\s+(?:hereof|of\s+this\s+\w+))?",
                    words,
                    re.IGNORECASE,
                )
                is not None
            )

        dates = [d for d in self.contract.defined_dates if named(d.term)]
        periods = [p for p in self.contract.defined_periods if named(p.term)]
        values = {plain_date(d.date) for d in dates}
        if len(values) + len(periods) > 1:
            return [], "the contract defines the term more than once"
        if periods:
            return self._from_period(periods[0].item, window, depth)
        if not dates or (day := plain_date(dates[0].date)) is None:
            return None
        step = f'the contract sets "{dates[0].term}" as {day.isoformat()}'
        mention = next((m for m in self.found.dates if m.start == dates[0].date_start), None)
        return [_Day(day, (step,), _other_reading(mention, self.text) if mention else ())], None

    def _roll_for(self, span: tuple[int, int], link: Link) -> tuple[Roll | None, tuple[str, ...]]:
        """Return the rule for days that are not business days, and where it comes from."""
        if self.roll is not None:
            return self.roll, ()
        trigger_end = link.trigger[1] if link.trigger else 0
        role = role_of(self.text, span, trigger_end, link.relation, link.limit)
        for rule in self.contract.rolls:
            if rule.subject is None and rule.scope in ("any", role):
                quote = " ".join(self.text[rule.start : rule.end].split())
                return rule.roll, (f'the contract moves it: "{quote[:160]}"',)
        return None, ()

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
        if quantity.mixed:
            return [replace(blank, missing="the period adds units that cannot be counted as one")]
        length = duration(quantity)
        if length is None:
            return [replace(blank, missing="the length of the period is blank")]
        if link.trigger is None:
            return [replace(blank, missing="the text does not name the event")]
        days, reason = self.event_dates(*link.trigger, window, depth)
        if not days:
            return [replace(blank, missing=reason or _UNKNOWN)]
        roll, quoted = self._roll_for((quantity.start, quantity.end), link)
        if link.relation == "before" or meaning == "earliest" or length.business:
            roll, quoted = None, ()  # moving these would shorten a notice period, or does nothing
        calendar, notes = self._calendar(quantity.term, needed=length.business or roll is not None)
        notes = (*_quantity_notes(quantity), *notes)
        if quantity.clear and (link.relation, meaning) in _GAPS and quantity.count is not None:
            length = replace(length, count=quantity.count + 1)
            notes = (*notes, "clear days leave out both end days, so one day is added")
        entries = []
        for day in days:
            try:
                due = self._count(day.date, length, item, calendar, roll)
                other = None
                if quantity.low is not None and (low := duration(quantity, quantity.low)):
                    # "60 to 30 days before": the longer period gives the earlier day.
                    other = self._count(day.date, low, item, calendar, None)
                    if other.date > due.date:
                        due, other = other, due
            except (ValueError, OverflowError) as error:
                entries.append(replace(blank, missing=str(error)))
                continue
            moved = quoted if any("so move to" in step for step in due.steps) else ()
            due = replace(
                due,
                steps=(*day.steps, *due.steps, *moved),
                assumptions=_unique(*day.notes, *notes, *due.assumptions),
            )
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

    def _calendar(
        self, term: str | None, *, needed: bool
    ) -> tuple[BusinessCalendar | None, tuple[str, ...]]:
        """Return the calendar for "Business Day" or whichever term the period uses."""
        if self.calendar is not None:
            return self.calendar, ()
        rules = self.contract.business_days
        if not rules:
            return None, ()
        same = [rule for rule in rules if rule.term.lower().split()[0] == term]
        rule = (same or rules)[0]
        if not needed:
            return rule.calendar(), ()
        notes = rule.notes
        if term and not same:
            notes = (*notes, f'"{term} day" is not defined, so "{rule.term}" is used')
        return rule.calendar(), notes

    def cue(self, item: CueItem, window: tuple[date, date] | None) -> list[TimelineEntry]:
        if item.link.limit == "prompt" or item.link.trigger is None:
            return []
        trigger = " ".join(self.text[slice(*item.link.trigger)].split())
        blank = TimelineEntry(item.start, item.link.trigger[1], trigger, "latest", None)
        days, reason = self.event_dates(*item.link.trigger, window)
        if not days:
            return [replace(blank, missing=reason or _UNKNOWN)]
        roll, quoted = self._roll_for((item.start, item.end), item.link)
        calendar, notes = self._calendar(None, needed=roll is not None)
        used = calendar or get_calendar("WEEKENDS")
        entries = []
        for day in days:
            due, steps, extra = day.date, day.steps, day.notes
            if not used.is_business_day(due):
                if roll is None:
                    note = f"{due.isoformat()} is not a business day, and no rule moves it"
                    extra = (*extra, note)
                else:
                    moved = roll_date(due, roll, used)
                    step = (
                        f"{due.isoformat()} is not a business day, so move to {moved.isoformat()}"
                    )
                    steps, extra, due = (*steps, step, *quoted), (*extra, *notes), moved
                    extra = (*extra, *unknown_years(used, due))
            steps = (*steps, f"due by {due.isoformat()}")
            entries.append(replace(blank, due=DueDate(due, steps, _unique(*extra))))
        return entries


# Periods that must lie fully between two events, by relation and meaning.
_GAPS: Final = frozenset([("before", "latest"), ("before", "on"), ("after", "earliest")])


def _given(name: str, day: date) -> _Day:
    return _Day(day, (f'"{name}" was given as {day.isoformat()}',))


def _unique(*notes: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(notes))


def _quantity_notes(quantity: Quantity) -> tuple[str, ...]:
    if quantity.conflict is None:
        return ()
    return (f"the digits say {quantity.count} and the words {quantity.conflict}; the digits count",)


def _other_reading(mention: DateMention, text: str) -> tuple[str, ...]:
    if not mention.alternatives or mention.value is None:
        return ()
    day, other = plain_date(mention.value), plain_date(mention.alternatives[0])
    if day is None or other is None:
        return ()
    written = text[mention.start : mention.end]
    return (f"{written} is read as {day.isoformat()}, but could be {other.isoformat()}",)


def _move(days: int, day: date) -> date:
    return day + timedelta(days=days)


def _period_end(unit: str, day: date) -> date:
    step = {"month": 1, "quarter": 3, "year": 12}[unit]
    month = ((day.month - 1) // step + 1) * step
    return date(day.year, month, _last_day(day.year, month))


def _day_of_next_month(nth: int, day: date) -> date:
    first = add_months(date(day.year, day.month, 1), 1)
    return first.replace(day=min(nth, _last_day(first.year, first.month)))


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
    day_first: bool = False,
) -> tuple[TimelineEntry, ...]:
    """Return every deadline in the text, dated where possible.

    Args:
        text: The contract.
        events: Days on which events happened, by the words the contract uses,
            such as ``{"receipt of the invoice": date(2026, 5, 1)}``. A day
            also applies with the usual words around it ("the date of the
            Buyer's receipt of the invoice"), but not to another event that
            mentions it ("the month in which the invoice is received").
        calendar: Which days are business days. The contract's own definition
            is used when this is left out, and weekends only when it has none.
        roll: What happens to due dates that are not business days. The
            contract's own clause is used when this is left out.
        window: First and last day for deadlines that repeat.
        day_first: Whether 03/04/2020 is 3 April. Only used when no other date
            in the contract shows the order.

    Returns:
        One entry per deadline, or one per occurrence when it repeats. An entry
        without a date says what is missing.
    """
    if window is not None and window[0] > window[1]:
        raise ValueError("the window ends before it begins")
    short = shorten(text)
    text = short.text
    found = scan(text, day_first=day_first)
    given = sorted(
        ((" ".join(name.lower().split()), day) for name, day in (events or {}).items()),
        key=lambda pair: -len(pair[0]),
    )
    if any(not name for name, _ in given):
        raise ValueError("an event needs a name")
    contract = read_contract_time(text, found.dates, found.periods)
    resolver = _Resolver(text, found, contract, tuple(given), calendar, roll)
    entries = [
        entry
        for item in found.periods
        if not contract.in_roll(item.quantity.start)
        for entry in resolver.period(item, window)
    ]
    entries += [entry for item in found.cues for entry in resolver.cue(item, window)]
    entries = [replace(e, start=short.start(e.start), end=short.end(e.end)) for e in entries]
    return tuple(sorted(entries, key=lambda e: (e.start, _day(e))))


def _day(entry: TimelineEntry) -> str:
    if entry.due is None:
        return ""
    day = entry.due.date
    return (day.date() if isinstance(day, datetime) else day).isoformat()
