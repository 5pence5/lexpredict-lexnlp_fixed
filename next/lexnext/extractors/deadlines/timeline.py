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
from calendar import monthrange
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal, localcontext
from functools import partial
from typing import Final, Literal

from lexnext.core.values import DurationValue

from .calendars import BusinessCalendar, get_calendar
from .compute import (
    DueDate,
    add_months,
    check_roll,
    count_from,
    count_limit,
    roll_date,
    unknown_years,
)
from .contract import (
    ContractTime,
    DefinedDate,
    DefinedPeriod,
    Roll,
    names_this_date,
    plain_date,
    read_contract_time,
)
from .dates import DateMention
from .events import event_type, role_of
from .gaps import shorten
from .lookup import Definitions, GivenEvents, dates_starting, periods_at
from .quantities import NTH, Quantity, read_count
from .scan import CueItem, Link, PeriodItem, TimeScan, alternative_end, scan
from .stated_time import read_clock
from .term import TermRule, choose_terms, find_terms, term_named
from .windows import Window, before_period_end, before_roll, event_window, shift_days, whole_months

type MissingCode = Literal[
    "event_date",  # give the day of ``trigger`` in ``events``
    "event_time",  # give a ``datetime``, because the period is in hours
    "event_unnamed",  # the text does not say what starts the period
    "window",  # it repeats: give ``window``
    "choice",  # the earlier or later of several events
    "blank",  # a number or date is left open in the text
    "conflict",  # the contract gives more than one answer
    "uncountable",  # the period cannot be counted
]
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

    @property
    def missing_code(self) -> MissingCode | None:
        """``missing`` as a fixed code. The wording of ``missing`` may change."""
        if self.missing is None:
            return None
        ours = re.sub(r'".*"', "", self.missing)  # without the contract's own words
        return next((code for words, code in _CODES if words in ours), "uncountable")

    @property
    def certain(self) -> bool:
        """Whether there is a date and the contract's own words settle it.

        The given events are taken as true. When this is ``False``, ``missing``
        or ``due.doubts`` says why.
        """
        return self.due is not None and not self.due.doubts


# Matched in order against the text of ``missing``.
_CODES: Final[tuple[tuple[str, MissingCode], ...]] = (
    ("need a datetime", "event_time"),
    ("time of day", "event_time"),
    ("event time does not exist", "event_time"),
    ("does not name the event", "event_unnamed"),
    ("window", "window"),
    ("several events", "choice"),
    ("alternative end", "choice"),
    ("alternative lengths", "choice"),
    ("more than once", "conflict"),
    ("more than one end", "conflict"),
    ("check both limits", "conflict"),
    ("ends before it begins", "conflict"),
    ("is blank", "blank"),
    ("is incomplete", "blank"),
    ("is not known", "event_date"),
    ("give a day for the full words", "event_date"),
    ("does not say when the term begins", "event_date"),
)
_NOT_IN_WINDOW: Final = "does not occur in the window"
_OUTSIDE_CALENDAR: Final = "the date is outside the supported calendar range"
_MEANING: Final[dict[tuple[str, str], Meaning]] = {
    ("after", "max"): "latest",
    ("after", "min"): "earliest",
    ("before", "min"): "latest",
    ("before", "max"): "earliest",
    ("after", "range"): "latest",
    ("before", "range"): "latest",
    ("by", "max"): "latest",
    ("by", "min"): "earliest",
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
# Words that add detail to an event without making it another one.
_DETAIL: Final = re.compile(
    r"\s*,?\s+(?:for|that|which|who|where|whether|at|on|in|into|as|under|until|via|through|within|without|unless|if|"
    r"properly|addressed|specified|described|set|given|made|referred|shall|will|(?!during\b)[a-z]{3,}ing)\b"
    r"(?!\s+(?:to\s+)?(?:occur|happen))",
)
# "the last day of the month in which the fifth anniversary of X falls"
_ENDS_PERIOD: Final = re.compile(
    r"\b(?:end|close|last\s+day)\s+of\s+the\s+(?:calendar\s+)?(?P<unit>month|quarter|year)\s+"
    r"(?:in|during|within)\s+which\s+(?:the\s+)?(?:date\s+(?:that\s+is\s+)?)?$",
    re.IGNORECASE,
)
_NEXT_OPEN_DAY: Final = re.compile(
    r"\b(?:first|next)\s+(?:business|working|banking|trading)\s+day\s+(?:that|which)\s+is\s+"
    r"(?:at\s+least|no(?:t)?\s+(?:less|fewer|earlier)\s+than)\s+$",
    re.IGNORECASE,
)
_OPENS: Final = re.compile(
    r"(?:the\s+)?(?:commencement|start|beginning|first\s+day)\b", re.IGNORECASE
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
    doubts: tuple[str, ...] = ()
    told: bool = False
    """Whether the caller gave this day."""


type _Days = tuple[list[_Day], str | None]
_UNKNOWN: Final = "the date of the event is not known"
_ALTERNATIVE_END: Final = "the contract gives an alternative end for the period"


def _instant(when: date) -> date:
    """Compare range ends by elapsed time, even when the same local hour occurs twice."""
    if (
        isinstance(when, datetime)
        and not isinstance(when.tzinfo, timezone)
        and when.utcoffset() is not None
    ):
        return when.astimezone(UTC)
    return when


@dataclass(frozen=True, slots=True)
class _Resolver:
    text: str
    found: TimeScan
    contract: ContractTime
    named_dates: Definitions[DefinedDate]
    named_periods: Definitions[DefinedPeriod]
    events: GivenEvents
    calendar: BusinessCalendar | None
    roll: Roll | None
    terms: tuple[TermRule, ...] = ()

    def _given(self, name: str, day: date | None, doubt: str | None = None) -> _Days:
        self.events.record(name)
        if day is None:
            return [], f'the event "{name}" was given more than once with different dates'
        step = f'"{name}" was given as {day.isoformat()}'
        return [_Day(day, (step,), doubts=(doubt,) if doubt else (), told=True)], None

    def event_dates(
        self, start: int, end: int, window: tuple[date, date] | None, depth: int = 0
    ) -> _Days:
        """Return the possible days of an event, or the reason there are none."""
        if depth > _MAX_DEPTH:
            return [], _UNKNOWN
        words = " ".join(self.text[start:end].split())
        if given := self.events.match(words, self.text, start, end):
            return self._given(*given)
        if event_type(words) == "choice":
            return [], "depends on which of several events comes first or last"
        for attempt in (self._counted, self._beside):
            if (days := attempt(start, end, window, depth)) is not None:
                return days
        partly = None
        for name, day in self.events.parts(words):
            for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", words, re.IGNORECASE):
                if _BEFORE_NAME.fullmatch(words[: match.start()]) and _AFTER_NAME.match(
                    words[match.end() :]
                ):
                    return self._given(name, day)
                partly = partly or name
        for look_up in (self._written, self._defined, self._term):
            if (days := look_up(start, end, window, depth)) is not None:
                return days
        if (more := self._goes_on(words)) is not None:
            return more
        cycle = _CYCLE.fullmatch(words)
        if cycle and not _NOT_CALENDAR.search(words):
            if window is None:
                return [], "repeats; give a window of dates to list each one"
            ends = [_Day(day) for day in _period_ends(cycle["unit"].lower(), *window)]
            return ends, None if ends else _NOT_IN_WINDOW
        if partly:
            return [], f'the event is more than "{partly}"; give a day for the full words'
        return [], _UNKNOWN

    def _goes_on(self, words: str) -> _Days | None:
        """Accept a given event when the contract only adds detail: "... for any reason"."""
        for name, day in self.events.parts(words):
            at = words.lower().find(name)
            tail = words[at + len(name) :]
            if at >= 0 and _BEFORE_NAME.fullmatch(words[:at]) and _DETAIL.match(tail):
                doubt = f'the contract adds "{tail.strip()[:120]}" to the event that was given'
                return self._given(name, day, doubt)
        return None

    def _counted(
        self, start: int, end: int, window: tuple[date, date] | None, depth: int
    ) -> _Days | None:
        """Read "the expiration of 60 days following receipt"."""
        lead = _LEAD.match(self.text, start)
        inner_start = lead.end() if lead else start
        for item in periods_at(self.found.periods, inner_start):
            if item.quantity.end <= end and item.link:
                return self._from_period(item, window, depth)
        return None

    def _from_period(self, item: PeriodItem, window: tuple[date, date] | None, depth: int) -> _Days:
        inner = self.period(item, window, depth + 1)
        days = [
            _Day(e.due.date, e.due.steps, e.due.assumptions, e.due.doubts) for e in inner if e.due
        ]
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
            if window:
                window = before_period_end(window, unit)
        elif match := _DAY_OF_NEXT.match(text, start, end):
            nth = 31 if match["nth"].lower() == "last" else int(read_count(match["nth"])[0] or 0)
            if not 1 <= nth <= 31:
                return None
            place = f"day {nth} of the next month" if nth < 31 else "the end of the next month"
            change = partial(_day_of_next_month, nth)
            if window:
                window = whole_months(window, -1)
        elif match := _DAY_BESIDE.match(text, start, end):
            sign = 1 if match["side"].lower() in ("after", "following") else -1
            place = "the day after" if sign > 0 else "the day before"
            change = partial(_move, sign)
            if window:
                window = shift_days(window, -sign)
        else:
            return None
        days, reason = self.event_dates(match.end(), end, window, depth + 1)
        moved = []
        for day in days:
            try:
                result = change(day.date)
            except (ValueError, OverflowError):
                reason = _OUTSIDE_CALENDAR
                continue
            step = f"{place} is {result.isoformat()}"
            moved.append(replace(day, date=result, steps=(*day.steps, step)))
        return moved, None if moved else reason

    def _written(
        self, start: int, end: int, _window: tuple[date, date] | None, _depth: int
    ) -> _Days | None:
        """Read a calendar date that is the whole event."""
        for mention in dates_starting(self.found.dates, start, start + 4):
            before, after = self.text[start : mention.start], self.text[mention.end : end]
            if (
                mention.end <= end
                and before.strip().lower() in ("", "the")
                and re.fullmatch(r"\W*", after)
            ):
                day = plain_date(mention.value) if mention.value else None
                if day is None:
                    return [], "the date is incomplete"
                return [_Day(day, (), (), _other_reading(mention, self.text))], None
        return None

    def _defined(
        self, start: int, end: int, window: tuple[date, date] | None, depth: int
    ) -> _Days | None:
        """Look up a term that the contract sets to a date."""
        words = " ".join(self.text[start:end].split())
        dates = self.named_dates.matching(words)
        periods = self.named_periods.matching(words)
        values = {plain_date(d.date) for d in dates}
        if len(values) + len(periods) > 1:
            return [], "the contract defines the term more than once"
        if periods:
            return self._from_period(periods[0].item, window, depth)
        if not dates:
            return self._this_date(words)
        if (day := plain_date(dates[0].date)) is None:
            return None
        step = f'the contract sets "{dates[0].term}" as {day.isoformat()}'
        position = dates[0].date_start
        mentions = dates_starting(self.found.dates, position, position)
        doubts = _other_reading(mentions[0], self.text) if mentions else ()
        return [_Day(day, (step,), (), doubts)], None

    def _this_date(self, words: str) -> _Days | None:
        """Read "the date hereof" as the date the contract is made as of."""
        own = self.contract.agreement_date
        if own is None or not (names_this_date(words) or _SIGNED.fullmatch(words)):
            return None
        day = plain_date(own.mention.value) if own.mention.value else None
        if day is None:
            return None
        doubts = _other_reading(own.mention, self.text)
        if _SIGNED.match(words):
            doubts = (*doubts, "the contract is taken to be signed on its date")
        if words.lower().removeprefix("the ").startswith("effective date"):
            doubts = (*doubts, "the effective date is taken to be the date of the contract")
        return [_Day(day, (f"the contract is dated {day.isoformat()}",), (), doubts)], None

    def _term(
        self, start: int, end: int, window: tuple[date, date] | None, depth: int
    ) -> _Days | None:
        """Work out the end of the contract's own term."""
        name = term_named(" ".join(self.text[start:end].split()))
        if name is None or not (rules := choose_terms(self.terms, name)):
            return None
        ends: dict[date, _Day] = {}
        reason: str | None = None
        for rule in rules:
            days, why = self._term_end(rule, window, depth)
            reason = reason or why
            for day in days:
                ends.setdefault(day.date, day)
        if len(ends) > 1:
            return [], "the contract gives more than one end for the term"
        return list(ends.values()), None if ends else (reason or _UNKNOWN)

    def _term_end(self, rule: TermRule, window: tuple[date, date] | None, depth: int) -> _Days:
        quote = " ".join(self.text[rule.start : rule.end].split())[:200]
        said = f'the contract sets the term: "{quote}"'
        no_change = "the term was not renewed, extended or ended early"
        if rule.ends_on and alternative_end(self.text, rule.ends_on):
            return [], _ALTERNATIVE_END
        length = duration(rule.period) if rule.period else None
        if rule.stated and rule.period and length:
            stated = self._written_bounds(rule.stated, rule.period, length)
            if isinstance(stated, str):
                return [], stated
            doubts = (*stated.doubts, no_change)
            return [_Day(stated.date, (said, *stated.steps), (), doubts)], None
        if rule.ends_on is not None and rule.ends_on.value is not None:
            fixed = plain_date(rule.ends_on.value)
            if fixed is None:
                return [], "the date on which the term ends is incomplete"
            doubts = (*_other_reading(rule.ends_on, self.text), no_change)
            return [_Day(fixed, (said, f"the term ends on {fixed.isoformat()}"), (), doubts)], None
        if length is None:
            return [], "the length of the term is blank"
        guessed: tuple[str, ...] = ()
        if rule.begins is None:
            starts = {plain_date(d.date) for d in self.contract.defined_dates if _is_start(d.term)}
            if not starts and (made := self.contract.agreement_date) and made.mention.value:
                starts = {plain_date(made.mention.value)}
            if len(starts) != 1 or (first := starts.pop()) is None:
                return [], "the contract does not say when the term begins"
            days, reason = [_Day(first)], None
            guessed = (f"the term is taken to begin on the effective date, {first.isoformat()}",)
        else:
            if window:
                if rule.day_before or not rule.to_anniversary:
                    window = shift_days(window, 1)
                window = event_window(window, length)
            days, reason = self.event_dates(*rule.begins, window, depth + 1)
            if not days and (not reason or "window" not in reason):
                words = " ".join(self.text[slice(*rule.begins)].split())[:120]
                reason = f'the term begins on "{words}", and that date is not known'
        found = []
        for day in days:
            try:
                last = count_from(day.date, length).date
                if rule.day_before or not rule.to_anniversary:
                    last -= timedelta(days=1)
            except (ValueError, OverflowError) as error:
                return [], str(error)
            doubts = (*day.doubts, *_quantity_notes(rule.period), *guessed, no_change)
            if not rule.to_anniversary:
                anniversary = last + timedelta(days=1)
                doubts = (
                    *doubts,
                    f"the term could also be read as ending on {anniversary.isoformat()}",
                )
            step = f"the term begins on {day.date.isoformat()} and ends on {last.isoformat()}"
            found.append(_Day(last, (*day.steps, said, step), day.notes, _unique(*doubts)))
        return found, reason

    def _roll_for(self, span: tuple[int, int], link: Link) -> tuple[Roll | None, tuple[str, ...]]:
        """Return the rule for days that are not business days, and where it comes from."""
        if self.roll is not None:
            return self.roll, ()
        trigger_end = link.trigger[1] if link.trigger else 0
        role = role_of(self.text, span, trigger_end, link.relation, link.limit)
        for rule in self.contract.rolls:
            if role == "survival" and rule.scope == "any":
                continue  # nothing has to be done on the last day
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
        blank = TimelineEntry(quantity.limit_start, end, trigger, meaning, None)
        if link.rule == "alternative-periods":
            return [replace(blank, missing="the text gives alternative lengths for the period")]
        if quantity.unresolved_from is not None:
            return [
                replace(
                    blank,
                    missing="check both limits of the period before counting the days",
                )
            ]
        if link.rule == "alternative-end":
            return [replace(blank, missing=_ALTERNATIVE_END)]
        if quantity.mixed:
            return [replace(blank, missing="the period adds units that cannot be counted as one")]
        length = duration(quantity)
        if length is None:
            return [replace(blank, missing="the length of the period is blank")]
        if link.trigger is None:
            return [replace(blank, missing="the text does not name the event")]
        if link.bounds:
            blank = replace(blank, end=link.bounds[1].end)
            stated = self._written_bounds(link, quantity, length)
            if isinstance(stated, str):
                return [replace(blank, missing=stated)]
            return [replace(blank, due=stated)]
        return self._dated(item, link, length, window, depth, blank)

    def _written_bounds(
        self, link: Link, quantity: Quantity, length: DurationValue
    ) -> DueDate | str:
        """Use the written end of a period and check it against the stated length."""
        assert link.bounds is not None  # noqa: S101  # both callers checked the dates
        first, last = link.bounds
        start = plain_date(first.value) if first.value else None
        end = plain_date(last.value) if last.value else None
        if end is None:
            return "the end date is incomplete"
        if start and end < start:
            return "the period ends before it begins"
        doubts = [
            *_quantity_notes(quantity),
            *_other_reading(first, self.text),
            *_other_reading(last, self.text),
        ]
        steps = [f"the stated end of the period is {end.isoformat()}"]
        if start is None:
            doubts.append("the start date is incomplete, so the length was not checked")
        else:
            steps.insert(0, f"the stated start is {start.isoformat()}")
            try:
                counted = count_from(start, length, include_event_day=link.inclusive).date
            except (ValueError, OverflowError) as error:
                doubts.append(f"the length could not be checked ({error})")
            else:
                if counted != end:
                    if not link.inclusive and (counted - end).days == 1:
                        steps.append("the stated end counts the first day of the period")
                    else:
                        doubts.append(
                            f"counting the stated length gives {counted.isoformat()}, "
                            f"but the written end date {end.isoformat()} was used"
                        )
                elif link.inclusive:
                    steps.append("the event's own day counts as day one")
        notes = tuple(doubts)
        return DueDate(end, tuple(steps), notes, notes)

    def _dated(
        self,
        item: PeriodItem,
        link: Link,
        length: DurationValue,
        window: Window | None,
        depth: int,
        blank: TimelineEntry,
    ) -> list[TimelineEntry]:
        """Count the period from each day of its event."""
        quantity, meaning = item.quantity, blank.meaning
        roll, quoted = self._roll_for((quantity.start, quantity.end), link)
        if link.relation == "before" or meaning == "earliest" or length.business:
            roll, quoted = None, ()  # moving these would shorten a notice period, or does nothing
        head = self.text[max(0, quantity.start - 110) : quantity.start]
        if (upward := _NEXT_OPEN_DAY.search(head)) and self.roll is None:
            roll, quoted = "next", (f'the contract asks for the "{" ".join(upward[0].split())}"',)
        calendar, doubts = self._calendar(quantity.term, needed=length.business or roll is not None)
        doubts = (*_quantity_notes(quantity), *doubts)
        if upward and calendar is None:
            doubts = (*doubts, _ONLY_WEEKENDS)
        bounds = _limits(quantity, length, (link.relation, meaning) in _GAPS)
        if isinstance(bounds, str):
            return [replace(blank, missing=bounds)]
        length, low, notes = bounds
        ends = _ENDS_PERIOD.search(head)
        if window:
            if ends:
                window = before_period_end(window, ends["unit"].lower())
            window = event_window(
                window,
                length,
                before=link.relation == "before",
                inclusive=link.inclusive,
                calendar=calendar,
                roll=roll,
                low=low,
                adjacent=_month_boundary(quantity, low=False),
                low_adjacent=_month_boundary(quantity, low=True),
            )
        assert link.trigger is not None  # noqa: S101  # checked by period()
        days, reason = self.event_dates(*link.trigger, window, depth)
        if not days:
            return [replace(blank, missing=reason or _UNKNOWN)]
        entries = []
        for given in days:
            try:
                day = self._deemed(given, link)
                if (
                    isinstance(given.date, datetime)
                    and not isinstance(day.date, datetime)
                    and length.unit in ("hour", "minute", "second")
                ):
                    raise ValueError(
                        f"the notice counts as given on {day.date.isoformat()}, "
                        "but periods in hours need a datetime on that day"
                    )
                due = self._count(day.date, length, item, calendar, roll)
                other = None
                if low:
                    # "60 to 30 days before": the longer period gives the earlier day.
                    other = self._count(day.date, low, item, calendar, None, low=True)
                    if _instant(other.date) > _instant(due.date):
                        due, other = other, due
            except (ValueError, OverflowError) as error:
                entries.append(replace(blank, missing=str(error)))
                continue
            moved = quoted if any("so move to" in step for step in due.steps) else ()
            unsure = [*day.doubts, *doubts, *due.doubts]
            if _ends_early(self.text, link, length) and other is None and due.date.toordinal() > 1:
                sooner = (due.date - timedelta(days=1)).isoformat()
                unsure.append(f"if the first day counts, the period ends on {sooner}")
            due = replace(
                due,
                steps=(*day.steps, *due.steps, *moved),
                assumptions=_unique(*unsure, *day.notes, *notes, *due.assumptions),
                doubts=_unique(*unsure),
            )
            if ends:
                last = _period_end(ends["unit"].lower(), due.date)
                step = f"the end of that {ends['unit'].lower()} is {last.isoformat()}"
                due = replace(due, date=last, steps=(*due.steps, step))
            entries.append(replace(blank, due=due, window_start=other))
        return entries

    def _deemed(self, day: _Day, link: Link) -> _Day:
        """Move a notice that arrived on a closed day, when the contract says so."""
        if link.trigger is None or link.relation != "after" or not day.told:
            return day
        trigger = self.text[slice(*link.trigger)]
        arrives = _NOTIFIES.search(trigger) or (
            event_type(trigger) in ("receipt", "notice") and _NOTICE_WORD.search(trigger)
        )
        if arrives and not _RECEIVED.search(trigger) and self.contract.deemed_receipts:
            clause = self.contract.deemed_receipts[0]
            quote = " ".join(self.text[clause.start : clause.end].split())[:160]
            unsure = (
                f'a notice that was sent counts as given later (such as "{quote}"); give that day'
            )
            day = replace(day, doubts=(*day.doubts, unsure))
        if self.roll is not None:
            return day
        rule = next((r for r in self.contract.rolls if r.scope == "notice"), None)
        if not arrives or rule is None or rule.subject is not None:
            return day
        calendar, notes = self._calendar(None, needed=True)
        used = calendar or get_calendar("WEEKENDS")
        when = day.date
        if used.is_business_day(when):
            return day
        moved = roll_date(when, rule.roll, used)
        quote = " ".join(self.text[rule.start : rule.end].split())[:160]
        step = (
            f"{when.isoformat()} is not a business day, so the notice counts as given on "
            f'{moved.isoformat()}: "{quote}"'
        )
        doubt = "the contract's rule for notices that arrive on a closed day is taken to apply"
        return replace(
            day, date=moved, steps=(*day.steps, step), doubts=(*day.doubts, *notes, doubt)
        )

    def _count(
        self,
        day: date,
        length: DurationValue,
        item: PeriodItem,
        calendar: BusinessCalendar | None,
        roll: Roll | None,
        *,
        low: bool = False,
    ) -> DueDate:
        assert item.link is not None  # noqa: S101  # callers have checked
        return count_limit(
            day,
            length,
            "before" if item.link.relation == "before" else "after",
            calendar=calendar,
            roll=roll,
            include_event_day=item.link.inclusive,
            adjacent=_month_boundary(item.quantity, low=low),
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

    def _at_time(self, start: int, end: int, clock: tuple[int, int]) -> _Days:
        """Resolve a fixed date and clock together, never dropping a zone."""
        stated = [d for d in dates_starting(self.found.dates, start, end) if d.end <= end]
        if len(stated) != 1:
            return [], _UNKNOWN
        mention = stated[0]
        if max(mention.end, clock[1]) < end:
            return [], _UNKNOWN
        day = plain_date(mention.value) if mention.value else None
        if day is None:
            return [], "the date is incomplete"
        when = read_clock(self.text[slice(*clock)])
        if when is None:
            return [], "check the time of day and its time zone"
        doubts = _other_reading(mention, self.text)
        if when.tzinfo is None:
            doubts = (*doubts, "the time of day has no time zone")
        return [_Day(datetime.combine(day, when), doubts=doubts)], None

    def cue(self, item: CueItem, window: tuple[date, date] | None) -> list[TimelineEntry]:
        if item.link.limit == "prompt" or item.link.trigger is None:
            return []
        trigger = " ".join(self.text[slice(*item.link.trigger)].split())
        meaning = _MEANING.get((item.link.relation, item.link.limit), "on")
        blank = TimelineEntry(item.start, item.link.trigger[1], trigger, meaning, None)
        if item.link.rule == "alternative-date":
            return [replace(blank, missing="the contract gives an alternative end date")]
        roll, quoted = self._roll_for((item.start, item.end), item.link)
        calendar, notes = self._calendar(None, needed=roll is not None)
        if window:
            window = before_roll(window, roll, calendar)
            if item.link.rule == "before-date":
                window = shift_days(window, 1)
        if item.link.clock:
            if item.link.rule == "before-date":
                return [
                    replace(blank, missing="the limit is strictly before the stated time of day")
                ]
            days, reason = self._at_time(*item.link.trigger, item.link.clock)
        else:
            days, reason = self.event_dates(*item.link.trigger, window)
        if not days:
            return [replace(blank, missing=reason or _UNKNOWN)]
        used = calendar or get_calendar("WEEKENDS")
        entries = []
        for event in days:
            try:
                day = _day_before(event) if item.link.rule == "before-date" else event
            except OverflowError:
                entries.append(replace(blank, missing=_OUTSIDE_CALENDAR))
                continue
            due, steps, extra, unsure = day.date, day.steps, day.notes, day.doubts
            if not used.is_business_day(due):
                if roll is None:
                    note = f"{due.isoformat()} is not a business day, and no rule moves it"
                    extra = (*extra, note)
                else:
                    try:
                        moved = roll_date(due, roll, used)
                        if item.link.clock and isinstance(due, datetime):
                            moved = datetime.combine(moved, due.timetz())
                    except (ValueError, OverflowError) as error:
                        entries.append(replace(blank, missing=str(error)))
                        continue
                    step = (
                        f"{due.isoformat()} is not a business day, so move to {moved.isoformat()}"
                    )
                    steps, due = (*steps, step, *quoted), moved
                    unsure = (*unsure, *notes, *unknown_years(used, due))
            when = {"latest": "due by", "earliest": "not before", "on": "due on"}[meaning]
            steps = (*steps, f"{when} {due.isoformat()}")
            entries.append(
                replace(blank, due=DueDate(due, steps, _unique(*unsure, *extra), _unique(*unsure)))
            )
        return entries


_ONLY_WEEKENDS: Final = "no holiday calendar was given, so only weekends are skipped"
_RECEIVED: Final = re.compile(r"\brecei(?:pt|v)", re.IGNORECASE)
_SIGNED: Final = re.compile(
    r"(?:the\s+)?(?:date\s+of\s+)?(?:the\s+)?(?:execution|signing|signature)(?:\s+date)?\s+(?:hereof|of\s+this\s+\w+)",
    re.IGNORECASE,
)
_NOTIFIES: Final = re.compile(r"\bnotif(?:y|ies|ied|ying)\b", re.IGNORECASE)
_NOTICE_WORD: Final = re.compile(r"\bnoti(?:ce|f)", re.IGNORECASE)


def _ends_early(text: str, link: Link, length: DurationValue) -> bool:
    """Return whether "the 12 months following the commencement" may include the first day."""
    return (
        link.trigger is not None
        and link.relation == "after"
        and link.limit == "exact"
        and not link.inclusive
        and length.unit in ("month", "quarter", "year")
        and _OPENS.match(text, link.trigger[0]) is not None
    )


def _is_start(term: str) -> bool:
    return term.lower() in ("effective date", "commencement date", "start date")


# Periods that must lie fully between two events, by relation and meaning.
_GAPS: Final = frozenset([("before", "latest"), ("before", "on"), ("after", "earliest")])


def _month_boundary(quantity: Quantity, *, low: bool) -> int:
    """Move to the adjacent day only after counting a whole number of months."""
    if quantity.unit not in ("month", "quarter", "year"):
        return 0
    if low or (quantity.low is None and quantity.lower_open):
        return int(quantity.lower_open)
    return -int(quantity.upper_open)


def _limits(
    quantity: Quantity, length: DurationValue, gap: bool
) -> tuple[DurationValue, DurationValue | None, tuple[str, ...]] | str:
    """Move strict limits inward by a day and count both endpoints of a clear-day window."""
    low = duration(quantity, quantity.low) if quantity.low is not None else None
    strict = quantity.lower_open or quantity.upper_open
    clear = quantity.clear and (gap or low is not None or strict)
    if not clear and not strict:
        return length, low, ()
    if length.unit in ("month", "quarter", "year"):
        if (low and length.count == low.count) or (not length.count and quantity.upper_open):
            return "check both limits of the period, which leave no whole day"
        return length, low, ()
    if length.unit not in ("day", "week"):
        return "the strict limit cannot be expressed in whole days"
    notes = []
    if clear:
        notes.append("clear days leave out both end days, so one day is added")
    if strict:
        notes.append("a strict bound excludes the day at the stated distance")
    factor = 7 if length.unit == "week" else 1
    with localcontext() as context:
        context.prec = max(context.prec, quantity.end - quantity.start + 4)
        high = length.count * factor + int(clear) - int(quantity.upper_open)
        if low:
            low = replace(
                low, unit="day", count=low.count * factor + int(clear) + int(quantity.lower_open)
            )
        elif quantity.lower_open:
            high += 1
        if high < 0 or (low and high < low.count):
            return "check both limits of the period, which leave no whole day"
        length = replace(length, unit="day", count=high)
    return length, low, tuple(notes)


def _day_before(day: _Day) -> _Day:
    last = day.date - timedelta(days=1)
    return replace(day, date=last, steps=(*day.steps, f"the day before is {last.isoformat()}"))


def _unique(*notes: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(notes))


def _quantity_notes(quantity: Quantity | None) -> tuple[str, ...]:
    if quantity is None or quantity.conflict is None:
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
    return monthrange(year, month)[1]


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
            such as ``{"receipt of the invoice": date(2026, 5, 1)}``. For
            hourly limits supply a ``datetime`` with or without a UTC offset. A day
            also applies with the usual words around it ("the date of the
            Buyer's receipt of the invoice"), but not to another event that
            mentions it ("the month in which the invoice is received").
        calendar: Which days are business days. The contract's own definition
            is used when this is left out, and weekends only when it has none.
        roll: What happens to due dates that are not business days. The
            contract's own clause is used when this is left out.
        window: First and last due date to list for deadlines that repeat.
            A datetime endpoint uses its local calendar date. The
            event may lie outside: "10 days after the end of each month" is due
            on 10 February in a window that starts on 1 February.
        day_first: Whether 03/04/2020 is 3 April. Only used when no other date
            in the contract shows the order.

    Returns:
        One entry per deadline, or one per occurrence when it repeats. An entry
        without a date says what is missing.
    """
    entries, _ = timeline_with_unmatched(
        text, events, calendar=calendar, roll=roll, window=window, day_first=day_first
    )
    return entries


def timeline_with_unmatched(
    text: str,
    events: Mapping[str, date] | None = None,
    *,
    calendar: BusinessCalendar | None = None,
    roll: Roll | None = None,
    window: tuple[date, date] | None = None,
    day_first: bool = False,
) -> tuple[tuple[TimelineEntry, ...], tuple[str, ...]]:
    """Return the timeline and any supplied event names it did not match.

    A match need not give a due date. Two names can give conflicting dates
    for one event, or an hourly period may still need the time of day.
    """
    check_roll(roll)
    if window is not None:
        if len(window) != 2:
            raise ValueError("a window needs a first day and a last day")
        if any(not isinstance(day, date) for day in window):
            raise TypeError("window endpoints must be dates or datetimes")
        window = _local_day(window[0]), _local_day(window[1])
        if window[0] > window[1]:
            raise ValueError("the window ends before it begins")
    short = shorten(text)
    text = short.text
    found = scan(text, day_first=day_first)
    contract = read_contract_time(text, found.dates, found.periods)
    resolver = _Resolver(
        text,
        found,
        contract,
        Definitions(contract.defined_dates),
        Definitions(contract.defined_periods),
        GivenEvents(events or {}),
        calendar,
        roll,
        find_terms(text, found.periods, found.dates),
    )
    entries = [
        entry
        for item in found.periods
        if not contract.in_roll(item.quantity.start)
        for entry in _in_window(window, partial(resolver.period, item))
    ]
    entries += [
        entry for item in found.cues for entry in _in_window(window, partial(resolver.cue, item))
    ]
    entries = [replace(e, start=short.start(e.start), end=short.end(e.end)) for e in entries]
    ordered = tuple(sorted(entries, key=lambda e: (e.start, _day(e))))
    return ordered, resolver.events.unmatched()


def _in_window(
    window: tuple[date, date] | None,
    resolve: Callable[[tuple[date, date] | None], list[TimelineEntry]],
) -> list[TimelineEntry]:
    """Return the entries of one deadline. Of one that repeats, those due in the window."""
    entries = resolve(None)
    if window is None or not any(entry.missing_code == "window" for entry in entries):
        return entries
    try:
        found = resolve(window)
    except (OverflowError, ValueError) as error:
        return [replace(entries[0], missing=str(error))]
    due = [e for e in found if e.due and window[0] <= _local_day(e.due.date) <= window[1]]
    if due:
        return due
    if found and all(entry.due is None for entry in found):
        return found[:1]
    return [replace(entries[0], missing=_NOT_IN_WINDOW)]


def _local_day(day: date) -> date:
    return day.date() if isinstance(day, datetime) else day


def _day(entry: TimelineEntry) -> str:
    if entry.due is None:
        return ""
    return _local_day(entry.due.date).isoformat()
