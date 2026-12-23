"""Working out due dates.

The counting rules are the common ones for contracts in English:

* The day of the event does not count, unless the text includes it ("from and
  including", "beginning on"). See New York General Construction Law s.20.
* Months run to the same day of the later month, or to its last day when there
  is no such day. See New York General Construction Law s.30.
* Business days are counted on a calendar the caller or the contract chooses.

A contract, a court or a statute can say otherwise, so every result lists the
steps taken and what was assumed. This is arithmetic and not legal advice.
"""

from __future__ import annotations

import calendar as _calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Final, Literal

from lexnext.core.values import DurationValue

from .calendars import BusinessCalendar, get_calendar
from .contract import Roll

type Direction = Literal["after", "before"]
_MONTHS: Final = {"month": 1, "quarter": 3, "year": 12}


@dataclass(frozen=True, slots=True)
class DueDate:
    """A calculated date, how it was reached, and what was assumed."""

    date: date
    """A ``datetime`` when the period is counted in hours."""
    steps: tuple[str, ...]
    assumptions: tuple[str, ...]
    """Everything that was taken for granted."""
    doubts: tuple[str, ...] = ()
    """The assumptions that may be wrong for this contract, so that the date may be too."""


def add_months(start: date, months: int) -> date:
    """Return the same day in a later or earlier month, or that month's last day."""
    index = start.year * 12 + start.month - 1 + months
    year, month = divmod(index, 12)
    day = min(start.day, _calendar.monthrange(year, month + 1)[1])
    return start.replace(year=year, month=month + 1, day=day)


def roll_date(day: date, roll: Roll, calendar: BusinessCalendar) -> date:
    """Move a date that is not a business day, as the contract's clause says."""
    if roll == "previous":
        return calendar.previous_business_day(day)
    moved = calendar.next_business_day(day)
    if roll == "modified_next" and moved.month != day.month:
        return calendar.previous_business_day(day)
    return moved


def _whole(count: Decimal, unit: str) -> int:
    if count != count.to_integral_value():
        raise ValueError(f"cannot count {count} {unit}s without a rule for part of a {unit}")
    return int(count)


def _count_clock_time(event: date, period: DurationValue, sign: int) -> DueDate:
    unit = period.unit
    if not isinstance(event, datetime):
        raise ValueError("periods in hours need a datetime")
    if period.business:
        raise ValueError("business hours need opening times, which a calendar does not have")
    seconds = {"hour": 3600, "minute": 60, "second": 1}[unit]
    result = event + timedelta(seconds=float(period.count * seconds)) * sign
    step = f"{'add' if sign > 0 else 'subtract'} {period.count} {unit}s"
    return DueDate(result, (f"start from {event.isoformat()}", step), ())


def count_from(
    event: date,
    period: DurationValue,
    direction: Direction = "after",
    *,
    calendar: BusinessCalendar | None = None,
    roll: Roll | None = None,
    include_event_day: bool = False,
) -> DueDate:
    """Count a period from the day of an event.

    Args:
        event: The day of the event. A ``datetime`` is needed for hours.
        period: The period, in the unit the contract uses.
        direction: Whether to count forward or back.
        calendar: Which days are business days. Weekends only when left out.
        roll: What the contract says about dates that are not business days.
        include_event_day: Whether the event's own day is day one.

    Returns:
        The last day of the period when counting forward. The day that lies the
        full period before the event when counting back.

    Raises:
        ValueError: For part of a day or month, or for hours without a time.
    """
    sign = 1 if direction == "after" else -1
    steps: list[str] = [f"start from {event.isoformat()}"]
    assumptions: list[str] = []
    doubts: list[str] = []
    used = calendar or get_calendar("WEEKENDS")
    unit = period.unit
    result: date
    if unit in ("hour", "minute", "second"):
        return _count_clock_time(event, period, sign)
    if isinstance(event, datetime):
        event = event.date()
        assumptions.append("the time of day of the event was ignored")
    amount = period.count
    if unit in ("quarter", "year") and amount != amount.to_integral_value():
        amount, unit = amount * _MONTHS[unit], "month"  # two and a half years are 30 months
    count = _whole(amount, unit)
    if period.business:
        if unit != "day":
            raise ValueError("only days can be business days")
        if calendar is None:
            doubts.append("no holiday calendar was given, so only weekends are skipped")
        first = include_event_day and used.is_business_day(event)
        result = used.add_business_days(event, sign * (count - first)) if count > first else event
        steps.append(f"{'add' if sign > 0 else 'subtract'} {count} business days ({used.code})")
        if first:
            steps.append("the event's own day counts as day one")
    else:
        if unit in _MONTHS:
            result = add_months(event, sign * count * _MONTHS[unit])
        else:
            result = event + timedelta(days=sign * count * (7 if unit == "week" else 1))
        steps.append(
            f"{'add' if sign > 0 else 'subtract'} {count} {unit}{'s' if count != 1 else ''}"
        )
        if include_event_day and count:
            result -= timedelta(days=sign)
            steps.append("the event's own day counts as day one")
    if not include_event_day:
        assumptions.append("the day of the event is not counted")
    if roll is not None and not used.is_business_day(result):
        moved = roll_date(result, roll, used)
        steps.append(f"{result.isoformat()} is not a business day, so move to {moved.isoformat()}")
        result = moved
    elif roll is None and not period.business and not used.is_business_day(result):
        assumptions.append(f"{result.isoformat()} is not a business day, and no rule moves it")
    if period.business or roll is not None:
        doubts.extend(unknown_years(used, event, result))
    return DueDate(result, tuple(steps), (*doubts, *assumptions), tuple(doubts))


def unknown_years(calendar: BusinessCalendar, *days: date) -> tuple[str, ...]:
    """Return a note when a day lies outside the years whose holidays are known."""
    if calendar.known is None:
        return ()
    first, last = calendar.known
    if all(first <= day.year <= last for day in days):
        return ()
    return (f"the holidays of {calendar.code} are only known for {first} to {last}",)
