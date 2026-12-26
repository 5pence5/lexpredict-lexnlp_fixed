"""Work back from a requested range of due dates to the events that can produce them.

These are candidate dates. Counting forward and checking the final result still decides
which deadlines belong in the report. Several events can give the same due date, for
example at the end of February or across a long holiday.
"""

from __future__ import annotations

from calendar import monthrange
from datetime import date

from lexnext.core.values import DurationValue

from .calendars import BusinessCalendar, get_calendar
from .compute import calendar_count
from .contract import Roll

type Window = tuple[date, date]


def _day(ordinal: int) -> date:
    return date.fromordinal(max(1, min(ordinal, date.max.toordinal())))


def shift_days(window: Window, days: int) -> Window:
    """Shift the two endpoints without leaving the supported calendar."""
    first, last = window
    return _day(first.toordinal() + days), _day(last.toordinal() + days)


def whole_months(window: Window, months: int) -> Window:
    """Move by whole months, allowing every day that may have been clipped at month end."""

    def month(day: date) -> tuple[int, int]:
        index = (day.year - 1) * 12 + day.month - 1 + months
        year, offset = divmod(max(0, min(index, date.max.year * 12 - 1)), 12)
        return year + 1, offset + 1

    year, end = month(window[1])
    return date(*month(window[0]), 1), date(year, end, monthrange(year, end)[1])


def before_period_end(window: Window, unit: str) -> Window:
    """Include the start of the first month, quarter or year whose end might be due."""
    first, last = window
    step = {"month": 1, "quarter": 3, "year": 12}[unit]
    month = (first.month - 1) // step * step + 1
    return date(first.year, month, 1), last


def _business_day(calendar: BusinessCalendar, day: date, offset: int) -> date:
    try:
        return calendar.add_business_days(day, offset)
    except OverflowError:
        return date.min if offset < 0 else date.max


def before_roll(window: Window, roll: Roll | None, calendar: BusinessCalendar | None) -> Window:
    """Include closed days that can roll into the window from either side."""
    if roll is None:
        return window
    first, last = window
    used = calendar or get_calendar("WEEKENDS")
    if roll in {"next", "modified_next"}:
        first = _business_day(used, first, -1)
    if roll in {"previous", "modified_next"}:
        last = _business_day(used, last, 1)
    return first, last


def event_window(
    window: Window,
    length: DurationValue,
    *,
    before: bool = False,
    inclusive: bool = False,
    calendar: BusinessCalendar | None = None,
    roll: Roll | None = None,
    low: DurationValue | None = None,
    adjacent: int = 0,
    low_adjacent: int = 0,
) -> Window:
    """Return a range containing all event days that can give a due date in ``window``."""
    dates = before_roll(window, roll, calendar)
    if adjacent:
        dates = shift_days(dates, adjacent if before else -adjacent)
    first, last = _events(dates, length, before, inclusive, calendar)
    if low:
        # A range is due at the later endpoint. Either count can enter the
        # window first, but neither can pass its end.
        if low_adjacent:
            window = shift_days(window, low_adjacent if before else -low_adjacent)
        a, b = _events(window, low, before, inclusive, calendar)
        return min(first, a), min(last, b)
    return first, last


def _events(
    window: Window,
    length: DurationValue,
    before: bool,
    inclusive: bool,
    calendar: BusinessCalendar | None,
) -> Window:
    if length.unit in {"hour", "minute", "second"}:
        return window  # the forward count needs a time of day
    n, unit = calendar_count(length)
    if not n:
        return window
    if n < 0:
        n, before = -n, not before
    if unit in {"quarter", "year"}:
        n *= 3 if unit == "quarter" else 12
        unit = "month"
    sign = 1 if before else -1
    if length.business:
        # When the due date is a working day, several preceding closed days can
        # start the same count. The two adjacent working days bound all of them,
        # whether or not the event's own day counts.
        used = calendar or get_calendar("WEEKENDS")
        start, end = (n - 1, n) if before else (-n, 1 - n)
        return _business_day(used, window[0], start), _business_day(used, window[1], end)
    if inclusive:
        window = shift_days(window, -sign)
    if unit == "month":
        return whole_months(window, sign * n)
    if unit in {"day", "week"}:
        return shift_days(window, sign * n * (7 if unit == "week" else 1))
    return window
