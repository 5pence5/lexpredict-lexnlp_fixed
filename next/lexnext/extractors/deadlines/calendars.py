"""Business-day calendars for contract deadlines.

Holidays are computed from rules, so any year works, but the rules are checked for 1995-2040 only.
Earlier years apply the modern rules back in time (with the start years given below), and later
years cannot know about future one-off closures. A parties' definition of "Business Day" always
prevails: use ``from_dates`` or ``joint`` for it.

>>> from datetime import date
>>> new_york_and_london = joint(get_calendar("US-NY"), get_calendar("GB-ENG"))
>>> new_york_and_london.add_business_days(date(2024, 12, 24), 1)
datetime.date(2024, 12, 27)
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from calendar import isleap
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import MAXYEAR, MINYEAR, date, datetime, timedelta
from functools import cache, partial
from typing import Protocol

__all__ = [
    "BusinessCalendar",
    "HolidayLookup",
    "UnknownCalendarError",
    "available_calendars",
    "from_dates",
    "from_holidays_package",
    "get_calendar",
    "joint",
]

type _Entries = list[tuple[date, str]]
type _Rule = Callable[[int], _Entries]

MON, TUE, WED, THU, FRI, SAT, SUN = range(7)
SATURDAY_SUNDAY: frozenset[int] = frozenset({SAT, SUN})

_ONE_DAY = timedelta(days=1)
_MAX_CLOSED_RUN = 366  # Longer closed runs mean a broken calendar, not a long holiday.


_MAX_COUNT = 10_000


def _no_holidays(_year: int) -> _Entries:
    return []


@cache
def _working_weekdays(weekend: frozenset[int], weekday: int, leap: bool) -> tuple[int, ...]:
    """Zero-based days of the year before holidays are taken out."""
    return tuple(i for i in range(365 + leap) if (weekday + i) % 7 not in weekend)


class UnknownCalendarError(LookupError):
    """No built-in calendar has the requested code."""


class HolidayLookup(Protocol):
    """The part of ``holidays.HolidayBase`` that is needed to wrap it."""

    def __contains__(self, key: date, /) -> bool: ...

    def get(self, key: date, /) -> str | None:
        """Return the name of the holiday on ``key``, or None."""


@dataclass(frozen=True)
class BusinessCalendar:
    """Weekend days (Monday is 0) and holidays that together decide which days are business days."""

    code: str
    description: str
    weekend: frozenset[int] = SATURDAY_SUNDAY
    _rule: _Rule = field(default=_no_holidays, repr=False)
    known: tuple[int, int] | None = None
    """First and last year for which the holidays are known. ``None`` when there is no limit."""
    _by_observed_year: bool = field(default=False, repr=False, kw_only=True)
    _cache: dict[int, dict[date, str]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _open: dict[int, tuple[int, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        weekend = frozenset(self.weekend)
        if any(
            isinstance(day, bool) or not isinstance(day, int) or not 0 <= day <= 6
            for day in weekend
        ):
            raise ValueError(
                f"weekend days must be integers from 0 (Monday) to 6 (Sunday), "
                f"got {set(self.weekend)}"
            )
        if len(weekend) == 7:
            raise ValueError("a calendar needs at least one weekday that is not a weekend day")
        object.__setattr__(self, "weekend", weekend)

    def holidays(self, year: int) -> dict[date, str]:
        """Return the holidays dated in ``year``, in date order.

        A holiday that falls on a weekend is listed on its own date and, if it moves, also on the
        day observed.
        """
        return dict(self._holidays(year))

    def holiday_name(self, d: date) -> str | None:
        """Return the holiday name for ``d``, or None (also on an ordinary weekend day)."""
        d = _plain_date(d)
        return self._holidays(d.year).get(d)

    def is_business_day(self, d: date) -> bool:
        """Return whether ``d`` is neither a weekend day nor a holiday."""
        d = _plain_date(d)
        return d.weekday() not in self.weekend and d not in self._holidays(d.year)

    def next_business_day(self, d: date, *, include_start: bool = True) -> date:
        """Return the first business day on or after ``d``.

        Without ``include_start``, the day must be strictly after ``d``.
        """
        return self._roll(d, _ONE_DAY, include_start)

    def previous_business_day(self, d: date, *, include_start: bool = True) -> date:
        """Return the last business day on or before ``d``.

        Without ``include_start``, the day must be strictly before ``d``.
        """
        return self._roll(d, -_ONE_DAY, include_start)

    def add_business_days(self, d: date, n: int) -> date:
        """Return the ``n``-th business day strictly after ``d``.

        When ``n`` is negative, it is the business day strictly before ``d`` instead.

        ``n == 0`` returns ``d`` unchanged, even when it is not a business day.
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError("the number of business days must be an integer")
        if abs(n) > _MAX_COUNT:
            raise ValueError(f"cannot count more than {_MAX_COUNT} business days")
        d = _plain_date(d)
        if not n:
            return d
        if abs(n) == 1:
            return self._roll(d, _ONE_DAY if n > 0 else -_ONE_DAY, include_start=False)

        # Skip complete years, but still check the gap between successive open
        # days across New Year. A whole year can be closed on a custom calendar.
        step, left, year = (1 if n > 0 else -1), abs(n), d.year
        previous = d.toordinal()
        while MINYEAR <= year <= MAXYEAR:
            start = date(year, 1, 1).toordinal()
            opened = self._open_days(year)
            offset = previous - start
            if step > 0:
                first = bisect_right(opened, offset)
                available = len(opened) - first
            else:
                first = bisect_left(opened, offset) - 1
                available = first + 1
            if available:
                if abs(start + opened[first] - previous) > _MAX_CLOSED_RUN:
                    raise self._closed(date.fromordinal(previous))
                if left <= available:
                    return date.fromordinal(start + opened[first + step * (left - 1)])
                left -= available
                previous = start + (opened[-1] if step > 0 else opened[0])
            edge = start + 364 + isleap(year) if step > 0 else start
            if abs(edge - previous) >= _MAX_CLOSED_RUN:
                raise self._closed(date.fromordinal(previous))
            year += step
        raise OverflowError("date value out of range")

    def business_days_between(self, a: date, b: date) -> int:
        """Count the business days in ``(a, b]``.

        If ``b < a`` the result is ``-business_days_between(b, a)``.
        """
        a, b = _plain_date(a), _plain_date(b)
        if b < a:
            return -self.business_days_between(b, a)
        if a == b:
            return 0
        first, last = a.toordinal(), b.toordinal()
        total = 0
        for year in range(a.year, b.year + 1):
            start = date(year, 1, 1).toordinal()
            opened = self._open_days(year)
            total += bisect_right(opened, last - start) - bisect_right(opened, first - start)
        return total

    def _open_days(self, year: int) -> tuple[int, ...]:
        if (days := self._open.get(year)) is None:
            start = date(year, 1, 1)
            days = _working_weekdays(self.weekend, start.weekday(), isleap(year))
            holidays = {day.toordinal() - start.toordinal() for day in self._holidays(year)}
            if holidays:
                days = tuple(i for i in days if i not in holidays)
            self._open[year] = days
        return days

    def _roll(self, d: date, step: timedelta, include_start: bool) -> date:
        start = _plain_date(d)
        d = start if include_start else start + step
        for _ in range(_MAX_CLOSED_RUN):
            if self.is_business_day(d):
                return d
            d += step
        raise self._closed(start)

    def _closed(self, start: date) -> ValueError:
        return ValueError(
            f"calendar {self.code!r} has no business day within {_MAX_CLOSED_RUN} days of {start}"
        )

    def _holidays(self, year: int) -> dict[date, str]:
        if (cached := self._cache.get(year)) is not None:
            return cached
        names: dict[date, list[str]] = {}
        # The observed day can lie in the previous year:
        # New Year's Day 2022 was observed on 31 December 2021.
        # An explicit date list already includes the observed day in its own year.
        for rule_year in (year,) if self._by_observed_year else (year, year + 1):
            if not MINYEAR <= rule_year <= MAXYEAR:
                continue
            for day, name in self._rule(rule_year):
                if day.year == year and name not in names.setdefault(day, []):
                    names[day].append(name)
        result = {day: "; ".join(names[day]) for day in sorted(names)}
        self._cache[year] = result
        return result


def joint(*calendars: BusinessCalendar) -> BusinessCalendar:
    """Return a calendar that is open only when all ``calendars`` are.

    This is what "New York and London business days" means.
    """
    if not calendars:
        raise ValueError("joint() needs at least one calendar")

    def rule(year: int) -> _Entries:
        return [entry for calendar in calendars for entry in calendar.holidays(year).items()]

    return BusinessCalendar(
        code="+".join(calendar.code for calendar in calendars),
        description="Open when all are open: "
        + "; ".join(calendar.description for calendar in calendars),
        weekend=frozenset[int]().union(*(calendar.weekend for calendar in calendars)),
        _rule=rule,
        known=_shared_years(calendars),
        _by_observed_year=True,
    )


def _shared_years(calendars: Iterable[BusinessCalendar]) -> tuple[int, int] | None:
    limits = [calendar.known for calendar in calendars if calendar.known is not None]
    if not limits:
        return None
    return max(first for first, _ in limits), min(last for _, last in limits)


def from_dates(
    code: str, dates: Iterable[date] | Mapping[date, str], weekend: Iterable[int] = SATURDAY_SUNDAY
) -> BusinessCalendar:
    """Return a calendar from an explicit list of holidays, or from a mapping of dates to names.

    Years that the list does not cover have no holidays.
    """
    named = dates.items() if isinstance(dates, Mapping) else ((day, "Holiday") for day in dates)
    by_year: dict[int, _Entries] = {}
    for day, name in named:
        by_year.setdefault(day.year, []).append((_plain_date(day), name))
    return BusinessCalendar(
        code,
        f"User-supplied holidays ({code})",
        frozenset(weekend),
        lambda y: by_year.get(y, []),
        (min(by_year), max(by_year)) if by_year else None,
        _by_observed_year=True,
    )


def from_holidays_package(
    obj: HolidayLookup, code: str, weekend: Iterable[int] = SATURDAY_SUNDAY
) -> BusinessCalendar:
    """Wrap an object that supports ``date in obj`` and ``obj.get(date)``.

    An example is ``holidays.country_holidays("FR")``.

    Each year is read once, on first use. The weekend is not taken from ``obj``.
    """

    def rule(year: int) -> _Entries:
        first = date(year, 1, 1)
        days = (first + timedelta(days=i) for i in range((date(year, 12, 31) - first).days + 1))
        return [(day, obj.get(day) or "Holiday") for day in days if day in obj]

    return BusinessCalendar(
        code,
        f"Holidays from an external object ({code})",
        frozenset(weekend),
        rule,
        _by_observed_year=True,
    )


def get_calendar(code: str) -> BusinessCalendar:
    """Return a built-in calendar by its code (case-insensitive)."""
    try:
        return _BUILT_IN[code.strip().upper()]
    except KeyError:
        known = ", ".join(_BUILT_IN)
        raise UnknownCalendarError(
            f"unknown calendar code {code!r}; available codes: {known}"
        ) from None


def available_calendars() -> tuple[str, ...]:
    """Return the codes that ``get_calendar`` accepts."""
    return tuple(_BUILT_IN)


# --- Date helpers ---------------------------------------------------------------------------------


def _plain_date(d: date) -> date:
    """Drop the time of a ``datetime``, which would never equal a ``date``."""
    return d.date() if isinstance(d, datetime) else d


def _easter(year: int) -> date:
    """Return Easter Sunday in the Gregorian calendar (Meeus/Jones/Butcher algorithm)."""
    golden = year % 19
    century, rest = divmod(year, 100)
    moon_shift = (8 * century + 13) // 25
    epact = (19 * golden + century - century // 4 - moon_shift + 15) % 30
    to_sunday = (32 + 2 * (century % 4) + 2 * (rest // 4) - epact - rest % 4) % 7
    correction = (golden + 11 * epact + 22 * to_sunday) // 451
    month, day = divmod(epact + to_sunday - 7 * correction + 114, 31)
    return date(year, month, day + 1)


def _nth(year: int, month: int, weekday: int, n: int) -> date:
    """Return the ``n``-th given weekday of a month."""
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_monday(year: int, month: int) -> date:
    """Return the last Monday of a month that has 31 days."""
    last = date(year, month, 31)
    return last - timedelta(days=last.weekday())


def _with_substitutes(entries: _Entries) -> _Entries:
    """Add, for each holiday on a weekend, the next weekday that is not itself a holiday."""
    taken = {day for day, _ in entries}
    result = list(entries)
    for day, name in sorted(entries):
        if day.weekday() in SATURDAY_SUNDAY:
            substitute = day
            while substitute.weekday() in SATURDAY_SUNDAY or substitute in taken:
                substitute += _ONE_DAY
            taken.add(substitute)
            result.append((substitute, f"{name} (substitute day)"))
    return result


# --- United States --------------------------------------------------------------------------------


def _us_observed(day: date, name: str, *, saturday_to_friday: bool) -> _Entries:
    """Return a fixed-date holiday with its Monday (and, if asked, Friday) observance."""
    entries = [(day, name)]
    if day.weekday() == SUN:
        entries.append((day + _ONE_DAY, f"{name} (observed)"))
    elif day.weekday() == SAT and saturday_to_friday:
        entries.append((day - _ONE_DAY, f"{name} (observed)"))
    return entries


def _us_legal_holidays(year: int, *, saturday_to_friday: bool) -> _Entries:
    """Return the holidays of 5 U.S.C. 6103(a).

    The Federal Reserve Banks and New York banks share them.
    """
    entries: _Entries = []
    fixed = [
        (1, 1, "New Year's Day"),
        (7, 4, "Independence Day"),
        (11, 11, "Veterans Day"),
        (12, 25, "Christmas Day"),
    ]
    if year >= 2021:
        fixed.append((6, 19, "Juneteenth"))
    for month, day, name in fixed:
        entries += _us_observed(date(year, month, day), name, saturday_to_friday=saturday_to_friday)
    if year >= 1986:
        entries.append((_nth(year, 1, MON, 3), "Martin Luther King Jr. Day"))
    entries += [
        (_nth(year, 2, MON, 3), "Washington's Birthday"),
        (_last_monday(year, 5), "Memorial Day"),
        (_nth(year, 9, MON, 1), "Labor Day"),
        (_nth(year, 10, MON, 2), "Columbus Day"),
        (_nth(year, 11, THU, 4), "Thanksgiving Day"),
    ]
    return entries


def _us_federal(year: int) -> _Entries:
    """Legal public holidays of 5 U.S.C. 6103: Saturday moves to Friday, Sunday to Monday.

    Left out, because they are not legal public holidays nationwide: Inauguration Day (Washington
    area only) and days on which an executive order closes federal offices, such as national days of
    mourning. Fed. R. Civ. P. 6(a)(6)(B) does count days that the President declares a holiday; add
    those with ``joint`` and ``from_dates`` if they matter.
    """
    return _us_legal_holidays(year, saturday_to_friday=True)


def _us_fed(year: int) -> _Entries:
    """Return the holidays of the Federal Reserve Banks.

    Sunday moves to Monday; on a Saturday holiday they stay open the Friday before.
    """
    return _us_legal_holidays(year, saturday_to_friday=False)


def _us_ny(year: int) -> _Entries:
    """Return the New York bank holidays.

    These are those of General Construction Law s.24 without the days on which banks in fact open.

    Section 24 moves a Sunday holiday to Monday and does not move a Saturday holiday. It also names
    Lincoln's Birthday, general election day and Flag Day. The Department of Financial Services
    lists the first two each year as days on which banks "may" close, and notes that the Federal
    Reserve Bank of New York does not. Section 24-a leaves the choice to each bank and banks
    generally open, so a "day on which banks in New York are open" includes them. Flag Day is always
    a Sunday. The result equals ``US-FED``; the code is separate because the legal basis is. For the
    full statutory list (say, for General Construction Law s.25), add those two days with ``joint``
    and ``from_dates``.
    """
    return _us_legal_holidays(year, saturday_to_friday=False)


_NYSE_CLOSURES: dict[date, str] = {
    **dict.fromkeys(
        (date(2001, 9, day) for day in range(11, 15)), "Closed after the September 11 attacks"
    ),
    date(2004, 6, 11): "Day of mourning for Ronald Reagan",
    date(2007, 1, 2): "Day of mourning for Gerald Ford",
    date(2012, 10, 29): "Hurricane Sandy",
    date(2012, 10, 30): "Hurricane Sandy",
    date(2018, 12, 5): "Day of mourning for George H. W. Bush",
    date(2025, 1, 9): "Day of mourning for Jimmy Carter",
}


def _us_nyse(year: int) -> _Entries:
    """Return the New York Stock Exchange full-day closures; early closes are business days.

    A Saturday holiday moves to Friday unless that Friday ends a month or year (NYSE Rule 7.2),
    which in practice means that New Year's Day on a Saturday is not observed.
    """
    entries: _Entries = [(day, name) for day, name in _NYSE_CLOSURES.items() if day.year == year]
    entries += _us_observed(date(year, 1, 1), "New Year's Day", saturday_to_friday=False)
    fixed = [(7, 4, "Independence Day"), (12, 25, "Christmas Day")]
    if year >= 2022:
        fixed.append((6, 19, "Juneteenth"))
    for month, day, name in fixed:
        entries += _us_observed(date(year, month, day), name, saturday_to_friday=True)
    if year >= 1998:
        entries.append((_nth(year, 1, MON, 3), "Martin Luther King Jr. Day"))
    entries += [
        (_nth(year, 2, MON, 3), "Washington's Birthday"),
        (_easter(year) - timedelta(days=2), "Good Friday"),
        (_last_monday(year, 5), "Memorial Day"),
        (_nth(year, 9, MON, 1), "Labor Day"),
        (_nth(year, 11, THU, 4), "Thanksgiving Day"),
    ]
    return entries


# --- United Kingdom -------------------------------------------------------------------------------

# Holidays that a royal proclamation moved. In 1995 Scotland kept 1 May and got 8 May as an extra
# day.
_UK_EARLY_MAY = {1995: date(1995, 5, 8), 2020: date(2020, 5, 8)}
_UK_SPRING = {2002: date(2002, 6, 4), 2012: date(2012, 6, 4), 2022: date(2022, 6, 2)}
_UK_EXTRA: dict[date, str] = {
    date(1999, 12, 31): "Millennium bank holiday",
    date(2002, 6, 3): "Golden Jubilee bank holiday",
    date(2011, 4, 29): "Royal wedding bank holiday",
    date(2012, 6, 5): "Diamond Jubilee bank holiday",
    date(2022, 6, 3): "Platinum Jubilee bank holiday",
    date(2022, 9, 19): "State Funeral of Queen Elizabeth II",
    date(2023, 5, 8): "Coronation of King Charles III",
}
_SCOTLAND_EXTRA: dict[date, str] = {
    date(1995, 5, 8): "VE Day 50th anniversary bank holiday",
    date(2026, 6, 15): "World Cup bank holiday",
}


def _uk(year: int, *, nation: str) -> _Entries:
    """Return UK bank holidays by nation.

    They are those under the Banking and Financial Dealings Act 1971 and yearly proclamations.

    ``GB-SCT`` is the statutory list. It does not bind employers, local public holidays differ, and
    banks may keep the English dates, so a contract that turns on bank opening there may need
    ``joint`` with ``GB-ENG``.
    """
    easter = _easter(year)
    scotland = nation == "SCT"
    early_may = _nth(year, 5, MON, 1)
    if not (scotland and year == 1995):
        early_may = _UK_EARLY_MAY.get(year, early_may)
    entries: _Entries = [
        (date(year, 1, 1), "New Year's Day"),
        (easter - timedelta(days=2), "Good Friday"),
        (early_may, "Early May bank holiday"),
        (_UK_SPRING.get(year, _last_monday(year, 5)), "Spring bank holiday"),
        (_nth(year, 8, MON, 1) if scotland else _last_monday(year, 8), "Summer bank holiday"),
        (date(year, 12, 25), "Christmas Day"),
        (date(year, 12, 26), "Boxing Day"),
    ]
    if scotland:
        entries.append((date(year, 1, 2), "2nd January"))
        if year >= 2007:
            entries.append((date(year, 11, 30), "St Andrew's Day"))
    else:
        entries.append((easter + _ONE_DAY, "Easter Monday"))
    if nation == "NIR":
        entries += [
            (date(year, 3, 17), "St Patrick's Day"),
            (date(year, 7, 12), "Battle of the Boyne"),
        ]
    extra = _UK_EXTRA | _SCOTLAND_EXTRA if scotland else _UK_EXTRA
    entries += [(day, name) for day, name in extra.items() if day.year == year]
    return _with_substitutes(entries)


# --- Euro area, Germany, Canada -------------------------------------------------------------------


def _eu_target(year: int) -> _Entries:
    """Return the TARGET closing days, which never move.

    There are two in 1999 and six since 2000, plus 31 December in 1999 and 2001.

    TARGET opened in January 1999. Earlier years get the six days, only so that the calendar has an
    answer.
    """
    entries: _Entries = [
        (date(year, 1, 1), "New Year's Day"),
        (date(year, 12, 25), "Christmas Day"),
    ]
    if year != 1999:
        easter = _easter(year)
        entries += [
            (easter - timedelta(days=2), "Good Friday"),
            (easter + _ONE_DAY, "Easter Monday"),
            (date(year, 5, 1), "Labour Day"),
            (date(year, 12, 26), "Christmas Holiday"),
        ]
    if year in (1999, 2001):
        entries.append((date(year, 12, 31), "Additional closing day"))
    return entries


def _germany(year: int) -> _Entries:
    """Return the public holidays of all sixteen states, which never move.

    Reformation Day is included in 2017 only.

    State holidays, such as Epiphany or Corpus Christi, are left out: add those of the place of
    performance.
    """
    easter = _easter(year)
    entries: _Entries = [
        (date(year, 1, 1), "New Year's Day"),
        (easter - timedelta(days=2), "Good Friday"),
        (easter + _ONE_DAY, "Easter Monday"),
        (date(year, 5, 1), "Labour Day"),
        (easter + timedelta(days=39), "Ascension Day"),
        (easter + timedelta(days=50), "Whit Monday"),
        (date(year, 12, 25), "Christmas Day"),
        (date(year, 12, 26), "Second Day of Christmas"),
    ]
    if year >= 1990:
        entries.append((date(year, 10, 3), "German Unity Day"))
    if year == 2017:
        entries.append((date(year, 10, 31), "Reformation Day"))
    return entries


def _canada_ontario(year: int) -> _Entries:
    """Return the nine public holidays of the Ontario Employment Standards Act, 2000.

    A weekend holiday gets the next free weekday as substitute.

    The Act itself fixes no substitute day. The weekend rule here is that of Rule 1.03 of the Rules
    of Civil Procedure, and it gives the Bank of Canada's own dates (28 December 2026 for Boxing
    Day). Rule 1.03 also counts Easter Monday, the Civic Holiday (first Monday in August) and
    Remembrance Day. They are left out because they are not statutory holidays in Ontario for
    private parties.
    """
    entries: _Entries = [
        (date(year, 1, 1), "New Year's Day"),
        (_easter(year) - timedelta(days=2), "Good Friday"),
        (date(year, 5, 24) - timedelta(days=date(year, 5, 24).weekday()), "Victoria Day"),
        (date(year, 7, 1), "Canada Day"),
        (_nth(year, 9, MON, 1), "Labour Day"),
        (_nth(year, 10, MON, 2), "Thanksgiving Day"),
        (date(year, 12, 25), "Christmas Day"),
        (date(year, 12, 26), "Boxing Day"),
    ]
    if year >= 2008:
        entries.append((_nth(year, 2, MON, 3), "Family Day"))
    return _with_substitutes(entries)


_CHECKED_YEARS = (1995, 2040)
_BUILT_IN: dict[str, BusinessCalendar] = {
    code: BusinessCalendar(
        code, description, SATURDAY_SUNDAY, rule, None if rule is _no_holidays else _CHECKED_YEARS
    )
    for code, description, rule in (
        ("WEEKENDS", "Saturdays and Sundays only", _no_holidays),
        ("US-FEDERAL", "United States federal holidays (5 U.S.C. 6103)", _us_federal),
        ("US-FED", "Federal Reserve Banks", _us_fed),
        ("US-NYSE", "New York Stock Exchange full-day closures", _us_nyse),
        ("US-NY", "New York banks (General Construction Law s.24)", _us_ny),
        ("GB-ENG", "Bank holidays in England and Wales", partial(_uk, nation="ENG")),
        ("GB-SCT", "Bank holidays in Scotland", partial(_uk, nation="SCT")),
        ("GB-NIR", "Bank holidays in Northern Ireland", partial(_uk, nation="NIR")),
        ("EU-TARGET", "TARGET closing days of the Eurosystem", _eu_target),
        ("CA-ON", "Public holidays in Ontario", _canada_ontario),
        ("DE", "Nationwide public holidays in Germany", _germany),
    )
}
