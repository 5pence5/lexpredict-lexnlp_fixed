"""Tests for the business-day calendars.

Expected dates come from the sources in the comments, not from the code.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, datetime, timedelta

import pytest

from lexnext.extractors.deadlines import calendars as cal

YEARS = range(1995, 2041)
CODES = (
    "WEEKENDS",
    "US-FEDERAL",
    "US-FED",
    "US-NYSE",
    "US-NY",
    "GB-ENG",
    "GB-SCT",
    "GB-NIR",
    "EU-TARGET",
    "CA-ON",
    "DE",
)


def closures(code: str, year: int) -> list[str]:
    """Return the Monday-to-Friday holidays of a year as MM-DD."""
    return [f"{day:%m-%d}" for day in cal.get_calendar(code).holidays(year) if day.weekday() < 5]


def days(first: date, last: date) -> Iterator[date]:
    for offset in range((last - first).days + 1):
        yield first + timedelta(days=offset)


# Whole years against published lists. Every weekday closure must be there, and no other.
FULL_YEARS = [
    # https://www.nyse.com/markets/hours-calendars
    ("US-NYSE", 2026, "01-01 01-19 02-16 04-03 05-25 06-19 07-03 09-07 11-26 12-25"),
    ("US-NYSE", 2027, "01-01 01-18 02-15 03-26 05-31 06-18 07-05 09-06 11-25 12-24"),
    ("US-NYSE", 2028, "01-17 02-21 04-14 05-29 06-19 07-04 09-04 11-23 12-25"),
    # https://www.federalreserve.gov/aboutthefed/k8.htm
    ("US-FED", 2026, "01-01 01-19 02-16 05-25 06-19 09-07 10-12 11-11 11-26 12-25"),
    ("US-FED", 2027, "01-01 01-18 02-15 05-31 07-05 09-06 10-11 11-11 11-25"),
    ("US-FED", 2028, "01-17 02-21 05-29 06-19 07-04 09-04 10-09 11-23 12-25"),
    ("US-FED", 2029, "01-01 01-15 02-19 05-28 06-19 07-04 09-03 10-08 11-12 11-22 12-25"),
    ("US-FED", 2030, "01-01 01-21 02-18 05-27 06-19 07-04 09-02 10-14 11-11 11-28 12-25"),
    # https://www.dfs.ny.gov/industry-guidance/bank_holidays_2027
    # (without the starred days: see the _us_ny docstring)
    ("US-NY", 2027, "01-01 01-18 02-15 05-31 07-05 09-06 10-11 11-11 11-25"),
    # https://www.gov.uk/bank-holidays.json
    ("GB-ENG", 2026, "01-01 04-03 04-06 05-04 05-25 08-31 12-25 12-28"),
    ("GB-ENG", 2027, "01-01 03-26 03-29 05-03 05-31 08-30 12-27 12-28"),
    ("GB-ENG", 2028, "01-03 04-14 04-17 05-01 05-29 08-28 12-25 12-26"),
    ("GB-SCT", 2026, "01-01 01-02 04-03 05-04 05-25 06-15 08-03 11-30 12-25 12-28"),
    ("GB-SCT", 2027, "01-01 01-04 03-26 05-03 05-31 08-02 11-30 12-27 12-28"),
    ("GB-SCT", 2028, "01-03 01-04 04-14 05-01 05-29 08-07 11-30 12-25 12-26"),
    ("GB-NIR", 2026, "01-01 03-17 04-03 04-06 05-04 05-25 07-13 08-31 12-25 12-28"),
    ("GB-NIR", 2027, "01-01 03-17 03-26 03-29 05-03 05-31 07-12 08-30 12-27 12-28"),
    ("GB-NIR", 2028, "01-03 03-17 04-14 04-17 05-01 05-29 07-12 08-28 12-25 12-26"),
    # https://www.gov.scot/publications/bank-holidays/pages/past-bank-holidays/
    ("GB-SCT", 2019, "01-01 01-02 04-19 05-06 05-27 08-05 12-02 12-25 12-26"),
    ("GB-SCT", 2020, "01-01 01-02 04-10 05-08 05-25 08-03 11-30 12-25 12-28"),
    ("GB-SCT", 2021, "01-01 01-04 04-02 05-03 05-31 08-02 11-30 12-27 12-28"),
    ("GB-SCT", 2023, "01-02 01-03 04-07 05-01 05-08 05-29 08-07 11-30 12-25 12-26"),
    ("GB-SCT", 2024, "01-01 01-02 03-29 05-06 05-27 08-05 12-02 12-25 12-26"),
    ("GB-SCT", 2025, "01-01 01-02 04-18 05-05 05-26 08-04 12-01 12-25 12-26"),
    # https://www.ecb.europa.eu/press/pr/date/1999/html/pr990715_1.en.html (1999 and 2000)
    ("EU-TARGET", 1999, "01-01 12-31"),
    ("EU-TARGET", 2000, "04-21 04-24 05-01 12-25 12-26"),
    # https://www.ecb.europa.eu/press/pr/date/2000/html/pr000525_2.en.html
    ("EU-TARGET", 2001, "01-01 04-13 04-16 05-01 12-25 12-26 12-31"),
    # https://www.ecb.europa.eu/press/pr/date/2000/html/pr001214_4.en.html (from 2002)
    ("EU-TARGET", 2002, "01-01 03-29 04-01 05-01 12-25 12-26"),
]


@pytest.mark.parametrize(("code", "year", "expected"), FULL_YEARS)
def test_published_year(code: str, year: int, expected: str) -> None:
    assert closures(code, year) == expected.split()


CLOSED = [
    # https://www.opm.gov/chcoc/transmittals/2021/Juneteenth-National-Independence-Day-Holiday-Memo_508.pdf
    ("US-FEDERAL", "2021-06-18"),
    # https://www.law.cornell.edu/uscode/text/5/6103 (b)(1): the Friday before a Saturday holiday
    ("US-FEDERAL", "2021-12-31"),
    ("US-FEDERAL", "2010-12-31"),
    ("US-FEDERAL", "2026-07-03"),
    # https://www.sec.gov/news/press/pressarchive/1997/97-45.txt
    # (NYSE to close on Martin Luther King Jr. Day)
    ("US-NYSE", "1998-01-19"),
    # https://www.foxbusiness.com/markets/nyse-closings-are-rare-a-historic-look-back
    ("US-NYSE", "2001-09-11"),
    ("US-NYSE", "2001-09-12"),
    ("US-NYSE", "2001-09-13"),
    ("US-NYSE", "2001-09-14"),
    # https://www.nbcnews.com/id/wbna5157726
    ("US-NYSE", "2004-06-11"),
    # https://money.cnn.com/2006/12/28/markets/ford_nyse/index.htm
    ("US-NYSE", "2007-01-02"),
    # https://www.fool.com/investing/general/2012/10/29/at-a-glance-a-look-at-unusual-nyse-closings.aspx
    ("US-NYSE", "2012-10-29"),
    ("US-NYSE", "2012-10-30"),
    # https://www.foxbusiness.com/markets/nyse-nasdaq-close-jan-9-national-day-mourning-following-death-jimmy-carter
    ("US-NYSE", "2018-12-05"),
    ("US-NYSE", "2025-01-09"),
    # https://mondovisione.com/media-and-resources/news/nyse-group-announces-2022-2023-and-2024-holiday-and-early-closings-calendar/
    ("US-NYSE", "2022-06-20"),
    # https://api.parliament.uk/historic-hansard/written-answers/1994/jul/12/may-day-bank-holiday
    ("GB-ENG", "1995-05-08"),
    ("GB-NIR", "1995-05-08"),
    # https://api.parliament.uk/historic-hansard/written_answers/1995/mar/02/public-holidays
    # (Scotland kept both days)
    ("GB-SCT", "1995-05-01"),
    ("GB-SCT", "1995-05-08"),
    # https://www.thegazette.co.uk/notice/L-55541-3
    ("GB-ENG", "1999-12-28"),
    ("GB-ENG", "1999-12-31"),
    ("GB-ENG", "2000-01-03"),
    ("GB-NIR", "1999-12-31"),
    ("GB-SCT", "1999-12-27"),
    ("GB-SCT", "1999-12-28"),
    ("GB-SCT", "1999-12-31"),
    ("GB-SCT", "2000-01-04"),
    # https://api.parliament.uk/historic-hansard/written_answers/2002/jan/29/golden-jubilee
    ("GB-ENG", "2002-06-03"),
    ("GB-ENG", "2002-06-04"),
    # https://www.thegazette.co.uk/notice/B-6439-1101-11
    ("GB-NIR", "2003-07-14"),
    # https://www.thegazette.co.uk/notice/E-25648-1101-207
    ("GB-SCT", "2004-12-27"),
    ("GB-SCT", "2004-12-28"),
    ("GB-SCT", "2005-01-04"),
    # https://www.thegazette.co.uk/notice/B-6828-1101-20
    ("GB-NIR", "2007-03-19"),
    # https://www.legislation.gov.uk/asp/2007/2 (Royal Assent on 15 January 2007)
    ("GB-SCT", "2007-11-30"),
    # https://en.wikipedia.org/wiki/Public_holidays_in_the_United_Kingdom
    ("GB-ENG", "2011-04-29"),
    # https://www.thegazette.co.uk/notice/L-59806-1377705
    ("GB-ENG", "2012-01-02"),
    ("GB-ENG", "2012-06-04"),
    ("GB-ENG", "2012-06-05"),
    ("GB-NIR", "2012-03-19"),
    # https://www.gov.uk/government/news/2020-may-bank-holiday-will-be-moved-to-mark-75th-anniversary-of-ve-day
    ("GB-ENG", "2020-05-08"),
    # https://www.gov.scot/publications/bank-holidays/pages/past-bank-holidays/
    ("GB-SCT", "2022-06-02"),
    ("GB-SCT", "2022-06-03"),
    ("GB-SCT", "2022-09-19"),
    # https://en.wikipedia.org/wiki/Public_holidays_in_the_United_Kingdom
    ("GB-ENG", "2022-06-02"),
    ("GB-ENG", "2022-06-03"),
    ("GB-ENG", "2022-09-19"),
    ("GB-ENG", "2023-05-08"),
    # https://ca.vlex.com/vid/rules-of-civil-procedure-896618419
    # (Rule 1.03 "holiday": weekend rules)
    ("CA-ON", "2023-07-03"),
    ("CA-ON", "2022-12-26"),
    ("CA-ON", "2022-12-27"),
    ("CA-ON", "2020-12-28"),
    # https://www.ontario.ca/document/your-guide-employment-standards-act-0/public-holidays
    ("CA-ON", "2008-02-18"),
    # https://bankofcanada.ca/about/contact-information/bank-of-canada-holiday-schedule
    ("CA-ON", "2026-12-28"),
    ("CA-ON", "2027-02-15"),
    ("CA-ON", "2027-05-24"),
    ("CA-ON", "2027-10-11"),
    # https://www.evangelisch.de/inhalte/139675/27-10-2016/ekd-chef-bedford-strohm-wuenscht-sich-mehr-feiertage
    ("DE", "2017-10-31"),
    ("DE", "2008-05-01"),
    ("DE", "2024-05-09"),
    ("DE", "2024-05-20"),
    ("DE", "2024-10-03"),
]


@pytest.mark.parametrize(("code", "day"), CLOSED)
def test_closed(code: str, day: str) -> None:
    d = date.fromisoformat(day)
    assert d.weekday() < 5
    assert cal.get_calendar(code).holiday_name(d)
    assert not cal.get_calendar(code).is_business_day(d)


OPEN = [
    ("US-FEDERAL", "2020-06-19"),  # Before Juneteenth became a holiday.
    (
        "US-FEDERAL",
        "2025-01-09",
    ),  # Offices were closed by executive order, which is not a legal public holiday.
    ("US-FED", "2021-12-31"),  # Reserve Banks open on the Friday before a Saturday holiday.
    ("US-FED", "2026-07-03"),
    ("US-NYSE", "1997-01-20"),  # Before the first closure for Martin Luther King Jr. Day.
    (
        "US-NYSE",
        "2021-06-18",
    ),  # https://www.nasdaq.com/articles/is-the-stock-market-open-on-juneteenth-2022
    ("US-NYSE", "2010-12-31"),  # New Year's Day on a Saturday.
    ("US-NYSE", "2021-12-31"),
    ("US-NYSE", "2027-12-31"),
    ("US-NYSE", "2024-10-14"),  # Columbus Day and Veterans Day are trading days.
    ("US-NYSE", "2024-11-11"),
    (
        "US-NY",
        "2024-02-12",
    ),  # https://www.dfs.ny.gov/industry_guidance/bank_holidays_2024 (starred days)
    ("US-NY", "2024-11-05"),
    ("GB-ENG", "1995-05-01"),
    ("GB-ENG", "2002-05-27"),
    ("GB-ENG", "2012-05-28"),
    ("GB-ENG", "2020-05-04"),
    ("GB-ENG", "2022-05-30"),
    ("GB-ENG", "2026-06-15"),
    ("GB-SCT", "2006-11-30"),  # The Act that made it a bank holiday is from January 2007.
    ("GB-SCT", "2024-04-01"),  # Easter Monday.
    ("EU-TARGET", "1999-04-02"),
    ("EU-TARGET", "2002-12-31"),
    ("EU-TARGET", "2024-05-09"),
    ("CA-ON", "2007-02-19"),
    ("CA-ON", "2024-08-05"),  # Civic Holiday.
    ("DE", "2018-10-31"),
    ("DE", "1995-11-22"),  # Repentance Day, abolished nationwide after 1994.
    ("DE", "2022-12-27"),  # No substitute days.
]


@pytest.mark.parametrize(("code", "day"), OPEN)
def test_open(code: str, day: str) -> None:
    assert cal.get_calendar(code).is_business_day(date.fromisoformat(day))


# https://www.census.gov/data/software/x13as/genhol/easter-dates.html,
# with the extremes 22 March and 25 April.
@pytest.mark.parametrize(
    "easter",
    [
        "1818-03-22",
        "1943-04-25",
        "1995-04-16",
        "2000-04-23",
        "2008-03-23",
        "2011-04-24",
        "2019-04-21",
        "2038-04-25",
    ],
)
def test_easter(easter: str) -> None:
    d = date.fromisoformat(easter)
    assert cal.get_calendar("DE").holiday_name(d + timedelta(days=1)) == "Easter Monday"


@pytest.mark.parametrize("code", CODES)
def test_is_business_day_agrees_with_holidays_and_weekend(code: str) -> None:
    calendar = cal.get_calendar(code)
    for year in YEARS:
        holidays = calendar.holidays(year)
        assert list(holidays) == sorted(holidays)
        assert all(day.year == year and name for day, name in holidays.items())
        for d in days(date(year, 1, 1), date(year, 12, 31)):
            assert calendar.is_business_day(d) == (d.weekday() < 5 and d not in holidays)
            assert calendar.holiday_name(d) == holidays.get(d)


@pytest.mark.parametrize("code", CODES)
def test_rolling_and_counting(code: str) -> None:
    calendar = cal.get_calendar(code)
    first, last = date(2010, 12, 15), date(2012, 1, 15)
    open_days = [
        d
        for d in days(first - timedelta(days=60), last + timedelta(days=60))
        if calendar.is_business_day(d)
    ]
    for d in days(first, last):
        later = [x for x in open_days if x > d]
        earlier = [x for x in open_days if x < d]
        is_open = calendar.is_business_day(d)
        assert calendar.next_business_day(d) == (d if is_open else later[0])
        assert calendar.previous_business_day(d) == (d if is_open else earlier[-1])
        assert calendar.next_business_day(d, include_start=False) == later[0]
        assert calendar.previous_business_day(d, include_start=False) == earlier[-1]
        assert calendar.add_business_days(d, 0) == d
        for n in (1, 2, 5, 20):
            end = calendar.add_business_days(d, n)
            assert end == later[n - 1]
            assert calendar.add_business_days(d, -n) == earlier[-n]
            assert calendar.business_days_between(d, end) == n
            assert calendar.business_days_between(end, d) == -n
            if is_open:
                assert calendar.add_business_days(end, -n) == d


def test_between_is_half_open() -> None:
    calendar = cal.get_calendar("WEEKENDS")
    friday, monday = date(2024, 3, 1), date(2024, 3, 4)
    assert calendar.business_days_between(friday, friday) == 0
    assert calendar.business_days_between(friday, monday) == 1
    assert calendar.business_days_between(friday, monday - timedelta(days=1)) == 0


def test_long_counts_with_an_unusual_week_and_holidays() -> None:
    first, last = date(2019, 4, 20), date(2050, 3, 4)
    closed = {date(year, 4, 1) for year in range(2019, 2051)}
    calendar = cal.from_dates("LOCAL", closed, weekend=(1, 4, 5))
    opened = [d for d in days(first, last) if d.weekday() not in {1, 4, 5} and d not in closed]
    assert calendar.business_days_between(first, last) == len([d for d in opened if d > first])
    assert calendar.business_days_between(last, first) == -calendar.business_days_between(
        first, last
    )
    assert calendar.add_business_days(first, 5000) == [d for d in opened if d > first][4999]
    assert calendar.add_business_days(last, -5000) == [d for d in opened if d < last][-5000]


def test_skipping_years_does_not_skip_a_full_year_closure() -> None:
    shut = cal.from_dates("SHUT", days(date(2023, 8, 1), date(2024, 7, 31)), weekend=())
    with pytest.raises(ValueError, match="no business day"):
        shut.add_business_days(date(2023, 7, 15), 60)
    with pytest.raises(ValueError, match="no business day"):
        shut.add_business_days(date(2024, 8, 15), -60)


def test_external_lookup_reads_each_required_year_once() -> None:
    seen: set[date] = set()

    class Lookup:
        def __contains__(self, key: date) -> bool:
            assert key not in seen
            seen.add(key)
            return False

        def get(self, key: date) -> str | None:
            return None

    calendar = cal.joint(
        cal.from_holidays_package(Lookup(), "LOCAL"), cal.get_calendar("US-FEDERAL")
    )
    assert not calendar.is_business_day(date(2021, 12, 31))  # New Year 2022 observed
    assert seen == set(days(date(2021, 1, 1), date(2021, 12, 31)))
    assert calendar.add_business_days(date(2021, 12, 30), 2) == date(2022, 1, 4)
    assert seen == set(days(date(2021, 1, 1), date(2022, 12, 31)))


def test_every_uk_holiday_gets_a_weekday() -> None:
    expected = {"GB-ENG": 8, "GB-SCT": 9, "GB-NIR": 10}
    extra_years = {1999: 1, 2002: 1, 2011: 1, 2012: 1, 2022: 2, 2023: 1}
    for code, count in expected.items():
        for year in YEARS:
            total = count + extra_years.get(year, 0)
            if code == "GB-SCT":
                total += (year in (1995, 2026)) - (year < 2007)
            assert len(closures(code, year)) == total, (code, year)


def test_substitute_order_and_names() -> None:
    assert (
        cal.get_calendar("GB-SCT").holiday_name(date(2023, 1, 3))
        == "New Year's Day (substitute day)"
    )
    assert cal.get_calendar("GB-ENG").holiday_name(date(2022, 12, 26)) == "Boxing Day"
    assert (
        cal.get_calendar("GB-ENG").holiday_name(date(2022, 12, 27))
        == "Christmas Day (substitute day)"
    )
    assert cal.get_calendar("DE").holiday_name(date(2008, 5, 1)) == "Labour Day; Ascension Day"
    assert (
        cal.get_calendar("US-FEDERAL").holiday_name(date(2021, 12, 31))
        == "New Year's Day (observed)"
    )


def test_joint() -> None:
    parts = [cal.get_calendar(code) for code in ("US-NY", "GB-ENG", "EU-TARGET")]
    both = cal.joint(*parts)
    assert both.code == "US-NY+GB-ENG+EU-TARGET"
    for d in days(date(2020, 1, 1), date(2024, 12, 31)):
        assert both.is_business_day(d) == all(part.is_business_day(d) for part in parts)
    assert both.holiday_name(date(2024, 12, 25)) == "Christmas Day"
    # Christmas Eve 2024, then 25 December (all) and 26 December (London and TARGET).
    assert both.add_business_days(date(2024, 12, 24), 1) == date(2024, 12, 27)
    with pytest.raises(ValueError, match="at least one"):
        cal.joint()


def test_joint_unites_weekends() -> None:
    gulf = cal.from_dates("GULF", [date(2024, 6, 16)], weekend=(4, 5))
    both = cal.joint(gulf, cal.get_calendar("WEEKENDS"))
    assert both.weekend == {4, 5, 6}
    assert gulf.is_business_day(date(2024, 6, 9))
    assert not both.is_business_day(date(2024, 6, 9))
    assert both.next_business_day(date(2024, 6, 14)) == date(2024, 6, 17)


def test_from_dates() -> None:
    named = cal.from_dates("OFFICE", {date(2024, 3, 5): "Founders' Day"})
    assert named.holiday_name(date(2024, 3, 5)) == "Founders' Day"
    plain = cal.from_dates("OFFICE", iter([date(2024, 3, 5), datetime(2024, 3, 6, 9)]))
    assert plain.holidays(2024) == {date(2024, 3, 5): "Holiday", date(2024, 3, 6): "Holiday"}
    assert plain.holidays(2025) == {}
    assert plain.add_business_days(date(2024, 3, 4), 1) == date(2024, 3, 7)


def test_from_holidays_package_needs_only_contains_and_get() -> None:
    class Lookup:
        """Mimics the lazy lookup of ``holidays.HolidayBase``: nothing to iterate over."""

        def __contains__(self, key: date) -> bool:
            return (key.month, key.day) in ((7, 14), (8, 15))

        def get(self, key: date) -> str | None:
            return "Fête nationale" if (key.month, key.day) == (7, 14) else None

    france = cal.from_holidays_package(Lookup(), "FR")
    assert france.holidays(2025) == {
        date(2025, 7, 14): "Fête nationale",
        date(2025, 8, 15): "Holiday",
    }
    assert france.next_business_day(date(2025, 7, 14)) == date(2025, 7, 15)
    assert cal.from_holidays_package({date(2025, 1, 6): "Epiphany"}, "X").holidays(2025) == {
        date(2025, 1, 6): "Epiphany"
    }


def test_datetime_is_treated_as_its_date() -> None:
    calendar = cal.get_calendar("US-NYSE")
    assert not calendar.is_business_day(datetime(2024, 12, 25, 12))
    assert calendar.next_business_day(datetime(2024, 12, 25, 12)) == date(2024, 12, 26)
    assert type(calendar.add_business_days(datetime(2024, 12, 26, 12), 0)) is date


def test_holidays_returns_a_copy() -> None:
    calendar = cal.get_calendar("DE")
    calendar.holidays(2024).clear()
    assert not calendar.is_business_day(date(2024, 12, 25))


def test_lookup_of_codes() -> None:
    assert cal.available_calendars() == CODES
    assert cal.get_calendar(" us-nyse ") is cal.get_calendar("US-NYSE")
    with pytest.raises(cal.UnknownCalendarError, match=r"'XX'.*US-FEDERAL"):
        cal.get_calendar("XX")


def test_impossible_calendars_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one weekday"):
        cal.from_dates("NEVER", [], weekend=range(7))
    with pytest.raises(ValueError, match="integers from 0"):
        cal.from_dates("BAD", [], weekend=(7,))
    shut = cal.from_dates("SHUT", days(date(2024, 1, 1), date(2026, 12, 31)))
    with pytest.raises(ValueError, match="no business day"):
        shut.next_business_day(date(2024, 6, 1))


@pytest.mark.parametrize("code", CODES)
def test_years_outside_the_checked_range_compute(code: str) -> None:
    calendar = cal.get_calendar(code)
    for year in (1, 1900, 1970, 2100, 2500, 9999):
        assert len(calendar.holidays(year)) >= (0 if code == "WEEKENDS" else 6)
