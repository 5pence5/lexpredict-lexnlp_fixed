"""Tests for the grammar of English dates."""

import datetime
import time

import pytest

from lexnlp.extract.en.date_grammar import find_date_mentions
from lexnlp.extract.en.dates import get_date_annotations, get_dates_list

BASE_DATE = datetime.datetime(2026, 1, 1)


def find(text: str, **kwargs) -> list[tuple]:
    mentions = find_date_mentions(text, base_date=BASE_DATE, **kwargs)
    return [(str(m.date), text[slice(*m.coords)], *m.implied_parts) for m in mentions]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("dated March 12,1999", [("1999-03-12", "March 12,1999")]),
        ("this 20th day of Friday, March 2020", [("2020-03-20", "20th day of Friday, March 2020")]),
        ("Milestone #1 -January 1st, 2019", [("2019-01-01", "January 1st, 2019")]),
        ("Granted 8,357,752 22-Jan-13", [("2013-01-22", "22-Jan-13")]),
        ("Date: 7/1/98   Date: 7/7/98", [("1998-07-01", "7/1/98"), ("1998-07-07", "7/7/98")]),
        ("due 7/1/49 or 7/1/50", [("2049-07-01", "7/1/49"), ("1950-07-01", "7/1/50")]),
        ("revised to 31\n       October 2016", [("2016-10-31", "31\n       October 2016")]),
        ("fiscal year ending 25/12/2021", [("2021-12-25", "25/12/2021")]),
        ("made the 7 April day of 2004", [("2004-04-07", "7 April day of 2004")]),
        (
            "as of 5 May,\n      ------    ---\n2003, between",
            [("2003-05-05", "5 May,\n      ------    ---\n2003")],
        ),
        ("as of May\n   ===\n5, 2003", [("2003-05-05", "May\n   ===\n5, 2003")]),
        ("Date: ____March 5, 2019____", [("2019-03-05", "March 5, 2019")]),
        ("Date: ___9/21/23___", [("2023-09-21", "9/21/23")]),
        ("Exhibit 10.1March 5, 2019", [("2019-03-05", "March 5, 2019")]),
        ("amended on March 5, 2019.1 The", [("2019-03-05", "March 5, 2019")]),
    ],
)
def test_complete_dates(text, expected):
    assert find(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("June 1 to June 5, 2017", [("2017-06-01", "June 1"), ("2017-06-05", "June 5, 2017")]),
        ("December 1 through January 31, 2021", [("2020-12-01", "December 1"), ("2021-01-31", "January 31, 2021")]),
        (
            "March 31, June 30 and September 30, 2020",
            [("2020-03-31", "March 31"), ("2020-06-30", "June 30"), ("2020-09-30", "September 30, 2020")],
        ),
        ("15 and 16 December 2021", [("2021-12-15", "15"), ("2021-12-16", "16 December 2021")]),
        ("13-14 April 2016", [("2016-04-13", "13"), ("2016-04-14", "14 April 2016")]),
        ("9/28/12-10/31/12", [("2012-09-28", "9/28/12"), ("2012-10-31", "10/31/12")]),
        ("9/28/12 - 10/31/12", [("2012-09-28", "9/28/12"), ("2012-10-31", "10/31/12")]),
        ("Oct. 27-28, 1999", [("1999-10-27", "Oct. 27"), ("1999-10-28", "28, 1999")]),
    ],
)
def test_year_or_month_stated_by_the_next_date(text, expected):
    assert find(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("selling in mid-October 2018", [("2018-10-01", "October 2018", "day")]),
        ("Page 24   May 2004", [("2004-05-01", "May 2004", "day")]),
        ("ending December 31.\n\n1.10 Term", [("2026-12-31", "December 31", "year")]),
        ("completed by June", [("2026-06-01", "June", "day", "year")]),
    ],
)
def test_partial_dates_name_what_is_implied(text, expected):
    assert find(text) == expected
    assert find(text, strict=True) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5:00 p.m. EST on March 5, 2021", ("2021-03-05 17:00:00", "5:00 p.m. EST on March 5, 2021")),
        ("March 5, 2021 at 12:30 a.m., local time", ("2021-03-05 00:30:00", "March 5, 2021 at 12:30 a.m.")),
        ("2021-03-05T10:00:00Z", ("2021-03-05 10:00:00", "2021-03-05T10:00:00Z")),
        ("March 5, 2021 at 25:00", ("2021-03-05", "March 5, 2021")),
        ("13 p.m. on March 5, 2021", ("2021-03-05", "March 5, 2021")),
    ],
)
def test_time_of_day(text, expected):
    assert find(text) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "the parties may 5 times request",
        "Section 13 may not be assigned",
        "half (1/2) of the price, open 24/7, Quarters 2-5, form 10-12G",
        "exhibit_10-1.htm",
        "February 30, 2021",
        "no later than March 15 of the calendar year following the year",
        "each January 1 thereafter",
        "March 31, June 30 and December 31 of such year",
        "dated March __, 2021",
        "January 1, 20___",
    ],
)
def test_text_without_a_date(text):
    assert find(text) == []


def test_day_first():
    assert find("09/12/2022", day_first=True) == [("2022-12-09", "09/12/2022")]
    assert find("2022-09-12", day_first=True) == [("2022-09-12", "2022-09-12")]


def test_threshold_leaves_out_dates_with_a_guessed_year():
    text = "Signed on June 1, 2017, in effect from July 2017 until March 31."
    annotations = list(get_date_annotations(text, base_date=BASE_DATE))
    assert [a.implied_parts for a in annotations] == [(), ("day",), ("year",)]
    assert get_dates_list(text, base_date=BASE_DATE, threshold=0.8) == [
        datetime.date(2017, 6, 1),
        datetime.date(2017, 7, 1),
    ]


@pytest.mark.parametrize(
    "text",
    ["March 5" + " " * 50000 + "x", "March\n5" + "\n" * 50000, "March 1, " * 10000, "1 " * 50000, "first " * 10000],
    ids=["spaces", "lines", "months", "digits", "ordinals"],
)
def test_long_runs_finish_quickly(text):
    start = time.perf_counter()
    find_date_mentions(text)
    assert time.perf_counter() - start < 6
