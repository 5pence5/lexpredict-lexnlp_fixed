"""Regression tests for dates which were missed, misread or reported at the wrong position."""

import datetime

import pytest

from lexnlp.extract.de.dates import get_date_annotations as get_de_date_annotations
from lexnlp.extract.en.dates import get_date_annotations

BASE_DATE = datetime.datetime(2026, 1, 1)


def get_dates(text: str) -> list[tuple[str, str]]:
    return [
        (str(a.date)[:10], text[a.coords[0] : a.coords[1]]) for a in get_date_annotations(text, base_date=BASE_DATE)
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("made on the 2nd day of June, 2008", [("2008-06-02", "2nd day of June, 2008")]),
        ("made on the 20t h day of November, 2001", [("2001-11-20", "20t h day of November, 2001")]),
        ("the twenty-first day of March, 2021", [("2021-03-21", "twenty-first day of March, 2021")]),
        ("signed 19 Jan. 1998", [("1998-01-19", "19 Jan. 1998")]),
        ("June 1, 2017, June 2, 2017", [("2017-06-01", "June 1, 2017"), ("2017-06-02", "June 2, 2017")]),
        (
            "Date: November 5, 2019 Date: November 6, 2019",
            [("2019-11-05", "November 5, 2019"), ("2019-11-06", "November 6, 2019")],
        ),
        ("May 14, 2015 10,000 shares", [("2015-05-14", "May 14, 2015")]),
    ],
)
def test_complete_dates(text, expected):
    assert get_dates(text) == expected


@pytest.mark.parametrize(
    "text",
    ["ends on March 31 of each year", "dated this ___ day of March, 2021", "file DS/CS-3957/14/Issue 7"],
)
def test_text_which_is_not_a_date(text):
    assert get_dates(text) == []


def test_section_number_is_not_the_year():
    assert all(not date.startswith("2010") for date, _ in get_dates("ending December 31. 1.10 Calendar Quarter"))


def test_german_dates_joined_by_und_keep_their_positions():
    text = "Zahlung am 1. Februar 2020 und am 3. März 2021 fällig"
    found = [(str(a.date)[:10], text[a.coords[0] : a.coords[1]].strip()) for a in get_de_date_annotations(text)]
    assert [date for date, _ in found] == ["2020-02-01", "2021-03-03"]
    assert "1. Februar 2020" in found[0][1]
    assert "3. März 2021" in found[1][1]
