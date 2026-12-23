"""Tests for times of day and their zones."""

import datetime
import time

import pytest

from lexnlp.extract.en.dates import get_date_annotations
from lexnlp.extract.en.times import get_time_annotation_list, get_time_list

NEW_YORK, LONDON = "America/New_York", "Europe/London"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("by 5:00 p.m., New York City time, on", ("17:00:00", NEW_YORK, "5:00 p.m., New York City time")),
        ("at 11:00\na.m. (London time) two", ("11:00:00", LONDON, "11:00\na.m. (London time)")),
        ("12:00 noon, New York, New York time", ("12:00:00", NEW_YORK, "12:00 noon, New York, New York time")),
        ("12:01 a.m. prevailing Eastern Time", ("00:01:00", NEW_YORK, "12:01 a.m. prevailing Eastern Time")),
        ("before 5 pm EST", ("17:00:00", NEW_YORK, "5 pm EST")),
        ("at midnight on", ("00:00:00", None, "midnight")),
        ("at 5.30 pm on", ("17:30:00", None, "5.30 pm")),
        ("from 17:00 hours", ("17:00:00", None, "17:00 hours")),
        ("by 10:30 on", ("10:30:00", None, "10:30")),
        ("6 p.m. at that time", ("18:00:00", None, "6 p.m.")),
    ],
)
def test_times(text, expected):
    (found,) = get_time_annotation_list(text)
    assert (str(found.time), found.time_zone, found.text) == expected
    assert text[slice(*found.coords)] == found.text


def test_place_which_is_not_known_keeps_its_words():
    (found,) = get_time_annotation_list("5 p.m. Lisbon time")
    assert (found.time_zone, found.time_zone_text) == (None, "Lisbon time")


def test_zone_stated_once_for_a_range():
    assert get_time_list("9:00 a.m. to 5:00 p.m., London time") == [
        (datetime.time(9), LONDON),
        (datetime.time(17), LONDON),
    ]
    assert get_time_list("9:00 a.m. on Monday. The 5:00 p.m., London time")[0][1] is None


@pytest.mark.parametrize("text", ["a ratio of 10:30", "13:00 p.m.", "at 10:75", "$5:00", "John 3:16"])
def test_text_without_a_time(text):
    assert not get_time_annotation_list(text)


@pytest.mark.parametrize(
    ("text", "hour"),
    [("5:00 p.m., London time, on March 5, 2019", 17), ("March 5, 2019 at 11:00 a.m. London time", 11)],
)
def test_dated_time_names_its_zone(text, hour):
    (found,) = get_date_annotations(text)
    assert (found.date, found.time_zone) == (datetime.datetime(2019, 3, 5, hour), LONDON)


@pytest.mark.parametrize("text", ["5 pm A B C " * 9000, "5 pm" + " " * 90000 + "x", "noon, " * 15000, "5:00 " * 18000])
def test_long_runs_finish_quickly(text):
    start = time.perf_counter()
    get_time_annotation_list(text)
    assert time.perf_counter() - start < 6
