# SPDX-License-Identifier: MIT
import time

import pytest

from lexnext.graph import Length
from lexnext.graph.timing import read_length


@pytest.mark.parametrize(
    ("text", "value", "unit"),
    [("one hundred and twenty days", 120, "day"), ("one hundred twenty days", 120, "day"),
     ("two hundred days", 200, "day"), ("1,000 days", 1000, "day"),
     ("one thousand two hundred hours", 1200, "hour"), ("half a year", 0.5, "year"),
     ("a year and a half", 1.5, "year"), ("one and a half years", 1.5, "year"),
     ("a couple of weeks", 2, "week"), ("a fortnight", 2, "week"),
     ("twenty or thirty days", 30, "day"), ("a hundred days", 100, "day")],
)  # fmt: skip
def test_numbers_are_read_whole(text, value, unit):
    found = read_length(text)
    assert found
    assert found[0] == Length(value, unit)
    assert text[slice(*found[1])].endswith(text[-4:])


def test_a_fraction_is_not_read_as_its_last_figure():
    assert read_length("within 1/2 years") is None


def test_years_and_months_compare_exactly():
    year = Length(1, "year")
    assert Length(12, "month").fits(year) == "yes"
    assert year.fits(Length(12, "month")) == "yes"
    assert Length(13, "month").fits(year) == "no"


@pytest.mark.parametrize("text", ["one" + " " * 60_000, "one " * 20_000, "1,000," * 15_000])
def test_odd_text_is_read_quickly(text):
    start = time.perf_counter()
    read_length(text)
    assert time.perf_counter() - start < 1
