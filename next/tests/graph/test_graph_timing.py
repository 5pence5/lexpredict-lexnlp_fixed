# SPDX-License-Identifier: MIT

import pytest

from lexnext.graph import Length
from lexnext.graph.timing import read_length, read_relation
from tests.clock import least_seconds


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


@pytest.mark.parametrize(
    "words", ["\u017fix days", "twenty f\u0131ve hours", "two \u017feconds", "one m\u0131nute"]
)
def test_non_dictionary_lookalikes_do_not_raise_or_silently_change_counts(words):
    assert read_length(words) is None


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ("THIRTY\u00a0FIVE DAYS", Length(35, "day")),
        ("\u0661\u0662\u202fHOURS", Length(12, "hour")),
        ("ONE SECOND\u00a0after notice", Length(1 / 3600, "hour")),
    ],
)
def test_case_folding_preserves_unicode_spacing_and_digits(words, expected):
    reading = read_length(words)
    assert reading is not None
    assert reading[0] == expected


def test_years_and_months_compare_exactly():
    year = Length(1, "year")
    assert Length(12, "month").fits(year) == "yes"
    assert year.fits(Length(12, "month")) == "yes"
    assert Length(13, "month").fits(year) == "no"


@pytest.mark.parametrize(
    ("words", "relation"),
    [
        ("no more than 30 days after payment", "within"),
        ("more than 30 days after payment", "after"),
        ("for more than 30 days", "during"),
        ("within 30 days of receiving notice", "within"),
        ("upon 30 days' written notice", "at_least_before"),
        ("no later than 30 days prior to termination", "at_least_before"),
        ("no later than 30 days after notice", "within"),
        ("at least 30 days after notice", "after"),
        ("no later than 1 May 2027", "by"),
        ("by the date stated in the notice", "by"),
        ("on or after 1 May 2027", "not_before"),
        ("after 1 May 2027", "after"),
        ("at 11.30 am on 1 May 2027", "on"),
        ("until the date stated in the notice", "during"),
        ("before delivery by the Supplier", "before"),
    ],
)
def test_direction_depends_on_the_lead_and_what_the_number_measures(words, relation):
    assert read_relation(words) == relation


@pytest.mark.parametrize("text", ["one" + " " * 60_000, "one " * 20_000, "1,000," * 15_000])
def test_odd_text_is_read_quickly(text):
    assert least_seconds(lambda: read_length(text), 1) < 1
