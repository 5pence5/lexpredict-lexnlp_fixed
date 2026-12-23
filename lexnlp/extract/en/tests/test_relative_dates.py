"""Tests for dates given by their distance from another date."""

import datetime
import time

import pytest

from lexnlp.extract.en.relative_dates import add_offset, get_relative_date_annotation_list

HEAD = 'This Agreement is dated as of January 31, 2019 (the "Effective Date"). '


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the third (3rd) anniversary of the Effective Date", ("2022-01-31", {"year": 3}, "the Effective Date")),
        ("the 18-month anniversary of the Effective Date", ("2020-07-31", {"month": 18}, "the Effective Date")),
        ("one month after the Effective Date", ("2019-02-28", {"month": 1}, "the Effective Date")),
        ("ninety (90) days prior to the Effective Date", ("2018-11-02", {"day": 90}, "the Effective Date")),
        ("1 year and 6 months from the date hereof", ("2020-07-31", {"year": 1, "month": 6}, "the date hereof")),
        ("the tenth (10th) day after the Effective Date", ("2019-02-10", {"day": 10}, "the Effective Date")),
        ("the 5th business day following the date hereof", ("2019-02-07", {"business day": 5}, "the date hereof")),
        ("five years from March 5, 2020", ("2025-03-05", {"year": 5}, "March 5, 2020")),
        # Friday, February 1 is the first of them
        ("within 10 business days of the Effective Date", ("2019-02-14", {"business day": 10}, "the Effective Date")),
    ],
)
def test_date_is_computed(text, expected):
    (found,) = get_relative_date_annotation_list(HEAD + text)
    assert (str(found.date), found.offset, found.anchor_text) == expected
    assert found.is_estimate == ("business day" in found.offset)
    assert (HEAD + text)[slice(*found.coords)] == found.text
    assert (HEAD + text)[slice(*found.anchor_coords)] == found.anchor_text


@pytest.mark.parametrize(
    ("text", "anchor"),
    [
        ("within 30 days after receipt of the invoice, pay", "receipt of the invoice"),
        ("30 days after the Effective Date of the Merger", "the Effective Date of the Merger"),
        ("ten days before the Closing shall occur", "the Closing"),
    ],
)
def test_anchor_without_a_date(text, anchor):
    (found,) = get_relative_date_annotation_list(HEAD + text)
    assert (found.anchor_text, found.anchor_date, found.date) == (anchor, None, None)


@pytest.mark.parametrize(
    "text",
    ["30 days of vacation", "each anniversary of the Effective Date", "a term of 5 years", "the first day of May"],
)
def test_text_without_a_relative_date(text):
    assert not get_relative_date_annotation_list(HEAD + text)


@pytest.mark.parametrize(
    "head",
    [
        'March 5, 2019 (the "Closing Date") ... April 6, 2020 (the "Closing Date"). ',
        'Closing on March 5 (the "Closing Date"). ',
    ],
    ids=["two dates", "no year"],
)
def test_uncertain_anchor_gives_no_date(head):
    found = get_relative_date_annotation_list(head + "5 days after the Closing Date")
    assert found[-1].date is None


@pytest.mark.parametrize(
    "head",
    [
        "Notes issued pursuant to the Indenture dated as of May 1, 2001. ",
        "the Loan Agreement dated as of May 1, 2001, as amended. ",
    ],
)
def test_date_of_another_document_is_not_the_own_date(head):
    (found,) = get_relative_date_annotation_list(head + "30 days after the date hereof")
    assert found.date is None
    found = get_relative_date_annotation_list(
        head + "This Agreement is made as of June 1, 2005. 30 days after the date hereof"
    )
    assert str(found[-1].date) == "2005-07-01"


@pytest.mark.parametrize(
    "definition",
    ['"Start Date" means April 1, 2020.', "Start Date: April 1, 2020\n", 'commencing April 1, 2020 ("Start Date").'],
)
def test_ways_to_define_a_date(definition):
    found = get_relative_date_annotation_list(definition + " Six months after the Start Date")
    assert str(found[-1].date) == "2020-10-01"


def test_add_offset():
    leap_day = datetime.date(2020, 2, 29)
    assert add_offset(leap_day, {"year": 1}, "after") == datetime.date(2021, 2, 28)
    assert add_offset(leap_day, {"business day": 1}, "before") == datetime.date(2020, 2, 28)
    assert add_offset(leap_day, {"year": 9000}, "after") is None
    assert add_offset(leap_day, {"hour": 5}, "after") is None


@pytest.mark.parametrize("text", ["30 days after " * 3000, "30 days after " + "a" * 80000, "30 days" + " " * 80000])
def test_long_runs_finish_quickly(text):
    start = time.perf_counter()
    get_relative_date_annotation_list(text)
    assert time.perf_counter() - start < 6
