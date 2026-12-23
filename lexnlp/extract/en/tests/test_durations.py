#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Duration unit tests for English.

This module implements unit tests for the duration extraction functionality in English.

Todo:
    * Better testing for exact test in return sources
    * More pathological and difficult cases

"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# Imports
from decimal import Decimal

import pytest

from lexnlp.extract.en.durations import get_duration_annotations_list, get_durations
from lexnlp.tests import lexnlp_tests


def test_get_durations():
    """
    Run extraction tests for English duration parsing using predefined test cases.

    Invokes the shared extraction test harness with get_durations, expecting no source strings
    and converting expected tuples of (unit, duration_units, duration_days) into the form
    (unit, Decimal(duration_units), Decimal(duration_days)) for comparison.
    """
    lexnlp_tests.test_extraction_func_on_test_data(
        func=get_durations,
        return_sources=False,
        expected_data_converter=lambda expected: [
            (
                unit,
                Decimal(duration_units),
                Decimal(duration_days),
            )
            for unit, duration_units, duration_days in expected
        ],
    )


def test_get_durations_source():
    """
    Run extraction tests that verify duration tokens include expected unit, numeric values, and source identifiers.

    The test converts expected numeric strings to Decimal objects for the duration units and duration days, and enables source reporting when calling the extraction test helper.
    """
    lexnlp_tests.test_extraction_func_on_test_data(
        func=get_durations,
        return_sources=True,
        expected_data_converter=lambda expected: [
            (
                unit,
                Decimal(duration_units),
                Decimal(duration_days),
                source,
            )
            for unit, duration_units, duration_days, source in expected
        ],
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("within 10 business days of", [("business day", 10, 14)]),
        ("within ten (10) Banking Days of", [("business day", 10, 14)]),
        ("within 3 full working days of", [("business day", 3, Decimal("4.2"))]),
        ("within 10 calendar days of", [("day", 10, 10)]),
        ("within 10 consecutive days of", [("day", 10, 10)]),
        # a business day is a part of a week, but not a part or a multiple of a calendar day
        ("within 2 weeks and 3 business days of", [("day", Decimal("18.2"), Decimal("18.2"))]),
        ("10 business days, 5 days", [("business day", 10, 14), ("day", 5, 5)]),
    ],
)
def test_business_days_are_not_calendar_days(text, expected):
    assert list(get_durations(text)) == expected


@pytest.mark.parametrize(
    ("text", "stated"),
    [
        ("within 10 business days of", {"business day": 10}),
        ("within 2 weeks and 3 business days of", {"week": 2, "business day": 3}),
        ("within 10 days of", None),
        ("within 2 weeks and 3 days of", None),
    ],
)
def test_callers_can_tell_business_days(text, stated):
    (annotation,) = get_duration_annotations_list(text)
    assert annotation.has_business_days == bool(stated)
    if stated:
        assert annotation.value_dict == stated


def test_number_in_front_of_the_number_is_not_added():
    assert list(get_durations("from April 1, 2020 Six months")) == [("month", 6, 180)]
    assert list(get_durations("the first four weeks", return_sources=True)) == [("week", 4, 28, "four weeks")]
    assert list(get_durations("the twenty first day", include_positions=True)) == [("day", 21, 21)]


@pytest.mark.parametrize(
    "text",
    [
        "the 2010 calendar year",
        "$250,000.00   Year 2",
        "01-Jun-21\nBusiness Days: Monday",
        "Section 5 Any Business Day",
    ],
)
def test_other_numbers_in_front_of_a_unit(text):
    assert not list(get_durations(text))


@pytest.mark.parametrize("text", ["the fifth business day", "the twenty-first day", "the third anniversary"])
def test_points_in_time_are_left_out_unless_asked_for(text):
    assert not get_duration_annotations_list(text)
    (annotation,) = get_duration_annotations_list(text, include_positions=True)
    assert annotation.is_position


@pytest.mark.parametrize(
    ("text", "amount"),
    [
        ("two London Banking Days", 2),
        ("10 New York business days", 10),
        ("three U.S. Government Securities Business Days", 3),
    ],
)
def test_business_days_of_a_place(text, amount):
    assert [d[:2] for d in get_durations(text)] == [("business day", amount)]
