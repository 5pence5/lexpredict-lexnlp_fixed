# SPDX-License-Identifier: MIT
"""Calendar limits and exact term arithmetic."""

from datetime import date
from decimal import Decimal, Inexact, Rounded, localcontext

import pytest

from lexnext import DateValue, DurationValue
from lexnext.extractors.keyfacts.notice import read_notice
from lexnext.extractors.keyfacts.term import Lasting, Times, add, last_day, lengths_in


def test_notice_keeps_the_excluded_ends_of_a_single_duration_range() -> None:
    text = "Give notice less than 90 days and more than 30 days before expiration."
    window = Lasting(
        text.index("90"),
        text.index(" before"),
        DurationValue(Decimal(30), "day"),
        maximum=DurationValue(Decimal(90), "day"),
        lower_open=True,
        upper_open=True,
    )
    times = Times([], [], windows=[window])
    notice = read_notice(text, 0, len(text), times, own=True)
    assert notice
    assert notice.strict
    assert notice.maximum_strict
    attrs = notice.attributes(DateValue(2028, 12, 31), automatic=True)
    assert attrs["first_day"] == "2028-10-03"
    assert attrs["last_day"] == "2028-11-30"


def test_local_lengths_include_ties_at_the_start_and_stop_before_the_next_sentence() -> None:
    lengths = [
        Lasting(0, 5, None),
        Lasting(6, 8, DurationValue(Decimal(1), "year")),
        Lasting(6, 9, DurationValue(Decimal(12), "month")),
        Lasting(10, 18, None),
        Lasting(25, 30, None),
    ]
    for start in range(31):
        for end in range(start, 32):
            assert lengths_in(lengths, start, end) == [x for x in lengths if start <= x.start < end]


def test_a_choice_without_a_single_length_still_deserves_a_warning() -> None:
    text = "Notice of non-renewal 30 or 60 days before the end of the term."
    item = Lasting(text.index("30"), text.index(" before"), None, "two alternative lengths")
    notice = read_notice(text, 0, len(text), Times([], [item]), own=True)
    assert notice
    assert notice.attributes(DateValue(2028, 12, 31), automatic=True) == {
        "doubt": "two alternative lengths"
    }


@pytest.mark.parametrize("unit", ["day", "week", "month", "quarter", "year"])
def test_a_term_must_fit_in_the_calendar(unit: str) -> None:
    length = DurationValue(Decimal(1), unit)
    assert add(date.max, length) is None
    assert last_day(DateValue(1, 1, 1), length) is None
    for count in [Decimal(-1), Decimal("-1e100"), Decimal("1e100")]:
        unsuitable = DurationValue(count, unit)
        assert add(date(2028, 3, 1), unsuitable) is None
        assert last_day(DateValue(2028, 3, 1), unsuitable) is None


def test_the_endpoints_of_the_calendar_can_still_be_used() -> None:
    week = DurationValue(Decimal(1), "week")
    assert add(date(9999, 12, 24), week) == date.max
    assert last_day(DateValue(1, 1, 8), week) == date.min


def test_a_fractional_year_must_give_an_exact_number_of_months() -> None:
    with localcontext() as context:
        context.prec = 1
        context.traps[Inexact] = context.traps[Rounded] = True
        assert add(date(2023, 11, 30), DurationValue(Decimal("0.25"), "year")) == date(2024, 2, 29)
        assert add(date(2024, 2, 29), DurationValue(Decimal("1.5"), "year")) == date(2025, 8, 29)
        assert add(date(2020, 1, 1), DurationValue(Decimal("0.333333333"), "year")) is None
        assert add(date(2020, 1, 1), DurationValue(Decimal("1e-5000"), "year")) is None
        assert last_day(DateValue(2024, 3, 31), DurationValue(Decimal(1), "month")) == date(
            2024, 2, 29
        )
