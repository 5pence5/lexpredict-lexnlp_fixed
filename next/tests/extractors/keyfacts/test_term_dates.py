# SPDX-License-Identifier: MIT
"""Calendar limits and exact term arithmetic."""

from datetime import date
from decimal import Decimal, Inexact, Rounded, localcontext

import pytest

from lexnext import DateValue, DurationValue
from lexnext.extractors.keyfacts.term import add, last_day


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
