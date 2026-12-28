# SPDX-License-Identifier: MIT
"""A pair of bounds can contain two units, and a sum can use the same units."""

from datetime import UTC, date, datetime, timedelta
from decimal import Inexact, Rounded, localcontext

import pytest

from lexnext import DurationValue, RangeValue, extract
from lexnext.extractors.deadlines.plugin import DeadlineRule
from lexnext.extractors.deadlines.timeline import timeline


@pytest.mark.parametrize(
    ("amount", "first", "last"),
    [
        ("between thirty days and ninety days", "2028-10-02", "2028-12-01"),
        ("between 90 and 30 days", "2028-10-02", "2028-12-01"),
        ("between 4 weeks and 90 days", "2028-10-02", "2028-12-03"),
        ("between 90 days and 4 weeks", "2028-10-02", "2028-12-03"),
        ("between 1 year and 2 months", "2027-12-31", "2028-10-31"),
        ("between two months and one year", "2027-12-31", "2028-10-31"),
        ("between 1 quarter and 1 year", "2027-12-31", "2028-09-30"),
        ("from 30 days to 90 days", "2028-10-02", "2028-12-01"),
        ("30 days through 90 days", "2028-10-02", "2028-12-01"),
        ("30 days \u2013 90 days", "2028-10-02", "2028-12-01"),
        ("at least 3 months and no more than 1 year", "2027-12-31", "2028-09-30"),
        ("between 30 clear days and 90 clear days", "2028-10-01", "2028-11-30"),
        ("at least 30 days and at most 90 days", "2028-10-02", "2028-12-01"),
        ("no earlier than 90 days and no later than 30 days", "2028-10-02", "2028-12-01"),
        ("not more than 90 days nor less than 30 days", "2028-10-02", "2028-12-01"),
        ("less than 28 days, but more than 10 days", "2028-12-04", "2028-12-20"),
        ("less than 90 and more than 30 days", "2028-10-03", "2028-11-30"),
        ("in excess of 30 days but under 90 days", "2028-10-03", "2028-11-30"),
        ("under 90 days and more than 30 days", "2028-10-03", "2028-11-30"),
        ("at least 30 days but under 90 days", "2028-10-03", "2028-12-01"),
        ("not in excess of 90 and not under 30 days", "2028-10-02", "2028-12-01"),
        ("at least 30 and at most 90 days", "2028-10-02", "2028-12-01"),
        ("more than 1 month and less than 3 months", "2028-10-01", "2028-11-29"),
        ("more than 2 weeks and at most 6 weeks", "2028-11-19", "2028-12-16"),
        ("more than 10 clear days and less than 28 clear days", "2028-12-03", "2028-12-19"),
    ],
)
def test_count_each_end_from_the_event(amount: str, first: str, last: str) -> None:
    (e,) = timeline(f"Seller must give notice {amount} before December 31, 2028.")
    assert e.window_start
    assert e.window_start.date.isoformat() == first
    assert e.due
    assert e.due.date.isoformat() == last


def test_source_and_value_include_both_units() -> None:
    words = "four weeks and 90 calendar days"
    text = f"Give notice between {words} after the Closing."
    result = extract(text, locale="en", kinds={"duration", "deadline"})
    (amount,) = result.of_kind("duration")
    assert amount.text == words
    assert isinstance(amount.value, RangeValue)
    low, high = amount.value.low, amount.value.high
    assert isinstance(low, DurationValue)
    assert isinstance(high, DurationValue)
    assert (low.unit, low.count, high.unit, high.count) == ("day", 28, "day", 90)
    (entry,) = timeline(text, {"Closing": date(2028, 1, 1)})
    assert entry.window_start
    assert entry.window_start.date == date(2028, 1, 29)
    assert entry.due
    assert entry.due.date == date(2028, 3, 31)


@pytest.mark.parametrize(
    "amount",
    [
        "between one month and 90 days",
        "between 30 business days and 45 calendar days",
        "between 30 days and 45 clear days",
        "between thirty (10) days and 60 days",
        "between thirty (90) and sixty (60) days",
        "at least 90 days but no more than 30 days",
        "no more than 30 days nor less than 90 days",
        "at least 3 months and no more than 120 days",
        "at least 30 days or at most 60 days",
        "more than 30 days and less than 31 days",
        "more than 90 and less than 30 days",
        "more than 1 year and at most 12 months",
        "less than 0 months",
    ],
)
def test_do_not_pick_one_bound_or_sort_impossible_limits(amount: str) -> None:
    text = f"Give notice {amount} before December 31, 2028."
    (entry,) = timeline(text)
    assert entry.due is None
    assert entry.missing_code == "conflict"
    assert amount.split()[1] in text[entry.start : entry.end]


def test_a_range_is_not_a_sum_even_with_a_short_decimal_context() -> None:
    start = datetime(2028, 3, 1, 12, tzinfo=UTC)
    with localcontext(prec=2) as context:
        context.traps[Inexact] = context.traps[Rounded] = True
        (window,) = timeline(
            "File between 1 second and 77 minutes after receipt.", {"receipt": start}
        )
        (total,) = timeline("File 77 minutes and 1 second after receipt.", {"receipt": start})
    assert window.window_start
    assert window.window_start.date == start + timedelta(seconds=1)
    assert window.due
    assert window.due.date == start + timedelta(minutes=77)
    assert total.due
    assert total.due.date == start + timedelta(minutes=77, seconds=1)
    assert total.window_start is None


@pytest.mark.parametrize(
    ("condition", "expected", "meaning"),
    [
        ("more than one month", date(2024, 3, 1), "earliest"),
        ("less than one month", date(2024, 2, 28), "latest"),
        ("not more than one month", date(2024, 2, 29), "latest"),
        ("not less than one month", date(2024, 2, 29), "earliest"),
        ("less than two weeks", date(2024, 2, 13), "latest"),
        ("more than three days", date(2024, 2, 4), "earliest"),
    ],
)
def test_strict_limits_move_one_day_after_counting(
    condition: str, expected: date, meaning: str
) -> None:
    (entry,) = timeline(f"Buyer must file {condition} after January 31, 2024.")
    assert entry.due
    assert entry.due.date == expected
    assert entry.meaning == meaning


def test_strict_bounds_in_the_source_and_in_a_report_on_just_the_final_day() -> None:
    text = "Pay more than 1 month and less than 3 months before the end of each quarter."
    facts = extract(text, locale="en", kinds={"duration", "deadline"})
    (span,) = facts.of_kind("duration")
    (deadline,) = facts.of_kind("deadline")
    assert deadline.text.startswith("more than 1 month and less than 3 months")
    assert dict(deadline.attributes)["lower_open"] is True
    assert dict(deadline.attributes)["upper_open"] is True
    assert isinstance(span.value, RangeValue)
    assert not span.value.low_inclusive
    assert not span.value.high_inclusive
    final = date(2024, 2, 28)
    (entry,) = timeline(text, window=(final, final))
    assert entry.window_start
    assert entry.window_start.date == date(2024, 1, 1)
    assert entry.due
    assert entry.due.date == final


def test_strict_single_month_in_a_report_on_just_the_final_day() -> None:
    final = date(2024, 2, 1)
    (entry,) = timeline(
        "Pay more than one month after the end of each calendar quarter.", window=(final, final)
    )
    assert entry.due
    assert entry.due.date == final


def test_delivery_before_a_date_is_a_deadline_even_with_a_definite_article() -> None:
    text = (
        "The Supplier shall deliver the goods between 30 clear days and 90 clear days "
        "before December 31, 2028."
    )
    result = extract(text, locale="en", kinds={"deadline", "period.lookback"})
    assert not result.of_kind("period.lookback")
    (deadline,) = result.of_kind("deadline")
    assert dict(deadline.attributes)["clear_days"] is True


@pytest.mark.parametrize(
    ("words", "meaning", "due"),
    [
        ("earlier than 30 days before", "latest", date(2028, 11, 30)),
        ("no earlier than 30 days before", "earliest", date(2028, 12, 1)),
        ("later than 30 days before", "earliest", date(2028, 12, 2)),
        ("no later than 30 days before", "latest", date(2028, 12, 1)),
        ("earlier than 30 days after", "latest", date(2029, 1, 29)),
        ("later than 30 days after", "earliest", date(2029, 1, 31)),
        ("not later than 30 days after", "latest", date(2029, 1, 30)),
        ("at most 30 days before", "earliest", date(2028, 12, 1)),
        ("at most 30 days after", "latest", date(2029, 1, 30)),
        ("under 30 days after", "latest", date(2029, 1, 29)),
        ("in excess of 30 days after", "earliest", date(2029, 1, 31)),
    ],
)
def test_distinguish_a_limit_on_the_date_from_one_on_the_distance(
    words: str, meaning: str, due: date
) -> None:
    (entry,) = timeline(f"Seller shall deliver the goods {words} December 31, 2028.")
    assert entry.meaning == meaning
    assert entry.due
    assert entry.due.date == due


@pytest.mark.parametrize(
    "words",
    [
        "30 or 60 days",
        "sixty or thirty days",
        "either 30, 60 or 90 days",
        "30 days or 60 days",
        "30 days, or within 60 days",
        "30 days or, if rejected, 60 days",
        "one month or 45 days",
    ],
)
def test_a_choice_of_lengths_does_not_create_an_enforceable_window(words: str) -> None:
    text = f"Buyer must respond within {words} after December 31, 2028."
    (entry,) = timeline(text)
    assert entry.due is None
    assert entry.missing_code == "choice"
    assert " or" in text[entry.start : entry.end]
    (deadline,) = extract(text, locale="en", kinds={"deadline"}).of_kind("deadline")
    assert " or" in deadline.text
    assert isinstance(deadline.value, DeadlineRule)
    assert deadline.value.offset is None


def test_the_duration_lists_both_alternatives_in_source_order() -> None:
    text = "Pay within either sixty or thirty business days after delivery."
    (duration,) = extract(text, locale="en", kinds={"duration"}).of_kind("duration")
    assert duration.value is None
    assert duration.attribute("choices") == "60, 30"
    assert duration.text == "sixty or thirty business days"


@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("first", ["a month", "between a month and two months"])
def test_an_article_can_start_an_alternative(first: str, side: str) -> None:
    text = f"The Supplier shall deliver the goods {first}, or 30 days {side} December 31, 2028."
    (entry,) = timeline(text)
    assert entry.due is None
    assert entry.missing_code == "choice"
    assert "a month" in text[entry.start : entry.end]


def test_two_independent_events_keep_their_own_durations() -> None:
    text = "Pay within 30 days after delivery, or 5 days after receipt, whichever is sooner."
    result = extract(text, locale="en", kinds={"deadline"})
    deadlines = [e.value for e in result if isinstance(e.value, DeadlineRule)]
    assert [d.offset.count for d in deadlines if d.offset] == [30, 5]


@pytest.mark.parametrize("blank", ["[TBD]", "[TBC]", "TBA", "[to be determined]", "[to be agreed]"])
def test_unfilled_period_does_not_turn_its_trigger_into_a_deadline(blank: str) -> None:
    text = f"The Supplier shall deliver the goods within {blank} days after December 31, 2028."
    (entry,) = timeline(text)
    assert entry.missing_code == "blank"
    assert entry.due is None
    (deadline,) = extract(text, locale="en", kinds={"deadline"}).of_kind("deadline")
    assert blank in deadline.text
    assert isinstance(deadline.value, DeadlineRule)
    assert deadline.value.offset is None
