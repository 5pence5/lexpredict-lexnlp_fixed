"""Counting days. Expected dates are worked out by hand or come from the sources named."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

import lexnext
from lexnext import DurationValue, Registry
from lexnext.extractors.deadlines.calendars import get_calendar
from lexnext.extractors.deadlines.compute import add_months, count_from
from lexnext.extractors.deadlines.plugin import DeadlineRule, TimeExtractor, register
from lexnext.extractors.deadlines.timeline import timeline
from lexnext.testing import check_extractor, check_hostile, check_scaling

NEW_YORK = get_calendar("US-NY")


def length(count: int | str, unit: str = "day", *, business: bool = False) -> DurationValue:
    return DurationValue(Decimal(count), unit, business)


def test_the_day_of_the_event_does_not_count() -> None:
    # New York General Construction Law s.20: the day from which the reckoning is made is excluded.
    assert count_from(date(2026, 3, 2), length(10)).date == date(2026, 3, 12)
    assert count_from(date(2026, 3, 2), length(10), include_event_day=True).date == date(
        2026, 3, 11
    )


@pytest.mark.parametrize(
    ("start", "months", "end"),
    [
        # New York General Construction Law s.30: the last day when the month is too short.
        (date(2026, 1, 31), 1, date(2026, 2, 28)),
        (date(2024, 1, 31), 1, date(2024, 2, 29)),
        (date(2026, 9, 30), 4, date(2027, 1, 30)),
        (date(2024, 2, 29), 12, date(2025, 2, 28)),
        (date(2026, 3, 31), -1, date(2026, 2, 28)),
        (date(2026, 1, 15), -1, date(2025, 12, 15)),
    ],
)
def test_months(start: date, months: int, end: date) -> None:
    assert add_months(start, months) == end


def test_business_days_skip_weekends_and_holidays() -> None:
    # Thursday 2 July 2026; Independence Day is a Saturday, which New York banks do not move.
    assert count_from(date(2026, 7, 2), length(2, business=True), calendar=NEW_YORK).date == date(
        2026, 7, 6
    )
    # Christmas Day 2026 is a Friday.
    due = count_from(date(2026, 12, 24), length(1, business=True), calendar=NEW_YORK)
    assert due.date == date(2026, 12, 28)
    back = count_from(date(2026, 12, 28), length(1, business=True), "before", calendar=NEW_YORK)
    assert back.date == date(2026, 12, 24)


def test_business_days_that_include_the_event_day() -> None:
    monday = date(2026, 3, 2)
    one = count_from(monday, length(1, business=True), calendar=NEW_YORK, include_event_day=True)
    assert one.date == monday
    saturday = date(2026, 3, 7)
    one = count_from(saturday, length(1, business=True), calendar=NEW_YORK, include_event_day=True)
    assert one.date == date(2026, 3, 9)


def test_roll_rules() -> None:
    start = date(2026, 1, 1)  # 30 days later is Saturday 31 January
    options = {"calendar": NEW_YORK}
    assert count_from(start, length(30), roll="next", **options).date == date(2026, 2, 2)
    assert count_from(start, length(30), roll="previous", **options).date == date(2026, 1, 30)
    assert count_from(start, length(30), roll="modified_next", **options).date == date(2026, 1, 30)
    plain = count_from(start, length(30), **options)
    assert plain.date == date(2026, 1, 31)
    assert any("no rule moves it" in note for note in plain.assumptions)


def test_hours() -> None:
    noon = datetime(2026, 3, 2, 12)
    assert count_from(noon, length(36, "hour")).date == datetime(2026, 3, 4)
    with pytest.raises(ValueError, match="need a datetime"):
        count_from(date(2026, 3, 2), length(36, "hour"))
    with pytest.raises(ValueError, match="part of a month"):
        count_from(noon, length("1.5", "month"))


@pytest.mark.parametrize(
    "text",
    [
        "The Seller shall report within 5 days of delivery.",
        "The Seller shall report within 5 days after the end of each month.",
    ],
)
@pytest.mark.parametrize(
    "bounds",
    [
        (date(2027, 6, 1), datetime(2027, 6, 30)),
        (datetime(2027, 6, 1, tzinfo=UTC), date(2027, 6, 30)),
        (datetime(2027, 6, 1), datetime(2027, 6, 30, tzinfo=UTC)),
        (datetime(2027, 6, 1), datetime(2027, 6, 30)),
        (datetime(2027, 6, 1, tzinfo=UTC), datetime(2027, 6, 30, tzinfo=UTC)),
    ],
)
def test_window_uses_local_calendar_days(text: str, bounds: tuple[date, date]) -> None:
    days = date(2027, 6, 1), date(2027, 6, 30)
    assert timeline(text, window=bounds) == timeline(text, window=days)


def test_invalid_window_precedes_counting() -> None:
    with pytest.raises(ValueError, match="first day"):
        timeline("Report on closing.", window=(date(2027, 6, 1),))
    with pytest.raises(TypeError, match="window endpoints"):
        timeline("Report on closing.", window=("2027-06-01", date(2027, 6, 1)))


def test_timed_events_still_work_with_a_window_of_calendar_days() -> None:
    text = (
        "The Seller shall report within 5 hours after delivery. "
        "The Buyer shall pay within 3 hours of approval. "
        "The Buyer shall collect the goods within 2 days of delivery."
    )
    given = {
        "delivery": datetime(2027, 6, 30, 23, 15, tzinfo=UTC),
        "approval": datetime(2027, 6, 30, 22, 30),
    }
    entries = timeline(text, given, window=(date(2027, 6, 1), date(2027, 6, 30)))
    assert [e.due.date for e in entries if e.due] == [
        datetime(2027, 7, 1, 4, 15, tzinfo=UTC),
        datetime(2027, 7, 1, 1, 30),
        date(2027, 7, 2),
    ]


CONTRACT = (
    'This Agreement is dated as of March 2, 2020 (the "Effective Date"). "Business Day" means a '
    "day other than a Saturday, Sunday or a day on which banks in New York are closed. If a "
    "payment falls due on a day that is not a Business Day, it shall be made on the next "
    "Business Day. The Supplier shall deliver the plan within ten (10) Business Days after the "
    "Effective Date. The Buyer shall pay within 30 days after receipt of the invoice. The "
    "Licensee shall report within 45 days after the end of each calendar quarter. The option "
    "lapses five days after the expiration of 60 days following the Effective Date. The parties "
    "shall meet within [***] days after the Closing. Seller shall ship within 5 days after the "
    "Closing."
)


def test_timeline() -> None:
    entries = timeline(
        CONTRACT,
        {"receipt of the invoice": date(2020, 5, 1)},
        window=(date(2020, 1, 1), date(2020, 6, 30)),
    )
    found = [
        (CONTRACT[e.start :][:12], e.meaning, e.due.date if e.due else e.missing) for e in entries
    ]
    assert found == [
        ("ten (10) Bus", "latest", date(2020, 3, 16)),
        ("30 days afte", "latest", date(2020, 6, 1)),  # 31 May 2020 is a Sunday
        ("45 days afte", "latest", date(2020, 2, 14)),
        ("45 days afte", "latest", date(2020, 5, 15)),
        ("five days af", "on", date(2020, 5, 6)),
        ("60 days foll", "on", date(2020, 5, 1)),
        ("[***] days a", "latest", "the length of the period is blank"),
        ("5 days after", "latest", "the date of the event is not known"),
    ]


def test_timeline_explains_itself() -> None:
    entry = timeline(CONTRACT)[0]
    assert entry.due is not None
    assert entry.due.steps == (
        'the contract sets "Effective Date" as 2020-03-02',
        "start from 2020-03-02",
        "add 10 business days (US-NY)",
    )


def test_notice_range_gives_both_ends() -> None:
    text = (
        "Tenant must give notice not more than 60 days nor less than 30 days before December 31, "
        "2026."
    )
    (entry,) = timeline(text)
    assert entry.due is not None
    assert entry.window_start is not None
    assert (entry.window_start.date, entry.due.date) == (date(2026, 11, 1), date(2026, 12, 1))


def test_timeline_names_missing_holidays() -> None:
    text = (
        '"Business Day" means a day on which banks in Tokyo are open. '
        "Buyer shall pay within 5 Business Days after June 1, 2026."
    )
    (entry,) = timeline(text)
    assert entry.due is not None
    assert "holidays in Tokyo are not included" in entry.due.assumptions


def test_far_dates_do_not_crash() -> None:
    (entry,) = timeline("within 99999 months after June 1, 2026.")
    assert entry.due is None
    assert entry.missing


def test_repeating_deadlines_can_reach_the_last_calendar_day() -> None:
    window = (date.max, date.max)
    (entry,) = timeline("The Buyer shall pay by the last day of each month.", window=window)
    assert entry.due is not None
    assert entry.due.date == date.max
    # The December payment overflows. It must not displace the November
    # payment due on December 3 or give a spurious error in another window.
    text = "The Buyer shall pay within 3 days after the end of each month."
    for start, end in (window, (date(9999, 11, 21), date(9999, 11, 23))):
        (later,) = timeline(text, window=(start, end))
        assert later.due is None
        assert later.missing_code == "window"
    (last,) = timeline(text, window=(date(9999, 12, 3), date.max))
    assert last.due is not None
    assert last.due.date == date(9999, 12, 3)


@pytest.mark.parametrize(
    ("when", "name", "day"),
    [
        ("by the first day of the month after delivery", "delivery", date.max),
        ("within 3 days after the day before delivery", "delivery", date.min),
        ("before June 1, 2026", "June 1, 2026", date.min),
    ],
)
def test_unrepresentable_dates_leave_a_reason(when: str, name: str, day: date) -> None:
    (entry,) = timeline(f"The Seller shall pay {when}.", {name: day})
    assert entry.due is None
    assert entry.missing_code == "uncountable"
    assert entry.missing
    assert "calendar range" in entry.missing


def _values(registry: Registry) -> None:
    register(registry)


def test_plugin() -> None:
    samples = [
        CONTRACT,
        "Notice is due promptly after a breach.",
        "Pay monthly, on 3/4/2020.",
        "Nothing.",
    ]
    check_extractor(TimeExtractor(), samples, "en", setup=_values)
    check_scaling(TimeExtractor(), CONTRACT, setup=_values)
    check_hostile(
        TimeExtractor(),
        setup=_values,
        extra=[
            "within 10 days after ",
            "10 days ",
            "thirty (30) ",
            "notice ",
            "after the ",
            "January ",
            "each ",
            "the earlier of (a) ",
            "and ",
            "business day ",
            '"Business Day" means ',
            "of ",
            "[***] ",
            "no later than ",
            "If the day is not a Business Day ",
            "receipt, ",
            "period of ",
            "a hundred ",
            "is not a business day",
        ],
    )


def test_public_api() -> None:
    result = lexnext.extract(CONTRACT, locale="en", kinds={"deadline"})
    first = result.extractions[0] if hasattr(result, "extractions") else next(iter(result))
    assert isinstance(first.value, DeadlineRule)
    (trigger,) = first.parts_of("trigger")
    assert CONTRACT[trigger.start : trigger.end] == "the Effective Date"
    assert first.value.offset == DurationValue(Decimal(10), "day", True)
