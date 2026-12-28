"""The date a repeating deadline is due decides whether it appears in a report."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from lexnext.extractors.deadlines.calendars import from_dates
from lexnext.extractors.deadlines.timeline import timeline


@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        (
            "within 3 years after the end of each calendar quarter",
            ["03-31", "06-30", "09-30", "12-31"],
        ),
        (
            "within 30 months after the end of each month",
            [
                "01-31",
                "02-28",
                "03-30",
                "04-30",
                "05-30",
                "06-30",
                "07-31",
                "08-29",  # 30 months after leap day in 2024
                "09-30",
                "10-30",
                "11-30",
                "12-30",
            ],
        ),
        (
            "within 900 business days after the end of each quarter",
            ["03-13", "06-12", "09-11", "12-11"],
        ),
        ("within 1200 days before the end of each year", ["09-18"]),
    ],
)
def test_distant_events_on_both_sides_of_the_report(clause: str, expected: list[str]) -> None:
    entries = timeline(clause, window=(date(2026, 1, 1), date(2026, 12, 31)))
    assert [entry.due.date.isoformat() for entry in entries if entry.due] == [
        f"2026-{day}" for day in expected
    ]
    assert all(entry.due for entry in entries)
    assert timeline(clause)[0].missing_code == "window"


@pytest.mark.parametrize(
    ("clause", "due"),
    [
        ("within 1 month after the end of each month", date(2024, 2, 29)),
        ("within 1 business day after the end of each month", date(2026, 2, 2)),
        ("no later than the end of each calendar month", date(2026, 2, 2)),
        (
            "5 days after the last day of the month following the end of each quarter",
            date(2026, 2, 5),
        ),
        (
            "30 days after the date that is 36 months after the end of each quarter",
            date(2026, 1, 30),
        ),
    ],
)
def test_single_day_includes_clipped_rolled_and_nested_deadlines(clause: str, due: date) -> None:
    entries = timeline(clause, window=(due, due), roll="next")
    assert [e.due.date for e in entries if e.due] == [due]


def test_a_range_is_reported_on_its_last_day() -> None:
    text = "Give notice 700 to 900 days before the end of each quarter."
    early, late = date(2025, 7, 14), date(2026, 1, 30)
    (entry,) = timeline(text, window=(late, late))
    assert entry.due is not None
    assert entry.window_start is not None
    assert (entry.window_start.date, entry.due.date) == (early, late)
    (other,) = timeline(text, window=(early, early))
    assert other.due is None
    assert other.missing_code == "window"


def test_multiple_events_may_be_due_on_the_same_day() -> None:
    closed = date(2025, 12, 31)
    reopened = date(2026, 3, 2)
    holidays = [closed + timedelta(days=i) for i in range((reopened - closed).days)]
    calendar = from_dates("CLOSED", holidays)
    entries = timeline(
        "File within 1 business day after the end of each month.",
        window=(reopened, reopened),
        calendar=calendar,
    )
    assert [e.due.date for e in entries if e.due] == [reopened] * 3
    assert len({e.due.steps[0] for e in entries if e.due}) == 3


def test_reports_at_both_ends_of_the_supported_calendar() -> None:
    entries = timeline(
        "within 5 days after the end of each month",
        window=(date(9999, 1, 1), date.max),
    )
    assert [e.due.date for e in entries if e.due] == [date(9999, m, 5) for m in range(1, 13)]
    (first,) = timeline(
        "within 5 days before the end of each month", window=(date.min, date(1, 2, 1))
    )
    assert first.due is not None
    assert first.due.date == date(1, 1, 26)


def test_repeating_offsets_still_obey_the_count_limit() -> None:
    (entry,) = timeline(
        "within 12000 business days after the end of each quarter",
        window=(date(2026, 1, 1), date(2026, 12, 31)),
    )
    assert entry.due is None
    assert entry.missing_code == "uncountable"
    assert "10000" in (entry.missing or "")
