"""Periods in hours follow elapsed time, even when a clock changes."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal, Inexact, Rounded, localcontext
from io import BytesIO
from struct import pack
from zoneinfo import ZoneInfo

import pytest

from lexnext import DurationValue
from lexnext.extractors.deadlines.calendars import from_dates
from lexnext.extractors.deadlines.compute import count_from
from lexnext.extractors.deadlines.timeline import timeline


@pytest.fixture(scope="module")
def zone() -> ZoneInfo:
    """Two 2026 clock changes in a TZif file, independent of the system time zone data."""
    spring = int(datetime(2026, 3, 8, 7, tzinfo=UTC).timestamp())
    autumn = int(datetime(2026, 11, 1, 6, tzinfo=UTC).timestamp())
    header = b"TZif" + bytes(16) + pack(">6l", 0, 0, 0, 2, 2, 8)
    changes = pack(">2l2B", spring, autumn, 1, 0)
    offsets = pack(">lBBlBB", -18000, 0, 0, -14400, 1, 4) + b"STD\0DST\0"
    return ZoneInfo.from_file(BytesIO(header + changes + offsets))


def period(count: str | int, unit: str, *, business: bool = False) -> DurationValue:
    return DurationValue(Decimal(count), unit, business)


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (datetime(2026, 3, 8, 1, 30), "2026-03-09T02:30:00-04:00"),
        (datetime(2026, 11, 1, 0, 30), "2026-11-01T23:30:00-05:00"),
    ],
)
def test_elapsed_hours_and_calendar_days(zone: ZoneInfo, start: datetime, expected: str) -> None:
    event = start.replace(tzinfo=zone)
    (entry,) = timeline("Pay within 24 hours after Closing.", {"Closing": event})
    assert entry.due
    assert entry.due.date.isoformat() == expected
    assert "elapsed time" in entry.due.steps[-1]
    assert count_from(entry.due.date, period(24, "hour"), "before").date == event
    assert count_from(event, period(1, "day")).date == start.date() + timedelta(days=1)


def test_skipped_and_nonexistent_times(zone: ZoneInfo) -> None:
    event = datetime(2026, 3, 8, 1, 30, tzinfo=zone)
    assert count_from(event, period(1, "hour")).date.isoformat() == "2026-03-08T03:30:00-04:00"
    (missing,) = timeline("Pay within 24 hours after Closing.", {"Closing": event.replace(hour=2)})
    assert missing.due is None
    assert missing.missing_code == "event_time"


def test_repeated_hour(zone: ZoneInfo) -> None:
    early = datetime(2026, 11, 1, 1, 30, tzinfo=zone)
    late = count_from(early, period(60, "minute")).date
    assert isinstance(late, datetime)
    assert late.fold == 1
    assert late.isoformat() == "2026-11-01T01:30:00-05:00"
    assert count_from(late, period(3600, "second"), "before").date.isoformat() == early.isoformat()
    assert count_from(late, period(0, "hour")).date.isoformat() == late.isoformat()


@pytest.mark.parametrize(
    ("clause", "hour", "first"),
    [
        ("within 1 to 2 hours before Closing", 2, "01:15:00-04:00"),
        ("within 30 to 60 minutes after Closing", 1, "01:45:00-04:00"),
    ],
)
def test_range_ends_in_the_second_occurrence(
    zone: ZoneInfo, clause: str, hour: int, first: str
) -> None:
    (entry,) = timeline(clause, {"Closing": datetime(2026, 11, 1, hour, 15, tzinfo=zone)})
    assert entry.window_start
    assert entry.window_start.date.isoformat() == f"2026-11-01T{first}"
    assert entry.due
    assert entry.due.date.isoformat() == "2026-11-01T01:15:00-05:00"


def test_notice_deemed_given_on_a_different_day_needs_a_time() -> None:
    text = (
        "Notice by fax is deemed given on the first Business Day after it is received, if received "
        "on other than a Business Day. Cure within 24 hours after the Buyer notifies the Seller."
    )
    entry = timeline(text, {"the Buyer notifies the Seller": datetime(2024, 3, 30, 9)})[-1]
    assert entry.missing_code == "event_time"
    assert entry.missing
    assert "2024-04-01" in entry.missing


@pytest.mark.parametrize("zone", [None, UTC, timezone(timedelta(hours=5, minutes=30))])
def test_rounds_once_at_microsecond_precision(zone: timezone | None) -> None:
    event = datetime(2025, 1, 1, tzinfo=zone)
    with localcontext() as context:
        context.prec = 2
        context.traps[Inexact] = context.traps[Rounded] = True
        assert count_from(event, period("123.456", "hour")).date == datetime(
            2025, 1, 6, 3, 27, 21, 600000, tzinfo=zone
        )
        assert count_from(event, period("0.0000005", "second")).date == event
        assert count_from(event, period("0.0000015", "second")).date == event.replace(microsecond=2)
        assert count_from(event, period("1e-99999999", "hour")).date == event
        with pytest.raises(OverflowError):
            count_from(event, period("1e99999999", "hour"))


def test_exact_fractional_years() -> None:
    event = date(2025, 1, 31)
    with localcontext() as context:
        context.prec = 1
        context.traps[Inexact] = context.traps[Rounded] = True
        assert count_from(event, period("1.25", "year")).date == date(2026, 4, 30)
        with pytest.raises(ValueError, match="part of a month"):
            count_from(event, period("1.01", "quarter"))
        with pytest.raises(OverflowError):
            count_from(event, period("1e99999999", "day"))


def test_invalid_rules_are_not_silent_defaults() -> None:
    start = date(2026, 1, 5)
    with pytest.raises(ValueError, match="direction"):
        count_from(start, period(1, "day"), "later")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="business day rule"):
        count_from(start, period(1, "day"), roll="forward")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="business day rule"):
        timeline("Pay on 1 March 2026.", roll="forward")  # type: ignore[arg-type]


def test_end_of_the_calendar() -> None:
    assert count_from(date.max, period(1, "day"), include_event_day=True).date == date.max
    assert count_from(date.min, period(1, "day"), "before", include_event_day=True).date == date.min
    closed = from_dates("OFFICE", [date.max])
    due = count_from(date.max, period(0, "day"), calendar=closed, roll="modified_next")
    assert due.date == date(9999, 12, 30)


def test_negative_business_days_go_the_other_way() -> None:
    event = date(2026, 1, 5)
    assert count_from(event, period(-1, "day", business=True)).date == date(2026, 1, 2)
    assert count_from(event, period(-1, "day", business=True), "before").date == date(2026, 1, 6)


def test_window_endpoints_use_local_dates() -> None:
    entries = timeline(
        "Pay within 1 day after the end of each month.",
        window=(datetime(2026, 1, 1, 10, tzinfo=UTC), date(2026, 1, 1)),
    )
    assert entries[0].due
    assert entries[0].due.date == date(2026, 1, 1)
