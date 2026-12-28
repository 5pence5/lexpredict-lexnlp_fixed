from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from lexnext.portfolio import KeyDate, Source, calendar_file, events, row_from_json, row_to_json

from .samples import row

TODAY = date(2026, 12, 24)
MADE = datetime(2026, 12, 24, 9, tzinfo=UTC)


def unfolded(data: bytes) -> list[str]:
    assert all(len(line) <= 75 for line in data.split(b"\r\n"))
    return data.decode().replace("\r\n ", "").split("\r\n")


def test_past_days_stay_out_of_the_calendar() -> None:
    past = KeyDate("Due: long ago", "2020-01-31", True)
    found = events([row(dates=(past, *row().dates))], TODAY)
    assert [e.day for e in found] == [date(2020, 1, 31), date(2027, 6, 30)]
    lines = unfolded(calendar_file(found, TODAY, made=MADE))
    assert lines.count("BEGIN:VEVENT") == 1
    assert "DTSTART;VALUE=DATE:20270630" in lines
    assert "DTEND;VALUE=DATE:20270701" in lines
    assert [line for line in lines if line.startswith("TRIGGER")] == [
        "TRIGGER:-P30D",
        "TRIGGER:-P7D",
    ]


def test_a_reminder_that_would_be_late_is_left_out() -> None:
    soon = KeyDate("Ends", "2027-01-05", True)
    lines = unfolded(calendar_file(events([row(dates=(soon,))], TODAY), TODAY, made=MADE))
    assert [line for line in lines if line.startswith("TRIGGER")] == ["TRIGGER:-P7D"]


def test_a_contract_that_renews_itself_moves_on_and_is_doubtful() -> None:
    ends = KeyDate("Ends", "2024-02-29", True, repeats=12)
    (event,) = events([row(dates=(ends,))], TODAY)
    assert event.day == date(2027, 2, 28)
    assert not event.certain
    assert "3 times" in event.why[0]
    assert "SUMMARY:CHECK: Ends" in calendar_file([event], TODAY, made=MADE).decode()


def test_a_day_before_the_end_moves_with_the_end() -> None:
    # 90 days before 29 February 2024 is 1 December. Before 28 February it is 30 November.
    stop = KeyDate("Last day", "2023-12-01", False, repeats=12, ends="2024-02-29")
    (event,) = events([row(dates=(stop,))], date(2024, 6, 1))
    assert event.day == date(2024, 11, 30)


def test_the_first_renewal_on_or_after_today_counts_even_beyond_2200() -> None:
    ends = KeyDate("Ends", "2024-01-31", True, repeats=1)
    (event,) = events([row(dates=(ends,))], date(2400, 2, 29))
    assert event.day == date(2400, 2, 29)
    assert "4513 times" in event.why[0]


def test_a_short_month_does_not_shift_later_renewals() -> None:
    ends = KeyDate("Ends", "2023-01-31", True, repeats=1)
    (event,) = events([row(dates=(ends,))], date(2023, 3, 1))
    assert event.day == date(2023, 3, 31)
    assert "2 times" in event.why[0]


def test_a_notice_day_can_pass_even_if_the_same_day_this_month_has_not() -> None:
    stop = KeyDate("Last day", "2023-12-01", False, repeats=12, ends="2024-02-29")
    (event,) = events([row(dates=(stop,))], date(2024, 12, 1))
    assert event.day == date(2025, 11, 30)
    assert "2 times" in event.why[0]


def test_an_impossible_interval_is_not_counted_backwards() -> None:
    ends = KeyDate("Ends", "2024-01-31", True, repeats=-1)
    with pytest.raises(ValueError, match="positive"):
        events([row(dates=(ends,))], TODAY)


def test_a_repeat_beyond_the_calendar_is_a_doubt_and_no_crash() -> None:
    far = KeyDate("Ends", "2024-02-29", True, repeats=144_000)
    odd = KeyDate("Last day", "2024-02-29", True, repeats=12, ends="9999-12-31")
    for event in events([row(dates=(far, odd))], TODAY):
        assert event.day == date(2024, 2, 29)
        assert not event.certain
        assert "could not be worked out" in event.why[0]


def test_two_reminders_with_the_same_first_day_can_have_different_intervals() -> None:
    days = KeyDate("29 days", "2024-02-29", True, repeats=1, ends="2024-03-29", notice_months=0)
    month = KeyDate("One month", "2024-02-29", True, repeats=1, ends="2024-03-29", notice_months=1)
    saved = row(dates=(days, month))
    reread = row_from_json(row_to_json(saved))
    assert reread == saved
    first, second = events([reread], date(2024, 3, 1))
    assert (first.what, first.day) == (month.what, date(2024, 3, 29))
    assert (second.what, second.day) == (days.what, date(2024, 3, 31))


def test_a_spent_renewal_stays_in_the_workbook_and_out_of_the_calendar() -> None:
    end = KeyDate("Ends", "2024-01-31", True, repeats=1, max_repeats=2)
    saved = row_from_json(row_to_json(row(dates=(end,))))
    for today in (date(2024, 3, 31), date(2024, 4, 1), date.max):
        (event,) = events([saved], today)
        assert event.day == date(2024, 3, 31)
        expected = int(today == event.day)
        assert calendar_file([event], today, made=MADE).count(b"BEGIN:VEVENT") == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("notice_months", "1"),
        ("notice_months", -1),
        ("notice_months", 2),
        ("notice_months", True),
        ("max_repeats", 0),
        ("max_repeats", 1.5),
        ("max_repeats", False),
    ],
)
def test_bad_notice_periods_and_renewal_limits_do_not_resume(field: str, value: object) -> None:
    day = KeyDate("Last day", "2024-02-29", False, repeats=1, ends="2024-03-29")
    saved = row_to_json(row(dates=(day,)))
    saved["dates"][0][field] = value
    with pytest.raises((TypeError, ValueError)):
        row_from_json(saved)


def test_the_whole_calendar_range_uses_eight_digit_days() -> None:
    first = KeyDate("First", "0001-01-01", True)
    last = KeyDate("Last", "9999-12-31", True)
    found = events([row(dates=(first, last))], date.min)
    lines = unfolded(calendar_file(found, date.min, made=datetime(1, 1, 1, tzinfo=UTC)))
    assert "DTSTAMP:00010101T000000Z" in lines
    assert "DTSTART;VALUE=DATE:00010101" in lines
    assert "DTSTART;VALUE=DATE:99991231" in lines
    assert [line for line in lines if line.startswith("DTEND")] == ["DTEND;VALUE=DATE:00010102"]


def test_a_reminder_before_the_beginning_of_time_is_omitted() -> None:
    found = events([row()], TODAY)
    lines = unfolded(calendar_file(found, TODAY, made=MADE, remind=(10**20, 7, 7)))
    assert [line for line in lines if line.startswith("TRIGGER")] == ["TRIGGER:-P7D"]


def test_contract_text_cannot_add_lines_to_the_calendar() -> None:
    quote = "x\r\nEND:VEVENT\nBEGIN:VALARM; a, b \\ c\u2028d " + "\u00e9" * 100
    item = KeyDate("Due\nATTACH:http://x", "2027-06-30", True, (), Source(0, 9, quote))
    lines = unfolded(
        calendar_file(events([row(dates=(item,))], TODAY), TODAY, remind=(), made=MADE)
    )
    assert lines.count("END:VEVENT") == 1
    assert not any(line.startswith(("ATTACH", "BEGIN:VALARM")) for line in lines)
    (notes,) = [line for line in lines if line.startswith("DESCRIPTION")]
    assert "a\\, b \\\\ c d" in notes


def test_names_stay_the_same_and_copies_count_once() -> None:
    first = events([row(), row("copy.txt", same_as="a.txt")], TODAY)
    assert len(first) == 1
    assert first[0].uid == events([row()], date(2027, 1, 1))[0].uid


def test_reminders_after_the_event_are_refused() -> None:
    with pytest.raises(ValueError, match="before"):
        calendar_file([], TODAY, remind=(-1,))
