# SPDX-License-Identifier: MIT
"""The next cutoff follows the original notice rule, including after a saved run."""

import json
from dataclasses import replace
from datetime import date, timedelta
from decimal import Inexact, Rounded, localcontext
from pathlib import Path

import pytest

from lexnext import extract
from lexnext.portfolio import (
    KINDS,
    Journal,
    KeyDate,
    Row,
    calendar_file,
    events,
    read_row,
    row_from_json,
    row_to_json,
)


def _lease(end: str, interval: str, notice: str) -> Row:
    text = (
        f"This Agreement ends on {end}. It shall automatically renew for successive "
        f"{interval} terms unless either party gives written notice of non-renewal "
        f"{notice} before the end of the then-current term."
    )
    result = extract(text, locale="en", kinds=KINDS)
    row = read_row(result, "lease.txt")
    saved = row_from_json(json.loads(json.dumps(row_to_json(row))))
    assert saved == row
    return saved


def _cutoff(row: Row, today: date) -> date:
    (stop,) = [e for e in events([row], today) if e.what == "Last day to stop the renewal"]
    assert not stop.certain
    return stop.day


@pytest.mark.parametrize(
    "notice",
    [
        "at least 90 days",
        "at least 90 days but no more than 90 days",
        "more than 89 days",
        "at least 89 clear days",
        "more than 88 clear days",
    ],
)
def test_the_last_day_in_a_leap_year_is_still_available(notice: str) -> None:
    row = _lease("April 30, 2027", "one-year", notice)
    today = date(2028, 1, 31)
    assert row.dates[0].day == "2027-01-30"
    assert _cutoff(row, today) == today
    assert _cutoff(row, today + timedelta(days=1)) == date(2029, 1, 30)
    file = calendar_file(events([row], today), today)
    assert b"DTSTART;VALUE=DATE:20280131" in file
    assert b"DTSTART;VALUE=DATE:20290130" not in file


def test_the_same_first_cutoff_can_have_two_different_next_dates() -> None:
    month = _lease("March 30, 2027", "one-month", "at least one month")
    days = _lease("March 30, 2027", "one-month", "at least 30 days")
    assert month.dates[0].day == days.dates[0].day == "2027-02-28"
    today = date(2027, 3, 30)
    assert _cutoff(month, today) == date(2027, 3, 30)
    assert _cutoff(days, today) == date(2027, 3, 31)


@pytest.mark.parametrize(
    ("end", "interval", "notice", "target"),
    [
        ("March 1, 2027", "one-month", "at least 29 days", date(2027, 3, 3)),
        ("April 30, 2027", "one-year", "at least 13 weeks", date(2028, 1, 30)),
        ("March 30, 2027", "one-month", "more than one month", date(2027, 3, 29)),
        ("May 31, 2027", "three-month", "more than one quarter", date(2027, 5, 30)),
        ("February 29, 2028", "one-month", "at least one year", date(2027, 3, 29)),
    ],
)
def test_count_back_from_the_renewed_end(
    end: str, interval: str, notice: str, target: date
) -> None:
    row = _lease(end, interval, notice)
    assert _cutoff(row, target - timedelta(days=1)) == target
    assert _cutoff(row, target) == target


def test_the_decimal_context_cannot_shorten_a_renewal() -> None:
    with localcontext(prec=1) as ctx:
        ctx.traps[Inexact] = ctx.traps[Rounded] = True
        row = _lease("April 30, 2027", "1.5-year", "at least 90 days")
    assert {d.repeats for d in row.dates} == {18}
    assert _cutoff(row, date(2028, 1, 1)) == date(2028, 8, 1)


def test_a_journal_keeps_zero_months_distinct_from_no_record_of_units(tmp_path: Path) -> None:
    stop = KeyDate(
        "Last day to stop the renewal", "2027-01-30", False, repeats=12, ends="2027-04-30"
    )
    path = tmp_path / "contracts.progress.jsonl"
    with Journal(path, "sample") as book:
        book.add("old", Row("old.txt", "read", dates=(stop,)))
        book.add("new", Row("new.txt", "read", dates=(replace(stop, notice_months=0),)))
    with Journal(path, "sample") as again:
        old, new = again.get("old"), again.get("new")
    assert old is not None
    assert new is not None
    assert _cutoff(old, date(2028, 1, 1)) == date(2028, 1, 30)
    assert _cutoff(new, date(2028, 1, 1)) == date(2028, 1, 31)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("notice_months", True),
        ("notice_months", "1"),
        ("notice_months", -1),
        ("notice_months", 1.5),
        ("notice_months", 10**100),
        ("notice_months", 2),
        ("repeats", None),
        ("repeats", 0),
        ("ends", None),
        ("ends", "2027-03-01"),
        ("day", "2027-02-26"),
    ],
)
def test_invalid_saved_notice_is_refused(field: str, value: object) -> None:
    stop = KeyDate("Stop", "2027-02-28", False, repeats=1, ends="2027-03-30", notice_months=1)
    stored = row_to_json(Row("lease.txt", "read", dates=(stop,)))
    stored["dates"][0][field] = value
    with pytest.raises((ValueError, TypeError)):
        row_from_json(stored)


def test_a_cutoff_beyond_the_calendar_leaves_a_warning() -> None:
    stop = KeyDate("Stop", "2027-02-28", False, repeats=1, ends="2027-03-30", notice_months=0)
    (item,) = events([Row("lease.txt", "read", dates=(stop,))], date.max)
    assert item.day == date(2027, 2, 28)
    assert item.why
    assert not item.certain
    assert b"BEGIN:VEVENT" not in calendar_file([item], date.max)


@pytest.mark.parametrize(
    ("months", "cutoff", "last"),
    [
        (0, "9998-10-02", date(9999, 10, 2)),
        (1, "9998-11-29", date(9999, 11, 29)),
        (14_400, "8798-12-31", date(8799, 12, 31)),
    ],
)
def test_the_last_representable_renewal_is_included(months: int, cutoff: str, last: date) -> None:
    stop = KeyDate(
        "Last day to stop the renewal",
        cutoff,
        False,
        repeats=12,
        ends="9998-12-31",
        notice_months=months,
    )
    row = Row("lease.txt", "read", dates=(stop,))
    assert _cutoff(row, last) == last
    tomorrow = last + timedelta(days=1)
    assert b"BEGIN:VEVENT" not in calendar_file(events([row], tomorrow), tomorrow)
