# SPDX-License-Identifier: MIT
"""Carry uncertainty from the original words through reports and calendar events."""

from datetime import date

import pytest

from lexnext import extract
from lexnext.portfolio.reading import read_row
from lexnext.portfolio.schedule import calendar_file, events
from lexnext.review import review
from lexnext.summary import summarize

END = "This Agreement ends on December 31, 2028. "
AUTO = (
    "This Agreement shall automatically renew for successive one-year terms "
    "unless either party gives written notice of non-renewal "
)
BEFORE = " before the end of the then-current term."
TODAY = date(2028, 1, 1)


@pytest.mark.parametrize("amount", ["sixty (30)", "thirty (60)"])
def test_disputed_notice_is_flagged_and_cannot_set_a_reminder(amount: str) -> None:
    text = f"{END}{AUTO}at least {amount} days{BEFORE}"
    result = extract(text, locale="en")
    (notice,) = result.of_kind("contract.renewal_notice")
    assert notice.attribute("last_day") is None
    warning = str(notice.attribute("doubt"))
    assert "words say" in warning
    assert "figures say" in warning
    assert warning in str(summarize(result))
    (point,) = review(text).of("renewal")
    assert not point.sure
    assert warning in point.why
    row = read_row(result, "renewal.txt")
    cell = row.cell("notice")
    assert cell.state == "check"
    assert warning in cell.why
    assert amount in cell.sources[0].quote
    scheduled = events([row], TODAY)
    assert [e.day for e in scheduled] == [date(2028, 12, 31)]
    calendar = calendar_file(scheduled, TODAY)
    assert calendar.count(b"BEGIN:VEVENT") == 1
    assert b"DTSTART;VALUE=DATE:20281231" in calendar
    assert b"Last day to stop" not in calendar


def test_a_disputed_initial_term_withholds_its_dependent_notice_too() -> None:
    start = "This Agreement shall commence on January 1, 2028 and continue for three (1) years. "
    text = f"{start}{AUTO}at least 30 days{BEFORE} The Seller must deliver by June 1, 2028."
    result = extract(text, locale="en")
    (end,) = result.of_kind("contract.end")
    assert end.attribute("doubt") == "the words say 3 and the figures say 1"
    assert not end.attribute("worked_out")
    (notice,) = result.of_kind("contract.renewal_notice")
    assert notice.attribute("last_day") is None
    row = read_row(result, "uncertain.txt")
    assert row.cell("end").day is None
    assert row.cell("end").state == "check"
    assert "day it starts was not found" not in str(summarize(result))
    assert [d.day for d in row.dates] == ["2028-06-01"]


def test_a_disputed_renewal_length_keeps_only_the_first_terms_dates() -> None:
    clause = AUTO.replace("one-year", "two (1) year")
    result = extract(f"{END}{clause}at least 30 days{BEFORE}", locale="en")
    row = read_row(result, "once.txt")
    assert row.cell("renewal").state == "check"
    assert [d.day for d in row.dates] == ["2028-12-01", "2028-12-31"]
    assert all(d.repeats is None for d in row.dates)
    later = date(2029, 1, 1)
    assert b"BEGIN:VEVENT" not in calendar_file(events([row], later), later)


def test_clear_days_exclude_both_endpoints() -> None:
    result = extract(f"{END}{AUTO}at least 30 clear days{BEFORE}", locale="en")
    (notice,) = result.of_kind("contract.renewal_notice")
    assert notice.attribute("last_day") == "2028-11-30"
    assert "30 clear days" in str(summarize(result))
    (point,) = review(result).of("renewal")
    assert "30 clear days" in point.title
    row = read_row(result, "clear.txt")
    assert row.cell("notice").shown == "30 clear days before the end"
    assert [d.day for d in row.dates] == ["2028-11-30", "2028-12-31"]
