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


@pytest.mark.parametrize(
    "window",
    [
        "between 30 and 90 days",
        "between 30 days and 90 days",
        "between 90 days and 30 days",
        "between thirty (30) calendar days and ninety (90) calendar days",
        "from 30 days to 90 days",
        "30 days through 90 days",
        "not less than thirty (30) days nor more than ninety (90) days",
        "not more than ninety (90) nor less than thirty (30) days",
        "no earlier than 90 days and no later than 30 days",
        "at least 30 but no more than 90 days",
    ],
)
@pytest.mark.parametrize("automatic", [True, False])
def test_a_notice_can_also_be_too_early(window: str, automatic: bool) -> None:
    lead = AUTO if automatic else "The Tenant may renew this Agreement by giving written notice "
    text = f"{END}{lead}{window}{BEFORE}"
    result = extract(text, locale="en")
    (notice,) = result.of_kind("contract.renewal_notice")
    suffix = "" if automatic else "_to_renew"
    assert notice.attribute("first_day" + suffix) == "2028-10-02"
    assert notice.attribute("last_day" + suffix) == "2028-12-01"
    (part,) = notice.parts
    assert "30" in text[part.start : part.end]
    assert "90" in text[part.start : part.end]
    assert "from 2 October 2028 through 1 December 2028" in str(summarize(result))
    row = read_row(result, "window.txt")
    assert "2028-10-02 through 2028-12-01" in row.cell("notice").shown
    assert [d.day for d in row.dates] == ["2028-12-01", "2028-12-31"]


@pytest.mark.parametrize(
    "window",
    [
        "more than 30 days but less than 90 days",
        "in excess of 30 days but under 90 days",
        "under 90 days and more than 30 days",
    ],
)
def test_both_endpoints_can_be_excluded(window: str) -> None:
    result = extract(f"{END}{AUTO}{window}{BEFORE}", locale="en")
    (notice,) = result.of_kind("contract.renewal_notice")
    assert notice.attribute("first_day") == "2028-10-03"
    assert notice.attribute("last_day") == "2028-11-30"
    (point,) = review(result).of("renewal")
    assert "more than 30 days and less than 90 days" in point.title


@pytest.mark.parametrize(
    "words",
    [
        "at least 90 days but no more than 30 days",
        "between thirty (90) and sixty (60) days",
        "between thirty (60) days and ninety days",
        "between 30 business days and 90 days",
        "between 30 days and 90 clear days",
        "between one month and 90 days",
        "between a month and 45 days",
        "between 12 hours and 3 days",
        "between an hour and 7 days",
        "between 90 minutes and 4 weeks",
        "at least a month and no more than 90 days",
        "no earlier than 30 days and no later than 90 days",
        "at least thirty (60) days and no more than ninety (90) days",
        "at least thirty (30) days and no more than sixty (90) days",
        "at least one month and no more than 90 days",
        "more than 30 days but less than 31 days",
        "30 or 60 days",
        "30 days or 60 days",
        "30 days or alternatively 60 days",
        "30 days or, for cause, 60 days",
    ],
)
def test_do_not_schedule_an_unsettled_window(words: str) -> None:
    result = extract(f"{END}{AUTO}{words}{BEFORE}", locale="en")
    (notice,) = result.of_kind("contract.renewal_notice")
    assert notice.attribute("doubt")
    assert notice.attribute("first_day") is None
    assert notice.attribute("last_day") is None
    row = read_row(result, "check.txt")
    assert row.cell("notice").state == "check"
    assert [d.day for d in row.dates] == ["2028-12-31"]


@pytest.mark.parametrize(
    "opening",
    [
        "within",
        "during the last",
        "at most",
        "no earlier than",
        "not before",
        "under",
        "not in excess of",
    ],
)
def test_a_window_opening_cannot_set_a_cutoff(opening: str) -> None:
    result = extract(f"{END}{AUTO}{opening} 30 days{BEFORE}", locale="en")
    assert not list(result.of_kind("contract.renewal_notice"))
    (point,) = review(result).of("renewal")
    assert "30 days" not in point.title
    assert "No last day" in point.why
