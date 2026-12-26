# SPDX-License-Identifier: MIT
"""A count of renewal terms limits the schedule independently of the length of one."""

import json
from datetime import date
from decimal import Decimal

import pytest

from lexnext import DurationValue, extract
from lexnext.extractors.keyfacts import RenewalValue
from lexnext.portfolio import (
    KINDS,
    Row,
    calendar_file,
    events,
    read_row,
    row_from_json,
    row_to_json,
)
from lexnext.review import review
from lexnext.summary import summarize

END = "This Agreement ends on December 31, 2028. "
AUTO = "This Agreement shall automatically renew for "
STOP = " unless either party gives written notice at least 30 days before the end of the term."


def _scheduled(row: Row, day: date) -> list[str]:
    items = events([row], day)
    days = [e.day.isoformat() for e in items if e.day >= day]
    calendar = calendar_file(items, day)
    assert calendar.count(b"BEGIN:VEVENT") == len(days)
    for expected in days:
        assert b"DTSTART;VALUE=DATE:" + expected.replace("-", "").encode() in calendar
    return days


@pytest.mark.parametrize(
    ("terms", "number", "length", "unit"),
    [
        ("up to two (2) successive one-year terms", 2, 1, "year"),
        ("three (3) consecutive twelve (12)-month periods", 3, 12, "month"),
        ("a maximum of three additional periods of six months each", 3, 6, "month"),
        ("not more than two consecutive annual terms", 2, 1, "year"),
        ("no  more than two annual terms", 2, 1, "year"),
        ("successive annual terms, up to 2 times", 2, 1, "year"),
        ("successive one-year terms, but not more than twice", 2, 1, "year"),
        ("successive one-year terms, subject to a maximum of 3 renewals", 3, 1, "year"),
        ("a single additional one-year term", 1, 1, "year"),
    ],
)
def test_the_number_of_renewals_is_separate_from_each_length(
    terms: str, number: int, length: int, unit: str
) -> None:
    text = END + AUTO + terms + STOP
    (renewal,) = extract(text, locale="en", kinds={"contract.renewal"})
    assert renewal.attribute("max_renewals") == number
    assert renewal.value == RenewalValue(
        "automatic", DurationValue(Decimal(length), unit), repeats=number > 1
    )


def test_the_final_renewed_term_has_no_renewal_notice() -> None:
    text = END + AUTO + "up to two successive one-year terms" + STOP
    result = extract(text, locale="en", kinds=KINDS)
    (renewal,) = result.of_kind("contract.renewal")
    (period,) = renewal.parts_of("time")
    assert text[period.start : period.end] == "one-year"
    assert "up to 2 times" in str(summarize(result))
    (point,) = review(text).of("renewal")
    assert "up to 2 times" in point.title
    row = read_row(result, "lease.txt")
    assert "up to 2 times" in row.cell("renewal").shown
    saved = row_from_json(json.loads(json.dumps(row_to_json(row))))
    assert saved == row
    assert _scheduled(saved, date(2029, 12, 1)) == ["2029-12-01", "2029-12-31"]
    assert _scheduled(saved, date(2029, 12, 2)) == ["2029-12-31"]
    assert _scheduled(saved, date(2030, 1, 1)) == ["2030-12-31"]
    assert _scheduled(saved, date(2031, 1, 1)) == []
    assert _scheduled(saved, date(2099, 1, 1)) == []
    # The workbook keeps the last past events after the calendar goes quiet.
    assert [e.day for e in events([saved], date.max)] == [date(2029, 12, 1), date(2030, 12, 31)]


def test_an_explicit_cap_can_follow_the_opt_out() -> None:
    text = (
        END
        + AUTO
        + "successive annual terms"
        + STOP[:-1]
        + ", provided that no more than two renewals are allowed."
    )
    (renewal,) = extract(text, locale="en", kinds={"contract.renewal"})
    assert renewal.attribute("max_renewals") == 2


@pytest.mark.parametrize(
    ("lead", "how"),
    [
        ("The Tenant may renew this Agreement", "optional"),
        ("This Agreement may be renewed by mutual written consent", "agreed"),
    ],
)
def test_a_counted_option_cannot_move_the_end_without_a_decision(lead: str, how: str) -> None:
    text = (
        END + lead + " for two successive one-year terms by giving written notice at least "
        "30 days before the end of the term."
    )
    result = extract(text, locale="en", kinds=KINDS)
    (renewal,) = result.of_kind("contract.renewal")
    assert isinstance(renewal.value, RenewalValue)
    assert renewal.value.how == how
    assert renewal.attribute("max_renewals") == 2
    row = read_row(result, "option.txt")
    assert row.dates[0].what == "Last day to ask for a renewal"
    assert _scheduled(row, date(2029, 1, 1)) == []


@pytest.mark.parametrize(
    "terms",
    [
        "two (3) successive one-year terms",
        "two or three successive one-year terms",
        "one year, with an option for two additional one-year terms",
        "successive one-year terms, not to exceed a total of three years",
        "successive annual terms until December 31, 2030",
    ],
)
def test_unclear_counts_keep_the_first_notice_only(terms: str) -> None:
    result = extract(END + AUTO + terms + STOP, locale="en", kinds=KINDS)
    row = read_row(result, "check.txt")
    assert row.cell("renewal").state == "check"
    assert _scheduled(row, date(2028, 1, 1)) == ["2028-12-01", "2028-12-31"]
    assert _scheduled(row, date(2029, 1, 1)) == []


@pytest.mark.parametrize(
    "words",
    ["successive two-year terms", "at least two one-year periods", "more than two annual terms"],
)
def test_a_length_or_a_minimum_is_no_ceiling(words: str) -> None:
    (renewal,) = extract(END + AUTO + words + STOP, locale="en", kinds={"contract.renewal"})
    assert renewal.attribute("max_renewals") is None


@pytest.mark.parametrize("words", ["up to two times", "no more than twice per year"])
def test_the_number_of_bills_is_not_a_renewal_limit(words: str) -> None:
    text = END + AUTO + f"successive one-year terms with invoices sent {words}" + STOP
    (renewal,) = extract(text, locale="en", kinds={"contract.renewal"})
    assert renewal.attribute("max_renewals") is None


@pytest.mark.parametrize("value", [True, -1, 0, "3", 1.5])
def test_reject_a_damaged_limit_in_a_saved_row(value: object) -> None:
    result = extract(END + AUTO + "two successive one-year terms" + STOP, locale="en", kinds=KINDS)
    data = row_to_json(read_row(result, "cap.txt"))
    data["dates"][0]["max_repeats"] = value
    with pytest.raises((TypeError, ValueError)):
        row_from_json(data)
