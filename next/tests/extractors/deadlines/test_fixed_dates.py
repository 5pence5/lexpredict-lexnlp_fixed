"""Direct calendar limits and the dates that should stay out of the calendar."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

import lexnext
from lexnext.extractors.deadlines.plugin import DeadlineRule
from lexnext.extractors.deadlines.scan import scan
from lexnext.extractors.deadlines.timeline import timeline
from lexnext.portfolio.reading import read_row
from lexnext.portfolio.schedule import calendar_file, events


@pytest.mark.parametrize(
    "written",
    [
        "2028-02-29",
        "29 February 2028",
        "02/29/2028",
        "29/02/2028",
        "February 29, 2028",
        "29 Feb. 2028",
        "29.02.2028",
        "29th of February, 2028",
    ],
)
@pytest.mark.parametrize(
    ("lead", "bound", "meaning", "day"),
    [
        ("The Buyer shall pay by", "max", "latest", 29),
        ("The Buyer must pay before", "max", "latest", 28),
        ("The Buyer may not pay before", "min", "earliest", 29),
        ("The payment is due on", "exact", "on", 29),
    ],
)
def test_uses_the_same_date_and_source(
    written: str, lead: str, bound: str, meaning: str, day: int
) -> None:
    text = f"{lead} {written}."
    (entry,) = timeline(text)
    assert entry.certain
    assert entry.due
    assert entry.due.date == date(2028, 2, day)
    assert entry.meaning == meaning
    assert entry.trigger == written
    result = lexnext.extract(text, locale="en", kinds={"deadline", "date"})
    (limit,) = (m for m in result if isinstance(m.value, DeadlineRule))
    assert isinstance(limit.value, DeadlineRule)
    assert limit.text == text[entry.start : entry.end]
    assert (limit.value.limit, limit.value.role, limit.value.event) == (bound, "payment", "date")
    (target,) = (m for m in result if m.kind == "date")
    (link,) = result.relations
    assert (link.kind, link.source_id, link.target_id) == ("anchored_to", limit.id, target.id)
    assert target.text == written
    assert not scan(text, cues=False).cues


@pytest.mark.parametrize(
    ("lead", "meaning"),
    [
        ("The price falls due", "on"),
        ("Payment due:", "on"),
        ("Due date:", "on"),
        ("The fee shall be due and payable on", "on"),
        ("The Seller must deliver the Goods on", "on"),
        ("The plan must be submitted on", "on"),
        ("The Buyer agrees to pay the fee on", "on"),
        ("The Seller must give notice on or before", "latest"),
        ("The Buyer shall not delay and shall pay by", "latest"),
        ("The Buyer shall pay no less than $500 by", "latest"),
        ("The Seller must deliver on or after", "earliest"),
        ("In no event will the Seller issue shares prior to", "earliest"),
        ("Neither party may give notice before", "earliest"),
        ("The Seller is prohibited from paying before", "earliest"),
        ("No payment is due before", "earliest"),
        ("The invoice is not due until", "earliest"),
        ("The Seller shall not deliver until", "earliest"),
    ],
)
def test_meaning(lead: str, meaning: str) -> None:
    (entry,) = timeline(f"{lead} 1 January 2029.")
    assert entry.meaning == meaning
    assert entry.due
    assert entry.due.date == date(2029, 1, 1)


@pytest.mark.parametrize(
    "lead",
    [
        "This Agreement was signed on",
        "The Buyer shall pay for the services performed on",
        "The Buyer shall pay the invoice received on",
        "The Seller will deliver a report dated on",
        "The Seller may submit the plan on",
        "The Seller is not required to deliver by",
        "The Buyer must never pay by",
        "There is no obligation to pay before",
        "The balance is not payable on",
        "The Buyer must pay all costs incurred before",
        "If the Buyer fails to pay by",
        "Payment was due on",
        'The old clause read "The Buyer shall pay by',
    ],
)
def test_unrelated_dates_and_denials(lead: str) -> None:
    text = f"{lead} 2028-12-31" + ('".' if '"' in lead else ".")
    assert scan(text).dates
    assert not timeline(text)


def test_no_extra_limit_on_a_counted_period() -> None:
    (entry,) = timeline("The Seller must give notice at least 30 days before 2028-12-31.")
    assert entry.due
    assert entry.due.date == date(2028, 12, 1)


def test_alternatives_are_not_separate_obligations() -> None:
    text = "Buyer shall pay by May 1, 2028 or by 2028-06-01."
    (entry,) = timeline(text)
    assert not entry.due
    assert entry.missing_code == "choice"
    assert entry.trigger == "May 1, 2028 or by 2028-06-01"
    assert not lexnext.extract(text, locale="en", kinds={"date", "deadline"}).relations


def test_two_duties_share_a_modal_and_each_has_a_date() -> None:
    text = "Seller must file by 31 Dec. 2027 and deliver the report on 1 January 2028."
    first, second = timeline(text)
    assert first.due
    assert first.due.date == date(2027, 12, 31)
    assert second.due
    assert second.due.date == date(2028, 1, 1)
    assert (first.meaning, second.meaning) == ("latest", "on")


def test_earliest_and_latest_both_apply() -> None:
    text = "Buyer must pay no earlier than 1 May 2028 and no later than 10 May 2028."
    first, last = timeline(text)
    assert first.due
    assert first.due.date == date(2028, 5, 1)
    assert last.due
    assert last.due.date == date(2028, 5, 10)
    assert (first.meaning, last.meaning) == ("earliest", "latest")


def test_uncertain_dates_remain_uncertain() -> None:
    text = "The Seller must deliver on 06/01/2028."
    for day_first, expected in [(False, date(2028, 6, 1)), (True, date(2028, 1, 6))]:
        (entry,) = timeline(text, day_first=day_first)
        assert entry.due
        assert entry.due.date == expected
        assert not entry.certain
        assert entry.due.doubts
    (missing,) = timeline("Payment is due on June 1.")
    assert missing.due is None
    assert missing.missing_code == "blank"


def test_calendar_does_not_require_delivery_during_a_prohibition() -> None:
    text = "The Seller shall not deliver before 1 June 2028."
    result = lexnext.extract(text, locale="en")
    row = read_row(result, "contract.txt")
    today = date(2028, 5, 1)
    (event,) = events([row], today)
    assert event.day == date(2028, 6, 1)
    assert event.what.startswith("Not before")
    assert "shall not deliver" in event.what
    assert event.source
    assert text in event.source.quote
    data = calendar_file([event], today)
    assert b"DTSTART;VALUE=DATE:20280601" in data
    assert b"SUMMARY:Not before" in data


@pytest.mark.parametrize(
    ("words", "meaning", "instant"),
    [
        ("by 5pm on 2028-03-31", "latest", "2028-03-31T17:00:00"),
        ("no later than 3:17 p.m. on 31 Mar. 2028", "latest", "2028-03-31T15:17:00"),
        ("at 12:05 am on 31 March 2028", "on", "2028-03-31T00:05:00"),
        ("on 03/31/2028, at noon GMT", "on", "2028-03-31T12:00:00+00:00"),
        ("no earlier than 12 pm on 31 March 2028", "earliest", "2028-03-31T12:00:00"),
        ("by March 31, 2028 at 14:00 UTC-08:00", "latest", "2028-03-31T14:00:00-08:00"),
        ("by 17:05:45 UTC+05:30 on 31/03/2028", "latest", "2028-03-31T17:05:45+05:30"),
    ],
)
def test_exact_clock_and_zone(words: str, meaning: str, instant: str) -> None:
    text = f"Buyer must pay {words}."
    (entry,) = timeline(text)
    assert text[entry.start : entry.end].rstrip(".") == words.rstrip(".")
    assert entry.due
    assert entry.meaning == meaning
    assert entry.due.date.isoformat() == instant
    assert entry.certain == (datetime.fromisoformat(instant).tzinfo is not None)
    result = lexnext.extract(text, locale="en", kinds={"date", "deadline"})
    (link,) = result.relations
    assert link.kind == "anchored_to"


def test_keep_time_when_rolling_a_non_business_day() -> None:
    text = "The report is due on 2028-04-01, at 10:00 UTC."
    (entry,) = timeline(text, roll="next")
    assert entry.due
    assert entry.due.date == datetime(2028, 4, 3, 10, tzinfo=UTC)


@pytest.mark.parametrize(
    "time",
    [
        "midnight",
        "5pm ET",
        "5pm (Pacific Time)",
        "00:10 p.m.",
        "5pm UTC+24:00",
        "11:70",
        "25:00",
        "1 pm UTC-03:70",
        "close of business",
    ],
)
@pytest.mark.parametrize("pattern", ["by {} on 2028-03-31", "by 31 March 2028, at {}"])
def test_unsupported_or_invalid_clock_never_becomes_an_all_day_limit(
    time: str, pattern: str
) -> None:
    text = f"Buyer shall pay {pattern.format(time)}."
    (entry,) = timeline(text)
    assert time in text[entry.start : entry.end]
    assert entry.due is None
    assert entry.missing_code == "event_time"


@pytest.mark.parametrize("words", ["before 5 pm on 2028-04-01", "before 2028-04-01 at 5 pm"])
def test_strict_instant_does_not_mean_the_previous_day(words: str) -> None:
    (entry,) = timeline(f"Buyer must pay {words}.")
    assert entry.due is None
    assert entry.missing_code == "event_time"


def test_alternative_to_a_clock_is_not_a_second_deadline() -> None:
    (entry,) = timeline("Buyer must pay by March 31, 2028 at 5 pm UTC-08:00 or by 3 April 2028.")
    assert entry.due is None
    assert entry.missing_code == "choice"
