# SPDX-License-Identifier: MIT
"""Calendar readings in the graph with and without a separate date extractor."""

import pytest

import lexnext
from lexnext import DateValue
from lexnext.graph import build_graph, facts_from_result
from lexnext.graph.timing import read_date

from .test_read_result import Builder, DeadlineRule, EventTime, only


@pytest.mark.parametrize(
    "day",
    [
        "2027-12-31",
        "2027/12/31",
        "31/12/2027",
        "12/31/2027",
        "31st of December 2027",
        "31st day of Dec. 2027",
        "Dec. 31st, 2027",
    ],
)
def test_date_fallback_requires_a_single_calendar_reading(day):
    text = f"The Buyer shall pay by {day}."
    reading = read_date(text)
    assert reading is not None
    assert reading[0].isoformat() == "2027-12-31"
    assert text[slice(*reading[1])] == day


@pytest.mark.parametrize(
    "day",
    [
        "04/07/2027",
        "2/3/27",
        "2027/02/29",
        "31/04/2027",
        "1/7-2027",
        "May 12027",
        "Section 4.7.2027",
        "2027/05/01/103",
    ],
)
def test_date_fallback_never_guesses_order_or_fills_a_missing_year(day):
    assert read_date(day) is None


def test_a_typed_date_keeps_its_known_order():
    b = Builder("The Seller shall deliver by 04/07/2027.")
    b.add("deadline", "by 04/07/2027", DeadlineRule("by"), trigger="04/07/2027")
    b.add("date", "04/07/2027", DateValue(2027, 7, 4))
    assert only(b.facts().deadlines).date == "2027-07-04"


@pytest.mark.parametrize(
    "when",
    [
        "by 5:00 p.m. Eastern Time on May 1, 2026",
        "by 17:00 UTC on May 1, 2026",
        "by close of business on Friday, May 1, 2026",
        "by May 1, 2026 at 5pm",
    ],
)
def test_a_clock_and_date_set_one_deadline(when):
    text = f"The Buyer shall pay the Fee {when}."
    facts = facts_from_result(lexnext.extract(text, locale="en"))
    due = only(facts.deadlines)
    assert (due.relation, due.date, due.trigger) == ("by", "2026-05-01", None)
    assert text[slice(*due.range)] == when
    assert only(build_graph(facts).edges("due")).target == due.id


def test_the_next_duty_cannot_be_part_of_the_clock_time():
    text = "The Buyer shall pay by 5:00 p.m. The Seller shall deliver on May 1, 2026."
    facts = facts_from_result(lexnext.extract(text, locale="en"))
    first, second = facts.deadlines
    assert text[slice(*first.range)] == "by 5:00 p.m."
    assert text[slice(*first.trigger)] == "5:00 p.m."
    assert first.date is None
    assert second.date == "2026-05-01"
    assert len(list(build_graph(facts).edges("due"))) == 2


@pytest.mark.parametrize(
    ("lead", "kind", "relation"), [("until", "until", "during"), ("commencing on", "from", "after")]
)
@pytest.mark.parametrize("typed", [False, True])
def test_an_event_date_survives_the_trip_to_the_graph(lead, kind, relation, typed):
    when = f"{lead} December 31, 2027"
    b = Builder(f"The Supplier shall provide support {when}.")
    b.add("obligation", b.text[:-1], action="provide support", timing=when)
    b.add("period.event", when, EventTime(kind), trigger="December 31, 2027")
    if typed:
        b.add("date", "December 31, 2027", DateValue(2027, 12, 31))
    due = only(b.facts().deadlines)
    assert (due.relation, due.date, due.trigger) == (relation, "2027-12-31", None)
    assert b.text[slice(*due.range)] == when


def test_a_date_on_an_invoice_is_not_the_date_of_receipt():
    event = "receipt of the invoice dated May 1, 2026"
    b = Builder(f"The Buyer shall pay upon {event}.")
    b.add("obligation", b.text[:-1], action="pay")
    b.add("period.event", f"upon {event}", EventTime("upon"), trigger=event)
    b.add("date", "May 1, 2026", DateValue(2026, 5, 1))
    due = only(b.facts().deadlines)
    assert due.date is None
    assert b.text[slice(*due.trigger)] == event
