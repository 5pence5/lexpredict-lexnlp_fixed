# SPDX-License-Identifier: MIT
"""Calendar readings in the graph with and without a separate date extractor."""

import pytest

import lexnext
from lexnext import DateValue
from lexnext.graph import build_graph, facts_from_result
from lexnext.graph.timing import read_date

from .test_read_result import Builder, DeadlineRule, EventTime, Named, days, only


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


@pytest.mark.parametrize("locale", ["en", "en-US", "en-GB"])
def test_the_graph_does_not_choose_between_two_supplied_date_readings(locale):
    text = "The Buyer shall pay by 04/05/2027."
    facts = facts_from_result(lexnext.extract(text, locale=locale))
    limit = only(facts.deadlines)
    assert limit.date is None
    assert "more than one reading" in limit.caution
    assert text[slice(*limit.range)] == "by 04/05/2027"
    assert text[slice(*limit.trigger)] == "04/05/2027"


@pytest.mark.parametrize(
    ("lead", "relation"),
    [
        ("before", "before"),
        ("prior to", "before"),
        ("on or before", "by"),
        ("on or prior to", "by"),
        ("not before", "not_before"),
        ("not prior to", "not_before"),
        ("no sooner than", "not_before"),
    ],
)
@pytest.mark.parametrize("day", ["July 1, 2027", "1 July 2027", "2027-07-01"])
def test_an_absolute_date_preserves_the_whole_direction(lead, relation, day):
    text = f"The Buyer shall pay {lead} {day}."
    facts = facts_from_result(lexnext.extract(text, locale="en"))
    limit = only(facts.deadlines)
    assert (limit.relation, limit.date) == (relation, "2027-07-01")
    assert text[slice(*limit.range)] == f"{lead} {day}"


@pytest.mark.parametrize(
    ("lead", "relation", "dates"),
    [
        ("on", "on", ["March 1, 2027", "June 1, 2027", "October 1, 2027"]),
        ("by", "by", ["1 March 2027", "1 June 2027", "1 October 2027"]),
        ("on or before", "by", ["March 1", "June 1", "October 1, 2027"]),
        ("no later than", "by", ["1 March", "1 June", "1 October 2027"]),
        ("on", "on", ["2027-03-01", "2027-06-01", "2027-10-01"]),
    ],
)
@pytest.mark.parametrize("comma", ["", ","])
def test_a_calendar_schedule_keeps_one_due_edge_per_instalment(lead, relation, dates, comma):
    when = f"{lead} {dates[0]}, {dates[1]}{comma} and {dates[2]}"
    text = f"The Buyer shall make payments {when}."
    facts = facts_from_result(lexnext.extract(text, locale="en"))
    graph = build_graph(facts)
    duty = only(facts.norms)
    assert text[slice(*only(duty.timing))] == when
    assert [d.date for d in facts.deadlines] == ["2027-03-01", "2027-06-01", "2027-10-01"]
    assert {d.relation for d in facts.deadlines} == {relation}
    assert {link.target for link in graph.out(duty.id, "due")} == {d.id for d in facts.deadlines}
    labels = [text[slice(*d.range)] for d in facts.deadlines]
    assert labels == [f"{lead} {dates[0]}", *dates[1:]]
    for item, words in zip(facts.deadlines, dates, strict=True):
        if "2027" in words:
            assert item.caution is None
        else:
            assert "2027" in item.caution


@pytest.mark.parametrize(
    "when",
    [
        "on 1 March 2027 or 1 June 2027",
        "from 1 March 2027 to 1 June 2027",
        "on 31 December and 1 January 2027",
        "on 29 February and 1 March 2027",
        "on 1 March and 1 June of each year",
        "on 1 March 2027, 1 June and 1 October 2028",
        "on 1 March 2027 and again if requested on 1 June 2027",
    ],
)
def test_only_complete_unambiguous_lists_are_expanded(when):
    b = Builder(f"The Buyer shall pay {when}.")
    b.add("obligation", b.text, action="pay", timing=when)
    for words, month, day in [
        ("1 March", 3, 1),
        ("1 June", 6, 1),
        ("1 October", 10, 1),
        ("31 December", 12, 31),
        ("1 January", 1, 1),
        ("29 February", 2, 29),
    ]:
        if words in when:
            year = next((y for y in (2027, 2028) if f"{words} {y}" in when), None)
            b.add("date", f"{words} {year}" if year else words, DateValue(year, month, day))
    deadline = only(b.facts().deadlines)
    if " or " in when:
        assert deadline.date is None
        assert "which date" in deadline.caution
    else:
        assert deadline.caution is None


def test_one_final_year_can_supply_a_leap_day():
    when = "on 29 February and 1 March 2028"
    b = Builder(f"The Buyer shall pay {when}.")
    b.add("obligation", b.text, action="pay", timing=when)
    b.add("date", "29 February", DateValue(None, 2, 29))
    b.add("date", "1 March 2028", DateValue(2028, 3, 1))
    assert [d.date for d in b.facts().deadlines] == ["2028-02-29", "2028-03-01"]


@pytest.mark.parametrize("duration", [True, False])
@pytest.mark.parametrize("timing", [True, False])
@pytest.mark.parametrize(
    ("lead", "event", "relation"),
    [
        ("within 30 days after", "May 1, 2027", "within"),
        ("within 30 days of", "the invoice dated May 1, 2027", "within"),
        ("30 days before", "May 1, 2027", "before"),
        ("at least 30 days prior to", "May 1, 2027", "at_least_before"),
    ],
)
def test_a_calendar_anchor_is_not_a_due_date(timing, duration, lead, event, relation):
    when = f"{lead} {event}"
    b = Builder(f"The Buyer shall pay {when}.")
    b.add("obligation", b.text, action="pay", **({"timing": when} if timing else {}))
    if duration:
        b.add("duration", "30 days", days(30))
    b.add("date", "May 1, 2027", DateValue(2027, 5, 1))
    facts = b.facts()
    limit = only(facts.deadlines)
    assert (limit.date, limit.relation, limit.value, limit.unit) == (None, relation, 30, "day")
    assert b.text[slice(*limit.range)] == when
    assert b.text[slice(*limit.trigger)] == event
    assert only(build_graph(facts).edges("due")).target == limit.id


def test_dates_inside_a_countdown_do_not_create_an_instalment_schedule():
    text = "The Buyer shall pay within 30 days of June 1, 2027 and September 1, 2027."
    limit = only(facts_from_result(lexnext.extract(text, locale="en")).deadlines)
    assert (limit.date, limit.value, limit.unit) == (None, 30, "day")
    assert text[slice(*limit.trigger)] == "June 1, 2027 and September 1, 2027"


def test_a_separate_limit_can_apply_to_each_instalment():
    text = (
        "The Buyer shall pay by June 1, 2027 and September 1, 2027, each within 30 days of invoice."
    )
    facts = facts_from_result(lexnext.extract(text, locale="en"))
    assert {(d.relation, d.date, d.value) for d in facts.deadlines} == {
        ("by", "2027-06-01", None),
        ("by", "2027-09-01", None),
        ("within", None, 30),
    }
    assert len(list(build_graph(facts).edges("due"))) == 3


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


@pytest.mark.parametrize(
    ("lead", "relation"),
    [
        ("on", "on"),
        ("before", "before"),
        ("on or before", "by"),
        ("on or prior to", "by"),
        ("on or after", "not_before"),
        ("not later than", "by"),
        ("no earlier than", "not_before"),
        ("not before", "not_before"),
        ("not prior to", "not_before"),
        ("after", "after"),
        ("from", "after"),
    ],
)
def test_a_defined_date_keeps_both_the_date_and_the_direction(lead, relation):
    text = f'"Closing Date" means 1 May 2027. The Buyer shall pay {lead} the Closing Date.'
    facts = facts_from_result(lexnext.extract(text, locale="en"))
    graph = build_graph(facts)
    link = only(graph.edges("due"))
    assert link.rule == "defined_term"
    assert link.attrs["relation"] == relation
    assert graph.node(link.target).attrs["date"] == "2027-05-01"
    assert [text[p.start : p.end] for p in link.evidence] == ["Closing Date", "1 May 2027"]


def test_prohibiting_action_before_a_named_date_does_not_set_an_upper_limit():
    text = '"Closing Date" means 1 May 2027. The Buyer shall not pay before the Closing Date.'
    graph = build_graph(facts_from_result(lexnext.extract(text, locale="en")))
    link = only(graph.edges("due"))
    assert link.rule == "defined_term"
    assert link.attrs["relation"] == "not_before"
    assert graph.node(link.target).attrs["date"] == "2027-05-01"


@pytest.mark.parametrize(
    "meaning",
    [
        '"Start Date" means 12 June 2027',
        "\u2018Start Date\u2019 shall mean 12 June 2027.",
        '12 June 2027 (the "Start Date")',
        "Start Date: 12 June 2027",
    ],
)
@pytest.mark.parametrize("typed", [True, False])
def test_a_short_date_definition_needs_no_calendar_extractor(meaning, typed):
    duty = "The Buyer shall work from the Start Date"
    b = Builder(f"{meaning}\n{duty}. Payments may take 5 days.")
    term = b.add("term.definition", "Start Date", Named("Start Date"), meaning=meaning)
    b.link("term.refers_to", b.add("term.use", "the Start Date"), term)
    b.add("obligation", duty, action="work")
    if typed:
        b.add("period.event", "from the Start Date", EventTime("from"), trigger="the Start Date")
    # An unrelated duration does not imply that a date extractor was installed.
    b.add("duration", "5 days", days(5))
    facts = b.facts()
    day = only(facts.deadlines)
    assert day.date == "2027-06-12"
    assert day.relation == "on"
    assert b.text[slice(*day.range)] == "12 June 2027"
    edge = only(build_graph(facts).edges("due"))
    assert edge.rule == "defined_term"
    assert edge.attrs["relation"] == "after"


@pytest.mark.parametrize(
    "meaning",
    [
        "the day following 12 June 2027",
        "a date between 12 June 2027 and 3 July 2027",
        "12 June 2027 or 3 July 2027",
        "the date of receipt of the invoice dated 12 June 2027",
    ],
)
@pytest.mark.parametrize("typed", [True, False])
def test_a_date_mentioned_in_a_definition_need_not_be_the_named_day(meaning, typed):
    definition = f'"Start Date" means {meaning}'
    duty = "The Buyer shall pay by the Start Date"
    b = Builder(f"{definition}. {duty}.")
    term = b.add("term.definition", "Start Date", Named("Start Date"), meaning=definition)
    b.link("term.refers_to", b.add("term.use", "the Start Date"), term)
    b.add("obligation", duty, action="pay", timing="by the Start Date")
    b.add("deadline", "by the Start Date", DeadlineRule("by"), trigger="the Start Date")
    if typed:
        b.add("date", "12 June 2027", DateValue(2027, 6, 12))
        if "3 July" in meaning:
            b.add("date", "3 July 2027", DateValue(2027, 7, 3))
    graph = build_graph(b.facts())
    due = graph.node(only(graph.edges("due")).target)
    assert due.label == "by the Start Date"
    assert due.attrs.get("date") is None


def test_a_period_does_not_collapse_to_its_start_date():
    meaning = '"Term" means the period commencing 1 May 2027'
    duty = "The Buyer shall insure the Goods during the Term"
    b = Builder(f"{meaning}. {duty}.")
    term = b.add("term.definition", "Term", Named("Term"), meaning=meaning)
    b.add("date", "1 May 2027", DateValue(2027, 5, 1))
    b.link("term.refers_to", b.add("term.use", "the Term"), term)
    b.add("obligation", duty, action="insure the Goods", timing="during the Term")
    b.add("period.event", "during the Term", EventTime("during"), trigger="the Term")
    graph = build_graph(b.facts())
    due = graph.node(only(graph.edges("due")).target)
    assert due.label == "during the Term"
    assert due.attrs.get("date") is None


def test_a_date_in_another_term_does_not_hide_the_event():
    meaning = '"Agreement" means the sale agreement dated 1 May 2027'
    duty = "The Buyer shall pay on termination of the Agreement"
    b = Builder(f"{meaning}. {duty}.")
    term = b.add("term.definition", "Agreement", Named("Agreement"), meaning=meaning)
    b.add("date", "1 May 2027", DateValue(2027, 5, 1))
    b.link("term.refers_to", b.add("term.use", "the Agreement"), term)
    b.add("obligation", duty, action="pay", timing="on termination of the Agreement")
    b.add(
        "period.event",
        "on termination of the Agreement",
        EventTime("upon"),
        trigger="termination of the Agreement",
    )
    graph = build_graph(b.facts())
    due = graph.node(only(graph.edges("due")).target)
    assert due.label == "on termination of the Agreement"
    assert due.attrs.get("date") is None
