# SPDX-License-Identifier: MIT
"""A duty triggered by receipt of a notice need not require advance notice."""

from datetime import date

import pytest

from lexnext import DateValue, extract
from lexnext.graph import Length, Query, build_graph, facts_from_result, find

from .test_read_result import Builder, DeadlineRule, days, only


@pytest.mark.parametrize(
    ("cue", "event", "relation"),
    [
        ("on", "receipt of a 30-day notice", "on"),
        ("upon", "receipt of thirty (30) days\u2019 written notice", "on"),
        ("after", "receipt of the 30 day notice", "after"),
        ("following", "receipt of a 30-day notice", "after"),
        ("before", "receipt of the 30-day notice", "before"),
        ("not before", "receipt of a 30-day notice", "not_before"),
        ("on or after", "receipt of a 30-day notice", "not_before"),
        ("on or before", "receipt of a 30-day notice", "by"),
        ("upon", "receiving a 30-day notice", "on"),
        ("upon", "the Owner\u2019s receipt of a 30-day notice", "on"),
        ("on", "the day the Seller receives a 30-day notice", "on"),
    ],
)
def test_receipt_is_the_trigger_even_when_the_length_looks_like_a_notice_rule(cue, event, relation):
    text = f"The Buyer shall reply {cue} {event}."
    facts = facts_from_result(extract(text, locale="en"))
    due = only(facts.deadlines)
    assert (due.relation, due.value, due.date) == (relation, None, None)
    assert text[slice(*due.range)] == f"{cue} {event}"
    assert text[slice(*due.trigger)] == event
    graph = build_graph(facts)
    assert only(graph.edges("due")).target == due.id
    assert not find(graph, Query(ahead=Length(30, "day"))).matches
    assert not find(graph, Query(within=Length(30, "day"))).matches


@pytest.mark.parametrize("typed", [True, False])
def test_the_date_printed_on_the_notice_is_not_the_date_of_receipt(typed):
    event = "receipt of a notice dated June 1, 2027"
    b = Builder(f"The Buyer shall reply on {event}.")
    b.add("obligation", b.text[:-1], action="reply", timing=f"on {event}")
    if typed:
        b.add("date", "June 1, 2027", DateValue(2027, 6, 1))
    facts = b.facts()
    due = only(facts.deadlines)
    assert b.text[slice(*due.trigger)] == event
    assert due.date is None
    assert not find(build_graph(facts), Query(due_by=date.max)).matches


@pytest.mark.parametrize("outer", ["within 5 days after", "within 5 days of", "immediately upon"])
def test_only_the_outer_time_controls_a_reply(outer):
    event = "receipt of a 30-day notice"
    text = f"The Buyer shall reply {outer} {event}."
    facts = facts_from_result(extract(text, locale="en"))
    due = only(facts.deadlines)
    assert text[slice(*due.trigger)] == event
    graph = build_graph(facts)
    assert not find(graph, Query(ahead=Length(30, "day"))).matches
    assert bool(find(graph, Query(within=Length(5, "day"))).matches) == outer.startswith("within")


@pytest.mark.parametrize("lead", ["within 5 days after", "within 5 days of"])
def test_an_untyped_outer_limit_still_owns_the_notice_it_mentions(lead):
    event = "receipt of a 30-day notice"
    when = f"{lead} {event}"
    b = Builder(f"The Buyer shall reply {when}.")
    b.add("obligation", b.text[:-1], action="reply", timing=when)
    b.add("deadline", "30-day notice", DeadlineRule("notice", "exact", days(30)), offset="30-day")
    due = only(b.facts().deadlines)
    assert (due.relation, due.value, due.unit) == ("within", 5, "day")
    assert b.text[slice(*due.trigger)] == event


@pytest.mark.parametrize(
    "act",
    [
        "give 30 days\u2019 written notice",
        "give the Seller a 30-day notice",
        "pay upon 30 days\u2019 written notice",
        "pay after giving 30 days\u2019 notice",
    ],
)
def test_outgoing_notice_keeps_its_required_length(act):
    text = f"The Buyer shall {act}."
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    assert find(graph, Query(ahead=Length(30, "day"))).matches
