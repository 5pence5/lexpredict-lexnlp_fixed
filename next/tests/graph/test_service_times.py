# SPDX-License-Identifier: MIT
"""Keep a promised service limit distinct from the target that may sit beside it."""

from datetime import date

import pytest

from lexnext import extract
from lexnext.graph import FactPicker, Length, Query, ask, build_graph, facts_from_result, find

from .test_read_result import only


@pytest.mark.parametrize(
    ("order", "quote", "value", "unit"),
    [
        ("provide support", "with a guaranteed response time of 3 hours", 3, "hour"),
        ("provide support", "with a required repair time of 5 working days", 5, "business_day"),
        ("provide support", "with a response time not exceeding two hours", 2, "hour"),
        ("maintain a", "maximum resolution time of three (3) hours", 3, "hour"),
        ("guarantee a", "turnaround time of 2 days", 2, "day"),
    ],
)
def test_a_service_interval_keeps_its_qualifier_and_unit(order, quote, value, unit):
    text = f"The Provider shall {order} {quote}."
    facts = facts_from_result(extract(text, locale="en"))
    due = only(facts.deadlines)
    assert (due.relation, due.value, due.unit) == ("within", value, unit)
    assert text[slice(*due.range)] == quote
    graph = build_graph(facts)
    assert only(graph.edges("due")).target == due.id
    assert find(graph, Query(within=Length(value, unit))).matches
    assert not find(graph, Query(within=Length(value - 1, unit))).matches


def test_a_promise_and_a_faster_goal_keep_their_separate_meanings():
    text = (
        "The Provider shall offer support with a guaranteed response time of 3 hours "
        "with a goal of arrival on site within 2 hours."
    )
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    match = only(find(graph, Query(within=Length(3, "hour"))).matches)
    assert [q.text for q in match.deadlines] == [
        "with a guaranteed response time of 3 hours",
        "2 hours",
    ]
    assert any("goal" in n and "2 hours" in n for n in match.notes)
    assert not find(graph, Query(within=Length(2, "hour"))).matches


def test_the_same_service_commitment_guides_questions_and_passage_search():
    text = (
        "SERVICE AGREEMENT\n\n1. PARTIES\n"
        '1.1 Pulse Services Ltd (the "Provider") and Alpha Inc. (the "Buyer").\n\n'
        "2. SUPPORT\n2.1 The Provider shall provide support with a guaranteed response time "
        "of 3 hours with a goal of arrival within 2 hours."
    )
    result = extract(text, locale="en")
    graph = build_graph(facts_from_result(result))
    picker = FactPicker(result)
    early = "What must the Provider do within two hours?"
    later = "What must the Provider do within three hours?"
    assert not ask(graph, early).matches
    assert not picker.choose(early)
    assert only(ask(graph, later).matches).notes
    assert only(picker.choose(later)).clause == "2.1"


def test_the_following_duty_can_still_have_a_firm_deadline():
    text = (
        "The Provider shall provide support with a goal of resolution within 2 hours "
        "and shall send an incident report within 4 hours."
    )
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    assert not find(graph, Query(within=Length(2, "hour"))).matches
    match = only(find(graph, Query(within=Length(4, "hour"))).matches)
    assert [q.text for q in match.deadlines] == ["4 hours"]
    assert not match.notes


@pytest.mark.parametrize(
    ("when", "query"),
    [
        ("with a goal of restoring service within 2 hours", Query(within=Length(2, "hour"))),
        ("with the aim of completion by July 1, 2027", Query(due_by=date.max)),
        (
            "with a target of providing notice at least 14 days before cancellation",
            Query(ahead=Length(10, "day")),
        ),
    ],
)
def test_a_goal_remains_visible_without_answering_a_time_filter(when, query):
    text = f"The Provider shall act {when}."
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    match = only(find(graph, Query()).matches)
    assert match.deadlines
    assert any("goal" in n for n in match.notes)
    assert not find(graph, query).matches


def test_a_goal_can_also_be_the_object_of_a_firm_deadline():
    text = "The Provider shall achieve the response goal within 2 hours."
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    match = only(find(graph, Query(within=Length(2, "hour"))).matches)
    assert not match.notes


def test_the_term_and_the_response_time_limit_both_apply():
    text = (
        "The Provider shall supply support during the Term with a maximum response time of 3 hours."
    )
    facts = facts_from_result(extract(text, locale="en"))
    assert [text[slice(*p)] for p in only(facts.norms).timing] == [
        "during the Term",
        "with a maximum response time of 3 hours",
    ]
    assert len(list(build_graph(facts).edges("due"))) == 2


def test_two_distinct_service_limits_can_share_one_verb():
    text = (
        "The Provider shall meet a guaranteed response time of three (3) hours "
        "and a maximum resolution time of 2 days."
    )
    facts = facts_from_result(extract(text, locale="en"))
    assert [(d.value, d.unit) for d in facts.deadlines] == [(3, "hour"), (2, "day")]
    assert len(list(build_graph(facts).edges("due"))) == 2


def test_a_requirement_not_to_exceed_the_response_interval_is_an_upper_limit():
    text = "The response time shall not exceed 3 hours."
    facts = facts_from_result(extract(text, locale="en"))
    due = only(facts.deadlines)
    assert (due.relation, due.value, due.unit) == ("within", 3, "hour")
    assert only(build_graph(facts).edges("due")).target == due.id


@pytest.mark.parametrize(
    "order",
    [
        "measure the average response time of 3 hours",
        "report on services with a guaranteed response time of 3 hours",
        "provide support with a target response time of 3 hours",
        "provide support with a minimum response time of 3 hours",
        "provide support with a guaranteed response time of 3 hours or more",
        "provide support with a guaranteed response time of 3 hours per day",
        "not guarantee a response time of 3 hours",
        "pay the fee if the Vendor agrees to a maximum response time of 3 hours",
    ],
)
def test_response_metrics_are_not_all_deadlines(order):
    text = f"The Provider shall {order}."
    facts = facts_from_result(extract(text, locale="en"))
    assert facts.norms
    assert not list(build_graph(facts).edges("due"))
