# SPDX-License-Identifier: MIT
"""Times within an event never shorten or replace the time for the requested action."""

import json
from dataclasses import replace
from datetime import date

import pytest

from lexnext import DateValue, extract
from lexnext.graph import (
    ConditionTime,
    ContractGraph,
    Deadline,
    Length,
    Query,
    ask,
    build_graph,
    describe,
    facts_from_result,
    find,
    to_markdown,
)
from lexnext.graph.__main__ import _encode

from .helpers import at
from .test_graph_links import contract, duty
from .test_read_result import Builder, days


def read(text):
    result = extract(text, locale="en")
    assert not result.issues
    return build_graph(facts_from_result(result))


def test_the_condition_and_the_right_keep_separate_deadlines_across_storage():
    text = "If Orla fails to pay within 3 days, Pike may terminate the lease within 30 days."
    graph = read(text)
    answer = ask(graph, "Who may terminate the lease?")
    (right,) = answer.matches
    assert [d.text for d in right.deadlines] == ["30 days"]
    (item,) = right.condition_times
    assert isinstance(item, ConditionTime)
    assert item.kind == "if"
    assert item.context.text == "If Orla fails to pay within 3 days"
    assert item.quote.text == "3 days"
    assert item.context.span.contains(item.quote.span)
    assert [graph.quote(e.evidence[0]) for e in graph.edges("condition_time")] == [
        item.context.text
    ]
    assert not find(graph, Query(within=Length(3, "day")))
    assert find(graph, Query(within=Length(30, "day"))).matches == answer.matches
    assert describe(graph, right.duty).condition_times == (item,)
    saved = ContractGraph.from_json(graph.to_json())
    assert find(saved, Query.from_json(answer.query.to_json())) == answer
    assert 'Time in condition: "3 days"' in to_markdown(answer)
    rendered = json.loads(json.dumps(answer, default=_encode))
    row = rendered["matches"][0]
    for quote in row["condition_times"][0]["quote"], row["condition_times"][0]["context"]:
        span = quote["span"]
        assert text[span["start"] : span["end"]] == quote["text"]
    saved.drop_edges(right.duty, "condition_time")
    assert not describe(saved, right.duty).condition_times
    assert describe(saved, right.duty).deadlines == right.deadlines


@pytest.mark.parametrize(
    ("text", "expected", "days"),
    [
        (
            "Unless Orla pays within five days, Pike must return the keys within 14 days.",
            "five days",
            "14 days",
        ),
        (
            "Pike shall pay the invoice within 14 days unless Orla objects within 7 days.",
            "7 days",
            "14 days",
        ),
    ],
)
def test_time_in_an_exception_is_kept_with_that_exception(text, expected, days):
    graph = read(text)
    answer = find(graph, Query())
    (match,) = answer.matches
    (limit,) = match.condition_times
    assert limit.kind == "unless"
    assert limit.quote.text == expected
    assert limit.context in match.exceptions
    assert [q.text for q in match.deadlines] == [days]
    assert not find(graph, Query(within=Length(10, "day")))
    assert "Time in exception" in to_markdown(answer)


def test_cure_period_alone_is_never_a_deadline_for_termination():
    text = "Pike may terminate the lease if the breach is not cured within 30 days of notice."
    graph = read(text)
    (match,) = find(graph, Query()).matches
    assert not match.deadlines
    assert [item.quote.text for item in match.condition_times] == ["30 days of notice"]
    assert not list(graph.edges("due"))
    assert not find(graph, Query(within=Length(31, "day")))


def test_only_the_action_date_can_satisfy_a_calendar_cutoff():
    graph = read("If the notice arrives by June 21, 2027, Pike shall pay the fee by 31 July 2027.")
    assert not find(graph, Query(due_by=date(2027, 6, 21)))
    (match,) = find(graph, Query(due_by=date(2027, 7, 31))).matches
    assert [q.text for q in match.deadlines] == ["by 31 July 2027"]
    assert [item.quote.text for item in match.condition_times] == ["by June 21, 2027"]


@pytest.mark.parametrize(
    ("lead", "kind", "limit"),
    [
        ("If Orla fails to pay by 1 May 2027", "if", "by 1 May 2027"),
        ("If Orla is unable to deliver within 30 days", "if", "30 days"),
        ("Unless Orla pays within 5 days", "unless", "5 days"),
    ],
)
def test_a_shared_condition_is_never_the_deadline_for_each_item(lead, kind, limit):
    graph = read(
        f"{lead}, Pike may:\n\n(a) notify Orla;\n\n(b) withhold the goods;"
        "\n\n(c) demand a refund within 40 days."
    )
    items = find(graph, Query()).matches
    assert len(items) == 3
    for item in items:
        (period,) = item.condition_times
        assert (period.kind, period.context.text, period.quote.text) == (kind, lead, limit)
    assert not items[0].deadlines
    assert not items[1].deadlines
    assert [q.text for q in items[2].deadlines] == ["40 days"]
    assert not find(graph, Query(within=Length(30, "day")))
    assert not find(graph, Query(due_by=date(2027, 5, 1)))
    assert find(graph, Query(within=Length(40, "day"))).matches == (items[2],)


@pytest.mark.parametrize(
    ("lead", "role", "name", "literal", "value", "expected"),
    [
        (
            "If Orla fails to pay by 1 May 2027",
            "condition",
            "date",
            "1 May 2027",
            DateValue(2027, 5, 1),
            "by 1 May 2027",
        ),
        (
            "Unless Orla replies within 5 days",
            "exception",
            "duration",
            "5 days",
            days(5),
            "within 5 days",
        ),
    ],
)
def test_an_inherited_limit_only_needs_the_date_or_duration_once(
    lead, role, name, literal, value, expected
):
    source = Builder(f"{lead}, Pike must: (a) notify Orla; (b) return the deposit.")
    source.add(name, literal, value)
    for action in ("notify Orla", "return the deposit"):
        source.add("obligation", action, action=action, **{role: lead})
    facts = source.facts()
    (deadline,) = facts.deadlines
    assert facts.text[slice(*deadline.range)] == expected
    graph = build_graph(facts)
    assert not list(graph.edges("due"))
    assert len(list(graph.edges("condition_time"))) == 2
    for action in facts.norms:
        (item,) = describe(graph, action.id).condition_times
        assert item.context.text == lead
        assert item.quote.text == expected


@pytest.mark.parametrize("partial", ["1 May 2027", "Orla fails to pay", "fails to pay by 1 May"])
def test_dates_and_their_cues_must_both_be_inside_the_shared_condition(partial):
    source = Builder("If Orla fails to pay by 1 May 2027, Pike must: (a) notify Orla.")
    source.add("date", "1 May 2027", DateValue(2027, 5, 1))
    source.add("obligation", "notify Orla", action="notify Orla", condition=partial)
    assert not source.facts().deadlines


@pytest.mark.parametrize("marked", [True, False])
def test_an_opening_condition_cannot_be_reassigned_to_the_next_action(marked):
    lead = "If Orla has not paid by 1 May 2027"
    clause = "Pike may sell the goods"
    facts = contract(f"{lead}, {clause}.", [duty("sale", clause, "Pike", kind="permission")])
    start, end = at(facts.text, "by 1 May 2027")
    deadline = Deadline(id="may", start=start, end=end, relation="by", date="2027-05-01")
    norm = replace(
        facts.norms[0],
        conditions=(at(facts.text, lead),),
        timing=(deadline.range,) if marked else (),
    )
    graph = build_graph(replace(facts, norms=(norm,), deadlines=(deadline,)))
    (result,) = find(graph, Query()).matches
    assert not result.deadlines
    assert [t.quote.text for t in result.condition_times] == ["by 1 May 2027"]


@pytest.mark.parametrize("cue", ["where", "if", "when", "once", "provided that", "unless"])
def test_a_demand_does_not_consume_the_failure_or_its_period(cue):
    text = (
        f"Pike may withhold the grant on demand {cue} Orla has failed, "
        "within ten days, to supply the details requested by Pike."
    )
    graph = read(text)
    (right,) = find(graph, Query()).matches
    assert [q.text for q in right.deadlines] == ["on demand"]
    (edge,) = graph.edges("due")
    assert text[slice(*graph.node(edge.target).attrs["trigger"])] == "demand"
    assert [item.quote.text for item in right.condition_times] == ["ten days"]


@pytest.mark.parametrize(
    ("text", "expected", "role"),
    [
        (
            "Pike may withhold the grant on demand where Orla has failed, "
            "within the period specified by Pike to supply the details requested by Pike.",
            "within the period specified by Pike",
            "if",
        ),
        (
            "The Client may terminate if the Service Provider failed, "
            "within the applicable cure period, to repair the line.",
            "within the applicable cure period",
            "if",
        ),
        (
            "The grant may be recovered on demand, where: access has been denied "
            "the Customer has failed, within the period specified by the Seller "
            "to supply information requested by the Seller the application has been withdrawn.",
            "within the period specified by the Seller",
            "failure",
        ),
    ],
)
def test_unnumbered_periods_in_an_interrupted_failure(text, expected, role):
    graph = read(text)
    answer = find(graph, Query())
    (right,) = answer.matches
    (item,) = right.condition_times
    assert item.kind == role
    assert item.quote.text == expected
    assert item.quote.span.start == text.index(expected)
    assert item.context.span.contains(item.quote.span)
    assert not find(graph, Query(within=Length(1000, "day")))
    if role == "failure":
        assert item.context.text.endswith("to supply")
        assert "Check which failure this time applies to" in to_markdown(answer)


@pytest.mark.parametrize("comma", [",", ""])
@pytest.mark.parametrize(
    ("period", "relation"),
    [
        ("within 12 days", "within"),
        ("within ten days", "within"),
        ("within the required period", "within"),
        ("within the period specified by the Seller", "within"),
        ("by May 1, 2027", "by"),
        ("within 10 days of the request", "within"),
        ("after notice", "after"),
        ("within 30 days after receipt of the notice", "within"),
        ("within 30 business days", "within"),
        ("before the deadline", "before"),
        ("within five years from the Letter Date", "within"),
    ],
)
def test_a_period_in_a_flattened_list_is_never_the_time_to_recover_the_grant(
    period, relation, comma
):
    text = (
        "The grant may be recovered on demand, where: access has been denied "
        f"the Customer has failed, {period}{comma} to supply information requested "
        "by the Seller the application has been withdrawn."
    )
    graph = read(text)
    (right,) = find(graph, Query()).matches
    assert [q.text for q in right.deadlines] == ["on demand"]
    (item,) = right.condition_times
    assert item.kind == "failure"
    assert item.context.text == f"failed, {period}{comma} to supply"
    assert item.quote.text in {period, period.removeprefix("within ")}
    assert item.quote.span.end == text.index(period) + len(period)
    (edge,) = graph.edges("condition_time")
    assert graph.node(edge.target).attrs["relation"] == relation
    assert not find(graph, Query(within=Length(2000, "day")))
    assert not find(graph, Query(due_by=date(2028, 1, 1)))


@pytest.mark.parametrize(
    "words",
    [
        "has not failed, within a cure period, to deliver",
        "has never failed, within a cure period, to deliver",
        "has failed, within its rights, to deliver",
        "has failed, by agreement, to deliver",
        "has failed, within the cure period, Pike undertakes, to deliver",
        "has failed, within the cure period Orla shall arrange to deliver",
        "has failed, within the cure period Orla may decide to deliver",
        "has failed, within the cure period. Orla is expected to deliver",
        "has failed, within the cure period; (b) to deliver",
        "has failed, within the cure period, to the Supplier",
    ],
)
def test_do_not_complete_a_failure_with_another_item_or_a_new_subject(words):
    action = f"terminate where: cover lapses Orla {words} the records"
    clause = f"Pike may {action}"
    facts = contract(clause, [duty("exit", clause, "Pike", kind="permission", action=action)])
    start, end = at(facts.text, "within the cure period") if "the cure period" in words else (0, 0)
    if end:
        period = Deadline(id="limit", start=start, end=end, relation="within")
        facts = replace(facts, deadlines=(period,))
    assert not list(build_graph(facts).edges("condition_time"))


@pytest.mark.parametrize(
    "text",
    [
        "Upon request, Orla must pay Pike $300.",
        "The Seller shall cure the breach within 30 days of notice.",
        "Pike must record who failed, within the cure period, to repair the line.",
        "The Buyer may return equipment within the applicable warranty period.",
    ],
)
def test_plain_events_and_ordinary_deadlines_never_create_condition_times(text):
    assert not list(read(text).edges("condition_time"))


def test_a_shared_condition_keeps_its_source_clause_and_skips_partial_overlaps():
    clause = "1 If insurance lapses within 5 days of notice, these terms apply."
    text = f"{clause} 2 Orla may resign. 3 Pike must arrange cover."
    facts = contract(
        text,
        [
            duty("resign", "Orla may resign", "Orla", kind="permission"),
            duty("cover", "Pike must arrange cover", "Pike"),
        ],
        clauses=[("1", clause), ("2", "2 Orla may resign."), ("3", "3 Pike must arrange cover.")],
    )
    context = at(facts.text, "If insurance lapses within 5 days of notice")
    start, end = at(facts.text, "5 days of notice")
    limit = Deadline(id="five", start=start, end=end, relation="within", value=5, unit="day")
    facts = replace(
        facts,
        norms=tuple(replace(n, conditions=(context,)) for n in facts.norms),
        deadlines=(limit,),
    )
    graph = build_graph(facts)
    assert not list(graph.edges("due"))
    for m in find(graph, Query()).matches:
        (period,) = m.condition_times
        assert period.quote.clause == "1"
        assert period.context.clause == "1"
    clipped = replace(facts, deadlines=(replace(limit, end=end + 2),))
    assert not list(build_graph(clipped).edges("condition_time"))
