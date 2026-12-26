# SPDX-License-Identifier: MIT
"""An alternative deadline can fall outside a reader's evidence for one branch."""

from datetime import date

import pytest

from lexnext import extract
from lexnext.graph import ContractGraph, Length, Query, build_graph, facts_from_result, find

from .test_read_result import only


def _payment(when):
    name = '"Closing Date" means June 15, 2027. ' if "Closing Date" in when else ""
    text = f"{name}The Buyer shall pay {when}."
    return build_graph(facts_from_result(extract(text, locale="en")))


@pytest.mark.parametrize(
    "when",
    [
        "by June 1, 2027 or within 30 days after delivery",
        "within 30 days after delivery or on or before June 1, 2027",
        "by the earlier of May 1, 2027 and 10 days after delivery",
        "by the later of 10 days after delivery and June 1, 2027",
        "within 10 days after delivery or 30 days after approval",
        "within 10 days after delivery or within 30 days after approval",
        "within 10 days after delivery or, if delayed, within 30 days after delivery",
        "within 30 days (or 60 days if extended) of delivery",
        "within 10 days or such longer period as the Seller may direct",
        "within 10 days after delivery or before the Closing Date",
        "by the Closing Date or within 10 days after delivery",
        "at least 10 days before delivery or at least 30 days before approval",
        "upon 10 days\u2019 notice or upon 30 days\u2019 notice",
        "within 30 days after delivery or upon at least 10 days\u2019 notice",
    ],
)
def test_a_question_cannot_choose_between_competing_limits(when):
    graph = ContractGraph.from_json(_payment(when).to_json())
    match = only(find(graph, Query()).matches)
    assert when in match.quote.text
    assert match.deadlines
    assert all(q.text == graph.quote(q.span) for q in match.deadlines)
    assert any("competing limits" in note for note in match.notes)
    assert not find(graph, Query(due_by=date.max)).matches
    assert not find(graph, Query(within=Length(365, "day"))).matches
    for n in (10, 30):
        assert not find(graph, Query(ahead=Length(n, "day"))).matches


@pytest.mark.parametrize(
    "event",
    [
        "delivery or acceptance",
        "delivery or the Seller's approval",
        "the earlier of delivery or cancellation",
        "the later of June 1, 2027 or July 1, 2027",
        "receipt of an invoice dated June 1, 2027 or July 1, 2027",
        "payment in cash or by bank transfer",
        "delivery or receipt of an invoice, whichever occurs first",
    ],
)
def test_one_offset_can_apply_to_either_trigger(event):
    graph = _payment(f"within 30 days after {event}")
    match = only(find(graph, Query(within=Length(30, "day"))).matches)
    assert not match.notes
    assert not find(graph, Query(within=Length(29, "day"))).matches
    assert not find(graph, Query(due_by=date.max)).matches


def test_the_notice_length_applies_to_both_events():
    graph = _payment("at least 30 days before delivery or cancellation")
    assert find(graph, Query(ahead=Length(30, "day"))).matches


@pytest.mark.parametrize(
    ("first", "query"),
    [
        ("on or before June 1, 2027", Query(due_by=date(2027, 6, 1))),
        ("within 30 days after delivery", Query(within=Length(30, "day"))),
    ],
)
def test_a_separate_limit_still_matches_beside_an_unresolved_choice(first, query):
    graph = _payment(f"{first} and within 5 days of payment or by the Closing Date")
    match = only(find(graph, query).matches)
    assert any("competing limits" in note for note in match.notes)
    assert not find(graph, Query(within=Length(5, "day"))).matches
