# SPDX-License-Identifier: MIT
"""Everyday wording should help find the right action and preserve its source."""

import pytest

from lexnext import extract
from lexnext.graph import FactPicker, ask, build_graph, facts_from_result
from lexnext.graph.topics import subject, wording

_CONTRACT = """SUPPLY CONTRACT

This Agreement is made between Pike Tools Ltd (the "Supplier") and
Orla Foods plc (the "Buyer").

1. REQUIREMENTS
1.1 The Supplier shall attend each annual meeting.
1.2 The Supplier shall schedule the annual meeting.
1.3 The Supplier shall take attendance at the meeting.
1.4 The Supplier may attend any hearing.
1.5 The Supplier must show up for an inspection.
1.6 The Supplier shall send a report at the end of each calendar month.
1.7 The Supplier shall send an invoice monthly.
1.8 The Supplier shall send a report every week.
1.9 The Supplier shall send a report once a year.
1.10 The Supplier may terminate the contract early.
1.11 The Supplier may withdraw earlier on notice.
1.12 The Supplier must maintain liability insurance.
1.13 The Supplier must maintain the pumps.
1.14 The Supplier shall carry an insurance certificate.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_CONTRACT, locale="en")
    return build_graph(facts_from_result(result)), FactPicker(result)


@pytest.mark.parametrize(
    ("question", "clause"),
    [
        ("Must the Supplier show up for an annual meeting?", "1.1"),
        ("What happens if the Supplier doesn't turn up to an annual meeting?", "1.1"),
        ("May the Supplier turn up at a hearing?", "1.4"),
        ("Does the Supplier have to attend an inspection?", "1.5"),
        ("Who must send a monthly report?", "1.6"),
        ("Must the Supplier send a report every calendar month?", "1.6"),
        ("Which report is required weekly?", "1.8"),
        ("Does the Supplier send a report each year?", "1.9"),
        ("Can the Supplier get out of these talks early?", "1.11"),
        ("What insurance does the Supplier have to carry?", "1.12"),
        ("What cover must the Supplier carry?", "1.12"),
        ("Must the Supplier carry liability insurance?", "1.12"),
        ("Can the Supplier carry an insurance certificate?", "1.14"),
    ],
)
def test_find_the_action_among_similar_clauses(terms, question, clause):
    graph, picker = terms
    (match,) = ask(graph, question).matches
    assert match.quote.clause == clause
    span = match.quote.span
    assert match.quote.text == _CONTRACT[span.start : span.end]
    first = picker.choose(question)[0]
    assert first.clause == clause
    assert first.text == _CONTRACT[first.start : first.end]


def test_getting_out_of_a_contract_means_ending_it(terms):
    graph, _ = terms
    answer = ask(graph, "Can the Supplier get out of the contract early?")
    assert answer.query.action_verb == "terminate"
    assert [m.quote.clause for m in answer.matches] == ["1.10"]


def test_each_month_is_a_frequency_and_keeps_both_types_of_filing(terms):
    graph, _ = terms
    answer = ask(graph, "What must the Supplier send each month?")
    assert [m.quote.clause for m in answer.matches] == ["1.6", "1.7"]
    assert not answer.query.within


@pytest.mark.parametrize(
    ("phrase", "ordinary"),
    [
        ("turn up to an emergency in time", "attend an emergency in time"),
        ("showed up at the next inspection", "attend the next inspection"),
        ("carry commercial liability insurance", "maintain commercial liability insurance"),
        ("carrying health insurance for employees", "maintain health insurance for employees"),
        ("get out of a lease", "terminate a lease"),
        ("get out of the negotiations", "withdraw from the negotiations"),
        ("once per calendar quarter", "quarterly"),
        ("every day", "daily"),
    ],
)
def test_wording_of_a_duty_can_be_indexed_both_ways(phrase, ordinary):
    assert subject(phrase) == subject(ordinary)


@pytest.mark.parametrize(
    "phrase",
    [
        "turn up the radio at a meeting",
        "show up in a report",
        "turn up to ten percent of the stock",
        "turn up to emergency lights",
        "pay within a month",
        "meet every other week",
        "once the month ends",
        "carry insurance documents",
        "carry a copy of the insurance policy",
        "carry insurance coverage certificates",
        "what cover must we carry the furniture under?",
        "carry the seat cover",
        "get out of the building",
        "get out of paying rent",
        "what do we get out of the deal?",
    ],
)
def test_leave_literal_meanings_and_deadlines_alone(phrase):
    assert wording(phrase) == phrase
