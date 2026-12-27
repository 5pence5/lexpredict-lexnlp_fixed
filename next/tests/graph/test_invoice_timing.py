# SPDX-License-Identifier: MIT
"""Payment dates and related interest questions should concern the same obligation."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    FactPicker,
    Length,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

_HEADER = """SERVICES AGREEMENT

This Agreement is between Orla Limited (the "Consultant"), Kesto Limited (the "Client")
and Brek Limited (the "Agent").

1. SERVICES
"""
_TERMS = """1.1 The Client shall pay every invoice within 25 days of receipt.
1.2 If the Client fails to pay, the Consultant may charge interest.
1.3 The Consultant shall file the report within 4 days.
1.4 If the Consultant fails to file the report, the Consultant shall pay damages.
1.5 The Agent shall send invoices within 7 days of receipt.
1.6 The Agent must send payment instructions within 10 days after acceptance.
"""


def _terms(rows):
    result = extract(_HEADER + rows, locale="en")
    graph = build_graph(facts_from_result(result))
    return ContractGraph.from_json(graph.to_json()), FactPicker(result)


@pytest.fixture(scope="module")
def terms():
    return _terms(_TERMS)


@pytest.mark.parametrize(
    "lead",
    [
        "When is our payment due",
        "When must the Client pay",
        "How long have we got to settle a bill",
        "When is the invoice payable",
    ],
)
@pytest.mark.parametrize(
    "follow",
    [
        "and what interest applies if it slips?",
        "and what happens if we're late?",
        "and is there a penalty if payment is overdue?",
        "and how much do we owe if we miss the deadline?",
    ],
)
def test_payment_deadline_is_independent_of_the_follow_up_about_default(terms, lead, follow):
    graph, _ = terms
    question = f"{lead} {follow}"
    answer = ask(graph, question)
    query = Query.from_json(read_question(graph, question).to_json())
    assert find(graph, query) == answer
    assert query.prefer_dated
    assert query.consequences
    (debt,) = answer.matches
    assert debt.quote.clause == "1.1"
    assert [t.text for t in debt.deadlines] == ["25 days of receipt"]
    assert "1.2" in {c.quote.clause for c in debt.consequences}
    assert not find(graph, replace(query, within=Length(7, "day"))).matches
    assert not find(graph, replace(query, clause="1.3")).matches


@pytest.mark.parametrize("question", ["When is an invoice payable?", "When are bills payable?"])
def test_payable_invoice_requires_a_payment_in_both_searches(terms, question):
    graph, picker = terms
    assert [m.quote.clause for m in ask(graph, question).matches] == ["1.1"]
    assert [p.clause for p in picker.choose(question)] == ["1.1"]


def test_undated_damages_are_distinct_from_the_report_deadline(terms):
    graph, _ = terms
    (damages,) = ask(graph, "When must the Consultant pay damages?").matches
    assert damages.quote.clause == "1.4"
    assert not damages.deadlines
    assert not ask(graph, "When must the Agent pay an invoice?")
    assert {m.quote.clause for m in ask(graph, "Which payments are due?").matches} == {"1.1", "1.4"}


def test_undated_payment_does_not_inherit_the_defaulting_act():
    graph, _ = _terms("""1.1 The Consultant shall file the report.
1.2 If the Consultant fails to file the report, the Consultant shall pay damages.
""")
    question = "When is payment due and what happens if we are late?"
    answer = ask(graph, question)
    assert find(graph, Query.from_json(answer.query.to_json())) == answer
    (debt,) = answer.matches
    assert debt.quote.clause == "1.2"
    assert not debt.deadlines


@pytest.mark.parametrize("event", ["the Consultant is late", "shipment slips"])
def test_extra_event_is_not_read_as_late_payment(terms, event):
    graph, _ = terms
    question = f"When is payment due and what interest applies if {event}?"
    answer = ask(graph, question)
    assert not answer.matches
    assert not answer.query.prefer_dated
    assert find(graph, Query.from_json(answer.query.to_json())) == answer
