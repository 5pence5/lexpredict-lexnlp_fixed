# SPDX-License-Identifier: MIT
"""Separate the party whose liability is limited from other names in the question."""

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    FactPicker,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

_AGREEMENT = """SUPPLY AGREEMENT

This Agreement is between Arden Limited (the "Supplier"), Burin Limited (the "Buyer")
and Coro Limited (the "Agent").

1. LIABILITY
1.1 The Supplier's total liability to the Buyer shall not exceed $160 per year.
1.2 The Buyer's total liability to the Supplier shall not exceed $310 per year.
1.3 The Agent's total liability to the Buyer shall not exceed $620 per year.
1.4 The Agent shall pay the Buyer a service fee of $45.
1.5 The Buyer must maintain insurance of not less than $1,000.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_AGREEMENT, locale="en")
    facts = facts_from_result(result)
    roles = {role: party.id for party in facts.parties for role in party.aliases}
    return ContractGraph.from_json(build_graph(facts).to_json()), FactPicker(result), roles


@pytest.mark.parametrize(
    ("question", "owner", "clauses"),
    [
        ("What is the upper limit on what anyone pays out?", None, {"1.1", "1.2", "1.3"}),
        ("What is the upper limit on liability?", None, {"1.1", "1.2", "1.3"}),
        ("What is the upper limit on the Supplier's liability?", "Supplier", {"1.1"}),
        ("What is the upper limit on what the Buyer must pay?", "Buyer", {"1.2"}),
        ("What is the most the Agent must pay?", "Agent", {"1.3"}),
        ("What is the upper limit on liability for the Supplier?", "Supplier", {"1.1"}),
        ("What's the upper limit on Coro Limited's total liability?", "Agent", {"1.3"}),
        ("What's the most the Buyer could have to pay the Supplier?", "Buyer", {"1.2"}),
        ("What is the cap on the supplier's liability to the buyer?", "Supplier", {"1.1"}),
        ("What is the maximum liability of the Agent to the Buyer?", "Agent", {"1.3"}),
    ],
)
def test_graph_and_picker_read_the_same_owner(terms, question, owner, clauses):
    graph, picker, roles = terms
    query = read_question(graph, question)
    assert query.caps
    assert query.party == roles.get(owner)
    assert query.refusal is None
    answer = ask(graph, question)
    assert answer == find(graph, Query.from_json(query.to_json()))
    assert {m.quote.clause for m in answer.matches} == clauses
    assert {p.clause for p in picker.choose(question)} == clauses


@pytest.mark.parametrize(
    "question",
    [
        "What is the upper limit on what the broker pays?",
        "What is the upper limit on what the broker pays the Buyer?",
        "What is the upper limit on liability of Rowan to the Buyer?",
        "What is the upper limit on Arden Valley Limited's liability?",
        "What is the cap on rowan's liability to the Supplier?",
        "What is the maximum liability of the carrier?",
    ],
)
def test_an_unknown_owner_cannot_be_replaced_by_the_recipient_or_everyone(terms, question):
    graph, picker, _ = terms
    answer = ask(graph, question)
    assert not answer
    assert answer.reason
    assert answer == find(graph, read_question(graph, question))
    assert not picker.choose(question)


def test_the_asking_party_can_own_the_limit(terms):
    graph, picker, roles = terms
    question = "What is the upper limit on what we pay?"
    assert not ask(graph, question)
    assert not picker.choose(question)
    query = read_question(graph, question, asked_by=roles["Agent"])
    assert query.party == roles["Agent"]
    (limit,) = find(graph, Query.from_json(query.to_json())).matches
    assert limit.quote.clause == "1.3"
