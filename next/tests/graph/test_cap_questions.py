# SPDX-License-Identifier: MIT
"""Separate the party whose liability is limited from other names in the question."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    Amount,
    ContractGraph,
    FactPicker,
    Facts,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

from .helpers import at, norm, party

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


@pytest.mark.parametrize(
    ("question", "owner", "recipient", "clauses"),
    [
        ("What is the cap on the Supplier's liability to the Agent?", "Supplier", "Agent", set()),
        ("What is the cap on the Agent's liability to the Buyer?", "Agent", "Buyer", {"1.3"}),
        ("What is the upper limit on what the Agent owes the Buyer?", "Agent", "Buyer", {"1.3"}),
        ("What is the upper limit on what anyone pays the Buyer?", None, "Buyer", {"1.1", "1.3"}),
        (
            "What is the cap on damages owed by the Buyer to the Supplier?",
            "Buyer",
            "Supplier",
            {"1.2"},
        ),
        ("What is the limit on damages paid to the Agent by the Buyer?", "Buyer", "Agent", set()),
        ("What is the cap on damages paid to the Buyer by the Agent?", "Agent", "Buyer", {"1.3"}),
        ("What is the maximum liability to the Supplier?", None, "Supplier", {"1.2"}),
        (
            "What is the upper limit on liability of the Buyer to Coro Limited?",
            "Buyer",
            "Agent",
            set(),
        ),
        ("What is the most the Buyer must pay the Agent?", "Buyer", "Agent", set()),
        (
            "What is the most the Supplier must pay in damages to the Buyer?",
            "Supplier",
            "Buyer",
            {"1.1"},
        ),
        ("What is the cap on liability to the Buyer under clause 1.3?", None, "Buyer", {"1.3"}),
        ("Under clause 1.2, what is the cap on liability to the Buyer?", None, "Buyer", set()),
    ],
)
def test_caps_track_explicit_recipients_even_without_payment_links(
    terms, question, owner, recipient, clauses
):
    graph, picker, roles = terms
    query = read_question(graph, question)
    assert query.caps
    assert query.party == roles.get(owner)
    assert query.payee == roles[recipient]
    answer = ask(graph, question)
    assert answer == find(graph, Query.from_json(query.to_json()))
    assert {m.quote.clause for m in answer.matches} == clauses
    assert {p.clause for p in picker.choose(question)} == clauses


@pytest.mark.parametrize(
    "target",
    [
        "the Supplier",
        "Burin Holdings Limited",
        "the broker",
        "the Buyer's agent",
        "the Buyer or the Agent",
        "the Buyer, the Agent",
        "the Buyer and its subsidiaries",
        "us",
    ],
)
def test_a_conflicting_or_unclear_recipient_never_widens_the_search(terms, target):
    graph, picker, _ = terms
    question = f"What is the cap on the Supplier's liability to {target}?"
    answer = ask(graph, question)
    assert not answer
    assert answer.reason
    assert answer == find(graph, Query.from_json(answer.query.to_json()))
    assert not picker.choose(question)


def test_a_limit_and_an_ordinary_payment_have_distinct_payee_filters(terms):
    graph, _, roles = terms
    question = "What is the upper limit on the Agent's liability to me?"
    limited = read_question(graph, question, asked_by=roles["Buyer"])
    assert limited == Query(party=roles["Agent"], payee=roles["Buyer"], caps=True)
    (limit,) = find(graph, limited).matches
    assert limit.quote.clause == "1.3"
    assert not find(graph, replace(limited, payee=roles["Supplier"]))
    assert not find(graph, replace(limited, payee=roles["Agent"]))
    (payment,) = find(graph, replace(limited, caps=False)).matches
    assert payment.quote.clause == "1.4"
    with pytest.raises(ValueError, match="no party"):
        find(graph, replace(limited, payee="unknown"))


def _supplied_limit(body, *, linked=(), condition=(), bearer="Arden"):
    text = f"Arden, Burin and Coro agree. {body}"
    start, end = at(text, "$420")
    duty = norm(
        text,
        "limit",
        body,
        kind="exemption",
        bearer=bearer,
        action="exceed $420",
        counterparties=linked,
        conditions=condition,
    )
    return build_graph(
        Facts(
            doc="supply",
            text=text,
            parties=(
                party(text, "a", "Arden"),
                party(text, "b", "Burin"),
                party(text, "c", "Coro"),
            ),
            norms=(duty,),
            amounts=(Amount(id="amount", kind="cap", start=start, end=end, value="420"),),
        )
    )


def test_a_supplied_recipient_link_keeps_the_condition_with_the_limit():
    event = "If Coro reports damage"
    body = f"{event}, Arden's liability for claims by Burin shall not exceed $420."
    graph = _supplied_limit(body, linked=("Burin",), condition=(event,))
    question = "What is the upper limit on Arden's liability to Burin?"
    query = read_question(graph, question, show_remedies=True)
    answer = ask(graph, question, show_remedies=True)
    assert answer == find(graph, query)
    (limit,) = answer.matches
    assert limit.quote.text == body
    assert [c.text for c in limit.conditions] == [event]
    assert not limit.consequences
    assert not find(graph, replace(query, payee="c"))


def test_a_conflict_between_a_link_and_the_clause_needs_review():
    body = "Arden's liability to Coro for goods ordered by Burin shall not exceed $420."
    graph = _supplied_limit(body, linked=("Burin",))
    assert find(graph, Query(caps=True))
    assert not find(graph, Query(caps=True, payee="b"))
    assert not find(graph, Query(caps=True, payee="c"))


def test_a_shared_limit_must_be_identifiable_as_such():
    shared = _supplied_limit("Each party's liability shall not exceed $420.", bearer="Each party")
    (limit,) = find(shared, Query(caps=True, payee="b")).matches
    assert any("shared limit" in note for note in limit.notes)
    unspecified = _supplied_limit("Arden's liability shall not exceed $420.")
    assert find(unspecified, Query(caps=True, party="a"))
    assert not find(unspecified, Query(caps=True, party="a", payee="b"))
