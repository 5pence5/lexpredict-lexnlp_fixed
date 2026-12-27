# SPDX-License-Identifier: MIT
"""An order and the contract establishing it can be cancelled on different terms."""

import pytest

from lexnext import extract
from lexnext.graph import FactPicker, ask, build_graph, facts_from_result
from lexnext.graph.topics import subject

_TEXT = """DELIVERY AGREEMENT

This Agreement is made between Orla Tools Ltd, a company incorporated in England
(the "Supplier"), and Pike Foods plc, a company incorporated in England (the "Buyer").

1. ORDERS
1.1 The Buyer may cancel orders at its discretion.
1.2 The Supplier may cancel deliveries on five days' notice.

2. TERMINATION
2.1 The Supplier may terminate this agreement by giving the Buyer ten days' notice.
2.2 The Buyer may terminate this agreement by giving the Supplier forty days' notice.
"""


@pytest.fixture(scope="module")
def contract():
    result = extract(_TEXT, locale="en")
    return build_graph(facts_from_result(result)), FactPicker(result)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Can the Buyer cancel orders?", ["1.1"]),
        ("Can the Supplier cancel orders?", []),
        ("Can the Buyer cancel an appointment?", []),
        ("Can the Supplier cancel appointments without notice?", []),
        ("Can the Supplier cancel orders without cause?", []),
        ("Can the Supplier cancel orders without notice?", []),
        ("Can Pike Foods plc cancel the agreement?", ["2.2"]),
        ("Can the Supplier terminate the contract?", ["2.1"]),
        ("May the Supplier end the deal?", ["2.1"]),
        ("Can the Buyer cancel this contract without notice?", ["2.2"]),
        ("Can the Supplier cancel deliveries without notice?", ["1.2"]),
        ("Can the Buyer cancel deliveries without notice?", []),
    ],
)
def test_a_direct_question_keeps_the_actor_and_what_may_be_cancelled(contract, question, expected):
    graph, picker = contract
    answer = ask(graph, question)
    assert [m.quote.clause for m in answer.matches] == expected
    found = picker.choose(question)
    assert [f.clause for f in found] == expected
    assert all(_TEXT[f.start : f.end] == f.text for f in found)


@pytest.mark.parametrize(("role", "expected"), [("Supplier", "2.1"), ("Buyer", "2.2")])
def test_asking_for_the_notice_period_keeps_the_correct_party(contract, role, expected):
    graph, picker = contract
    question = f"How much notice must the {role} give to terminate the agreement?"
    assert [m.quote.clause for m in ask(graph, question).matches] == [expected]
    found = picker.choose(question)
    assert [f.clause for f in found] == [expected]
    assert found[0].kind == "notice"


@pytest.mark.parametrize(
    "text",
    [
        "cancel orders under this agreement",
        "end this contract period",
        "cancel a contract renewal",
        "deliver a notice under this agreement",
    ],
)
def test_an_incidental_contract_mention_is_not_the_thing_being_ended(text):
    assert "contract" not in subject(text)


@pytest.mark.parametrize(
    "text",
    [
        "Each party may cancel the agreement on notice.",
        "The contract may only be terminated upon notice.",
        "Notice of termination of this deal must be in writing.",
    ],
)
def test_the_agreement_can_also_be_the_subject_of_a_passive_clause(text):
    assert "contract" in subject(text)
