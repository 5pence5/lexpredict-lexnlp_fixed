# SPDX-License-Identifier: MIT
"""A reply differs from issuing an order, storing it and deciding its merits."""

import pytest

from lexnext import extract
from lexnext.graph import FactPicker, ask, build_graph, facts_from_result, find
from lexnext.graph.topics import subject, wording

_TEXT = """DISPATCH AGREEMENT

This Agreement is made between Orla Tools Ltd, a company incorporated in England
(the "Supplier"), and Pike Foods plc, a company incorporated in England (the "Buyer").

1. ORDERS
1.1 The Buyer shall send a purchase order to the Supplier.
1.2 The Supplier shall accept or reject each purchase order within 10 days.
1.3 The Supplier shall keep a copy of each purchase order.
1.4 The Buyer shall approve or decline each request for an extension.
1.5 The Buyer must reply to each complaint.
1.6 The Supplier shall record all complaints.
1.7 The Buyer must answer each application.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_TEXT, locale="en")
    return build_graph(facts_from_result(result)), FactPicker(result)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What if the Supplier never answers a purchase order?", ["1.2"]),
        ("What happens if the Supplier refuses to respond to a purchase order?", ["1.2"]),
        ("What if the Buyer never gives a response to our purchase order?", []),
        ("Does the Supplier have to answer our purchase order?", ["1.2"]),
        ("Can the Supplier respond to a purchase order?", ["1.2"]),
        ("Who has to reply to our purchase order?", ["1.2"]),
        ("Who must answer a request for an extension?", ["1.4"]),
        ("Does the Buyer have to answer a complaint?", ["1.5"]),
        ("Does the Supplier have to reply to a complaint?", []),
        ("What if the Buyer fails to answer a complaint?", ["1.5"]),
        ("Who must answer the application?", ["1.7"]),
        ("Who has to approve or reject an application?", []),
        ("Does the Buyer have to accept or reject each application?", []),
        ("Can the Buyer reject an application?", []),
    ],
)
def test_require_the_right_actor_and_an_answer_to_the_requested_item(terms, question, expected):
    graph, picker = terms
    answer = ask(graph, question)
    assert [m.quote.clause for m in answer.matches] == expected
    assert find(graph, answer.query) == answer
    found = picker.choose(question)
    assert [p.clause for p in found] == expected
    assert all(_TEXT[p.start : p.end] == p.text for p in found)


@pytest.mark.parametrize(
    "act",
    [
        "approve or decline a proposal",
        "reject or accept a written offer",
        "accept\nor reject the Supplier's application",
        "accepts or rejects a bid",
    ],
)
def test_a_decision_can_answer_a_request(act):
    assert "respond" in subject(act)
    assert "respond" not in wording(act)


@pytest.mark.parametrize(
    "act",
    [
        "accept or approve a request",
        "reject or decline an offer",
        "accept or reject the goods",
        "answer the telephone",
        "write the correct answer on the form",
        "provide a response time estimate",
    ],
)
def test_other_actions_are_left_alone(act):
    assert "respond" not in subject(act)
    assert wording(act) == act
