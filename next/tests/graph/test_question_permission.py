# SPDX-License-Identifier: MIT
"""Check the requested act and party in direct questions about permission."""

from dataclasses import asdict, replace

import pytest

from lexnext import extract
from lexnext.graph import FactPicker, Facts, Query, ask, build_graph, facts_from_result, find

from .helpers import norm, party

_TEXT = """CONDUCT AGREEMENT

This Agreement is made between Orla Tools Ltd, a company incorporated in England
(the "Seller"), and Pike Foods plc, a company incorporated in England (the "Buyer").

1. STORAGE
1.1 The Seller may open the warehouse.
1.2 The Buyer may enter the warehouse.
1.3 The Seller may store the crates.
1.4 The Buyer may move the crates.
1.5 The Seller shall send the records to the Buyer.
1.6 The Seller may copy the drawings.
1.7 The Buyer shall not copy the drawings.
1.8 The Seller may raise the fees.
1.9 The Buyer shall pay the fees.
"""


@pytest.fixture(scope="module")
def result():
    return extract(_TEXT, locale="en")


@pytest.fixture(scope="module")
def contract(result):
    return build_graph(facts_from_result(result)), FactPicker(result)


@pytest.mark.parametrize(
    ("question", "clause", "kind"),
    [
        ("Can the Seller open the warehouse?", "1.1", "permission"),
        ("May Pike Foods plc enter the warehouse?", "1.2", "permission"),
        ("Could the Seller store the crates?", "1.3", "permission"),
        ("Is the Buyer allowed to move the crates?", "1.4", "permission"),
        ("Can the Seller copy the drawings?", "1.6", "permission"),
        ("Can the Buyer copy the drawings?", "1.7", "prohibition"),
        ("Can Orla Tools Ltd put the fees up?", "1.8", "permission"),
    ],
)
def test_the_same_action_can_be_allowed_for_one_party_and_barred_for_the_other(
    contract, question, clause, kind
):
    graph, picker = contract
    answer = ask(graph, question)
    assert answer.query.action_verb
    assert answer == find(graph, Query(**asdict(answer.query)))
    (match,) = answer.matches
    (pick,) = picker.choose(question)
    assert match.quote.clause == pick.clause == clause
    assert pick.kind == kind
    assert match.quote.text in pick.text == _TEXT[pick.start : pick.end]


@pytest.mark.parametrize(
    "question",
    [
        "Can the Buyer open the warehouse?",
        "May the Seller enter the warehouse?",
        "Is the Buyer allowed to store the crates?",
        "Could the Seller move the crates?",
        "Can the Seller sell the records?",
        "Can the Buyer send the records?",
        "Can Pike Foods plc increase the fees?",
        "Can the Seller store the drawings?",
        "Can the Seller copy the crates?",
    ],
)
def test_a_role_an_object_or_a_recipient_alone_cannot_supply_an_action(contract, question):
    graph, picker = contract
    assert not ask(graph, question)
    assert not picker.choose(question)


def test_a_complete_textual_match_can_be_shown_as_a_passage_when_the_action_was_missed(result):
    missing = replace(
        result,
        extractions=tuple(
            f for f in result if not (f.kind == "permission" and "open the warehouse" in f.text)
        ),
    )
    question = "Can the Seller open the warehouse?"
    assert not ask(build_graph(facts_from_result(missing)), question)
    (pick,) = FactPicker(missing).choose(question)
    assert pick.kind == "passage"
    assert pick.clause == "1.1"
    assert "open the warehouse" in pick.text
    assert not FactPicker(missing).choose("Can the Buyer open the warehouse?")


def test_a_verb_used_only_in_a_condition_is_not_the_requested_act():
    text = "If Pike opens the warehouse, Orla may enter the warehouse."
    graph = build_graph(
        Facts(
            doc="sale",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike")),
            norms=(
                norm(
                    text,
                    "enter",
                    text,
                    kind="permission",
                    bearer="Orla",
                    conditions=("If Pike opens the warehouse",),
                ),
            ),
        )
    )
    assert not ask(graph, "Can Orla open the warehouse?")
    assert [m.duty for m in ask(graph, "May Orla enter the warehouse?").matches] == ["enter"]
    assert [m.duty for m in find(graph, Query("o", action_verb="enter")).matches] == ["enter"]


@pytest.mark.parametrize(
    "question",
    [
        "What may the Seller do?",
        "Can the Buyer open or enter the warehouse?",
        "Can the Seller stop working because payment is late?",
        "What happens if the Buyer moves the crates?",
    ],
)
def test_only_a_direct_question_about_a_single_act_uses_the_filter(contract, question):
    graph, _ = contract
    assert ask(graph, question).query.action_verb is None
