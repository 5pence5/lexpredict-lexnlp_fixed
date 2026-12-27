# SPDX-License-Identifier: MIT
"""Distinguish the party seeking a remedy from the party whose duty failed."""

from dataclasses import asdict

import pytest

from lexnext.graph import ContractGraph, Edge, Facts, Query, ask, build_graph, find, read_question

from .helpers import norm, party


@pytest.fixture(scope="module")
def exchange():
    rows = (
        ("mine", "Orla", "must deliver the records", "obligation"),
        ("theirs", "Pike", "must deliver the records", "obligation"),
        ("review", "Orla", "shall inspect the records", "obligation"),
        ("return", "Pike", "may demand their return", "right"),
        ("cancel", "Orla", "may cancel the licence", "permission"),
    )
    text = " ".join(f"{actor} {action}." for _, actor, action, _ in rows)
    graph = build_graph(
        Facts(
            doc="exchange",
            text=text,
            parties=(
                party(text, "o", "Orla", "Maker", "Company"),
                party(text, "p", "Pike", "Dealer", "Company"),
            ),
            norms=tuple(
                norm(text, key, f"{actor} {action}.", bearer=actor, kind=kind)
                for key, actor, action, kind in rows
            ),
        )
    )
    for source, target in (("mine", "return"), ("theirs", "cancel")):
        graph.add_edge(
            Edge(
                source,
                target,
                "on_breach",
                "previous_duty",
                attrs={"scope": "duty", "certain": False},
            )
        )
    return ContractGraph.from_json(graph.to_json())


@pytest.mark.parametrize(
    "question",
    [
        "What can Pike do if Orla fails to deliver the records?",
        "What can the Dealer do if the Maker doesn't deliver the records?",
        "What could we do if the Maker cannot deliver the records?",
        "If Orla fails to deliver the records, what can Pike do?",
        "What follows if Orla is unable to deliver the records?",
        "What are Pike's options if Orla refuses to deliver the records?",
        "Which remedies can the Dealer seek when Orla neglects to deliver the records?",
        "If Orla forgot to deliver the records, is there any penalty?",
        "Which remedies are available to Pike if Orla does not deliver the records?",
        "What are the consequences of a failure by Orla to deliver the records?",
        "What happens if the Maker delivers the records late?",
        "What can Orla do if we fail to deliver the records?",
    ],
)
def test_the_duty_and_its_link_stay_on_the_correct_side(exchange, question):
    answer = ask(exchange, question, asked_by="p")
    reverse = "if we fail" in question
    assert answer.query.party == ("p" if reverse else "o")
    assert answer.query.consequences
    assert answer == find(exchange, Query(**asdict(answer.query)))
    (duty,) = answer.matches
    assert duty.duty == ("theirs" if reverse else "mine")
    (effect,) = duty.consequences
    assert effect.duty == ("cancel" if reverse else "return")
    assert not effect.stated


@pytest.mark.parametrize(
    "question",
    [
        "What can the Company do if Orla fails to deliver the records?",
        "If Orla fails to deliver the records, what can the Company do?",
        "What options does Pike have if the Company fails to deliver the records?",
        "What can Northpoint do if Orla fails to deliver the records?",
    ],
)
def test_neither_an_unknown_party_nor_a_shared_role_is_silently_discarded(exchange, question):
    answer = ask(exchange, question)
    assert not answer.matches
    assert "Northpoint" in answer.reason or answer.query.ambiguous_party == "Company"


@pytest.mark.parametrize(
    "question",
    [
        "What must Pike do if Orla fails to deliver the records?",
        "What is Pike permitted to do if Orla fails to deliver the records?",
        "What choices does Pike have when Orla notifies the employees?",
    ],
)
def test_a_direct_conditional_request_retains_its_own_subject(exchange, question):
    query = read_question(exchange, question)
    assert query.party == "p"
    assert not query.consequences
