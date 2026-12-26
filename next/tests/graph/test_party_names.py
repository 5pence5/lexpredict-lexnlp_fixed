# SPDX-License-Identifier: MIT
from dataclasses import replace

import pytest

from lexnext.graph import Facts, Term, ask, build_graph
from lexnext.graph.who import Parties

from .helpers import at, norm, party


@pytest.mark.parametrize("name", ["The Buyer", "THE BUYER", "The   Buyer"])
def test_a_party_with_an_initial_article_can_be_named_with_or_without_it(name):
    text = f"{name} and Orla agree. Buyer means {name}. The Buyer shall pay Orla."
    start, end = at(text, f"Buyer means {name}")
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "b", name), party(text, "o", "Orla")),
        norms=(norm(text, "pay", "The Buyer shall pay Orla", bearer="The Buyer"),),
        terms=(Term(id="term", start=start, end=end, term="Buyer"),),
    )
    graph = build_graph(facts)
    assert [m.duty for m in ask(graph, "What must the Buyer do?").matches] == ["pay"]
    assert [e.target for e in graph.out("term", "names")] == ["b"]
    assert Parties(facts).lookup("the Buyer") == "b"


def test_dropping_an_article_cannot_give_a_shared_role_to_one_party():
    text = "Pike and Orla agree. The Supplier shall deliver the goods. Orla shall pack them."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "p", "Pike", "The Supplier"), party(text, "o", "Orla", "Supplier")),
        norms=(
            norm(text, "deliver", "The Supplier shall deliver the goods", bearer="The Supplier"),
            norm(text, "pack", "Orla shall pack them", bearer="Orla"),
        ),
    )
    graph = build_graph(facts)
    assert not graph.out("deliver", "bound")
    assert [e.target for e in graph.out("pack", "bound")] == ["o"]
    assert Parties(facts).lookup("Supplier") is None
    assert ask(graph, "What must the Supplier do?").query.ambiguous_party == "Supplier"


@pytest.mark.parametrize("other", ["Supplier", "The Supplier"])
def test_two_parties_claiming_the_same_mention_cannot_be_settled_by_order(other):
    text = "Orla and Pike agree. The Supplier must sign."
    parties = tuple(
        replace(party(text, key, name, "Supplier"), mentions=(at(text, mention),))
        for key, name, mention in (("o", "Orla", "Supplier"), ("p", "Pike", other))
    )
    facts = Facts(
        doc="deal",
        text=text,
        parties=parties,
        norms=(norm(text, "sign", "The Supplier must sign", bearer="The Supplier"),),
    )
    for order in (parties, parties[::-1]):
        graph = build_graph(replace(facts, parties=order))
        assert not graph.out("sign", "bound")


def test_a_shared_recipient_does_not_hide_the_subject_of_a_condition():
    condition = "If either party notifies the Supplier"
    text = f"Orla and Pike agree. {condition}, it must pay."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "o", "Orla", "Supplier"), party(text, "p", "Pike", "Supplier")),
    )
    assert Parties(facts).subject(at(text, condition)).parties == ("o", "p")


def test_a_party_named_by_its_role_is_not_every_party():
    condition = "If the Receiving Party fails to give notice"
    text = f"Orla and Pike agree. {condition}, it must pay."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "o", "Orla", "The Receiving Party"), party(text, "p", "Pike")),
        norms=(norm(text, "pay", "it must pay", bearer="it"),),
    )
    assert [e.target for e in build_graph(facts).out("pay", "bound")] == ["o"]


@pytest.mark.parametrize(
    ("lead", "bearer"),
    [
        ("The Supplier agrees that", "it"),
        ("If the Supplier fails to notify the Buyer,", "it"),
        ("If the Supplier refuses,", "the other party"),
    ],
)
def test_a_shared_name_blocks_looking_further_back_for_a_pronoun(lead, bearer):
    text = f"Orla and Pike agree. The Buyer shall pay. {lead} {bearer} shall deliver."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(
            party(text, "o", "Orla", "The Supplier"),
            party(text, "p", "Pike", "Supplier"),
            party(text, "b", "Buyer"),
        ),
        norms=(
            norm(text, "pay", "The Buyer shall pay", bearer="The Buyer"),
            norm(text, "deliver", f"{bearer} shall deliver", bearer=bearer),
        ),
    )
    graph = build_graph(facts)
    assert [e.target for e in graph.out("pay", "bound")] == ["b"]
    assert not graph.out("deliver", "bound")


@pytest.mark.parametrize("actor", ["The Buyer Data", "The Buyer's employees"])
def test_an_article_does_not_turn_a_partys_property_or_staff_into_the_party(actor):
    text = f"Orla agrees. {actor} must stay here."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "o", "Orla", "The Buyer"),),
        norms=(norm(text, "stay", f"{actor} must stay here", bearer=actor),),
    )
    assert not build_graph(facts).out("stay", "bound")
