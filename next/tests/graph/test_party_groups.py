# SPDX-License-Identifier: MIT
from dataclasses import replace

import pytest

from lexnext.graph import Facts, Query, Term, ask, build_graph, find
from lexnext.graph.who import Parties

from .helpers import at, norm, party

PAIR = 'Each of Orla and Pike is called a "Vendor" and collectively the "Vendors"'


def _facts(declaration=PAIR, *, subject="The Vendors"):
    duty = f"{subject} must ship the goods."
    text = f"Orla, Pike and Rowan agree. {declaration}. {duty}"
    start, end = at(text, declaration)
    return Facts(
        doc="sale",
        text=text,
        parties=(
            party(text, "o", "Orla", "Vendor"),
            party(text, "p", "Pike", "Vendor"),
            party(text, "r", "Rowan", "Buyer"),
        ),
        terms=(Term(id="t", term="Vendors", start=start, end=end),),
        norms=(norm(text, "ship", duty, bearer=subject),),
    )


@pytest.mark.parametrize("subject", ["The Vendors", "Vendors", "Each of the Vendors"])
@pytest.mark.parametrize(
    "declaration",
    [PAIR, "Orla and Pike are each referred to as a “Vendor” and together as the “Vendors”"],
)
def test_a_declared_group_binds_its_members_and_no_one_else(subject, declaration):
    graph = build_graph(_facts(declaration, subject=subject))
    assert [e.target for e in graph.out("ship", "bound")] == ["o", "p"]
    assert [e.target for e in graph.out("t", "names")] == ["o", "p"]
    assert not find(graph, Query(party="r"))
    assert ask(graph, "What must the Vendor do?").query.ambiguous_party == "Vendor"
    assert [m.duty for m in ask(graph, "What must Pike do?").matches] == ["ship"]


@pytest.mark.parametrize(
    "subject",
    ["The Vendor", "One of the Vendors", "The Vendors' staff", "The Vendors Committee"],
)
def test_a_shared_role_or_a_reference_to_its_staff_does_not_bind_the_group(subject):
    assert not build_graph(_facts(subject=subject)).out("ship", "bound")


@pytest.mark.parametrize(
    "declaration",
    [
        PAIR.replace("Orla", "Rowan"),
        PAIR.replace("Orla", "Coast Ltd"),
        PAIR.replace("Orla", "Pike"),
        PAIR.replace("Vendor", "Provider"),
        PAIR.replace('"Vendor"', '"Courier"'),
        PAIR.replace("collectively", "individually"),
        PAIR[:-1],
    ],
)
def test_pluralisation_alone_or_a_conflicting_declaration_is_insufficient(declaration):
    graph = build_graph(_facts(declaration))
    assert not graph.out("ship", "bound")
    assert not graph.out("t", "names")


def test_a_plural_name_given_to_a_different_party_wins_over_a_possible_group():
    facts = _facts()
    orla, pike, rowan = facts.parties
    graph = build_graph(replace(facts, parties=(orla, pike, replace(rowan, aliases=("Vendors",)))))
    assert [e.target for e in graph.out("ship", "bound")] == ["r"]


@pytest.mark.parametrize(
    "subject",
    [
        "Employees of the first two parties",
        "The first two parties' carriers",
        "The first two parties and an intermediary",
        "The first four parties",
    ],
)
def test_an_incomplete_or_indirect_reference_cannot_bind_the_first_parties(subject):
    assert not build_graph(_facts(subject=subject)).out("ship", "bound")


def test_the_order_of_the_introductions_outweighs_the_order_of_the_records():
    facts = _facts(subject="Both of the first two parties")
    first, second, third = facts.parties
    graph = build_graph(replace(facts, parties=(third, second, first)))
    assert [e.target for e in graph.out("ship", "bound")] == ["o", "p"]
    # A tie at the cut means there is no unique second party.
    tied = replace(third, start=second.start)
    graph = build_graph(replace(facts, parties=(first, second, tied)))
    assert not graph.out("ship", "bound")


def test_a_group_can_be_one_of_the_members_of_a_later_declaration():
    group = 'each of the Vendors and Rowan is called a "Partner" and collectively the "Partners"'
    combined = f"{PAIR}, {group}"
    condition = "If the Partners fail to deliver"
    duty = "they must pay a fee."
    text = f"Orla, Pike, Rowan and Keel agree. {combined}. {condition}, {duty}"
    start, end = at(text, combined)
    facts = Facts(
        doc="sale",
        text=text,
        parties=(
            party(text, "o", "Orla", "Vendor", "Partner"),
            party(text, "p", "Pike", "Vendor", "Partner"),
            party(text, "r", "Rowan", "Partner"),
            party(text, "k", "Keel"),
        ),
        terms=(
            Term(id="t1", term="Vendors", start=start, end=start + len(PAIR)),
            Term(id="t2", term="Partners", start=start, end=end),
        ),
        norms=(norm(text, "fee", f"{condition}, {duty}", bearer="they", conditions=(condition,)),),
    )
    assert Parties(facts).subject(at(text, condition)).parties == ("o", "p", "r")
    assert [e.target for e in build_graph(facts).out("fee", "bound")] == ["o", "p", "r"]
