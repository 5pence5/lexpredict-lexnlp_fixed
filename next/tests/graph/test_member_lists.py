# SPDX-License-Identifier: MIT
"""Bind a plural role to the complete list that defines it, including its last member."""

from dataclasses import replace

import pytest

from lexnext.graph import Facts, Query, Term, build_graph, find
from lexnext.graph.who import Parties

from .helpers import at, norm, party


def _agreement(
    listing="Orla, Pike and Rowan",
    declaration='collectively, the "Vendors"',
    *,
    label="Vendors",
    subject="The Vendors",
    members=("Orla", "Pike", "Rowan"),
    role=(),
    stop_at_label=False,
):
    group = f"{listing} ({declaration})"
    duty = f"{subject} must supply the goods."
    text = f"Signed by Keel and {group}. {duty}"
    begin, end = at(text, group)
    if stop_at_label:
        end = at(text, label, begin)[1]
    introduced = [party(text, f"p{i}", m, *role) for i, m in enumerate(members)]
    return Facts(
        doc="sale",
        text=text,
        parties=(party(text, "other", "Keel"), *reversed(introduced)),
        terms=(Term(id="sellers", term=label, start=begin, end=end),),
        norms=(norm(text, "supply", duty, bearer=subject),),
    )


@pytest.mark.parametrize(
    ("listing", "declaration"),
    [
        ("Orla, Pike and Rowan", 'collectively, the "Vendors"'),
        ("Orla; Pike;\n\nand Rowan", "together the “Vendors”"),
        ("the Orla, the Pike, and the Rowan", "jointly, \u2018the Vendors\u2019"),
    ],
)
@pytest.mark.parametrize("subject", ["Vendors", "The Vendors", "Each of the Vendors"])
@pytest.mark.parametrize("stop_at_label", [True, False])
def test_the_list_defines_its_members_in_document_order(
    listing, declaration, subject, stop_at_label
):
    facts = _agreement(listing, declaration, subject=subject, stop_at_label=stop_at_label)
    graph = build_graph(facts)
    for source, relation in (("sellers", "names"), ("supply", "bound")):
        assert [e.target for e in graph.out(source, relation)] == ["p0", "p1", "p2"]
    for member in ("p0", "p1", "p2"):
        assert [m.duty for m in find(graph, Query(party=member)).matches] == ["supply"]
    assert not find(graph, Query(party="other")).matches


def test_legal_descriptions_between_members_do_not_name_extra_parties():
    facts = _agreement(
        "Moss LP, a Utah limited partnership, Alder LLC, a Delaware limited liability company, "
        "and Haven, Inc., an Oregon corporation",
        members=("Moss LP", "Alder LLC", "Haven, Inc."),
    )
    assert [e.target for e in build_graph(facts).out("supply", "bound")] == ["p0", "p1", "p2"]


def test_a_declared_group_takes_priority_over_generic_party_language():
    label = "East Parties"
    facts = _agreement(
        declaration=f'collectively the "{label}"', label=label, subject=f"the {label}"
    )
    reader = Parties(facts)
    duty = facts.norms[0]
    assert reader.subject(duty.range).parties == ("p0", "p1", "p2")
    assert reader.resolve(duty.bearer).parties == ("p0", "p1", "p2")


@pytest.mark.parametrize(
    "subject", ["An East Party", "One of the East Parties", "The East Parties' agents"]
)
def test_a_subset_or_staff_member_cannot_bind_every_party(subject):
    facts = _agreement(
        declaration='collectively the "East Parties"', label="East Parties", subject=subject
    )
    assert not build_graph(facts).out("supply", "bound")


@pytest.mark.parametrize(
    "listing",
    [
        "Orla or Pike and Rowan",
        "Orla, Pike, Rowan",
        "Orla, Pike, Cove and Rowan",
        "Orla, Pike and Rowan and Cove",
        "Orla, Pike and Rowan acting on behalf of Cove",
        "Orla, Pike and Rowan\u2019s employees",
        "Orla, Pike and Rowan, with consent from the board",
        "Orla, Pike and Rowan and Orla",
        "Orla, Pike and Rowan, excluding Rowan",
        "Orla, junior agent for Pike, and Rowan",
    ],
)
def test_a_partial_or_ambiguous_membership_does_not_make_a_group(listing):
    facts = _agreement(listing)
    assert not build_graph(facts).out("sellers", "names")
    assert not build_graph(facts).out("supply", "bound")


@pytest.mark.parametrize(
    "declaration",
    [
        'individually "Vendors"',
        'collectively, the "Carriers"',
        'collectively, the "Vendors',
        'collectively, the “Vendors"',
        'collectively, the "Vendors" or "Shippers"',
    ],
)
def test_the_quoted_role_must_match_the_complete_term(declaration):
    facts = _agreement(declaration=declaration)
    assert not build_graph(facts).out("supply", "bound")


def test_another_declaration_of_the_same_term_prevents_group_binding():
    facts = _agreement()
    duplicate = replace(facts.terms[0], id="another")
    facts = replace(facts, terms=(*facts.terms, duplicate))
    assert not build_graph(facts).out("supply", "bound")


def test_a_party_with_that_role_blocks_the_candidate_group():
    facts = _agreement()
    outside = replace(facts.parties[0], aliases=("Vendors",))
    facts = replace(facts, parties=(outside, *facts.parties[1:]))
    assert [e.target for e in build_graph(facts).out("supply", "bound")] == ["other"]


@pytest.mark.parametrize(
    ("actor", "targets"),
    [
        ("The AIs", ["p0", "p1", "p2"]),
        ("Each of the AIs", ["p0", "p1", "p2"]),
        ("Each Approved Inspector", ["p0", "p1", "p2"]),
        ("An Approved Inspector", []),
        ("One of the AIs", []),
        ("The Approved Inspector", []),
        ("The AIs' staff", []),
    ],
)
def test_each_and_an_explicit_plural_alias_apply_to_exactly_the_listed_members(actor, targets):
    facts = _agreement(
        declaration='each an "Approved Inspector" and together the "AIs"',
        label="AIs",
        subject=actor,
        role=("Approved Inspector",),
    )
    assert [e.target for e in build_graph(facts).out("supply", "bound")] == targets


def test_an_additional_party_with_the_role_conflicts_with_the_declaration():
    facts = _agreement(declaration='each a "Vendor" and together the "Vendors"', role=("Vendor",))
    outside = replace(facts.parties[0], aliases=("Vendor",))
    facts = replace(facts, parties=(outside, *facts.parties[1:]))
    assert not build_graph(facts).out("supply", "bound")


@pytest.mark.parametrize("actor", ["Vendors", "the Vendors", "each of the Vendors"])
def test_the_same_group_can_be_an_explicit_doer_in_a_passive_clause(actor):
    facts = _agreement()
    clause = f"The packages must be delivered by {actor}."
    text = f"{facts.text} {clause}"
    facts = replace(facts, text=text, norms=(norm(text, "deliver", clause),))
    assert [e.target for e in build_graph(facts).out("deliver", "bound")] == ["p0", "p1", "p2"]


@pytest.mark.parametrize(
    "phrase",
    [
        "One of the East Parties",
        "The East Parties' agents",
        "The East Parties Committee",
    ],
)
def test_a_partial_group_reference_cannot_stand_in_for_the_whole_group(phrase):
    facts = _agreement(
        declaration='collectively the "East Parties"', label="East Parties", subject=phrase
    )
    assert not Parties(facts).subject(facts.norms[0].range).parties


def test_a_list_can_repeat_names_introduced_earlier_in_the_document():
    declaration = "Orla, Pike and Rowan (collectively the “Vendors”)"
    duty = "The Vendors shall deliver the goods."
    text = f"Orla, Pike, Rowan and Keel agree. {declaration}. {duty}"
    start, end = at(text, declaration)
    named = tuple(
        replace(party(text, name, name), mentions=(at(text, name), at(text, name, start)))
        for name in ("Orla", "Pike", "Rowan")
    )
    facts = Facts(
        doc="sale",
        text=text,
        parties=(*named, party(text, "k", "Keel")),
        terms=(Term(id="t", term="Vendors", start=start, end=end),),
        norms=(norm(text, "deliver", duty, bearer="The Vendors"),),
    )
    graph = build_graph(facts)
    assert [e.target for e in graph.out("deliver", "bound")] == ["Orla", "Pike", "Rowan"]
    partial = (replace(named[0], mentions=()), *facts.parties[1:])
    assert not build_graph(replace(facts, parties=partial)).out("deliver", "bound")


@pytest.mark.parametrize(
    ("listing", "label"),
    [
        ("Orla, Pike and Rowan", 'collectively the “East Parties"'),
        ("Orla, Pike, Cove and Rowan", "collectively the “East Parties”"),
    ],
)
def test_an_incomplete_declaration_is_not_a_reference_to_all_parties(listing, label):
    facts = _agreement(listing, label, label="East Parties", subject="The East Parties")
    assert not build_graph(facts).out("supply", "bound")
    assert not Parties(facts).subject(facts.norms[0].range).parties
