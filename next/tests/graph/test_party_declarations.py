# SPDX-License-Identifier: MIT
"""Only an explicit introduction can supply a missing party or a missing name."""

from dataclasses import dataclass

import pytest

from lexnext.graph import ask, build_graph

from .test_read_result import Builder, Named, Record


@dataclass(frozen=True)
class RoleOnly:
    role: str
    name: None = None


INTRO = 'Orla Tools Ltd ("Maker" or the "Supplier")'


def _maker():
    b = Builder(
        f"{INTRO} and Pike Foods plc agree. Maker shall repair tools. "
        "The Supplier must inspect parts. It shall replace them. Pike shall pay."
    )
    for label in ("Maker", "Supplier"):
        b.add("term.definition", label, Named(label), meaning=INTRO)
    b.add("party", "Pike Foods plc", Record("Pike Foods plc", ("Pike",)))
    b.add("obligation", "Maker shall repair tools", actor="Maker", action="repair tools")
    b.add(
        "obligation",
        "The Supplier must inspect parts",
        actor="The Supplier",
        action="inspect parts",
    )
    b.add("obligation", "Pike shall pay", actor="Pike", action="pay")
    return b


def test_a_role_in_its_own_declaration_keeps_its_id_and_mentions():
    b = _maker()
    maker = b.add("party", "Supplier", RoleOnly("Supplier"))
    b.link("mention.refers_to", b.add("mention.reference", "It"), maker)
    b.add("obligation", "It shall replace them", actor="It", action="replace them")
    facts = b.facts()
    party, pike = facts.parties
    assert (party.id, party.range, party.name) == (maker, b.at("Orla Tools Ltd"), "Orla Tools Ltd")
    assert party.aliases == ("Supplier", "Maker")
    assert party.mentions == (b.at("Supplier"), b.at("It"))
    assert pike.name == "Pike Foods plc"
    graph = build_graph(facts)
    assert [e.target for e in graph.edges("names")] == [maker, maker]
    duties = {n.id for n in facts.norms if not b.text[n.start : n.end].startswith("Pike")}
    assert len(duties) == 3
    for name in ("Maker", "the Supplier", "Orla Tools Ltd"):
        assert {m.duty for m in ask(graph, f"What must {name} do?").matches} == duties


def test_the_same_legal_name_at_the_same_place_can_gain_a_second_role():
    b = _maker()
    maker = b.add("party", "Orla Tools Ltd", Record("Orla Tools Ltd", ("Supplier",)))
    party, _ = b.facts().parties
    assert party.id == maker
    assert party.aliases == ("Supplier", "Maker")
    assert party.rule == "test"


@pytest.mark.parametrize(
    ("declaration", "name"),
    [
        ('Orla Tools, Inc. (the "Supplier")', "Orla Tools, Inc."),
        ("Orla Tools plc,\n(\u2018the Supplier\u2019)", "Orla Tools plc"),
        (INTRO, "Orla Tools Ltd"),
        ('Keel Safety and Audit Supplier ("Supplier")', "Keel Safety and Audit Supplier"),
    ],
)
def test_a_party_inferred_from_a_used_label_keeps_its_place_among_the_parties(declaration, name):
    actor = "Either of the first two parties"
    b = Builder(
        f"Pike Foods, {declaration} and Keel Ltd agree. "
        f"The Supplier shall repair tools. {actor} may give notice."
    )
    pike = b.add("party", "Pike Foods", Record("Pike Foods"))
    b.add("party", "Keel Ltd", Record("Keel Ltd"))
    if "Maker" in declaration:
        b.add("term.definition", "Maker", Named("Maker"), meaning=declaration)
    b.add("term.definition", "Supplier", Named("Supplier"), meaning=declaration)
    b.add("obligation", "The Supplier shall repair tools", actor="The Supplier", action="repair")
    duty = b.add("permission", f"{actor} may give notice", actor=actor, action="give notice")
    facts = b.facts()
    _, supplier, _ = facts.parties
    assert supplier.name == name
    assert [e.target for e in build_graph(facts).out(duty, "bound")] == [pike, supplier.id]


@pytest.mark.parametrize(
    "declaration",
    [
        'Orla Tools Ltd ("Operator',
        'Orla Tools Ltd ("Operator") is cited.',
        'Orla Tools Ltd ("Operator"',
        'Orla Tools Ltd ("Operator\u201d)',
        'Orla Tools Ltd ("Operator and Customer")',
        'Orla Tools Ltd ("Operator" or the "Unrecorded")',
        'Orla Tools Ltd and Pike Foods ("Operator")',
        'Orla Tools Ltd. Pike Foods ("Operator")',
        'Orla Tools Ltd refers to Keel Ltd ("Operator")',
        'The Supplier ("Operator")',
        'This Agreement ("Operator")',
        'X Y ("Operator")',
    ],
)
def test_a_partial_conflicting_or_generic_introduction_does_not_make_a_party(declaration):
    b = Builder(f"{declaration}. The Operator must check them.")
    b.add("term.definition", "Operator", Named("Operator"), meaning=declaration)
    b.add("obligation", "The Operator must check them", actor="The Operator", action="check")
    assert not b.facts().parties


@pytest.mark.parametrize("label", ["Party", "Ltd", "AB", "Agreement", "Seller or Buyer"])
def test_a_generic_or_ambiguous_label_cannot_introduce_a_party(label):
    declaration = f'Pike Foods ("{label}")'
    b = Builder(f"{declaration}. {label} shall pay.")
    b.add("term.definition", label, Named(label), meaning=declaration)
    b.add("obligation", f"{label} shall pay", actor=label, action="pay")
    assert not b.facts().parties


def test_a_definition_only_mentioned_as_a_recipient_does_not_make_a_party():
    b = Builder(f"{INTRO}. Pike shall pay the Supplier.")
    for label in ("Maker", "Supplier"):
        b.add("term.definition", label, Named(label), meaning=INTRO)
    b.add("obligation", "Pike shall pay the Supplier", actor="Pike", action="pay")
    assert not b.facts().parties


def test_a_role_in_another_sentence_cannot_take_another_company_name():
    declaration = 'Orla Tools Ltd ("the Operator")'
    b = Builder(f"Operator is unspecified. {declaration}. The Operator shall pay.")
    b.add("party", "Operator", RoleOnly("Operator"))
    b.add("term.definition", "the Operator", Named("Operator"), meaning=declaration)
    b.add("obligation", "The Operator shall pay", actor="The Operator", action="pay")
    (party,) = b.facts().parties
    assert party.name == "Operator"


def test_a_role_owned_by_another_party_prevents_adding_either_name():
    b = _maker()
    b.add("party", "Supplier", RoleOnly("Supplier"))
    b.add("party", "Pike", Record("Pike", ("Maker",)))
    assert all(p.name != "Orla Tools Ltd" for p in b.facts().parties)


@pytest.mark.parametrize("placeholder", [True, False])
def test_a_partial_party_at_the_same_place_does_not_gain_a_duplicate(placeholder):
    b = _maker()
    b.add("party", "Orla Tools", Record("Orla Tools"))
    if placeholder:
        b.add("party", "Supplier", RoleOnly("Supplier"))
    assert all(p.name != "Orla Tools Ltd" for p in b.facts().parties)


def test_two_declarations_with_the_same_legal_name_do_not_create_two_parties():
    first, second = 'Orla Tools Ltd ("Maker")', 'ORLA TOOLS LTD ("Operator")'
    b = Builder(f"{first}. {second}. Maker must ship. Operator must pay.")
    b.add("term.definition", "Maker", Named("Maker"), meaning=first)
    b.add("term.definition", "Operator", Named("Operator"), meaning=second)
    b.add("obligation", "Maker must ship", actor="Maker", action="ship")
    b.add("obligation", "Operator must pay", actor="Operator", action="pay")
    assert not b.facts().parties


def test_a_second_definition_of_the_same_term_blocks_an_inference():
    b = _maker()
    b.add("term.definition", "The Supplier", Named("Supplier"))
    assert [p.name for p in b.facts().parties] == ["Pike Foods plc"]
