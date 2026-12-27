# SPDX-License-Identifier: MIT
"""A contract can define the Parties without including every organisation it mentions."""

from dataclasses import replace

import pytest

from lexnext.graph import Facts, Query, Term, build_graph, find
from lexnext.graph.who import Parties

from .helpers import at, norm, party

PAIR = 'Moss and Willow are each referred to as a "Party" and collectively as the "Parties"'


def _agreement(declaration=PAIR, *, lead="", subject="Each Party", partial=False):
    own = f"{subject} must insure the goods."
    monitor = "Cove may request the assessment."
    intro = "Amber Bank (Moss), Hazel Ltd (Willow) and Cove are named."
    text = f"{intro} {lead}{declaration}. {own} {monitor}"
    start, end = at(text, declaration, len(intro))
    if partial:
        end = at(text, "Parties", start)[1]
    return Facts(
        text=text,
        doc="finance",
        parties=(
            party(text, "c", "Cove"),
            party(text, "a", "Amber Bank", "Moss"),
            party(text, "h", "Hazel Ltd", "Willow"),
        ),
        terms=(Term(id="parties", term="Parties", start=start, end=end),),
        norms=(
            norm(text, "insurance", own, bearer=subject),
            norm(text, "request", monitor, kind="permission", bearer="Cove"),
        ),
    )


@pytest.mark.parametrize(
    "statement",
    [
        PAIR,
        'Moss and Willow are individually referred to herein each as a "Party" '
        'and collectively as the "Parties."',
        'Each of Moss and Willow, a "Party" to this Agreement, and collectively, the "Parties"',
        "Moss and Willow are hereafter collectively referred to as “the Parties.”",
        'Amber Bank ("Moss") and Hazel Ltd ("Willow") (together, the “Parties”)',
    ],
)
@pytest.mark.parametrize("partial", [True, False])
@pytest.mark.parametrize("subject", ["Each Party", "The Parties", "Either Party", "Neither Party"])
def test_the_definition_limits_the_generic_duty_but_preserves_an_observers_own_right(
    statement, partial, subject
):
    facts = _agreement(statement, partial=partial, subject=subject)
    graph = build_graph(facts)
    for source, relation in (("parties", "names"), ("insurance", "bound")):
        assert [e.target for e in graph.out(source, relation)] == ["a", "h"]
    assert [m.duty for m in find(graph, Query(party="c")).matches] == ["request"]
    assert all(e.attrs.get("any_party") for e in graph.out("insurance", "bound"))


@pytest.mark.parametrize(
    "statement",
    [
        PAIR.replace("Moss", "Flint"),
        PAIR.replace("Moss", "Willow"),
        PAIR.replace(" and Willow", " or Willow"),
        PAIR.replace(" and Willow", " and Willow or Cove"),
        PAIR.replace("Party", "Vendor"),
        PAIR.replace("Parties", "Issuers"),
        PAIR.replace('"Party"', '"Party”'),
        PAIR.replace("each", "not"),
        PAIR.replace("collectively", "occasionally"),
        PAIR[:-1],
        PAIR + " only for paragraph 5",
        'Amber Bank ("Willow") and Hazel Ltd ("Moss") (together the "Parties")',
    ],
)
def test_an_unsupported_declaration_cannot_change_the_existing_scope(statement):
    facts = _agreement(statement)
    assert not build_graph(facts).out("parties", "names")
    assert Parties(facts).resolve(facts.norms[0].bearer).parties == ("c", "a", "h")


def test_a_definition_for_one_clause_cannot_restrict_the_whole_agreement():
    facts = _agreement(lead="For the purpose of section 3 only, ")
    assert not build_graph(facts).out("parties", "names")


@pytest.mark.parametrize("word", ["Party", "Parties"])
def test_a_competing_definition_leaves_membership_unsettled(word):
    facts = _agreement()
    start, end = at(facts.text, "Amber Bank")
    other = Term(id="role", term=word, start=start, end=end)
    facts = replace(facts, terms=(*facts.terms, other))
    assert not build_graph(facts).out("parties", "names")


def test_a_shared_alias_cannot_stand_for_one_side():
    facts = _agreement()
    outsider = replace(facts.parties[0], aliases=("Moss",))
    facts = replace(facts, parties=(outsider, *facts.parties[1:]))
    assert not build_graph(facts).out("parties", "names")


def test_the_other_party_has_to_be_one_of_the_two_sides():
    facts = _agreement()
    clause = "If Moss delays shipment, the other Party may cancel."
    text = f"{facts.text} {clause}"
    item = norm(
        text,
        "cancel",
        clause,
        kind="permission",
        bearer="the other Party",
        conditions=("If Moss delays shipment",),
    )
    current = replace(facts, text=text, norms=(*facts.norms, item))
    graph = build_graph(current)
    assert [e.target for e in graph.out("cancel", "bound")] == ["h"]
    reader = Parties(current)
    assert not reader.other_than([at(text, "Cove")]).parties
    assert reader.subject(at(text, "Each Party must insure")).parties == ("a", "h")


def test_a_defined_group_can_be_the_second_side_of_the_agreement():
    group = 'Moss and Willow (together, the "Vendors")'
    both = 'each of the Buyer and the Vendors, a "Party" and collectively the "Parties"'
    duty = "Both Parties must file reports."
    text = f"Cove is the Buyer. {group} ({both}). An audit by Aspen follows. {duty}"
    a, b = at(text, group)
    c, d = at(text, both)
    facts = Facts(
        doc="sale",
        text=text,
        parties=(
            party(text, "c", "Cove", "Buyer"),
            party(text, "m", "Moss"),
            party(text, "w", "Willow"),
            party(text, "a", "Aspen"),
        ),
        terms=(
            Term(id="vendors", term="Vendors", start=a, end=b),
            Term(id="parties", term="Parties", start=c, end=d),
        ),
        norms=(norm(text, "file", duty, bearer="Both Parties"),),
    )
    graph = build_graph(facts)
    assert [e.target for e in graph.out("parties", "names")] == ["c", "m", "w"]
    assert [e.target for e in graph.out("file", "bound")] == ["c", "m", "w"]
    assert not find(graph, Query(party="a")).matches


@pytest.mark.parametrize(
    "declaration",
    [
        'Moss and Willow (each a "Party" and together the "Parties")',
        'Moss and Willow, each a "Party", and collectively, the "Parties"',
        "Moss and Willow (individually a “Party”, and together the “Parties”)",
    ],
)
def test_the_named_sides_can_be_followed_by_a_short_parenthetical_definition(declaration):
    graph = build_graph(_agreement(declaration))
    assert [e.target for e in graph.out("insurance", "bound")] == ["a", "h"]


def test_names_with_and_are_not_broken_apart():
    facts = _agreement('Amber and Moss and Willow are collectively known as the "Parties"')
    outsider, bank, company = facts.parties
    bank = replace(bank, aliases=("Amber and Moss",))
    graph = build_graph(replace(facts, parties=(outsider, bank, company)))
    assert [e.target for e in graph.out("insurance", "bound")] == ["a", "h"]


@pytest.mark.parametrize(
    "actor",
    ["A third party", "Those third parties", "The outside party", "Any external party"],
)
def test_an_unidentified_outsider_does_not_mean_the_sides_to_the_contract(actor):
    facts = _agreement(subject=actor)
    assert not build_graph(facts).out("insurance", "bound")
    condition = f"If {actor.lower()} hires Moss"
    text = f"{facts.text} {condition}, they shall insure the goods."
    reader = Parties(replace(facts, text=text))
    assert not reader.subject(at(text, condition)).parties
    assert not reader.resolve(at(text, "they"), [at(text, condition), at(text, "Cove")]).parties


def test_a_specifically_named_outsider_keeps_its_own_duty():
    facts = _agreement(subject="The Third Party")
    outsider = replace(facts.parties[0], aliases=("Third Party",))
    facts = replace(facts, parties=(outsider, *facts.parties[1:]))
    graph = build_graph(facts)
    assert [e.target for e in graph.out("insurance", "bound")] == ["c"]


def test_a_reference_to_a_third_party_after_the_bearer_keeps_the_subject():
    facts = _agreement()
    phrase = "If each Party calls a third party"
    text = f"{facts.text} {phrase}, insurance applies."
    reader = Parties(replace(facts, text=text))
    assert reader.subject(at(text, phrase)).parties == ("a", "h")


def _opposite_side(first, *, observer=False, second="the other Party", together=False):
    vendors = 'Moss and Willow (together, the "Vendors")'
    if together:
        pair = 'the Buyer and the Vendors are collectively referred to as the "Parties"'
    else:
        pair = 'each of the Buyer and the Vendors, a "Party" and collectively the "Parties"'
    duty = f"If {first} defaults, {second} may cancel."
    text = f"Cove is the Buyer. {vendors} ({pair}). Aspen audits the sale. {duty}"
    parties = (
        party(text, "c", "Cove", "Buyer"),
        party(text, "m", "Moss"),
        party(text, "w", "Willow"),
    )
    if observer:
        parties += (party(text, "a", "Aspen"),)
    v1, v2 = at(text, vendors)
    p1, p2 = at(text, pair)
    return Facts(
        doc="sale",
        text=text,
        parties=parties,
        terms=(
            Term(id="vendors", term="Vendors", start=v1, end=v2),
            Term(id="parties", term="Parties", start=p1, end=p2),
        ),
        norms=(
            norm(
                text,
                "cancel",
                duty,
                kind="permission",
                bearer=second,
                conditions=(f"If {first} defaults",),
            ),
        ),
    )


@pytest.mark.parametrize("observer", [True, False])
@pytest.mark.parametrize(
    ("actor", "other"),
    [
        ("the Buyer", ["m", "w"]),
        ("Cove", ["m", "w"]),
        ("the Vendors", ["c"]),
        ("Moss and Willow", ["c"]),
        ("Moss", []),
        ("Aspen", []),
    ],
)
def test_a_complete_declared_side_identifies_the_other_side(actor, other, observer):
    facts = _opposite_side(actor, observer=observer)
    assert [e.target for e in build_graph(facts).out("cancel", "bound")] == other


def test_one_vendor_cannot_establish_which_other_parties_are_meant():
    facts = _opposite_side("Moss", second="the other Parties")
    assert not build_graph(facts).out("cancel", "bound")


def test_a_generic_plural_declaration_does_not_prove_the_vendors_are_one_side():
    facts = _opposite_side("the Buyer", together=True)
    assert not build_graph(facts).out("cancel", "bound")


@pytest.mark.parametrize(
    "description",
    [
        "an adviser for the Buyer",
        "the Buyer and its advisers",
        "Cove or an agent",
        "the Vendors and an agent",
        "Moss or Willow",
        "either Moss or Willow",
        "the Buyer acting for Aspen",
        "the Buyer as trustee",
    ],
)
def test_mentions_in_a_mixed_or_indirect_actor_do_not_establish_the_other_side(description):
    facts = _opposite_side(description, observer=True)
    assert not build_graph(facts).out("cancel", "bound")
