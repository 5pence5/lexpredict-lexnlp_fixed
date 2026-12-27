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


def _vendor_notice(subject, *, owners=("o", "p", "d")):
    condition = f"If {subject} fail to notify Rowan"
    text = f"Orla, Pike, Dale and Rowan agree. {condition}, they must pay."
    label = at(text, "the Vendors")
    members = tuple(
        replace(
            party(text, key, name, "The Vendors" if key == "o" else "Vendors"),
            mentions=(label if key == "o" else (label[0] + 4, label[1]),) if key in owners else (),
        )
        for key, name in (("o", "Orla"), ("p", "Pike"), ("d", "Dale"))
    )
    reader = Parties(Facts(doc="sale", text=text, parties=(*members, party(text, "r", "Rowan"))))
    return reader, at(text, subject), at(text, "they"), at(text, condition)


@pytest.mark.parametrize("subject", ["the Vendors", "each of the Vendors", "all of the Vendors"])
def test_a_joint_mention_may_include_the_article_on_some_references(subject):
    reader, bearer, pronoun, condition = _vendor_notice(subject)
    assert reader.resolve(bearer).parties == ("o", "p", "d")
    assert reader.resolve(pronoun, [condition]).parties == ("o", "p", "d")
    assert reader.other_than([condition], singular=True).parties == ("r",)


@pytest.mark.parametrize("owners", [(), ("o",), ("o", "p")])
def test_part_of_a_shared_mention_does_not_identify_the_group_or_one_member(owners):
    reader, bearer, pronoun, condition = _vendor_notice("the Vendors", owners=owners)
    assert not reader.resolve(bearer).parties
    assert not reader.resolve(pronoun, [condition]).parties
    assert not reader.other_than([condition]).parties


@pytest.mark.parametrize(
    "subject",
    [
        "one of the Vendors",
        "any one of the Vendors",
        "two of the Vendors",
        "at least 2 of the Vendors",
        "a majority of the Vendors",
        "some of the Vendors",
        "one or more of the Vendors",
    ],
)
def test_an_unspecified_subset_cannot_bind_every_member_or_the_recipient(subject):
    reader, bearer, pronoun, condition = _vendor_notice(subject)
    assert not reader.resolve(bearer).parties
    assert not reader.resolve(pronoun, [condition]).parties
    assert not reader.other_than([condition]).parties


def _two_labels(*, include_quotes=False, before="", after="", subject="The Makers"):
    first = 'Each of Orla and Pike is called a "Vendor" and collectively the "Vendors"'
    second = 'each of the Vendors and Rowan is called a "Maker" and together the "Makers"'
    duty = f"{subject} must ship the goods."
    text = f"Orla, Pike, Rowan and Keel agree. {before}{first}, {second}{after}. {duty}"
    terms = []
    for statement, role in ((first, "Vendor"), (second, "Maker")):
        start, _ = at(text, statement)
        for label in (role, role + "s"):
            end = at(text, f'"{label}"', start)[1] - (0 if include_quotes else 1)
            terms.append(Term(id=label, term=label, start=start, end=end))
    return Facts(
        doc="roster",
        text=text,
        parties=tuple(
            party(text, key, name)
            for key, name in zip("oprk", ("Orla", "Pike", "Rowan", "Keel"), strict=True)
        ),
        terms=tuple(reversed(terms)),
        norms=(norm(text, "ship", duty, bearer=subject),),
    )


@pytest.mark.parametrize("include_quotes", [False, True])
@pytest.mark.parametrize("subject", ["The Makers", "Each of the Makers", "Each Maker"])
def test_paired_labels_supply_a_nested_roster_without_extra_aliases(include_quotes, subject):
    facts = _two_labels(include_quotes=include_quotes, subject=subject)
    graph = build_graph(facts)
    assert [e.target for e in graph.out("Vendors", "names")] == ["o", "p"]
    assert [e.target for e in graph.out("Makers", "names")] == ["o", "p", "r"]
    assert [e.target for e in graph.out("ship", "bound")] == ["o", "p", "r"]
    assert not graph.out("Maker", "names")
    assert not find(graph, Query(party="k"))


@pytest.mark.parametrize(
    "subject",
    ["the Maker", "a Vendor", "one of the Makers", "the remaining Makers", "Each Maker's agents"],
)
def test_an_individual_or_partial_reference_leaves_the_roster_unresolved(subject):
    assert not build_graph(_two_labels(subject=subject)).out("ship", "bound")


@pytest.mark.parametrize(
    "issue",
    ["missing", "duplicate", "different", "offset", "overlap", "other", "prefix", "suffix"],
)
def test_the_two_definitions_must_agree_on_members_labels_and_scope(issue):
    facts = _two_labels(
        before="For the purposes of clause 3, " if issue == "prefix" else "",
        after=" only in this paragraph" if issue == "suffix" else "",
    )
    many, one, *earlier = facts.terms
    if issue == "missing":
        facts = replace(facts, terms=(many, *earlier))
    elif issue == "duplicate":
        facts = replace(facts, terms=(*facts.terms, replace(one, id="copy")))
    elif issue == "different":
        facts = replace(facts, terms=(many, replace(one, term="Seller"), *earlier))
    elif issue == "offset":
        facts = replace(facts, terms=(many, replace(one, end=one.end - 1), *earlier))
    elif issue == "overlap":
        facts = replace(facts, text=facts.text.replace("Vendors and Rowan", "Vendors and Pike "))
    elif issue == "other":
        *members, other = facts.parties
        facts = replace(facts, parties=(*members, replace(other, aliases=("Maker",))))
    graph = build_graph(facts)
    assert not graph.out("Makers", "names")
    assert not graph.out("ship", "bound")
