# SPDX-License-Identifier: MIT
"""Keep the evidence for a group and the words that distinguish a counterparty."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import Facts, Query, build_graph, facts_from_result, find
from lexnext.graph.who import Parties

from .helpers import at, norm, party


def test_a_duty_for_a_joint_label_belongs_to_every_member() -> None:
    text = (
        'This Agreement is among Alder Labs LLC ("Alder"), Birch Works Inc. ("Birch" and '
        'together with Alder, the "Sellers") and Cedar Tools Corp. ("Buyer"). '
        "The Sellers shall deliver the goods. Buyer shall pay the fee."
    )
    result = extract(text, locale="en", kinds={"party", "mention.party", "obligation"})
    facts = facts_from_result(result)
    graph = build_graph(facts)
    first, second, buyer = facts.parties
    for member in (first, second):
        (delivery,) = find(graph, Query(party=member.id)).matches
        assert delivery.quote.text == "The Sellers shall deliver the goods"
        assert set(delivery.who) == {first.name, second.name}
    (payment,) = find(graph, Query(party=buyer.id)).matches
    assert payment.who == (buyer.name,)


def test_a_shared_stem_is_insufficient_evidence_for_a_joint_label() -> None:
    text = "Alder Labs LLC and Alder Labs Inc. agree. Alder Labs shall pay."
    name = at(text, "Alder Labs", text.index("agree"))
    parties = tuple(
        replace(party(text, key, full), mentions=(name,))
        for key, full in (("a", "Alder Labs LLC"), ("b", "Alder Labs Inc."))
    )
    reader = Parties(Facts(doc="terms", text=text, parties=parties))
    assert not reader.resolve(name).parties


def test_a_joint_antecedent_can_have_more_than_two_members() -> None:
    text = "Alder, Birch, Cedar and Dawn agree. If the Lenders object, they must respond."
    label = at(text, "Lenders")
    members = tuple(
        replace(party(text, key, name, "Lenders"), mentions=(label,))
        for key, name in (("a", "Alder"), ("b", "Birch"), ("c", "Cedar"))
    )
    facts = Facts(doc="loan", text=text, parties=(*members, party(text, "d", "Dawn")))
    reader = Parties(facts)
    condition = at(text, "If the Lenders object")
    assert reader.resolve(at(text, "they"), [condition]).parties == ("a", "b", "c")
    assert reader.other_than([condition]).parties == ("d",)
    assert reader.lookup("Lenders") is None


@pytest.mark.parametrize("known", ["Ava Reed", "Alder LLC"])
def test_the_only_known_party_cannot_be_its_own_counterparty(known: str) -> None:
    clause = "The other Party shall return the goods."
    text = f"Signed by {known}. {clause}"
    graph = build_graph(
        Facts(
            doc="supply",
            text=text,
            parties=(party(text, "buyer", known),),
            norms=(norm(text, "return", clause, bearer="The other Party"),),
        )
    )
    answer = find(graph, Query(party="buyer"))
    assert not answer.matches
    assert [m.duty for m in answer.unnamed] == ["return"]


@pytest.mark.parametrize(
    ("count", "actor", "expected"),
    [
        (2, "the other Party", ("b",)),
        (3, "the other Party", ()),
        (3, "the other Parties", ("b", "c")),
        (3, "the other", ()),
        (3, "the others", ("b", "c")),
    ],
)
def test_the_number_of_counterparties(count: int, actor: str, expected: tuple[str, ...]) -> None:
    text = f"Alder, Birch and Cedar agree. If Alder objects, {actor} must respond."
    parties = tuple(
        party(text, key, name) for key, name in (("a", "Alder"), ("b", "Birch"), ("c", "Cedar"))
    )
    reader = Parties(Facts(doc="loan", text=text, parties=parties[:count]))
    assert reader.resolve(at(text, actor), [at(text, "If Alder objects")]).parties == expected


def test_neutral_pronoun_after_one_person() -> None:
    text = "If Ava Reed receives the invoice, they must pay."
    reader = Parties(Facts(doc="sale", text=text, parties=(party(text, "person", "Ava Reed"),)))
    assert reader.resolve(at(text, "they"), [at(text, "If Ava Reed receives")]).parties == (
        "person",
    )


@pytest.mark.parametrize("label", ["Suppliers", "North Parties"])
def test_a_group_is_the_subject_of_the_condition_and_the_passive_verb(label: str) -> None:
    text = f"If the {label} object, they must respond. A report may be sent by the {label}."
    text = "Alder, Birch and Cedar agree. " + text
    spans = (at(text, label), at(text, label, text.index("sent")))
    members = tuple(
        replace(party(text, key, name, label), mentions=spans)
        for key, name in (("a", "Alder"), ("b", "Birch"))
    )
    facts = Facts(doc="sale", text=text, parties=(*members, party(text, "c", "Cedar")))
    reader = Parties(facts)
    condition = at(text, f"If the {label} object")
    assert reader.resolve(at(text, "they"), [condition]).parties == ("a", "b")
    assert reader.doer(at(text, f"be sent by the {label}")).parties == ("a", "b")


@pytest.mark.parametrize(
    ("definition", "wanted"),
    [('each a "Supplier"', ()), ('collectively, the "Supplier"', ("a", "b"))],
)
def test_shared_singular_role_requires_a_collective_definition(
    definition: str, wanted: tuple[str, ...]
) -> None:
    text = f"Alder and Birch ({definition}) agree. The Supplier shall deliver."
    label = at(text, "Supplier", text.index("agree"))
    members = tuple(
        replace(party(text, key, name, "Supplier"), mentions=(label,))
        for key, name in (("a", "Alder"), ("b", "Birch"))
    )
    reader = Parties(Facts(doc="sale", text=text, parties=members))
    assert reader.resolve(label).parties == wanted


def test_a_party_is_generic_even_if_one_party_uses_the_label_party() -> None:
    text = "Alder and Birch agree. If a Party objects, they must respond."
    parties = (party(text, "a", "Alder", "Party"), party(text, "b", "Birch"))
    reader = Parties(Facts(doc="loan", text=text, parties=parties))
    assert reader.resolve(at(text, "they"), [at(text, "If a Party objects")]).parties == ("a", "b")


@pytest.mark.parametrize("bearer", ["Neither Alder nor Birch", "Alder nor Birch"])
def test_a_reciprocal_restriction_applies_to_the_two_named_parties(bearer: str) -> None:
    text = "Alder, Birch and Cedar agree. Neither Alder nor Birch may bind the other."
    parties = tuple(
        party(text, key, name) for key, name in (("a", "Alder"), ("b", "Birch"), ("c", "Cedar"))
    )
    reader = Parties(Facts(doc="sale", text=text, parties=parties))
    pair = reader.resolve(at(text, bearer))
    assert reader.resolve(at(text, "the other"), [pair]).parties == ("a", "b")


def test_an_unrelated_choice_does_not_turn_joint_parties_into_alternatives() -> None:
    text = (
        "Alder, Birch and Cedar agree. Alder and Birch may either charge a fee or "
        "recover damages if the other party breaches this Agreement."
    )
    parties = tuple(
        party(text, key, name) for key, name in (("a", "Alder"), ("b", "Birch"), ("c", "Cedar"))
    )
    reader = Parties(Facts(doc="sale", text=text, parties=parties))
    holder = reader.subject(at(text, "Alder and Birch may either charge a fee or recover damages"))
    assert reader.other_than([holder], singular=True).parties == ("c",)


def test_an_impersonal_it_does_not_inherit_a_previous_actor() -> None:
    text = "Alder shall file. It will depend on the date whether an extension is available."
    reader = Parties(Facts(doc="loan", text=text, parties=(party(text, "a", "Alder"),)))
    assert not reader.resolve(at(text, "It"), [at(text, "Alder shall file")]).parties


def test_a_counterparty_requires_a_point_of_reference() -> None:
    text = "If either Party objects, the other Party shall respond."
    text = "Alder and Birch agree. " + text
    parties = (party(text, "a", "Alder"), party(text, "b", "Birch"))
    reader = Parties(Facts(doc="loan", text=text, parties=parties))
    label = at(text, "the other Party")
    assert not reader.resolve(label).parties
    assert reader.resolve(label, [at(text, "If either Party objects")]).parties == ("a", "b")


@pytest.mark.parametrize("label", ["the other Party", "the other Parties"])
def test_owed_to_edges_require_the_right_number_of_recipients(label: str) -> None:
    clause = f"Alder shall notify {label}."
    text = f"Alder, Birch and Cedar agree. {clause}"
    parties = tuple(
        party(text, key, name) for key, name in (("a", "Alder"), ("b", "Birch"), ("c", "Cedar"))
    )
    duty = norm(text, "notify", clause, bearer="Alder", counterparties=[label])
    graph = build_graph(Facts(doc="loan", text=text, parties=parties, norms=(duty,)))
    owed = {e.target for e in graph.out("notify", "owed_to")}
    assert owed == ({"b", "c"} if label == "the other Parties" else set())
