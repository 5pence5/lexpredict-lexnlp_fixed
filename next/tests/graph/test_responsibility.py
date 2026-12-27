# SPDX-License-Identifier: MIT
"""A possessive names the holder only in an explicit assignment of a duty."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import ContractGraph, Facts, Query, build_graph, facts_from_result, find

from .helpers import at, norm, party


def _inspection(words, actor, *, kind="obligation"):
    line = f"{words} inspect certificates."
    text = f"Orla Tools Ltd and Cliff Foods agree. {line}"
    return Facts(
        doc="inspection",
        text=text,
        parties=(
            party(text, "o", "Orla Tools Ltd", "Provider", "Operators"),
            party(text, "c", "Cliff Foods", "Client"),
        ),
        norms=(norm(text, "check", line, kind=kind, bearer=actor, action="inspect certificates"),),
    )


@pytest.mark.parametrize(
    ("words", "actor", "evidence"),
    [
        ("It is the Provider's responsibility to", "the Provider's", "the Provider"),
        ("It is the Provider\u2019s responsibility to", None, "the Provider"),
        ("It shall be the duty of the Provider to", "It", "the Provider"),
        ("(b) It shall be the sole duty of Orla Tools Ltd to", "b) It", "Orla Tools Ltd"),
        ("It will remain the obligation of Orla Tools Ltd to", None, "Orla Tools Ltd"),
        ("It remains the Operators' responsibility to", None, "the Operators"),
        ("The Provider\u2019s duty is to", "The Provider\u2019s", "The Provider"),
        ("Orla Tools Ltd's role is to", "Orla Tools Ltd's", "Orla Tools Ltd"),
    ],
)
def test_a_complete_holder_immediately_precedes_the_assigned_action(words, actor, evidence):
    facts = _inspection(words, actor)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    (edge,) = graph.out("check", "bound")
    assert (edge.target, edge.rule) == ("o", "responsibility")
    assert [graph.quote(span) for span in edge.evidence] == [evidence]
    assert [m.duty for m in find(graph, Query(party="o")).matches] == ["check"]
    assert not find(graph, Query(party="c"))


def test_the_extracted_norm_can_start_between_it_and_the_subject():
    facts = _inspection("It is the Provider's responsibility to", "the Provider's")
    (item,) = facts.norms
    short = replace(item, start=at(facts.text, "is the")[0])
    assert [e.target for e in build_graph(replace(facts, norms=(short,))).edges("bound")] == ["o"]


def test_a_shared_placeholder_can_identify_a_second_coordinated_action():
    opening = "(b) It shall be the duty of Orla Tools Ltd to review, and from time to time to"
    facts = _inspection(opening, "b) It")
    (item,) = facts.norms
    later = replace(item, start=item.action[0])
    graph = build_graph(replace(facts, norms=(later,)))
    (edge,) = graph.out("check", "bound")
    assert edge.target == "o"
    assert [graph.quote(s) for s in edge.evidence] == ["Orla Tools Ltd"]


def test_a_placeholder_is_not_the_previous_actor_and_its_evidence_stays_local():
    first = "The Client must supply forms."
    second = "It is the Provider's responsibility to inspect them."
    third = "It must keep copies."
    text = f"Orla Tools Ltd and Cliff Foods agree. {first} {second} {third}"
    facts = replace(
        _inspection("It is the duty of the Provider to", None),
        text=text,
        norms=(
            norm(text, "supply", first, bearer="The Client", action="supply forms"),
            norm(text, "inspect", second, bearer="It", action="inspect them"),
            norm(text, "copies", third, bearer="It", action="keep copies"),
        ),
    )
    graph = build_graph(facts)
    assert [e.target for e in graph.out("inspect", "bound")] == ["o"]
    (last,) = graph.out("copies", "bound")
    assert last.target == "o"
    assert [graph.quote(span) for span in last.evidence] == ["It"]


@pytest.mark.parametrize(
    ("words", "actor"),
    [
        ("It is the Provider's agent's responsibility to", "the Provider's"),
        ("It is the responsibility of the Provider's agent to", None),
        ("It is not the Provider's responsibility to", "the Provider's"),
        ("It might be the Provider's responsibility to", "the Provider's"),
        ("It is the Provider's right to", "the Provider's"),
        ("It is the Provider\u2019s policy to", None),
        ("It is a third party's duty to", None),
        ("The Provider\u2019s records are a way to", "The Provider\u2019s"),
        ("The Provider\u2019s agent\u2019s duty is to", "The Provider\u2019s"),
        ("It is the duty of either the Provider or the Client to", "It"),
        ("It is the duty of the Provider to arrange for a clerk to", "It"),
        ("It is the duty of the Provider to file. Staff agree to", None),
    ],
)
def test_ownership_of_another_person_or_thing_does_not_assign_the_duty(words, actor):
    assert not build_graph(_inspection(words, actor)).out("check", "bound")


def test_an_ambiguous_holder_stays_unbound():
    facts = _inspection("It is the Provider's duty to", None)
    first, second = facts.parties
    facts = replace(facts, parties=(first, replace(second, aliases=("Client", "Provider"))))
    assert not build_graph(facts).out("check", "bound")


def test_the_holder_of_a_responsibility_is_not_given_a_right_by_this_rule():
    facts = _inspection("It is the Provider\u2019s duty to", None, kind="right")
    assert not build_graph(facts).out("check", "bound")


def test_a_possessive_from_the_obligation_extractor_keeps_its_name():
    text = (
        "This agreement is between Orla Tools Ltd (the “Provider”) "
        "and Cliff Foods LLC (the “Client”). "
        "It is the Provider\u2019s responsibility to inspect the fire doors."
    )
    facts = facts_from_result(extract(text, locale="en"))
    graph = build_graph(facts)
    (duty,) = (n for n in facts.norms if n.action and text[slice(*n.action)].startswith("inspect"))
    assert [p.label for p in graph.targets(duty.id, "bound")] == ["Orla Tools Ltd"]


def test_it_does_not_carry_the_previous_actor_into_an_unidentified_persons_duty():
    first = "The Client must supply forms."
    second = "It is the Provider's clerk's responsibility to inspect them."
    text = f"Orla Tools Ltd and Cliff Foods agree. {first} {second}"
    facts = replace(
        _inspection("It is the duty of the Provider to", None),
        text=text,
        norms=(
            norm(text, "supply", first, bearer="The Client", action="supply forms"),
            norm(text, "inspect", second, bearer="It", action="inspect them"),
        ),
    )
    assert not build_graph(facts).out("inspect", "bound")
