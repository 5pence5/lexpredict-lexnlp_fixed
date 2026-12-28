# SPDX-License-Identifier: MIT
"""A person identified by their employer and role can hold a separate duty."""

from dataclasses import replace

import pytest

from lexnext.graph import Facts, build_graph
from lexnext.graph.who import Parties

from .helpers import at, norm, party


def _facts(subject="the EFX project manager", *titles):
    duty = f"{subject} must pay Orla."
    text = f"Ember Forest Exchange (EFX), Orla and Pike. {duty}"
    return Facts(
        doc="staff",
        text=text,
        parties=(
            party(text, "efx", "Ember Forest Exchange", "EFX"),
            party(text, "payee", "Orla"),
            party(text, "worker", "Pike", *titles),
        ),
        norms=(norm(text, "d", duty, bearer=subject, action="pay Orla"),),
    )


@pytest.mark.parametrize(
    "subject",
    [
        "the EFX project manager",
        "EFX consortium manager",
        "the EFX case officer",
        "EFX employee",
        "the Ember Forest Exchange account manager",
        "EFX Principal Investigator",
    ],
)
def test_a_title_is_neither_the_employer_nor_the_payee(subject):
    facts = _facts(subject)
    (duty,) = facts.norms
    people = Parties(facts)
    assert not people.named_in(*duty.bearer)
    assert not people.resolve(duty.bearer).parties
    assert not people.subject(duty.range).parties
    assert not build_graph(facts).out("d", "bound")


@pytest.mark.parametrize("alias", ["manager", "project manager", "EFX account manager"])
def test_a_partial_title_does_not_identify_an_employee(alias):
    facts = _facts("the EFX project manager", alias)
    assert not build_graph(facts).out("d", "bound")


def test_a_complete_supplied_title_selects_the_employee():
    facts = _facts("the EFX project manager", "EFX project manager")
    (edge,) = build_graph(facts).out("d", "bound")
    assert edge.target == "worker"
    assert Parties(facts).subject(facts.norms[0].range).parties == ("worker",)


def test_two_people_with_the_same_title_remain_unresolved():
    title = "EFX project manager"
    facts = _facts(title, title)
    employer, buyer, worker = facts.parties
    shared = replace(facts, parties=(employer, replace(buyer, aliases=(title,)), worker))
    assert not build_graph(shared).out("d", "bound")


def test_a_tagged_employer_inside_a_complete_title_does_not_override_it():
    title = "EFX project manager"
    facts = _facts(title, title)
    employer, *others = facts.parties
    short = at(facts.text, "EFX", facts.norms[0].start)
    tagged = replace(facts, parties=(replace(employer, mentions=(short,)), *others))
    names = Parties(tagged)
    assert names.named_in(*short) == [(*short, "efx")]
    assert names.resolve(facts.norms[0].bearer).parties == ("worker",)


def test_a_second_actor_in_a_list_can_still_be_identified():
    facts = _facts("Pike and the EFX project manager")
    assert [edge.target for edge in build_graph(facts).out("d", "bound")] == ["worker"]


@pytest.mark.parametrize("subject", ["EFX", "the Ember Forest Exchange"])
def test_the_organisation_itself_can_still_pay(subject):
    facts = _facts(subject)
    (edge,) = build_graph(facts).out("d", "bound")
    assert edge.target == "efx"
