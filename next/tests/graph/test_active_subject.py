# SPDX-License-Identifier: MIT
"""A complete active subject can survive a missing bearer tag."""

from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Facts, Query, build_graph, find

from .helpers import norm, party


def _order(lead, action="inspect the valves", *, kind="obligation", **kwargs):
    sentence = f"{lead} {action}."
    text = f"Mica Stone and Fox Cove agree. {sentence}"
    return Facts(
        doc="valves",
        text=text,
        parties=(
            party(text, "m", "Mica Stone", "Installer", "Installer name"),
            party(text, "f", "Fox Cove", "Owner"),
        ),
        norms=(norm(text, "duty", sentence, kind=kind, action=action, **kwargs),),
    )


@pytest.mark.parametrize(
    ("lead", "holder"),
    [
        ("Mica Stone will", "Mica Stone"),
        ("The Installer shall", "The Installer"),
        ("4.1 The Installer shall", "The Installer"),
        ("Owner approvals\n\n(2) The Installer must", "The Installer"),
        ("Owner approvals\r\n\r\nMica Stone will", "Mica Stone"),
        ("(Installer name) shall", "(Installer name)"),
        ("(insert Installer name) shall", "(insert Installer name)"),
    ],
)
def test_only_the_full_named_subject_is_cited(lead, holder):
    facts = _order(lead)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    (edge,) = graph.out("duty", "bound")
    assert (edge.target, edge.rule) == ("m", "active_subject")
    assert [graph.quote(s) for s in edge.evidence] == [holder]
    assert [m.duty for m in find(graph, Query(party="m")).matches] == ["duty"]
    assert not find(graph, Query(party="f"))


@pytest.mark.parametrize("comma", ["", ","])
def test_a_tagged_condition_can_name_a_different_party(comma):
    condition = "If the Owner requests an inspection"
    facts = _order(f"{condition}, the Installer must", conditions=[condition + comma])
    assert [e.target for e in build_graph(facts).out("duty", "bound")] == ["m"]


def test_direct_prohibition():
    facts = _order("The Installer may not", kind="prohibition")
    assert [e.target for e in build_graph(facts).out("duty", "bound")] == ["m"]


@pytest.mark.parametrize(
    ("lead", "action"),
    [
        ("The Installer shall", "be notified of every delivery"),
        ("The Installer shall", "promptly be notified"),
        ("The Installer must", "not be denied access"),
        ("A manager of the Installer must", "inspect the valves"),
        ("The Installer's clerk must", "inspect the valves"),
        ("The Installer and a witness must", "inspect the valves"),
        ("The Installer or the Owner must", "inspect the valves"),
        ("Someone asked whether the Installer must", "inspect the valves"),
        ("If permitted by the Owner, the Installer must", "inspect the valves"),
        ("It is the Installer that will", "inspect the valves"),
        ("(ask for Installer name) must", "inspect the valves"),
        ("(Former) Installer must", "inspect the valves"),
        ("3 Mica Stone must", "inspect the valves"),
    ],
)
def test_passive_recipients_and_partial_names_do_not_identify_an_actor(lead, action):
    assert not build_graph(_order(lead, action)).out("duty", "bound")


def test_two_parties_called_installer_do_not_resolve_to_one():
    facts = _order("The Installer shall")
    first, second = facts.parties
    shared = replace(second, aliases=("Installer",))
    assert not build_graph(replace(facts, parties=(first, shared))).out("duty", "bound")


def test_an_existing_subject_takes_priority():
    facts = _order("The Installer shall", bearer="The Installer")
    (edge,) = build_graph(facts).out("duty", "bound")
    assert (edge.target, edge.rule) == ("m", "named")
