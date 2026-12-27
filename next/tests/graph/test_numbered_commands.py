# SPDX-License-Identifier: MIT
"""Only a complete list of instructions shares the subject of its opening."""

from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Facts, Query, build_graph, find

from .helpers import at, clause, norm, party

_FIRST = "inspect the pumps"
_SECOND = "supply the parts"
_TOGETHER = "The Installer will review the plans and will:"


def _pumps(
    lead="The Installer shall:",
    first=_FIRST,
    second=_SECOND,
    *,
    number="8.2",
    gap="",
):
    lines = f"8 {lead}\n\n8.1 {first}; and\n\n{gap}{number} {second}."
    text = f"Acorn Works and Maple Hall agree.\n\n{lines}"
    parent = clause(text, "8", lines)
    return Facts(
        doc="pumps",
        text=text,
        parties=(
            party(text, "a", "Acorn Works", "Installer"),
            party(text, "m", "Maple Hall", "Owner"),
        ),
        clauses=(
            parent,
            clause(text, number, f"{number} {second}.", parent.id),
            clause(text, "8.1", f"8.1 {first}; and", parent.id),
        ),
        norms=(
            norm(text, "inspect", first, action=first),
            norm(text, "supply", second, action=second),
        ),
    )


@pytest.mark.parametrize(
    ("lead", "subject", "modal"),
    [
        ("The Installer shall:", "The Installer", "shall"),
        ("Acorn Works must at its own expense:", "Acorn Works", "must"),
        (_TOGETHER, "The Installer", "will"),
        (
            "Acorn Works will maintain the pumps and in particular shall "
            "(and must ensure that its employees will) at their own expense:",
            "Acorn Works",
            "shall",
        ),
    ],
)
def test_an_explicit_list_of_instructions_cites_the_subject_and_governing_modal(
    lead, subject, modal
):
    facts = _pumps(lead)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    for key in ("inspect", "supply"):
        (edge,) = graph.out(key, "bound")
        assert (edge.target, edge.rule) == ("a", "numbered_list")
        assert [graph.quote(s) for s in edge.evidence] == [subject, modal]
        assert edge.evidence[1].start == facts.text.rindex(modal, 0, facts.text.index("8.1"))
    assert {m.duty for m in find(graph, Query(party="a")).matches} == {"inspect", "supply"}
    assert not find(graph, Query(party="m"))


def test_a_passive_modifier_names_the_requester_and_not_the_person_who_must_deliver():
    request = "supply parts as may be requested by the Owner"
    follow = "return the spare keys"
    facts = _pumps(_TOGETHER, second=f"{request} and {follow}")
    text = facts.text
    first = replace(facts.norms[0], bearer=at(text, "plans and"))
    supply = norm(text, "supply", request, bearer=None, action=request)
    keys = norm(text, "keys", follow, action=follow)
    graph = build_graph(replace(facts, norms=(first, keys, supply)))
    assert {(e.source, e.target) for e in graph.edges("bound")} == {
        ("inspect", "a"),
        ("supply", "a"),
        ("keys", "a"),
    }


@pytest.mark.parametrize(
    "lead",
    [
        "The Installer:",
        "The Installer shall not:",
        "The Installer might:",
        "The Installer shall ensure that the Owner will:",
        "The Installer shall ensure the Owner signs and will:",
        "The Installer shall call if the Owner agrees and will:",
        "The Installer shall inspect and the Owner will:",
        "The Installer shall advise. The Owner will:",
        "The Installer's staff shall:",
        "The Installer or a subcontractor shall:",
        "Someone said the Installer shall:",
        "The Installer shall",
        "The Installer " + " " * 100 + "will " + " " * 320 + "deliver:",
    ],
)
def test_the_opening_must_name_one_actor_and_govern_the_whole_list(lead):
    assert not list(build_graph(_pumps(lead)).edges("bound"))


@pytest.mark.parametrize(
    "options",
    [
        {"number": "8.3"},
        {"gap": "Temporary arrangements:\n"},
        {"first": "be inspected regularly"},
        {"first": "if permitted, inspect the pumps"},
        {"first": "the following documents"},
        {"first": "workers   must attend"},
        {"first": "a request for spare parts"},
    ],
)
def test_a_break_in_the_sequence_or_a_different_kind_of_item_blocks_the_inference(options):
    assert not list(build_graph(_pumps(**options)).edges("bound"))


def test_an_explicit_child_subject_is_preserved_without_affecting_its_sibling():
    words = "The Owner must sign the work order"
    facts = _pumps(second=words)
    signed = norm(facts.text, "sign", words, bearer="The Owner", action="sign the work order")
    graph = build_graph(replace(facts, norms=(facts.norms[0], signed)))
    assert [(e.source, e.target, e.rule) for e in graph.edges("bound")] == [("sign", "m", "named")]


def test_a_gap_in_the_tagged_duties_blocks_inheritance():
    facts = _pumps()
    assert not build_graph(replace(facts, norms=facts.norms[:1])).out("inspect", "bound")


def test_a_shared_role_does_not_identify_one_actor():
    facts = _pumps()
    installer, owner = facts.parties
    owner = replace(owner, aliases=("Owner", "Installer"))
    assert not list(build_graph(replace(facts, parties=(installer, owner))).edges("bound"))
