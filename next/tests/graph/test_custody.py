# SPDX-License-Identifier: MIT
"""Storage, release and an exception referring to a specific release clause."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import ContractGraph, Length, Query, ask, build_graph, facts_from_result, find
from lexnext.graph.custody import request
from lexnext.graph.show import to_markdown

from .test_graph_links import contract, duty

_STORE = "Pike must hold the master key in a safe"
_GIVE = "If the lease ends, Pike must release the master key to Orla"
_WHERE = "Where is the master key held and when can we obtain it?"


def vault(item="master key", exception="except under clause 2", *, clause="2"):
    first = _STORE.replace("master key", item)
    ban = "must not release it " + exception
    phrase = first + " and " + ban
    return build_graph(
        contract(
            phrase + ". " + _GIVE + ".",
            [
                duty("hold", first, "Pike", action=first.removeprefix("Pike must ")),
                duty(
                    "ban",
                    phrase,
                    "Pike",
                    kind="prohibition",
                    action="release it",
                    exceptions=[exception],
                ),
                duty(
                    "give",
                    _GIVE,
                    "Pike",
                    action="release the master key to Orla",
                    conditions=["If the lease ends"],
                    counterparties=["Orla"],
                ),
            ],
            clauses=[("1", phrase), ("2", _GIVE)],
            refs=[("clause 2", "c" + clause)],
        )
    )


def replay(graph, question, **kwargs):
    a = ask(graph, question, **kwargs)
    b = find(ContractGraph.from_json(graph.to_json()), Query.from_json(a.query.to_json()))
    assert a == b
    return a


@pytest.mark.parametrize(
    "question",
    [
        _WHERE,
        "Where does the master key live, and when can we get our hands on it?",
        "Who holds the master key and when can Orla receive it?",
        "Where do they keep the master key and how do I get it back?",
        "Who has custody of the master key and under what conditions can it be released?",
    ],
)
def test_quote_the_storage_and_release_terms_together(question):
    graph = vault()
    answer = replay(graph, question, asked_by="o")
    first, second = answer.matches
    assert first.who == second.who == ("Pike Ltd",)
    assert first.quote.text == _STORE
    assert second.quote.text == _GIVE
    assert [q.text for q in second.conditions] == ["If the lease ends"]
    assert not first.related
    (ban,) = second.related
    assert "must not release it" in graph.quote(ban.span) == ban.text
    assert ban.clause == "1"
    assert ban.text in to_markdown(answer)
    assert not answer.unnamed


def test_do_not_substitute_a_custodian_for_a_recipient_or_ignore_an_absent_name():
    graph = vault()
    for q, who in [
        (_WHERE, "p"),
        (_WHERE.replace("we", "Pike"), "o"),
        (_WHERE.replace("we", "Elsie"), "o"),
        (_WHERE.replace("master key", "spare key"), "o"),
    ]:
        answer = replay(graph, q, asked_by=who)
        assert not answer.matches
        assert not answer.unnamed
        assert answer.reason


def test_require_the_correct_reference_inside_the_exception_and_matching_item():
    for graph in (vault(clause="1"), vault(item="spare key")):
        answer = replay(graph, _WHERE)
        assert answer.matches[-1].duty == "give"
        assert not answer.matches[-1].related


def test_restrict_both_the_direct_hits_and_related_text_on_replay():
    graph = vault()
    a = replay(graph, _WHERE)
    for selection in [{"passages": (a.matches[1].quote.span,)}, {"clause": "2"}]:
        (released,) = find(graph, replace(a.query, **selection)).matches
        assert released.duty == "give"
        assert not released.related
    (stored,) = find(graph, replace(a.query, clause="1")).matches
    assert stored.duty == "hold"
    assert "No matching release" in stored.notes[-1]
    assert not find(graph, replace(a.query, within=Length(3, "day"))).matches
    assert not find(graph, replace(a.query, kinds=frozenset({"permission"}))).matches


@pytest.mark.parametrize(
    "act",
    [
        "hold the master key in strict confidence",
        "keep the master key under review",
        "keep the master key secret",
        "store the master key inventory",
        "hold a meeting about the master key",
        "file a report on the master key",
        "release the master key register",
        "return the master key to working order",
        "return a copy of the master key to Orla",
    ],
)
def test_avoid_reports_confidentiality_and_different_objects(act):
    text = "Pike must " + act
    graph = build_graph(contract(text, [duty("d", text, "Pike", action=act)]))
    assert not replay(graph, _WHERE).matches


@pytest.mark.parametrize(
    "other",
    [
        "Where is the master key kept and when can Orla get a different key?",
        "Where is the master key kept and what happens if Pike loses it?",
        "Who stores the master key and when can Pike make a copy of it?",
    ],
)
def test_second_question_must_be_about_releasing_the_same_item(other):
    assert request(other) is None


def test_raw_text_preserves_the_condition_its_clock_and_the_cross_reference():
    text = """This agreement is between Elm Inc (the "Keeper") and Tenor Ltd (the "Owner").

1. The Keeper must hold the signed plans in escrow and must not release them except under clause 2.
2. If the project ends, the Keeper must release the signed plans to the Owner within five days.
3. The Owner must keep the signed plans confidential.
"""
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    q = "Who holds the signed plans and when can the Owner receive them?"
    answer = replay(graph, q, show_remedies=True)
    held, given = answer.matches
    assert held.who == given.who == ("Elm Inc",)
    assert given.conditions[0].text == "If the project ends"
    assert given.deadlines[0].text.endswith("five days")
    assert "except under clause 2" in given.related[0].text
    assert all(graph.quote(quote.span) == quote.text for quote in given.related)
