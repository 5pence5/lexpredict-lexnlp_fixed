# SPDX-License-Identifier: MIT
"""A ban can be qualified by a separate sentence expressly referring to it."""

from dataclasses import replace
from datetime import date

import pytest

from lexnext.graph import ContractGraph, Query, ask, build_graph, find
from lexnext.graph.restrictions import qualifications
from lexnext.graph.timing import Length

from .test_graph_links import contract, duty

_BAN = "Pike shall not recruit Orla's staff"
_EXCEPT = "A public job posting is not a breach of this restriction"
_HIRE = "Can Pike recruit Orla's staff?"
_FREEZE = "Pike must not increase the service fees before 1 July 2028"
_LATER = "After that date Pike may raise them if Pike gives two weeks' notice"
_RAISE = "May Pike increase the service fees?"


def pair(
    first=_BAN,
    second=_EXCEPT,
    *,
    who=None,
    kind="exemption",
    split=False,
    separator=". ",
    reverse=False,
):
    text = first + separator + second + "."
    norms = [
        duty("ban", first, "Pike", kind="prohibition"),
        duty(
            "next",
            second,
            who,
            kind=kind,
            conditions=["if Pike gives two weeks' notice"] if "if Pike" in second else [],
        ),
    ]
    clauses = [("7", first), ("8", second)] if split else [("7", text)]
    facts = contract(text, norms[::-1] if reverse else norms, clauses=clauses)
    return build_graph(facts)


def replay(graph, answer):
    rebuilt = ContractGraph.from_json(graph.to_json())
    assert find(rebuilt, Query.from_json(answer.query.to_json())) == answer


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "second",
    [
        _EXCEPT,
        "A public notice does not constitute a breach of the foregoing covenant",
        "Open interviews are not a violation of this prohibition",
    ],
)
def test_explicit_exception_is_quoted_without_inventing_a_bearer(second, reverse):
    graph = pair(second=second, reverse=reverse)
    result = ask(graph, _HIRE)
    assert [m.duty for m in result.matches] == ["ban"]
    (rule,) = result.unnamed
    assert rule.who == ()
    assert rule.quote.text == graph.quote(rule.quote.span) == second
    assert "preceding restriction" in rule.notes[-1]
    assert not rule.deadlines
    replay(graph, result)
    assert not ask(graph, "Can Orla recruit Pike's staff?").unnamed


@pytest.mark.parametrize(
    "change",
    [
        {"split": True},
        {"separator": ". The embargo ends at midnight. "},
        {"separator": ".\n\n"},
        {"separator": " or "},
        {"second": "A notice is not a breach of this restriction in clause 6"},
        {"second": "Orla is not in breach of this restriction", "who": "Orla"},
        {"second": "A posting is not a breach of the licence"},
        {"second": "A posting is not a breach of this restriction unless confidential"},
        {"second": "Cedar is not a breach of this restriction", "who": "Cedar"},
        {"second": _EXCEPT, "kind": "obligation"},
    ],
)
def test_neither_proximity_nor_a_different_restriction_is_enough(change):
    graph = pair(**change)
    assert not qualifications(graph)
    answer = ask(graph, _HIRE)
    assert [x.duty for x in answer.matches] == ["ban"]
    assert not answer.unnamed


@pytest.mark.parametrize("separator", [". ", "; ", ".\n"])
@pytest.mark.parametrize(
    ("name", "pronoun"), [("service fees", "them"), ("price", "it"), ("annual rate", "it")]
)
def test_a_permission_to_increase_the_same_price_carries_its_own_condition(
    name, pronoun, separator
):
    first = _FREEZE.replace("service fees", name)
    second = _LATER.replace("them", pronoun)
    graph = pair(first, second, who="Pike", kind="permission", separator=separator)
    answer = ask(graph, _RAISE.replace("service fees", name))
    assert [m.duty for m in answer.matches] == ["ban", "next"]
    newer = answer.matches[-1]
    assert newer.quote.text == second
    assert [q.text for q in newer.conditions] == ["if Pike gives two weeks' notice"]
    assert not newer.deadlines
    assert "price restriction" in newer.notes[-1]
    replay(graph, answer)


@pytest.mark.parametrize(
    ("first", "later", "party"),
    [
        (_FREEZE, _LATER.replace("Pike", "Orla"), "Orla"),
        (_FREEZE, _LATER.replace("them", "it"), "Pike"),
        (_FREEZE, _LATER.replace("them", "the rent"), "Pike"),
        (_FREEZE, _LATER.replace("raise", "lower"), "Pike"),
        (_FREEZE, _LATER.replace("After that date ", ""), "Pike"),
        (_FREEZE.replace("fees", "standards"), _LATER, "Pike"),
        (_FREEZE.replace("before", "after"), _LATER, "Pike"),
        (_FREEZE.replace("July", "turn"), _LATER, "Pike"),
        (_FREEZE + " or 1 August 2028", _LATER, "Pike"),
    ],
)
def test_a_price_reference_requires_the_same_action_actor_number_and_cutoff(first, later, party):
    graph = pair(first, later, who=party, kind="permission")
    assert not qualifications(graph)


def test_replay_enforces_the_filters_on_each_qualification():
    graph = pair()
    answer = ask(graph, _HIRE)
    assert answer.unnamed
    for limits in (
        {"passages": (answer.matches[0].quote.span,)},
        {"kinds": frozenset({"prohibition"})},
        {"due_by": date(2029, 3, 1)},
        {"within": Length(10, "day")},
        {"consequences": True},
    ):
        narrowed = find(graph, replace(answer.query, **limits))
        assert not narrowed.unnamed
        replay(graph, narrowed)
