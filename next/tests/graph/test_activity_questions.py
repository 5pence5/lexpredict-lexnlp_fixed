# SPDX-License-Identifier: MIT
"""Explicit lists of rules in excerpts with no parties clause."""

import pytest

from lexnext import extract
from lexnext.graph import ask, build_graph, facts_from_result, find
from lexnext.graph.pick import FactPicker

TERMS = (
    "1. Rules\nParking is not permitted unless the Owner consents. "
    "Smoking is prohibited, but vaping is permitted. The sale of alcohol is forbidden.\n"
    "2. Site\nFilming is permitted in the hall. Advertising is prohibited."
)


@pytest.fixture(scope="module")
def excerpt():
    result = extract(TERMS, locale="en")
    assert not result.issues
    return build_graph(facts_from_result(result)), FactPicker(result)


@pytest.mark.parametrize(
    ("question", "actions"),
    [
        ("What is prohibited?", ["Parking", "Smoking", "sale of alcohol", "Advertising"]),
        ("What is not allowed?", ["Parking", "Smoking", "sale of alcohol", "Advertising"]),
        ("List all permissions.", ["vaping", "Filming"]),
        ("What is allowed?", ["vaping", "Filming"]),
        ("Under clause 1, what is forbidden?", ["Parking", "Smoking", "sale of alcohol"]),
        ("Which actions are permitted in clause 2?", ["Filming"]),
        ("What does the contract prohibit under section 2?", ["Advertising"]),
    ],
)
def test_lists_use_the_same_actions_with_or_without_a_clause(excerpt, question, actions):
    graph, picker = excerpt
    answer = ask(graph, question)
    assert [graph.node(m.duty).label for m in answer.matches] == actions
    assert find(graph, answer.query) == answer
    picked = picker.choose(question)
    assert len(picked) == len(actions)
    for passage, action in zip(picked, actions, strict=True):
        assert passage.text == TERMS[passage.start : passage.end]
        assert action in passage.text
    assert picker.choose(question, most=1) == picked[:1]


def test_only_the_ban_appears_as_a_ban_even_in_a_shared_sentence(excerpt):
    graph, _ = excerpt
    answer = ask(graph, "List the prohibitions under clause 1.")
    quotes = [graph.quote(m.quote.span) for m in answer.matches]
    assert quotes[0] == "Parking is not permitted unless the Owner consents"
    assert quotes[1] == "Smoking is prohibited"


def test_an_unknown_clause_never_falls_back_to_global_permissions(excerpt):
    graph, picker = excerpt
    question = "Which activities are permitted in section 97?"
    assert not ask(graph, question)
    assert not picker.choose(question)
