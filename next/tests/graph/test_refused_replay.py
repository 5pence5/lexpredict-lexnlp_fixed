# SPDX-License-Identifier: MIT
"""Replaying a declined question must never turn it into a search over every duty."""

import copy
import pickle
from dataclasses import asdict, fields, replace

import pytest

from lexnext.graph import ContractGraph, Query, ask, find, read_question

from .test_graph_query import pair


@pytest.fixture(scope="module")
def graph():
    return pair()


@pytest.fixture(scope="module")
def restored(graph):
    return ContractGraph.from_json(graph.to_json())


@pytest.mark.parametrize("remedies", [False, True])
@pytest.mark.parametrize(
    "question",
    [
        "What must I do?",
        "What are our rights?",
        "Show me everything.",
        "Who is there?",
        "What is required?",
        "What is not prohibited?",
        "What must Zinnia North pay?",
        "What must the Lineman do?",
        "What must Oren do by June 15, 2029?",
        "What must Pike do within -10 days?",
        "What must Pike do within 10-20 days?",
        "What must Pike do within thirty (90) days?",
        "What must Pike do within 5 days and 12 hours?",
        "What must Pike do after 20 days?",
        "What must Pike do in no less than 30 days?",
    ],
)
def test_no_refusal_is_silently_widened(graph, restored, question, remedies):
    answer = ask(graph, question, show_remedies=remedies)
    assert not answer.matches
    assert not answer.unnamed
    assert answer.reason
    query = read_question(graph, question, show_remedies=remedies)
    assert query == answer.query
    assert query.refusal is not None
    calls = []
    for replay in (query, copy.deepcopy(query), pickle.loads(pickle.dumps(query))):
        assert find(restored, replay, confirm=calls.append) == answer
    assert not calls


def test_a_missing_name_can_still_point_to_close_passages(graph):
    question = "What must Zinnia North pay?"
    answer = ask(graph, question)
    assert "Zinnia North" in answer.reason
    assert "Zinnia North" not in repr(answer.query)
    assert answer.look_at
    assert find(graph, Query(**asdict(answer.query))) == answer


def test_manual_queries_and_explicit_lists_remain_distinct_from_missing_context(graph):
    declined = read_question(graph, "What must I do?")
    explicit = read_question(graph, "List all the duties.")
    assert not explicit.refusal
    assert find(graph, explicit).matches
    assert find(graph, Query()).matches
    assert find(graph, replace(declined, refusal=None)) == find(graph, explicit)
    mine = read_question(graph, "What must I do?", asked_by="p")
    assert [m.duty for m in find(graph, mine).matches] == ["invoice", "insure"]


def test_malformed_refusals_and_unknown_parties_fail_before_search(graph):
    with pytest.raises(TypeError, match="refusal"):
        find(graph, Query(refusal=("skip", True)))
    query = read_question(graph, "What must I do?")
    with pytest.raises(ValueError, match="no party"):
        find(graph, replace(query, party="unknown"))


def test_queries_saved_before_refusals_keep_their_existing_meaning(graph):
    expected = Query(party="p", show_remedies=True)
    state = [getattr(expected, f.name) for f in fields(expected) if f.name != "refusal"]
    older = object.__new__(Query)
    older.__setstate__(state)
    assert older == expected
    assert find(graph, older) == find(graph, expected)
