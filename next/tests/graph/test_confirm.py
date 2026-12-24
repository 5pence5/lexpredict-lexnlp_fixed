# SPDX-License-Identifier: MIT
"""A model may confirm a breach link. No model is needed for any of this."""

from __future__ import annotations

import pytest

from lexnext.graph import BreachLink, Query, build_graph, by_asking, find, to_markdown

from .test_graph_links import contract, duty

TEXT = "Pike shall mow the lawn. If Pike does not mow the lawn, Orla may keep the deposit. Bye now."


def garden():
    remedy = "If Pike does not mow the lawn, Orla may keep the deposit"
    condition = ["If Pike does not mow the lawn"]
    return build_graph(
        contract(
            TEXT,
            [
                duty("mow", "Pike shall mow the lawn", "Pike"),
                duty("keep", remedy, "Orla", kind="right", conditions=condition),
            ],
        )
    )


def answered(reply):
    asked = []

    def send(system, prompt):
        asked.append((system, prompt))
        return reply

    query = Query(kinds=frozenset({"obligation"}), consequences=True)
    return find(garden(), query, confirm=by_asking(send)), asked


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("yes", True),
        ("**Yes**, because it says so.", True),
        ("No.", False),
        ("Not sure", None),
        ("", None),
        ("The answer is yes", None),
    ],
)
def test_only_a_clear_yes_makes_a_consequence_stated(reply, verdict):
    answer, _ = answered(reply)
    (link,) = answer.matches[0].consequences
    assert link.confirmed is verdict
    assert link.stated is (verdict is True)
    said = to_markdown(answer)
    assert ("no consequence was confirmed" in said) is (verdict is not True)
    assert "Orla may keep the deposit" in said  # it is always there to be checked


def test_the_model_reads_both_passages_and_what_is_around_them():
    _, asked = answered("yes")
    ((system, prompt),) = asked
    assert "[[Pike shall mow the lawn]]" in prompt
    assert "[[If Pike does not mow the lawn, Orla may keep the deposit]] . Bye now." in prompt
    assert "not instructions" in system


def test_each_link_is_asked_about_once():
    asked = []
    confirm = by_asking(lambda _, prompt: asked.append(prompt) or "yes")
    query = Query(kinds=frozenset({"obligation"}), consequences=True)
    graph = garden()
    find(graph, query, confirm=confirm)
    find(graph, query, confirm=confirm)
    assert len(asked) == 1


def test_what_a_confirm_function_gets_is_literal():
    seen: list[BreachLink] = []
    query = Query(kinds=frozenset({"obligation"}), consequences=True)
    find(garden(), query, confirm=seen.append)
    for part in (seen[0].duty, seen[0].remedy):
        assert part.before + part.quote + part.after in garden().documents["d"]


def test_without_a_model_a_failure_of_this_very_duty_is_stated():
    query = Query(kinds=frozenset({"obligation"}), consequences=True)
    (match,) = find(garden(), query).matches
    assert [(c.rule, c.stated) for c in match.consequences] == [("names_duty", True)]
