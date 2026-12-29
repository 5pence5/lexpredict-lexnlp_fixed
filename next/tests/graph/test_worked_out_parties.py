# SPDX-License-Identifier: MIT
"""The parties of a duty that a model worked out, where the words name nobody."""

from dataclasses import replace

import pytest

from lexnext.graph import Facts, ask, build_graph

from .helpers import norm, party

TEXT = (
    "Elm Ltd (the Keeper), Oak plc (the Owner) and Ash LLP (the Agent) agree. "
    "The deposit shall be returned. The Keeper shall feed the horses."
)
ELM = party(TEXT, "elm", "Elm Ltd", "Keeper")
OAK = party(TEXT, "oak", "Oak plc", "Owner")
ASH = party(TEXT, "ash", "Ash LLP", "Agent")
RETURN = norm(TEXT, "return", "The deposit shall be returned", action="returned")
FEED = norm(
    TEXT, "feed", "The Keeper shall feed the horses", bearer="The Keeper", action="feed the horses"
)


def links(parties, *norms):
    graph = build_graph(Facts(doc="d", text=TEXT, parties=parties, norms=norms))
    return {
        kind: [(e.target, e.rule) for n in norms for e in graph.out(n.id, kind)]
        for kind in ("bound", "owed_to")
    }


def test_nobody_is_named_so_the_model_says_who():
    found = links((ELM, OAK, ASH), replace(RETURN, falls_on=("elm",), owed_to=("oak",)))
    assert found == {"bound": [("elm", "model")], "owed_to": [("oak", "model")]}


def test_the_words_come_before_the_model():
    [(target, rule)] = links((ELM, OAK, ASH), replace(FEED, falls_on=("oak",)))["bound"]
    assert target == "elm"
    assert rule != "model"


@pytest.mark.parametrize(
    ("parties", "expected"), [((ELM, OAK), [("oak", "other_side")]), ((ELM, OAK, ASH), [])]
)
def test_only_with_two_parties_is_the_other_one_meant(parties, expected):
    assert links(parties, FEED)["owed_to"] == expected


def test_a_guess_at_the_other_side_is_no_answer_about_what_they_must_do():
    graph = build_graph(Facts(doc="d", text=TEXT, parties=(ELM, OAK), norms=(FEED,)))
    assert not ask(graph, "What must the Owner do?").matches
