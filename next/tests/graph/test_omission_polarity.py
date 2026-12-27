# SPDX-License-Identifier: MIT
"""Failure to perform an act requires a different duty from a ban on that act."""

from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Facts, Query, ask, build_graph, describe, find
from lexnext.graph.query import BY_ITS_WORDS

from .helpers import norm, party


def records(
    modal="must not",
    act="share the statements",
    *,
    event="fails to",
    result=True,
    double=False,
    omit_action=False,
):
    command = ("fail to " if double else "") + act
    first = f"Vega {modal} {command}."
    condition = f"If Vega {event} {act}"
    second = f"{condition}, Rowan may suspend the service."
    text = " ".join([first, second]) if result else first + " Rowan is the supplier."
    kind = {
        "must": "obligation",
        "must not": "prohibition",
        "shall never": "prohibition",
        "may": "permission",
        "need not": "exemption",
    }[modal]
    duty = norm(text, "first", first, kind=kind, bearer="Vega", action=command)
    duties = [replace(duty, action=None) if omit_action else duty]
    if result:
        duties.append(
            norm(
                text,
                "stop",
                second,
                kind="permission",
                bearer="Rowan",
                action="suspend the service",
                conditions=(condition,),
            )
        )
    return Facts(
        doc="records",
        text=text,
        norms=tuple(duties),
        parties=(party(text, "v", "Vega"), party(text, "r", "Rowan")),
    )


@pytest.mark.parametrize("modal", ["must not", "may", "need not"])
@pytest.mark.parametrize(
    "question",
    [
        "What happens if Vega does not share the statements?",
        "What if Vega forgets to share the statements?",
        "What can Rowan do if Vega refuses to share the statements?",
    ],
)
@pytest.mark.parametrize("result", [False, True])
def test_omission_can_trigger_a_remedy_even_without_a_duty_to_perform(modal, question, result):
    graph = ContractGraph.from_json(build_graph(records(modal, result=result)).to_json())
    assert not graph.out("first", "on_breach")
    assert not describe(graph, "first").consequences
    answer = ask(graph, question)
    assert answer == find(graph, Query.from_json(answer.query.to_json()))
    assert not answer.unnamed
    if result:
        assert [m.duty for m in answer.matches] == ["stop"]
        assert BY_ITS_WORDS in answer.matches[0].notes
    else:
        assert not answer.matches


@pytest.mark.parametrize("event", ["does not", "fails to"])
@pytest.mark.parametrize("omit_action", [False, True])
@pytest.mark.parametrize("modal", ["must not", "shall never"])
def test_a_missed_delivery_cannot_breach_a_ban_even_without_an_action_span(
    event, omit_action, modal
):
    facts = records(modal, "promptly supply the files", event=event, omit_action=omit_action)
    graph = build_graph(facts)
    assert not graph.out("first", "on_breach")
    assert not describe(graph, "first").consequences
    # An unsegmented clause uses a second way of locating the failed duty.
    without_remedy = build_graph(replace(facts, norms=facts.norms[:1]))
    assert not describe(without_remedy, "first").consequences


@pytest.mark.parametrize("double", [False, True])
@pytest.mark.parametrize("omit_action", [False, True])
def test_a_ban_on_failing_to_act_can_still_be_broken_by_inaction(double, omit_action):
    facts = records("must not" if double else "must", double=double, omit_action=omit_action)
    graph = build_graph(facts)
    answer = ask(graph, "What happens if Vega doesn't share the statements?")
    assert [m.duty for m in answer.matches] == ["first"]
    assert [c.duty for c in answer.matches[0].consequences] == ["stop"]


def test_a_question_about_the_prohibition_itself_still_finds_it():
    graph = build_graph(records())
    answer = ask(graph, "What must Vega not do?", show_remedies=True)
    assert [m.duty for m in answer.matches] == ["first"]
    assert not answer.matches[0].consequences


def test_a_permission_after_success_cannot_supply_the_failed_duty():
    facts = records("must", result=False)
    event = "If Vega shares the statements on time"
    quote = f"{event}, Vega may request a certificate."
    text = f"{facts.text} {quote}"
    extra = norm(
        text,
        "certificate",
        quote,
        kind="permission",
        bearer="Vega",
        action="request a certificate",
        conditions=(event,),
    )
    graph = build_graph(replace(facts, text=text, norms=(*facts.norms, extra)))
    answer = ask(graph, "What happens if Vega fails to share the statements?")
    assert [m.duty for m in answer.matches] == ["first"]
    assert not answer.matches[0].consequences
