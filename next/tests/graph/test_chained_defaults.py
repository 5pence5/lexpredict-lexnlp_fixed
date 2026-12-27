# SPDX-License-Identifier: MIT
"""A duty triggered by a breach can have its own breach and its own remedies."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Facts,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

from .helpers import clause, norm, party


def _chain(first, second, *, actor="Burin", trigger=None, final=True):
    rows = [
        ("initial", "Arden", first, ""),
        ("next", actor, second, f"if Arden fails to {trigger or first}"),
    ]
    if final:
        rows.append(("cancel", "Coro", "cancel the order", f"if {actor} fails to {second}"))
    text = "Arden, Burin and Coro agree.\n"
    duties, clauses = [], []
    for number, (key, bearer, act, condition) in enumerate(rows, 1):
        modal = "may" if key == "cancel" else "shall"
        quote = f"{bearer} {modal} {act} {condition}".strip() + "."
        text += f"{number}. {quote}\n"
        clauses.append(clause(text, str(number), quote))
        duties.append(
            norm(
                text,
                key,
                quote,
                bearer=bearer,
                action=act,
                kind="permission" if key == "cancel" else "obligation",
                conditions=(condition,) if condition else (),
            )
        )
    return build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(
                party(text, "a", "Arden"),
                party(text, "b", "Burin"),
                party(text, "c", "Coro"),
            ),
            clauses=tuple(clauses),
            norms=tuple(duties),
        )
    )


@pytest.mark.parametrize("actor", ["Arden", "Burin"])
@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("deliver the goods", "return the deposit"),
        ("repair the roof", "replace the roof"),
        ("report the defect", "repair the defect"),
        ("file the accounts", "pay a late fee"),
        ("give a written notice", "pay the penalty"),
        ("retain the records", "pay the costs"),
        ("sign the certificate", "sign the annex"),
    ],
)
def test_failure_of_a_second_obligation_keeps_its_actor_and_remedy(actor, first, second):
    graph = ContractGraph.from_json(_chain(first, second, actor=actor).to_json())
    assert any(e.target == "next" for e in graph.out("initial", "on_breach"))
    assert any(e.target == "cancel" for e in graph.out("next", "on_breach"))
    for question in (
        f"What happens if {actor} fails to {second}?",
        f"What can Coro do if {actor} does not {second}?",
        f"What if {actor} fails to {second} in clause 2?",
        f"What happens if we fail to {second}?",
    ):
        speaker = actor[0].lower()
        query = read_question(graph, question, asked_by=speaker)
        answer = ask(graph, question, asked_by=speaker)
        assert answer == find(graph, Query.from_json(query.to_json()))
        (duty,) = answer.matches
        assert duty.duty == "next"
        assert [c.duty for c in duty.consequences if c.duty] == ["cancel"]
        assert [c.text for c in duty.conditions] == [f"if Arden fails to {first}"]

    (initial,) = ask(graph, f"What if Arden fails to {first}?").matches
    assert initial.duty == "initial"
    assert [c.duty for c in initial.consequences if c.duty] == ["next"]
    if actor == "Burin":
        assert not ask(graph, f"What if Arden fails to {second}?")
    assert not ask(graph, f"What can Arden do if {actor} fails to {second}?")


def test_no_later_remedy_is_inferred_from_the_earlier_default():
    graph = _chain("supply the inventory", "send a correction notice", final=False)
    query = read_question(graph, "What if Burin fails to send a correction notice?")
    (result,) = find(graph, query).matches
    assert result.duty == "next"
    assert not result.consequences
    assert not find(graph, replace(query, party="a"))
    assert not find(graph, replace(query, clause="1"))


def test_repeating_the_same_task_does_not_erase_its_original_trigger():
    act = "submit the report"
    graph = _chain(act, act + " again", actor="Arden")
    (duty,) = ask(graph, "What if Arden fails to submit the report?").matches
    assert duty.duty == "initial"
    assert [c.duty for c in duty.consequences if c.duty] == ["next"]


def test_shared_failure_wording_still_checks_the_actor():
    graph = _chain(
        "notify the inspector",
        "send notice to the inspector",
        trigger="send notice to the inspector",
    )
    for actor, key in (("Arden", "initial"), ("Burin", "next")):
        (duty,) = ask(graph, f"What if {actor} fails to send notice to the inspector?").matches
        assert duty.duty == key


def test_an_earlier_penalty_is_distinct_from_failure_to_pay_it():
    text = """SUPPLY AGREEMENT

This Agreement is between Arden Limited (the "Supplier"), Burin Limited (the "Buyer")
and Coro Limited (the "Agent").

1. DEFAULT
1.1 The Supplier shall file the report.
1.2 If the Supplier fails to file the report, the Buyer shall pay a penalty.
1.3 If the Buyer fails to pay the penalty, the Agent may terminate the agreement.
"""
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    (initial,) = ask(
        graph, "What penalty applies if the Supplier fails to file the report?"
    ).matches
    assert initial.quote.clause == "1.1"
    (result,) = ask(graph, "What if the Buyer fails to pay the penalty?").matches
    assert result.quote.clause == "1.2"
    assert [c.quote.clause for c in result.consequences if c.duty] == ["1.3"]
