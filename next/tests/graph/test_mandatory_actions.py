# SPDX-License-Identifier: MIT
"""Match required acts and their objects even when the same event triggers several rules."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    FactPicker,
    Facts,
    Length,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

from .helpers import norm, party

_TEXT = """MAINTENANCE AGREEMENT

This Agreement is between Oriel Limited (the "Agent"), Arbor Limited (the "Owner"),
Cedar Limited (the "Trustee") and Knoll Limited (the "Insurer").

1. MAINTENANCE
1.1 The Agent must deliver the report.
1.2 If the Agent fails to deliver the report, the Owner must inspect the motors within 7 days.
1.3 If the Agent fails to deliver the report, the Trustee must repair the motors within 3 days.
1.4 If the Agent fails to deliver the report, the Agent must inspect the files within 10 days.
1.5 If the Agent fails to deliver the report, the Insurer may inspect the motors.
1.6 If the Agent fails to deliver the report, the Trustee must not inspect the motors.
1.7 If the Agent delivers the report, the Trustee must check the motors.
1.8 If the Agent delivers the report, the Insurer must inspect the invoice for the motors.

2. APPROVAL
2.1 If the Insurer grants consent, the Trustee must release the reserve.
2.2 If the Insurer grants consent, the Agent must release the records.
2.3 If the Insurer grants consent, the Owner must publish the records.
2.4 If the Insurer grants consent, the Agent must submit a report.
2.5 If the Insurer grants consent, the Trustee must archive the report file.
2.6 If the Insurer grants consent, the Owner must maintain insurance.
2.7 If the Insurer grants consent, the Agent must maintain the insurance register.
2.8 If the Insurer grants consent, the Trustee must refund the deposit.
2.9 If the Insurer grants consent, the Owner must return the deposit receipt.
2.10 If the Insurer grants consent, the Owner must issue a notice.
2.11 If the Insurer grants consent, the Trustee must issue a notice form.
2.12 If the Insurer grants consent, the Agent must remit the fee to the Owner.
2.13 If the Insurer grants consent, the Trustee must submit an inspection report.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_TEXT, locale="en")
    graph = ContractGraph.from_json(build_graph(facts_from_result(result)).to_json())
    return graph, FactPicker(result)


def _answer(terms, question, expected):
    graph, picker = terms
    answer = ask(graph, question)
    saved = Query.from_json(read_question(graph, question).to_json())
    assert answer == find(graph, saved)
    assert [m.quote.clause for m in answer.matches] == expected
    assert [p.clause for p in picker.choose(question)] == expected
    return answer


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("Who must inspect the motors", ["1.2"]),
        ("Who shall fix the motors", ["1.3"]),
        ("Who must inspect the files", ["1.4"]),
        ("Who must inspect the motors within 6 days", []),
        ("Who must inspect the report", []),
        ("Who must repair the files", []),
        ("Who must sell the motors", []),
        ("Who must inspect the panels", []),
        ("Who must act", ["1.2", "1.3", "1.4"]),
        ("Who must act within 5 days", ["1.3"]),
        ("What must the Trustee repair", ["1.3"]),
        ("What must the Trustee inspect", []),
        ("Who must act on behalf of the Agent", []),
    ],
)
def test_shared_failure_does_not_allow_different_duties_to_supply_each_word(
    terms, command, expected
):
    _answer(terms, f"{command} if the Agent fails to deliver the report?", expected)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("who must release the reserve", ["2.1"]),
        ("who must publish the reserve", []),
        ("who must deliver the reserve", []),
        ("who must publish the records", ["2.3"]),
        ("who must file the report", ["2.4", "2.13"]),
        ("who must send a report", ["2.4", "2.13"]),
        ("who must keep insurance", ["2.6"]),
        ("who must return the deposit", ["2.8"]),
        ("who must send notice", ["2.10"]),
        ("who must pay the fee to the Owner", ["2.12"]),
    ],
)
def test_an_alternative_verb_needs_the_same_object(terms, command, expected):
    _answer(terms, f"If the Insurer grants consent, {command}?", expected)


@pytest.mark.parametrize(
    "condition", ["needed", "something happens", "the Agent", "we fail to deliver the report"]
)
def test_an_open_request_to_act_still_needs_an_identifiable_event(terms, condition):
    answer = _answer(terms, f"Who must act if {condition}?", [])
    assert "Specify the event" in answer.reason


def test_a_speaker_can_identify_the_party_in_the_trigger(terms):
    graph, _ = terms
    agent = next(n.id for n in graph.nodes("party") if n.label.startswith("Oriel"))
    question = "Who must act if we fail to deliver the report?"
    answer = ask(graph, question, asked_by=agent)
    assert [m.quote.clause for m in answer.matches] == ["1.2", "1.3", "1.4"]
    assert find(graph, Query.from_json(answer.query.to_json())) == answer


def test_an_invoice_for_equipment_is_a_different_object(terms):
    _answer(terms, "Who must inspect the motors if the Agent delivers the report?", ["1.7"])


def test_an_existing_saved_question_uses_its_condition_without_changing_its_fields(terms):
    graph, _ = terms
    question = "Who must inspect the motors if the Agent fails to deliver the report?"
    fields = Query().to_dict()
    fields.update(
        kinds=["obligation"],
        topic=["deliv", "inspect", "motor", "report"],
        condition=[question, ["deliv", "report"], None],
    )
    saved = Query.from_dict(fields)
    assert saved.action_verb is None
    assert find(graph, saved) == ask(graph, question)
    assert not find(graph, replace(saved, clause="1.3"))
    assert not find(graph, replace(saved, within=Length(6, "day")))
    assert saved.to_dict() == fields


def test_an_explicit_verb_and_a_plain_topic_search_retain_their_own_meanings(terms):
    graph, _ = terms
    saved = read_question(graph, "Who must file the report if the Insurer grants consent?")
    archive = find(graph, replace(saved, action_verb="archive"))
    assert [m.quote.clause for m in archive.matches] == ["2.5"]
    plain = Query(kinds=frozenset({"obligation"}), topic=frozenset({"motor"}))
    assert {m.quote.clause for m in find(graph, plain).matches} >= {"1.2", "1.3", "1.8"}


@pytest.mark.parametrize(
    ("action", "matches"),
    [
        ("inspect the motors immediately", True),
        ("promptly inspect the motors", True),
        ("inspect the motors supplied by the Owner", True),
        ("inspect the motors named in the schedule", True),
        ("inspect the motors every month", True),
        ("inspect an invoice for the motors", False),
        ("inspect a list of motors", False),
        ("review the motor specifications", False),
        ("archive the motor inspection reports", False),
    ],
)
def test_modifiers_preserve_what_must_be_inspected(action, matches):
    event = "If Oriel fails to deliver the report"
    text = f"{event}, Arbor shall {action}."
    graph = build_graph(
        Facts(
            doc="inspection",
            text=text,
            parties=(party(text, "o", "Oriel"), party(text, "a", "Arbor")),
            norms=(norm(text, "work", text, bearer="Arbor", action=action, conditions=(event,)),),
        )
    )
    question = "Who must inspect the motors if Oriel fails to deliver the report?"
    answer = ask(graph, question)
    assert bool(answer.matches) == matches
    assert find(graph, Query.from_json(answer.query.to_json())) == answer
