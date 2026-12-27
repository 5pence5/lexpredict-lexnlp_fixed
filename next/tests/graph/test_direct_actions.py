# SPDX-License-Identifier: MIT
"""A direct question about an act needs evidence outside any trigger."""

from dataclasses import asdict

import pytest

from lexnext import extract
from lexnext.graph import FactPicker, Query, ask, build_graph, facts_from_result, find

_TEXT = """MANAGEMENT AGREEMENT

This Agreement is between Willow Limited (the "Manager") and Sable Services plc (the "Owner").

1. REPORTING
1.1 The Manager shall file a report.
1.2 If the Owner fails to file a report, the Manager may suspend the service.
1.3 The Owner must review the budget.
1.4 The Owner need not sign the records.
1.5 The Manager shall not copy the records.
1.6 The Manager must keep the records.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_TEXT, locale="en")
    facts = facts_from_result(result)
    manager = next(p.id for p in facts.parties if "Manager" in p.aliases)
    return build_graph(facts), FactPicker(result), manager


@pytest.mark.parametrize(
    "question",
    [
        "Must the Manager file a report?",
        "Does Willow Limited have to file a report?",
        "Does the Manager need to file a report?",
        "Is the Manager required to file a report?",
        "Is the Manager obligated to file a report?",
        "Is the Manager permitted to file a report?",
    ],
)
def test_a_right_triggered_by_another_partys_failure_is_not_a_duty_to_act(terms, question):
    graph, picker, _ = terms
    answer = ask(graph, question)
    assert answer.query.action_verb == "file"
    assert answer == find(graph, Query(**asdict(answer.query)))
    (match,) = answer.matches
    (pick,) = picker.choose(question)
    assert match.quote.clause == pick.clause == "1.1"


@pytest.mark.parametrize(
    "question",
    [
        "Am I required to file a report?",
        "Are we obliged to file a report?",
        "Do I need to file a report?",
        "Must we file a report?",
    ],
)
def test_first_person_uses_the_same_act_constraint(terms, question):
    graph, _, manager = terms
    (match,) = ask(graph, question, asked_by=manager).matches
    assert match.quote.clause == "1.1"


def test_another_partys_exemption_cannot_answer_my_question(terms):
    graph, _, manager = terms
    assert not ask(graph, "Am I required to sign the records?", asked_by=manager)


@pytest.mark.parametrize(
    ("question", "clause"),
    [
        ("Does the Owner have to sign the records?", "1.4"),
        ("Is the Manager permitted to copy the records?", "1.5"),
    ],
)
def test_a_negative_rule_still_answers_a_direct_question(terms, question, clause):
    graph, picker, _ = terms
    (match,) = ask(graph, question).matches
    (pick,) = picker.choose(question)
    assert match.quote.clause == pick.clause == clause


@pytest.mark.parametrize(
    "question",
    [
        "Does the Owner have to file a report?",
        "Does the Manager have to file the records?",
        "May the Owner review the audit?",
        "Is the Owner obliged to audit the review?",
    ],
)
def test_no_requested_act_or_object_found(terms, question):
    graph, picker, _ = terms
    assert not ask(graph, question)
    assert not picker.choose(question)
