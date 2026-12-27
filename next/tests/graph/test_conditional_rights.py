# SPDX-License-Identifier: MIT
"""Check the action, the holder and the event in a conditional right."""

import pytest

from lexnext import extract
from lexnext.graph import FactPicker, Facts, ask, build_graph, facts_from_result, read_question

from .helpers import norm, party

_TEXT = """AGENCY AGREEMENT

This Agreement is between Lake Limited (the "Agent"), Pine Limited (the "Owner")
and Wren Limited (the "Trustee").

1. REPORTS
1.1 The Agent must file a report.
1.2 If the Agent fails to file a report, the Owner may suspend access.
1.3 If the Agent files a report, the Owner must release the deposit.
1.4 If the Agent fails to file a report, the Trustee may suspend trading.
1.5 If the Trustee fails to file a report, the Owner may inspect the premises.
1.6 The Owner may suspend the service.
1.7 If the Agent fails to file a report, the Owner must not publish the accounts.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_TEXT, locale="en")
    facts = facts_from_result(result)
    parties = {alias: p.id for p in facts.parties for alias in p.aliases}
    return build_graph(facts), FactPicker(result), parties


@pytest.mark.parametrize(
    ("question", "clause"),
    [
        ("Can the Owner suspend access if the Agent fails to file a report?", "1.2"),
        ("If the Agent does not file a report, may Pine Limited suspend access?", "1.2"),
        ("Is the Owner entitled to suspend access if the Agent refuses to file a report?", "1.2"),
        ("Does the Owner have to release the deposit if the Agent files a report?", "1.3"),
        ("If the Agent fails to file a report, could the Trustee suspend trading?", "1.4"),
        (
            "Is the Owner permitted to publish the accounts if the Agent fails to file a report?",
            "1.7",
        ),
    ],
)
def test_the_action_and_its_trigger_must_both_match(terms, question, clause):
    graph, picker, _ = terms
    answer = ask(graph, question)
    assert answer.query == read_question(graph, question)
    assert not answer.query.consequences
    (match,) = answer.matches
    (pick,) = picker.choose(question)
    assert match.quote.clause == pick.clause == clause
    assert match.conditions


@pytest.mark.parametrize(
    "question",
    [
        "Can the Owner suspend access if the Agent files a report?",
        "Can the Owner suspend access if the Trustee fails to file a report?",
        "Can the Trustee suspend access if the Agent fails to file a report?",
        "May the Owner withdraw access if the Agent fails to file a report?",
        "Can the Owner suspend the service if the Agent fails to file a report?",
        "Does the Owner have to file a report if the Agent fails to file a report?",
        "If the Agent fails to file a report, can the Owner release the deposit?",
        "Can the Owner suspend access if the Agent fails to file a report within 7 days?",
        "Can the Owner suspend access if the Agent does not fail to file a report?",
        "Can the Owner suspend access if the Auditor fails to file a report?",
    ],
)
def test_a_different_holder_act_or_event_cannot_support_the_requested_right(terms, question):
    graph, picker, _ = terms
    assert not ask(graph, question)
    assert not picker.choose(question)


def test_first_person_can_mean_either_the_actor_or_the_person_asking_for_a_right(terms):
    graph, _, parties = terms
    for question in (
        "Can we suspend access if the Agent fails to file a report?",
        "If the Agent fails to file a report, am I entitled to suspend access?",
    ):
        (match,) = ask(graph, question, asked_by=parties["Owner"]).matches
        assert match.quote.clause == "1.2"
        assert not ask(graph, question, asked_by=parties["Trustee"])
    question = "Can the Owner suspend access if I fail to file a report?"
    assert ask(graph, question, asked_by=parties["Agent"])
    assert not ask(graph, question, asked_by=parties["Trustee"])


@pytest.mark.parametrize("state", ["remains uncured", "is unremedied", "is not cured"])
def test_uncured_and_cured_defects_are_opposite_conditions(state):
    rows = (("cancel", state), ("positive", "is cured"), ("double", "is not uncured"))
    event = "If the defect "
    text = "".join(f"{event}{status}, Pike may cancel the order. " for _, status in rows)
    graph = build_graph(
        Facts(
            doc="repair",
            text=text,
            parties=(party(text, "p", "Pike"),),
            norms=tuple(
                norm(
                    text,
                    key,
                    f"{event}{status}, Pike may cancel the order.",
                    kind="permission",
                    bearer="Pike",
                    action="cancel the order",
                    conditions=(event + status,),
                )
                for key, status in rows
            ),
        )
    )
    (negative,) = ask(graph, "Can Pike cancel the order if the defect is not cured?").matches
    (positive,) = ask(graph, "Can Pike cancel the order if the defect is cured?").matches
    assert negative.duty == "cancel"
    assert positive.duty == "positive"
    assert not ask(graph, "Can Pike cancel the order if the defect is not uncured?")
