# SPDX-License-Identifier: MIT
"""An open question can ask for the holder or the scope of a particular right."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    FactPicker,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

_TEXT = """AGENCY AGREEMENT

This Agreement is between Oriel Limited (the "Agent"), Arbor Limited (the "Owner"),
Cedar Limited (the "Trustee") and Knoll Limited (the "Insurer").

1. REPORTS
1.1 The Agent must deliver the report.
1.2 If the Agent fails to deliver the report under clause 1.1, the Owner may
terminate the agreement within 7 days.
1.3 If the Agent fails to deliver the report under clause 1.1, the Trustee may
terminate orders within 3 days.
1.4 If the Agent fails to deliver the report under clause 1.1, the Insurer must
not terminate the agreement.
1.5 If the Agent delivers the report, the Trustee may terminate the agreement.
1.6 If the Owner fails to deliver the report, the Trustee may terminate the agreement.

2. APPROVALS
2.1 If the Insurer grants consent, the Owner may release the reserve.
2.2 If the Insurer grants consent, the Trustee may release the records.
2.3 If the Insurer grants consent, the Agent must release the reserve.
2.4 If the Insurer grants consent, the Trustee must not release the reserve.
2.5 If the Insurer grants consent, the Agent may pay the Owner a bonus.
2.6 If the Insurer grants consent, the Trustee must pay the Owner a bonus.
2.7 If the Insurer grants consent, the Trustee may pay the Agent a bonus.
2.8 If the Insurer grants consent, the Owner may receive a rebate from the Trustee.
2.9 If the Insurer grants consent, the Trustee may charge a rebate.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_TEXT, locale="en")
    facts = facts_from_result(result)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    ids = {alias: p.id for p in facts.parties for alias in p.aliases}
    return graph, FactPicker(result), ids


def _answer(terms, question, expected, *, speaker=None):
    graph, picker, ids = terms
    caller = ids[speaker] if speaker else None
    answer = ask(graph, question, asked_by=caller)
    saved = Query.from_json(read_question(graph, question, asked_by=caller).to_json())
    assert answer == find(graph, saved)
    assert [m.quote.clause for m in answer.matches] == expected
    if not speaker:
        assert [p.clause for p in picker.choose(question)] == expected
    return answer


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("Who may terminate the agreement", ["1.2"]),
        ("Who can terminate orders", ["1.3"]),
        ("Who could terminate sales", []),
        ("Who may terminate the agreement within 6 days", []),
        ("Who may terminate the agreement within 7 days", ["1.2"]),
        ("What may the Owner terminate", ["1.2"]),
        ("What can the Trustee terminate", ["1.3"]),
        ("What may the Insurer terminate", []),
        ("What may the Agent terminate", []),
        ("What may the Owner release", []),
    ],
)
def test_the_event_and_action_must_support_the_requested_right(terms, command, expected):
    question = f"{command} if the Agent fails to deliver the report under section 1.1?"
    answer = _answer(terms, question, expected)
    assert answer.query.condition
    assert answer.query.kinds == {"permission", "right"}
    assert not answer.query.consequences


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("If the Agent delivers the report, who may terminate the agreement?", ["1.5"]),
        ("If the Owner fails to deliver the report, who may terminate the agreement?", ["1.6"]),
        ("Who may terminate the agreement if the Insurer grants consent?", []),
        ("Who may release the reserve if the Insurer grants consent?", ["2.1"]),
        ("Who may release the records if the Insurer grants consent?", ["2.2"]),
        ("What could the Agent release if the Insurer grants consent?", []),
        ("Who may not release the reserve if the Insurer grants consent?", ["2.4"]),
        ("Who must release the reserve if the Insurer grants consent?", ["2.3"]),
        ("Who may pay the Owner if the Insurer grants consent?", ["2.5"]),
        ("Who may pay the Agent if the Insurer grants consent?", ["2.7"]),
        ("Who may pay the Trustee if the Insurer grants consent?", []),
        ("Who may receive a rebate if the Insurer grants consent?", ["2.8"]),
        ("Who may receive a rebate from the Trustee if the Insurer grants consent?", ["2.8"]),
        ("Who may receive a rebate from the Agent if the Insurer grants consent?", []),
    ],
)
def test_question_with_the_condition_in_either_position(terms, question, expected):
    _answer(terms, question, expected)


@pytest.mark.parametrize("pronoun", ["we", "I", "it", "they", "you"])
def test_an_unresolved_speaker_cannot_claim_every_partys_rights(terms, pronoun):
    answer = _answer(terms, f"What may {pronoun} release if the Insurer grants consent?", [])
    assert answer.query.ambiguous_party == pronoun


def test_speaker_scope_and_kind_still_apply_when_replaying_a_specific_permission(terms):
    graph, _, ids = terms
    question = "What may we release if the Insurer grants consent?"
    owner = _answer(terms, question, ["2.1"], speaker="Owner")
    _answer(terms, question, ["2.2"], speaker="Trustee")
    _answer(terms, question, [], speaker="Agent")
    assert not find(graph, replace(owner.query, party=ids["Agent"]))
    assert not find(graph, replace(owner.query, clause="2.3"))
    assert not find(graph, replace(owner.query, kinds=frozenset({"obligation"})))


def test_an_open_ended_request_for_remedies_still_selects_the_failed_duty(terms):
    graph, _, ids = terms
    answer = ask(graph, "What can the Owner do if the Agent fails to deliver the report?")
    assert answer.query.consequences
    assert answer.query.remedy_for == ids["Owner"]
    assert [m.quote.clause for m in answer.matches] == ["1.1"]
