# SPDX-License-Identifier: MIT
"""Signing a contract, witnessing another's signature and signing a separate document."""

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

_TERMS = """SUBSCRIPTION AGREEMENT

This Agreement is between Selene Limited (the "Operator"), Hazel Limited (the "Client"),
Briar Limited (the "Agent") and Brook Limited (the "Insurer").

1. SIGNATURES
1.1 The Client must sign this Agreement within 10 days.
1.2 The Client must sign an annex to this Agreement within 3 days.
1.3 The Client must sign a contract amendment.
1.4 The Client must execute work under the Agreement.
1.5 The Client must deliver the signed agreement.
1.6 The Client must ensure the Agent signs this Agreement.
1.7 The Client must sign a notice to terminate the contract.
1.8 The Agent must execute and deliver the contract.

2. APPROVAL
2.1 If the Insurer grants consent, the Client must sign the agreement.
2.2 If the Insurer grants consent, the Agent must sign the annex.
2.3 If the Insurer grants consent, the Operator must obtain a signature from the Client.
"""

_EVENTS = """SUBSCRIPTION AGREEMENT

This Agreement is between Selene Limited (the "Operator"), Hazel Limited (the "Client"),
Briar Limited (the "Agent") and Brook Limited (the "Insurer").

1. ACCESS
1.1 If the Client signs this Agreement, the Operator may grant access.
1.2 If the Client signs a contract amendment, the Operator may grant access.
1.3 If the Client signs a letter to terminate the contract, the Agent may grant access.
1.4 If the Client reports that the Agent signs the Agreement, the Agent may grant access.
1.5 If the Client sends the signed contract, the Agent may grant access.
1.6 If the Client fails to execute and deliver this Agreement, the Operator may suspend access.
1.7 If the Client fails to sign a contract amendment, the Operator may suspend access.
1.8 If the Client reports that the Agent fails to sign the contract, the Agent may suspend access.
1.9 If the Client fails to sign a notice terminating this Agreement, the Agent may suspend access.
1.10 If the Agent does not sign this Agreement, the Insurer may suspend access.
"""


def _build(text):
    result = extract(text, locale="en")
    graph = ContractGraph.from_json(build_graph(facts_from_result(result)).to_json())
    return graph, FactPicker(result)


@pytest.fixture(scope="module")
def terms():
    return _build(_TERMS)


@pytest.fixture(scope="module")
def events():
    return _build(_EVENTS)


def _check(pair, question, expected):
    graph, picker = pair
    answer = ask(graph, question)
    saved = Query.from_json(read_question(graph, question).to_json())
    assert find(graph, saved) == find(graph, answer.query) == answer
    assert [m.quote.clause for m in answer.matches] == expected
    assert [p.clause for p in picker.choose(question)] == expected
    return saved


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Must the Client sign the Agreement?", ["1.1", "2.1"]),
        ("Must the Client execute the contract?", ["1.1", "2.1"]),
        ("Who must sign the agreement within 10 days?", ["1.1"]),
        ("Must the Client execute work under this Agreement?", ["1.4"]),
        ("Must the Agent sign the Agreement?", ["1.8"]),
        ("Who must sign this agreement if the Insurer grants consent?", ["2.1"]),
        ("Who must sign the annex if the Insurer grants consent?", ["2.2"]),
        ("Must the Agent sign the agreement if the Insurer grants consent?", []),
        ("What can the Operator do if the Client fails to sign the contract?", []),
    ],
)
def test_only_direct_signing_of_the_named_document(terms, question, expected):
    _check(terms, question, expected)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Who may grant access if the Client executes the agreement?", ["1.1"]),
        ("Who may grant access if the Client signs a contract amendment?", ["1.2"]),
        ("Who may suspend access if the Client fails to sign this Agreement?", ["1.6"]),
        ("Who may suspend access if the Agent does not execute the contract?", ["1.10"]),
        ("Who may suspend access if the Client signs this agreement?", []),
        ("Who may grant access if the Client fails to sign this agreement?", []),
        ("What can the Operator do if the Client fails to sign the contract?", ["1.6"]),
        ("What can the Agent do if the Client fails to sign the contract?", []),
        ("What can the Insurer do if the Client fails to sign the contract?", []),
        ("What if the Client fails to sign the agreement?", ["1.6"]),
        ("What if the Client does not fail to sign the agreement?", []),
    ],
)
def test_trigger_requires_the_signers_own_act_and_matching_polarity(events, question, expected):
    _check(events, question, expected)


def test_older_queries_with_no_document_still_search_for_signatures(terms):
    graph, _ = terms
    current = read_question(graph, "Must the Client sign this Agreement?")
    old = replace(current, topic=frozenset({"sign"}), action_verb=None)
    clauses = {m.quote.clause for m in find(graph, Query.from_json(old.to_json())).matches}
    assert {"1.1", "1.2"} <= clauses


@pytest.fixture(scope="module")
def attachments():
    return _build(
        """ACCESS AGREEMENT

This Agreement is between Selene Limited (the "Operator"), Hazel Limited (the "Client")
and Briar Limited (the "Agent").

1. SIGNATURES
1.1 The Client must sign Annex A within 5 days.
1.2 The Client must sign Annex B within 3 days.
1.3 The Client must sign a report on Annex A.
1.4 The Agent must sign a contract amendment.
1.5 The Agent must sign Schedule 2.
1.6 The Agent must sign Schedule 2.1.
1.7 The Client must execute the Addendum.
1.8 The Client must sign a contract amendment request.

2. RIGHTS
2.1 If the Client signs Annex A, the Operator may grant access.
2.2 If the Client signs Annex B, the Agent may grant access.
2.3 If the Client signs a report on Annex A, the Agent may grant access.
2.4 If the Client signs Annex B under clause 1.2, the Agent may record consent.
2.5 If the Client signs Annex B under clause 1.1, the Operator may record consent.
"""
    )


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Must the Client sign Annex A?", ["1.1"]),
        ("Must the Client execute Annex A to this agreement?", ["1.1"]),
        ("Who must sign Annex B?", ["1.2"]),
        ("Who must sign the annex?", ["1.1", "1.2"]),
        ("Who must sign Annex A within 3 days?", []),
        ("Who must sign Annex D?", []),
        ("Who must sign Schedule 2?", ["1.5"]),
        ("Who must execute Schedule 2.1?", ["1.6"]),
        ("Who must sign Schedule 2.2?", []),
        ("Who must sign the Addendum?", ["1.7"]),
        ("Who must sign the contract amendment?", ["1.4"]),
        ("What if the Client fails to sign Annex B?", ["1.2"]),
        ("What if the Agent fails to sign the amendment?", ["1.4"]),
        ("What if the Client fails to sign the amendment?", []),
        ("Who may grant access if the Client signs Annex A?", ["2.1"]),
        ("Who may grant access when the Client has signed Annex B?", ["2.2"]),
        ("Can the Agent grant access if the Client signs Annex A?", []),
        ("Who may record consent if the Client signs Annex B under clause 1.2?", ["2.4"]),
        ("Who may record consent if the Client signs Annex A under clause 1.2?", []),
    ],
)
def test_document_identifier_is_part_of_the_act(attachments, question, expected):
    saved = _check(attachments, question, expected)
    assert not saved.clause


@pytest.mark.parametrize(
    ("question", "clause", "expected"),
    [
        ("Under clause 1.1, who must execute Annex A?", "1.1", ["1.1"]),
        ("Who must sign Annex A under clause 1.2?", "1.2", []),
        ("Who must sign the agreement under Annex A?", "Annex A", []),
        ("Who must sign the agreement in Schedule 2?", "Schedule 2", []),
    ],
)
def test_signed_document_and_location_are_independent(attachments, question, clause, expected):
    saved = _check(attachments, question, expected)
    assert saved.clause == clause


def test_speaker_remains_bound_to_the_signature_on_replay(events):
    graph, _ = events
    client = next(p for p in graph.nodes("party") if "Hazel" in p.label)
    question = "Who may suspend access if we fail to sign this Agreement?"
    saved = Query.from_json(read_question(graph, question, asked_by=client.id).to_json())
    answer = ask(graph, question, asked_by=client.id)
    assert find(graph, saved) == answer
    assert [m.quote.clause for m in answer.matches] == ["1.6"]


@pytest.mark.parametrize(
    "question",
    [
        "Must the Client sign Annex A and Annex B?",
        "Must the Client sign Annex A and B?",
        "Must the Client sign Annex A or B by Friday?",
        "Must the Client sign Annex A, B and C?",
        "Must the Client sign Annex A, Annex B or Annex C?",
        "Who must execute the agreement or the Addendum?",
        "Who may grant access if the Client signs Annex A or Annex B?",
        "What if the Client fails to sign the contract and the amendment?",
    ],
)
def test_a_second_document_cannot_be_silently_lost_or_treated_as_a_location(attachments, question):
    query = _check(attachments, question, [])
    assert query.refusal
    assert "one document at a time" in find(attachments[0], query).reason


def test_roman_and_nested_attachment_labels_survive_replay_and_passage_selection():
    terms = _build(
        """ACCESS AGREEMENT

This Agreement is between Selene Limited (the "Operator") and Hazel Limited (the "Client").

1. SIGNATURES
1.1 The Client must sign Schedule II within 7 days.
1.2 The Client must sign Schedule III within 7 days.
1.3 The Client must sign Annex 2(a)(ii) within 7 days.
1.4 The Client must sign Annex 2(a)(iii) within 7 days.
"""
    )
    for label, clause in [
        ("Schedule II", "1.1"),
        ("Schedule III", "1.2"),
        ("Annex 2(a)(ii)", "1.3"),
        ("Annex 2(a)(iii)", "1.4"),
    ]:
        _check(terms, f"Who must execute {label}?", [clause])
        _check(terms, f"What if the Client fails to sign {label}?", [clause])


@pytest.fixture(scope="module")
def competing():
    return _build(
        """SIGNING AGREEMENT

This Agreement is between Selene Limited (the "Operator") and Hazel Limited (the "Client").

1. SIGNATURES
1.1 The Client must sign Annex A or Annex B.
1.2 The Client must execute Schedule 1 or 2 within ten days.
1.3 The Client must sign Annex C and Annex D.
1.4 The Client must sign the Addendum.

2. RIGHTS
2.1 If the Client fails to sign Annex A or Annex B, the Operator may suspend work.
2.2 If the Client signs Annex A and Annex B, the Operator may grant access.
2.3 If the Client signs the Addendum, the Operator may record consent.
"""
    )


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Must the Client sign Annex A?", []),
        ("Must the Client sign Annex B?", []),
        ("Must the Client sign Schedule 1?", []),
        ("Who must execute Schedule 2?", []),
        ("What if the Client fails to sign Annex A?", []),
        ("Who may grant access if the Client signs Annex A?", []),
        ("Must the Client sign Annex C?", ["1.3"]),
        ("Must the Client sign the Addendum?", ["1.4"]),
        ("Who may record consent if the Client signs the Addendum?", ["2.3"]),
    ],
)
def test_a_choice_does_not_require_the_first_document_on_its_own(competing, question, expected):
    _check(competing, question, expected)
