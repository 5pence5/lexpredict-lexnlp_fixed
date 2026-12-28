# SPDX-License-Identifier: MIT
"""Keep the event that starts a period on the deadline that meets the limit."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    FactPicker,
    Length,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

_TERMS = """SERVICE AGREEMENT

This Agreement is between Vale Limited (the "Client"), Saffron Limited (the "Provider"),
Sable Limited (the "Agent") and Tern Limited (the "Trustee").

1. CHARGES
1.1 The Client must pay the service fee within 5 days of delivery.
1.2 The Client must pay the service fee within 10 days after termination.
1.3 The Client must pay the termination fee within 3 days of delivery.
1.4 The Client must pay the delivery fee within 3 days of termination.
1.5 The Client must pay the handling fee within 5 days.
1.6 The Client must pay the service fee within 7 days after receipt of the invoice.
1.7 The Client must pay the service fee within 7 days after receipt of notice.
1.8 The Client must return the deposit within 2 days after termination.
1.9 If the Client terminates the agreement, the Agent must pay the fee within 5 days of delivery.

2. DECISIONS
2.1 The Provider must release the records within 7 days of approval by the Agent.
2.2 The Provider must release the records within 7 days of approval by the Trustee.
2.3 The Provider must release the records within 7 days of notice from the Trustee.
2.4 The Provider must release the records within 7 days of notice to the Trustee.
2.5 The Trustee must send the logs within 3 days of delivery by the Provider to the Agent.
2.6 The Trustee must send the logs within 3 days of delivery by the Agent to the Provider.
2.7 The Trustee must send the logs within 3 days of signing Annex A.
2.8 The Trustee must send the logs within 3 days of signing Annex B.
2.9 The Trustee must send the logs within 3 days of signing the agreement.
"""


def _build(text):
    result = extract(text, locale="en")
    graph = ContractGraph.from_json(build_graph(facts_from_result(result)).to_json())
    return graph, FactPicker(result)


@pytest.fixture(scope="module")
def terms():
    return _build(_TERMS)


def _check(pair, question, expected):
    graph, picker = pair
    answer = ask(graph, question)
    saved = Query.from_json(read_question(graph, question).to_json())
    assert find(graph, saved) == find(graph, answer.query) == answer
    assert [m.quote.clause for m in answer.matches] == expected
    assert [p.clause for p in picker.choose(question, most=20)] == expected
    return saved


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What must the Client do within 7 days of delivery?", ["1.1", "1.3"]),
        ("Who must pay within 5 days of delivery?", ["1.1", "1.3", "1.9"]),
        ("Must the Client pay within 3 days after termination?", ["1.4"]),
        ("Must the Client pay the service fee within 7 days after termination?", []),
        ("What must the Client pay within 7 days following receipt of notice?", ["1.7"]),
        ("Who must pay within 7 days of receiving the invoice?", ["1.6"]),
        ("Must the Client pay the handling fee within 5 days of delivery?", []),
        ("What must the Agent do within 7 days of termination?", []),
        ("Who must pay within 7 days after the agreement ends?", ["1.4"]),
        ("What must the Client do in the ten days after termination?", ["1.2", "1.4", "1.8"]),
        ("What must the Client do within a week of acceptance?", []),
        ("Under clause 1.3, who must pay within 7 days of termination?", []),
        ("Under clause 1.4, who must pay within 7 days of termination?", ["1.4"]),
    ],
)
def test_event_words_cannot_come_from_the_action_or_an_unrelated_condition(
    terms, question, expected
):
    saved = _check(terms, question, expected)
    assert saved.condition
    assert question not in repr(saved)


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ("approval by the Agent", ["2.1"]),
        ("the Agent's approval", ["2.1"]),
        ("approval by the Trustee", ["2.2"]),
        ("approval by the Client", []),
        ("notice from the Trustee", ["2.3"]),
        ("notice to the Trustee", ["2.4"]),
        ("delivery by the Agent to the Provider", ["2.6"]),
        ("delivery by the Provider to the Agent", ["2.5"]),
        ("signing Annex A", ["2.7"]),
        ("signing Annex B", ["2.8"]),
        ("signing Annex C", []),
        ("execution of the agreement", ["2.9"]),
    ],
)
def test_event_participants_and_documents_are_part_of_the_limit(terms, event, expected):
    command = (
        "Who must send the logs"
        if event.startswith(("signing", "execution", "delivery"))
        else "What must the Provider do"
    )
    _check(terms, f"{command} within 7 days of {event}?", expected)


def test_replay_can_narrow_the_actor_location_or_limit_without_losing_the_event(terms):
    graph, _ = terms
    saved = read_question(graph, "Who must pay within 10 days after termination?")
    assert [m.quote.clause for m in find(graph, saved).matches] == ["1.2", "1.4"]
    assert [m.quote.clause for m in find(graph, replace(saved, strict_within=True)).matches] == [
        "1.4"
    ]
    assert not find(graph, replace(saved, within=Length(2, "day"))).matches
    assert not find(graph, replace(saved, clause="1.3")).matches
    agent = next(n.id for n in graph.nodes("party") if "Sable" in n.label)
    assert not find(graph, replace(saved, party=agent)).matches


def test_ordinary_duration_queries_keep_their_existing_meaning(terms):
    graph, _ = terms
    saved = read_question(graph, "What must the Client do within 3 days?")
    assert saved.condition is None
    assert [m.quote.clause for m in find(graph, saved).matches] == ["1.3", "1.4", "1.8"]


@pytest.mark.parametrize(
    ("event", "days", "row"),
    [
        ("delivery", 7, "$100 within 5 days of delivery"),
        ("delivery", 30, "$100 within 5 days of delivery"),
        ("acceptance", 7, ""),
        ("acceptance", 30, "$450 within 15 days of acceptance"),
        ("termination", 30, ""),
    ],
)
def test_only_the_matching_instalment_is_selected_in_an_excerpt(event, days, row):
    text = (
        "Total fee: $550. Payment schedule: The Buyer shall pay the Seller as follows: "
        "$100 within 5 days of delivery; $450 within 15 days of acceptance."
    )
    graph, picker = _build(text)
    question = f"Which payments are due within {days} days of {event}?"
    answer = ask(graph, question)
    assert find(graph, Query.from_json(answer.query.to_json())) == answer
    assert bool(answer.matches) == bool(row)
    assert bool(picker.choose(question)) == bool(row)
    if row:
        (match,) = answer.matches
        assert [i.text for i in match.matched_instalments] == [row]
        assert [i.text for i in match.amounts] == [text]
        assert len(match.deadlines) == 2


@pytest.mark.parametrize(
    "suffix",
    [
        "after",
        "of?",
        "of approval by",
        "after they receive an invoice",
        "of delivery or termination",
        "before delivery",
        "prior to delivery",
        "of delivery, unless waived",
        "of delivery or within 5 days of termination",
        "within 8 days after receipt",
        "of not receiving the invoice",
        "after the Client fails to deliver",
        "of failure to deliver",
    ],
)
def test_unsupported_or_incomplete_events_do_not_broaden_the_answer(terms, suffix):
    _check(terms, f"What must the Client do within 7 days {suffix}", [])


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ("our approval", "2.2"),
        ("notice from us", "2.3"),
        ("notice to us", "2.4"),
    ],
)
def test_our_role_in_an_event_survives_replay(terms, event, expected):
    graph, _ = terms
    trustee = next(n.id for n in graph.nodes("party") if "Tern" in n.label)
    question = f"What must the Provider do within 7 days of {event}?"
    _check(terms, question, [])
    answer = ask(graph, question, asked_by=trustee)
    saved = Query.from_json(read_question(graph, question, asked_by=trustee).to_json())
    assert answer == find(graph, saved)
    assert [m.quote.clause for m in answer.matches] == [expected]


@pytest.fixture(scope="module")
def decisions():
    return _build(
        _TERMS.partition("1. CHARGES")[0]
        + """1. INSTRUCTIONS
1.1 The Client must pay the fee within 5 days of receipt of the agreement.
1.2 The Client must pay the fee within 5 days of receipt of the invoice.
1.3 The Client must not pay the fee within 5 days of delivery.
1.4 The Client must pay the fee within 5 days of delivery.
1.5 The Client must pay the fee within 5 days after the Trustee approves the Agent.
1.6 The Client must pay the fee within 5 days after the Agent approves the Trustee.
1.7 The Client must pay the fee within 5 days after the Provider signs Annex A.
1.8 The Client must pay the fee within 5 days of termination of the licence.
1.9 The Client must pay the fee within 5 days of termination of the agreement.
1.10 When the agreement ends, the Client must pay the service fee within 5 days.
1.11 The Client must pay the fee within 5 days of signing the agreement under clause 12.1.
1.12 The Client must pay the fee within 5 days of signing the agreement under clause 12.2.
1.13 The Client must pay the fee within 5 days of signing the agreement.
"""
    )


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ("receipt of the contract", ["1.1"]),
        ("receiving the invoice", ["1.2"]),
        ("the Trustee approves the Agent", ["1.5"]),
        ("the Agent is approved by the Trustee", ["1.5"]),
        ("approval by the Agent", ["1.6"]),
        ("the Agent approves the Trustee", ["1.6"]),
        ("the Provider signs Annex A", ["1.7"]),
        ("signing Annex A by the Provider", ["1.7"]),
        ("signing Annex B by the Provider", []),
        ("signing Annex A by the Trustee", []),
        ("termination of the licence", ["1.8"]),
        ("the agreement ends", ["1.9", "1.10"]),
        ("execution of the contract under clause 12.1", ["1.11"]),
        ("execution of the contract under section 12.2", ["1.12"]),
        ("execution of the contract under clause 12.3", []),
        ("signing the agreement with another party", []),
    ],
)
def test_the_trigger_keeps_its_own_subject_object_and_reference(decisions, event, expected):
    _check(decisions, f"Who must pay within 5 days after {event}?", expected)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Must the Client pay within 5 days of delivery?", ["1.4"]),
        ("Must the Client not pay within 5 days of delivery?", ["1.3"]),
        ("Who must not pay within 5 days of delivery?", ["1.3"]),
        ("Is the Client not required to pay within 5 days of delivery?", []),
    ],
)
def test_an_act_a_ban_and_an_exemption_stay_separate(decisions, question, expected):
    _check(decisions, question, expected)


def test_excerpt_needs_the_actor_and_the_event_on_the_same_duty():
    text = (
        "The Buyer shall pay the invoice within 5 days of delivery. "
        "The Seller shall pay the invoice within 5 days of termination."
    )
    graph, picker = _build(text)
    question = "Must the Buyer pay within 5 days of termination?"
    assert not ask(graph, question).matches
    assert not picker.choose(question)
    (pick,) = picker.choose("Must the Seller pay within 5 days of termination?")
    assert "The Seller shall pay" in pick.text


@pytest.fixture(scope="module")
def transfers():
    events = (
        "of approval by the Trustee's lawyer",
        "of the Trustee's manager's approval",
        "after the Trustee refuses approval",
        "after the Trustee requests approval",
        "of receipt of the Trustee's approval",
        "of a notice about approval by the Trustee",
        "after the Trustee declines approval",
        "of approval by the Trustee or the Agent",
        "after the Trustee does not approve",
    )
    others = "".join(
        f"1.{i} The Client must send the records to the Agent within 5 days {event}.\n"
        for i, event in enumerate(events, start=4)
    )
    return _build(
        _TERMS.partition("1. CHARGES")[0]
        + """1. ORDERS
1.1 The Client must send the records to the Agent within 5 days of approval by the Trustee.
1.2 The Client must send the records to the Trustee within 5 days of approval by the Agent.
1.3 The Provider must send the records to the Agent within 5 days of approval by the Trustee.
"""
        + others
    )


@pytest.mark.parametrize(
    ("command", "approver", "expected"),
    [
        ("Who must send the records", "Trustee", ["1.1", "1.3"]),
        ("Who must send the records", "Agent", ["1.2"]),
        ("Must the Client send the records to the Agent", "Trustee", ["1.1"]),
        ("Must the Client send the records to the Agent", "Agent", []),
        ("Does the Agent get the records from the Client", "Trustee", ["1.1"]),
        ("Does the Agent receive the records from the Provider", "Trustee", ["1.3"]),
        ("Does the Agent receive the records from the Client", "Agent", []),
        ("Does the Trustee receive the records from the Client", "Agent", ["1.2"]),
    ],
)
def test_sender_recipient_and_approver_have_separate_roles(transfers, command, approver, expected):
    _check(transfers, f"{command} within 7 days of approval by the {approver}?", expected)
