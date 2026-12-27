# SPDX-License-Identifier: MIT
"""A substitute payer covers the debt. A default can trigger other payments too."""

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

_TERMS = """BUILDING AGREEMENT

This Agreement is between Inti Limited (the "Builder"), Fawn Limited (the "Owner"),
Leto Limited (the "Surety"), Eris Limited (the "Fund") and Oriel Limited (the "Engineer").

1. PAYMENTS
1.1 The Builder shall pay the Owner compensation within 15 days.
1.2 If the Builder fails to pay any sum due to the Owner under this Agreement,
the Surety shall pay that sum within 7 days after written demand.
1.3 If the Builder cannot pay the Engineer, the Fund shall pay the Engineer
the unpaid balance within 21 days of demand.
1.4 If the Builder fails to pay the Owner, the Fund shall pay the Owner legal costs.
1.5 If the Builder fails to pay the Owner, the Builder shall pay the outstanding amount.
1.6 If the Builder fails to pay the Owner, the Engineer may pay the outstanding debt.
1.7 If the Builder fails to pay the Owner, the Fund shall pay that amount to the Engineer.
1.8 If the Builder fails to send notice, the Fund shall pay the Owner damages.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_TERMS, locale="en")
    graph = ContractGraph.from_json(build_graph(facts_from_result(result)).to_json())
    ids = {n.label.split()[0]: n.id for n in graph.nodes("party")}
    return graph, FactPicker(result), ids


def _answer(terms, question, speaker=None):
    graph, picker, ids = terms
    caller = ids[speaker] if speaker else None
    answer = ask(graph, question, asked_by=caller)
    saved = Query.from_json(read_question(graph, question, asked_by=caller).to_json())
    assert answer == find(graph, saved)
    if not caller:
        assert [p.clause for p in picker.choose(question)] == [
            m.quote.clause for m in answer.matches
        ]
    return answer


@pytest.mark.parametrize(
    "question",
    [
        "Who picks up the bill if Inti cannot pay Fawn?",
        "Which firm covers the outstanding balance if the Builder cannot pay the Owner?",
        "If the Builder fails to pay Fawn, who picks up the tab and how soon?",
        "Which party has to step in and pay if Inti can't pay Fawn?",
        "Under clause 1.2, who pays instead if Inti is unable to pay the Owner?",
    ],
)
def test_only_a_separate_payer_of_the_original_debt_answers(terms, question):
    graph, _, ids = terms
    answer = _answer(terms, question)
    (payment,) = answer.matches
    assert payment.who == ("Leto Limited",)
    assert payment.kind == "obligation"
    assert payment.quote.clause == "1.2"
    assert "7 days" in payment.deadlines[0].text
    assert not find(graph, replace(answer.query, within=Length(6, "day")))
    assert not find(graph, replace(answer.query, party=ids["Eris"]))
    assert not find(graph, replace(answer.query, clause="1.3"))
    edited = ContractGraph.from_json(graph.to_json())
    edited.drop_edges(payment.duty, "bound")
    assert not find(edited, answer.query)


def test_caller_selects_the_debt_and_its_time_for_payment(terms):
    question = "Which company picks up the bill if Inti can't pay us, and how quickly?"
    missing = _answer(terms, question)
    assert not missing
    assert missing.query.ambiguous_party == "us"
    assert not _answer(terms, question, "Leto")
    owner = _answer(terms, question, "Fawn")
    engineer = _answer(terms, question, "Oriel")
    assert [m.quote.clause for m in owner.matches] == ["1.2"]
    assert [m.quote.clause for m in engineer.matches] == ["1.3"]
    assert "21 days" in engineer.matches[0].deadlines[0].text
    assert [
        m.quote.clause for m in _answer(terms, "Who pays instead if Inti cannot pay?").matches
    ] == ["1.2", "1.3"]


@pytest.mark.parametrize(
    "question",
    [
        "Who picks up the tab if Inti fails to send notice?",
        "Who covers the debt if Inti pays Fawn?",
        "Who picks up the bill if Inti does not fail to pay Fawn?",
        "Who pays instead if Inti fails to pay Eris?",
        "Who pays instead if we cannot pay Fawn?",
        "Who pays instead if Frost cannot pay Fawn?",
        "Who picks up the bill within 6 days if Inti cannot pay Fawn?",
        "Who picks up the bill if Inti cannot pay Fawn within 7 days?",
    ],
)
def test_other_events_parties_and_deadlines_do_not_satisfy_the_request(terms, question):
    assert not _answer(terms, question)


@pytest.mark.parametrize("destination", ["to Fawn", "to Oriel", "to Frost", "to Fawn and Oriel"])
def test_a_recipient_after_the_deadline_is_still_checked(destination):
    event = "If Inti fails to pay Fawn"
    act = "pay that amount"
    quote = f"{event}, Leto shall {act} within 7 days {destination}."
    text = "Inti, Fawn, Leto and Oriel agree. " + quote
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=tuple(party(text, p.lower(), p) for p in ("Inti", "Fawn", "Leto", "Oriel")),
            norms=(norm(text, "debt", quote, bearer="Leto", action=act, conditions=(event,)),),
        )
    )
    answer = ask(graph, "Who picks up the bill if Inti cannot pay Fawn?")
    assert bool(answer) == (destination == "to Fawn")
