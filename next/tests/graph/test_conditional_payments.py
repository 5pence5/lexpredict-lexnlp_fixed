# SPDX-License-Identifier: MIT
"""A recipient in a payment condition can differ from the party owed the result."""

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

_TERMS = """FINANCE AGREEMENT

This Agreement is between Fen Limited (the "Borrower"), Aero Limited (the "Lender"),
Boron Limited (the "Guarantor"), Luma Limited (the "Insurer") and Kestrel Limited (the "Agent").

1. PAYMENTS
1.1 The Borrower shall pay the Lender the service fee within 10 days.
1.2 The Borrower shall pay the Agent the handling charge within 15 days.
1.3 If the Borrower fails to pay the Lender, the Guarantor shall pay the Lender
that amount within 7 days after demand.
1.4 If the Borrower fails to pay the Agent, the Insurer shall pay the Agent
the unpaid amount within 21 days after demand.
1.5 If the Borrower fails to pay the Agent after notifying the Lender,
the Guarantor shall pay the Borrower a rebate within 4 days.
1.6 If the Borrower pays the Lender, the Insurer shall pay the Lender a bonus.
1.7 If the Borrower pays the Agent, the Agent shall pay the Borrower a rebate.
1.8 If the Borrower pays the Lender late, the Lender may suspend service.
1.9 If the Borrower fails to pay an invoice received from the Lender,
the Guarantor shall pay an administrative charge.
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
    if not speaker:
        assert [p.clause for p in picker.choose(question)] == [
            m.quote.clause for m in answer.matches
        ]
    return answer


@pytest.mark.parametrize("who", ["me", "us"])
@pytest.mark.parametrize("failure", ["cannot", "can't", "fails to", "does not"])
def test_the_event_recipient_depends_on_the_speaker(terms, who, failure):
    question = f"Who must pay if the Borrower {failure} pay {who}?"
    missing = _answer(terms, question)
    assert not missing
    assert missing.query.ambiguous_party == who
    assert not _answer(terms, question, "Boron")
    lender = _answer(terms, question, "Aero")
    assert [m.quote.clause for m in lender.matches] == ["1.3"]
    agent = _answer(terms, question, "Kestrel")
    assert [m.quote.clause for m in agent.matches] == ["1.4", "1.5"]
    # In 1.5 the Agent is owed the missing payment and the Borrower receives the rebate.
    directed = f"Who must pay {who} if the Borrower {failure} pay {who}?"
    assert [m.quote.clause for m in _answer(terms, directed, "Kestrel").matches] == ["1.4"]


@pytest.mark.parametrize(
    "question",
    [
        "Who must pay if Fen fails to pay Aero?",
        "If Fen cannot pay Aero, who must pay?",
        "When must the Guarantor pay if the Borrower fails to pay the Lender?",
    ],
)
def test_another_mention_cannot_substitute_for_the_named_payee(terms, question):
    graph, _, ids = terms
    answer = _answer(terms, question)
    (payment,) = answer.matches
    assert payment.quote.clause == "1.3"
    assert payment.who == ("Boron Limited",)
    assert not find(graph, replace(answer.query, within=Length(6, "day")))
    assert not find(graph, replace(answer.query, clause="1.5"))
    assert not find(graph, replace(answer.query, party=ids["Luma"]))


@pytest.mark.parametrize("lead", ["What happens", "What follows", "What"])
@pytest.mark.parametrize("verb", ["pays", "has paid"])
def test_an_affirmative_payment_is_not_a_default(terms, lead, verb):
    answer = _answer(terms, f"{lead} if Fen {verb} Aero?")
    assert not answer.query.consequences
    (positive,) = answer.matches
    assert positive.quote.clause == "1.6"
    assert not positive.consequences
    own = _answer(terms, f"{lead} if Fen {verb} us?", "Kestrel")
    assert [m.quote.clause for m in own.matches] == ["1.7"]
    assert not _answer(terms, f"{lead} if Fen {verb} Boron?")


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("Who must pay if Fen does not pay Aero?", ["missed", "due"]),
        ("Who must pay if Fen has failed to pay us?", ["missed", "due"]),
        ("What if Fen pays Aero?", ["paid"]),
        ("What follows if Fen pays?", ["paid"]),
    ],
)
def test_reporting_or_requesting_a_payment_is_not_making_it(question, wanted):
    events = {
        "paid": "Fen pays Aero",
        "missed": "Fen has failed to pay Aero",
        "due": "Fen does not pay the amount due to Aero",
        "late": "Fen pays Aero after the due date",
        "report": "Fen reports that Kestrel cannot pay Aero",
        "claim": "Fen says Kestrel pays Aero",
        "request": "Fen fails to ask Kestrel to pay Aero",
        "instruct": "Fen tells Kestrel to pay Aero",
        "promise": "Fen undertakes to pay Aero",
        "opposite": "Fen is not paid by Aero",
        "modifier": "Fen fails to pay the Aero invoice",
        "notice": "Fen fails to pay Kestrel after notifying Aero",
    }
    text = "Fen, Aero, Kestrel and Boron agree. "
    duties = []
    for key, event in events.items():
        quote = f"If {event}, Boron must pay the fee."
        text += quote + " "
        duties.append(
            norm(
                text, key, quote, bearer="Boron", action="pay the fee", conditions=(f"If {event}",)
            )
        )
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            norms=tuple(duties),
            parties=tuple(
                party(text, key.lower(), key) for key in ("Fen", "Aero", "Kestrel", "Boron")
            ),
        )
    )
    answer = ask(graph, question, asked_by="aero")
    assert [m.duty for m in answer.matches] == wanted
    assert answer == find(graph, Query.from_json(answer.query.to_json()))
