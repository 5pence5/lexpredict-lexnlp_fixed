# SPDX-License-Identifier: MIT
"""Identify payments in contracts that also require correspondence about invoices."""

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    FactPicker,
    Facts,
    ask,
    build_graph,
    facts_from_result,
    find,
)

from .helpers import norm

_PARTIES = """PAYMENT TERMS

This Agreement is between Orla Limited (the "Buyer") and Pike Limited (the "Seller").

"""

_TERMS = (
    _PARTIES
    + """1. PAYMENTS
1.1 The Buyer shall pay each valid invoice within 20 days of receipt.
1.2 The Buyer shall settle each bill within ten days.
1.3 The Buyer shall remit $70 to the Seller.
1.4 The Buyer shall remit to the Seller the balance.
1.5 The Buyer shall give the Seller a payment of $60.
1.6 The Buyer shall send payment to the Seller.
1.7 The Buyer shall make a payment to the Seller.

2. OTHER ACTIONS
2.1 The Buyer shall remit the invoice to the Seller.
2.2 The Buyer shall keep copies of all invoices.
2.3 The Buyer shall dispute incorrect invoices within seven days.
2.4 The Buyer shall settle the invoice dispute by arbitration.
2.5 The Buyer shall provide the Seller with payment instructions.
2.6 The Buyer shall issue the Seller a payment schedule.
2.7 The Buyer shall notify the Seller of any late payment.
2.8 The Buyer shall submit proof of payment to the Seller.
2.9 The Buyer shall remit a payment request to the Seller.
2.10 The Buyer shall pay attention to the Seller.
2.11 The Buyer shall notify the Seller if the Seller fails to pay an invoice.
"""
)


def _read(text):
    result = extract(text, locale="en")
    graph = build_graph(facts_from_result(result))
    return ContractGraph.from_json(graph.to_json()), FactPicker(result)


@pytest.fixture(scope="module")
def terms():
    return _read(_TERMS)


@pytest.mark.parametrize(
    ("question", "clauses"),
    [
        ("What must the Buyer pay?", ["1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7"]),
        ("Which payments are due?", ["1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7"]),
        ("Which bills must the Buyer settle?", ["1.1", "1.2"]),
        ("When must the Buyer pay an invoice?", ["1.1", "1.2"]),
        ("Who must settle each invoice?", ["1.1", "1.2"]),
        ("How much must the Buyer pay the Seller?", ["1.3", "1.4", "1.5", "1.6", "1.7"]),
        ("How much must the Seller pay the Buyer?", []),
        ("What must the Seller pay?", []),
    ],
)
def test_require_a_financial_action_and_the_requested_recipient(terms, question, clauses):
    graph, picker = terms
    answer = ask(graph, question)
    assert [m.quote.clause for m in answer.matches] == clauses
    assert [m.quote.clause for m in find(graph, answer.query).matches] == clauses
    found = picker.choose(question, most=20)
    assert [p.clause for p in found] == clauses
    assert all(p.text == _TERMS[p.start : p.end] for p in found)


def test_remitting_a_document_remains_searchable_in_its_own_right(terms):
    graph, picker = terms
    question = "What must the Buyer remit?"
    expected = {"1.3", "1.4", "2.1", "2.9"}
    assert {m.quote.clause for m in ask(graph, question).matches} == expected
    assert {p.clause for p in picker.choose(question)} == expected


@pytest.mark.parametrize(
    "action",
    [
        "remit the invoice to the Seller",
        "send a payment notice to the Seller",
        "issue a pay slip to the Seller",
        "settle the dispute about the bill",
        "pay regard to the Seller",
    ],
)
def test_a_document_or_dispute_alone_does_not_answer_a_payment_question(action):
    graph, picker = _read(_PARTIES + f"The Buyer shall {action}.")
    for question in (
        "Which payments are due?",
        "What must the Buyer pay?",
        "How much must the Buyer pay the Seller?",
    ):
        assert not ask(graph, question).matches
        assert not picker.choose(question)


def test_a_passive_invoice_keeps_the_item_that_must_be_paid():
    text = "Invoices shall be paid within thirty days of receipt."
    graph = build_graph(
        Facts(doc="terms", text=text, norms=(norm(text, "fee", text, action="paid"),))
    )
    (payment,) = ask(graph, "When must we pay an invoice?").matches
    assert payment.quote.text == text
