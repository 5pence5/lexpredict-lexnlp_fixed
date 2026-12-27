# SPDX-License-Identifier: MIT
"""Keep both parties and the item in a question about when or who pays."""

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    FactPicker,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

_TERMS = """PURCHASE AGREEMENT

This Agreement is between Manta Limited (the "Vendor"), Lark Limited (the "Buyer")
and Wren Limited (the "Agent").

1. CHARGES
1.1 The Buyer shall pay the Vendor a rebate of $20 within 10 days.
1.2 The Buyer shall pay the Agent a rebate of $40 within 30 days.
1.3 The Agent shall pay the Vendor a rebate of $30 within 15 days.
1.4 The Vendor shall pay the Buyer a rebate of $10 within 7 days.
1.5 The Buyer shall not pay the Agent a rebate in advance.
1.6 The Vendor may pay the Buyer a rebate for early delivery.
1.7 The Agent shall pay a rebate processing fee to the Buyer.
1.8 The Buyer shall file a request to receive a rebate payment.
1.9 The Agent shall receive a rebate from the Vendor.
1.10 If the Agent approves the invoice, the Buyer shall pay the Vendor a bonus within 21 days.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_TERMS, locale="en")
    facts = facts_from_result(result)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    roles = {name: p.id for p in facts.parties for name in p.aliases}
    return graph, FactPicker(result), roles


@pytest.mark.parametrize(
    ("question", "payer", "recipient", "clauses"),
    [
        ("When must Lark pay Manta a rebate?", "Buyer", "Vendor", ["1.1"]),
        ("How soon must the Buyer pay a rebate to Wren?", "Buyer", "Agent", ["1.2"]),
        ("When is Wren required to pay Manta a rebate?", "Agent", "Vendor", ["1.3"]),
        ("When does Manta have to pay Lark a rebate?", "Vendor", "Buyer", ["1.4"]),
        ("How much must Lark pay Wren as a rebate?", "Buyer", "Agent", ["1.2"]),
        ("Who pays Manta a rebate?", None, "Vendor", ["1.1", "1.3"]),
        ("Who has to pay a rebate to the Agent?", None, "Agent", ["1.2"]),
        ("Who must pay Manta a rebate within 12 days?", None, "Vendor", ["1.1"]),
        ("To whom must Lark pay a rebate?", "Buyer", None, ["1.1", "1.2"]),
        ("What rebates must Lark pay?", "Buyer", None, ["1.1", "1.2"]),
        ("Under clause 1.1, what rebates must Lark pay?", "Buyer", None, ["1.1"]),
        ("By when must Wren pay Lark a rebate?", "Agent", "Buyer", []),
        ("When must Manta pay Wren a rebate?", "Vendor", "Agent", []),
        ("Under clause 1.1, must Lark pay Wren a rebate?", "Buyer", "Agent", []),
    ],
)
def test_open_payment_checks_the_item_and_both_roles(terms, question, payer, recipient, clauses):
    graph, picker, roles = terms
    query = read_question(graph, question)
    assert query.party == roles.get(payer)
    assert query.payee == roles.get(recipient)
    assert query.action_verb == "pay"
    answer = ask(graph, question)
    assert answer == find(graph, query)
    assert [m.quote.clause for m in answer.matches] == clauses
    assert [p.clause for p in picker.choose(question)] == clauses


@pytest.mark.parametrize(
    ("question", "clauses"),
    [
        ("When does Manta get a rebate from Lark?", ["1.1"]),
        ("How soon does the Agent get a rebate from Lark?", ["1.2"]),
        ("When will the Vendor receive a rebate?", ["1.1", "1.3"]),
        ("When does Wren get a rebate from Manta?", ["1.9"]),
        ("In clause 1.1 does Wren get a rebate from Lark?", []),
        ("When does Wren get a rebate from Lark within 10 days?", []),
        ("When does the Buyer receive a rebate from Wren?", []),
    ],
)
def test_time_questions_check_receipt_and_source(terms, question, clauses):
    graph, picker, _ = terms
    query = read_question(graph, question)
    assert query.receipt
    answer = ask(graph, question)
    assert answer == find(graph, query)
    assert [m.quote.clause for m in answer.matches] == clauses
    assert [p.clause for p in picker.choose(question)] == clauses


@pytest.mark.parametrize(
    ("question", "role"),
    [
        ("How soon must we pay Manta a rebate?", "Buyer"),
        ("When must Lark pay me a rebate?", "Vendor"),
        ("When will I receive a rebate from Lark?", "Vendor"),
        ("When does Manta get a rebate from us?", "Buyer"),
    ],
)
def test_resolve_the_asking_party_before_returning_a_transfer(terms, question, role):
    graph, picker, roles = terms
    query = read_question(graph, question, asked_by=roles[role])
    (matched,) = find(graph, query).matches
    assert matched.quote.clause == "1.1"
    assert not ask(graph, question)
    assert not find(graph, read_question(graph, question))
    assert not picker.choose(question)


@pytest.mark.parametrize(
    ("question", "clauses"),
    [
        ("When must Lark pay Manta a bonus if Wren approves the invoice?", ["1.10"]),
        ("When does Manta get a bonus from Lark if Wren approves the invoice?", ["1.10"]),
        ("When must Lark pay Manta a rebate if Wren approves the invoice?", []),
        ("When does Manta get a bonus from Lark if the Buyer approves the invoice?", []),
        ("When does Manta get a bonus from Lark if Wren rejects the invoice?", []),
    ],
)
def test_interrogative_when_preserves_a_later_trigger(terms, question, clauses):
    graph, picker, _ = terms
    query = read_question(graph, question)
    assert query.condition
    answer = ask(graph, question)
    assert answer == find(graph, query)
    assert [m.quote.clause for m in answer.matches] == clauses
    assert [p.clause for p in picker.choose(question)] == clauses
