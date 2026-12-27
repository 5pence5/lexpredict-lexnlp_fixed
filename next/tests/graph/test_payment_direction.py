# SPDX-License-Identifier: MIT
"""Read who pays whom for which item in direct questions."""

from dataclasses import replace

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
    read_question,
)

from .helpers import norm, party

_INTRO = """DISTRIBUTION AGREEMENT

This Agreement is between Orla Limited (the "Vendor"), Pike Limited (the "Buyer")
and Tor Limited (the "Agent").

1. PAYMENTS
"""


def _read(text):
    result = extract(_INTRO + text, locale="en")
    facts = facts_from_result(result)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    roles = {name: p.id for p in facts.parties for name in p.aliases}
    return graph, FactPicker(result), roles


@pytest.fixture(scope="module")
def terms():
    return _read(
        """1.1 The Vendor shall pay the Buyer a rebate.
1.2 The Buyer must submit a rebate request to receive payment.
1.3 The Buyer shall pay the Agent a rebate within 14 days.
1.4 The Buyer shall pay the Vendor a rebate processing fee.
1.5 The Buyer must pay a fee to the Agent for processing a rebate.
1.6 The Buyer shall pay a service fee to the Vendor.
1.7 The Buyer shall receive a rebate payment.
1.8 If the Buyer pays the Vendor a rebate, the Buyer may charge interest.
1.9 The Buyer shall file a claim to be paid a rebate.
1.10 The Vendor shall be paid a bonus by the Buyer.
"""
    )


@pytest.mark.parametrize(
    ("question", "payee", "clause"),
    [
        ("Must Pike pay a rebate?", None, "1.3"),
        ("Does the Buyer pay Tor a rebate?", "Agent", "1.3"),
        ("Does Pike have to pay the rebate to Tor?", "Agent", "1.3"),
        ("Can Pike pay the Agent the rebate within 14 days?", "Agent", "1.3"),
        ("Is Pike required to pay Orla a service fee?", "Vendor", "1.6"),
        ("Will the Buyer pay a bonus to the Vendor?", "Vendor", "1.10"),
    ],
)
def test_item_payer_and_payee_must_describe_the_same_payment(terms, question, payee, clause):
    graph, picker, roles = terms
    query = read_question(graph, question)
    assert query.party == roles["Buyer"]
    assert query.payee == roles.get(payee)
    assert query.action_verb == "pay"
    answer = ask(graph, question)
    assert answer == find(graph, query)
    (match,) = answer.matches
    (pick,) = picker.choose(question)
    assert match.quote.clause == pick.clause == clause


@pytest.mark.parametrize(
    "question",
    [
        "Must Pike pay Orla a rebate?",
        "Does Pike pay the rebate to Orla?",
        "Does the Buyer have to pay Tor a service fee?",
        "Can the Buyer pay the Agent the rebate within 7 days?",
        "Must Orla pay the Buyer a bonus?",
        "Can the Vendor pay a service fee to the Agent?",
        "Will the Agent pay a rebate?",
    ],
)
def test_a_request_a_related_fee_or_a_reversed_payment_cannot_answer(terms, question):
    graph, picker, _ = terms
    answer = ask(graph, question)
    assert not answer.matches
    assert not answer.unnamed
    assert answer == find(graph, answer.query)
    assert not picker.choose(question)


def test_the_asking_party_can_be_either_side_of_the_transfer(terms):
    graph, _, roles = terms
    question = "Must Pike pay us a rebate?"
    assert not ask(graph, question)
    sent = ask(graph, "Must we pay a rebate to Tor?", asked_by=roles["Buyer"])
    received = ask(graph, question, asked_by=roles["Agent"])
    assert sent == received
    assert not find(graph, replace(sent.query, payee=roles["Vendor"]))
    assert not ask(graph, question, asked_by=roles["Vendor"])


@pytest.mark.parametrize(
    "tail",
    ["Orla and Tor a rebate", "a rebate to Orla or Tor", "Orla a fee and Tor a rebate"],
)
def test_a_single_payee_cannot_answer_a_question_about_two(terms, tail):
    graph, picker, _ = terms
    question = f"Can Pike pay {tail}?"
    answer = ask(graph, question)
    assert answer.query.ambiguous_party
    assert not answer.matches
    assert not picker.choose(question)


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        ("Pike may pay Orla a rebate.", True),
        ("Pike shall not pay a rebate to Orla.", True),
        ("Pike shall pay Tor a fee and Orla a rebate.", True),
        ("Pike shall pay a fee to Tor and a rebate to Orla.", True),
        ("Pike shall make a payment of the rebate to Orla.", True),
        ("A rebate shall be paid by Pike to Orla.", True),
        ("Pike shall pay Orla a fee and Tor a rebate.", False),
        ("Pike shall pay a fee to Orla and a rebate to Tor.", False),
        ("Pike shall pay a rebate for delivery to Orla.", False),
        ("Pike shall pay a rebate to Orla's agent.", False),
        ("Pike shall be paid a rebate.", False),
        ("Pike shall pay a rebate.", False),
    ],
)
def test_direct_payment_can_be_permitted_or_prohibited_but_must_name_the_payee(rule, expected):
    graph, picker, _ = _read(rule)
    question = "Can Pike pay Orla a rebate?"
    assert bool(ask(graph, question)) is expected
    assert bool(picker.choose(question)) is expected


def test_a_supplied_bearer_of_a_right_to_be_paid_does_not_owe_the_payment():
    text = "Pike shall be paid a rebate. Orla shall pay Tor a rebate."
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(party(text, "p", "Pike"), party(text, "o", "Orla"), party(text, "t", "Tor")),
            norms=(
                norm(text, "right", "Pike shall be paid a rebate.", bearer="Pike"),
                norm(text, "other", "Orla shall pay Tor a rebate.", bearer="Orla"),
            ),
        )
    )
    assert not ask(graph, "Can Pike pay Orla a rebate?")
    assert not ask(graph, "Must Pike pay a rebate?")
    assert not ask(graph, "Can Orla pay Pike a rebate?")
    assert ask(graph, "Can Orla pay Tor a rebate?")
    assert ask(graph, "Does Pike get a rebate?")


@pytest.mark.parametrize(
    ("rule", "item"),
    [
        ("Orla shall be paid a rebate by Pike.", "a rebate"),
        ("A rebate of $50.00 shall be paid to Orla by Pike.", "a rebate"),
        ("A rebate shall be paid by Pike to Orla.", "a rebate"),
        ("The Vendor shall be given a rebate by the Buyer.", "a rebate"),
        ("If Tor signs the deed, Orla shall be granted a rebate by Pike.", "a rebate"),
        ("Orla must be sent the report by Pike.", "the report"),
        ("The report must be sent by Pike to the Vendor.", "the report"),
        ("Orla shall be provided with the report by Pike.", "the report"),
        ("Orla shall be given notice of the claim by Pike.", "notice"),
    ],
)
def test_a_passive_transfer_keeps_the_sender_distinct_from_the_recipient(rule, item):
    graph, picker, _ = _read(rule)
    for source in ("", " from Pike"):
        question = f"Does Orla get {item}{source}?"
        answer = ask(graph, question)
        assert answer == find(graph, answer.query)
        (match,) = answer.matches
        assert match.who == ("Pike Limited",)
        assert match.quote.text in rule
        assert picker.choose(question)
    for other in (
        f"Does Pike receive {item}?",
        f"Does Orla receive {item} from Tor?",
        f"Does Tor receive {item} from Pike?",
    ):
        assert not ask(graph, other)
        assert not picker.choose(other)


@pytest.mark.parametrize(
    "rule",
    [
        "Pike shall pay Tor a fee and Orla a rebate.",
        "Pike shall pay the Agent royalties and the Vendor a rebate.",
        "Pike must make a payment of the rebate to Orla.",
        "Pike shall pay the rebate in two instalments to Orla.",
    ],
)
def test_both_directions_find_the_same_item_even_with_another_recipient(rule):
    graph, picker, _ = _read(rule)
    payment = "Can Pike pay Orla a rebate?"
    receipt = "Does Orla get a rebate from Pike?"
    (paid,) = ask(graph, payment).matches
    (got,) = ask(graph, receipt).matches
    assert paid.duty == got.duty
    assert picker.choose(payment) == picker.choose(receipt)
    assert not ask(graph, "Does Tor receive a rebate?")
    assert not ask(graph, "Does Orla get a fee?")


@pytest.mark.parametrize(
    "rule",
    [
        "Pike shall pay Orla Services a rebate.",
        "Pike shall pay Orla Services Limited a rebate.",
        "Pike must pay a rebate to Orla Services.",
        "Pike shall pay Orla's agent a rebate.",
    ],
)
def test_a_partial_name_or_a_possessive_cannot_bind_the_recipient(rule):
    graph, picker, _ = _read(rule)
    for question in ("Can Pike pay Orla a rebate?", "Does Orla get a rebate from Pike?"):
        assert not ask(graph, question)
        assert not picker.choose(question)


@pytest.mark.parametrize(
    "modifier",
    ["approved", "after completion", "for services", "of the amount billed"],
)
def test_the_party_in_another_action_is_neither_payer_nor_recipient(modifier):
    graph, picker, _ = _read(f"Orla shall be paid a rebate {modifier} by Pike.")
    for question in (
        "Can Pike pay Orla a rebate?",
        "Does Pike receive a rebate?",
        "Does Orla receive a rebate from Pike?",
    ):
        assert not ask(graph, question)
        assert not picker.choose(question)
