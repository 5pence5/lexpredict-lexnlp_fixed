# SPDX-License-Identifier: MIT
"""A right to charge a fee and a right to receive one are different actions."""

from dataclasses import asdict, replace

import pytest

from lexnext import extract
from lexnext.graph import (
    FactPicker,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

_TEXT = """SUPPLY AGREEMENT

This Agreement is between Orla Limited (the "Vendor"), Pike Limited (the "Buyer")
and Tor Limited (the "Agent").

1. BENEFITS
1.1 The Vendor shall pay the Buyer a rebate within 14 days.
1.2 The Agent shall pay a bonus to the Buyer within 7 days.
1.3 The Buyer may charge a rebate.
1.4 The Buyer shall pay a rebate to the Agent.
1.5 If the Vendor fails to pay the rebate, the Buyer may terminate this Agreement.
1.6 The Buyer is entitled to receive an annual fee.
1.7 The Buyer may charge a service fee.
1.8 The Vendor shall send the Buyer an invoice for a rebate.
1.9 The Buyer must submit a rebate request to receive payment.
1.10 The Buyer is entitled to compensation.
1.11 The Vendor shall send the Buyer a rebate statement.
"""


def terms_for(text):
    result = extract(text, locale="en")
    facts = facts_from_result(result)
    roles = {name: p.id for p in facts.parties for name in p.aliases}
    return build_graph(facts), FactPicker(result), roles


@pytest.fixture(scope="module")
def terms():
    return terms_for(_TEXT)


@pytest.mark.parametrize(
    ("question", "clause", "recipient"),
    [
        ("Does Pike get a rebate?", "1.1", "Buyer"),
        ("Will the Buyer receive a rebate from the Vendor?", "1.1", "Buyer"),
        ("Does the Buyer get a rebate within 14 days?", "1.1", "Buyer"),
        ("Does the Buyer get a bonus from Tor?", "1.2", "Buyer"),
        ("Does the Agent receive a rebate?", "1.4", "Agent"),
    ],
)
def test_a_sender_must_transfer_the_item_to_the_requested_recipient(
    terms, question, clause, recipient
):
    graph, picker, roles = terms
    answer = ask(graph, question)
    assert answer.query == read_question(graph, question)
    assert answer.query.party == roles[recipient]
    assert answer.query.action_verb in {"get", "receive"}
    (match,) = answer.matches
    (pick,) = picker.choose(question)
    assert match.quote.clause == pick.clause == clause
    assert match.who
    assert match.notes
    assert find(graph, answer.query) == answer
    # Without the plain question's receipt context, the structured
    # search still requires the requested actor to be the bearer.
    assert not find(graph, replace(answer.query, receipt=None))


@pytest.mark.parametrize(
    ("question", "clause"),
    [
        ("Does the Buyer get a fee?", "1.6"),
        ("Does the Buyer receive an annual fee?", "1.6"),
        ("Can the Buyer receive a fee?", "1.6"),
        ("Can the Buyer charge a service fee?", "1.7"),
        ("Does the Buyer get compensation?", "1.10"),
        ("Can the Buyer terminate this Agreement if the Vendor fails to pay the rebate?", "1.5"),
    ],
)
def test_direct_rights_keep_the_requested_act_in_the_graph_and_passage_search(
    terms, question, clause
):
    graph, picker, _ = terms
    answer = ask(graph, question)
    assert find(graph, Query(**asdict(answer.query))) == answer
    (match,) = answer.matches
    (pick,) = picker.choose(question)
    assert match.quote.clause == pick.clause == clause


@pytest.mark.parametrize(
    "question",
    [
        "Does the Buyer get a service fee?",
        "Does the Vendor receive a rebate?",
        "Does the Buyer receive a rebate from Tor?",
        "Does the Buyer receive a rebate within 7 days?",
        "Does the Buyer get a bonus from Orla?",
        "Does the Buyer get a fee from the Vendor?",
        "Does the Buyer get a rebate from Halden?",
        "Does the Agent get compensation?",
        "Does the Buyer get a rebate from us?",
    ],
)
def test_no_receipt_from_a_charge_or_different_item_source_or_deadline(terms, question):
    graph, picker, _ = terms
    assert not ask(graph, question)
    assert not picker.choose(question)


def test_the_asking_party_can_be_either_the_sender_or_the_recipient(terms):
    graph, _, roles = terms
    question = "Does the Buyer receive a rebate from us?"
    assert not ask(graph, question, asked_by=roles["Agent"])
    (sent,) = ask(graph, question, asked_by=roles["Vendor"]).matches
    (received,) = ask(graph, "Do we get a rebate from the Vendor?", asked_by=roles["Buyer"]).matches
    assert sent.duty == received.duty


@pytest.mark.parametrize(
    ("rule", "item", "expected"),
    [
        ("Orla shall pay a rebate of $50 to Pike.", "a rebate", True),
        ("Orla shall pay Pike a rebate equal to 5% of purchases.", "a rebate", True),
        ("Orla shall give Pike notice of cancellation.", "notice", True),
        ("Orla shall pay a fee to Tor and a rebate to Pike.", "a rebate", True),
        ("Orla shall pay Pike a fee and Tor a rebate.", "a rebate", False),
        ("Orla shall pay Tor a rebate for work by Pike.", "a rebate", False),
        ("Orla shall pay a rebate to Pike's agent.", "a rebate", False),
        ("Orla shall issue Pike an invoice about a rebate.", "a rebate", False),
        ("Orla may pay Pike a rebate.", "a rebate", False),
        ("Orla shall not pay Pike a rebate.", "a rebate", False),
        ("Orla shall pay a rebate.", "a rebate", False),
    ],
)
def test_indirect_receipts_need_supported_direction_and_object(rule, item, expected):
    intro = _TEXT.partition("1. BENEFITS")[0]
    graph, picker, _ = terms_for(intro + rule)
    question = f"Does Pike receive {item}?"
    assert bool(ask(graph, question)) is expected
    assert bool(picker.choose(question)) is expected


def test_a_passive_payment_can_name_the_recipient_without_naming_the_payer():
    intro = _TEXT.partition("1. BENEFITS")[0]
    graph, picker, _ = terms_for(intro + "Pike shall be paid a rebate.")
    question = "Does Pike get a rebate?"
    (match,) = ask(graph, question).matches
    assert not match.who
    assert any("recipient" in note for note in match.notes)
    assert picker.choose(question)
    other = ask(graph, "Does Tor get a rebate?")
    assert not other.matches
    assert not other.unnamed


@pytest.mark.parametrize(
    "consequence",
    ["Pike may receive a rebate", "the Vendor shall pay a rebate to the Buyer"],
)
def test_condition_and_actor_checks_apply_to_direct_and_indirect_receipts(consequence):
    intro = _TEXT.partition("1. BENEFITS")[0]
    graph, picker, _ = terms_for(intro + f"If Orla approves the statement, {consequence}.")
    for trigger, expected in (
        ("Orla approves the statement", True),
        ("Tor approves the statement", False),
        ("Orla fails to approve the statement", False),
        ("Orla approves the application", False),
    ):
        question = f"Does Pike get a rebate if {trigger}?"
        answer = ask(graph, question)
        assert answer.query.condition
        assert bool(answer) is expected
        assert bool(picker.choose(question)) is expected
        assert answer == find(graph, answer.query)


def test_named_source_is_local_to_the_requested_transfer():
    intro = _TEXT.partition("1. BENEFITS")[0]
    graph, picker, _ = terms_for(intro + "Pike is entitled to receive a rebate from Orla.")
    for source, expected in [("the Vendor", True), ("Tor", False), ("Orla and Tor", False)]:
        question = f"Does Pike get a rebate from {source}?"
        assert bool(ask(graph, question)) is expected
        assert bool(picker.choose(question)) is expected


def test_a_conjunction_inside_a_name_is_not_a_transfer_to_someone_else():
    intro = _TEXT.partition("1. BENEFITS")[0].replace("Pike Limited", "Pike and Sons Limited")
    graph, picker, _ = terms_for(intro + "Orla shall pay Pike and Sons Limited a rebate.")
    question = "Does the Buyer get a rebate?"
    assert ask(graph, question)
    assert picker.choose(question)


def test_getting_money_back_after_a_failure_is_a_request_for_remedies():
    intro = _TEXT.partition("1. BENEFITS")[0]
    graph, _, _ = terms_for(
        intro
        + "Orla must install the machine. "
        + "If Orla fails to install the machine, Orla shall give Pike a credit of $200."
    )
    answer = ask(graph, "If Orla fails to install the machine, do we get our money back?")
    assert answer.query.consequences
    assert answer.query.action_verb is None
    (duty,) = answer.matches
    assert "install" in duty.quote.text
    (effect,) = duty.consequences
    assert "$200" in effect.quote.text


@pytest.mark.parametrize(
    ("rule", "question"),
    [
        ("Pike may access the warehouse.", "Can Pike get access to the warehouse?"),
        ("Pike may inspect the goods.", "Does the Buyer get to inspect the goods?"),
        ("Pike may terminate this Agreement.", "Can Pike get out of this Agreement?"),
    ],
)
def test_other_meanings_of_get_keep_their_own_actions(rule, question):
    intro = _TEXT.partition("1. BENEFITS")[0]
    graph, picker, _ = terms_for(intro + rule)
    answer = ask(graph, question)
    assert answer.query.action_verb != "get"
    assert answer.matches
    assert picker.choose(question)


@pytest.mark.parametrize(
    ("document", "requested", "other"),
    [
        ("proof of the rebate", "proof of the rebate", "the rebate"),
        ("a statement of the rebate", "the statement", "a rebate"),
        ("a summary of the report", "the summary", "the report"),
        ("a certificate of insurance", "the certificate of insurance", "insurance"),
        ("a list of rebates", "the list", "a rebate"),
        ("a list of rebates", "the list of rebates", "the rebates"),
        ("a notice of the rebate", "notice of the rebate", "a rebate"),
        ("an acknowledgment of receipt of the report", "an acknowledgment", "a report"),
    ],
)
@pytest.mark.parametrize(
    "rule",
    [
        "Orla must send Pike {}.",
        "Pike is entitled to receive {} from Orla.",
    ],
)
def test_receiving_a_document_does_not_establish_receipt_of_its_subject(
    document, requested, other, rule
):
    intro = _TEXT.partition("1. BENEFITS")[0]
    graph, picker, _ = terms_for(intro + rule.format(document))
    for question, expected in (
        (f"Does Pike get {requested} from Orla?", True),
        (f"Does Pike receive {other} from Orla?", False),
    ):
        answer = ask(graph, question)
        assert bool(answer.matches) is expected
        assert answer == find(graph, answer.query)
        assert bool(picker.choose(question)) is expected


def test_check_the_document_in_a_second_transfer_too():
    intro = _TEXT.partition("1. BENEFITS")[0]
    graph, picker, _ = terms_for(
        intro + "Orla must pay Tor a bonus and give Pike a statement of the rebate."
    )
    assert ask(graph, "Does Pike receive the statement from Orla?")
    assert ask(graph, "Does Tor get a bonus from Orla?")
    question = "Does Pike get a rebate from Orla?"
    assert not ask(graph, question)
    assert not picker.choose(question)
