# SPDX-License-Identifier: MIT
from dataclasses import asdict

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Edge,
    Facts,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

from .helpers import norm, party


@pytest.fixture(scope="module")
def graph():
    fee = "Orla shall pay Pike a fee."
    refund = "Orla must refund Halden."
    credit = "Halden shall credit $200 to Pike."
    notice = "Orla shall notify Pike of any damage."
    right = "Orla may inspect the goods."
    text = f"{fee} {refund} {credit} {notice} {right}"
    return build_graph(
        Facts(
            doc="sale",
            text=text,
            parties=(
                party(text, "o", "Orla"),
                party(text, "p", "Pike", "Company"),
                party(text, "h", "Halden", "Company"),
            ),
            norms=(
                norm(text, "fee", fee, bearer="Orla", counterparties=("Pike",)),
                norm(text, "refund", refund, bearer="Orla", counterparties=("Halden",)),
                norm(text, "credit", credit, bearer="Halden", counterparties=("Pike",)),
                norm(text, "notice", notice, bearer="Orla", counterparties=("Pike",)),
                norm(text, "right", right, kind="permission", bearer="Orla"),
            ),
        )
    )


@pytest.mark.parametrize(
    ("question", "payer", "payee", "wanted"),
    [
        ("What does Orla owe Pike?", "o", "p", ["fee"]),
        ("What must Orla pay Pike?", "o", "p", ["fee"]),
        ("What must Orla pay to Pike?", "o", "p", ["fee"]),
        ("When must Orla pay Pike?", "o", "p", ["fee"]),
        ("Does Orla have to pay Pike?", "o", "p", ["fee"]),
        ("How much do we have to pay Halden?", "o", "h", ["refund"]),
        ("How much is Pike owed by Orla?", "o", "p", ["fee"]),
        ("How much is payable to Pike by Orla?", "o", "p", ["fee"]),
        ("How much is owed by Orla to Pike?", "o", "p", ["fee"]),
        ("What must be paid by Orla to Halden?", "o", "h", ["refund"]),
        ("How much is paid to Pike by us?", "o", "p", ["fee"]),
        ("How much is owed by us to Pike?", "o", "p", ["fee"]),
        ("What is Pike owed?", None, "p", ["fee", "credit"]),
        ("Who must pay Pike?", None, "p", ["fee", "credit"]),
        ("Who pays Pike?", None, "p", ["fee", "credit"]),
        ("What must Pike pay Orla?", "p", "o", []),
        ("What do we owe Halden?", "o", "h", ["refund"]),
        ("What is owed to Pike?", None, "p", ["fee", "credit"]),
        ("How much is payable to Pike?", None, "p", ["fee", "credit"]),
        ("What must be paid to Halden?", None, "h", ["refund"]),
        ("What does Pike owe Orla?", "p", "o", []),
    ],
)
def test_the_recipient_and_the_person_who_pays_are_independent(
    graph, question, payer, payee, wanted
):
    query = read_question(graph, question, asked_by="o")
    assert query == Query(payer, frozenset({"obligation"}), payee=payee)
    answer = ask(graph, question, asked_by="o")
    assert answer == find(graph, query)
    assert [m.duty for m in answer.matches] == wanted


def test_a_shared_payee_requires_clarification_even_with_a_named_payer(graph):
    answer = ask(graph, "What does Orla owe the Company?")
    assert answer.query.ambiguous_party == "Company"
    assert "more than one party" in answer.reason
    assert not answer.matches


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("What must Orla pay me?", ["fee"]),
        ("What does Orla owe us?", ["fee"]),
        ("How much am I owed by Orla?", ["fee"]),
        ("How much are we owed by Orla?", ["fee"]),
        ("What is payable to me by Halden?", ["credit"]),
        ("Who must pay us?", ["fee", "credit"]),
        ("What is owed to me?", ["fee", "credit"]),
        ("How much are we owed?", ["fee", "credit"]),
    ],
)
def test_the_asker_can_be_the_recipient(graph, question, wanted):
    answer = ask(graph, question, asked_by="p")
    assert answer.query.payee == "p"
    assert [m.duty for m in answer.matches] == wanted
    assert not ask(graph, question)


@pytest.mark.parametrize(
    "question",
    [
        "Who must pay the Company?",
        "What must the Company pay Pike?",
        "How much is owed by Orla to the Company?",
        "How much is the Company owed by Halden?",
        "What does Orla owe Pike and Halden?",
        "What must Orla pay Pike or Halden?",
        "How much is payable to Pike by Orla and Halden?",
        "How much is owed by Orla to Pike and Halden?",
        "How much is Pike owed by Halden or Orla?",
    ],
)
def test_both_ends_of_the_payment_must_be_clear(graph, question):
    answer = ask(graph, question)
    assert answer.query.ambiguous_party
    assert "more than one party" in answer.reason
    assert not answer.matches


def test_more_specific_verbs_keep_their_meaning(graph):
    assert not ask(graph, "What must Orla refund Pike?")
    assert [m.duty for m in ask(graph, "Must Orla refund Halden?").matches] == ["refund"]


@pytest.mark.parametrize(
    "question",
    [
        "Does Orla have to pay Pike\u2019s employees?",
        "Who must pay Pike invoices?",
        "Can Orla refuse to pay Pike?",
        "What must Orla not pay Pike?",
        "What is Orla not required to pay Pike?",
    ],
)
def test_indirect_mentions_and_negatives_do_not_turn_into_payment_duties(graph, question):
    assert read_question(graph, question).payee is None


def test_roles_and_time_filters_survive_extraction_and_serialisation():
    text = (
        'This Agreement is between Orla Limited (the "Buyer") and Pike Limited (the "Seller").\n\n'
        "1. The Buyer shall pay the Seller a fee of $500 within 14 days.\n"
        "2. The Seller must refund the Buyer $25 within 7 days.\n"
        "3. The Buyer shall notify the Seller of a late payment.\n"
        "4. The Buyer must pay all taxes."
    )
    stored = build_graph(facts_from_result(extract(text, locale="en"))).to_json()
    graph = ContractGraph.from_json(stored)
    (fee,) = ask(graph, "How much is the Seller owed by the Buyer?").matches
    assert fee.who == ("Orla Limited",)
    assert fee.quote.text == "The Buyer shall pay the Seller a fee of $500 within 14 days"
    assert ask(graph, "When must Orla pay Pike?").matches == (fee,)
    (refund,) = ask(graph, "How much must the Seller pay the Buyer within 7 days?").matches
    assert refund.who == ("Pike Limited",)
    assert refund.quote.text == "The Seller must refund the Buyer $25 within 7 days"
    assert not ask(graph, "What must Orla pay the Seller within 10 days?")


def test_existing_positional_queries_and_saved_graphs_still_work(graph):
    old = Query("o", frozenset({"obligation"}), None, None, frozenset(), None, False, False,
                0.4, (), False, None)  # fmt: skip
    args = asdict(old)
    assert args.pop("payee") is None
    assert old == Query(**args)
    assert [m.duty for m in find(graph, old).matches] == ["fee", "refund", "notice"]
    query = Query(**args, payee="p")
    assert query == Query(**asdict(query))
    assert find(ContractGraph.from_json(graph.to_json()), query) == find(graph, query)
    with pytest.raises(ValueError, match="no party has the id"):
        find(graph, Query(payee="absent"))


def test_a_name_in_a_sibling_action_cannot_identify_the_payee():
    text = "Pike shall pay Orla $100 and notify Halden."
    graph = build_graph(
        Facts(
            doc="sale",
            text=text,
            parties=(
                party(text, "o", "Orla"),
                party(text, "p", "Pike"),
                party(text, "h", "Halden"),
            ),
            norms=tuple(
                norm(
                    text, key, text, bearer="Pike", action=action, counterparties=("Orla", "Halden")
                )
                for key, action in (("fee", "pay Orla $100"), ("notice", "notify Halden"))
            ),
        )
    )
    assert [m.duty for m in find(graph, Query(payee="o")).matches] == ["fee"]
    assert not find(graph, Query(payee="h"))


def test_a_name_in_a_condition_cannot_identify_the_payee():
    condition = "If Pike must pay Orla"
    text = f"{condition}, Pike shall send a report."
    graph = build_graph(
        Facts(
            doc="sale",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike")),
            norms=(
                norm(
                    text,
                    "report",
                    text,
                    bearer="Pike",
                    conditions=(condition,),
                    counterparties=("Orla",),
                ),
            ),
        )
    )
    assert not find(graph, Query(payee="o"))


@pytest.mark.parametrize(
    ("text", "paid"),
    [
        ("Orla shall give Pike a refund.", True),
        ("Orla shall give Pike a credit of $500.", True),
        ("The fee shall be refunded by Orla directly to Pike.", True),
        ("Orla shall provide Pike with a credit report.", False),
        ("Orla shall pay a tax and send a notice to Pike.", False),
    ],
)
def test_the_named_recipient_must_receive_a_payment(text, paid):
    graph = build_graph(
        Facts(
            doc="sale",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike")),
            norms=(norm(text, "n", text, bearer="Orla", counterparties=("Pike",)),),
        )
    )
    assert bool(ask(graph, "What does Orla owe Pike?")) is paid


def _licence(other="Halden"):
    bank = "North Bank of Orla"
    ban = "Pike shall not copy the plans."
    notice = "Pike shall notify the Lender of changes to the plans."
    fee = "Pike shall pay the Lender $500."
    rebate = f"Pike shall refund {other}."
    text = f"{bank} is the Lender. {ban} {notice} {fee} {rebate}"
    graph = build_graph(
        Facts(
            doc="licence",
            text=text,
            parties=(
                party(text, "b", bank, "Lender"),
                party(text, "p", "Pike"),
                party(text, "h", other),
            ),
            norms=(
                norm(text, "ban", ban, bearer="Pike", kind="prohibition"),
                norm(text, "notice", notice, bearer="Pike", counterparties=("Lender",)),
                norm(text, "fee", fee, bearer="Pike", counterparties=("Lender",)),
                norm(text, "rebate", rebate, bearer="Pike", counterparties=(other,)),
            ),
        )
    )
    for key in ("fee", "rebate"):
        graph.add_edge(
            Edge(
                "ban", key, "on_breach", "previous_duty", attrs={"scope": "duty", "certain": False}
            )
        )
    return graph


@pytest.mark.parametrize("name", ["the Lender", "North Bank of Orla", "the Bank"])
def test_a_conditional_payment_preserves_the_status_of_the_link(name):
    graph = _licence()
    answer = ask(graph, f"If they copy the plans, what does Pike owe {name}?")
    assert answer.query.payee == "b"
    assert answer.query.consequences
    assert [m.duty for m in answer.matches] == ["ban"]
    (linked,) = answer.matches[0].consequences
    assert linked.duty == "fee"
    assert not linked.certain
    assert not linked.stated


def test_a_short_institution_name_cannot_be_used_as_an_actor_or_to_choose_between_banks():
    assert read_question(_licence(), "What must the Bank do?").party is None
    answer = ask(_licence("Central Bank Ltd"), "What does Pike owe the Bank?")
    assert answer.query.ambiguous_party == "Bank"
    assert not answer.matches


@pytest.fixture(scope="module")
def loans():
    entries = [
        ("loan", "Orla shall pay Pike $500.", "Orla", "Pike", "obligation"),
        ("deposit", "Orla shall pay Halden $200.", "Orla", "Halden", "obligation"),
        ("stop", "Pike may suspend work.", "Pike", None, "permission"),
        ("fee", "Orla must credit Pike $15.", "Orla", "Pike", "obligation"),
        ("bond", "Halden may cash the bond.", "Halden", None, "right"),
        ("ban", "Orla shall not copy the plans.", "Orla", None, "prohibition"),
        ("fine", "Orla shall pay Pike $30.", "Orla", "Pike", "obligation"),
        ("notice", "Orla must notify Pike of late payments.", "Orla", "Pike", "obligation"),
    ]
    text = " ".join(entry[1] for entry in entries)
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(
                party(text, "o", "Orla"),
                party(text, "p", "Pike", "Company"),
                party(text, "h", "Halden", "Company"),
            ),
            norms=tuple(
                norm(text, key, clause, bearer=who, counterparties=(to,) if to else (), kind=kind)
                for key, clause, who, to, kind in entries
            ),
        )
    )
    for source, target in (("loan", "stop"), ("loan", "fee"), ("deposit", "bond"), ("ban", "fine")):
        graph.add_edge(
            Edge(
                source,
                target,
                "on_breach",
                "previous_duty",
                attrs={"scope": "duty", "certain": False},
            )
        )
    return ContractGraph.from_json(graph.to_json())


@pytest.mark.parametrize(
    "question",
    [
        "What happens if Orla fails to pay Pike?",
        "What if Orla does not pay Pike?",
        "What if Orla doesn't pay Pike?",
        "What if Orla pays Pike late?",
        "What if Orla is late paying Pike?",
        "What if we fail to pay Pike?",
        "What happens if Orla misses a payment to Pike?",
        "What happens if Orla does not pay Pike within 14 days?",
        "What can Pike do if Orla doesn't pay Pike?",
        "What must Orla pay Pike and what happens if it doesn't?",
    ],
)
def test_when_payment_itself_fails_keep_all_remedies_for_the_original_debt(loans, question):
    answer = ask(loans, question, asked_by="o")
    assert answer.query.party == "o"
    assert answer.query.payee == "p"
    assert answer.query.payee_on_duty
    assert answer.query.consequences
    assert find(loans, Query(**asdict(answer.query))) == answer
    (debt,) = answer.matches
    assert debt.duty == "loan"
    assert [c.duty for c in debt.consequences] == ["stop", "fee"]
    assert all(not c.stated for c in debt.consequences)


@pytest.mark.parametrize("what", ["they copy", "it copies", "it copied"])
def test_payment_as_a_remedy_still_requires_the_right_recipient(loans, what):
    answer = ask(loans, f"What does Orla owe Pike if {what} the plans?")
    assert not answer.query.payee_on_duty
    (duty,) = answer.matches
    assert duty.duty == "ban"
    assert [c.duty for c in duty.consequences] == ["fine"]
    assert not ask(loans, f"What does Orla owe Halden if {what} the plans?")


def test_a_shared_or_different_creditor_cannot_trigger_the_same_remedies(loans):
    assert not ask(loans, "What happens if Orla fails to pay the Company?")
    (deposit,) = ask(loans, "What if Orla fails to pay Halden?").matches
    assert deposit.duty == "deposit"
    assert [c.duty for c in deposit.consequences] == ["bond"]


@pytest.mark.parametrize(
    ("debt", "certain", "others", "fits"),
    [
        ("pay each invoice", True, False, True),
        ("pay each invoice", False, False, False),
        ("pay each invoice", True, True, False),
        ("pay each invoice to the Agent", True, False, False),
        ("pay each invoice within 10 days to the Agent", True, False, False),
        ("pay all taxes", True, False, False),
    ],
)
def test_a_remedy_can_identify_an_unpaid_invoice_but_cannot_establish_the_payee(
    debt, certain, others, fits
):
    first = f"Pike shall {debt}."
    stop = "Orla may suspend work."
    text = f"{first} {stop} Halden keeps accounts."
    parties = (party(text, "o", "Orla"), party(text, "p", "Pike"))
    if others:
        parties += (party(text, "h", "Halden"),)
    graph = build_graph(
        Facts(
            doc="sale",
            text=text,
            parties=parties,
            norms=(
                norm(text, "invoice", first, bearer="Pike"),
                norm(text, "stop", stop, bearer="Orla", kind="permission"),
            ),
        )
    )
    graph.add_edge(
        Edge("invoice", "stop", "on_breach", "unpaid", attrs={"scope": "duty", "certain": certain})
    )
    answer = ask(graph, "What if Pike fails to pay Orla?")
    assert bool(answer.matches) is fits
    if fits:
        (payment,) = answer.matches
        assert "does not name the payee" in " ".join(payment.notes)
        assert [c.duty for c in payment.consequences] == ["stop"]
    assert not ask(graph, "What does Pike owe Orla?")
    assert not graph.out("invoice", "owed_to")


def _remittance(action):
    text = (
        'This Agreement is between Orla Limited (the "Buyer") and Pike Limited (the "Seller").\n\n'
        f"The Buyer shall remit {action}."
    )
    return ContractGraph.from_json(
        build_graph(facts_from_result(extract(text, locale="en"))).to_json()
    )


@pytest.mark.parametrize(
    "action",
    [
        "the Seller $70",
        "$70 to the Seller",
        "to the Seller the balance",
        "all proceeds to the Seller",
        "the licence fee to the Seller",
        "the Seller £220 within 10 days",
    ],
)
def test_only_the_party_receiving_the_remittance_can_be_the_payee(action):
    graph = _remittance(action)
    for question in (
        "Which payments are due?",
        "What must the Buyer pay?",
        "How much must the Buyer pay the Seller?",
    ):
        (match,) = ask(graph, question).matches
        assert match.who == ("Orla Limited",)
        assert match.quote.text == f"The Buyer shall remit {action}"
    assert not ask(graph, "How much must the Seller pay the Buyer?").matches


@pytest.mark.parametrize(
    "action",
    [
        "the dispute to arbitration",
        "notices to the Seller",
        "a report on sales over $70 to the Seller",
        "the fee schedule to the Seller",
        "tax returns to the Seller",
    ],
)
def test_the_recipient_of_a_document_or_a_dispute_is_not_owed_money(action):
    graph = _remittance(action)
    assert not ask(graph, "How much must the Buyer pay the Seller?").matches
    assert not ask(graph, "What must the Buyer pay?").matches
    assert ask(graph, "What must the Buyer remit?").matches


def test_remitted_instalments_are_searchable_as_payments():
    text = (
        "The Buyer shall remit $500 in 2 installments: $100 within 7 days and $400 within 30 days."
    )
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    (match,) = ask(graph, "Which payments are due within 7 days?").matches
    assert [q.text for q in match.matched_instalments] == ["$100 within 7 days"]
    assert [q.text for q in match.amounts] == [text]


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("What does Orla owe Pike?", ["fee"]),
        ("How much is owed to Pike?", ["fee", "credit"]),
        ("How much is owed to Pike by Halden?", ["credit"]),
        ("What must Pike pay Orla?", []),
    ],
)
def test_listing_remedies_keeps_the_original_recipient(graph, question, wanted):
    query = read_question(graph, question, show_remedies=True)
    answer = ask(graph, question, show_remedies=True)
    assert query == answer.query
    assert query.payee
    assert [m.duty for m in answer.matches] == wanted
    assert find(graph, Query(**asdict(query))) == answer
