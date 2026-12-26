# SPDX-License-Identifier: MIT
from dataclasses import asdict

import pytest

from lexnext.graph import ContractGraph, Edge, Facts, Query, ask, build_graph, find, read_question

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
