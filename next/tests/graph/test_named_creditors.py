# SPDX-License-Identifier: MIT
"""A failure to pay one creditor cannot trigger a remedy for another debt."""

from dataclasses import replace

import pytest

from lexnext.graph import (
    ContractGraph,
    Facts,
    Query,
    Reference,
    ask,
    build_graph,
    describe,
    find,
    late_payments,
)
from lexnext.graph.transfer_events import Recipients
from lexnext.graph.who import Parties

from .helpers import at, clause, norm, party


def debts(
    payment="pay {name} the service fee",
    failure="fails to pay {name}",
    *,
    after=False,
    omit=False,
    same_creditor=False,
    use_roles=False,
    untagged=False,
    cite=False,
):
    text = "This agreement binds Dale, Amber, Larch and Piper.\n"
    names = ("the Lender", "the Broker") if use_roles else ("Amber", "Larch")
    other_payer = "Piper" if same_creditor else "Dale"
    if same_creditor:
        names = names[0], names[0]
    first, second = (payment.format(name=name) for name in names)
    one, two = f"Dale shall {first}.", f"{other_payer} shall {second}."
    text += f"1. {one} {two}\n"
    clauses = [clause(text, "1", f"1. {one} {two}")]
    norms = [
        norm(text, "one", one, bearer="Dale", action=first, counterparties=(names[0],)),
        norm(text, "two", two, bearer=other_payer, action=second, counterparties=(names[1],)),
    ]
    if omit:
        norms = [replace(n, counterparties=(), action=None) for n in norms]
    references = []
    for i, (key, payer, recipient, actor, act) in enumerate(
        [
            ("back", "Dale", names[0], "Piper", "pay Larch that sum"),
            ("stop", other_payer, names[1], "Larch", "stop work"),
        ],
        2,
    ):
        start = len(text)
        trigger = f"If {payer} {failure.format(name=recipient)}"
        if cite:
            trigger += " under Section 1"
        command = f"{actor} {'shall' if key == 'back' else 'may'} {act}"
        if after:
            trigger = trigger.lower()
        quote = f"{command} {trigger}." if after else f"{trigger}, {command}."
        text += f"{i}. {quote}\n"
        clauses.append(clause(text, str(i), quote))
        if cite:
            a, b = at(text, "Section 1", start)
            references.append(Reference(id=f"r{i}", start=a, end=b, targets=("c1",)))
        if not untagged:
            norms.append(
                norm(
                    text,
                    key,
                    quote,
                    kind="permission" if key == "stop" else "obligation",
                    bearer=actor,
                    action=act,
                    conditions=(trigger,),
                )
            )
    return Facts(
        doc="fees",
        text=text,
        parties=(
            party(text, "d", "Dale", "Borrower"),
            party(text, "a", "Amber", "Lender"),
            party(text, "l", "Larch", "Broker"),
            party(text, "p", "Piper", "Guarantor"),
        ),
        clauses=tuple(clauses),
        references=tuple(references),
        norms=tuple(norms),
    )


@pytest.mark.parametrize(
    ("action", "event"),
    [
        ("pay {name} the service fee", "fails to pay {name}"),
        ("pay the invoice to {name}", "fails to pay the invoice to {name}"),
        ("pay any amount due to {name}", "does not pay any sum due to {name}"),
        ("pay {name} £60", "does not pay {name}"),
    ],
)
@pytest.mark.parametrize("use_roles", [False, True])
@pytest.mark.parametrize("after", [False, True])
def test_match_the_payee_in_the_condition_even_when_the_guarantor_pays_another_party(
    action, event, after, use_roles
):
    facts = debts(action, event, after=after, use_roles=use_roles)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    for debt, remedy in (("one", "back"), ("two", "stop")):
        assert [edge.target for edge in graph.out(debt, "on_breach")] == [remedy]
        assert [c.duty for c in describe(graph, debt).consequences] == [remedy]


@pytest.mark.parametrize("options", [{"omit": True}, {"cite": True}, {"omit": True, "cite": True}])
def test_a_reference_to_both_debts_does_not_erase_the_named_creditor(options):
    graph = build_graph(debts(**options))
    assert [c.duty for c in describe(graph, "one").consequences] == ["back"]
    assert [c.duty for c in describe(graph, "two").consequences] == ["stop"]


def test_the_fallback_passage_must_also_name_the_correct_creditor():
    graph = build_graph(debts(untagged=True))
    passages = [c.quote.text for c in describe(graph, "one").consequences]
    assert passages
    assert all("fails to pay Amber" in text for text in passages)
    other = [c.quote.text for c in describe(graph, "two").consequences]
    assert other
    assert all("fails to pay Larch" in text for text in other)


@pytest.mark.parametrize("failure", ["fails to pay {name}", "does not pay {name}"])
def test_lower_case_postposed_conditions_distinguish_two_payers_of_the_same_creditor(failure):
    graph = build_graph(debts(after=True, same_creditor=True, failure=failure))
    assert [c.duty for c in describe(graph, "one").consequences] == ["back"]
    assert [c.duty for c in describe(graph, "two").consequences] == ["stop"]


def test_no_payment_to_the_named_creditor_means_no_link_to_either_explicit_debt():
    graph = build_graph(debts(failure="fails to pay Piper"))
    assert not describe(graph, "one").consequences
    assert not describe(graph, "two").consequences


def test_an_unrelated_creditors_right_does_not_answer_a_question_about_the_first_debt():
    graph = build_graph(debts())
    answer = ask(graph, "What can Larch do if Dale does not pay Amber?")
    assert not answer.matches + answer.unnamed
    assert find(graph, Query.from_json(answer.query.to_json())) == answer
    right = ask(graph, "What can Larch do if Dale does not pay Larch?")
    assert [(m.duty, c.duty) for m in right.matches for c in m.consequences] == [("two", "stop")]


@pytest.mark.parametrize(
    "phrase",
    [
        "pay Amber's invoice",
        "pay the invoice received from Larch",
        "pay a fee after delivering notices to Amber",
        "pay Amber and Larch",
        "pay Larch the fee and Amber the balance",
        "pay Amber the fee or pay Larch the fee",
        "pay an unnamed agent",
        "pay the Lender's costs",
    ],
)
def test_an_incidental_or_joint_name_does_not_establish_a_unique_creditor(phrase):
    facts = debts()
    assert late_payments.creditor(phrase, Recipients(facts.text, Parties(facts)), 0) is None
