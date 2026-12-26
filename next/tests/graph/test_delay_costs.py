# SPDX-License-Identifier: MIT
from decimal import Decimal, Inexact, Rounded, localcontext

import pytest

from lexnext import extract
from lexnext.graph import ContractGraph, Facts, Node, build_graph, cost_of_delay, facts_from_result

from .test_read_result import Builder, Const, Min, MoneyTerm, Quantity, only


def test_delay_charge_uses_all_digits_and_leaves_the_callers_precision_alone():
    text = "The Buyer shall pay EUR 1,234,567,890,123,456,789,012,345,678.90 per day."
    result = extract(text, locale="en")
    with localcontext() as context:
        context.clear_flags()
        context.prec = 3
        context.traps[Inexact] = context.traps[Rounded] = True
        facts = facts_from_result(result)
        amount = only(facts.amounts)
        assert amount.value == "1234567890123456789012345678.9"
        assert cost_of_delay(build_graph(facts), amount.id, 12) == Decimal(
            "14814814681481481468148148146.80"
        )
        assert context.prec == 3
        assert not any(context.flags.values())


@pytest.mark.parametrize("cap_first", [False, True])
@pytest.mark.parametrize(("currency", "total"), [("USD", 200), ("EUR", None)])
def test_caps_in_a_formula_keep_their_currency_in_either_order(cap_first, currency, total):
    text = "The Buyer shall pay the lesser amount."
    builder = Builder(text)
    cap = Const(Quantity(Decimal(200), currency))
    rate = Const(Quantity(Decimal(100), "USD", "day"))
    formula = Min((cap, rate) if cap_first else (rate, cap))
    builder.add("payment.term", "the lesser amount", MoneyTerm(formula))
    facts = Facts.from_json(builder.facts().to_json())
    amount = only(facts.amounts)
    assert amount.cap_currency == currency
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    assert cost_of_delay(graph, amount.id, 5) == total


def test_separately_stated_cap_with_another_currency():
    text = "The Buyer shall pay USD 100 per day, up to a maximum of EUR 200."
    builder = Builder(text)
    builder.add(
        "payment.term", "USD 100 per day", MoneyTerm(Const(Quantity(Decimal(100), "USD", "day")))
    )
    builder.add(
        "payment.cap", "EUR 200", MoneyTerm(Const(Quantity(Decimal(200), "EUR")), "at_most")
    )
    facts = builder.facts()
    amount = only(facts.amounts)
    assert (amount.currency, amount.cap_currency) == ("USD", "EUR")
    assert cost_of_delay(build_graph(facts), amount.id, 3) is None


@pytest.mark.parametrize(("basis", "expected"), [("the Price", 10), ("the Fee", None)])
def test_distinguish_two_percentages_of_different_sums(basis, expected):
    text = f"The Seller shall pay 1.5% of the Price per day capped at 10% of {basis}."
    facts = facts_from_result(extract(text, locale="en"))
    amount = only(facts.amounts)
    assert text[slice(*amount.cap_base)] == basis
    assert cost_of_delay(build_graph(facts), amount.id, 10, Decimal(100)) == expected


@pytest.mark.parametrize("base", [Decimal("Infinity"), Decimal("-Infinity"), Decimal("NaN")])
def test_non_finite_bases_do_not_produce_a_number(base):
    graph = ContractGraph({"doc": "text"})
    graph.add_node(Node("a", "amount", "x", attrs={"kind": "percent", "value": "1.5"}))
    assert cost_of_delay(graph, "a", 3, base) is None


def test_small_percentages_are_not_rounded_in_the_reader_or_the_calculation():
    builder = Builder("The credit is 0.0123456% per week.")
    builder.add(
        "payment.term",
        "0.0123456% per week",
        MoneyTerm(Const(Quantity(Decimal("0.000123456"), None, "week", "percent"))),
    )
    with localcontext() as context:
        context.prec = 2
        context.traps[Inexact] = context.traps[Rounded] = True
        facts = builder.facts()
        amount = only(facts.amounts)
        assert amount.value == "0.0123456"
        graph = build_graph(facts)
        assert cost_of_delay(graph, amount.id, 5, Decimal("1100")) == Decimal("0.679008")
