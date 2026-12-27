# SPDX-License-Identifier: MIT
from decimal import Decimal, Inexact, InvalidOperation, Rounded, localcontext

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Facts,
    Node,
    build_graph,
    cost_of_delay,
    describe,
    facts_from_result,
)

from .test_read_result import (
    Builder,
    Const,
    Min,
    MoneyTerm,
    MoneyValue,
    Mul,
    Quantity,
    Var,
    only,
    percent,
)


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


@pytest.mark.parametrize(
    ("term", "warning"),
    [
        ("ten (30) dollars per day", "words and figures"),
        ("one hundred dollars (EUR 100) per day", "currencies"),
        ("USD 100 per day capped at five hundred dollars ($800)", "words and figures"),
        ("over USD 25", "exact sum"),
    ],
)
def test_disputed_figures_remain_visible_but_do_not_set_a_cost(term, warning):
    text = f"The Buyer shall pay {term}."
    facts = Facts.from_json(facts_from_result(extract(text, locale="en")).to_json())
    amount = only(facts.amounts)
    assert amount.value is not None
    assert warning in amount.caution
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    answer = describe(graph, only(facts.norms).id)
    assert amount.caution in answer.notes
    assert only(answer.amounts).text == text[amount.start : amount.end]
    assert cost_of_delay(graph, amount.id, 10, Decimal(1000)) is None


@pytest.mark.parametrize("term", ["USD 100 plus VAT", "USD 100 plus interest", "3% above SOFR"])
def test_an_unknown_addend_does_not_disappear(term):
    facts = facts_from_result(extract(f"The Buyer shall pay {term}.", locale="en"))
    amount = only(facts.amounts)
    assert (amount.kind, amount.value) == ("formula", None)
    assert cost_of_delay(build_graph(facts), amount.id, 10, Decimal(1000)) is None


@pytest.mark.parametrize(
    "factors",
    [
        (Var("days", counts="day"), Var("weeks", counts="week")),
        (Var("days", counts="day"), Var("days", counts="day")),
        (Var("price", 0, 5), Var("fees", 10, 14)),
        (Var("amount"),),
        (Min((Var("price"), Var("fees"))),),
    ],
)
def test_a_single_base_and_duration_must_cover_the_entire_product(factors):
    builder = Builder("price and fees")
    builder.add("payment.term", builder.text, MoneyTerm(Mul((percent(5), *factors))))
    facts = builder.facts()
    amount = only(facts.amounts)
    assert amount.kind == "formula"
    assert cost_of_delay(build_graph(facts), amount.id, 3, Decimal(1000)) is None


def test_neither_alternative_alone_sets_the_charge():
    text = "The Buyer shall pay the greater of USD 500 and USD 100 per day."
    facts = facts_from_result(extract(text, locale="en"))
    assert [a.value for a in facts.amounts] == ["500", "100"]
    graph = build_graph(facts)
    assert all(cost_of_delay(graph, a.id, 10) is None for a in facts.amounts)


@pytest.mark.parametrize(
    ("each", "unit", "cost"),
    [("share", None, None), ("minute", None, None), ("business day", "business_day", 300)],
)
def test_only_supported_time_units_can_count_as_a_period_of_delay(each, unit, cost):
    text = f"The Buyer shall pay USD 100 per {each}."
    facts = facts_from_result(extract(text, locale="en"))
    amount = only(facts.amounts)
    assert (amount.kind, amount.per) == ("rate", unit)
    assert cost_of_delay(build_graph(facts), amount.id, 3) == cost


@pytest.mark.parametrize("trap", [True, False])
def test_invalid_saved_number_does_not_change_decimal_flags(trap):
    graph = ContractGraph({"doc": "text"})
    graph.add_node(Node("a", "amount", "x", attrs={"kind": "percent", "value": "unknown"}))
    with localcontext() as context:
        context.clear_flags()
        context.traps[InvalidOperation] = trap
        assert cost_of_delay(graph, "a", 3, Decimal(100)) is None
        assert not any(context.flags.values())


def test_a_second_partys_cap_does_not_limit_the_first():
    text = "The Buyer shall pay USD 100 per day and the Seller shall pay up to USD 500."
    facts = facts_from_result(extract(text, locale="en"))
    graph = build_graph(facts)
    buyer, seller = facts.norms
    rate, cap = facts.amounts
    assert only(describe(graph, buyer.id).amounts).text == "USD 100 per day"
    assert only(describe(graph, seller.id).amounts).text == "USD 500"
    assert cost_of_delay(graph, rate.id, 10) == 1000
    assert cost_of_delay(graph, cap.id, 10) is None


@pytest.mark.parametrize(
    "extra",
    [
        "and up to USD 500 for storage",
        "and a maximum of USD 500 in shipping costs",
        "and to refund up to USD 500 for expenses",
        "and to pay up to USD 500 for insurance",
    ],
)
def test_a_separate_allowance_is_not_a_cap_on_the_rate(extra):
    text = f"The Buyer shall pay USD 100 per day {extra}."
    facts = facts_from_result(extract(text, locale="en"))
    rate, cap = facts.amounts
    assert (rate.cap, cap.kind, cap.value) == (None, "cap", "500")
    assert text[rate.start : rate.end] == "USD 100 per day"
    assert text[cap.start : cap.end] == "USD 500"
    assert cost_of_delay(build_graph(facts), rate.id, 10) == 1000


@pytest.mark.parametrize(
    "words",
    [
        "for a maximum of",
        "including taxes, up to",
        "but in no event shall such charges exceed",
        "provided that the total amount shall not exceed",
        "but under no circumstances more than",
        "subject to a cap of",
    ],
)
def test_a_limit_on_the_same_charge_stays_with_its_action(words):
    quote = f"EUR 100 per day, {words} EUR 500"
    text = f"The Buyer shall pay {quote}."
    facts = facts_from_result(extract(text, locale="en"))
    rate = only(facts.amounts)
    graph = build_graph(facts)
    assert (rate.cap, rate.cap_currency) == ("500", "EUR")
    assert cost_of_delay(graph, rate.id, 10) == 500
    assert only(describe(graph, facts.norms[0].id).amounts).text == quote


@pytest.mark.parametrize("period", ["for any single day", "for each breach", "per month"])
def test_a_limit_that_resets_does_not_set_the_total(period):
    text = f"The Buyer shall pay USD 100 per day up to USD 500 {period}."
    facts = facts_from_result(extract(text, locale="en"))
    graph = build_graph(facts)
    assert facts.amounts
    assert all(cost_of_delay(graph, amount.id, 10) is None for amount in facts.amounts)


@pytest.mark.parametrize(
    ("phrase", "per", "price"),
    [
        ("for each working day", "business_day", 300),
        ("for every additional week", "week", 300),
        ("every two business days", None, None),
    ],
)
def test_a_period_can_immediately_follow_the_payment_term(phrase, per, price):
    quote = f"USD 100 {phrase}"
    builder = Builder(f"The Buyer shall pay {quote}.")
    builder.add("payment.term", "USD 100", MoneyTerm(Const(Quantity(Decimal(100), "USD"))))
    facts = builder.facts()
    amount = only(facts.amounts)
    assert facts.text[amount.start : amount.end] == quote
    assert (amount.kind, amount.per) == ("rate", per)
    assert cost_of_delay(build_graph(facts), amount.id, 3) == price


def test_a_bare_price_cannot_borrow_the_next_prices_unit():

    builder = Builder("The Buyer shall pay GBP 10 and GBP 20 per day.")
    for value in (10, 20):
        builder.add("money", f"GBP {value}", MoneyValue(Decimal(value), "GBP"))
    facts = builder.facts()
    assert [(a.kind, a.per) for a in facts.amounts] == [("fixed", None), ("rate", "day")]
