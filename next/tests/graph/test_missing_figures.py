# SPDX-License-Identifier: MIT
"""A printed unit survives a blank. A missing amount never sets a charge."""

from dataclasses import replace
from decimal import Decimal

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Facts,
    build_graph,
    cost_of_delay,
    describe,
    facts_from_result,
)

from .test_read_result import only


def _read(phrase, locale="en", kinds=None):
    text = f"The Buyer shall pay {phrase}."
    result = extract(text, locale=locale, kinds=kinds)
    facts = Facts.from_json(facts_from_result(result).to_json())
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    return facts, graph


@pytest.mark.parametrize(
    ("phrase", "kind", "currency", "unit"),
    [
        ("£___", "fixed", "GBP", None),
        ("EUR ___", "fixed", "EUR", None),
        ("US$[ ]", "fixed", "USD", None),
        ("***** dollars (US$*****)", "fixed", "USD", None),
        ("AUD *** per business day", "rate", "AUD", "business_day"),
        ("$[***] per hour", "rate", "USD", "hour"),
        ("_____ dollars per year", "rate", "USD", "year"),
        ("____%", "percent", None, None),
        ("____% per day", "rate", None, "day"),
    ],
)
def test_a_blank_has_a_unit_and_an_exact_quote_but_no_value(phrase, kind, currency, unit):
    facts, graph = _read(phrase)
    amount = only(facts.amounts)
    assert (amount.kind, amount.currency, amount.per) == (kind, currency, unit)
    assert amount.value is None
    assert "blank" in amount.caution
    assert facts.text[slice(*amount.range)] == phrase
    match = describe(graph, only(facts.norms).id)
    assert only(match.amounts).text == phrase
    assert amount.caution in match.notes
    for delay in (0, 1, 999):
        assert cost_of_delay(graph, amount.id, delay, Decimal("500")) is None


@pytest.mark.parametrize(
    ("locale", "currency", "source"),
    [("en", "USD", "assumed"), ("en-CA", "CAD", "locale"), ("en-AU", "AUD", "locale")],
)
def test_unqualified_dollar_blank_keeps_the_currency_warning(locale, currency, source):
    facts, _ = _read("$[***]", locale)
    amount = only(facts.amounts)
    assert amount.currency == currency
    assert source in amount.caution
    assert currency in amount.caution


@pytest.mark.parametrize("kinds", [{"payment"}, {"money"}, {"payment", "money"}])
def test_either_reader_can_preserve_currency_if_the_other_is_absent(kinds):
    facts, graph = _read("EUR ___ per hour", kinds=kinds)
    amount = only(facts.amounts)
    assert (amount.value, amount.currency, amount.per) == (None, "EUR", "hour")
    assert "blank" in amount.caution
    assert cost_of_delay(graph, amount.id, 2) is None


def test_a_missing_limit_cannot_make_the_rate_unlimited():
    facts, graph = _read("GBP 10 a day up to GBP ____")
    rate, cap = facts.amounts
    assert (cap.kind, cap.currency, cap.value) == ("cap", "GBP", None)
    assert "blank" in cap.caution
    assert "limit" in rate.caution
    assert cost_of_delay(graph, rate.id, 10) is None


@pytest.mark.parametrize(
    "phrase",
    [
        "the higher of USD _____ and USD 75",
        "US$[***] or $10,000, whichever is the higher",
        "GBP ____ plus VAT",
        "____% of the net price",
    ],
)
def test_a_blank_operand_does_not_leave_a_standalone_charge(phrase):
    facts, graph = _read(phrase)
    amount = only(facts.amounts)
    assert amount.kind == "formula"
    assert amount.value is None
    assert amount.currency is None
    assert "blank" in amount.caution
    assert only(describe(graph, only(facts.norms).id).amounts).text == phrase
    assert cost_of_delay(graph, amount.id, 1, Decimal("500")) is None


def test_a_real_zero_is_not_an_empty_field():
    facts, _ = _read("NZD 0")
    amount = only(facts.amounts)
    assert (amount.kind, amount.currency, amount.value) == ("fixed", "NZD", "0")
    assert amount.caution is None


def test_an_unknown_typed_value_is_not_automatically_a_blank():
    result = extract("The Buyer shall pay USD ____.", locale="en", kinds={"money"})
    money = only(result.of_kind("money"))
    without_hint = replace(result, extractions=(replace(money, attributes=()),))
    assert not facts_from_result(without_hint).amounts
