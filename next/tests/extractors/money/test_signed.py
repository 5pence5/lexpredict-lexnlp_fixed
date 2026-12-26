# ruff: noqa: RUF001 - distinguish a mathematical minus from a hyphen
"""Signs, ranges and the operands of calculations. All examples are invented."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext import MoneyValue, PercentValue
from lexnext.extractors.money import analyse, money
from lexnext.extractors.money.plugin import MoneyExtractor, register
from lexnext.testing import engine_for


@pytest.mark.parametrize(
    ("phrase", "value"),
    [
        ("-$123.45", "-123.45"),
        ("−€1 234,50", "-1234.50"),
        ("USD -100", "-100"),
        ("$-1.5 million", "-1500000"),
        ("£−3 10s 6d.", "-3.525"),
        ("-12,30 EUR", "-12.3"),
        ("negative five dollars (-$5)", "-5"),
        ("negative 0.50%", "-0.005"),
        ("−25 bps", "-0.0025"),
        ("-€1.500", "-1500"),
    ],
)
def test_negative_amount_keeps_the_sign_in_every_reading(phrase: str, value: str) -> None:
    text = f"The adjustment is {phrase} today."
    found = analyse(text)
    (mention,) = found.mentions
    (term,) = found.terms
    assert text[mention.start : mention.end] == phrase
    assert mention.issues.count("minus_sign_before") == 1
    assert mention.quantity is not None
    assert mention.quantity.value == term.term.evaluate().value == Decimal(value)
    assert all(q.value < 0 for q in mention.alternatives)


@pytest.mark.parametrize(
    ("text", "lower", "upper"),
    [
        ("-$5 to $7", "-5", "7"),
        ("from -$5 to -3", "-5", "-3"),
        ("-$5--$3", "-5", "-3"),
        ("from -5% to -3%", "-0.05", "-0.03"),
        ("between −5 and −2 percent", "-0.05", "-0.02"),
        ("-5%–-2%", "-0.05", "-0.02"),
        ("between -25 and 5 bps", "-0.0025", "0.0005"),
        ("-1.5 to -1 million dollars", "-1500000", "-1000000"),
        ("-$1.5 to $2 million", "-1500000", "2000000"),
        ("-$10000 to $2 million", "-10000", "2000000"),
        ("[0.01]% - [1.00]%", "0.0001", "0.01"),
        ("$5-$10", "5", "10"),
        ("$5 -$10", "5", "10"),
        ("$5 million -$10 million", "5000000", "10000000"),
    ],
)
def test_ranges_keep_both_endpoints_and_share_the_unit(text: str, lower: str, upper: str) -> None:
    found = analyse(text)
    assert [m.range_end for m in found.mentions] == ["low", "high"]
    assert [t.term.bound for t in found.terms] == ["range_low", "range_high"]
    assert [t.term.evaluate().value for t in found.terms] == [Decimal(lower), Decimal(upper)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("-$12 minus $5", "-17"),
        ("$20 minus -$10", "30"),
        ("$20 minus $-10", "30"),
        ("$5 million −$1 million", "4000000"),
        ("$12 −$5", "7"),
        ("$12 − $5", "7"),
        ("EBITDA −$100", "400"),
    ],
)
def test_subtraction_and_unary_minus(text: str, expected: str) -> None:
    (found,) = analyse(text).terms
    result = found.term.evaluate({"EBITDA": money(500, "USD")})
    assert result.value == Decimal(expected)


def test_identifiers_bullets_brackets_and_empty_cells() -> None:
    assert not analyse("See RM-83A_6-20-2019.pdf").mentions
    for text in ("- $5", "The deposit ($5) is due.", "5 - $5", "negative\n\n$5"):
        (mention,) = analyse(text).mentions
        assert text[mention.start : mention.end] == "$5"
        assert mention.quantity == money(5, "USD")
    (nil,) = analyse("$ -").mentions
    assert nil.quantity == money(0, "USD")


def test_signs_reach_the_engine_with_or_without_terms() -> None:
    engine = engine_for(MoneyExtractor(), register)
    text = "Fees: -$500 and negative 1%."
    kinds = {"money", "percent"}
    simple = engine.extract(text, locale="en", kinds=kinds)
    full = engine.extract(text, locale="en")
    payment, rate = simple
    assert [(m.text, m.value) for m in full if m.kind in kinds] == [
        (m.text, m.value) for m in simple
    ]
    assert payment.text == "-$500"
    assert payment.value == MoneyValue(Decimal("-500"), "USD")
    assert payment.alternatives
    for alternative in payment.alternatives:
        assert isinstance(alternative, MoneyValue)
        assert alternative.amount == -500
    assert rate.text == "negative 1%"
    assert rate.value == PercentValue(Decimal("-1"))
