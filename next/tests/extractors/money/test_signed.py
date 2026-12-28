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
        ("from 5\nto 8 percent", "0.05", "0.08"),
        ("between -1\nand 1 percent", "-0.01", "0.01"),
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


@pytest.mark.parametrize("separator", ["\t", " | "])
@pytest.mark.parametrize(
    ("printed", "value"),
    [
        ("(1,234)", "-1234"),
        ("($1,234)", "-1234"),
        ("$ (1,234)", "-1234"),
        ("(5)", "-5"),
        ("−1,234", "-1234"),
        ("-1 234,56", "-1234.56"),
        ("(1.234,56)", "-1234.56"),
        ("(1\u202f234,56)", "-1234.56"),
        ("($ 1 234.56)", "-1234.56"),
        ("12 345 678", "12345678"),
        ("$-500", "-500"),
    ],
)
def test_signed_table_cell_keeps_its_span_and_header(
    separator: str, printed: str, value: str
) -> None:
    text = ("Item|Quantity|Amount (CAD)\nReturn|(75)|" + printed + "*\nSales|80|$2,000").replace(
        "|", separator
    )
    found = analyse(text)
    first, second = found.mentions
    assert text[first.start : first.end] == printed
    assert first.quantity == money(Decimal(value), "CAD")
    assert first.currency_basis == "table"
    assert not first.alternatives
    if "(" in printed:
        assert first.issues == ("accounting_parentheses",)
    elif first.quantity.value < 0:
        assert first.issues == ("minus_sign_before",)
    assert second.quantity == money(2000, "CAD")
    assert [t.term.evaluate() for t in found.terms] == [first.quantity, second.quantity]


def test_mixed_columns_and_an_explicit_currency() -> None:
    text = "Item | Amount (CAD) | Change (%)\nA | (€1 234,56) | (2.5%)\nB | $250 | -1.25"
    a, b, c, d = analyse(text).mentions
    assert a.quantity == money("-1234.56", "EUR")
    assert a.currency_basis == "stated"
    assert b.quantity is not None
    assert b.quantity.percent == Decimal("-2.5")
    assert c.quantity == money(250, "CAD")
    assert d.quantity is not None
    assert d.quantity.percent == Decimal("-1.25")


def test_a_tab_separates_a_count_from_a_negative_price_and_rate() -> None:
    text = (
        "Item\tQuantity\tAmount (CAD thousands)\tChange (%)\n"
        "M\t25\t-$720.84\t-2.74%\n"
        "K\t12\t(55.25)\t−18.78%\n"
        "B\t1000\t34.90\t(1.43%)"
    )
    found = analyse(text)
    assert [text[m.start : m.end] for m in found.mentions] == [
        "-$720.84",
        "-2.74%",
        "(55.25)",
        "−18.78%",
        "34.90",
        "(1.43%)",
    ]
    assert [t.term.evaluate().value for t in found.terms] == [
        -720840,
        Decimal("-0.0274"),
        -55250,
        Decimal("-0.1878"),
        34900,
        Decimal("-0.0143"),
    ]
    assert all(m.range_end is None for m in found.mentions)


def test_a_negative_figure_printed_in_full_does_not_borrow_another_million() -> None:
    text = "Item | Amount ($m)\nA | ($1,000,000)\nB | -2,000,000\nC | ($12.5)\nD | $-1.25"
    found = analyse(text)
    assert [m.quantity.value for m in found.mentions if m.quantity] == [
        -1_000_000,
        -2_000_000,
        -12_500_000,
        -1_250_000,
    ]
    assert ["scale_from_heading" in m.issues for m in found.mentions] == [False, False, True, True]


def test_a_point_keeps_the_same_meaning_on_both_sides_of_zero() -> None:
    text = "Item | Balance (€)\nA | (1.250)\nB | 1.250\nC | -1.250"
    found = analyse(text)
    assert [m.quantity.value for m in found.mentions if m.quantity] == [-1250, 1250, -1250]
    assert [m.alternatives[0].value for m in found.mentions] == [
        Decimal("-1.25"),
        Decimal("1.25"),
        Decimal("-1.25"),
    ]


def test_accounting_parentheses_require_a_table() -> None:
    text = "The minimum ($1,000)\nThe maximum ($3,000)"
    assert [m.quantity for m in analyse(text).mentions] == [money(1000, "USD"), money(3000, "USD")]
    for template in [
        "Item Amount ($)\nLoss (1,000)\nProfit 2,000",
        "Item Amount ($)\nLoss ($1,000)\nProfit $2,000",
        "Amount ($) | (1,000) | 2,000\nCosts ($) | 200 | 300",
        "Budget ($)\n(1,000)\n2,000\n",
    ]:
        found = analyse(template)
        assert [m.quantity for m in found.mentions[:2]] == [money(-1000, "USD"), money(2000, "USD")]
