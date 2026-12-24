"""Tests for the check that a typed value is stated in a quote."""

import datetime
import time
from collections.abc import Callable
from decimal import Decimal, localcontext

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lexnext import DateValue, DurationValue, MoneyValue, PercentValue
from lexnext.ai.stated import (
    Value,
    readings_date,
    readings_duration,
    readings_money,
    readings_number,
    readings_percent,
    stated,
)

D = Decimal
READERS: list[Callable[[str], frozenset[object]]] = [
    readings_number,
    readings_money,
    readings_percent,
    readings_date,
    readings_duration,
]


def numbers(*values: str) -> frozenset[Decimal]:
    return frozenset(map(D, values))


def percents(*values: str) -> frozenset[PercentValue]:
    return frozenset(PercentValue(D(value)) for value in values)


def money(currency: str, *amounts: str) -> frozenset[MoneyValue]:
    """Amounts in one currency. "$" stands for the two readings of a bare dollar sign."""
    codes = (None, "USD") if currency == "$" else (currency,)
    return frozenset(MoneyValue(D(amount), code) for amount in amounts for code in codes)


def days(*counts: str) -> frozenset[DurationValue]:
    return frozenset(DurationValue(D(count), "day") for count in counts)


def lasting(count: str, unit: str, *, business: bool = False) -> frozenset[DurationValue]:
    return frozenset({DurationValue(D(count), unit, business)})


def dates(*parts: tuple[int | None, int | None, int | None]) -> frozenset[DateValue]:
    return frozenset(DateValue(*part) for part in parts)


@pytest.mark.parametrize("bad", [1.5, 1, "1", None, True])
def test_only_exact_values_can_be_checked(bad: object) -> None:
    with pytest.raises(TypeError):
        stated(bad, "1")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Grouping
        ("1,000,000", numbers("1000000")),
        ("1,000,000.25", numbers("1000000.25")),
        ("1.000.000,00", numbers("1000000")),
        ("1 000 000", numbers("1000000")),
        ("1\u00a0000\u202f000,50", numbers("1000000.5")),
        ("1'000'000", numbers("1000000")),
        ("10,00,000", numbers("1000000")),
        ("1,00,000.50", numbers("100000.5")),
        # Ambiguous separators
        ("1,000", numbers("1000")),
        ("1.000", numbers("1", "1000")),
        ("12,5", numbers("12.5")),
        ("0.500", numbers("0.5")),
        ("Section 12.3", numbers("12.3")),
        (".5", numbers("0.5")),
        ("５，０００", numbers("5000")),
        # Words
        ("fifty thousand", numbers("50000")),
        ("one hundred and fifty", numbers("150")),
        ("a hundred", numbers("100")),
        ("Twenty-Five", numbers("25")),
        ("twenty\u2011five", numbers("25")),
        ("twenty - five", numbers("25")),
        ("two hundred and fifty thousand", numbers("250000")),
        ("one million, two hundred thousand and five", numbers("1200005")),
        ("one billion two hundred million three thousand and four", numbers("1200003004")),
        ("nineteen hundred", numbers("1900")),
        ("two point five", numbers("2.5")),
        ("two dozen", numbers("24")),
        ("five crore", numbers("50000000")),
        ("one thousand million", numbers("1000000000")),
        ("one hundred thousand million", numbers("100000000000")),
        ("one thousand million, five hundred thousand", numbers("1000500000")),
        ("one thousand to two thousand million", numbers("1000000000", "2000000000")),
        # Fractions
        ("one-half", numbers("0.5")),
        ("three-quarters", numbers("0.75")),
        ("three quarters", numbers("0.75", "3")),
        ("1½", numbers("1.5")),
        ("2 1/2", numbers("2.5")),
        ("2-1/2", numbers("2.5")),
        ("two and one-half", numbers("2.5")),
        ("5 and a half", numbers("5.5")),
        ("one and a half million", numbers("1500000")),
        ("one hundred and 50/100", numbers("100.5")),
        # Scales
        ("5 million", numbers("5000000")),
        ("5bn", numbers("5000000000")),
        ("five (5) million", numbers("5000000")),
        ("two hundred (200) thousand", numbers("200000")),
        ("5 to 7 million", numbers("5000000", "7000000")),
        # Signs
        ("-5", numbers("-5")),
        ("\u22125", numbers("-5")),
        ("minus 5", numbers("5", "-5")),
        ("negative five", numbers("-5")),
        ("(5,000)", numbers("5000", "-5000")),
        ("$(5,000)", numbers("-5000")),
        ("five thousand (5,000)", numbers("5000")),
        # Several numbers
        ("thirty (60)", numbers("30", "60")),
        ("5-7", numbers("5", "7")),
        ("5\u20137", numbers("5", "7")),
        ("5\u20147", numbers("5", "7")),
        ("between five and ten", numbers("5", "10")),
        ("between one hundred and two hundred", numbers("100", "200")),
        ("two five-year terms", numbers("2", "5")),
        ("5, 6 and 7", numbers("5", "6", "7")),
    ],
)
def test_numbers(text: str, expected: frozenset[Decimal]) -> None:
    assert readings_number(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no figures here",
        "2024-03-01",
        "01/03/2024",
        "10:30",
        "1.2.3",
        "1,2345",
        "00123",
        "5, 000",
        "5 ,000",
        "1 / 2",
        "5 . 5",
        "10²",
        "15\u0332000",
        "1e5",
        "0x10",
        "A5",
        "COVID-19",
        "5a",
        "5m",
        "1st",
        "twenty-first",
        "one hundred first",
        "one third",
        "2/3",
        "24/7",
        "hundred and five",
        "several hundred five",
        "one two three",
        "twenty twenty-four",
        "5 million five hundred thousand",
        "9" * 1000,
    ],
)
def test_no_safe_number(text: str) -> None:
    assert readings_number(text) == frozenset()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$1.5 million", money("$", "1500000")),
        ("USD 5m", money("USD", "5000000")),
        ("USD5m", money("USD", "5000000")),
        ("£2bn", money("GBP", "2000000000")),
        ("$5 MM", money("$", "5000000")),
        ("US$5,000", money("USD", "5000")),
        ("U.S. $5,000", money("USD", "5000")),
        ("A$5", money("AUD", "5")),
        ("C$5", money("CAD", "5")),
        ("HK$5", money("HKD", "5")),
        ("AUD $5", money("AUD", "5")),
        ("5,000 euros", money("EUR", "5000")),
        ("5\u00a0000 €", money("EUR", "5000")),
        ("€5.000,00", money("EUR", "5000")),
        ("5,000 USD", money("USD", "5000")),
        ("$5,000 CAD", money("CAD", "5000")),
        ("$5,000 (USD)", money("USD", "5000")),
        ("five million Canadian dollars", money("CAD", "5000000")),
        ("ten thousand United States Dollars", money("USD", "10000")),
        ("5,000 pounds sterling", money("GBP", "5000")),
        ("Rs. 5,00,000", frozenset({MoneyValue(D(500000), None), MoneyValue(D(500000), "INR")})),
        ("¥500", frozenset(MoneyValue(D(500), code) for code in (None, "JPY", "CNY"))),
        ("R5,000", money("ZAR", "5000")),
        ("(R5,000.50)", money("ZAR", "5000.5", "-5000.5")),
        ("R5 million", money("ZAR", "5000000")),
        ("R5 000 000", money("ZAR", "5000000")),
        ("R5,000 to R7,000", money("ZAR", "5000", "7000")),
        ("R$5,000", money("BRL", "5000")),
        ("one thousand million dollars", money("$", "1000000000")),
        # Words and figures together
        ("fifty thousand dollars ($50,000)", money("$", "50000")),
        ("fifty thousand ($50,000) dollars", money("$", "50000")),
        ("fifty thousand\n($50,000)\ndollars", money("$", "50000")),
        ("fifty thousand dollars ($60,000)", money("$", "50000", "60000")),
        ("USD 50,000 (fifty thousand)", money("USD", "50000")),
        ("Five Million and No/100 Dollars ($5,000,000.00)", money("$", "5000000")),
        ("fifty thousand dollars and 50/100", money("$", "50000.5")),
        ("five dollars and fifty cents", money("$", "5.5")),
        ("50 cents", money("$", "0.5")),
        # Ranges
        ("$5 to $7 million", money("$", "5000000", "7000000")),
        ("$5-7 million", money("$", "5000000", "7000000")),
        ("$5M\u2013$7M", money("$", "5000000", "7000000")),
        ("5 to 7 dollars", money("$", "5", "7")),
        ("USD 5 EUR 6", money("USD", "5") | money("EUR", "6")),
        ("5 USD 7 EUR", money("USD", "5") | money("EUR", "7")),
        ("Section 5 USD 7,000", money("USD", "7000")),
        # Lists
        ("5, 7 and 10 dollars", money("$", "5", "7", "10")),
        ("five and seven hundred dollars", money("$", "700")),
        ("5 and 7 million dollars", money("$", "7000000")),
        ("Schedule 5 and 10 dollars", money("$", "10")),
        # Signs
        ("-$5", money("$", "-5")),
        ("$-5", money("$", "-5")),
        ("$(5,000)", money("$", "-5000")),
        ("($5,000)", money("$", "5000", "-5000")),
        ("$.05", money("$", "0.05")),
        ("$10,000/month", money("$", "10000")),
    ],
)
def test_money(text: str, expected: frozenset[MoneyValue]) -> None:
    assert readings_money(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Section 12.3",
        "5,000",
        "X$5",
        "5,000 pounds of flour",
        "THE 500",
        "$1, 000",
        "$1, 250,000",
        "$15 ,000",
        "$1S,000",
        "$l5,000",
        "$5.5.5",
        "R5",
        "Rule R5",
        "R5,00",
        "AR5,000",
        "$1 million 500 thousand",
        "$",
    ],
)
def test_no_safe_money(text: str) -> None:
    assert readings_money(text) == frozenset()


def test_currency_of_a_bare_dollar_sign() -> None:
    assert stated(MoneyValue(D(5), None), "$5")
    assert stated(MoneyValue(D(5), "USD"), "$5")
    for other in ("GBP", "CAD", "AUD"):
        assert not stated(MoneyValue(D(5), other), "$5")
    assert not stated(MoneyValue(D(5), None), "US$5")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5%", percents("5")),
        ("5 %", percents("5")),
        ("5 per cent", percents("5")),
        ("5.125%", percents("5.125")),
        ("1,5 %", percents("1.5")),
        ("five percent (5%)", percents("5")),
        ("five (5) percent", percents("5")),
        ("five percent (6%)", percents("5", "6")),
        ("50 basis points", percents("0.5")),
        ("50 bps", percents("0.5")),
        ("5-7%", percents("5", "7")),
        ("5\u20137%", percents("5", "7")),
        ("5% - 7%", percents("5", "7")),
        ("5% -7%", percents("5", "7")),
        ("between 5 and 7 percent", percents("5", "7")),
        ("5, 7 and 10%", percents("5", "7", "10")),
        ("rates of 5, 7 or 10 percent", percents("5", "7", "10")),
        ("Clause 5 and 10%", percents("10")),
        ("2 of 5 and 10%", percents("10")),
        ("one and one-half percent (1-1/2%)", percents("1.5")),
        ("one point five percent", percents("1.5")),
        ("half a percent", percents("0.5")),
        ("one-half of one percent (0.5%)", percents("0.5")),
        ("1/2 of 1%", percents("0.5")),
        ("one-tenth (1/10) of one percent", percents("0.1")),
        ("one one-hundredth of one percent", percents("0.01")),
        ("LIBOR+2.5%", percents("2.5")),
        ("LIBOR minus 0.5%", percents("0.5", "-0.5")),
        ("-0.5%", percents("-0.5")),
        ("(5)%", percents("-5")),
        ("(5%)", percents("5", "-5")),
        ("fifty (50) %", percents("50")),
        ("5", percents()),
        ("5 percentile", percents()),
        ("1 / 2 %", percents()),
        ("one third of one percent", percents()),
        ("66 2/3%", percents()),
    ],
)
def test_percent(text: str, expected: frozenset[PercentValue]) -> None:
    assert readings_percent(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "1 March 2024",
        "1\u00a0March\n2024",
        "1st March 2024",
        "March 1st, 2024",
        "March 1 2024",
        "March 1,2024",
        "Mar. 1, 2024",
        "MARCH 1, 2024",
        "the 1st day of March, 2024",
        "first day of March 2024",
        "this first (1st) day of March 2024",
        "March the first, twenty twenty-four",
        "the first day of March, two thousand and twenty-four",
        "the 1st of March in the year 2024",
        "2024-03-01",
        "2024/03/01",
        "2024-03-01T10:00",
        "1-Mar-2024",
        "01-MAR-24",
        "Mar 1 '24",
        "(1 March 2024)",
        "Section 5 and 1 March 2024",
        "1 March 2024 30 days",
    ],
)
def test_one_full_date(text: str) -> None:
    assert readings_date(text) == dates((2024, 3, 1))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("01/03/2024", dates((2024, 3, 1), (2024, 1, 3))),
        ("01.03.2024", dates((2024, 3, 1), (2024, 1, 3))),
        ("13/03/2024", dates((2024, 3, 13))),
        ("12/31/2024", dates((2024, 12, 31))),
        ("03/03/2024", dates((2024, 3, 3))),
        ("13/03/68", dates((2068, 3, 13))),
        ("13/03/69", dates((1969, 3, 13))),
        ("1 March 24", dates((2024, 3, 1), (None, 3, 1))),
        ("Mar-24", dates((2024, 3, None), (None, 3, 24))),
        ("March 2024", dates((2024, 3, None))),
        ("03/2024", dates((2024, 3, None))),
        ("2024-03", dates((2024, 3, None))),
        ("31 December", dates((None, 12, 31))),
        ("December 31 of each year", dates((None, 12, 31))),
        ("in March", dates((None, 3, None))),
        ("in 2024", dates((2024, None, None))),
        ("2024", dates((2024, None, None))),
        ("29 February 2024", dates((2024, 2, 29))),
        ("29 February", dates((None, 2, 29))),
        ("1-5 March 2024", dates((2024, 3, 1), (2024, 3, 5))),
        ("March 1-5, 2024", dates((2024, 3, 1), (2024, 3, 5))),
        ("between 1 and 5 March 2024", dates((2024, 3, 1), (2024, 3, 5))),
        ("30 or 31 March 2024", dates((2024, 3, 30), (2024, 3, 31))),
        ("on 1, 2 and 3 March 2024", dates((2024, 3, 1), (2024, 3, 2), (2024, 3, 3))),
        ("the 1st, 2nd, and 3rd of March", dates((None, 3, 1), (None, 3, 2), (None, 3, 3))),
        ("Section 5 and 10 March 2024", dates((2024, 3, 10))),
        ("10 and 5 March 2024", dates((2024, 3, 5))),
        ("1 March 2024 to 5 April 2025", dates((2024, 3, 1), (2025, 4, 5))),
        ("Section 5 March 10, 2024", dates((2024, 3, 10))),
        ("11 March 2024", dates((2024, 3, 11))),
        # No reading
        ("29 February 2023", dates()),
        ("30 February 2024", dates()),
        ("2/29/2023", dates()),
        ("2024-13-01", dates()),
        ("32 March 2024", dates()),
        ("111 March 2024", dates()),
        ("the last day of March 2024", dates()),
        ("the ____ day of March 2024", dates()),
        ("one hundred first day of March", dates()),
        ("the Tenant may 5 days later", dates()),
        ("2024 shares", dates()),
        ("$2024", dates()),
        ("11/12/13/14", dates()),
        ("5-7", dates()),
        ("Section 1.2.03", dates()),
    ],
)
def test_dates(text: str, expected: frozenset[DateValue]) -> None:
    assert readings_date(text) == expected


def test_full_date_does_not_state_a_partial_one() -> None:
    for partial in ((2024, 3, None), (None, 3, 1), (2024, None, None), (None, 3, None)):
        assert not stated(DateValue(*partial), "1 March 2024")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("30 days", days("30")),
        ("30days", days("30")),
        ("30\u2009days", days("30")),
        ("30\u2011day", days("30")),
        ("sixty days' notice", days("60")),
        ("30 calendar days", days("30")),
        ("30 day(s)", days("30")),
        ("thirty\n(30) days", days("30")),
        ("thirty (60) days", days("30", "60")),
        ("30 (thirty) days", days("30")),
        ("thirty days (30)", days("30")),
        ("(30) days", days("30")),
        ("30-60 days", days("30", "60")),
        ("five to seven days", days("5", "7")),
        ("not less than ten (10) nor more than sixty (60) days", days("10", "60")),
        ("5, 7 and 10 days", days("5", "7", "10")),
        ("within 5, 7, and 10 days", days("5", "7", "10")),
        ("five, seven or ten days", days("5", "7", "10")),
        ("thirty (30) or sixty (60) days", days("30", "60")),
        ("thirty (30) and sixty (60) days", days("30", "60")),
        (
            "periods of 30 and 60 business days",
            lasting("30", "day", business=True) | lasting("60", "day", business=True),
        ),
        ("Section 5 and 10 days", days("10")),
        ("Sections 5, 7 and 10 days", days("10")),
        ("Clause 4 of 5 and 10 days", days("10")),
        ("$5 and 10 days", days("10")),
        ("5, 10 days", days("10")),
        ("5, and 10 days", days("10")),
        ("10 and 5 days", days("5")),
        ("twenty and five days", days("5")),
        ("5 and thirty days", days("30")),
        ("within 1 and 2 years and 6 months", frozenset()),
        ("five days per week", days("5")),
        ("15 000 days", days("15000")),
        ("within 2024 and 30 days", days("30")),
        ("thirty (30) business days", lasting("30", "day", business=True)),
        ("5 Business Days", lasting("5", "day", business=True)),
        ("5 working days", lasting("5", "day", business=True)),
        ("five-banking-day period", lasting("5", "day", business=True)),
        ("12-month", lasting("12", "month")),
        ("a 12 month period", lasting("12", "month")),
        ("a period of three years", lasting("3", "year")),
        ("two (2) consecutive weeks", lasting("2", "week")),
        ("18 full calendar months", lasting("18", "month")),
        ("two five-year terms", lasting("5", "year")),
        ("a year", lasting("1", "year")),
        ("an hour", lasting("1", "hour")),
        ("a business day", lasting("1", "day", business=True)),
        ("one and a half years", lasting("1.5", "year")),
        ("a year and a half", lasting("1.5", "year")),
        ("1½ years", lasting("1.5", "year")),
        ("half a year", lasting("0.5", "year")),
        ("three quarters of a year", lasting("0.75", "year")),
        ("three quarters", lasting("3", "quarter")),
        ("3 fiscal quarters", lasting("3", "quarter")),
        ("30 seconds", lasting("30", "second")),
        ("24h", lasting("24", "hour")),
        ("1 year or 6 months", lasting("1", "year") | lasting("6", "month")),
        # No reading
        ("one year and six months", frozenset()),
        ("2 years, 6 months", frozenset()),
        ("2 hours 30 minutes", frozenset()),
        ("$500 a month", frozenset()),
        ("twice a year", frozenset()),
        ("each year", frozenset()),
        ("a second", frozenset()),
        ("thirty second", frozenset()),
        ("third year", frozenset()),
        ("5th year", frozenset()),
        ("ten trading days", frozenset()),
        ("30/60 days", frozenset()),
        ("5 dollars", frozenset()),
    ],
)
def test_durations(text: str, expected: frozenset[DurationValue]) -> None:
    assert readings_duration(text) == expected


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (D(5000), "15,000"),
        (D(15), "15,000"),
        (D(0), "15,000"),
        (D(15), "15 000"),
        (D(15), "15.5"),
        (D(5), "$5 million"),
        (D(-3), "2024-03-01"),
        (D(5), "twenty-five"),
        (D(20), "twenty-five"),
        (D(100), "one hundred and fifty"),
        (D(1000), "one thousand five hundred"),
        (MoneyValue(D(5000), "USD"), "$5,000,000"),
        (MoneyValue(D(5), "USD"), "$5,000,000"),
        (MoneyValue(D(5), "USD"), "$5 million"),
        (MoneyValue(D(5), "USD"), "$5.50"),
        (MoneyValue(D(5), "USD"), "$5 to $7 million"),
        (MoneyValue(D(50000), "USD"), "fifty thousand dollars and 50/100"),
        (MoneyValue(D("0.5"), "USD"), "five dollars and fifty cents"),
        (MoneyValue(D(5), "USD"), "£5"),
        (MoneyValue(D(7), "USD"), "rises by $500 to 7 people"),
        (PercentValue(D(5)), "15%"),
        (PercentValue(D(5)), "0.5%"),
        (PercentValue(D(5)), "one point five percent"),
        (PercentValue(D(5125)), "5.125%"),
        (PercentValue(D(1)), "one-half of one percent"),
        (PercentValue(D(50)), "50 basis points"),
        (PercentValue(D("0.5")), "5 and a half percent"),
        (DateValue(2024, 3, 1), "11 March 2024"),
        (DateValue(2024, 3, 1), "March 2024"),
        (DateValue(2024, 1, 3), "2024-03-01"),
        (DurationValue(D(15), "day"), "115 days"),
        (DurationValue(D(30), "day"), "30 business days"),
        (DurationValue(D(30), "day", True), "30 days"),
        (DurationValue(D(30), "day", True), "30 calendar days"),
        (DurationValue(D(1), "month"), "30 days"),
        (DurationValue(D(12), "month"), "one year"),
        (DurationValue(D(1), "year"), "one year and six months"),
        (DurationValue(D(1), "year"), "half a year"),
    ],
)
def test_never_accepted(value: Value, text: str) -> None:
    assert not stated(value, text)


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (D("12.30"), "Section 12.3"),
        (MoneyValue(D("50000.00"), "USD"), "a fee of fifty thousand dollars ($50,000) is payable"),
        (PercentValue(D("5.50")), "interest at 5.5% per annum"),
        (DateValue(2024, 3, 1), "effective as of March 1, 2024 (the \u201cEffective Date\u201d)"),
        (DurationValue(D(30), "day"), "within thirty\n(30) days\u2019 written notice"),
    ],
)
def test_stated_dispatches_on_type(value: Value, text: str) -> None:
    assert stated(value, text)


def test_decimal_context_of_the_caller_does_not_matter() -> None:
    with localcontext() as context:
        context.prec = 2
        assert stated(D("1234567.89"), "1,234,567.89")
        assert stated(MoneyValue(D(1234567), "USD"), "$1.234567 million")
        assert not stated(D(1200000), "1,234,567.89")


ADVERSARIAL = {
    "digits": "1" * 100_000,
    "spaces": "thirty" + " " * 100_000 + "days",
    "number words": "one hundred and " * 100_000,
    "falling scales": "one thousand and " * 30_000,
    "scales": "million " * 30_000,
    "tens": "thirty " * 30_000,
    "spoken decimals": "one point " + "two " * 100_000,
    "halves": "half " * 30_000,
    "comma groups": "1" + ",000" * 50_000,
    "space groups": "1" + " 000" * 50_000,
    "commas": "," * 100_000,
    "dots": "1.2." * 30_000,
    "dashes": "5-" * 30_000,
    "slashes": "1/" * 30_000,
    "brackets": "(" * 100_000,
    "restatements": "five (5) " * 30_000,
    "ranges": "5 or " * 30_000 + "6 days",
    "lists": "1" + ", 2" * 30_000 + " and 3 days",
    "rising lists": ", ".join(map(str, range(30_000))) + " and 30000 days",
    "codes": "USD " * 30_000,
    "signs": "$" * 100_000,
    "articles": "a " * 30_000,
    "months": "1 March " * 30_000,
    "letters": "a" * 100_000,
}


@pytest.mark.parametrize("name", ADVERSARIAL)
def test_long_inputs_are_read_in_linear_time(name: str) -> None:
    start = time.perf_counter()
    for reader in READERS:
        reader(ADVERSARIAL[name])
    # Generous: Windows on GitHub needs 22 seconds for one. Quadratic behaviour would take minutes.
    assert time.perf_counter() - start < 60


FRAGMENTS = st.sampled_from(
    [
        "1",
        "5",
        "30",
        "000",
        "2024",
        "1.000",
        "1,000",
        ",",
        ".",
        "'",
        "-",
        "–",
        "—",
        "/",
        "(",
        ")",
        "[",
        "$",
        "US$",
        "£",
        "€",
        "%",
        "½",
        "²",
        "٣",
        "USD",
        "EUR",
        "Rs.",
        "dollars",
        "cents",
        "one",
        "two",
        "twenty",
        "hundred",
        "thousand",
        "million",
        "and",
        "a",
        "an",
        "half",
        "quarter",
        "quarters",
        "third",
        "of",
        "to",
        "or",
        "between",
        "point",
        "no",
        "minus",
        "percent",
        "basis",
        "points",
        "business",
        "days",
        "day",
        "second",
        "year",
        "years",
        "months",
        "March",
        "May",
        "1st",
        "first",
        "the",
        "per",
        "m",
        "bn",
        "_",
        "\u200b",
    ]
)
VALUES: list[Value] = [
    D(5),
    MoneyValue(D(5), "USD"),
    PercentValue(D(5)),
    DateValue(2024, 3, 1),
    DurationValue(D(30), "day"),
]


@given(st.text())
def test_never_raises_on_any_text(text: str) -> None:
    for value in VALUES:
        assert stated(value, text) in (True, False)


@given(st.lists(st.tuples(FRAGMENTS, st.sampled_from(["", " ", "\n", "  "])), max_size=25))
def test_never_raises_on_contract_like_text(parts: list[tuple[str, str]]) -> None:
    text = "".join(fragment + space for fragment, space in parts)
    for reader in READERS:
        assert isinstance(reader(text), frozenset)


@given(st.integers(0, 10**15))
def test_grouped_figures_have_one_reading(number: int) -> None:
    for text in (f"{number:,}", f"{number:,}".replace(",", " "), f"the sum of {number:,}."):
        assert readings_number(text) == {D(number)}
    assert readings_money(f"£{number:,}.50") == {MoneyValue(D(number) + D("0.5"), "GBP")}


SMALL = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def in_words(number: int) -> str:
    for size, name in (
        (10**9, "billion"),
        (10**6, "million"),
        (1000, "thousand"),
        (100, "hundred"),
    ):
        if number >= size:
            head, rest = divmod(number, size)
            joiner = " and " if rest < 100 else " "
            return f"{in_words(head)} {name}" + (joiner + in_words(rest) if rest else "")
    if number < 20:
        return SMALL[number]
    return TENS[number // 10] + (f"-{SMALL[number % 10]}" if number % 10 else "")


@given(st.integers(0, 10**12 - 1))
def test_numbers_in_words_have_one_reading(number: int) -> None:
    words = in_words(number)
    assert readings_number(words) == {D(number)}
    assert readings_duration(f"{words.title()} ({number:,}) days") == {
        DurationValue(D(number), "day")
    }


@given(st.dates())
def test_written_dates_have_one_reading(day: datetime.date) -> None:
    expected = {DateValue(day.year, day.month, day.day)}
    assert readings_date(day.isoformat()) == expected
    if 1800 <= day.year < 2200:
        assert readings_date(f"{day.day} {day:%B} {day.year}") == expected
        assert readings_date(f"{day:%B} {day.day}, {day.year}") == expected
