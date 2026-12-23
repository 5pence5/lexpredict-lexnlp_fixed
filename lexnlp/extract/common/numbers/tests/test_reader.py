from decimal import Decimal
from random import Random

import pytest
from num2words import num2words

from lexnlp.extract.common.numbers.reader import NumberReader, find_decimal_separator, parse_digits, read_numbers


def values(text, language, **options):
    return [number.value for number in NumberReader(text, language, **options).numbers]


@pytest.mark.parametrize("language", ["en", "de", "es", "pt"])
def test_reads_back_what_num2words_writes(language):
    random = Random(1)
    numbers = [*range(130), *(random.randrange(10 ** random.randint(3, 11)) for _ in range(400))]
    code = "pt_BR" if language == "pt" else language
    wrong = [(n, num2words(n, lang=code)) for n in numbers if values(num2words(n, lang=code), language) != [n]]
    assert wrong == []


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "Two Million Five Hundred Thousand", ["2500000"]),
        ("en", "four and one-half million", ["4500000"]),
        ("en", "two million and a half", ["2500000"]),
        ("en", "one hundred and 78/100", ["100.78"]),
        ("en", "ninety-seven point five", ["97.5"]),
        ("en", "between ten thousand and twenty thousand", ["10000", "20000"]),
        ("en", "one two three", ["1", "2", "3"]),
        ("en", "4 1/4, 5-7/8 and 6⅝", ["4.25", "5.875", "6.625"]),
        ("en", "10,00,000 and 2.5 crore", ["1000000", "25000000"]),
        ("en", "5.3.1 and 1/1/2010 and EX_10", []),
        ("en", "$25mm in pipes of 25mm", ["25000000", "25"]),
        ("de", "1,5 Mio. EUR und zweihundertfünfzigtausend Euro", ["1500000", "250000"]),
        ("de", "Fr. 2'000.-- und 5.000,- EUR", ["2000", "5000"]),
        ("de", "anderthalb Millionen, zweieinhalb, zwei Drittel", ["1500000", "2.5", str(Decimal(2) / 3)]),
        ("es", "cuatro mil quinientos noventa y cuatro millones", ["4594000000"]),
        ("es", "dos mil millones y un millón y medio", ["2000000000", "1500000"]),
        ("pt", "cento e cinqüenta mil", ["150000"]),
        ("pt", "um milhão trezentos e vinte e cinco mil", ["1325000"]),
        ("pt", "25 000 000 000", ["25000000000"]),
    ],
)
def test_numbers(language, text, expected):
    assert values(text, language) == [Decimal(value) for value in expected]


@pytest.mark.parametrize(
    ("digits", "decimal", "expected"),
    [
        ("1,234.56", ".", ("1234.56", None)),
        ("1.234,56", ".", ("1234.56", None)),
        ("1.500", ".", ("1.500", "1500")),
        ("1.500", ",", ("1500", "1.500")),
        ("0.500", ",", ("0.500", None)),
        ("6'030,811.00", ".", ("6030811.00", None)),
        ("261'834,000", ".", ("261834000", None)),
        ("1.234.567", ".", ("1234567", None)),
        ("5,000,00", ".", ("5000.00", None)),
        (".75", ".", ("0.75", None)),
    ],
)
def test_parse_digits(digits, decimal, expected):
    assert parse_digits(digits, decimal) == tuple(value and Decimal(value) for value in expected)


def test_parse_digits_rejects_section_numbers():
    assert parse_digits("5.3.1", ".") is None


def test_decimal_separator_of_a_text():
    assert find_decimal_separator("$1,500.50 y $2,000,000") == "."
    assert find_decimal_separator("1.500,50 € y 2.000.000 €") == ","
    assert find_decimal_separator("1.500 €") is None


def test_ordinals_only_in_lists_of_all_numbers():
    text = "the first and twenty-fifth of a dozen"
    assert [number.value for number in read_numbers(text, "en")] == [1, 25, 12]
    assert values("the first", "en") == []


def test_very_long_numbers_keep_every_digit():
    assert values("1" * 35, "es") == [Decimal("1" * 35)]
    assert values("5" * 500, "en") == []
