import itertools
import time
from decimal import Decimal

import pytest

from lexnlp.extract.common.numbers.expressions import (
    ASSUMED,
    DEFINED,
    MEASURES,
    MONEY,
    PERCENT,
    RATIO,
    REGION,
    STATED,
    read_quantities,
)


def found(text, language, *kinds, region=None):
    """Source, value and unit; for ratios the right side."""
    return [
        (text[q.start : q.end], f"{q.value.normalize():f}", q.unit or f"{q.right.normalize():f}")
        for q in read_quantities(text, language, region)
        if q.kind in kinds
    ]


def check(text, language, expected, *kinds):
    assert found(text, language, *kinds) == [tuple(item) for item in expected]


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        # currencies before the number
        ("en", "USD370,000 or USD $30,000", [("USD370,000", "370000", "USD"), ("USD $30,000", "30000", "USD")]),
        ("en", "Cdn. $5 and HK$ 500", [("Cdn. $5", "5", "CAD"), ("HK$ 500", "500", "HKD")]),
        ("en", "a $500 fee, Schedule A $600", [("$500", "500", "USD"), ("$600", "600", "USD")]),
        ("en", "Rs. 5,00,000", [("Rs. 5,00,000", "500000", "INR")]),
        ("en", "\n$\n\n117,000,000\n", [("$\n\n117,000,000", "117000000", "USD")]),
        ("de", "Fr. 500 und 95.000 DM", [("Fr. 500", "500", "CHF"), ("95.000 DM", "95000", "DEM")]),
        ("es", "US$ 6'030,811.00", [("US$ 6'030,811.00", "6030811", "USD")]),
        ("pt", "R$1.500,00", [("R$1.500,00", "1500", "BRL")]),
        # and behind it
        ("en", "$55 CAD, 5 RMB", [("$55 CAD", "55", "CAD"), ("5 RMB", "5", "CNY")]),
        ("en", "3.000 €", [("3.000 €", "3000", "EUR")]),
        ("en", "five dollars and fifty cents", [("five dollars and fifty cents", "5.5", "USD")]),
        ("en", "Fifteen cents (15c) per ton", [("Fifteen cents (15c)", "0.15", "USD")]),
        ("es", "mil pesos 17/100 M.N.", [("mil pesos 17/100 M.N.", "1000.17", "MXN")]),
        ("pt", "cinco reais e oitenta centavos", [("cinco reais e oitenta centavos", "5.8", "BRL")]),
        ("es", "la suma de $1.500.000 M/CTE", [("$1.500.000 M/CTE", "1500000", "COP")]),
        (
            "es",
            "S/ 1,500.00 (mil quinientos con 00/100 soles) al mes",
            [("S/ 1,500.00 (mil quinientos con 00/100 soles)", "1500", "PEN")],
        ),
        (
            "es",
            "S/. 92, 700.00 (Noventa y dos mil setecientos con 00/100 soles)",
            [("S/. 92, 700.00 (Noventa y dos mil setecientos con 00/100 soles)", "92700", "PEN")],
        ),
        (
            "es",
            "$27'000,507.024 (Veintisiete millones quinientos siete pesos, 024/100 M.N.)",
            [("$27'000,507.024 (Veintisiete millones quinientos siete pesos, 024/100 M.N.)", "27000507.024", "MXN")],
        ),
        ("es", "arriendo de 300 UF mensuales", [("300 UF", "300", "CLF")]),
        ("es", "Pagará US$ 5 y $1.500", [("US$ 5", "5", "USD"), ("$1.500", "1500", "USD")]),
        ("de", "TEUR 25 und 1.250 T€", [("TEUR 25", "25000", "EUR"), ("1.250 T€", "1250000", "EUR")]),
        (
            "de",
            "5.000 EUR (in Worten: fünftausend Euro)",
            [("5.000 EUR (in Worten: fünftausend Euro)", "5000", "EUR")],
        ),
        ("de", "Die Kosten 2023 sind bekannt.", []),
        ("de", "Preis: 1.200 Stück", []),
        # signs
        (
            "en",
            "-$500, $-500 and $(2.2) million",
            [("-$500", "-500", "USD"), ("$-500", "-500", "USD"), ("$(2.2) million", "-2200000", "USD")],
        ),
        # ranges
        ("en", "$5 to $10 million", [("$5", "5000000", "USD"), ("$10 million", "10000000", "USD")]),
        ("en", "$500 to $1 million", [("$500", "500", "USD"), ("$1 million", "1000000", "USD")]),
        ("en", "US$5-10 million", [("US$5", "5000000", "USD"), ("10 million", "10000000", "USD")]),
        ("es", "entre 5 y 10 euros", [("5", "5", "EUR"), ("10 euros", "10", "EUR")]),
        # written twice
        (
            "en",
            "One Million Dollars ($1,000,000)",
            [("One Million Dollars ($1,000,000)", "1000000", "USD")],
        ),
        (
            "en",
            "One Million Dollars ($1,000,001)",
            [("One Million Dollars", "1000000", "USD"), ("$1,000,001", "1000001", "USD")],
        ),
        ("pt", "R$ 50,00 (cinqüenta reais)", [("R$ 50,00 (cinqüenta reais)", "50", "BRL")]),
        # a price needs no currency, other numbers behind the word are no prices
        ("en", "Exercise Price per Share: 23.62", [("23.62", "23.62", "USD")]),
        ("en", "the Final Stock Price for such company, minus (2) the Initial Stock Price", []),
        ("en", "a closing bid price in its Principal Market for more than 3 consecutive Trading Days", []),
        ("en", "Cost Savings 1. insurance", []),
        # other meanings
        ("en", "BBD2 lease, THE 500, Section 3.18 Real Property, 5,000 pounds of steel", []),
        ("pt", "nos termos do $ 2º do art. 30", []),
        ("de", "Abgasnorm Euro 5, § 5 Abs. 2", []),
    ],
)
def test_money(language, text, expected):
    check(text, language, expected, MONEY)


@pytest.mark.parametrize(
    ("text", "language", "region", "code", "basis"),
    [
        ("Pay $500.", "en", None, "USD", ASSUMED),
        ("Pay $500.", "en", "CA", "CAD", REGION),
        ("Pay US$500.", "en", "CA", "USD", STATED),
        ("All dollar amounts are in lawful money of Canada. Pay $500.", "en", None, "CAD", DEFINED),
        ('"$" means Australian dollars. Pay $500.', "en", None, "AUD", DEFINED),
        ("El precio es de $500.00 pesos, moneda nacional.", "es", None, "MXN", REGION),
        ("Pagará 500 pesos.", "es", "CO", "COP", REGION),
        ("Pagará 500 pesos.", "es", None, None, ASSUMED),
    ],
)
def test_what_a_dollar_or_a_peso_is(text, language, region, code, basis):
    [money] = read_quantities(text, language, region)
    assert (money.unit, money.basis) == (code, basis)


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "fifty percent (50%)", [("fifty percent (50%)", "50")]),
        ("en", "five (5%) percent", [("five (5%) percent", "5")]),
        ("en", "fifty percent (60%)", [("fifty percent", "50"), ("60%", "60")]),
        ("en", "one-half of one percent", [("one-half of one percent", "0.5")]),
        ("en", "1/100th of 1%", [("1/100th of 1%", "0.01")]),
        ("en", "25 basis points or 50 bps", [("25 basis points", "0.25"), ("50 bps", "0.5")]),
        ("en", "between 5 and 10 percent", [("5", "5"), ("10 percent", "10")]),
        ("en", "1 year\n25%\n2 years\n50%", [("25%", "25"), ("50%", "50")]),
        (
            "de",
            "zehn Prozent (10 %), 5 v. H., 2 Promille",
            [("zehn Prozent (10 %)", "10"), ("5 v. H.", "5"), ("2 Promille", "0.2")],
        ),
        ("es", "cinco por ciento, dos al millar", [("cinco por ciento", "5"), ("dos al millar", "0.2")]),
        ("pt", "2,5 pontos percentuais", [("2,5 pontos percentuais", "2.5")]),
    ],
)
def test_percentages(language, text, expected):
    check(text, language, [(*item, "percent") for item in expected], PERCENT)


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "not less than 3.50 to 1.00", [("3.50 to 1.00", "3.5", "1")]),
        ("en", "one (1) to one (1)", [("one (1) to one (1)", "1", "1")]),
        ("en", "3.5x EBITDA", [("3.5x", "3.5", "1")]),
        ("en", "two (2) times the Base Salary", [("two (2) times", "2", "1")]),
        ("en", "a 1-for-20 reverse stock split", [("1-for-20", "1", "20")]),
        ("en", "at a scale of 1:50,000", [("1:50,000", "1", "50000")]),
        ("de", "im Verhältnis 3 zu 1", [("3 zu 1", "3", "1")]),
        ("es", "dos veces el salario", [("dos veces", "2", "1")]),
        ("en", "at 10:30, by 17:00, expire at 23:59 Central Standard Time", []),
        ("en", "Sections 2 to 4, months 25 to 36, 10 to 15 days, No.1:07-cv-00169, Cap. 65:05", []),
    ],
)
def test_ratios(language, text, expected):
    check(text, language, expected, RATIO)


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        (
            "en",
            "5,000 square feet and 10 acres",
            [("5,000 square feet", "5000", "square_foot"), ("10 acres", "10", "acre")],
        ),
        ("en", "a 5-mile radius", [("5-mile", "5", "mile")]),
        ("en", "5,000 pounds of steel", [("5,000 pounds", "5000", "pound")]),
        ("en", 'a 12" steel pipe, Rule 144", 9°33\'49.77"', [('12"', "12", "inch")]),
        ("en", "60 miles per hour", []),
        ("es", "un metro y medio cuadrado", [("un metro y medio cuadrado", "1.5", "square_meter")]),
        ("pt", "30 (trinta) metros e 15m²", [("30 (trinta) metros", "30", "meter"), ("15m²", "15", "square_meter")]),
    ],
)
def test_measures(language, text, expected):
    check(text, language, expected, *MEASURES)


@pytest.mark.parametrize("language", ["en", "de", "es", "pt"])
def test_results_are_in_order_and_do_not_overlap(language):
    text = "$5 (five) 5% 5 to 1 EUR 5,- 1/2 of 1% (5) 5 (5%) 3:1:2 $ 5 $ 5-10 % 5 m² (1,5) € 5 cent 5½ ½ USD (5.000,00)"
    quantities = read_quantities(text, language)
    assert quantities
    assert all(a.end <= b.start for a, b in itertools.pairwise(quantities))
    assert all(0 <= q.start < q.end <= len(text) and isinstance(q.value, Decimal) for q in quantities)


@pytest.mark.parametrize(
    "unit",
    [
        "one ",
        "eins ",
        "mil ",
        "1. ",
        "½",
        "1:",
        "1-",
        "$",
        "$1 ",
        "(",
        " ",
        "\n",
        "one million, ",
        "half of ",
        "price ",
        "zweihundert",
    ],
)
@pytest.mark.parametrize("language", ["en", "de", "es", "pt"])
def test_repetition_is_not_slow(unit, language):
    text = (unit * 10_000)[:10_000]
    start = time.perf_counter()
    read_quantities(text, language)
    # takes up to a second; a quadratic reader would take minutes
    assert time.perf_counter() - start < 10


def test_dollar_without_a_country_is_not_guessed_in_spanish():
    (item,) = read_quantities("un pago de $1.500 al mes", "es")
    assert (item.value, item.unit, item.basis) == (Decimal(1500), None, ASSUMED)


def test_price_without_a_currency_is_in_that_of_the_country():
    (item,) = read_quantities("Kaufpreis: 1'500.00", "de", "CH")
    assert (item.value, item.unit, item.basis) == (Decimal(1500), "CHF", REGION)


@pytest.mark.parametrize("text", ["10%ige", "zehnprozentige"])
def test_german_percent_adjectives(text):
    assert found(f"eine {text} Beteiligung", "de", PERCENT) == [(text, "10", "percent")]


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("pt", "condutor de 26 a 22 AWG."),
        ("pt", "Custo total: a - e\n6.15. Cópias das notas"),
        ("pt", "VALOR GLOBAL R$\n1.1. O licitante deverá"),
        ("en", "Total cost:\n6.15. Copies of the invoices"),
    ],
)
def test_wire_gauges_and_section_numbers_are_not_money(language, text):
    check(text, language, [], MONEY)


def test_amount_on_the_next_line_is_money():
    check("The price is $\n6.15. The buyer pays", "en", [("$\n6.15", "6.15", "USD")], MONEY)
    check("R$\n1,05\nTotal", "pt", [("R$\n1,05", "1.05", "BRL")], MONEY)


@pytest.mark.parametrize(
    "written",
    [
        "R$ 601.618,50 (seissentos e um mil sessentos e dezoito reais e cinquenta centavos)",  # misspelt
        "R$ 601.618,50 (seiscentos e um mil, seiscentos e dezoito\nreais e cinquenta centavos",  # never closed
    ],
)
def test_damaged_words_behind_figures_are_one_amount(written):
    check(f"valor de {written}.\nMáximo", "pt", [(written, "601618.5", "BRL")], MONEY)


def test_other_amounts_in_brackets_stay_separate():
    text = "$105 (plus five dollars)"
    check(text, "en", [("$105", "105", "USD"), ("five dollars", "5", "USD")], MONEY)


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        # written twice, with a short form of the unit
        ("en", "five thousand hectares (5,000 has.)", [("five thousand hectares (5,000 has.)", "5000", "hectare")]),
        ("en", "7,262 acres (Seven Thousand Two Hundred Sixty Two)", [(None, "7262", "acre")]),
        ("es", "mil pies cúbicos (1.000 PC)", [(None, "1000", "cubic_foot")]),
        # sides share the unit
        ("en", "8 1/2 x 11 inches", [("8 1/2", "8.5", "inch"), ("11 inches", "11", "inch")]),
        (
            "pt",
            "10 x 20 x 30 cm",
            [("10", "10", "centimeter"), ("20", "20", "centimeter"), ("30 cm", "30", "centimeter")],
        ),
        # symbols that need their surroundings
        (
            "en",
            "a hub height of 95 m; up to 450,000 t/year",
            [("95 m", "95", "meter"), ("450,000 t", "450000", "metric_ton")],
        ),
        ("en", "a plot of 0.46 km? for the plant", [("0.46 km?", "0.46", "square_kilometer")]),
        ("en", "123 293.9 MWh in 2016", [("123 293.9 MWh", "123293.9", "megawatt_hour")]),
        ("pt", "CLORETO DE SÓDIO 0,9% SOL. INJ. 10ML", [("10ML", "10", "milliliter")]),
        ("pt", "SABONETE EM BARRA DE 90 G", [("90 G", "90", "gram")]),
        ("pt", "Largura: 48 MM", [("48 MM", "48", "millimeter")]),
        ("pt", "salbutamol 120mcg/dose", [("120mcg", "120", "microgram")]),
        ("es", "la capacidad del tanque es de 50,000 litros", [("50,000 litros", "50000", "liter")]),
        ("de", "eine Fläche von 60 Ar", [("60 Ar", "60", "are")]),
        # letters that are no units
        ("de", "§ 270 Rdnr. 20 m. w. N.; Artikel 33–37g; 2 L 823/91", []),
        ("en", "Block 15/16g, ISP No. 803853-2-2g-00", []),
        ("es", "DECRETO SUPREMO N° 052-2008L-EM, ARTICULO 167-G", []),
        ("en", "prices in Dollars per million BTU", []),
        ("en", "2-7000 gal tanks", [("7000 gal", "7000", "gallon")]),
    ],
)
def test_measures_in_context(language, text, expected):
    results = found(text, language, *MEASURES)
    assert [item[1:] for item in results] == [item[1:] for item in expected]
    assert all(source in (None, item[0]) for (source, *_), item in zip(expected, results, strict=True))
