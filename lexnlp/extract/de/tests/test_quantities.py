"""Amounts, money, percentages and durations as they are written in German, Austrian and Swiss documents."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from decimal import Decimal

import pytest

from lexnlp.extract.de.amounts import get_amount_list
from lexnlp.extract.de.durations import get_duration_annotation_list
from lexnlp.extract.de.money import get_money_annotation_list, get_money_list
from lexnlp.extract.de.percents import get_percent_annotation_list


def _found(text, annotations):
    for ant in annotations:
        assert ant.text == text[slice(*ant.coords)]
    return [ant.text for ant in annotations]


@pytest.mark.parametrize(
    ("text", "amounts"),
    [
        ("1.000,50", ["1000.50"]),
        ("1'000.50", ["1000.50"]),
        ("1’000’000", ["1000000"]),
        ("1 000 000", ["1000000"]),
        ("4500.00", ["4500"]),
        ("fünfundzwanzig Stück", ["25"]),
        ("2,5 Mio.", ["2500000"]),
        ("Fassung vom 1.2.2020, Version 3.11.2", []),
    ],
)
def test_amounts(text, amounts):
    assert get_amount_list(text) == [Decimal(a) for a in amounts]


def test_full_stop_before_three_digits_groups_them():
    assert get_amount_list("1.500 Stück") == [Decimal(1500)]


@pytest.mark.parametrize(
    ("text", "span", "amount", "currency"),
    [
        ("Der Kaufpreis beträgt 2,5 Mio. Euro.", "2,5 Mio. Euro", "2500000", "EUR"),
        ("rund EUR 1,5 Milliarden Umsatz", "EUR 1,5 Milliarden", "1500000000", "EUR"),
        ("Die Gebühr von CHF 1'000.00 ist", "CHF 1'000.00", "1000", "CHF"),
        ("Die Gebühr von CHF 1’000.00 ist", "CHF 1’000.00", "1000", "CHF"),
        ("eine Busse von Fr. 500.–, zahlbar", "Fr. 500.–", "500", "CHF"),
        ("eine Busse von 500 Franken und", "500 Franken", "500", "CHF"),
        ("Zahlung von EUR 100. Danach", "EUR 100", "100", "EUR"),
        ("in Höhe von 25.000,- € zu", "25.000,- €", "25000", "EUR"),
        ("mit dreißig Euro", "dreißig Euro", "30", "EUR"),
        ("um 50 Cent erhöht", "50 Cent", "0.5", "EUR"),
        ("Umsatz: TEUR 25", "TEUR 25", "25000", "EUR"),
        ("bis 10,5 Mrd. US-Dollar", "10,5 Mrd. US-Dollar", "10500000000", "USD"),
        ("der Betrag von 100,00 DM", "100,00 DM", "100", "DEM"),
        ("ein Saldo von -500 €", "-500 €", "-500", "EUR"),
        ("5.000 EUR (in Worten: fünftausend Euro) sind", "5.000 EUR (in Worten: fünftausend Euro)", "5000", "EUR"),
        ("25.000 (fünfundzwanzigtausend) Euro", "25.000 (fünfundzwanzigtausend) Euro", "25000", "EUR"),
        ("Kaufpreis: 12.500,00", "12.500,00", "12500", "EUR"),
    ],
)
def test_money(text, span, amount, currency):
    annotations = get_money_annotation_list(text)
    assert _found(text, annotations) == [span]
    assert (annotations[0].amount, annotations[0].currency) == (Decimal(amount), currency)


@pytest.mark.parametrize(
    "text",
    [
        "Die Kosten des Verfahrens trägt nach § 91 ZPO der Beklagte.",
        "Die Kosten 2023 sind bekannt.",
        "Preis: 1.200 Stück",
        "Kosten nach Art. 5 Abs. 2",
        "Fr. 12.03.2020 um 9 Uhr",
        "100 MarkenG",
        "EUR 5%",
    ],
)
def test_no_money(text):
    assert get_money_list(text) == []


def test_money_in_order_and_region():
    text = "Kaufpreis: 1.000,00, davon 300 EUR und € 200,00 sofort"
    assert _found(text, get_money_annotation_list(text)) == ["1.000,00", "300 EUR", "€ 200,00"]
    (swiss,) = get_money_annotation_list("Kaufpreis: 1'500.00", region="CH")
    assert (swiss.amount, swiss.currency) == (Decimal(1500), "CHF")


def test_different_amount_in_parentheses_is_another_annotation():
    assert get_money_list("500 Euro (300 Euro)") == [(Decimal(500), "EUR"), (Decimal(300), "EUR")]


@pytest.mark.parametrize(
    ("text", "span", "amount", "sign"),
    [
        ("Zinsen von 5,5 % jährlich", "5,5 %", "5.5", "%"),
        ("neun Prozentpunkte über dem Basiszinssatz", "neun Prozentpunkte", "9", "prozentpunkte"),
        ("mindestens 50 v. H. der", "50 v. H.", "50", "v. h."),
        ("mindestens 50 vom Hundert der", "50 vom Hundert", "50", "vom hundert"),
        ("ein Wert von 0,5 ‰ ist", "0,5 ‰", "0.5", "‰"),
        ("eine 10%ige Erhöhung", "10%ige", "10", "%"),
        ("eine zehnprozentige Erhöhung", "zehnprozentige", "10", "prozent"),
        ("höchstens 5 % (fünf Prozent) davon", "5 % (fünf Prozent)", "5", "%"),
        ("um -0,5 % gesunken", "-0,5 %", "-0.5", "%"),
        ("zu 33 1/3 % beteiligt", "33 1/3 %", "33.3333", "%"),
    ],
)
def test_percents(text, span, amount, sign):
    annotations = get_percent_annotation_list(text)
    assert _found(text, annotations) == [span]
    assert (annotations[0].amount, annotations[0].sign) == (Decimal(amount), sign)


def test_fractions_of_small_units():
    assert get_percent_annotation_list("2 Promille")[0].fraction == Decimal("0.002")
    assert get_percent_annotation_list("25 Basispunkte")[0].fraction == Decimal("0.0025")
    assert [a.amount for a in get_percent_annotation_list("10 % - 20 %")] == [10, 20]


@pytest.mark.parametrize(
    ("text", "span", "amount", "unit"),
    [
        ("binnen 14 Tagen nach Zugang", "14 Tagen", "14", "day"),
        ("mit einer Frist von drei Monaten zum Quartalsende", "drei Monaten", "3", "month"),
        ("innerhalb eines Monats", "eines Monats", "1", "month"),
        ("vier Wochen zum Monatsende", "vier Wochen", "4", "week"),
        ("zehn Werktage nach Lieferung", "zehn Werktage", "10", "business day"),
        ("innerhalb eines Bankarbeitstages", "eines Bankarbeitstages", "1", "business day"),
        ("fünf aufeinanderfolgende Geschäftstage", "fünf aufeinanderfolgende Geschäftstage", "5", "business day"),
        ("dreißig (30) Kalendertagen", "dreißig (30) Kalendertagen", "30", "day"),
        ("binnen Monatsfrist", "Monatsfrist", "1", "month"),
        ("Die Dreimonatsfrist beginnt", "Dreimonatsfrist", "3", "month"),
        ("eine 14-tägige Kündigungsfrist", "14-tägige", "14", "day"),
        ("eine dreijährige Laufzeit", "dreijährige", "3", "year"),
        ("nach einem halben Jahr", "einem halben Jahr", "0.5", "year"),
        ("nach 24 Std. ist", "24 Std.", "24", "hour"),
    ],
)
def test_durations(text, span, amount, unit):
    annotations = get_duration_annotation_list(text)
    assert _found(text, annotations) == [span]
    assert (annotations[0].amount, annotations[0].duration_type_en) == (Decimal(amount), unit)


@pytest.mark.parametrize(
    "text",
    [
        "10 EUR pro Jahr",
        "im laufenden Kalenderjahr",
        "das 14. Lebensjahr vollendet",
        "Die Klägerin ist 18 Jahre alt.",
        "im Alter von 65 Jahren",
        "der 5-jährige Sohn",
        "Fällt die Frist auf einen Tag, der kein Werktag ist",
        "eines Tages",
        "am 30. Tage nach Zugang",
        "in 12 Monatsraten",
        "vom 31.12.2020 Tage",
    ],
)
def test_no_duration(text):
    assert get_duration_annotation_list(text) == []


def test_working_days_are_not_added_to_calendar_units():
    text = "zwei Wochen, 3 Werktage"
    assert _found(text, get_duration_annotation_list(text)) == ["zwei Wochen", "3 Werktage"]
