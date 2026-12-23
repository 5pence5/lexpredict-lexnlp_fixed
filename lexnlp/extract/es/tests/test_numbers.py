"""Amounts, money and percents of Spanish texts, from Spain and from Latin America."""

from decimal import Decimal as D

import pytest

from lexnlp.extract.es.amounts import get_amount_annotations
from lexnlp.extract.es.money import get_money_annotations, get_money_list
from lexnlp.extract.es.percents import get_percent_annotations, get_percent_list
from lexnlp.extract.es.tests.marked_text import read_marked

MONEY = [
    ("la suma de [[$1.500.000 M/CTE]]", None, [(D(1500000), "COP")]),
    ("arriendo de [[300 UF]] mensuales", None, [(D(300), "CLF")]),
    ("[[S/ 1,500.00 (mil quinientos con 00/100 soles)]] al mes", None, [(D(1500), "PEN")]),
    ("abonará [[1.500.000,00 €]] al cierre.", None, [(D(1500000), "EUR")]),
    ("la suma de [[un millón quinientos mil euros]], más IVA", None, [(D(1500000), "EUR")]),
    ("una multa de [[dos millones y medio de euros]].", None, [(D(2500000), "EUR")]),
    # the Spanish "billón" is a million of millions, "mil millones" is 10^9
    ("un fondo de [[5 mil millones de euros]]", None, [(D(5 * 10**9), "EUR")]),
    ("deuda de [[dos billones de euros]]", None, [(D(2 * 10**12), "EUR")]),
    ("[[mil quinientos euros con cincuenta céntimos]] mensuales", None, [(D("1500.5"), "EUR")]),
    ("la cantidad de [[QUINIENTOS MIL EUROS (500.000,00 €)]] y", None, [(D(500000), "EUR")]),
    ("cuotas de [[100 €]] y [[200 €]]", None, [(D(100), "EUR"), (D(200), "EUR")]),
    ("pagará [[USD 100]] o [[EUR 90]]", None, [(D(100), "USD"), (D(90), "EUR")]),
    # Mexico
    ("renta de [[$1,500.50 (UN MIL QUINIENTOS PESOS 50/100 M.N.)]].", None, [(D("1500.50"), "MXN")]),
    ("un pago de [[MXN$1,500.50]] mensual", None, [(D("1500.50"), "MXN")]),
    ("un pago de [[$1,500.50]] mensual", "MX", [(D("1500.50"), "MXN")]),
    # other countries
    ("arriendo de [[$450.000]] mensuales", "CL", [(D(450000), "CLP")]),
    ("la suma de [[mil pesos]]", "AR", [(D(1000), "ARS")]),
    ("[[500 pesos colombianos]]", None, [(D(500), "COP")]),
]


@pytest.mark.parametrize(("marked", "region", "expected"), MONEY)
def test_money(marked, region, expected):
    text, spans = read_marked(marked)
    found = list(get_money_annotations(text, region=region))
    assert [ant.coords for ant in found] == spans
    assert [(ant.amount, ant.currency) for ant in found] == expected
    assert all(isinstance(ant.amount, D) for ant in found)


@pytest.mark.parametrize("text", ["un pago de $1.500 al mes", "la suma de mil quinientos pesos"])
def test_unknown_currency_is_not_guessed(text):
    """Many countries write "$" and have pesos: without a region the sum is found, but not its currency."""
    (found,) = get_money_annotations(text)
    assert found.amount == D(1500)
    assert found.currency is None


@pytest.mark.parametrize("text", ["", "la versión 1.2.10 del texto", "los 300 trabajadores", "la zona euro", "el peso"])
def test_no_money(text):
    assert get_money_list(text) == []


PERCENTS = [
    ("un interés del [[5,5 %]] anual", D("5.5"), D("0.055")),
    ("el [[cinco por ciento (5 %)]] del precio", D(5), D("0.05")),
    ("el [[tres (3) por ciento]] del precio", D(3), D("0.03")),
    ("el [[tres coma cinco por ciento]] del capital", D("3.5"), D("0.035")),
    ("el [[5 por 100]] del capital", D(5), D("0.05")),
    ("Euríbor más [[25 puntos básicos]].", D(25), D("0.0025")),
    ("el [[dos por mil]] del capital", D(2), D("0.002")),
]


@pytest.mark.parametrize(("marked", "amount", "fraction"), PERCENTS)
def test_percent(marked, amount, fraction):
    text, spans = read_marked(marked)
    (found,) = get_percent_annotations(text)
    assert [found.coords] == spans
    assert (found.amount, found.fraction) == (amount, fraction)


def test_no_percent():
    assert get_percent_list("un tanto por ciento del precio, a repartir entre 5 socios") == []


def test_amounts():
    text, spans = read_marked("entrega [[treinta]] sillas, [[1.234,5]] kilos y [[veintiún mil]] tornillos")
    found = list(get_amount_annotations(text))
    assert [ant.coords for ant in found] == spans
    assert [ant.value for ant in found] == [D(30), D("1234.5"), D(21000)]


def test_marks_follow_the_region():
    assert [ant.value for ant in get_amount_annotations("1,234 unidades", region="MX")] == [D(1234)]
    assert [ant.value for ant in get_amount_annotations("1.234 unidades", region="ES")] == [D(1234)]
    assert [ant.value for ant in get_amount_annotations("1,234 unidades", region="ES")] == [D("1.234")]
