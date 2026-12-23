"""Numbers and what is counted with them: amounts, money, percents, durations, distances, ratios."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from decimal import Decimal

import pytest

from lexnlp.extract.pt.amounts import get_amount_annotation_list
from lexnlp.extract.pt.distances import get_distance_annotation_list
from lexnlp.extract.pt.durations import get_duration_annotation_list
from lexnlp.extract.pt.money import get_money_annotation_list
from lexnlp.extract.pt.percents import get_percent_annotation_list
from lexnlp.extract.pt.ratios import get_ratio_annotation_list


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("cento e vinte e cinco parcelas", [("cento e vinte e cinco", 125)]),
        ("dezesseis e dezasseis", [("dezesseis", 16), ("dezasseis", 16)]),
        ("dois mil milhões", [("dois mil milhões", 2 * 10**9)]),
        ("dois bilhões", [("dois bilhões", 2 * 10**9)]),
        ("dois biliões", [("dois biliões", 2 * 10**12)]),
        ("um milhão e meio", [("um milhão e meio", 1_500_000)]),
        ("2,5 milhões", [("2,5 milhões", 2_500_000)]),
        ("dez e quinze", [("dez", 10), ("quinze", 15)]),
        ("1.234,56 e 1,234.56", [("1.234,56", Decimal("1234.56")), ("1,234.56", Decimal("1234.56"))]),
        ("entre 5-10 unidades", [("5", 5), ("10", 10)]),
    ],
)
def test_amounts(text: str, expected: list) -> None:
    found = get_amount_annotation_list(text)
    assert [(text[slice(*a.coords)], a.value) for a in found] == expected


@pytest.mark.parametrize(
    ("text", "region", "expected"),
    [
        (
            "o valor de R$ 1.500.000,00 (um milhão e quinhentos mil reais).",
            None,
            [("R$ 1.500.000,00 (um milhão e quinhentos mil reais)", 1_500_000, "BRL")],
        ),
        ("a renda de 1.500,00 €, paga", None, [("1.500,00 €", 1500, "EUR")]),
        ("cinco mil reais", None, [("cinco mil reais", 5000, "BRL")]),
        ("mil euros", None, [("mil euros", 1000, "EUR")]),
        ("5 realizações e 100 realizados", None, []),
        ("cinquenta centavos", None, [("cinquenta centavos", Decimal("0.5"), "BRL")]),
        ("cinquenta cêntimos", "PT", [("cinquenta cêntimos", Decimal("0.5"), "EUR")]),
    ],
)
def test_money(text: str, region: str | None, expected: list) -> None:
    found = get_money_annotation_list(text, region=region)
    assert [(text[slice(*a.coords)], a.amount, a.currency) for a in found] == expected


def test_money_span_of_repeated_sum() -> None:
    (sum_,) = get_money_annotation_list("Preço: R$ 100,00 (cem reais).")
    assert sum_.coords == (7, 28)


@pytest.mark.parametrize(
    ("text", "surface", "fraction"),
    [
        ("multa de 2% (dois por cento) ao mês", "2% (dois por cento)", Decimal("0.02")),
        ("juros de 0,5 % ao mês", "0,5 %", Decimal("0.005")),
        ("vinte por cento do valor", "vinte por cento", Decimal("0.2")),
    ],
)
def test_percents(text: str, surface: str, fraction: Decimal) -> None:
    (percent,) = get_percent_annotation_list(text)
    assert text[slice(*percent.coords)] == surface
    assert percent.fraction == fraction


@pytest.mark.parametrize(
    ("text", "surface", "unit", "days"),
    [
        ("no prazo de trinta (30) dias, a contar", "trinta (30) dias", "day", 30),
        ("por dois anos", "dois anos", "year", 730),
        ("em 30 (trinta) dias úteis", "30 (trinta) dias úteis", "business day", 42),
        ("em 45 dias correntes", "45 dias correntes", "day", 45),
        ("dez dias de calendário", "dez dias de calendário", "day", 10),
        ("durante um semestre", "um semestre", "month", 180),
        ("no último biênio", "biênio", "year", 730),
    ],
)
def test_durations(text: str, surface: str, unit: str, days: int) -> None:
    (duration,) = get_duration_annotation_list(text)
    assert text[slice(*duration.coords)] == surface
    assert duration.duration_type_en == unit
    assert duration.duration_days == days


@pytest.mark.parametrize(
    "text", ["maior de 18 anos de idade", "aos 5 dias do mês de março de 2024", "uma parte do ano", "o ano de 2024"]
)
def test_not_durations(text: str) -> None:
    assert get_duration_annotation_list(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a 30 (trinta) metros da via", [("30 (trinta) metros", 30, "meter")]),
        ("raio de 1,5 km.", [("1,5 km", Decimal("1.5"), "kilometer")]),
        ("duas milhas náuticas", [("duas milhas náuticas", 2, "nautical_mile")]),
        ("área de 15 m² e 20 metros quadrados", []),
        ("a 80 km/h", []),
        ("R$ 3 mi", []),
        ("2 in loco", []),
    ],
)
def test_distances(text: str, expected: list) -> None:
    found = get_distance_annotation_list(text)
    assert [(text[slice(*a.coords)], a.amount, a.distance_type) for a in found] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("na escala 1:100", [("1:100", Decimal("0.01"))]),
        ("grupamento na proporção de 10 para 1", [("10 para 1", 10)]),
        ("às 10:30", []),
        ("Lei 8.666/93, de 12/03/2024", []),
        ("de 10 para 5 dias", []),
        ("24-36 meses, exercício 2019-2020", []),
    ],
)
def test_ratios(text: str, expected: list) -> None:
    found = get_ratio_annotation_list(text)
    assert [(text[slice(*a.coords)], a.ratio) for a in found] == expected
