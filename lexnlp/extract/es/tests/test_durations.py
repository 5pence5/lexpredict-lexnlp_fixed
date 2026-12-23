"""Durations of Spanish texts."""

from decimal import Decimal as D

import pytest

from lexnlp.extract.es.durations import get_duration_annotations, get_duration_list
from lexnlp.extract.es.tests.marked_text import read_marked

DURATIONS = [
    ("en el plazo de [[treinta (30) días hábiles]] desde la firma", [(D(30), "business day", D(42))]),
    ("en [[30 (treinta) días naturales]] desde la firma", [(D(30), "day", D(30))]),
    ("en [[TREINTA (30) DÍAS CALENDARIO]]", [(D(30), "day", D(30))]),
    ("durará [[dos años]].", [(D(2), "year", D(730))]),
    ("durará [[un año y medio]].", [(D("1.5"), "year", D("547.5"))]),
    ("durará [[doce (12) meses]].", [(D(12), "month", D(360))]),
    ("en [[una quincena]]", [(D(15), "day", D(15))]),
    ("durante [[un bienio]]", [(D(2), "year", D(730))]),
    ("dentro de las [[24 horas]] siguientes", [(D(24), "hour", D(1))]),
    ("pena de [[dos años, tres meses y un día]] de prisión", [(D(821), "day", D(821))]),
]


@pytest.mark.parametrize(("marked", "expected"), DURATIONS)
def test_duration(marked, expected):
    text, spans = read_marked(marked)
    found = list(get_duration_annotations(text))
    assert [ant.coords for ant in found] == spans
    assert [(ant.amount, ant.duration_type_en, ant.duration_days) for ant in found] == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "mayor de 18 años",
        "18 años de edad",
        "a los 15 días del mes de marzo de 2024",
        "a las 10 horas",
        "en el año 2024",
        "el día siguiente",
    ],
)
def test_no_duration(text):
    """Ages, dates and times of the day are no durations."""
    assert get_duration_list(text) == []
