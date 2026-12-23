"""The ways to write a date in Spanish."""

from datetime import datetime

import pytest

from lexnlp.extract.all_locales.languages import Locale
from lexnlp.extract.es.dates import get_date_annotation_list, get_date_annotations
from lexnlp.extract.es.tests.marked_text import read_marked


@pytest.mark.parametrize(
    ("marked", "expected"),
    [
        ("En Madrid, a [[uno de marzo de dos mil veinticuatro]].", datetime(2024, 3, 1)),
        ("a los [[quince (15) días del mes de marzo del año dos mil veinticuatro (2024)]].", datetime(2024, 3, 15)),
        ("el [[1º de enero de 2020]] y", datetime(2020, 1, 1)),
        ("el [[marzo 1, 2024]] y", datetime(2024, 3, 1)),
        ("el [[05/MAR/2024]] y", datetime(2024, 3, 5)),
        ("el [[03/04/2024]] y", datetime(2024, 4, 3)),
        ("el [[2024-03-01]] y", datetime(2024, 3, 1)),
        ("el [[treinta y uno de diciembre de 2023]] y", datetime(2023, 12, 31)),
        # the year of the act is the year of its date
        ("la Ley Orgánica 3/2018, de [[5 de diciembre]], de", datetime(2018, 12, 5)),
    ],
)
def test_date(marked, expected):
    text, spans = read_marked(marked)
    (found,) = get_date_annotations(text)
    assert [found.coords] == spans
    assert found.date == expected


def test_range_over_new_year():
    text, spans = read_marked("del [[1 de diciembre]] al [[31 de enero de 2024]]")
    found = sorted(get_date_annotations(text), key=lambda ant: ant.coords)
    assert [ant.coords for ant in found] == spans
    assert [ant.date for ant in found] == [datetime(2023, 12, 1), datetime(2024, 1, 31)]


@pytest.mark.parametrize(
    "text", ["en 30 días", "la versión 1.2.10", "el artículo 1.2.2020", "31/02/2024", "192.168.10.20", "marzo de 2024"]
)
def test_no_date(text):
    assert get_date_annotation_list(text) == []


def test_month_alone_when_not_strict():
    (found,) = get_date_annotations("en marzo de 2024", strict=False)
    assert found.date == datetime(2024, 3, 1)


def test_month_first_countries():
    (found,) = get_date_annotations("el 03/04/2024", locale=Locale("es-PR"))
    assert found.date == datetime(2024, 3, 4)
