"""Dates of dateparser: what is not one, and where they start."""

import pytest

from lexnlp.extract.de.dates import get_date_annotations as get_de_dates
from lexnlp.extract.es.dates import get_date_annotations as get_es_dates
from lexnlp.extract.pt.dates import get_date_annotations as get_pt_dates


@pytest.mark.parametrize(
    ("extractor", "text"),
    [
        (get_pt_dates, "nos termos da Rule 13d-3 da lei"),
        (get_pt_dates, "no prazo de 5 dias"),
        (get_pt_dates, "às 10:30 horas"),
        (get_pt_dates, "ontem"),
        (get_es_dates, "la Rule 13d-3 de la ley"),
        (get_es_dates, "en un plazo de 5 días"),
        (get_es_dates, "a las 10:30 horas"),
        (get_es_dates, "hoy"),
    ],
)
def test_relative_time_is_not_a_date(extractor, text):
    assert list(extractor(text)) == []


def test_absolute_dates_remain():
    assert [str(a.date)[:10] for a in get_pt_dates("em 15 de março de 2021")] == ["2021-03-15"]
    assert [str(a.date)[:10] for a in get_es_dates("el 15 de marzo de 2021")] == ["2021-03-15"]


@pytest.mark.parametrize(
    ("extractor", "text", "expected"),
    [
        (get_pt_dates, "o acórdão de 16 de julho de 2015", "16 de julho de 2015"),
        (get_pt_dates, "Emenda nº 41, de 19 de dezembro de 2003", "19 de dezembro de 2003"),
        (get_pt_dates, "assinado em 16/06/2016", "16/06/2016"),
        (get_es_dates, "la sentencia de 15 de octubre de 1968", "15 de octubre de 1968"),
        (get_de_dates, "Der Rat hat am 11. Juli 2011 entschieden", "11. Juli 2011"),
    ],
)
def test_date_starts_behind_its_preposition(extractor, text, expected):
    assert [text[slice(*a.coords)] for a in extractor(text)] == [expected]


def test_part_of_a_case_number_is_not_a_date():
    assert list(get_pt_dates("Apelação nº 9-34.2016.7.09.0009/MS")) == []
