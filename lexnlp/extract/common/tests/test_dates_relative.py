"""A document is never dated by the day on which it is processed."""

import pytest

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
