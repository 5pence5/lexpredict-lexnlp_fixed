"""Citations of decisions in Spanish texts."""

import pytest

from lexnlp.extract.es.citations import get_citation_annotations, get_citation_list
from lexnlp.extract.es.tests.marked_text import read_marked

CASES = [
    ("la [[STS 123/2020]], de 5 de marzo, dijo", [(2020, "Tribunal Supremo")]),
    ("la [[STC 31/2010]] y", [(2010, "Tribunal Constitucional")]),
    ("las [[SSTC 31/2010]] y [[12/2008]]", [(2010, "Tribunal Constitucional"), (2008, "Tribunal Constitucional")]),
    ("[[ECLI:ES:TS:2020:1234]].", [(2020, "Tribunal Supremo")]),
    ("la [[SAP Madrid 45/2019]], de 3 de mayo", [(2019, "Audiencia Provincial de Madrid")]),
    ("la [[STSJ Cataluña 1234/2018]]", [(2018, "Tribunal Superior de Justicia de Cataluña")]),
    ("(Roj: [[STS 1234/2020]] - [[ECLI:ES:TS:2020:1234]])", [(2020, "Tribunal Supremo")] * 2),
    ("Id Cendoj: [[28079120012020100123]]", [(None, None)]),
    ("la tesis [[1a./J. 22/2016 (10a.)]]", [(2016, "Suprema Corte de Justicia de la Nación")]),
    ("en [[Fallos: 328:2056]], la Corte", [(None, "Corte Suprema de Justicia de la Nación")]),
    ("la sentencia [[SU-214 de 2016]]", [(2016, "Corte Constitucional de Colombia")]),
    ("el asunto [[C-311/18]], Schrems II", [(2018, "Tribunal de Justicia de la Unión Europea")]),
    ("la sentencia [[C-355/06]] de la Corte Constitucional", [(2006, "Corte Constitucional de Colombia")]),
    # Luxembourg and Bogotá number alike
    ("véase [[C-355/06]]", [(2006, None)]),
]


@pytest.mark.parametrize(("marked", "expected"), CASES)
def test_citation(marked, expected):
    text, spans = read_marked(marked)
    found = list(get_citation_annotations(text))
    assert [ant.coords for ant in found] == spans
    assert [(ant.year, ant.court) for ant in found] == expected


def test_date_of_decision():
    (found,) = get_citation_annotations("la STS 123/2020, de 5 de marzo, dijo")
    assert found.date == "2020-03-05"


@pytest.mark.parametrize("text", ["", "la Ley 3/2018 y el Real Decreto 123/2020", "la nota AN 200/2020", "el STS"])
def test_no_citation(text):
    assert get_citation_list(text) == []
