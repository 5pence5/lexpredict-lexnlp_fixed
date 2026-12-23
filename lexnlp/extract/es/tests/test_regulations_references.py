"""Whole references, bare articles and gazettes."""

import pytest

from lexnlp.extract.es.regulations import RegulationsParser, get_regulation_annotations, get_regulation_list
from lexnlp.extract.es.tests.marked_text import read_marked


@pytest.mark.parametrize(
    ("marked", "country"),
    [
        ("el [[artículo 7 del Código Fiscal de la Federación]]", "Mexico"),
        ("la [[Directiva 95/46/CE]] y", "European Union"),
        ("el [[artículo 5]] de la norma", ""),
        ("los [[artículos 5 y 6]] anteriores", ""),
        ("([[BOE núm. 294, de 6 de diciembre de 2018]])", "Spain"),
        ("Referencia: [[BOE-A-2018-16673]]", "Spain"),
        ("([[DO L 119 de 4.5.2016, p. 1]])", "European Union"),
        ("en el [[Diario Oficial de la Federación del 5 de febrero de 1917]]", "Mexico"),
    ],
)
def test_reference(marked, country):
    text, spans = read_marked(marked)
    (found,) = get_regulation_annotations(text)
    assert [found.coords] == spans
    assert found.country == country


def test_region_gives_the_country():
    (found,) = get_regulation_annotations("el artículo 5 de la norma", region="MX")
    assert found.country == "Mexico"


@pytest.mark.parametrize(
    "text",
    [
        "Marcado CE del producto",
        "el artículo 5 de este contrato",
        "Artículo 5. Objeto",
        "Artículo 5.- Las partes",
        "el BOE publica",
        "la Comisión Nacional Bancaria y de Valores",
    ],
)
def test_no_reference(text):
    assert get_regulation_list(text) == []


def test_authorities_on_request():
    parser = RegulationsParser(include_authorities=True)
    text, spans = read_marked(
        "a la [[Comisión Nacional Bancaria y de Valores]] y las instituciones de crédito. [[Apartado B de]] la"
    )
    assert [ant.coords for ant in parser.parse(text)] == spans
