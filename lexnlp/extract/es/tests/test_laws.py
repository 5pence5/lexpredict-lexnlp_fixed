"""References to legislation in Spanish texts."""

import pytest

from lexnlp.extract.es.laws import get_law_annotations, get_law_list, parser
from lexnlp.extract.es.tests.marked_text import read_marked

CASES = [
    ("según el [[artículo 1124 del Código Civil]], el", None, [""]),
    ("según el [[artículo 1124 del Código Civil]], el", "ES", ["Spain"]),
    ("el [[art. 5.1.b) de la Ley Orgánica 3/2018, de 5 de diciembre]].", None, ["Spain"]),
    ("el [[Real Decreto-ley 8/2020]] y la [[Ley 1437 de 2011]]", None, ["Spain", ""]),
    ("la [[Ley 1437 de 2011]]", "CO", ["Colombia"]),
    # both once became the Spanish Constitution
    ("la [[Directiva 95/46/CE]] y el marcado CE", None, ["European Union"]),
    (
        "el [[Reglamento (UE) 2016/679 del Parlamento Europeo y del Consejo, de 27 de abril de 2016]];",
        None,
        ["European Union"],
    ),
    ("el [[art. 24 CE]] y los [[arts. 489, 5 y 6 LEC]]", None, ["Spain", "Spain"]),
    ("la [[fracción III del artículo 27 de la Ley del Impuesto sobre la Renta]].", "MX", ["Mexico"]),
    ("el [[Código Fiscal de la Federación]] dispone", None, ["Mexico"]),
    ("el [[artículo 1 del Código Civil y Comercial de la Nación]]", None, ["Argentina"]),
    ("el [[Decreto Supremo N° 003-97-TR]]", None, ["Peru"]),
    ("la [[letra b) del apartado 1 del artículo 6 del RGPD]]", None, ["European Union"]),
    ("los [[artículos 5 del Código Civil]] y [[12 de la Ley Hipotecaria]]", None, ["", "Spain"]),
]


@pytest.mark.parametrize(("marked", "region", "countries"), CASES)
def test_law(marked, region, countries):
    text, spans = read_marked(marked)
    found = list(get_law_annotations(text, region=region))
    assert [ant.coords for ant in found] == spans
    assert [ant.country for ant in found] == countries


@pytest.mark.parametrize(
    "text",
    [
        "",
        "el artículo 5 de este contrato",
        "el apartado 2 del artículo 5 de la presente Ley",
        "LEY APLICABLE Y JURISDICCIÓN",
        "la constitución de la sociedad",
        "el código de conducta y el código postal",
        "Marcado CE del producto",
    ],
)
def test_no_law(text):
    assert get_law_list(text) == []


def test_parts_of_a_reference():
    (found,) = parser.parse("los artículos 14 a 16 del Código Penal Federal")
    assert (found.article, found.law, found.country) == ("artículos 14 a 16", "Código Penal Federal", "Mexico")
