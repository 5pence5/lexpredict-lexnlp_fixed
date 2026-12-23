"""The ways to define a term in Spanish."""

import pytest

from lexnlp.extract.es.definitions import get_definition_annotations, get_definition_list
from lexnlp.extract.es.tests.marked_text import read_marked


@pytest.mark.parametrize(
    "marked",
    [
        "Don Juan Pérez (en adelante, el «[[Vendedor]]»), y",
        "ACME, S.A., en lo sucesivo, “[[la Compañía]]”, con domicilio",
        "Don Juan Pérez (en adelante, el [[Vendedor]]) y",
        "a quien en lo sucesivo se le denominará “[[EL ARRENDADOR]]”; y",
        "(individualmente, la “[[Parte]]” y, conjuntamente, las “[[Partes]]”)",
        "estas condiciones generales (las «[[Condiciones Generales]]»)",
        '(en adelante, "[[ESET]]" o "[[el Proveedor]]") y usted',
        "A los efectos del presente contrato, se entenderá por [[fuerza mayor]] todo acontecimiento",
        'se entenderá por "[[obra]]" la ejecución',
        "Por «[[consumidor]]» se entenderá toda persona física",
        "Se considera “[[disponible]]” el producto liberado",
        "A estos efectos, se considerará [[patrimonio neto]] el importe",
        '(a) "[[Contrato]]" significa este documento;',
        "«[[Datos]]» tendrá el significado que",
        "se entenderá por:\n1) «[[datos personales]]»: toda información;\n2) «[[tratamiento]]»: cualquier operación;",
        "se entiende por:\n\nI. [[Aviso de Privacidad]]: Documento físico.\nII. [[Bases de datos]]: El conjunto.\n",
        "la Ley de Instituciones de Seguros y de Fianzas ([[LISF]])",
        "la Ley 29/1994, de 24 de noviembre, de Arrendamientos Urbanos ([[LAU]])",
        "el Impuesto sobre el Valor Añadido ([[IVA]])",
    ],
)
def test_definition(marked):
    text, spans = read_marked(marked)
    found = list(get_definition_annotations(text))
    assert [ant.coords for ant in found] == spans
    assert [ant.name for ant in found] == [text[start:end] for start, end in spans]


@pytest.mark.parametrize(
    "text",
    [
        "El contrato es nulo de pleno derecho.",
        "Se considerará resuelto el contrato.",
        "Se entiende que el contrato",
        "El Arrendatario es el responsable de los daños, que",
        'Ha dicho "no quiero pagar" y se fue.',
        "La Ley (UE) no existe.",
        "De 2020 en adelante, El Corte Inglés,",
        '"crédito comercial", se entenderá que se refieren',
    ],
)
def test_no_definition(text):
    assert get_definition_list(text) == []


def test_passage():
    (found,) = get_definition_annotations('Uno. "Software" significa el\nprograma; dos.')
    assert found.text == '"Software" significa el\nprograma'


def test_line_break_in_the_term():
    (found,) = get_definition_annotations("Se considera “estar\ndisponible” el haber sido liberado")
    assert found.name == "estar disponible"
