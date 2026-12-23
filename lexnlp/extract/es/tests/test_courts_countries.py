"""Courts of Spain, Latin America and international courts."""

import pytest

from lexnlp.extract.es.courts import get_court_annotations, get_court_list
from lexnlp.extract.es.tests.marked_text import read_marked

CASES = [
    ("la [[Sala de lo Civil del Tribunal Supremo]] declara", "Tribunal Supremo", "España"),
    ("el [[Tribunal Supremo (Sala de lo Civil, Sección 1ª)]]", "Tribunal Supremo", "España"),
    ("la [[Audiencia Nacional]] condena", "Audiencia Nacional", "España"),
    ("la [[Sección 28ª de la Audiencia Provincial de Madrid]].", "Audiencia Provincial", "Madrid"),
    ("la [[AUDIENCIA PROVINCIAL DE LAS PALMAS]]", "Audiencia Provincial", "Las Palmas"),
    ("el [[Juzgado de lo Mercantil n.º 3 de Barcelona]], en", "Juzgado de lo Mercantil", "Barcelona"),
    (
        "el [[Juzgado de Primera Instancia e Instrucción núm. 2 de Santa Cruz de Tenerife]]",
        "Juzgado de Primera Instancia e Instrucción",
        "Santa Cruz de Tenerife",
    ),
    ("el [[Tribunal de Instancia de Alcobendas]]", "Tribunal de Instancia", "Alcobendas"),
    ("los [[Juzgados y Tribunales de la ciudad de Madrid]].", "Juzgados y Tribunales", "Madrid"),
    ("el [[TSJ de Cataluña]]", "Tribunal Superior", "Cataluña"),
    ("el [[Tribunal de Justicia de la Unión Europea (Gran Sala)]]", "Tribunal de Justicia", "Unión Europea"),
    ("el [[TEDH]] condenó", "Tribunal internacional", "Consejo de Europa"),
    # Mexico
    ("el [[Tribunal Superior de Justicia de la Ciudad de México]]", "Tribunal Superior", "Ciudad de México"),
    ("la [[Primera Sala de la Suprema Corte de Justicia de la Nación]]", "Suprema Corte", "México"),
    (
        "el [[Tercer Tribunal Colegiado en Materia Civil del Primer Circuito]]",
        "Tercer Tribunal Colegiado en Materia Civil",
        "Primer Circuito",
    ),
    ("el [[TFJA]] resolvió", "Tribunal Administrativo", "México"),
    # Argentina, Chile, Colombia, Peru
    ("la [[Corte Suprema de Justicia de la Nación]] revocó", "Corte Suprema", "Argentina"),
    ("la [[Cámara Federal de Apelaciones de La Plata]]", "Cámara Federal de Apelaciones", "La Plata"),
    ("la [[Corte de Apelaciones de Santiago]]", "Corte de Apelaciones", "Santiago"),
    ("el [[Juzgado 5 Civil del Circuito de Bogotá]]", "Juzgado 5 Civil del Circuito", "Bogotá"),
    (
        "el [[Juzgado Treinta y Dos Laboral del Circuito de Medellín]] negó",
        "Juzgado Treinta y Dos Laboral del Circuito",
        "Medellín",
    ),
    ("la [[Sala de Selección de Tutelas Número Cinco]]", "Corte Constitucional", "Colombia"),
    ("la [[Corte Superior de Justicia de Lima]]", "Corte Superior de Justicia", "Lima"),
]


@pytest.mark.parametrize(("marked", "court_type", "jurisdiction"), CASES)
def test_court(marked, court_type, jurisdiction):
    text, spans = read_marked(marked)
    (found,) = get_court_annotations(text)
    assert [found.coords] == spans
    assert (found.court_type, found.jurisdiction) == (court_type, jurisdiction)


@pytest.mark.parametrize(
    ("region", "jurisdiction"), [(None, ""), ("ES", "España"), ("CL", "Chile"), ("PE", "Perú"), ("MX", "")]
)
def test_name_of_several_countries(region, jurisdiction):
    (found,) = get_court_annotations("el Tribunal Constitucional falló", region=region)
    assert found.jurisdiction == jurisdiction


def test_abbreviations_get_their_names():
    names = [ant.name for ant in get_court_annotations("la SCJN, el TJUE y el TS")]
    assert names == [
        "Suprema Corte de Justicia de la Nación",
        "Tribunal de Justicia de la Unión Europea",
        "Tribunal Supremo",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "el tribunal competente",
        "el Juzgado de Instrucción que corresponda",
        "la Cámara de Comercio de Madrid y la Cámara de Diputados",
        "según la Ley Orgánica del Tribunal Constitucional",
        "el Consejo de Estado informó",
    ],
)
def test_no_court(text):
    assert get_court_list(text) == []
