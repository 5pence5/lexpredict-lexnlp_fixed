"""Distances, ratios, addresses of web pages, phones, trademarks and copyright notices of Spanish texts."""

from decimal import Decimal as D

import pytest

from lexnlp.extract.es.copyrights import get_copyright_annotations
from lexnlp.extract.es.distances import get_distance_annotations, get_distance_list
from lexnlp.extract.es.pii import get_email_list, get_phone_annotations, get_phone_list, get_pii_annotation_list
from lexnlp.extract.es.ratios import get_ratio_annotations, get_ratio_list
from lexnlp.extract.es.tests.marked_text import read_marked
from lexnlp.extract.es.trademarks import get_entity_suffix_list, get_trademark_annotations
from lexnlp.extract.es.urls import get_url_annotations, get_url_list


@pytest.mark.parametrize(
    ("marked", "amount", "unit"),
    [
        ("a [[10 km]] de la costa", D(10), "kilometer"),
        ("a [[2,5 kms]] de la costa", D("2.5"), "kilometer"),
        ("a menos de [[quinientos (500) metros]] del local", D(500), "meter"),
        ("dentro de [[5 millas náuticas]].", D(5), "nautical_mile"),
    ],
)
def test_distance(marked, amount, unit):
    text, spans = read_marked(marked)
    (found,) = get_distance_annotations(text)
    assert [found.coords] == spans
    assert (found.amount, found.distance_type) == (amount, unit)


def test_areas_are_no_distances():
    assert get_distance_list("un local de 120 m2 y un almacén de 80 metros cuadrados por 3 mil pesos") == []


@pytest.mark.parametrize(
    ("marked", "left", "right", "ratio"),
    [
        ("un canje en proporción de [[dos a uno]].", D(2), D(1), D(2)),
        ("un ratio de deuda de [[60:40]].", D(60), D(40), D("1.5")),
    ],
)
def test_ratio(marked, left, right, ratio):
    text, spans = read_marked(marked)
    (found,) = get_ratio_annotations(text)
    assert [found.coords] == spans
    assert (found.left, found.right, found.ratio) == (left, right, ratio)


@pytest.mark.parametrize("text", ["a las 10:30 horas", "de 3 a 5 años", "según Juan 3:16:2"])
def test_no_ratio(text):
    assert get_ratio_list(text) == []


def test_urls():
    text, spans = read_marked(
        "ver [[https://www.boe.es/eli/es/lo/2018/12/05/3]]. y ([[www.poderjudicial.es]]) o [[sede.gob.es]],"
    )
    assert [ant.coords for ant in get_url_annotations(text)] == spans
    assert get_url_list("escriba a info@boe.es o a S.A.C.O. del 5.5.co") == []


def test_phones():
    text, spans = read_marked("Tel. [[91 234 56 78]], móvil [[+34 612 345 678]] o en México [[+52 (55) 1234-5678]]")
    assert [ant.coords for ant in get_phone_annotations(text)] == spans
    assert get_phone_list(text) == ["912345678", "34612345678", "525512345678"]


def test_no_phones():
    assert get_phone_list("el expediente 912345678, por 600 000 000 euros, en ES91 2100 0418 4502 0005 1332") == []


def test_pii():
    text = "Contacto: juan.perez@empresa.com.mx, teléfono 5512345678."
    assert get_email_list(text) == ["juan.perez@empresa.com.mx"]
    assert [ant.text for ant in get_pii_annotation_list(text)] == ["5512345678"]


def test_trademarks():
    text, spans = read_marked("los productos [[Danone®]], [[Cola Cao™]] y la marca «[[Zara]]» de moda")
    found = list(get_trademark_annotations(text))
    assert [ant.coords for ant in found] == spans
    assert [ant.trademark for ant in found] == ["Danone", "Cola Cao", "Zara"]


def test_companies():
    text, spans = read_marked(
        "entre [[Iberia, S.A.]] y [[Cemex, S.A.B. de C.V.]], y también [[Construcciones ACME S.A.S.]]"
    )
    assert [ant.coords for ant in get_entity_suffix_list(text)] == spans


@pytest.mark.parametrize(
    ("marked", "name", "start", "end"),
    [
        # the name once ended at "Iberia S"
        ("[[© 2020 Iberia S.A.]] es una empresa.", "Iberia S.A.", 2020, None),
        ("[[Copyright 2020 Iberia, S.A.]] Todos los derechos reservados.", "Iberia, S.A.", 2020, None),
        ("[[(c) 2001-2005 Cemex, S.A.B. de C.V.]]", "Cemex, S.A.B. de C.V.", 2001, 2005),
    ],
)
def test_copyright_keeps_the_legal_form(marked, name, start, end):
    text, spans = read_marked(marked)
    (found,) = get_copyright_annotations(text)
    assert [found.coords] == spans
    assert (found.name, found.year_start, found.year_end) == (name, start, end)
