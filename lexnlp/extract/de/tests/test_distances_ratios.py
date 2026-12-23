"""Distances and ratios in German text."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from decimal import Decimal

import pytest

from lexnlp.extract.de.distances import get_distance_annotation_list, get_distance_list
from lexnlp.extract.de.ratios import get_ratio_annotation_list, get_ratio_list


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Der Abstand beträgt 3,5 km oder", [("3,5 km", Decimal("3.5"), "kilometer")]),
        ("mindestens 1.500 Meter vom Ufer", [("1.500 Meter", Decimal(1500), "meter")]),
        ("im Umkreis von fünfzig Metern", [("fünfzig Metern", Decimal(50), "meter")]),
        ("ein 50-Meter-Abstand", [("50-Meter", Decimal(50), "meter")]),
        ("innerhalb von 12 Seemeilen", [("12 Seemeilen", Decimal(12), "nautical_mile")]),
        ("1/2 Zoll dick", [("1/2 Zoll", Decimal("0.5"), "inch")]),
        (
            "10,5 cm x 20 mm",
            [("10,5 cm", Decimal("10.5"), "centimeter"), ("20 mm", Decimal(20), "millimeter")],
        ),
        ("50 m² Wohnfläche, 3 m³ Holz, 50 km/h, 5 m/s, 2 Zollbeamte, 5 M", []),
    ],
)
def test_distances(text, expected):
    found = get_distance_annotation_list(text)
    assert [(d.text, d.amount, d.distance_type) for d in found] == expected
    assert all(text[slice(*d.coords)] == d.text for d in found)


def test_distance_region_and_tuples():
    assert [a.amount for a in get_distance_annotation_list("1'500 m", region="CH")] == [Decimal(1500)]
    assert get_distance_list("2 km", return_sources=True) == [(Decimal(2), "kilometer", "2 km")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("im Verhältnis 60 zu 40 geteilt", ("60 zu 40", 60, 40, Decimal("1.5"))),
        ("im Verhältnis von zwei zu eins", ("zwei zu eins", 2, 1, Decimal(2))),
        ("Umtauschverhältnis: 3:1", ("3:1", 3, 1, Decimal(3))),
        ("im Verhältnis 1:10 zusammengelegt", ("1:10", 1, 10, Decimal("0.1"))),
        ("Lageplan im Maßstab 1:1.000", ("1:1.000", 1, 1000, Decimal("0.001"))),
    ],
)
def test_ratios(text, expected):
    (ratio,) = get_ratio_annotation_list(text)
    assert (ratio.text, ratio.left, ratio.right, ratio.ratio) == expected
    assert ratio.coords == (text.index(expected[0]), text.index(expected[0]) + len(expected[0]))


@pytest.mark.parametrize(
    "text",
    [
        "um 10:30 Uhr",
        "von 8:00 bis 16:00",
        "nach ISO 9001:2015",
        "von 3 zu 5",
        "das Verhältnis Käufer zu Verkäufer",
        "3:0",
    ],
)
def test_no_ratios(text):
    assert get_ratio_list(text) == []
