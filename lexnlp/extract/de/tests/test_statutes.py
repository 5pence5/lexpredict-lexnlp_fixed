"""References to legislation without any outside data."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import pytest

from lexnlp.extract.de.laws import get_law_annotation_list, get_law_list


def _laws(text, region=None):
    return [(text[slice(*a.coords)], a.name) for a in get_law_annotation_list(text, region=region)]


@pytest.mark.parametrize(
    ("text", "spans"),
    [
        ("nach § 5 Abs. 2 Satz 1 Nr. 3 lit. a BGB haftet", ["§ 5 Abs. 2 Satz 1 Nr. 3 lit. a BGB"]),
        ("gemäß §§ 280, 281 BGB.", ["§§ 280, 281 BGB"]),
        ("Anspruch aus § 823 I BGB", ["§ 823 I BGB"]),
        ("Art. 6 Abs. 1 DSGVO erlaubt", ["Art. 6 Abs. 1 DSGVO"]),
        (
            "nach § 36 Absatz 1 Satz 4 des Energiewirtschaftsgesetzes",
            ["§ 36 Absatz 1 Satz 4 des Energiewirtschaftsgesetzes"],
        ),
        ("§ 3 des Gesetzes gegen den unlauteren Wettbewerb", ["§ 3 des Gesetzes gegen den unlauteren Wettbewerb"]),
        (
            "die Verordnung (EU) 2016/679 und die Richtlinie 95/46/EG",
            ["Verordnung (EU) 2016/679", "Richtlinie 95/46/EG"],
        ),
        ("im Bürgerlichen Gesetzbuch geregelt", ["Bürgerlichen Gesetzbuch"]),
        ("nach §\xa01313a ABGB und Art. 363 ff. OR", ["§\xa01313a ABGB", "Art. 363 ff. OR"]),
        ("1 SR\xa0101\n2 SR\xa0193.9", ["SR\xa0101", "SR\xa0193.9"]),
        ("i. V. m. Ziffer 1.6.2 des Anhang 1 der 4. BImSchV", ["Ziffer 1.6.2 des Anhang 1 der 4. BImSchV"]),
    ],
)
def test_references(text, spans):
    assert [span for span, _ in _laws(text)] == spans


def test_provisions_with_their_own_mark_are_references_of_their_own():
    assert _laws("aus Art. 2 Abs. 1 in Verbindung mit Art. 20 Abs. 3 GG folgt") == [
        ("Art. 2 Abs. 1", "Art. 2 Abs. 1 GG"),
        ("Art. 20 Abs. 3 GG", "Art. 20 Abs. 3 GG"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "nach § 5 dieses Vertrages",
        "gemäß § 5 Abs. 2 haftet der Verkäufer",
        "Die Max AG und die Max KG",
        "Anlage 1 der Vereinbarung",
        "Die Prüfungsordnung und das Naturgesetz",
    ],
)
def test_no_reference(text):
    assert get_law_list(text) == []


def test_attributes_and_region():
    (ant,) = get_law_annotation_list("§ 1 UWG", region="AT")
    assert (ant.provision, ant.law, ant.country) == ("§ 1", "UWG", "AT")
    assert "unlauteren Wettbewerb" in ant.title
    assert get_law_annotation_list("§ 1 UWG")[0].country is None
    assert get_law_annotation_list("§ 433 BGB")[0].country == "DE"
