"""Courts by name, abbreviation and place, and words that look like courts."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import pytest

from lexnlp.extract.de.courts import get_court_annotation_list


def _find(text: str, region: str | None = None) -> list[tuple]:
    found = get_court_annotation_list(text, region=region)
    assert all(text[slice(*court.coords)] == court.text for court in found)
    return [(court.text, court.name, court.country) for court in found]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Urteil des Bundesgerichtshofs vom 12.05.2016", ("Bundesgerichtshofs", "Bundesgerichtshof", "DE")),
        ("so auch BAG, Urt. v. 1.2.2020", ("BAG", "Bundesarbeitsgericht", "DE")),
        ("wie der BFH entschied", ("BFH", "Bundesfinanzhof", "DE")),
        ("wie das BSG entschied", ("BSG", "Bundessozialgericht", "DE")),
        ("wie das BVerwG entschied", ("BVerwG", "Bundesverwaltungsgericht", "DE")),
        ("wie das BVwG entschied", ("BVwG", "Bundesverwaltungsgericht", "AT")),
        ("beim Amtsgericht Bad Homburg eingetragen", ("Amtsgericht Bad Homburg", "Amtsgericht Bad Homburg", "DE")),
        ("Sitz ist Köln, AG Köln, HRB 123", ("AG Köln", "Amtsgericht Köln", "DE")),
        ("das Landgericht München I hat", ("Landgericht München I", "Landgericht München I", "DE")),
        ("LG Frankfurt (Oder), Urteil", ("LG Frankfurt (Oder)", "Landgericht Frankfurt (Oder)", "DE")),
        ("AG Frankfurt a.M., Urteil", ("AG Frankfurt a.M.", "Amtsgericht Frankfurt am Main", "DE")),
        ("OLG Frankfurt/Main, Beschluss", ("OLG Frankfurt/Main", "Oberlandesgericht Frankfurt am Main", "DE")),
        ("KG, Beschluss vom 3.4.2019", ("KG", "Kammergericht", "DE")),
        (
            "des Bayerischen Verwaltungsgerichtshofs in München",
            ("Bayerischen Verwaltungsgerichtshofs", "Bayerischer Verwaltungsgerichtshof", "DE"),
        ),
        ("der VGH Mannheim meint", ("VGH Mannheim", "Verwaltungsgerichtshof Baden-Württemberg", "DE")),
        ("laut OVG NRW ist", ("OVG NRW", "Oberverwaltungsgericht für das Land Nordrhein-Westfalen", "DE")),
        ("des Obersten Gerichtshofes vom", ("Obersten Gerichtshofes", "Oberster Gerichtshof", "AT")),
        ("der VwGH hat", ("VwGH", "Verwaltungsgerichtshof", "AT")),
        ("der VfGH hat", ("VfGH", "Verfassungsgerichtshof", "AT")),
        (
            "Das Landesgericht für Zivilrechtssachen Wien wies",
            ("Landesgericht für Zivilrechtssachen Wien", "Landesgericht für Zivilrechtssachen Wien", "AT"),
        ),
        ("Das OLG Wien hat", ("OLG Wien", "Oberlandesgericht Wien", "AT")),
        ("Das Bundesgericht hiess die Beschwerde gut", ("Bundesgericht", "Bundesgericht", "CH")),
        (
            "vor dem Handelsgericht des Kantons Bern Klage",
            ("Handelsgericht des Kantons Bern", "Handelsgericht des Kantons Bern", "CH"),
        ),
        ("Vorlage an den EuGH.", ("EuGH", "Gerichtshof der Europäischen Union", "EU")),
        (
            "Der Europäische Gerichtshof für Menschenrechte rügt",
            ("Europäische Gerichtshof für Menschenrechte", "Europäischer Gerichtshof für Menschenrechte", "INT"),
        ),
        (
            "nach der Schiedsgerichtsordnung der DIS entschieden",
            ("DIS", "Deutsche Institution für Schiedsgerichtsbarkeit", "DE"),
        ),
    ],
)
def test_courts(text, expected):
    assert _find(text) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "Das Amtsgericht hat die Klage abgewiesen.",
        "Das Landgericht Klage und Widerklage abgewiesen hat.",
        "Die Landgerichte und Oberlandesgerichte sind zuständig.",
        "Die Muster AG Köln liefert die Ware.",
        "Die Siemens AG, München, ist Beklagte.",
        "Die Muster GmbH & Co. KG, Steinstraße 5, schuldet der KG nichts.",
        "Die VG Wort nimmt Rechte wahr.",
        "Der DIS wurde aktualisiert.",
        "Das Schiedsgericht entscheidet endgültig.",
    ],
)
def test_no_courts(text):
    assert _find(text) == []


def test_region_decides_between_courts_of_the_same_name():
    text = "Das Bundesverwaltungsgericht wies die Beschwerde ab."
    assert [_find(text, region)[0][2] for region in (None, "DE", "AT", "CH")] == [None, "DE", "AT", "CH"]
    assert _find("Der Verwaltungsgerichtshof hat erwogen:", "AT")[0][2] == "AT"
    assert _find("Der Verwaltungsgerichtshof hat erwogen:", "DE") == []


def test_chamber():
    (court,) = get_court_annotation_list("Der VII. Zivilsenat des Bundesgerichtshofs hat entschieden.")
    assert (court.coords, court.chamber) == ((24, 42), "VII. Zivilsenat")
