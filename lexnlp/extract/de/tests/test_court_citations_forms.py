"""Docket numbers, reporters and ECLI of the German-speaking countries and the European courts."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from datetime import date

import pytest

from lexnlp.extract.de.court_citations import get_court_citation_annotation_list


def _find(text: str) -> list[str]:
    found = get_court_citation_annotation_list(text)
    assert all(text[slice(*citation.coords)] == citation.text for citation in found)
    return [citation.text for citation in found]


@pytest.mark.parametrize(
    ("text", "docket", "court", "decided", "country"),
    [
        ("BGH, Urteil vom 12.05.2016 - VII ZR 171/15", "VII ZR 171/15", "Bundesgerichtshof", date(2016, 5, 12), "DE"),
        (
            "BVerfG, Beschl. v. 1.12.2020 - 1 BvR 2656/18",
            "1 BvR 2656/18",
            "Bundesverfassungsgericht",
            date(2020, 12, 1),
            "DE",
        ),
        ("(BFH, Urteil vom 4.6.2014 I R 21/13)", "I R 21/13", "Bundesfinanzhof", date(2014, 6, 4), "DE"),
        ("so BSG B 12 R 6/18 R.", "B 12 R 6/18 R", "Bundessozialgericht", None, "DE"),
        (
            "BVerwG, Urteil vom 1. März 2020 – 6 C 12.19 –",
            "6 C 12.19",
            "Bundesverwaltungsgericht",
            date(2020, 3, 1),
            "DE",
        ),
        ("BAG 5 AZR 12/20 (A)", "5 AZR 12/20 (A)", "Bundesarbeitsgericht", None, "DE"),
        ("OLG Köln, Urteil vom 12.3.2019 – 5 U 12/18", "5 U 12/18", "Oberlandesgericht Köln", date(2019, 3, 12), "DE"),
        ("(LwZA 1/19)", "LwZA 1/19", "Bundesgerichtshof", None, "DE"),
        ("der BGH in AnwZ (Brfg) 12/20", "AnwZ (Brfg) 12/20", "Bundesgerichtshof", None, "DE"),
        ("LG Frankfurt, 2-13 S 12/19", "2-13 S 12/19", "Landgericht Frankfurt", None, "DE"),
        ("LSG NRW L 7 AS 123/19 B ER", "L 7 AS 123/19 B ER", "Landessozialgericht Nordrhein-Westfalen", None, "DE"),
        ("OGH 9.10.2014, 6 Ob 155/14h, mwN", "6 Ob 155/14h", "Oberster Gerichtshof", date(2014, 10, 9), "AT"),
        ("RIS-Justiz RS0021480", "RS0021480", "Oberster Gerichtshof", None, "AT"),
        ("VwGH 1.7.2026, Fr 2026/14/0007", "Fr 2026/14/0007", "Verwaltungsgerichtshof", date(2026, 7, 1), "AT"),
        ("VfGH 3.4.2020, E 3869/2019 ua", "E 3869/2019", "Verfassungsgerichtshof", date(2020, 4, 3), "AT"),
        ("Urteil 4A_123/2020 vom 1. März 2021", "4A_123/2020", "Bundesgericht", date(2021, 3, 1), "CH"),
        ("Urteil des BVGer A-1234/2019", "A-1234/2019", "Bundesverwaltungsgericht", None, "CH"),
        ("EuGH, C\u2011311/18", "C\u2011311/18", "Gerichtshof der Europäischen Union", None, "EU"),
        ("Rechtssache T-301/22", "T-301/22", "Gericht der Europäischen Union", None, "EU"),
    ],
)
def test_dockets(text, docket, court, decided, country):
    (citation,) = get_court_citation_annotation_list(text)
    start = text.index(docket)
    assert citation.coords == (start, start + len(docket))
    assert (citation.name, citation.kind, citation.country) == (court, "docket", country)
    assert (citation.date.date() if citation.date else None) == decided


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("BGHZ 37, 79, 81; BGHSt 12, 34", ["BGHZ 37, 79, 81", "BGHSt 12, 34"]),
        ("BVerfGE 157, 30 (45)", ["BVerfGE 157, 30 (45)"]),
        ("NJW 2016, 2183 Rn. 12; NZG 2019, 12; WM 2024, 768", ["NJW 2016, 2183", "NZG 2019, 12", "WM 2024, 768"]),
        ("BFHE 246, 130, BStBl II 2015, 293, Rz 10", ["BFHE 246, 130", "BStBl II 2015, 293"]),
        ("BStBl. 2001 II S. 101", ["BStBl. 2001 II S. 101"]),
        ("BGE 145 III 72 E. 3", ["BGE 145 III 72"]),
        ("VfSlg. 7376/1974, 16.929/2003 und", ["VfSlg. 7376/1974", "16.929/2003"]),
        ("Slg. 2003, I-5659", ["Slg. 2003, I-5659"]),
        ("(EvBl 2010/12; SZ 71/123)", ["EvBl 2010/12", "SZ 71/123"]),
        ("ECLI:EU:C:2020:559.", ["ECLI:EU:C:2020:559"]),
        ("ECLI:DE:BGH:2016:120516UVIIZR171.15.0", ["ECLI:DE:BGH:2016:120516UVIIZR171.15.0"]),
        ("(EU:C:2013:775)", ["EU:C:2013:775"]),
    ],
)
def test_reporters_and_ecli(text, expected):
    assert _find(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "(Vertrag vom 12.05.2016 über 100 Stück)",
        "Die Muster AG 2010, 12 Jahre nach der Gründung, wuchs.",
        "nach § 2 B 3/15 der Anlage",
        "eingetragen unter HRB 12345 beim Amtsgericht Köln",
        "Tel. 030 123/45, Zimmer E 12/2019",
        "Der BFH hat im Urteil entschieden.",
        "Richtlinie 2014/41/EU und BGBl. I S. 1234",
    ],
)
def test_no_citations(text):
    assert _find(text) == []
