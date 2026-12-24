"""Dutch citations, courts, companies, identifiers and values. All texts are our own."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext.packs.eu.entities import companies, identifiers
from lexnext.packs.eu.references import references
from lexnext.packs.eu.values import iso, values
from tests.clock import least_seconds


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("op grond van artikel 6:162 BW", [("artikel 6:162 BW", "nlleg:bw#article_6:162")]),
        (
            "op grond van art. 7:658 lid 2 BW",
            [("art. 7:658 lid 2 BW", "nlleg:bw#article_7:658/paragraph_2")],
        ),
        (
            "in artikel 3, eerste lid, onder a, van de Awb",
            [
                (
                    "artikel 3, eerste lid, onder a, van de Awb",
                    "nlleg:awb#article_3/paragraph_1/letter_a",
                )
            ],
        ),
        (
            "de artikelen 3:2 en 3:46 van de Awb",
            [
                ("artikelen 3:2", "nlleg:awb#article_3:2"),
                ("3:46 van de Awb", "nlleg:awb#article_3:46"),
            ],
        ),
        (
            "artikel 8:75a van de Algemene wet bestuursrecht",
            [("artikel 8:75a van de Algemene wet bestuursrecht", "nlleg:awb#article_8:75a")],
        ),
        ("artikel 10e van de Awb", [("artikel 10e van de Awb", "nlleg:awb#article_10e")]),
        (
            "artikel 2, tweede en derde lid, van de Awb",
            [
                ("artikel 2, tweede", "nlleg:awb#article_2/paragraph_2"),
                ("derde lid, van de Awb", "nlleg:awb#article_2/paragraph_3"),
            ],
        ),
        ("ECLI:NL:HR:2012:BV1301", [("ECLI:NL:HR:2012:BV1301", "ecli:NL:HR:2012:BV1301")]),
        (
            "HR 22 december 2017, ECLI:NL:HR:2017:3264",
            [("HR 22 december 2017, ECLI:NL:HR:2017:3264", "ecli:NL:HR:2017:3264")],
        ),
        (
            "HR 5 oktober 2012, LJN BW9239",
            [("HR 5 oktober 2012, LJN BW9239", "ecli:NL:HR:2012:BW9239")],
        ),
        (
            "HR 13 maart 1981, NJ 1981/635",
            [("HR 13 maart 1981, NJ 1981/635", "nlcase:nj/1981/635")],
        ),
        (
            "de Wet van 6 november 1997, Stb. 1997, 510",
            [("Wet van 6 november 1997, Stb. 1997, 510", "nlstb:1997/510")],
        ),
        (
            "Kamerstukken II 2020/21, 35 915, nr. 3",
            [("Kamerstukken II 2020/21, 35 915, nr. 3", "nlkst:35915/3")],
        ),
        ("art. 81 lid 1 RO", [("art. 81 lid 1 RO", "nlleg:ro#article_81/paragraph_1")]),
        ("artikel 6 EVRM", [("artikel 6 EVRM", "int:echr#article_6")]),
        (
            "artikel 6 van het Europees Verdrag voor de rechten van de mens",
            [
                (
                    "artikel 6 van het Europees Verdrag voor de rechten van de mens",
                    "int:echr#article_6",
                )
            ],
        ),
        ("artikel 17 AVG", [("artikel 17 AVG", "celex:32016R0679#article_17")]),
        ("artikel 101 VWEU", [("artikel 101 VWEU", "celex:12016E#article_101")]),
        (
            "artikel 6, lid 1, onder f), van Verordening (EU) 2016/679",
            [
                (
                    "artikel 6, lid 1, onder f), van Verordening (EU) 2016/679",
                    "celex:32016R0679#article_6/paragraph_1/point_f",
                )
            ],
        ),
        ("zaak C-131/12, Google Spain", [("zaak C-131/12", "cjeu:C-131/12")]),
        (
            "artikel 34, tweede lid, aanhef en onder e, is bepaald",
            [("artikel 34, tweede lid, aanhef en onder e", None)],
        ),
        ("artikel 5 van deze overeenkomst", [("artikel 5 van deze overeenkomst", None)]),
        (
            "de artikelen 10 en 11 van de Belgische Grondwet",
            [
                ("artikelen 10", "beleg:gw#article_10"),
                ("11 van de Belgische Grondwet", "beleg:gw#article_11"),
            ],
        ),
        (
            "arrest nr. 135/2017 van 30 november 2017 van het Grondwettelijk Hof",
            [("arrest nr. 135/2017 van 30 november 2017", "becase:gwh/135/2017")],
        ),
        (
            "Cass. 1 juni 2021, P.21.0325.N",
            [("Cass. 1 juni 2021, P.21.0325.N", "becase:cass/P.21.0325.N")],
        ),
        (
            "artikel 44/11/8bis van de wet op het politieambt",
            [
                (
                    "artikel 44/11/8bis van de wet op het politieambt",
                    "beleg:wet/1992-08-05#article_44/11/8bis",
                )
            ],
        ),
        (
            "artikel 65/1, § 2, eerste lid, van de Wegverkeerswet",
            [
                (
                    "artikel 65/1, § 2, eerste lid, van de Wegverkeerswet",
                    "beleg:wet/1968-03-16#article_65/1/paragraph_2/subparagraph_1",
                )
            ],
        ),
        (
            "het Hof van Cassatie: artikel 870 van het Gerechtelijk Wetboek",
            [("artikel 870 van het Gerechtelijk Wetboek", "beleg:gerw#article_870")],
        ),
        (
            "het Grondwettelijk Hof: artikel 5, § 1, 2°, van de wet van 30 juli 2018",
            [
                (
                    "artikel 5, § 1, 2°, van de wet van 30 juli 2018",
                    "beleg:wet/2018-07-30#article_5/paragraph_1/number_2",
                )
            ],
        ),
        ("de cao, artikel 5", [("artikel 5", None)]),
        (
            "uitspraak van 23 juni 2010 in zaak nr. 200908558/1/V6",
            [
                (
                    "uitspraak van 23 juni 2010 in zaak nr. 200908558/1/V6",
                    "nlcase:rvs/200908558/1/V6",
                )
            ],
        ),
    ],
)
def test_references(text: str, expected: list[tuple[str, str | None]]) -> None:
    assert [(text[m.start : m.end], m.value.id) for m in references("nl").find(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "de Rechtbank Rotterdam en het Gerechtshof Den Haag",
            ["rechtbank-rotterdam", "gerechtshof-den-haag"],
        ),
        ("het Hof van Beroep te Brussel", ["hvb-brussel"]),
    ],
)
def test_courts(text: str, expected: list[str]) -> None:
    assert [court.id for court in references("nl").courts(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Jansen Bouw B.V. tegen Van Dijk Holding N.V.",
            ["Jansen Bouw B.V.", "Van Dijk Holding N.V."],
        ),
        ("de Stichting Woonzorg", ["Stichting Woonzorg"]),
    ],
)
def test_companies(text: str, expected: list[str]) -> None:
    assert [text[m.start : m.end] for m in companies("nl").find(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("KvK-nummer 12345678", [("12345678", None)]),
        ("RSIN 123456782", [("123456782", True)]),
        ("RSIN 123456783", [("123456783", False)]),
        ("BSN 123456782", []),
    ],
)
def test_identifiers(text: str, expected: list[tuple[str, bool | None]]) -> None:
    assert [(m.value.value, m.value.valid) for m in identifiers().find(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"), [("op 1 januari 2020 en in mei 2021", ["2020-01-01", "2021-05"])]
)
def test_dates(text: str, expected: list[str]) -> None:
    assert [iso(m.value) for m in values("nl").dates(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"), [("€ 1.250.000,50 en 300 euro", ["1250000.50", "300"])]
)
def test_money(text: str, expected: list[str]) -> None:
    assert [m.value.amount for m in values("nl").money(text)] == [Decimal(n) for n in expected]


@pytest.mark.parametrize(("text", "expected"), [("5,5% en tien procent", ["5.5", "10"])])
def test_percents(text: str, expected: list[str]) -> None:
    assert [m.value.percent for m in values("nl").percents(text)] == [Decimal(n) for n in expected]


def test_hostile_text_is_fast() -> None:
    reader = references("nl")
    reader.find("")

    def read() -> None:
        for piece in ("art. 1, 2, 3, 4 en ", "eerste en ", "wet van ", "("):
            list(reader.find(piece * (20_000 // len(piece))))

    assert least_seconds(read, 2) < 2


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Belgium
        (
            "artikel 93 van het besluit van de Regent van 23 augustus 1948",
            [
                (
                    "artikel 93 van het besluit van de Regent van 23 augustus 1948",
                    "beleg:rb/1948-08-23#article_93",
                )
            ],
        ),
        (
            "titel VI, hoofdstuk II, van de wetten op de Raad van State",
            [
                (
                    "titel VI, hoofdstuk II, van de wetten op de Raad van State",
                    "beleg:wet/1973-01-12#title_VI/chapter_II",
                )
            ],
        ),
        (
            "In België: artikel 7, §3, van de kaderwet van 1 maart 1976",
            [
                (
                    "artikel 7, §3, van de kaderwet van 1 maart 1976",
                    "beleg:wet/1976-03-01#article_7/paragraph_3",
                )
            ],
        ),
        (
            "artikel 3 van het decreet van het Vlaamse Gewest van 25 april 2014",
            [
                (
                    "artikel 3 van het decreet van het Vlaamse Gewest van 25 april 2014",
                    "beleg:decreet/2014-04-25#article_3",
                )
            ],
        ),
        (
            "de wet van 16 maart 1968 (hierna : de Verkeerswet) en artikel 5 van de Verkeerswet, "
            "zegt het Grondwettelijk Hof",
            [
                ("wet van 16 maart 1968", "beleg:wet/1968-03-16"),
                ("artikel 5 van de Verkeerswet", "beleg:wet/1968-03-16#article_5"),
            ],
        ),
        (
            "de wet van 29 juli 1991, in het bijzonder de artikelen 2 en 3 hiervan. België",
            [
                ("wet van 29 juli 1991", "beleg:wet/1991-07-29"),
                ("artikelen 2", "beleg:wet/1991-07-29#article_2"),
                ("3 hiervan", "beleg:wet/1991-07-29#article_3"),
            ],
        ),
        (
            "artikel 9 van het Verdrag van Aarhus",
            [("artikel 9 van het Verdrag van Aarhus", "int:aarhus#article_9")],
        ),
        ("artikel 9 van CAO nr. 109", [("artikel 9 van CAO nr. 109", "beleg:cao/109#article_9")]),
        (
            "RvS 12 januari 2022, nr. 252.610",
            [("RvS 12 januari 2022, nr. 252.610", "becase:rvs/252610")],
        ),
        (
            "RvV 3 mei 2021, nr. 254.123",
            [("RvV 3 mei 2021, nr. 254.123", "becase:rvv/254123")],
        ),
        # "2o" is written for "2°", and an article number can have a letter inside
        (
            "artikel 2.12, onder a, onder 2o, Wabo",
            [
                (
                    "artikel 2.12, onder a, onder 2o, Wabo",
                    "nlleg:wabo#article_2.12/letter_a/number_2",
                )
            ],
        ),
        # "That article" has the law it had before
        (
            "Artikel 6:162 BW is van belang. In dat artikel 6:162 staat meer.",
            [
                ("Artikel 6:162 BW", "nlleg:bw#article_6:162"),
                ("artikel 6:162", "nlleg:bw#article_6:162"),
            ],
        ),
        # An act that changes another one
        (
            "ARTIKEL I  De Gemeentewet wordt als volgt gewijzigd:\nA\nArtikel 9 vervalt.\n"
            "ARTIKEL II\nArtikel 12 vervalt.",
            [
                ("Gemeentewet", "nlleg:gemw"),
                ("Artikel 9", "nlleg:gemw#article_9"),
                ("Artikel 12", None),
            ],
        ),
        (
            "In de Waterwet wordt in artikel 7.10 een lid ingevoegd",
            [("Waterwet wordt in artikel 7.10", "nlleg:bwbr0025458#article_7.10")],
        ),
        (
            "de beschikking van 17 september 2024 met toepassing van artikel 39/73",
            [("artikel 39/73", None)],
        ),
        # Headings of contracts, and a judgment that points at itself
        ("De koper betaalt.\nArtikel 5. De verkoper levert.", []),
        ("Inhoud\n2. Artikel 2: Totstandkoming van de overeenkomst 3\n", []),
        ("De rechtbank is in overweging 6 tot en met 6.6 ingegaan op de zaak.", []),
    ],
)
def test_belgium_and_later_families(text: str, expected: list[tuple[str, str | None]]) -> None:
    assert [(text[m.start : m.end], m.value.id) for m in references("nl").find(text)] == expected


def test_years_of_a_copyright_line_are_no_part_of_a_name() -> None:
    text = "Copyright © 2013-2026 Voorbeeld B.V. Alle rechten"
    assert [text[m.start : m.end] for m in companies("nl").find(text)] == ["Voorbeeld B.V."]
