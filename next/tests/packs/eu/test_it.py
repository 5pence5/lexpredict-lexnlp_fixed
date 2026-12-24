"""Italian citations, courts, companies, identifiers and values. All texts are our own."""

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
        (
            "ai sensi degli artt. 1321 e 1322 c.c.",
            [("artt. 1321", "itleg:cc#article_1321"), ("1322 c.c.", "itleg:cc#article_1322")],
        ),
        (
            "ai sensi dell'art. 2043 del codice civile",
            [("art. 2043 del codice civile", "itleg:cc#article_2043")],
        ),
        (
            "l'art. 1, comma 1, lett. b), del d.lgs. 30 giugno 2003, n. 196",
            [
                (
                    "art. 1, comma 1, lett. b), del d.lgs. 30 giugno 2003, n. 196",
                    "itleg:dlgs/196/2003#article_1/paragraph_1/letter_b",
                )
            ],
        ),
        ("la legge n. 241/1990", [("legge n. 241/1990", "itleg:legge/241/1990")]),
        ("la L. 241/90", [("L. 241/90", "itleg:legge/241/1990")]),
        (
            "l'articolo 3, primo comma, della Costituzione",
            [("articolo 3, primo comma, della Costituzione", "itleg:cost#article_3/paragraph_1")],
        ),
        (
            "gli artt. 3 e 24 Cost.",
            [("artt. 3", "itleg:cost#article_3"), ("24 Cost.", "itleg:cost#article_24")],
        ),
        (
            "l'art. 360, primo comma, n. 3, c.p.c.",
            [("art. 360, primo comma, n. 3, c.p.c.", "itleg:cpc#article_360/paragraph_1/number_3")],
        ),
        (
            "l'art. 5-bis del d.lgs. n. 33 del 2013",
            [("art. 5-bis del d.lgs. n. 33 del 2013", "itleg:dlgs/33/2013#article_5-bis")],
        ),
        (
            "l'art. 12 del D.P.R. 22 dicembre 1986, n. 917",
            [("art. 12 del D.P.R. 22 dicembre 1986, n. 917", "itleg:dpr/917/1986#article_12")],
        ),
        (
            "il decreto-legge 17 marzo 2020, n. 18, è",
            [("decreto-legge 17 marzo 2020, n. 18", "itleg:dl/18/2020")],
        ),
        (
            "Cass. civ., sez. un., n. 26972/2008",
            [("Cass. civ., sez. un., n. 26972/2008", "itcase:cass-civ/26972/2008")],
        ),
        (
            "Cass., sez. un., 11 novembre 2008, n. 26972",
            [("Cass., sez. un., 11 novembre 2008, n. 26972", "itcase:cass/26972/2008")],
        ),
        (
            "Cass. pen., sez. III, 10 maggio 2019, n. 20024",
            [("Cass. pen., sez. III, 10 maggio 2019, n. 20024", "itcase:cass-pen/20024/2019")],
        ),
        (
            "Corte cost., sentenza n. 238 del 2014",
            [("Corte cost., sentenza n. 238 del 2014", "itcase:corte-cost/238/2014")],
        ),
        (
            "Cons. Stato, sez. V, 12 marzo 2020, n. 1780",
            [("Cons. Stato, sez. V, 12 marzo 2020, n. 1780", "itcase:cds/1780/2020")],
        ),
        (
            "TAR Lazio, sez. I, 5 giugno 2020, n. 6000",
            [("TAR Lazio, sez. I, 5 giugno 2020, n. 6000", "itcase:tar-lazio/6000/2020")],
        ),
        ("ECLI:IT:COST:2014:238", [("ECLI:IT:COST:2014:238", "ecli:IT:COST:2014:238")]),
        ("l'art. 17 del GDPR", [("art. 17 del GDPR", "celex:32016R0679#article_17")]),
        ("l'art. 101 TFUE", [("art. 101 TFUE", "celex:12016E#article_101")]),
        (
            "l'art. 6, paragrafo 1, lettera f), del regolamento (UE) 2016/679",
            [
                (
                    "art. 6, paragrafo 1, lettera f), del regolamento (UE) 2016/679",
                    "celex:32016R0679#article_6/paragraph_1/point_f",
                )
            ],
        ),
        ("l'articolo 8 della CEDU", [("articolo 8 della CEDU", "int:echr#article_8")]),
        ("la causa C-131/12, Google Spain", [("causa C-131/12", "cjeu:C-131/12")]),
        (
            "la Gazzetta Ufficiale n. 153 del 3 luglio 2023",
            [("Gazzetta Ufficiale n. 153 del 3 luglio 2023", "itgu:2023/153")],
        ),
        (
            "la Gazzetta Ufficiale del 3 luglio 2023, n. 153",
            [("Gazzetta Ufficiale del 3 luglio 2023, n. 153", "itgu:2023/153")],
        ),
        (
            "l'art. 2 della legge regionale 12 marzo 2005, n. 12, della Lombardia",
            [("art. 2 della legge regionale 12 marzo 2005, n. 12", None)],
        ),
        (
            "l'articolo 3, lettera m), dell'articolo 10",
            [("articolo 3, lettera m)", None), ("articolo 10", None)],
        ),
        ("l'art. 7 del presente contratto", [("art. 7 del presente contratto", None)]),
        (
            "l'art. 183, comma 6, nn. 1, 2 e 3, c.p.c.",
            [
                ("art. 183, comma 6, nn. 1", "itleg:cpc#article_183/paragraph_6/number_1"),
                ("2", "itleg:cpc#article_183/paragraph_6/number_2"),
                ("3, c.p.c.", "itleg:cpc#article_183/paragraph_6/number_3"),
            ],
        ),
    ],
)
def test_references(text: str, expected: list[tuple[str, str | None]]) -> None:
    assert [(text[m.start : m.end], m.value.id) for m in references("it").find(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Tribunale di Milano e Corte d'appello di Roma", ["trib-milano", "corte-appello-roma"]),
        ("TAR Lazio, Roma, e Cons. Stato", ["tar-lazio-roma", "cds"]),
        ("la Corte dei conti europea", ["eca"]),
    ],
)
def test_courts(text: str, expected: list[str]) -> None:
    assert [court.id for court in references("it").courts(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "la Rossi Costruzioni S.p.A. contro la Bianchi & Figli S.r.l.",
            ["Rossi Costruzioni S.p.A.", "Bianchi & Figli S.r.l."],
        ),
        ("la società Alfa Beta s.r.l. in liquidazione", ["Alfa Beta s.r.l."]),
    ],
)
def test_companies(text: str, expected: list[str]) -> None:
    assert [text[m.start : m.end] for m in companies("it").find(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("P.IVA 00743110157", [("00743110157", True)]),
        ("P.IVA 00743110158", [("00743110158", False)]),
    ],
)
def test_identifiers(text: str, expected: list[tuple[str, bool | None]]) -> None:
    assert [(m.value.value, m.value.valid) for m in identifiers().find(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("il 1° gennaio 2020 e il 3 febbraio 2021", ["2020-01-01", "2021-02-03"]),
        ("1o gennaio 2014", ["2014-01-01"]),
    ],
)
def test_dates(text: str, expected: list[str]) -> None:
    assert [iso(m.value) for m in values("it").dates(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"), [("euro 1.250.000,50 e € 300", ["1250000.50", "300"])]
)
def test_money(text: str, expected: list[str]) -> None:
    assert [m.value.amount for m in values("it").money(text)] == [Decimal(n) for n in expected]


@pytest.mark.parametrize(("text", "expected"), [("il 5,5% e il dieci per cento", ["5.5", "10"])])
def test_percents(text: str, expected: list[str]) -> None:
    assert [m.value.percent for m in values("it").percents(text)] == [Decimal(n) for n in expected]


def test_hostile_text_is_fast() -> None:
    reader = references("it")
    reader.find("")

    def read() -> None:
        for piece in ("artt. 1, 2, 3, 4 e ", "Cass. civ., sez. un., ", "legge n. ", "("):
            list(reader.find(piece * (20_000 // len(piece))))

    assert least_seconds(read, 2) < 2
