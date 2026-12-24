# ruff: noqa: E501
"""Spanish citations, courts, companies, identifiers and values. Every case is a short text of our own."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext.packs.eu.entities import companies, identifiers
from lexnext.packs.eu.references import references
from lexnext.packs.eu.values import iso, values
from tests.clock import least_seconds

LPAC = "esleg:ley/39/2015"
CC = "esleg:cc"


def found(text: str) -> list[tuple[str, str | None]]:
    """List the references as (text, id)."""
    return [(text[m.start : m.end], m.value.id) for m in references("es").find(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # laws by rank, number and date
        ("la Ley 39/2015, de 1 de octubre, dispone", [("Ley 39/2015, de 1 de octubre", LPAC)]),
        (
            "la Ley 30/92, de 26 de noviembre",
            [("Ley 30/92, de 26 de noviembre", "esleg:ley/30/1992")],
        ),
        ("la Ley Orgánica 3/2018", [("Ley Orgánica 3/2018", "esleg:lo/3/2018")]),
        (
            "el Real Decreto-ley 5/2023, de 28 de junio",
            [("Real Decreto-ley 5/2023, de 28 de junio", "esleg:rdl/5/2023")],
        ),
        (
            "la Orden ECO/734/2004, de 11 de marzo",
            [("Orden ECO/734/2004, de 11 de marzo", "esleg:orden/eco/734/2004")],
        ),
        (
            "las Leyes 39/2015 y 40/2015, de 1 de octubre",
            [("Leyes 39/2015", LPAC), ("40/2015, de 1 de octubre", "esleg:ley/40/2015")],
        ),
        # RDL stands for two ranks; the number and date tell which
        ("el RDL 1/2010", [("RDL 1/2010", "esleg:rdleg/1/2010")]),
        ("el RDL 3/2012, de 10 de febrero", [("RDL 3/2012, de 10 de febrero", "esleg:rdl/3/2012")]),
        # regional laws, told apart by date or by region
        ("la Ley 18/2003, de 4 de julio", [("Ley 18/2003, de 4 de julio", "esleg:ct/ley/18/2003")]),
        ("la Ley 18/2003 de Cataluña", [("Ley 18/2003", "esleg:ct/ley/18/2003")]),
        (
            "la Ley Foral 35/2002, de 20 de diciembre",
            [("Ley Foral 35/2002, de 20 de diciembre", "esleg:nc/ley-foral/35/2002")],
        ),
        # names and abbreviations
        (
            "según el artículo 1.902 del Código Civil",
            [("artículo 1.902 del Código Civil", f"{CC}#article_1902")],
        ),
        (
            "los arts. 1.902 y 1.903 CC",
            [("arts. 1.902", f"{CC}#article_1902"), ("1.903 CC", f"{CC}#article_1903")],
        ),
        (
            "los arts. 217 LEC y 24 CE",
            [("arts. 217 LEC", "esleg:ley/1/2000#article_217"), ("24 CE", "esleg:ce#article_24")],
        ),
        (
            "el Estatuto de Autonomía de Cataluña",
            [("Estatuto de Autonomía de Cataluña", "esleg:lo/6/2006")],
        ),
        # parts of an article
        (
            "la letra b) del artículo 5.1 de la LOPDGDD",
            [
                (
                    "letra b) del artículo 5.1 de la LOPDGDD",
                    "esleg:lo/3/2018#article_5/paragraph_1/letter_b",
                )
            ],
        ),
        (
            "el párrafo segundo del art. 18.2 LEC",
            [
                (
                    "párrafo segundo del art. 18.2 LEC",
                    "esleg:ley/1/2000#article_18/paragraph_2/subparagraph_2",
                )
            ],
        ),
        (
            "el artículo 14 bis.2 de la Ley 7/1998",
            [("artículo 14 bis.2 de la Ley 7/1998", "esleg:ley/7/1998#article_14 bis/paragraph_2")],
        ),
        (
            "la D.A. 3.ª de la LEC",
            [("D.A. 3.ª de la LEC", "esleg:ley/1/2000#other_disposición adicional tercera")],
        ),
        (
            "la disposición adicional décima bis de la Ley 7/1985",
            [
                (
                    "disposición adicional décima bis de la Ley 7/1985",
                    "esleg:ley/7/1985#other_disposición adicional décima bis",
                )
            ],
        ),
        # pointing back
        (
            "La Ley 39/2015, de 1 de octubre. El artículo 5 de la citada Ley. El artículo 6 del mismo texto legal.",
            [
                ("Ley 39/2015, de 1 de octubre", LPAC),
                ("artículo 5 de la citada Ley", f"{LPAC}#article_5"),
                ("artículo 6 del mismo texto legal", f"{LPAC}#article_6"),
            ],
        ),
        (
            "La Ley 2/2017, de 3 de febrero, de la Generalitat (en adelante, LFSV). El artículo 3 de la LFSV.",
            [
                ("Ley 2/2017, de 3 de febrero", "esleg:vc/ley/2/2017"),
                ("artículo 3 de la LFSV", "esleg:vc/ley/2/2017#article_3"),
            ],
        ),
        # the text cites the older of two laws of one name
        (
            "La Ley 30/2007, de 30 de octubre. El art. 5 de la LCSP.",
            [
                ("Ley 30/2007, de 30 de octubre", "esleg:ley/30/2007"),
                ("art. 5 de la LCSP", "esleg:ley/30/2007#article_5"),
            ],
        ),
        ("el artículo 27 del contrato", [("artículo 27", None)]),
        # EU and international law in Spanish words
        (
            "los artículos 9 y 14 del Reglamento (CE) n.º 593/2008",
            [
                ("artículos 9", "celex:32008R0593#article_9"),
                ("14 del Reglamento (CE) n.º 593/2008", "celex:32008R0593#article_14"),
            ],
        ),
        ("el asunto C-131/12, apartado 88", [("asunto C-131/12", "cjeu:C-131/12#paragraph_88")]),
        # judgments
        (
            "la STS 123/2019, de 1 de marzo (rec. 123/2017)",
            [("STS 123/2019, de 1 de marzo (rec. 123/2017)", "escase:ts/123/2019")],
        ),
        (
            "la STS de 5 de mayo de 2010 (rec. 123/2009)",
            [("STS de 5 de mayo de 2010 (rec. 123/2009)", None)],
        ),
        (
            "las SSTC 11/1981, de 8 de abril, FJ 5, y 53/1985",
            [
                ("SSTC 11/1981, de 8 de abril", "escase:tc/11/1981#paragraph_5"),
                ("53/1985", "escase:tc/53/1985"),
            ],
        ),
        (
            "la SAP de Barcelona, Sección 15.ª, núm. 123/2019, de 4 de marzo",
            [("SAP de Barcelona, Sección 15.ª, núm. 123/2019, de 4 de marzo", None)],
        ),
        (
            "Roj: STS 1234/2019 - ECLI:ES:TS:2019:1234",
            [
                ("Roj: STS 1234/2019", "ecli:ES:TS:2019:1234"),
                ("ECLI:ES:TS:2019:1234", "ecli:ES:TS:2019:1234"),
            ],
        ),
        ("sentencia (RJ 2010\\1234)", [("RJ 2010\\1234", "aranzadi:RJ/2010/1234")]),
        # official journals and resolutions
        (
            "el BOE núm. 236, de 2 de octubre de 2015",
            [("BOE núm. 236, de 2 de octubre de 2015", "esboe:2015/236")],
        ),
        ("la norma BOE-A-2015-10565", [("BOE-A-2015-10565", LPAC)]),
        (
            "la Resolución de la DGSJFP de 5 de mayo de 2021",
            [("Resolución de la DGSJFP de 5 de mayo de 2021", None)],
        ),
    ],
)
def test_references(text: str, expected: list[tuple[str, str | None]]) -> None:
    """Each citation has its exact text and id."""
    assert found(text) == expected


def test_details() -> None:
    """Dates in lists, chambers and the regional laws of the same number are kept."""
    listed = references("es").find(
        "Resoluciones de 5 de mayo y 6 de junio de 2010 de la Dirección General"
    )
    assert [m.value.date for m in listed] == ["2010-05-05", "2010-06-06"]
    (judgment,) = references("es").find("la STS, Sala 1.ª, núm. 376/2017, de 14 de junio")
    assert dict(judgment.value.fields)["chamber"] == "Sala 1.ª"
    (law,) = references("es").find("la Ley 3/2009")
    assert law.value.id == "esleg:ley/3/2009"
    assert "esleg:ct/ley/3/2009" in dict(law.value.fields)["also"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "la Sala de lo Civil del Tribunal Supremo",
            ("Sala de lo Civil del Tribunal Supremo", "ts", "Sala de lo Civil"),
        ),
        (
            "el Juzgado de Primera Instancia n.º 5 de Madrid",
            ("Juzgado de Primera Instancia n.º 5 de Madrid", "jpi-madrid-5", None),
        ),
        (
            "el Juzgado de lo Mercantil núm. 2 de Barcelona",
            ("Juzgado de lo Mercantil núm. 2 de Barcelona", "jm-barcelona-2", None),
        ),
        (
            "la Sección 15.ª de la Audiencia Provincial de Barcelona",
            (
                "Sección 15.ª de la Audiencia Provincial de Barcelona",
                "ap-barcelona",
                "Sección 15.ª",
            ),
        ),
        (
            "el Tribunal Superior de Justicia de Cataluña",
            ("Tribunal Superior de Justicia de Cataluña", "tsj-cataluna", None),
        ),
        ("la Audiencia Nacional", ("Audiencia Nacional", "an", None)),
        (
            "el Tribunal de Justicia de la Unión Europea",
            ("Tribunal de Justicia de la Unión Europea", "cjeu", None),
        ),
    ],
)
def test_courts(text: str, expected: tuple[str, str, str | None]) -> None:
    """Courts have their id, seat, number and chamber."""
    assert [(text[c.start : c.end], c.id, c.chamber) for c in references("es").courts(text)] == [
        expected
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "La mercantil Alfa Beta, S.L. y Construcciones Gama, S.A.U.",
            [("Alfa Beta, S.L.", "SL"), ("Construcciones Gama, S.A.U.", "SAU")],
        ),
        (
            "INMOBILIARIA DEL SUR, SOCIEDAD ANÓNIMA",
            [("INMOBILIARIA DEL SUR, SOCIEDAD ANÓNIMA", "SA")],
        ),
        ("la Administradora Única de Alfa Beta, S.L.", [("Alfa Beta, S.L.", "SL")]),
        ("La sociedad se constituyó en Madrid.", []),
    ],
)
def test_companies(text: str, expected: list[tuple[str, str]]) -> None:
    """Company names end with their legal form and leave out the words before."""
    assert [(text[c.start : c.end], c.form) for c in companies("es").find(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("con CIF B-67229641", ("es.nif", "B67229641", True)),
        ("con NIF 12345678Z", ("es.nif", "12345678Z", True)),
        ("con NIF 12345678A", ("es.nif", "12345678A", False)),
        ("con NIE X1234567L", ("es.nif", "X1234567L", True)),
        ("NIG: 28079 13 3 2019 0001234", ("es.nig", "2807913320190001234", None)),
        (
            "referencia catastral 6415801UM5161E0001PS",
            ("es.catastro", "6415801UM5161E0001PS", None),
        ),
    ],
)
def test_identifiers(text: str, expected: tuple[str, str, bool | None]) -> None:
    """Numbers carry their scheme and the result of their check digit."""
    assert [
        (i.value.scheme, i.value.value, i.value.valid) for i in identifiers("es").find(text)
    ] == [expected]


def test_company_register() -> None:
    """The sheet number keeps its volume, book and page."""
    text = "Registro Mercantil de Madrid, tomo 1.234, libro 0, folio 56, sección 8.ª, hoja M-123456, inscripción 1.ª"
    (sheet,) = identifiers("es").find(text)
    assert (text[sheet.start : sheet.end], sheet.value.value) == ("M-123456", "M123456")
    assert dict(sheet.value.fields) == {"volume": "1.234", "book": "0", "sheet": "56"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("pagó 1.234,56 €", [("1.234,56 €", "1234.56", "EUR")]),
        ("pagó 500.000 pesetas", [("500.000 pesetas", "500000", "ESP")]),
        ("pagó 2,5 millones de euros", [("2,5 millones de euros", "2500000", "EUR")]),
        (
            "la cantidad de mil doscientos euros (1.200 €)",
            [("mil doscientos euros", "1200", "EUR"), ("1.200 €", "1200", "EUR")],
        ),
    ],
)
def test_money(text: str, expected: list[tuple[str, str, str]]) -> None:
    """Amounts in digits and in words."""
    result = [
        (text[m.start : m.end], m.value.amount, m.value.currency) for m in values("es").money(text)
    ]
    assert result == [(span, Decimal(amount), currency) for span, amount, currency in expected]


@pytest.mark.parametrize(
    ("text", "span", "date"),
    [
        ("Madrid, 5 de marzo de 2021", "5 de marzo de 2021", "2021-03-05"),
        ("a uno de enero de dos mil veinte", "uno de enero de dos mil veinte", "2020-01-01"),
        ("el 1 de septiembre de 1.998", "1 de septiembre de 1.998", "1998-09-01"),
        ("el 05/03/2021", "05/03/2021", "2021-03-05"),
    ],
)
def test_dates(text: str, span: str, date: str) -> None:
    """Dates in digits, in words, and with a dot in the year."""
    assert [(text[m.start : m.end], iso(m.value)) for m in values("es").dates(text)] == [
        (span, date)
    ]


def test_percent() -> None:
    """Percentages with a sign and in words."""
    text = "un 5 %, el 3,25 por 100 y el cinco por ciento"
    assert [m.value.percent for m in values("es").percents(text)] == [
        Decimal(5),
        Decimal("3.25"),
        Decimal(5),
    ]


@pytest.mark.parametrize("piece", ["tomo 1 folio 2 libro ", "Ley de la ", "1, 2 y ", "a) b) "])
def test_hostile_text(piece: str) -> None:
    """Repeated beginnings of citations do not blow up."""
    text = piece * (5_000 // len(piece))
    # The first use loads data and compiles patterns, which is not measured here.
    references("es").find("")
    list(identifiers("es").find(""))

    def read() -> None:
        references("es").find(text)
        list(identifiers("es").find(text))

    assert least_seconds(read, 2) < 2


LEC = "esleg:ley/1/2000"
LJCA = "esleg:ley/29/1998"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # what a law that changes another names without a law is in the law it changes
        (
            "La Ley 39/2015, de 1 de octubre, queda modificada como sigue:\nUno. El artículo 21 tendrá esta redacción:",
            [("Ley 39/2015, de 1 de octubre", LPAC), ("artículo 21", f"{LPAC}#article_21")],
        ),
        # a coarser level after a finer one, and a link before the next article
        (
            "artículo 5, letra b), número 3, de la Ley 1/2000, de 7 de enero, y en el artículo 6",
            [
                (
                    "artículo 5, letra b), número 3, de la Ley 1/2000, de 7 de enero",
                    f"{LEC}#article_5/letter_b/paragraph_3",
                ),
                ("artículo 6", None),
            ],
        ),
        # "its article" is in the law named before
        (
            "El artículo 24 de la Constitución y su artículo 120 lo exigen",
            [
                ("artículo 24 de la Constitución", "esleg:ce#article_24"),
                ("artículo 120", "esleg:ce#article_120"),
            ],
        ),
        (
            "La Ley 29/1998, de 13 de julio, en su artículo 78, lo permite",
            [("Ley 29/1998, de 13 de julio, en su artículo 78", f"{LJCA}#article_78")],
        ),
        (
            "el apartado 2, del artículo 9, de la Ley 29/1998",
            [("apartado 2, del artículo 9, de la Ley 29/1998", f"{LJCA}#article_9/paragraph_2")],
        ),
        ("según el apartado 3, procede la inscripción", [("apartado 3", None)]),
        # the first act of a new company in the BORME, which is no Constitution
        ("Constitución. Comienzo de operaciones: 1.10.2025.", []),
        # "the said Act" with its number is the Act of that number
        (
            "el artículo 44 de la mencionada Ley 3/2009",
            [("artículo 44 de la mencionada Ley 3/2009", "esleg:ley/3/2009#article_44")],
        ),
        # the bracket that closes the sentence is no part of the citation
        (
            "(SSTC 14/1992, de 10 de febrero, y 233/2015, de 5 de noviembre)",
            [
                ("SSTC 14/1992, de 10 de febrero", "escase:tc/14/1992"),
                ("233/2015, de 5 de noviembre", "escase:tc/233/2015"),
            ],
        ),
        # judgments that share the words before them
        (
            "sentencias 123/2019, de 4 de marzo, y 45/2020, de 7 de febrero",
            [
                ("sentencias 123/2019, de 4 de marzo", None),
                ("45/2020, de 7 de febrero", None),
            ],
        ),
        (
            "SSTS de 5 de mayo de 2018 y 7 de junio de 2019",
            [("SSTS de 5 de mayo de 2018", None), ("7 de junio de 2019", None)],
        ),
    ],
)
def test_whose_provision(text: str, expected: list[tuple[str, str | None]]) -> None:
    assert found(text) == expected


def test_ordinal_of_either_gender() -> None:
    (one,) = references("es").find("la disposición adicional vigésimo quinta de la Ley 1/2000")
    assert one.value.pinpoint == (("other", "disposición adicional vigésima quinta"),)


def test_small_words_in_a_name_in_capitals() -> None:
    text = "HOSTAL VIA DE LA PLATA S.L. Nombramientos."
    assert [c.name for c in companies("es").find(text)] == ["HOSTAL VIA DE LA PLATA"]


def test_auditor_is_not_part_of_the_name() -> None:
    text = "del Auditor de Cuentas Alfa Auditores, S.L. de la Sociedad"
    assert [c.name for c in companies("es").find(text)] == ["Alfa Auditores"]


def test_door_is_not_an_amount() -> None:
    text = "Avenida Perón 38 pta 8, por 500 pta."
    assert [text[m.start : m.end] for m in values("es").money(text)] == ["500 pta."]
