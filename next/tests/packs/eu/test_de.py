# ruff: noqa: RUF001
"""German law as German texts cite it. Every case is a short sentence of our own."""

from __future__ import annotations

import pytest

from lexnext.packs.eu.entities import companies, identifiers
from lexnext.packs.eu.references import references
from tests.clock import least_seconds


def found(text: str) -> list[tuple[str, str | None]]:
    """List the references as (text, id)."""
    return [(text[m.start : m.end], m.value.id) for m in references("de").find(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "nach § 280 Abs. 1 Satz 1 BGB haftet",
            [("§ 280 Abs. 1 Satz 1 BGB", "deleg:bgb#section_280/paragraph_1/sentence_1")],
        ),
        (
            "gem. § 45 Abs 3 S. 2 SGB X",
            [("§ 45 Abs 3 S. 2 SGB X", "deleg:sgb-10#section_45/paragraph_3/sentence_2")],
        ),
        (
            "nach § 8 SGB 7 und § 2 SGB VII",
            [("§ 8 SGB 7", "deleg:sgb-7#section_8"), ("§ 2 SGB VII", "deleg:sgb-7#section_2")],
        ),
        (
            "§ 5 des Siebten Buches Sozialgesetzbuch",
            [("§ 5 des Siebten Buches Sozialgesetzbuch", "deleg:sgb-7#section_5")],
        ),
        (
            "Art. 229 § 5 Satz 2 EGBGB",
            [("Art. 229 § 5 Satz 2 EGBGB", "deleg:egbgb#article_229/section_5/sentence_2")],
        ),
        ("§ 34 des Baugesetzbuchs", [("§ 34 des Baugesetzbuchs", "deleg:baugb#section_34")]),
        ("das Bürgerliche Gesetzbuch gilt", [("Bürgerliche Gesetzbuch", "deleg:bgb")]),
        (
            "§ 5 Abs. 1 der 16. BImSchV",
            [("§ 5 Abs. 1 der 16. BImSchV", "deleg:16-bimschv#section_5/paragraph_1")],
        ),
        ("§§ 516 ff. BGB", [("§§ 516 ff. BGB", "deleg:bgb#section_516")]),
        ("§ 309 Nr. 7 a) BGB", [("§ 309 Nr. 7 a) BGB", "deleg:bgb#section_309/number_7a")]),
        (
            "§ 25 Nr. 1 Abs. 1 Buchst. b) VOB/A",
            [
                (
                    "§ 25 Nr. 1 Abs. 1 Buchst. b) VOB/A",
                    "deleg:vob-a#section_25/number_1/paragraph_1/letter_b",
                )
            ],
        ),
        (
            "§§ 525 Satz 1, 264 Nr. 2 ZPO",
            [
                ("§§ 525 Satz 1", "deleg:zpo#section_525/sentence_1"),
                ("264 Nr. 2 ZPO", "deleg:zpo#section_264/number_2"),
            ],
        ),
        (
            "§§ 280, 281 Abs. 1 BGB",
            [
                ("§§ 280", "deleg:bgb#section_280"),
                ("281 Abs. 1 BGB", "deleg:bgb#section_281/paragraph_1"),
            ],
        ),
        (
            "§ 66 Abs. 1, 2 ArbGG",
            [
                ("§ 66 Abs. 1", "deleg:arbgg#section_66/paragraph_1"),
                ("2 ArbGG", "deleg:arbgg#section_66/paragraph_2"),
            ],
        ),
        (
            "§ 123 Abs. 3 VwGO i. V. m. § 920 Abs. 2 ZPO",
            [
                ("§ 123 Abs. 3 VwGO", "deleg:vwgo#section_123/paragraph_3"),
                ("§ 920 Abs. 2 ZPO", "deleg:zpo#section_920/paragraph_2"),
            ],
        ),
        ("nach § 7.3 des Mietvertrags", [("§ 7.3", None)]),
        ("in der Handausgabe zum MüKo-BGB und bei der BGB-Gesellschaft", []),
        (
            "§ 3 BayBO, § 6 LBO BW",
            [("§ 3 BayBO", "deleg:baybo#section_3"), ("§ 6 LBO BW", "deleg:lbo-bw#section_6")],
        ),
        ("§ 1311 ABGB", [("§ 1311 ABGB", "atleg:abgb#section_1311")]),
        ("Art. 41 OR", [("Art. 41 OR", "chleg:or#article_41")]),
        (
            "Art. 6 DS-GVO, Art. 8 EMRK",
            [
                ("Art. 6 DS-GVO", "celex:32016R0679#article_6"),
                ("Art. 8 EMRK", "int:echr#article_8"),
            ],
        ),
        ("Art. 3 Dublin-III-VO", [("Art. 3 Dublin-III-VO", "celex:32013R0604#article_3")]),
    ],
)
def test_laws(text: str, expected: list[tuple[str, str | None]]) -> None:
    assert found(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "BGH, Urteil vom 12. Februar 2019 – VI ZR 141/18, Rn. 12",
            [
                (
                    "BGH, Urteil vom 12. Februar 2019 – VI ZR 141/18",
                    "decase:bgh/VI ZR 141/18#paragraph_12",
                )
            ],
        ),
        (
            "LG München I, Urt. v. 20.1.2022 - 3 O 17493/20",
            [
                (
                    "LG München I, Urt. v. 20.1.2022 - 3 O 17493/20",
                    "decase:lg-muenchen-i/3 O 17493/20",
                )
            ],
        ),
        (
            "Beschluss des OVG Schleswig vom 3. Mai 2021 – 4 MB 12/21 –",
            [
                (
                    "Beschluss des OVG Schleswig vom 3. Mai 2021 – 4 MB 12/21",
                    "decase:ovg-schleswig-holstein/4 MB 12/21",
                )
            ],
        ),
        (
            "BVerwG, Urteil vom 2. April 2019 – BVerwG 4 C 3.18 –",
            [("BVerwG, Urteil vom 2. April 2019 – BVerwG 4 C 3.18", "decase:bverwg/4 C 3.18")],
        ),
        (
            "BSG, Urteil vom 3. März 2022 - B 7/14 AS 9/21 R",
            [("BSG, Urteil vom 3. März 2022 - B 7/14 AS 9/21 R", "decase:bsg/B 7/14 AS 9/21 R")],
        ),
        (
            "BPatG, Beschluss vom 1. März 2018, 28 W (pat) 505/17",
            [
                (
                    "BPatG, Beschluss vom 1. März 2018, 28 W (pat) 505/17",
                    "decase:bpatg/28 W (pat) 505/17",
                )
            ],
        ),
        (
            "LG Frankfurt (Oder), Urteil vom 3. Mai 2020 – 5 O 12/19",
            [
                (
                    "LG Frankfurt (Oder), Urteil vom 3. Mai 2020 – 5 O 12/19",
                    "decase:lg-frankfurt-oder/5 O 12/19",
                )
            ],
        ),
        (
            "BFH-Urteil vom 20. November 2008 - III R 107/06, BFH/NV 2009, 545",
            [
                ("vom 20. November 2008 - III R 107/06", "decase:bfh/III R 107/06"),
                ("BFH/NV 2009, 545", "dejournal:BFH/NV/2009/545"),
            ],
        ),
        (
            "BAG v. 25.9.2019 - 3 AZR 333/17; vom 3. März 2020 - 9 AZR 44/19",
            [
                ("BAG v. 25.9.2019 - 3 AZR 333/17", "decase:bag/3 AZR 333/17"),
                ("vom 3. März 2020 - 9 AZR 44/19", "decase:bag/9 AZR 44/19"),
            ],
        ),
        (
            "EuGH, Urteil vom 16. Juli 2020, C-311/18",
            [("EuGH, Urteil vom 16. Juli 2020, C-311/18", "cjeu:C-311/18")],
        ),
        ("Beschluss vom 8. Oktober 1985 - 1 BvL 17, 19/83 -", []),
        (
            "ECLI:DE:BGH:2019:120219UVIZR141.18.0",
            [("ECLI:DE:BGH:2019:120219UVIZR141.18.0", "ecli:DE:BGH:2019:120219UVIZR141.18.0")],
        ),
        ("BGHZ 154, 230 (233)", [("BGHZ 154, 230 (233)", "dereport:BGHZ/154/230#page_233")]),
        (
            "SozR 4-2500 § 106 Nr 26 RdNr 16",
            [("SozR 4-2500 § 106 Nr 26", "dereport:SozR/4-2500/§ 106/26")],
        ),
        (
            "NJW 2015, 2046; ZIP 2012, 1234",
            [
                ("NJW 2015, 2046", "dejournal:NJW/2015/2046"),
                ("ZIP 2012, 1234", "dejournal:ZIP/2012/1234"),
            ],
        ),
        (
            "BT-Drs. 18/3578, S. 12; BGBl. I 2017 S. 3295",
            [
                ("BT-Drs. 18/3578, S. 12", "dedrs:BT/18/3578#page_12"),
                ("BGBl. I 2017 S. 3295", "deoj:bgbl/I/2017/3295"),
            ],
        ),
    ],
)
def test_cases_and_journals(text: str, expected: list[tuple[str, str | None]]) -> None:
    assert found(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("die Muster GmbH & Co. KG", [("Muster GmbH & Co. KG", "GmbH & Co. KG", None)]),
        (
            "Die Beispiel UG (haftungsbeschränkt) klagt",
            [("Beispiel UG (haftungsbeschränkt)", "UG (haftungsbeschränkt)", "63KS")],
        ),
        ("bei der Volksbank Bonn eG", [("Volksbank Bonn eG", "eG", "AZFE")]),
        ("Firma Nordlicht Aktiengesellschaft", [("Nordlicht Aktiengesellschaft", "AG", "6QQB")]),
        ("AG Köln, Urteil vom 3.4.2020", []),
        ("Beschluss vom 1.2.2016, I-32 SA 13/15", []),
        ("des Sachverständigen KG.", []),
    ],
)
def test_companies(text: str, expected: list[tuple[str, str, str | None]]) -> None:
    assert [
        (text[c.start : c.end], c.form, c.form_code) for c in companies("de").find(text)
    ] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Handelsregister des Amtsgerichts Charlottenburg unter HRB 123456 B",
            [("HRB 123456 B", "de.hrb", {"court": "Charlottenburg"})],
        ),
        ("USt-IdNr.: DE136695976", [("DE136695976", "de.vat", {})]),
        ("Steuernummer 27/123/45678", [("27/123/45678", "de.stnr", {})]),
        ("Vereinsregister Bonn, VR 1234", [("VR 1234", "de.vr", {"court": "Bonn"})]),
        ("PR 77 (AG München)", [("PR 77", "de.pr", {})]),
    ],
)
def test_identifiers(text: str, expected: list[tuple[str, str, dict[str, str]]]) -> None:
    items = [
        (text[m.start : m.end], m.value.scheme, dict(m.value.fields))
        for m in identifiers("de").find(text)
    ]
    assert items == expected


@pytest.mark.parametrize(
    "fragment", ["§ § ", "GmbH & Co. ", "vom 1. Januar 2020 – ", "BVerfGE 1, ", "AG München "]
)
def test_awkward_text_stays_fast(fragment: str) -> None:
    text = fragment * (15_000 // len(fragment))
    # The first use loads data and compiles patterns, which is not measured here.
    references("de").find("")
    list(companies("de").find(""))

    def read() -> None:
        references("de").find(text)
        list(companies("de").find(text))

    assert least_seconds(read, 2) < 2


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Austria
        ("OGH 12Os31/26i", [("OGH 12Os31/26i", "atcase:ogh/12 Os 31/26i")]),
        ("RIS-Justiz RS0043414", [("RIS-Justiz RS0043414", "atcase:rs/RS0043414")]),
        (
            "VwGH 26.6.2019, Ra 2019/20/0050",
            [("VwGH 26.6.2019, Ra 2019/20/0050", "atcase:vwgh/Ra 2019/20/0050")],
        ),
        (
            "VfGH 12.3.2020, E 1234/2019",
            [("VfGH 12.3.2020, E 1234/2019", "atcase:vfgh/E 1234/2019")],
        ),
        (
            "BVwG 3.4.2020, W123 2212345-1/5E",
            [("BVwG 3.4.2020, W123 2212345-1/5E", "atcase:bvwg/W123 2212345-1")],
        ),
        (
            "§57 Abs4 Z2 ASVG, Österreich",
            [("§57 Abs4 Z2 ASVG", "atleg:asvg#section_57/paragraph_4/number_2")],
        ),
        (
            "Paragraph 28, Absatz 2, VwGVG",
            [("Paragraph 28, Absatz 2, VwGVG", "atleg:vwgvg#section_28/paragraph_2")],
        ),
        # The smaller part first, and parts written together
        (
            "Nr. 1 des § 77 Abs. 3 Satz 1 AufenthG",
            [
                (
                    "Nr. 1 des § 77 Abs. 3 Satz 1 AufenthG",
                    "deleg:aufenthg#section_77/paragraph_3/sentence_1/number_1",
                )
            ],
        ),
        # A short name that the text gives a directive, and one that only names a person
        (
            "Richtlinie 2006/112/EG (im Folgenden: Mehrwertsteuerrichtlinie). "
            "Art. 9 der Mehrwertsteuerrichtlinie",
            [
                ("Richtlinie 2006/112/EG", "celex:32006L0112"),
                ("Art. 9 der Mehrwertsteuerrichtlinie", "celex:32006L0112#article_9"),
            ],
        ),
        (
            "nach der Richtlinie 2006/112/EG (im Folgenden: Gläubiger) hat der Gläubiger",
            [("Richtlinie 2006/112/EG", "celex:32006L0112")],
        ),
        (
            "Der VfGH hat im Erkenntnis vom 16. Dezember 2025, E1209-1210/2025",
            [
                (
                    "Erkenntnis vom 16. Dezember 2025, E1209-1210/2025",
                    "atcase:vfgh/E 1209-1210/2025",
                )
            ],
        ),
        # Headings and tables of contents
        ("Schluss.\n§ 5. Der Käufer zahlt den Preis.", []),
        ("§ 5 Haftung ........ 12\n", []),
    ],
)
def test_austria_order_and_headings(text: str, expected: list[tuple[str, str | None]]) -> None:
    assert found(text) == expected


def test_the_text_shows_whose_law_a_shared_name_is() -> None:
    austrian = "Der OGH (Wien) hält fest: § 1 UWG. RIS-Justiz RS0043414, BGBl. I Nr. 33/2013"
    assert found(austrian)[0] == ("§ 1 UWG", "atleg:uwg#section_1")
    assert found("Der BGH hält fest: § 1 UWG.") == [("§ 1 UWG", "deleg:uwg#section_1")]


def test_company_words_that_are_no_name() -> None:
    names = [(m.name, m.form) for m in companies("de").find("Die II. BV gilt.")]
    assert names == []
    text = "Die XY Versicherungs - AG klagt."
    assert [text[m.start : m.end] for m in companies("de").find(text)] == ["XY Versicherungs - AG"]


def test_a_court_name_that_two_countries_share() -> None:
    austrian = "Der VwGH in Wien: Das Bundesverwaltungsgericht hat geirrt."
    assert [c.id for c in references("de").courts(austrian)] == ["vwgh", "bvwg"]
    assert [c.id for c in references("de").courts("Das Bundesverwaltungsgericht hat geirrt.")] == [
        "bverwg"
    ]
