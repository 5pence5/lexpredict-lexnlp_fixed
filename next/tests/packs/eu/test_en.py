# ruff: noqa: E501, RUF001
"""EU law as English texts cite it. Every case is a short sentence of our own."""

from __future__ import annotations

import pytest

from lexnext.packs.eu.entities import identifiers
from lexnext.packs.eu.references import references

GDPR = "celex:32016R0679"


def found(text: str) -> list[tuple[str, str | None]]:
    """List the references as (text, id)."""
    return [(text[m.start : m.end], m.value.id) for m in references("en").find(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "under Article 6(1)(f) GDPR.",
            [("Article 6(1)(f) GDPR", f"{GDPR}#article_6/paragraph_1/point_f")],
        ),
        (
            "Art. 28(3)(a)-(h) of Regulation (EU) 2016/679",
            [
                ("Art. 28(3)(a)", f"{GDPR}#article_28/paragraph_3/point_a"),
                ("(h) of Regulation (EU) 2016/679", f"{GDPR}#article_28/paragraph_3/point_h"),
            ],
        ),
        (
            "Articles 101 and 102 TFEU",
            [
                ("Articles 101", "celex:12016E#article_101"),
                ("102 TFEU", "celex:12016E#article_102"),
            ],
        ),
        (
            "the second subparagraph of Article 6(1) of the GDPR",
            [
                (
                    "second subparagraph of Article 6(1) of the GDPR",
                    f"{GDPR}#article_6/paragraph_1/subparagraph_2",
                )
            ],
        ),
        ("see recital 47 of the GDPR", [("recital 47 of the GDPR", f"{GDPR}#recital_47")]),
        (
            "points (a) and (b) of Article 5(1) GDPR",
            [
                ("points (a)", f"{GDPR}#article_5/paragraph_1/point_a"),
                ("(b) of Article 5(1) GDPR", f"{GDPR}#article_5/paragraph_1/point_b"),
            ],
        ),
        (
            "Annex III, point 1(a), of the AI Act",
            [
                (
                    "Annex III, point 1(a), of the AI Act",
                    "celex:32024R1689#annex_III/point_1/point_a",
                )
            ],
        ),
        (
            "Council Regulation (EC) No 1/2003",
            [("Council Regulation (EC) No 1/2003", "celex:32003R0001")],
        ),
        ("Regulation 2016/679 applies", [("Regulation 2016/679", GDPR)]),
        (
            "Directives 95/46/EC and 2002/58/EC",
            [("Directives 95/46/EC", "celex:31995L0046"), ("2002/58/EC", "celex:32002L0058")],
        ),
        (
            "Commission Implementing Decision (EU) 2021/914",
            [("Commission Implementing Decision (EU) 2021/914", "celex:32021D0914")],
        ),
        (
            "Framework Decision 2002/584/JHA",
            [("Framework Decision 2002/584/JHA", "celex:32002F0584")],
        ),
        ("Common Position 2001/931/CFSP", [("Common Position 2001/931/CFSP", "celex:32001E0931")]),
        ("ex Article 81 EC", [("Article 81 EC", "celex:12002E#article_81")]),
        ("Article 47 of the Charter", [("Article 47 of the Charter", "celex:12016P#article_47")]),
        (
            "Protocol (No 7) on the privileges and immunities of the Union",
            [("Protocol (No 7) on the privileges", "celex:12016E/PRO/07")],
        ),
        (
            "Article 263, fourth paragraph, TFEU",
            [("Article 263, fourth paragraph, TFEU", "celex:12016E#article_263/paragraph_4")],
        ),
        (
            "the first and second subparagraphs of Article 10(2) of Directive 2008/48/EC",
            [
                ("first", "celex:32008L0048#article_10/paragraph_2/subparagraph_1"),
                (
                    "second subparagraphs of Article 10(2) of Directive 2008/48/EC",
                    "celex:32008L0048#article_10/paragraph_2/subparagraph_2",
                ),
            ],
        ),
        (
            "Art. 6 para. 1 sentence 1 lit. f GDPR",
            [
                (
                    "Art. 6 para. 1 sentence 1 lit. f GDPR",
                    f"{GDPR}#article_6/paragraph_1/sentence_1/point_f",
                )
            ],
        ),
        (
            "Article 4(1)(a)(ii) and (iii) of Directive 2014/17/EU",
            [
                ("Article 4(1)(a)(ii)", "celex:32014L0017#article_4/paragraph_1/point_a/point_ii"),
                (
                    "(iii) of Directive 2014/17/EU",
                    "celex:32014L0017#article_4/paragraph_1/point_a/point_iii",
                ),
            ],
        ),
        (
            "Article 5(1) and point (a) of Article 6(1) GDPR",
            [
                ("Article 5(1)", f"{GDPR}#article_5/paragraph_1"),
                ("point (a) of Article 6(1) GDPR", f"{GDPR}#article_6/paragraph_1/point_a"),
            ],
        ),
        (
            "Clause 8.5 of the EU SCCs",
            [("Clause 8.5 of the EU SCCs", "celex:32021D0914#section_8.5")],
        ),
        (
            "Article 8 § 2 of the ECHR",
            [("Article 8 § 2 of the ECHR", "int:echr#article_8/paragraph_2")],
        ),
        (
            "Article 1 of Protocol No. 1 to the Convention",
            [("Article 1 of Protocol No. 1 to the Convention", "int:echr/protocol-1#article_1")],
        ),
    ],
)
def test_acts(text: str, expected: list[tuple[str, str]]) -> None:
    assert found(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Case 26/62 Van Gend en Loos", [("Case 26/62", "cjeu:C-26/62")]),
        (
            "Case 26/62 Van Gend en Loos [1963] ECR 1",
            [("Case 26/62 Van Gend en Loos [1963] ECR 1", "cjeu:C-26/62")],
        ),
        (
            "Joined Cases C-293/12 and C-594/12 Digital Rights Ireland",
            [("Joined Cases C-293/12", "cjeu:C-293/12"), ("C-594/12", "cjeu:C-594/12")],
        ),
        (
            "Cases C-131/12 and C-311/18",
            [("Cases C-131/12", "cjeu:C-131/12"), ("C-311/18", "cjeu:C-311/18")],
        ),
        ("Case C-131/12 P", [("Case C-131/12 P", "cjeu:C-131/12")]),
        ("Schrems II (C-311/18), paragraph 134", [("C-311/18", "cjeu:C-311/18#paragraph_134")]),
        (
            "judgment of 13 May 2014, Google Spain and Google, C-131/12, EU:C:2014:317, paragraph 81",
            [
                (
                    "judgment of 13 May 2014, Google Spain and Google, C-131/12, EU:C:2014:317",
                    "cjeu:C-131/12#paragraph_81",
                )
            ],
        ),
        ("CBEM (311/84, EU:C:1985:394)", [("311/84, EU:C:1985:394", "cjeu:C-311/84")]),
        ("Opinion 2/13 and Opinion 05/2014", [("Opinion 2/13", "cjeu:opinion-2/13")]),
        ("App no 30141/04", [("App no 30141/04", "echr:30141/04")]),
        (
            "nos. 58170/13, 62322/14",
            [("nos. 58170/13", "echr:58170/13"), ("62322/14", "echr:62322/14")],
        ),
        (
            "Schalk and Kopf v. Austria, no. 30141/04, § 63",
            [("Schalk and Kopf v. Austria, no. 30141/04", "echr:30141/04#paragraph_63")],
        ),
        ("ECLI:NL:HR:2019:2006", [("ECLI:NL:HR:2019:2006", "ecli:NL:HR:2019:2006")]),
        ("OJ 2016 L 119, p. 1", [("OJ 2016 L 119, p. 1", "oj:L/2016/119#page_1")]),
        ("OJ L 119, 4.5.2016, p. 1", [("OJ L 119, 4.5.2016, p. 1", "oj:L/2016/119#page_1")]),
        ("OJ L, 2024/1689, 12.7.2024", [("OJ L, 2024/1689, 12.7.2024", "oj:L/2024/1689")]),
        ("COM(2020) 66 final", [("COM(2020) 66 final", "eudoc:com/2020/66")]),
    ],
)
def test_cases_and_documents(text: str, expected: list[tuple[str, str]]) -> None:
    assert found(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Regulation (EC) No 261/2004 and Article 7 of that regulation",
            "celex:32004R0261#article_7",
        ),
        ("Directive 93/13/EEC and Article 3 of the same directive", "celex:31993L0013#article_3"),
        ("Decision 1999/468/EC, having regard to Article 8 thereof", "celex:31999D0468#article_8"),
        (
            "Regulation (EEC) No 2913/92 (‘the Customs Code’). Article 5 of the Customs Code",
            "celex:31992R2913#article_5",
        ),
        (
            "Regulation (EEC) No 2913/92, as amended by Regulation (EC) No 648/2005 (‘the Customs Code’). Article 5 of the Customs Code",
            "celex:31992R2913#article_5",
        ),
        (
            "Decision 2010/87/EU on clauses under Directive 95/46/EC (‘the SCC Decision’). Article 4 of the SCC Decision",
            "celex:32010D0087#article_4",
        ),
        (
            "“Main Decision” means Decision (EU) 2021/914. Article 1 of the Main Decision",
            "celex:32021D0914#article_1",
        ),
    ],
)
def test_short_forms(text: str, expected: str) -> None:
    assert found(text)[-1][1] == expected


@pytest.mark.parametrize(
    "text",
    [
        "Article 5 of this Agreement",
        "Article 28 of the GDPR and Article 5 of the Agreement",
        "Article 28 of the GDPR. Section 5 shall survive",
        "Section 5 and Article 28 GDPR",
        "pursuant to the GDPR, Article 5 shall apply",
        "Section 172 of the Companies Act 2006",
        "Article 6 UK GDPR",
        "Article 5 of the UK GDPR",
        "Section 5 of the GDPR Addendum",
        "Annex II of the EU list",
        "Article 12 of the Civil Code",
    ],
)
def test_provisions_of_other_texts_stay_open(text: str) -> None:
    parts = [
        i for t, i in found(text) if t.startswith(("Section", "Annex", "Article")) and "28" not in t
    ]
    assert parts
    assert not any(parts)


@pytest.mark.parametrize(
    "text",
    [
        "the data act as evidence",
        "Cybersecurity Act 2018",
        "Data Protection Act 2018",
        "15 U.S.C. § 78j(b) and 45 C.F.R. § 164.502",
        "Decision No 1/95 of the Association Council",
        "Regulation 5 of the Working Time Regulations 1998 (SI 1998/1833)",
        "Decision 12/34 of the board",
        "GDPR, this Data Processing Agreement (“DPA”). The DPA"[6:],
    ],
)
def test_not_eu_law(text: str) -> None:
    assert not [i for _, i in found(text) if i]


def test_abbreviation_of_the_contract_is_not_a_law() -> None:
    text = "As the GDPR requires, this Data Processing Agreement (“DPA”) applies. The DPA prevails."
    assert found(text) == [("GDPR", GDPR)]


def test_joined_cases_keep_every_number() -> None:
    text = "Joined Cases C-293/12 and C-594/12, EU:C:2014:238"
    first, second = references("en").find(text)
    assert dict(first.value.fields)["joined"] == "C-594/12"
    assert dict(second.value.fields)["joined"] == "C-293/12"
    assert {dict(m.value.fields)["ecli"] for m in (first, second)} == {"ECLI:EU:C:2014:238"}
    assert text[second.start : second.end] == "C-594/12, EU:C:2014:238"


def test_courts() -> None:
    text = "The CJEU answered the Riigikohus (Supreme Court, Estonia). The Riigikohus and the General Court agreed."
    assert [(text[c.start : c.end], c.id) for c in references("en").courts(text)] == [
        ("CJEU", "cjeu"),
        ("Riigikohus (Supreme Court, Estonia)", "riigikohus"),
        ("Riigikohus", "riigikohus"),
        ("General Court", "eugc"),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # what a law that changes another names without a law is in the law it changes
        (
            "Regulation (EU) No 575/2013 is amended as follows:\n(1) in Article 4, the words are deleted;",
            [
                ("Regulation (EU) No 575/2013", "celex:32013R0575"),
                ("Article 4", "celex:32013R0575#article_4"),
            ],
        ),
        # "the Treaty" is the one that the text named first
        (
            "Article 101 of the Treaty on the Functioning of the European Union applies. Article 102 of the Treaty differs.",
            [
                (
                    "Article 101 of the Treaty on the Functioning of the European Union",
                    "celex:12016E#article_101",
                ),
                ("Article 102 of the Treaty", "celex:12016E#article_102"),
            ],
        ),
        ("Article 102 of the Treaty", [("Article 102", None)]),
        # an inner level alone is reported, with no law
        ("paragraph 1 shall not apply", [("paragraph 1", None)]),
        # Irish instruments are made of regulations
        ("S.I. No. 336/2011", [("S.I. No. 336/2011", "ieleg:si/2011/336")]),
        (
            "Regulation 2(1) of S.I. No. 336 of 2011",
            [
                (
                    "Regulation 2(1) of S.I. No. 336 of 2011",
                    "ieleg:si/2011/336#rule_2/paragraph_1",
                )
            ],
        ),
        ("These Regulations amend SI 821 of 2007", [("SI 821 of 2007", "ieleg:si/2007/821")]),
        ("the court in Case C\u2011203/15 held", [("Case C\u2011203/15", "cjeu:C-203/15")]),
        (
            "Case C-49/92 P Commission v Anic [1999] ECR I\u20114125, paragraph 145",
            [
                (
                    "Case C-49/92 P Commission v Anic [1999] ECR I\u20114125",
                    "cjeu:C-49/92#paragraph_145",
                )
            ],
        ),
        ("Case AT.40099 Google Android", [("Case AT.40099", "ec-case:AT.40099")]),
        # a law of another country that has the name of an EU one
        ("Article 6(1)(f) of the UK GDPR", [("Article 6(1)(f) of the UK GDPR", None)]),
        ("Article 5 of [the GDPR]", [("Article 5 of [the GDPR", "celex:32016R0679#article_5")]),
    ],
)
def test_whose_provision(text: str, expected: list[tuple[str, str | None]]) -> None:
    assert found(text) == expected


def test_maltese_company_number() -> None:
    text = "between Alfa Ltd (C 12345), Malta, and"
    (item,) = identifiers().find(text)
    assert (text[item.start : item.end], item.value.scheme) == ("C 12345", "mt.crn")
