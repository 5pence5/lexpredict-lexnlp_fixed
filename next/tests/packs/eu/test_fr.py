# ruff: noqa: E501, RUF001
"""French law as French texts cite it. Every case is a short sentence of our own."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext.packs.eu.entities import companies, identifiers
from lexnext.packs.eu.references import references
from lexnext.packs.eu.values import iso, values


def found(text: str) -> list[tuple[str, str | None]]:
    """List the references as (text, id)."""
    return [(text[m.start : m.end], m.value.id) for m in references("fr").find(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # codes and articles
        (
            "l'article L. 1221-1 du code du travail",
            [("article L. 1221-1 du code du travail", "frleg:code/travail#article_L1221-1")],
        ),
        (
            "art. R. 40-38-1 C. proc. pén.",
            [("art. R. 40-38-1 C. proc. pén.", "frleg:code/procedure-penale#article_R40-38-1")],
        ),
        (
            "article D. 123-4-1 du CCH",
            [
                (
                    "article D. 123-4-1 du CCH",
                    "frleg:code/construction-et-de-l-habitation#article_D123-4-1",
                )
            ],
        ),
        (
            "l'article 1147 ancien du code civil",
            [("article 1147 ancien du code civil", "frleg:code/civil#article_1147")],
        ),
        (
            "l'article 1382, devenu 1240, du code civil",
            [("article 1382, devenu 1240, du code civil", "frleg:code/civil#article_1382")],
        ),
        (
            "article 9 du code de procedure civile",
            [("article 9 du code de procedure civile", "frleg:code/procedure-civile#article_9")],
        ),
        (
            "article L. 16 B du LPF",
            [("article L. 16 B du LPF", "frleg:code/livre-des-procedures-fiscales#article_L16B")],
        ),
        (
            "article 38 de l'annexe III au CGI",
            [
                (
                    "article 38 de l'annexe III au CGI",
                    "frleg:code/general-des-impots#annex_III/article_38",
                )
            ],
        ),
        (
            "article 121-3 de l'ancien code pénal",
            [("article 121-3 de l'ancien code pénal", "frleg:code/penal-ancien#article_121-3")],
        ),
        # parts of articles
        (
            "le premier alinéa de l'article 1240 du code civil",
            [
                (
                    "premier alinéa de l'article 1240 du code civil",
                    "frleg:code/civil#article_1240/subparagraph_1",
                )
            ],
        ),
        (
            "article 121-3, alinéa 4, du code pénal",
            [
                (
                    "article 121-3, alinéa 4, du code pénal",
                    "frleg:code/penal#article_121-3/subparagraph_4",
                )
            ],
        ),
        (
            "article 372, al. 1er, du code civil",
            [
                (
                    "article 372, al. 1er, du code civil",
                    "frleg:code/civil#article_372/subparagraph_1",
                )
            ],
        ),
        (
            "le 1° du I de l'article 39 du code général des impôts",
            [
                (
                    "1° du I de l'article 39 du code général des impôts",
                    "frleg:code/general-des-impots#article_39/paragraph_I/number_1",
                )
            ],
        ),
        (
            "aux 3° et 5° de l'article L. 611-1 du CESEDA",
            [
                (
                    "3°",
                    "frleg:code/entree-et-du-sejour-des-etrangers-et-du-droit-d-asile#article_L611-1/number_3",
                ),
                (
                    "5° de l'article L. 611-1 du CESEDA",
                    "frleg:code/entree-et-du-sejour-des-etrangers-et-du-droit-d-asile#article_L611-1/number_5",
                ),
            ],
        ),
        (
            "article 6, paragraphe 1, sous f), du RGPD",
            [
                (
                    "article 6, paragraphe 1, sous f), du RGPD",
                    "celex:32016R0679#article_6/paragraph_1/point_f",
                )
            ],
        ),
        (
            "article 6, 1. f) du RGPD",
            [("article 6, 1. f) du RGPD", "celex:32016R0679#article_6/paragraph_1/point_f")],
        ),
        # lists and pointers
        (
            "les articles L. 1235-3 et R. 1234-9 du code du travail",
            [
                ("articles L. 1235-3", "frleg:code/travail#article_L1235-3"),
                ("R. 1234-9 du code du travail", "frleg:code/travail#article_R1234-9"),
            ],
        ),
        (
            "articles 121-3 du code pénal, préliminaire et 591 du code de procédure pénale",
            [
                ("articles 121-3 du code pénal", "frleg:code/penal#article_121-3"),
                ("préliminaire", "frleg:code/procedure-penale#article_préliminaire"),
                ("591 du code de procédure pénale", "frleg:code/procedure-penale#article_591"),
            ],
        ),
        (
            "l'article 4 du code civil et l'article 5 du même code",
            [
                ("article 4 du code civil", "frleg:code/civil#article_4"),
                ("article 5 du même code", "frleg:code/civil#article_5"),
            ],
        ),
        (
            "la loi n° 78-17 du 6 janvier 1978 ; l'article 5 de ladite loi",
            [
                ("loi n° 78-17 du 6 janvier 1978", "frleg:loi/78-17"),
                ("article 5 de ladite loi", "frleg:loi/78-17#article_5"),
            ],
        ),
        (
            "Vu la Constitution, notamment ses articles 34 et 37",
            [
                ("Constitution", "frleg:constitution"),
                ("articles 34", "frleg:constitution#article_34"),
                ("37", "frleg:constitution#article_37"),
            ],
        ),
        ("une plainte avec Constitution de partie civile", []),
        (
            "l'article premier de la loi n° 78-17",
            [("article premier de la loi n° 78-17", "frleg:loi/78-17#article_1")],
        ),
        (
            "l'article 1er de la loi n° 78-17",
            [("article 1er de la loi n° 78-17", "frleg:loi/78-17#article_1")],
        ),
        # Acts by number, date and name
        ("la loi informatique et libertés", [("loi informatique et libertés", "frleg:loi/78-17")]),
        (
            "décret n° 2012-1246 du 7 novembre 2012",
            [("décret n° 2012-1246 du 7 novembre 2012", "frleg:decret/2012-1246")],
        ),
        (
            "la loi du 20 août 2008 n° 2008-789",
            [("loi du 20 août 2008 n° 2008-789", "frleg:loi/2008-789")],
        ),
        (
            "décrets n° 2026-973 et n° 2026-974 du 20 octobre 2026",
            [
                ("décrets n° 2026-973", "frleg:decret/2026-973"),
                ("2026-974 du 20 octobre 2026", "frleg:decret/2026-974"),
            ],
        ),
        (
            "la Déclaration des droits de l'homme et du citoyen",
            [("Déclaration des droits de l'homme et du citoyen", "frleg:ddhc")],
        ),
        # cases
        (
            "Cass. soc., 10 juillet 2002, n° 00-45.135",
            [("Cass. soc., 10 juillet 2002, n° 00-45.135", "frcase:cass/00-45.135")],
        ),
        (
            "Civ. 1re, 3 mars 2022, pourvoi n° U 20-16.435",
            [("Civ. 1re, 3 mars 2022, pourvoi n° U 20-16.435", "frcase:cass/20-16.435")],
        ),
        (
            "Ass. plén., 6 octobre 2006, n° 05-13.255",
            [("Ass. plén., 6 octobre 2006, n° 05-13.255", "frcase:cass/05-13.255")],
        ),
        (
            "CE, sect., 3 déc. 2003, n° 256879",
            [("CE, sect., 3 déc. 2003, n° 256879", "frcase:ce/256879")],
        ),
        (
            "CAA Douai, 12 février 2025, n° 24DA02367",
            [("CAA Douai, 12 février 2025, n° 24DA02367", "frcase:caa-douai/24DA02367")],
        ),
        (
            "CA Paris, 14 mai 2024, n° 22/05432",
            [("CA Paris, 14 mai 2024, n° 22/05432", "frcase:ca-paris/22/05432")],
        ),
        (
            "TJ Paris, 5 janv. 2024, RG n° 23/01234",
            [("TJ Paris, 5 janv. 2024, RG n° 23/01234", "frcase:tj-paris/23/01234")],
        ),
        (
            "décision n° 2010-1 QPC du 28 mai 2010",
            [("décision n° 2010-1 QPC du 28 mai 2010", "frcase:cc/2010-1 QPC")],
        ),
        (
            "ECLI:FR:CCASS:2022:C100213",
            [("ECLI:FR:CCASS:2022:C100213", "ecli:FR:CCASS:2022:C100213")],
        ),
        # other papers
        (
            "délibération n° SAN-2019-001 du 21 janvier 2019",
            [("délibération n° SAN-2019-001 du 21 janvier 2019", "frcnil:SAN-2019-001")],
        ),
        ("JORF n° 0112 du 14 mai 2024", [("JORF n° 0112 du 14 mai 2024", "jorf:2024-05-14")]),
    ],
)
def test_references(text: str, expected: list[tuple[str, str | None]]) -> None:
    """Each reference has its exact span and its id."""
    assert found(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # judgments that name the court before the number, or after a president
        (
            "le jugement du tribunal administratif d'Amiens n° 2101234 du 4 mars 2023",
            [
                (
                    "jugement du tribunal administratif d'Amiens n° 2101234 du 4 mars 2023",
                    "frcase:ta-amiens/2101234",
                )
            ],
        ),
        (
            "jugement n° 2329007/4-1 du 26 juin 2025 du tribunal administratif de Paris",
            [
                (
                    "jugement n° 2329007/4-1 du 26 juin 2025 du tribunal administratif de Paris",
                    "frcase:ta-paris/2329007/4-1",
                )
            ],
        ),
        (
            "l'ordonnance n° RG 25/00123 rendue le 9 octobre 2025 par le premier président de la cour d'appel de Paris",
            [
                (
                    "ordonnance n° RG 25/00123 rendue le 9 octobre 2025 par le premier président de la cour d'appel de Paris",
                    "frcase:ca-paris/25/00123",
                )
            ],
        ),
        ("la cour, sous le n° 24DA02367,", [("n° 24DA02367", "frcase:caa-douai/24DA02367")]),
        ("L'article 2 du jugement est annulé", []),
        ("l'ordonnance du 12 mars 2021 du juge des référés", []),
        # EU law
        (
            "la sixième directive 77/388/CEE du Conseil",
            [("sixième directive 77/388/CEE", "celex:31977L0388")],
        ),
        (
            "article 28 nonies de la sixième directive",
            [("article 28 nonies de la sixième directive", "celex:31977L0388#article_28h")],
        ),
        (
            "le règlement européen n° 536/2014",
            [("règlement européen n° 536/2014", "celex:32014R0536")],
        ),
        # pointers
        (
            "la loi n° 78-17 du 6 janvier 1978 et l'article 8 de celle-ci",
            [
                ("loi n° 78-17 du 6 janvier 1978", "frleg:loi/78-17"),
                ("article 8 de celle-ci", "frleg:loi/78-17#article_8"),
            ],
        ),
        (
            "l'article 56 du CGI ; aux c et d du 2° du I dudit article 56",
            [
                ("article 56 du CGI", "frleg:code/general-des-impots#article_56"),
                ("c", "frleg:code/general-des-impots#article_56/paragraph_I/number_2/letter_c"),
                (
                    "d du 2° du I dudit article 56",
                    "frleg:code/general-des-impots#article_56/paragraph_I/number_2/letter_d",
                ),
            ],
        ),
        (
            "au 2 du C du II de l'article 1er de la loi n° 2021-689 du 31 mai 2021",
            [
                (
                    "2 du C du II de l'article 1er de la loi n° 2021-689 du 31 mai 2021",
                    "frleg:loi/2021-689#article_1/paragraph_II/letter_C/number_2",
                )
            ],
        ),
        (
            "au 1 de l'article 39 du CGI",
            [("1 de l'article 39 du CGI", "frleg:code/general-des-impots#article_39/number_1")],
        ),
        # acts
        (
            "la loi Avenir, du 5 septembre 2018",
            [("loi Avenir, du 5 septembre 2018", "frleg:loi/2018-771")],
        ),
        (
            "l'ordonnance du 7 novembre 1958 susvisée",
            [("ordonnance du 7 novembre 1958", "frleg:ordonnance/58-1067")],
        ),
        (
            "issue de l'ordonnance du 10 février 2016 :",
            [("ordonnance du 10 février 2016", "frleg:ordonnance/2016-131")],
        ),
        (
            "la loi n 85-695 du 11 juillet 1985",
            [("loi n 85-695 du 11 juillet 1985", "frleg:loi/85-695")],
        ),
        (
            "la loi des 16 et 24 août 1790",
            [("loi des 16 et 24 août 1790", "frleg:loi/1790-08-16")],
        ),
        (
            "article L. 761-1 du code justice administrative",
            [
                (
                    "article L. 761-1 du code justice administrative",
                    "frleg:code/justice-administrative#article_L761-1",
                )
            ],
        ),
        (
            "l'article 1er du premier protocole additionnel à la Convention européenne des droits de l'homme",
            [
                (
                    "article 1er du premier protocole additionnel à la Convention européenne des droits de l'homme",
                    "int:echr/protocol-1#article_1",
                )
            ],
        ),
    ],
)
def test_references_of_decisions(text: str, expected: list[tuple[str, str | None]]) -> None:
    """Shapes that courts use when they cite judgments, EU acts, and laws by a date or a pronoun."""
    assert found(text) == expected


def test_a_date_that_several_laws_share_stays_open() -> None:
    """Two Acts bear the date of 11 July 1985. A full citation in the text settles which is meant."""
    [mention] = references("fr").find("l'article 40 de la loi du 11 juillet 1985")
    assert mention.value.id is None
    assert "frleg:loi/85-695" in mention.value.candidates
    text = "la loi n° 85-695 du 11 juillet 1985 et l'article 40 de la loi du 11 juillet 1985"
    assert found(text)[-1][1] == "frleg:loi/85-695#article_40"


def test_a_date_that_courts_use_for_one_law() -> None:
    """Of the Acts of 10 July 1991, courts mean the one on legal aid. The others are told too."""
    [mention] = references("fr").find("l'article 37 de la loi du 10 juillet 1991")
    assert mention.value.id == "frleg:loi/91-647#article_37"
    assert dict(mention.value.fields).get("also")


def test_headings_are_no_references() -> None:
    """A numbered clause of the contract itself cites nothing."""
    assert found("Article 2\u00a0: Mesures relatives aux salaires\n\nArticle 3 – Durée\n") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("le tribunal judiciaire d'Évry", "tj-evry"),
        ("la cour administrative d'appel de Bordeaux", "caa-bordeaux"),
        ("le conseil de prud'hommes de Dijon", "cph-dijon"),
        ("le tribunal de commerce de Pontoise", "tcom-pontoise"),
        ("le Conseil d'État", "ce"),
    ],
)
def test_courts(text: str, expected: str) -> None:
    """Courts have one key each."""
    assert [c.id for c in references("fr").courts(text)] == [expected]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("la SARL Maison Dupont, dont le siège", [("SARL Maison Dupont", "Maison Dupont", "SARL")]),
        (
            "Alfa Group, société par actions simplifiée au capital",
            [("Alfa Group, société par actions simplifiée", "Alfa Group", "SAS")],
        ),
        (
            "la société Alfa transports, société anonyme,",
            [("Alfa transports, société anonyme", "Alfa transports", "SA")],
        ),
        ("la société Alfa le 27 novembre 1992", [("Alfa", "Alfa", "")]),
        ("Directrice des Ressources Humaines de Alfa SAS", [("Alfa SAS", "Alfa", "SAS")]),
        ("ACCORD D'ENTREPRISE\nRELATIF AU TEMPS DE TRAVAIL", []),
        # with no form
        (
            "les sociétés Alfa, Beta conseil et Gamma ont formé un pourvoi",
            [("Alfa", "Alfa", ""), ("Beta conseil", "Beta conseil", ""), ("Gamma", "Gamma", "")],
        ),
        (
            "la société Alfa assurances iard mutuelle, dont le siège",
            [("Alfa assurances iard mutuelle", "Alfa assurances iard mutuelle", "")],
        ),
        ("la société mère a cédé ses titres à la société requérante", []),
        ("la société civile immobilière et les sociétés d'assurance", []),
        ("la société d'économie mixte de la ville", []),
        ("VIE DE L'ENTREPRISE\tPAGEREF _Toc235102994 4", []),
        ("la société générale de faux plafonds", []),
        ("La société Alfane a cédé. Le contrat lie Alfane.", [("Alfane", "Alfane", "")] * 2),
        ("Nom de l'entreprise : ALFA", [("ALFA", "ALFA", "")]),
        ("ALFA BETA (SIRET 552 100 554 00013)", [("ALFA BETA", "ALFA BETA", "")]),
        ("à la Société générale", [("Société générale", "Société générale", "")]),
        ("à la Société générale\n", [("Société générale", "Société générale", "")]),
        # firms, quotes and lines
        (
            "ayant la SCP Durand et Petit pour avocat",
            [("SCP Durand et Petit", "Durand et Petit", "SCP")],
        ),
        (
            "la SCP Alfa, Beta et Gamma, avocat",
            [("SCP Alfa, Beta et Gamma", "Alfa, Beta et Gamma", "SCP")],
        ),
        ("sous le n° 459\nLa SAS ALFA a demandé", [("SAS ALFA", "ALFA", "SAS")]),
        (
            "la société coopérative agricole « ALF » demande",
            [("société coopérative agricole « ALF »", "ALF", "société coopérative agricole")],
        ),
        (
            "ALFA DISTRIBUTION\nSociété par actions simplifiée au capital",
            [
                (
                    "ALFA DISTRIBUTION\nSociété par actions simplifiée",
                    "ALFA DISTRIBUTION",
                    "SAS",
                )
            ],
        ),
        (
            "SUR LE MOYEN UNIQUE, PRIS EN SA PREMIERE BRANCHE : ATTENDU QU'IL RESULTE DE L'ARRET CONFIRMATIF ATTAQUE QUE",
            [],
        ),
    ],
)
def test_companies(text: str, expected: list[tuple[str, str, str]]) -> None:
    """The form may stand before or after the name, or be missing after "société"."""
    assert [(text[c.start : c.end], c.name, c.form) for c in companies("fr").find(text)] == expected


def test_identifiers() -> None:
    """The register number and the number of the establishment are told apart and checked."""
    text = "RCS Paris sous le numéro 552 100 554, SIRET 552 100 554 00013"
    numbers = [(i.value.scheme, i.value.value) for i in identifiers("fr").find(text)]
    assert numbers == [("fr.siren", "552100554"), ("fr.siret", "55210055400013")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("la somme de 1 500 000 €", [("1500000", "EUR")]),
        ("deux cent mille euros", [("200000", "EUR")]),
        ("quatre-vingt-dix-sept euros", [("97", "EUR")]),
        ("septante-cinq francs suisses", [("75", "CHF")]),
        ("huitante et nonante euros", [("90", "EUR")]),
        ("la somme de 28.069,65 francs", [("28069.65", "FRF")]),
        ("au capital de 3\u00a0813\u00a0460.75 euros", [("3813460.75", "EUR")]),
        ("Arrêt n° 459 FS-B", []),
    ],
)
def test_money(text: str, expected: list[tuple[str, str]]) -> None:
    """Amounts in digits and in words, with the number words of Belgium and Switzerland."""
    assert [(m.value.amount, m.value.currency) for m in values("fr").money(text)] == [
        (Decimal(a), c) for a, c in expected
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("le 1er janvier 2024", "2024-01-01"),
        ("le vingt-trois septembre deux mille vingt-six", "2026-09-23"),
        ("le dix mai mil neuf cent quatre-vingt-dix-huit", "1998-05-10"),
        ("le 06/05/2026", "2026-05-06"),
    ],
)
def test_dates(text: str, expected: str) -> None:
    """Dates in digits and in words. The day comes first."""
    assert [iso(d.value) for d in values("fr").dates(text)] == [expected]


def test_places_are_no_numbers() -> None:
    """The department Deux-Sèvres has no two in it."""
    assert list(values("fr").number_words("la préfète des Deux-Sèvres")) == []
