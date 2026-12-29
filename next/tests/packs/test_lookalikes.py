# ruff: noqa: E501  # the examples read best on one line
"""Abbreviations, clauses, courts and numbers that only look like law. The texts are invented."""

from __future__ import annotations

import pytest

import lexnext

LAW = ["citation"]


def _found(text: str, locale: str) -> list[tuple[str, str]]:
    return [
        (e.text, e.value.work_id or e.value.jurisdiction)
        for e in lexnext.extract(text, locale=locale, kinds=LAW).extractions
    ]


@pytest.mark.parametrize(
    ("locale", "text"),
    [
        (
            "en-IN",
            '"CSRD" means the Canal Silt Removal Diary kept by the Lessor. The Lessee signs the CSRD.',
        ),
        ("en-IN", "Plot\t900 sq m\nFAR\t2.25\nHeight\t12 m"),
        ("en-PH", "A floor area ratio (FAR) of 4.0 applies. If the FAR is exceeded, work stops."),
        ("en", "7. Mate\t0.910\n8. OS\t0.640\n9. Boy\t0.300"),
        ("en-US", "Members follow the Code of Fair Conduct for Rowers."),
        ("pt-BR", "Rua das Rosas, 9, CEP 04.567-000, Santos/SP"),
        ("fr-FR", "Le délai est celui de l'article 9 ci-dessus."),
        ("pt-BR", "A multa consta do Anexo 4 do presente contrato."),
        ("de-DE", "Näheres regelt § 5 dieses Vertrages."),
        ("it-IT", "Il canone è quello dell'art. 3 del presente contratto."),
        ("es-MX", "ÍNDICE\n4 CAPÍTULO SEGUNDO\n4 DE LAS CUOTAS"),
        ("en-US", "The Town asks the Massachusetts General Court for a bill."),
        ("en-SE", "The District Court of Lund is the court of first instance."),
        ("en", "It tells every supra-national body at once."),
        ("en-ZA", "7.3 The Contractor agrees that\n7 A .2 subject to clause 9 it will dig;"),
        ("en-NO", "Name: ........ Id. no. (11 digits): ........"),
    ],
)
def test_no_law_at_all(locale: str, text: str) -> None:
    assert _found(text, locale) == []


@pytest.mark.parametrize(
    ("locale", "text", "expected"),
    [
        ("en-DE", "The Supplier gives data for the CSRD report.", [("CSRD", "celex:32022L2464")]),
        ("pt-PT", "Aplica-se o artigo 12.º do CEP.", [("artigo 12.º do CEP", "ptleg:cepmpl")]),
        ("en-IN", "It falls under the Insolvency and Bankruptcy Code, 2016.", [("Insolvency and Bankruptcy Code, 2016", "in")]),
        ("en-IN", "It has a consent under the Noise (Prevention and Control of Pollution) Act 1974.", [("Noise (Prevention and Control of Pollution) Act 1974", "in")]),
        ("en-US", "Records are open under the Lakeside Open Data Act.", [("Lakeside Open Data Act", "us")]),
        ("en-NZ", "Disputes are settled under the Arbitration Act 1996 at Napier.", [("Arbitration Act 1996", "nz")]),
        ("en-NZ", "Disputes are settled in London under the Arbitration Act 1996.", [("Arbitration Act 1996", "ukleg:ukpga/1996/23")]),
        ("fr-SN", "Il suit la loi n° 97-17 du 1er décembre 1997.", [("loi n° 97-17 du 1er décembre 1997", "sn")]),
        ("en-IN", 'It waits for the Hon\'ble High Court of Kerala ("Court").', [("Hon'ble High Court of Kerala", "in")]),
        ("en-HK", "They go to the Court of First Instance of Hong Kong.", [("Court of First Instance of Hong Kong", "hk")]),
    ],
)  # fmt: skip
def test_the_law_that_is_meant(locale: str, text: str, expected: list[tuple[str, str]]) -> None:
    assert _found(text, locale) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The Board meets under 1978 P.A. 33.", [("1978 P.A. 33", "us-mi")]),
        ("See Smith v. Hall, 140 P.A. 210.", [("140 P.A. 210", "uscase:pa/140/210")]),
        ("Rent follows Chapter 59.18 RCW.", [("Chapter 59.18 RCW", "usstate:us-wa-rcw")]),
        ("It is required by Government Code Section 53260.", [("Government Code Section 53260", "usstate:us-ca-gov")]),
        ("The clauses of FAR Part 32 apply.", [("FAR Part 32", "uslm:/us/cfr/t48")]),
        ("The plan is funded under the Pension Protection Act.", [("Pension Protection Act", "uslm:/us/pl/109/280")]),
        ("Under P.L. 29-11 the Agency leases land in Guam.", [("P.L. 29-11", "us-gu")]),
        ("In Guam, Public Law 111-148 applies.", [("Public Law 111-148", "uslm:/us/pl/111/148")]),
        ("Land is held under Article 97 of the Amendments to the Massachusetts Constitution.", [("Article 97 of the Amendments to the Massachusetts Constitution", "usstate:us-ma-const")]),
        ("It is a crime in Title 5 (commencing with Section 85) of Part 1 of the Penal Code.", [("Title 5 (commencing with Section 85) of Part 1 of the Penal Code", "usstate:us-ca-pen")]),
        ("Signatures follow the ESIGN Act.", [("ESIGN Act", "uslm:/us/pl/106/229")]),
        ("Signs are speech under the First Amendment to the United States Constitution.", [("First Amendment to the United States Constitution", "uslm:/us/const")]),
        ("See Marbury v. Madison, 5 U.S. (1 Cranch) 137 (1803).", [("5 U.S. (1 Cranch) 137", "uscase:us/5/137")]),
    ],
)  # fmt: skip
def test_american_forms(text: str, expected: list[tuple[str, str]]) -> None:
    assert _found(text, "en-US") == expected
