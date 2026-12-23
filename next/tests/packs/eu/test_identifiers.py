"""Numbers that can be told in any language, and their check digits.

The VAT numbers are real ones of companies and public bodies. VIES confirmed
every one of them as valid on 2026-12-23. The register numbers come from GLEIF
and Wikidata, both CC0.
"""

# ruff: noqa: E501, RUF001
from __future__ import annotations

import random
import time

import pytest

from lexnext.packs.eu import find_identifiers
from lexnext.packs.eu.checks import CHECKS
from lexnext.packs.eu.entities import _heads, identifiers
from lexnext.packs.eu.references import references
from lexnext.packs.eu.rules import languages

VAT = {
    "AT": "ATU46674503 ATU28609707 ATU37301503 ATU14703908 ATU36905408",
    "BE": "BE0476388378 BE0404616494 BE0437748330 BE0435604729 BE0456810810",
    "BG": "BG000670602 BG200356710 BG175201304 BG000695146 BG000056814",
    "CY": "CY10141156Y CY10083353J CY90001673W CY90000436O CY90000158T",
    "CZ": "CZ699001261 CZ60193336 CZ45193258 CZ49903209 CZ45274649",
    "DE": "DE221393632 DE181155470 DE169838187 DE114103514 DE158316344",
    "DK": "DK25508343 DK76486212 DK14707204 DK10007127 DK41956712",
    "EE": "EE100944477 EE100065547 EE100907799 EE101439295 EE101690623",
    "EL": "EL996807331 EL094027509 EL094468339 EL094049864 EL094004190",
    "ES": "ESA28023430 ESA64907306 ESA28015865 ESA62338827 ESA39000013",
    "FI": "FI01120389 FI01315055 FI01080233 FI18523029 FI15243611",
    "FR": "FR46343134763 FR87419838529 FR52322306440 FR82342376332 FR06330703844",
    "HR": "HR02535697732 HR39901919995 HR99326633206 HR70929450512 HR83748797903",
    "HU": "HU14940961 HU15720199 HU14860388 HU11092612 HU15311746",
    "IE": "IE6542729H IE3344831TH IE9584518G IE0006286E IE6608491N",
    "IT": "IT03998870962 IT09800730963 IT01113570442 IT10115350158 IT00470470014",
    "LT": "LT100011147914 LT100013530411 LT100013223510 LT100011261411 LT100013002313",
    "LU": "LU15763920 LU24500072 LU18513414 LU16358907 LU15866264",
    "LV": "LV40102003760 LV40203066168 LV40003111350 LV90000041898 LV40003351482",
    "MT": "MT14154602 MT18622630 MT19134013 MT12894031 MT17981218",
    "NL": "NL855579298B01 NL009497006B01 NL800077672B01 NL820646660B01 NL005717267B01",
    "PL": "PL5831014898 PL6920000013 PL5251571292 PL7792467259 PL5862356855",
    "PT": "PT506673626 PT506215695 PT502701676 PT502659807 PT502662875",
    "RO": "RO1973096 RO5022670 RO25165241 RO361897 RO13863739",
    "SE": "SE556674096401 SE556408503201 SE556074308901 SE663000060901 SE556410891701",
    "SI": "SI34988173 SI66973988 SI49259628 SI85390518 SI11781939",
    "SK": "SK2020428036 SK2020174530 SK2121230067 SK2020286708 SK7020001021",
    "XI": "XI672390524 XI888808059 XI417321871 XI255616355 XI787440102",
}
VAT_CHECKS = {
    "AT": "at_uid", "BE": "be_kbo", "BG": "bg_vat", "CY": "cy_vat", "CZ": "cz_vat", "DE": "mod11_10",
    "DK": "dk_cvr", "EE": "ee_vat", "EL": "el_afm", "ES": "es_nif", "FI": "fi_ytunnus", "FR": "fr_vat",
    "HR": "mod11_10", "HU": "hu_tax", "IE": "ie_vat", "IT": "it_piva", "LT": "lt_vat", "LU": "lu_vat",
    "LV": "lv_reg", "MT": "mt_vat", "NL": "nl_vat", "PL": "pl_nip", "PT": "pt_nif", "RO": "ro_cui",
    "SE": "se_vat", "SI": "si_tax", "SK": "sk_vat", "XI": "xi_vat",
}  # fmt: skip
REGISTERS = {
    "at_fn": "487136B 660381Z 414381I 657139G 235668X",
    "be_kbo": "0734401252 0437036864 1015245550 1043366741 0458819601",
    "bg_eik": "208726229 203560351 131018830 201074525 175291407",
    "ch_uid": "CHE105909036 CHE114909667 CHE445455310 CHE347261779 CHE232291883",
    "cz_ico": "45274649 45317054 24641162 50041592 36294632",
    "dk_cvr": "10403782 61126228 22756214 36213728 61056416",
    "ee_reg": "17663638 17672330 17653433 17641683 17043114",
    "fi_ytunnus": "33629702 36473344 27216565 33204245 01120389",
    "is_kt": "6810140120 5501693989 4707200690 4402081770 4310220870",
    "it_cf": "01851840361 94657340157 01652470608 02587860210 02177380355",
    "lt_code": "305450901 302336472 305449429 300904620 307161596",
    "lv_reg": "40003662173 40203521834 46101015292 50203802931 40203676602",
    "no_orgnr": "982463718 986228608 914778271 935198410 927271877",
    "pl_regon": "541279687 250470083 527056426 543540635 546359936",
    "ro_cui": "46084980 53299516 16020888 16035854 40057553",
    "se_orgnr": "5560427220 5560142720 5560094178 5590404033 5594466251",
    "si_reg": "7061439000 6308040000 5033195000 8975876000 9375031000",
    "isin_country": "DE0007236101 DE0007164600 FR0000120271 US0378331005 GB00B10RZP78",
    "mod97": "5299008G66F3XXXRZO62 984500BEFB779A2F1F31 967600E4XFSV4W93SC89 391200RAHYN0X3A9IK29 "
    "894500C5L6W4ADC12P82",
    "iban_country": "AL47212110090000000235698741 AD1200012030200359100100 HR3423600001813300007 "
    "HR6724020061100953187 PL11124062921111001087741329",
}
# For these the last digits do not hold the check, or not all of it.
CHECK_AT = {"NL": 10, "SE": 11, "si_reg": 6, "it_cf": -1, "iban_country": 3, "is_kt": 8}


def found(text: str) -> list[tuple[str, str, str, bool | None]]:
    """List scheme, written form, value and validity."""
    return [
        (i.value.scheme, text[i.start : i.end], i.value.value, i.value.valid)
        for i in identifiers().find(text)
    ]


def spoiled(number: str, at: int) -> str:
    """Change one digit."""
    at %= len(number)
    while not number[at].isdigit():
        at -= 1
    return f"{number[:at]}{(int(number[at]) + 1) % 10}{number[at + 1 :]}"


@pytest.mark.parametrize("country", VAT)
def test_vat_checks(country: str) -> None:
    check = CHECKS[VAT_CHECKS[country]]
    scheme = f"{country.lower()}.vat"
    for number in VAT[country].split():
        assert check(number) is True, number
        assert found(f"(VAT {number})") == [(scheme, number, number, True)]
        assert found(f"to {number}, of") == [(scheme, number, number, True)]
        wrong = spoiled(number, CHECK_AT.get(country, -1))
        assert check(wrong) is False, wrong
        assert found(f"to {wrong}, of") == []


@pytest.mark.parametrize("name", REGISTERS)
def test_register_checks(name: str) -> None:
    for number in REGISTERS[name].split():
        assert CHECKS[name](number) is True, number
        assert CHECKS[name](spoiled(number, CHECK_AT.get(name, -1))) is False, number


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("IBAN: DE89 3704 0044 0532 0130 00", "iban DE89370400440532013000 True"),
        ("IBAN: DE89 3704 0044 0532 0130 01", "iban DE89370400440532013001 False"),
        ("paid to BE71 0961 2345 6769 today", "iban BE71096123456769 True"),
        ("paid to BE71 0961 2345 6768 today", ""),
        ("Nr rachunku: 11 1240 6292 1111 0010 8774 1329", "iban PL11124062921111001087741329 True"),
        ("IBAN DE89 3704 0044 0532 0130 00 BIC COBADEFFXXX", "iban DE89370400440532013000 True, bic COBADEFFXXX None"),
        ("DE89370400440532013000 / COBADEFFXXX", "iban DE89370400440532013000 True, bic COBADEFFXXX None"),
        ("SWIFT/BIC: DEUTDEFF", "bic DEUTDEFF None"),
        ("SWIFT MESSAGES in COMPUTERS and BIC CONTRACT", ""),
        ("LEI: 5299008G66F3XXXRZO62", "lei 5299008G66F3XXXRZO62 True"),
        ("Siemens (5299008G66F3XXXRZO62)", "lei 5299008G66F3XXXRZO62 True"),
        ("ref 12345678901234567890", ""),
        ("ISIN: US0378331005", "isin US0378331005 True"),
        ("shares FR0000120271 and QQ0000120271", "isin FR0000120271 True"),
        ("ELF code: 2HBR", "elf 2HBR None"),
        ("the code 2HBR", ""),
        ("EUID: DEK1101R.HRB12345", "euid DEK1101R.HRB12345 None"),
        ("under ATBRA.071396-000 and NLNHR.17001910", "euid ATBRA.071396-000 None, euid NLNHR.17001910 None"),
        ("EORI-Nr. DE 1234567", "eori DE1234567 None"),
        ("ATU 46674503", "at.vat ATU46674503 True"),
        ("BTW BE 0404.616.494", "be.vat BE0404616494 True"),
        ("BTW 0404.616.494", "be.vat BE0404616494 True"),
        ("USt-IdNr.: DE 114 103 514", "de.vat DE114103514 True"),
        ("USt-IdNr.: DE114103515", "de.vat DE114103515 False"),
        ("la somme DE 114 103 514 EUR", ""),
        ("ΑΦΜ: GR 094027509", "el.vat EL094027509 True"),
        ("TVA FR 46 343 134 763", "fr.vat FR46343134763 True"),
        ("NL 0094.97.006.B.01", "nl.vat NL009497006B01 True"),
        ("CHE-105.909.036 MWST", "ch.vat CHE105909036 True"),
        ("CHE-105.909.036 TVA", "ch.vat CHE105909036 True"),
        ("CHE-105.909.036", "ch.uid CHE105909036 True"),
        ("NO 982 463 718 MVA", "no.vat 982463718 True"),
        ("INVOICE NO 982463718", ""),
        ("GB 220430231", ""),  # the UK pack's
        ("FN 487136 b", "at.fn FN487136B True"),
        ("FN 12 a", ""),
        ("KBO nr. 0404.616.494", "be.kbo 0404616494 True"),
        ("с ЕИК 131018830", "bg.eik 131018830 True"),
        ("Registration number ΗΕ 139104", "cy.he HE139104 None"),
        ("IČO: 452 74 649", "ico 45274649 True"),
        ("identifikační číslo 45274649", "cz.ico 45274649 True"),
        ("DIČ: 2020428036", "sk.dic 2020428036 True"),
        ("CVR-nr. 10 40 37 82", "dk.cvr 10403782 True"),
        ("(registrikood 17663638)", "ee.reg 17663638 True"),
        ("Y-tunnus: 0112038-9", "fi.ytunnus 01120389 True"),
        ("Αρ. Γ.Ε.ΜΗ. 000223001000", "gr.gemi 000223001000 None"),
        ("Α.Φ.Μ. 094027509", "gr.afm 094027509 True"),
        ("OIB: 02535697732, MBS 080000604", "hr.oib 02535697732 True, hr.mbs 080000604 None"),
        ("Cégjegyzékszám: 01-10-041955", "hu.ceg 0110041955 None"),
        ("adószám: 10222500-2-41", "hu.tax 10222500241 True"),
        ("registered in Ireland under number 249885", "ie.cro 249885 None"),
        ("kt. 681014-0120", "is.kt 6810140120 True"),
        ("P.IVA e C.F. n.10115350158", "it.piva 10115350158 True"),
        ("codice fiscale RSSMRA85T10A562S", "it.cf RSSMRA85T10A562S True"),
        ("Numero REA: CA – 354470", "it.rea CA – 354470 None"),
        ("įmonės kodas 305450901", "lt.code 305450901 True"),
        ("R.C.S. Luxembourg: B 82.454", "lu.rcs B82454 None"),
        ("reģ. Nr. 40003662173", "lv.reg 40003662173 True"),
        ("registered in Malta (company registration number C 2833)", "mt.crn C2833 None"),
        ("Kamer van Koophandel onder nummer 34179503", "nl.kvk 34179503 None"),
        ("org.nr. 982 463 718", "no.orgnr 982463718 True"),
        ("org.nr 556042-7220", "se.orgnr 5560427220 True"),
        ("KRS: 0000028860", "pl.krs 0000028860 None"),
        ("NIP 583-10-14-898, REGON 541279687", "pl.nip 5831014898 True, pl.regon 541279687 True"),
        ("CUI RO 1973096", "ro.cui 1973096 True"),
        ("nr. J40/8302/1997", "ro.reg J40/8302/1997 None"),
        ("matična številka: 5033195000", "si.reg 5033195000 True"),
    ],
)  # fmt: skip
def test_numbers(text: str, expected: str) -> None:
    assert ", ".join(f"{s} {v} {ok}" for s, _, v, ok in found(text)) == expected


def test_span_leaves_label_and_punctuation_out() -> None:
    assert [w for _, w, _, _ in found("(KvK-nummer: 34179503), VAT no. SE556408503201.")] == [
        "34179503",
        "SE556408503201",
    ]


def test_heads_of_labels() -> None:
    assert _heads(r"(?:KvK|(?:a|b)c)x|\bUID") == {"k", "a", "b", "u"}
    assert _heads(r"(?:EU[ -])?VAT") == {"e", "v"}
    assert _heads(r"(?=\d)IBAN|[Cc]ode") == {"i", ""}


@pytest.mark.parametrize(
    "piece", ["VAT ", "IBAN DE89 ", "1 ", "KvK te A", "TVA id n. ", "A1", "no."]
)
def test_hostile_text_is_linear(piece: str) -> None:
    text = piece * (50_000 // len(piece))
    start = time.perf_counter()
    list(identifiers().find(text))
    assert time.perf_counter() - start < 1.5


@pytest.mark.parametrize(
    "text", ["L,33204245", "NIF V,46411621", "NIF V{46411621", "NIF V146411621"]
)
def test_space_in_a_class_is_only_a_space(text: str) -> None:
    assert find_identifiers(text, "es") == []


@pytest.mark.parametrize("code", languages())
def test_damaged_numbers_do_not_crash(code: str) -> None:
    rng = random.Random(7)
    whole = [
        "NIF A58818501", "USt-IdNr. DE136695976", "IBAN DE89370400440532013000", "SIREN 552 100 554",
        "P. IVA 00743110157", "KvK 34179503", "NIPC 500 100 144", "BTW BE 0403.170.701", "FN 56247t",
    ]  # fmt: skip
    for _ in range(400):
        chars = list(rng.choice(whole))
        for _ in range(rng.randint(1, 3)):
            chars[rng.randrange(len(chars))] = rng.choice(",.{}-/ \u00a0\n0189²٣ßXK")
        find_identifiers("".join(chars), code)


@pytest.mark.parametrize("code", [None, *languages()])
def test_patterns_made_late_are_valid(code: str | None) -> None:
    reader = identifiers(code)
    late = [p for _, _, named, alone in reader._items for p in (named, alone) if p]
    for pattern in (*late, *reader._shared.values(), *reader._labels._any.values()):
        assert pattern.get.pattern


@pytest.mark.parametrize("code", languages())
def test_local_courts_made_late_are_valid(code: str) -> None:
    for local in references(code)._local:
        assert "place" in local.finder.pattern.groupindex
