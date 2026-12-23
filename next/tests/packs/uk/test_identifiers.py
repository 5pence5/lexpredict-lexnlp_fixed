# ruff: noqa: E501
"""Tests for identifiers.py. Values are published examples or made up, and none belongs to a private person."""

import json
import re
from pathlib import Path

import pytest

from lexnext.packs.uk import identifiers as ids

PACK = Path(ids.__file__).parent

# function name, raw text, normalised value, valid
ACCEPTED: list[tuple[str, str, str, bool | None]] = [
    ("company_number", "02050399", "02050399", None),  # URI guide
    ("company_number", "2050399", "02050399", None),
    ("company_number", "SC002180", "SC002180", None),  # URI guide
    ("company_number", "sc 2180", "SC002180", None),
    ("company_number", "R0000001", "R0000001", None),
    ("company_number", "R1", "R0000001", None),
    ("company_number", "OE000001", "OE000001", None),
    ("company_number", "IP12345R", "IP12345R", None),
    ("company_number", "RS001CUS", "RS001CUS", None),
    ("company_number", "1234567R", "1234567R", None),
    ("vat_number", "339 0727 47", "GB339072747", True),  # taxationweb.co.uk
    ("vat_number", "GB 339 0727 47", "GB339072747", True),
    ("vat_number", "XI339072747", "XI339072747", True),
    ("vat_number", "339072747001", "GB339072747001", True),
    ("vat_number", "GB 100 0000 34", "GB100000034", True),  # made up: 8 + 34 + 55 = 97
    (
        "vat_number",
        "GB 100 0000 89",
        "GB100000089",
        True,
    ),  # the same digits in the older scheme: 8 + 89 = 97
    ("vat_number", "GB339072748", "GB339072748", False),
    ("vat_number", "GB339072748001", "GB339072748001", False),
    ("vat_number", "000000000", "GB000000000", False),
    ("vat_number", "GBGD001", "GBGD001", None),
    ("vat_number", "HA 599", "GBHA599", None),
    ("vat_number", "888 8001 00", "GB888800100", None),
    ("unique_taxpayer_reference", "3282497350", "3282497350", True),  # Sage
    ("unique_taxpayer_reference", "32824 97350K", "3282497350", True),
    ("unique_taxpayer_reference", "4282497350", "4282497350", False),
    ("unique_taxpayer_reference", "2000000040", "2000000040", None),  # 4 x 3 = 12, remainder 1
    ("national_insurance_number", "AB 12 34 56 C", "AB123456C", None),
    ("paye_reference", "123/A246", "123/A246", None),  # HMRC RTI guide
    ("paye_reference", "123 / ab456", "123/AB456", None),
    ("accounts_office_reference", "123PA00045678", "123PA00045678", None),  # HMRC RTI guide
    ("accounts_office_reference", "123 PQ 7654321X", "123PQ7654321X", None),  # HMRC MIG
    ("nhs_number", "999 000 0018", "9990000018", True),  # never-issued test range
    ("nhs_number", "999-000-0018", "9990000018", True),
    ("nhs_number", "9990000019", "9990000019", False),
    ("nhs_number", "9990000000", "9990000000", False),  # the check comes to 10, so no digit works
    ("chi_number", "0211165794", "0211165794", True),  # Public Health Scotland
    ("chi_number", "010101 1237", "0101011237", True),  # Public Health Scotland
    ("chi_number", "0101010000", "0101010000", False),  # Public Health Scotland
    ("hc_number", "320 000 0015", "3200000015", True),
    ("hc_number", "3200000016", "3200000016", False),
    ("charity_number_england_wales", "216032", "216032", None),
    ("charity_number_england_wales", "1187335-1", "1187335-1", None),
    ("charity_number_england_wales", "1187335-0", "1187335", None),
    ("charity_number_scotland", "SC002327", "SC002327", None),
    ("charity_number_scotland", "sc 002327", "SC002327", None),
    ("charity_number_northern_ireland", "NIC 100012", "NIC100012", None),
    ("fca_firm_reference_number", "123456", "123456", None),
    ("fca_firm_reference_number", "1000001", "1000001", None),
    ("ico_registration_number", "Z1234567", "Z1234567", None),
    ("ico_registration_number", "za123456", "ZA123456", None),
    ("ico_registration_number", "ZB123456", "ZB123456", None),
    ("sic_code", "62012", "62012", None),
    ("sic_code", "62.01/2", "62012", None),
    ("sedol", "B1F3M59", "B1F3M59", True),  # LSEG guide
    ("sedol", "0263494", "0263494", True),  # BAE Systems plc
    ("sedol", "B1F3M58", "B1F3M58", False),
    ("isin", "GB0002634946", "GB0002634946", True),  # BAE Systems plc
    ("isin", "GB 0002634947", "GB0002634947", False),
    ("lei", "506700GE1G29325QX363", "506700GE1G29325QX363", True),  # GLEIF itself
    ("lei", "506700GE1G29325QX364", "506700GE1G29325QX364", False),
    ("iban", "GB29 NWBK 6016 1331 9268 19", "GB29NWBK60161331926819", True),
    ("iban", "GB82 WEST 1234 5698 7654 32", "GB82WEST12345698765432", True),
    ("iban", "GB28NWBK60161331926819", "GB28NWBK60161331926819", False),
    ("sort_code", "601613", "60-16-13", None),
    ("sort_code", "60\u201316\u201313", "60-16-13", None),
    ("bank_account_number", "31926819", "31926819", None),
    ("bank_account_number", "1234567", "01234567", None),  # Vocalink guide
    ("eori_number", "GB123456789000", "GB123456789000", None),  # GOV.UK
    ("eori_number", "xi 123456789000", "XI123456789000", None),
    ("uprn", "100023336956", "100023336956", None),  # 10 Downing Street
    ("uprn", "000000199356", "199356", None),  # Bristol Central Library
    ("land_registry_title_number", "NT275842", "NT275842", None),  # HM Land Registry guide
    ("land_registry_title_number", "yea 1234", "YEA1234", None),
    ("land_registry_title_number", "123456", "123456", None),
    ("scottish_title_number", "ABN75601", "ABN75601", None),  # Registers of Scotland
    ("sra_number", "12345", "12345", None),
    ("sra_number", "1234567", "1234567", None),
    ("driving_licence_number", "MORGA753116SM9IJ", "MORGA753116SM9IJ", None),  # specimen
    ("driving_licence_number", "MORGA 753116 SM9IJ 35", "MORGA753116SM9IJ", None),
    ("driving_licence_number", "LEE99902296J99AB", "LEE99902296J99AB", None),
    ("postcode", "ec1a1bb", "EC1A 1BB", None),  # ILR specification
    ("postcode", "M1 1AA", "M1 1AA", None),
    ("postcode", "M60\u00a01NW", "M60 1NW", None),
    ("postcode", "CR2 6XH", "CR2 6XH", None),
    ("postcode", "DN55 1PT", "DN55 1PT", None),
    ("postcode", "W1P 1HQ", "W1P 1HQ", None),
    ("postcode", "GIR 0AA", "GIR 0AA", None),
    ("patent_number", "GB 2,452,221 A", "GB2452221A", None),  # Clarivate
    ("patent_number", "GB2452221", "GB2452221", None),
    ("patent_number", "0900001.9", "GB0900001.9", None),  # Clarivate
    ("trade_mark_number", "UK00900000977", "UK00900000977", None),  # UK IPO, via CITMA
    ("trade_mark_number", "UK00811133775", "UK00811133775", None),  # CITMA
    ("trade_mark_number", "UK 3123456", "UK00003123456", None),
    ("duns_number", "12-345-6789", "123456789", None),
    ("unique_pupil_number", "H801200001001", "H801200001001", True),  # DfE guide
    ("unique_pupil_number", "X00180001701A", "X00180001701A", True),  # DfE guide, temporary number
    ("unique_pupil_number", "J801200001001", "J801200001001", False),
]

REJECTED: list[tuple[str, str]] = [
    ("company_number", "123456789"),
    ("company_number", "00000000"),
    ("company_number", "XX123456"),
    ("company_number", "SC1234567"),
    ("company_number", "R1234567"),
    ("company_number", "LP12345R"),
    ("company_number", "IP123R"),
    ("vat_number", "GB33907274"),
    ("vat_number", "FR339072747"),
    ("vat_number", "GBGD01"),
    ("vat_number", "3390727470"),
    ("unique_taxpayer_reference", "328249735"),
    ("unique_taxpayer_reference", "3282497350KK"),
    ("unique_taxpayer_reference", "0000000000"),
    ("national_insurance_number", "QQ123456A"),  # HMRC's deliberately unusable example
    ("national_insurance_number", "AO123456A"),
    ("national_insurance_number", "GB123456A"),
    ("national_insurance_number", "TN123456A"),
    ("national_insurance_number", "AB123456E"),
    ("national_insurance_number", "AB12345C"),
    ("paye_reference", "12/A246"),
    ("paye_reference", "000/A246"),
    ("paye_reference", "123/ABCDEFGHIJK"),
    ("accounts_office_reference", "123AP00045678"),
    ("accounts_office_reference", "123PA0004567"),
    ("nhs_number", "999000001"),
    ("nhs_number", "0000000000"),
    ("chi_number", "3213201234"),  # Public Health Scotland, impossible date
    ("chi_number", "3002001234"),
    ("chi_number", "402070763"),
    ("hc_number", "4000000004"),
    ("hc_number", "320000001"),
    ("charity_number_england_wales", "12345"),
    ("charity_number_england_wales", "12345678"),
    ("charity_number_scotland", "SC123456"),
    ("charity_number_northern_ireland", "100012"),
    ("charity_number_northern_ireland", "NIC10001"),
    ("fca_firm_reference_number", "12345"),
    ("fca_firm_reference_number", "12345678"),
    ("ico_registration_number", "A1234567"),
    ("ico_registration_number", "Z123456"),
    ("sic_code", "6201"),
    ("sic_code", "04100"),
    ("sedol", "A1F3M59"),
    ("sedol", "1B63494"),
    ("sedol", "026349"),
    ("isin", "US0378331005"),
    ("isin", "GB000263494"),
    ("lei", "506700GE1G29325QX36"),
    ("lei", "506700GE1G29325QX3AB"),
    ("iban", "DE89370400440532013000"),
    ("iban", "GB29NWBK6016133192681"),
    ("sort_code", "60-16-1"),
    ("bank_account_number", "12345"),
    ("bank_account_number", "123456789"),
    ("eori_number", "GB123456789"),
    ("eori_number", "FR123456789000"),
    ("uprn", "1000233369561"),
    ("uprn", "0"),
    ("land_registry_title_number", "NT1234567"),
    ("land_registry_title_number", "ABCD123"),
    ("scottish_title_number", "AB75601"),
    ("scottish_title_number", "ABN0"),
    ("sra_number", "1234"),
    ("sra_number", "12345678"),
    ("driving_licence_number", "MORGA713116SM9IJ"),  # month 13
    ("driving_licence_number", "MORGA752306SM9IJ"),  # 30 February
    ("driving_licence_number", "9999975311 6SM9IJ"),
    ("driving_licence_number", "MORGA753116SM9I"),
    ("postcode", "EC1A 1BC"),
    ("postcode", "AI1 1AA"),
    ("postcode", "EC1A"),
    ("patent_number", "2452221"),
    ("patent_number", "US2452221"),
    ("patent_number", "GB090001.9"),
    ("trade_mark_number", "UK00100000977"),
    ("trade_mark_number", "EU000000977"),
    ("duns_number", "12-345-678"),
    ("unique_pupil_number", "I801200001001"),
    ("unique_pupil_number", "H80120000100"),
]


@pytest.mark.parametrize(("name", "raw", "normalised", "valid"), ACCEPTED)
def test_accepted(name: str, raw: str, normalised: str, valid: bool | None) -> None:
    """A well-shaped value is normalised and its check digit judged, and normalising again changes nothing."""
    function = getattr(ids, name)
    assert function(raw) == (normalised, valid)
    assert function(normalised) == (normalised, valid)


@pytest.mark.parametrize(("name", "raw"), REJECTED)
def test_rejected(name: str, raw: str) -> None:
    """A value of the wrong shape gives None."""
    assert getattr(ids, name)(raw) is None


@pytest.mark.parametrize("name", ids.__all__)
def test_every_function(name: str) -> None:
    """Every function has both kinds of example, and copes with empty, unrelated and non-ASCII text."""
    assert name in {row[0] for row in ACCEPTED}
    assert name in {row[0] for row in REJECTED}
    for raw in (
        "",
        " ",
        "-",
        "not an identifier",
        "\u0661\u0662\u0663\u0664\u0665\u0666",
        "\u017f" * 8,
    ):
        assert getattr(ids, name)(raw) is None


def test_luhn_only_chi_number() -> None:
    """A CHI number that fails modulus 11 but passes modulus 10 is valid from August 2026."""
    # First nine digits 010101000. Modulus 10: each 1 is in an undoubled place, so the sum is 3 and 10 - 3 = 7.
    # Modulus 11: 9 + 7 + 5 = 21, remainder 10, check digit 1.
    assert ids.chi_number("0101010007") == ("0101010007", True)
    assert ids.chi_number("0101010001") == ("0101010001", True)
    assert ids.chi_number("0101010003") == ("0101010003", False)


def test_prefix_data_matches_code() -> None:
    """The prefix file and the module know the same prefixes, and every entry is well formed."""
    data = json.loads((PACK / "data" / "company_prefixes.json").read_text(encoding="utf-8"))
    assert set(data) - {""} == ids._COMPANY_PREFIXES
    assert ids._COMPANY_PREFIXES >= ids._COMPANY_SUFFIXED
    for entry in data.values():
        assert set(entry) == {"entity", "jurisdiction", "current", "note"}
        assert entry["jurisdiction"] in {"gb", "gb-eaw", "gb-sct", "gb-nir"}
        assert isinstance(entry["current"], bool)
        assert entry["entity"]


def test_company_types_data() -> None:
    """Company type entries are complete, uniquely named and use known jurisdiction codes."""
    data = json.loads((PACK / "data" / "company_types.json").read_text(encoding="utf-8"))
    assert len({entry["id"] for entry in data}) == len(data)
    for entry in data:
        assert set(entry) == {
            "id",
            "name",
            "abbreviations",
            "jurisdictions",
            "legal_basis",
            "register",
        }
        assert re.fullmatch(r"[a-z-]+", entry["id"])
        assert set(entry["jurisdictions"]) <= {"gb", "gb-eaw", "gb-sct", "gb-nir"}
        assert entry["legal_basis"]
        assert len(set(entry["abbreviations"])) == len(entry["abbreviations"])
