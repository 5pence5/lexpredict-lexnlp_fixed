# ruff: noqa: E501
"""Tests for the captions and tables in which UK numbers are written."""

from __future__ import annotations

import pytest

from .only import extract


def numbers(text: str) -> list[tuple[str, str]]:
    found = extract(text, locale="en", kinds=["identifier"])
    return [(i.value.scheme, i.value.value) for i in found]


@pytest.mark.parametrize(
    ("text", "scheme", "value"),
    [
        ("Acme Limited (Co. Reg. No. 04512877)", "gb.company", "04512877"),
        ("Company Reg No: 04512877", "gb.company", "04512877"),
        ("Reg. Co. No. 04512877", "gb.company", "04512877"),
        ("Registered Company No 04512877", "gb.company", "04512877"),
        ("Co No 04512877", "gb.company", "04512877"),
        ("Company registration: 04512877", "gb.company", "04512877"),
        ("Companies House No. SC123456", "gb.company", "SC123456"),
        ("Companies House: 04512877", "gb.company", "04512877"),
        ("Registered No. 04512877 England", "gb.company", "04512877"),
        ("Regd. No. 04512877 (England)", "gb.company", "04512877"),
        ("Reg. No. 04512877 England and Wales", "gb.company", "04512877"),
        ("Regd in England No. 04512877", "gb.company", "04512877"),
        ("Registered in England, No 4512877", "gb.company", "04512877"),
        (
            "Acme Limited (company no. 4512877) whose registered office is at 1 High St",
            "gb.company",
            "04512877",
        ),
        (
            "a company registered in England and Wales under number 04512877 whose registered office",
            "gb.company",
            "04512877",
        ),
        (
            "a company incorporated in Scotland (registered number SC123456)",
            "gb.company",
            "SC123456",
        ),
        (
            "a private limited company incorporated in England & Wales with number 04512877",
            "gb.company",
            "04512877",
        ),
        ("Registered Number (England and Wales): 04512877", "gb.company", "04512877"),
        (
            "incorporated and registered in England and Wales with company number 04512877",
            "gb.company",
            "04512877",
        ),
        (
            "a limited liability partnership registered in England with number OC312345",
            "gb.company",
            "OC312345",
        ),
        ("Acme LLP (registered no. OC312345)", "gb.company", "OC312345"),
        ("Acme Ltd (CRN 04512877)", "gb.company", "04512877"),
        ("Company Registration Number 4512877", "gb.company", "04512877"),
        ("Registered in Scotland. Number SC 123456.", "gb.company", "SC123456"),
        ("Registered in Scotland: SC123456", "gb.company", "SC123456"),
        ("Registered in Northern Ireland NI012345", "gb.company", "NI012345"),
        ("Registered in England & Wales 04512877", "gb.company", "04512877"),
        ("Company number NI 012345", "gb.company", "NI012345"),
        (
            "Registered in England and Wales. Registration number: 04512877.",
            "gb.company",
            "04512877",
        ),
        ("Registered in England and Wales. Company No: 4512877", "gb.company", "04512877"),
        ("Reg'd in England no. 04512877", "gb.company", "04512877"),
        ("Acme Ltd, registered number 04512877", "gb.company", "04512877"),
        ("Company Number | 04512877", "gb.company", "04512877"),
        ("a company limited by shares (04512877)", "gb.company", "04512877"),
        ("ACME LIMITED (No. 04512877)", "gb.company", "04512877"),
        ("COMPANY NUMBER: 04512877", "gb.company", "04512877"),
        ("COMPANY REGISTRATION NO. 04512877", "gb.company", "04512877"),
        ("REGISTERED NUMBER: 04512877 (England and Wales)", "gb.company", "04512877"),
        ("VAT Reg No GB 824 5040 00", "gb.vat", "GB824504000"),
        ("VAT registration: 824 5040 00", "gb.vat", "GB824504000"),
        ("VAT: 824504000", "gb.vat", "GB824504000"),
        ("V.A.T. No. 824 5040 00", "gb.vat", "GB824504000"),
        ("VAT No: GB824504000", "gb.vat", "GB824504000"),
        ("Vat number 824 5040 00", "gb.vat", "GB824504000"),
        ("VAT Registered No. 824 5040 00", "gb.vat", "GB824504000"),
        ("registered for VAT under number 824 5040 00", "gb.vat", "GB824504000"),
        ("registered for VAT (GB 824 5040 00)", "gb.vat", "GB824504000"),
        ("VAT registration number is 824504000", "gb.vat", "GB824504000"),
        ("UTR No. 45589 33834", "gb.utr", "4558933834"),
        ("Tax reference: 4558933834", "gb.utr", "4558933834"),
        ("Unique Taxpayer Reference (UTR): 45589 33834", "gb.utr", "4558933834"),
        ("Self Assessment UTR 4558933834", "gb.utr", "4558933834"),
        ("HMRC reference 45589 33834", "gb.utr", "4558933834"),
        ("Corporation Tax ref: 45589 33834", "gb.utr", "4558933834"),
        ("Registered Charity No. 1123456", "gb.charity", "1123456"),
        ("Registered Charity 1123456", "gb.charity", "1123456"),
        ("Reg. Charity No: 1123456", "gb.charity", "1123456"),
        ("charity registered in England and Wales (1123456)", "gb.charity", "1123456"),
        ("Registered charity in England and Wales no. 1123456", "gb.charity", "1123456"),
        ("Charity number: SC038262", "gb.charity", "SC038262"),
        ("Charity reg no 1123456", "gb.charity", "1123456"),
        ("Charity Commission number 1123456", "gb.charity", "1123456"),
        ("registered with the Charity Commission (number 1123456)", "gb.charity", "1123456"),
        (
            "registered with the Charity Commission for England and Wales under number 1123456",
            "gb.charity",
            "1123456",
        ),
        ("Scottish Charity Number SC038262", "gb.charity", "SC038262"),
        ("a Scottish charity, SC038262", "gb.charity", "SC038262"),
        ("Scottish charity no. SC 038262", "gb.charity", "SC038262"),
        ("recognised by OSCR as a Scottish charity (SC038262)", "gb.charity", "SC038262"),
        ("NI charity number NIC100123", "gb.charity", "NIC100123"),
        (
            "authorised and regulated by the Financial Conduct Authority (firm reference number 123456)",
            "gb.fca_frn",
            "123456",
        ),
        (
            "authorised and regulated by the Financial Conduct Authority (123456)",
            "gb.fca_frn",
            "123456",
        ),
        (
            "authorised and regulated by the Financial Conduct Authority under number 123456",
            "gb.fca_frn",
            "123456",
        ),
        (
            "authorised by the Financial Conduct Authority. Our FCA number is 123456",
            "gb.fca_frn",
            "123456",
        ),
        ("FCA Register number 123456", "gb.fca_frn", "123456"),
        ("FCA No. 123456", "gb.fca_frn", "123456"),
        ("FCA registration number: 123456", "gb.fca_frn", "123456"),
        ("FRN: 123456", "gb.fca_frn", "123456"),
        ("Firm Ref. No. 123456", "gb.fca_frn", "123456"),
        ("FCA FRN 123456", "gb.fca_frn", "123456"),
        ("with Firm Reference No 123456", "gb.fca_frn", "123456"),
        ("on the Financial Services Register under reference 123456", "gb.fca_frn", "123456"),
        (
            "authorised by the Prudential Regulation Authority and regulated by the Financial Conduct Authority and the Prudential Regulation Authority under registration number 123456",
            "gb.fca_frn",
            "123456",
        ),
        (
            "Authorised and regulated by the Solicitors Regulation Authority (641877)",
            "gb.sra",
            "641877",
        ),
        (
            "regulated by the Solicitors Regulation Authority under number 641877",
            "gb.sra",
            "641877",
        ),
        ("SRA No: 641877", "gb.sra", "641877"),
        ("SRA Authorisation Number 641877", "gb.sra", "641877"),
        ("SRA ID: 641877", "gb.sra", "641877"),
        ("SRA Ref 641877", "gb.sra", "641877"),
        ("SRA-regulated firm no. 641877", "gb.sra", "641877"),
        ("ICO registration number ZA123456", "gb.ico", "ZA123456"),
        ("ICO Reg: Z1234567", "gb.ico", "Z1234567"),
        ("registered with the Information Commissioner's Office (ZA123456)", "gb.ico", "ZA123456"),
        ("registered with the ICO under ZB123456", "gb.ico", "ZB123456"),
        ("Data Protection Registration No. Z1234567", "gb.ico", "Z1234567"),
        ("Data Protection Register entry ZA123456", "gb.ico", "ZA123456"),
        ("Title No: BL12345", "gb.title_number", "BL12345"),
        ("Title number: NGL 123456", "gb.title_number", "NGL123456"),
        (
            "registered at HM Land Registry with title absolute under title number DN123456",
            "gb.title_number",
            "DN123456",
        ),
        ("registered under title no. WSX123456", "gb.title_number", "WSX123456"),
        ("registered at the Land Registry under number DN123456", "gb.title_number", "DN123456"),
        ("Land Registry title DN123456", "gb.title_number", "DN123456"),
        ("TITLE NUMBER : K123456", "gb.title_number", "K123456"),
        ("Title Number(s): TGL12345", "gb.title_number", "TGL12345"),
        (
            "registered in the Land Register of Scotland under title number GLA123456",
            "gb.title_number",
            "GLA123456",
        ),
        ("Account No: 71240938", "gb.bank_account", "71240938"),
        ("A/C No. 71240938", "gb.bank_account", "71240938"),
        ("A/c: 71240938", "gb.bank_account", "71240938"),
        ("Acct no 71240938", "gb.bank_account", "71240938"),
        ("Account number 71240938", "gb.bank_account", "71240938"),
        ("Acc. No. 71240938", "gb.bank_account", "71240938"),
        ("30-96-12 71240938", "gb.bank_account", "71240938"),
        ("Sort Code: 309612", "gb.sort_code", "30-96-12"),
        ("Sort-code 30 96 12", "gb.sort_code", "30-96-12"),
        ("Bank sort code 30-96-12", "gb.sort_code", "30-96-12"),
        ("NI No: AB 12 34 56 C", "gb.nino", "AB123456C"),
        ("N.I. No. AB123456C", "gb.nino", "AB123456C"),
        ("National Insurance No. AB123456C", "gb.nino", "AB123456C"),
        ("NI number: AB123456C", "gb.nino", "AB123456C"),
        ("National insurance number (NINO): ab123456c", "gb.nino", "AB123456C"),
        ("NINo AB 123456 C", "gb.nino", "AB123456C"),
        ("NHS number: 717 304 7234", "gb.nhs", "7173047234"),
        ("NHS No. 7173047234", "gb.nhs", "7173047234"),
        ("NHS: 717-304-7234", "gb.nhs", "7173047234"),
        ("EORI number: GB824504000000", "gb.eori", "GB824504000000"),
        ("EORI No GB 824504000000", "gb.eori", "GB824504000000"),
        ("EORI: XI824504000000", "gb.eori", "XI824504000000"),
        ("PAYE Reference: 475/KA20816", "gb.paye", "475/KA20816"),
        ("PAYE ref 475/KA20816", "gb.paye", "475/KA20816"),
        ("Employer's PAYE reference number 475/KA20816", "gb.paye", "475/KA20816"),
        ("Employer PAYE ref: 475/KA20816", "gb.paye", "475/KA20816"),
        ("Tax office reference 475/KA20816", "gb.paye", "475/KA20816"),
        ("Accounts Office Ref: 475PB00123456", "gb.accounts_office", "475PB00123456"),
        ("UPRN: 100023336956", "gb.uprn", "100023336956"),
        ("UPRN 10033544614", "gb.uprn", "10033544614"),
        ("Unique Property Reference Number: 100023336956", "gb.uprn", "100023336956"),
        ("D-U-N-S Number: 21-123-4567", "duns", "211234567"),
        ("DUNS: 211234567", "duns", "211234567"),
        ("DUNS No. 211234567", "duns", "211234567"),
        ("D-U-N-S® Number 211234567", "duns", "211234567"),
        ("SEDOL: B0YBKJ7", "gb.sedol", "B0YBKJ7"),
        ("SEDOL code B0YBKJ7", "gb.sedol", "B0YBKJ7"),
        ("SIC code: 62020", "gb.sic", "62020"),
        ("SIC: 62020 - Information technology consultancy", "gb.sic", "62020"),
        ("Nature of business (SIC): 62020", "gb.sic", "62020"),
        ("UK Patent No. GB2452221", "gb.patent", "GB2452221"),
        ("GB patent 2452221", "gb.patent", "GB2452221"),
        ("UK Patent Number 2452221", "gb.patent", "GB2452221"),
        ("UK patent GB 2 452 221 B", "gb.patent", "GB2452221B"),
        ("Patent application number GB2114873.6", "gb.patent", "GB2114873.6"),
        ("UK patent application no. 2114873.6", "gb.patent", "GB2114873.6"),
        ("UK trade mark no. UK00003518276", "gb.trade_mark", "UK00003518276"),
        ("UK registered trade mark number 3518276", "gb.trade_mark", "UK00003518276"),
        ("trade mark registration no. UK3518276", "gb.trade_mark", "UK00003518276"),
        ("UK Trade Mark Registration No. 2418836", "gb.trade_mark", "UK00002418836"),
        ("registered trade mark (UK No. 2418836)", "gb.trade_mark", "UK00002418836"),
        ("Driving licence number: HOLLO758143J99KD", "gb.driver", "HOLLO758143J99KD"),
        ("Driver No. HOLLO 758143 J99KD", "gb.driver", "HOLLO758143J99KD"),
        ("Licence no: HOLLO758143J99KD", "gb.driver", "HOLLO758143J99KD"),
        ("UPN: H801200001001", "gb.upn", "H801200001001"),
        ("CHI number: 0101701234", "gb.chi", "0101701234"),
        ("H&C No 351 115 0035", "gb.hsc", "3511150035"),
        ("Health and Care Number: 351 115 0035", "gb.hsc", "3511150035"),
    ],
)
def test_caption(text: str, scheme: str, value: str) -> None:
    assert numbers(text) == [(scheme, value)]


def test_columns_of_a_table() -> None:
    text = (
        "| Client | Type | Ref on register |\n| --- | --- | --- |\n"
        "| St Brannoc's | Unincorporated charity | 216804 |\n| Lomond | SCIO | SC048839 |\n"
        "| Teifi | Bakery | 8127 |\n\n"
        "Name | Company No. | VAT\nAcme | 04512877 | GB 824 5040 00\n"
    )
    assert numbers(text) == [
        ("gb.charity", "216804"),
        ("gb.charity", "SC048839"),
        ("gb.company", "04512877"),
        ("gb.vat", "GB824504000"),
    ]


def test_shapes_need_their_scheme_in_the_document() -> None:
    assert numbers("NHS number 717 304 7234. The letter gives the number as 717 304 7243.") == [
        ("gb.nhs", "7173047234"),
        ("gb.nhs", "7173047243"),
    ]
    assert numbers("NHS number withheld. Phone number: 717 304 7243.") == []
    assert numbers("The part number is ZB318825.") == []
    assert numbers("exempt from the ICO fee; the registration is ZB318825.") == [
        ("gb.ico", "ZB318825")
    ]
