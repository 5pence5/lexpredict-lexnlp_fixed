# ruff: noqa: RUF001
"""Cases that an adversarial review of the pack got wrong at first."""

import pytest

from .only import extract


def found(text: str) -> list[str]:
    ids = []
    for item in extract(text, locale="en", kinds=["citation", "identifier"]):
        value = item.value
        ids.append(getattr(value, "id", None) or getattr(value, "value", None) or "?")
    return ids


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the Securities Act of 1933, section 5 of the Securities Act", []),
        ("the Companies Act 1981 of Bermuda. Section 5 of the Companies Act.", []),
        ("the Supreme Court of Ohio and the High Court of Singapore", []),
        ("the patient had a CAT scan in England", []),
        ("In 2017 UT 12 students enrolled", []),
        ("installed in (2015) Cat 6 cable", []),
        ("a Delaware corporation (company number 5551234)", []),
        ("registered in Jersey with company number 123456", []),
        ("incorporated in England and Wales with 10000 ordinary shares", []),
        ("Floating Rate Notes (FRN) 1500000", []),
        ("CPR and first aid training under CPR", []),
        ("incorporated in Scotland (company number 123456)", ["SC123456"]),
        ("Registered in Northern Ireland number 12345", ["NI012345"]),
        ("company number 1234567, 7654321", ["01234567", "07654321"]),
        ("registered charity 202918 and in Scotland SC039042", ["202918", "SC039042"]),
        ("[2021] UKFTT 00123 (TC)", ["ukncn:ukftt/tc/2021/123"]),
        ("[2000] EWHC Admin 413", ["ukncn:ewhc/admin/2000/413"]),
        ("[2003] UKPC D1", ["ukncn:ukpc/devolution/2003/d1"]),
        ("UKEAT/0123/19/BA", ["ukncn:ukeat/2019/0123"]),
        ("(1604) 5 Co Rep 91a", ["ukrep:co-rep/5/91a"]),
        ("s 994 CA 2006", ["ukleg:ukpga/2006/46/section/994"]),
        (
            "The Children Act 1989 applies. See s 31 CA 1989.",
            ["ukleg:ukpga/1989/41", "ukleg:ukpga/1989/41/section/31"],
        ),
        (
            "the Employment Rights Act 1996. s 98(4) ERA and s 6 HRA",
            ["ukleg:ukpga/1996/18", "ukleg:ukpga/1996/18/section/98/4"],
        ),
        (
            "Renters’ Rights Act 2025 s 1; Renters' Rights Act 2025",
            ["ukleg:ukpga/2025/26/section/1", "ukleg:ukpga/2025/26"],
        ),
        (
            "Finance Act 2003, Sch 4, para 3(2)",
            ["ukleg:ukpga/2003/14/schedule/4/paragraph/3/2"],
        ),
        ("IN THE HIGH COURT OF JUSTICE\nEngland", ["ukcourt:high-court"]),
        ("Statutory Instruments 2016 No. 12 (W. 5)", ["ukleg:wsi/2016/12"]),
        ("the Contract (Right of Third Parties) Act 1999", ["ukleg:ukpga/1999/31"]),
        (
            "The Procurement Act 2023 and FOIA apply.",
            ["ukleg:ukpga/2023/54", "ukleg:ukpga/2000/36"],
        ),
        ("FOIA exemption 4, 5 U.S.C. 552, and the Procurement Act 2023", ["ukleg:ukpga/2023/54"]),
        ("a FOIA request", []),
        ("the CPR Agreement and the CPR Administrator, Delaware", []),
        ("the CPR Agreement, London, England", []),
        ("subject to FSMA food rules in Ohio", []),
        ("TUPE applies", ["ukleg:uksi/2006/246"]),
        ("Practice Direction 57AC to the CPR", ["ukpd:cpr/57ac", "ukleg:uksi/1998/3132"]),
        (
            "Rules of the Court of Judicature (Northern Ireland) 1980",
            ["ukleg:nisr/1980/346"],
        ),
        (
            "This contract: Working Time Regulations 1998. See regulation 5 and section 9.",
            ["ukleg:uksi/1998/1833", "ukleg:uksi/1998/1833/regulation/5"],
        ),
        ("Supreme Court Act 1981, s 37", ["ukleg:ukpga/1981/54/section/37"]),
    ],
)
def test_review_case(text: str, expected: list[str]) -> None:
    assert found(text) == expected


def test_the_name_of_a_case_stops_at_the_sentence() -> None:
    text = "Smith J said in Jones v Kaney that experts are liable: [2011] UKSC 13."
    (only,) = extract(text, locale="en", kinds=["citation.case"])
    assert only.value.title is None
