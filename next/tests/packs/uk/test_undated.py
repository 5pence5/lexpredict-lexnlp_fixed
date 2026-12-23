# ruff: noqa: E501
"""Tests for laws named without their year, and for names shared with the United States."""

from __future__ import annotations

import pytest

from .only import extract

LAW = "This Agreement is governed by the laws of England and Wales. "


def found(text: str) -> list[tuple[str, str | None, int]]:
    items = extract(text, locale="en", kinds=["citation.legislation"])
    return [(i.text, i.value.id, len(i.value.candidates)) for i in items]


FOI = "ukleg:ukpga/2000/36"

CASES = [
    (
        LAW + "the Freedom of Information Act and FOIA",
        [("Freedom of Information Act", FOI, 0), ("FOIA", FOI, 0)],
    ),
    (LAW + "the Data Protection Act", [("Data Protection Act", None, 3)]),
    (LAW + "section 6 of the Human Rights Act", [("section 6 of the Human Rights Act", "ukleg:ukpga/1998/42/section/6", 0)]),
    (LAW + "an offence under the Bribery Act", [("Bribery Act", "ukleg:ukpga/2010/23", 0)]),
    (LAW + "the Working Time Regulations", [("Working Time Regulations", "ukleg:uksi/1998/1833", 0)]),
    # The law that governs decides, not the places that happen to be named.
    ("Governed by the laws of the State of New York. The UK office. FOIA. The Copyright Act.", []),
    (LAW + "the Freedom of Information Act, 5 U.S.C. 552", []),
    ("Requests under the Freedom of Information Act or FOIA are passed on.", []),
    # Defined by the document, or another country's.
    (LAW + '"Pipelines Act" has the meaning in Schedule 1. The Pipelines Act applies.', []),
    (LAW + "the Companies Act 1981 of Bermuda and the Companies Act", []),
]  # fmt: skip


@pytest.mark.parametrize(("text", "expected"), CASES)
def test_without_year(text: str, expected: list[tuple[str, str | None, int]]) -> None:
    assert found(text) == expected


def test_american_citation_is_not_the_british_act() -> None:
    text = (
        "The Freedom of Information Act 2000 applies here and, in the United States, "
        "the Freedom of Information Act, 5 U.S.C. § 552."
    )
    assert [t for t, _, _ in found(text)] == ["Freedom of Information Act 2000"]


def test_order_named_after_an_act_is_not_the_act() -> None:
    text = "article 61 of the Financial Services and Markets Act 2000 (Imaginary Things) Order 2001"
    assert all(i != "ukleg:ukpga/2000/8/article/61" for _, i, _ in found(text))


def names(text: str) -> list[tuple[str, str | None]]:
    return [(text, law) for text, law, _ in found(text)]


def test_definitions_without_quotation_marks() -> None:
    text = (
        "HRA means the Human Rights Act 1998;\n\n"
        "1954 Act means the Landlord and Tenant Act 1954;\n\nThe HRA and the 1954 Act apply."
    )
    laws = [law for _, law in names(text)]
    assert laws.count("ukleg:ukpga/1998/42") == 3
    assert laws.count("ukleg:ukpga/Eliz2/2-3/56") == 3


def test_a_name_for_several_laws_is_not_the_first_of_them() -> None:
    text = '"Information Acts" means the Freedom of Information Act 2000 and others. The Information Acts apply.'
    assert names(text) == [("Freedom of Information Act 2000", FOI)]


def test_environmental_information() -> None:
    assert names(LAW + "FOIA and the EIRs") == [("FOIA", FOI), ("EIRs", "ukleg:uksi/2004/3391")]
    assert names(LAW + "the EIR is 5%") == []


def test_slip_in_the_title_of_regulations() -> None:
    text = "The Contract for Difference (Standard Terms) Regulations 2014"
    assert [law for _, law in names(text)] == ["ukleg:uksi/2014/2012"]


def test_lines_with_a_deep_indent() -> None:
    text = "under section 1\n              of the Companies\n              Act 2006     and more"
    (law,) = extract(text, locale="en", kinds=["citation.legislation"])
    assert law.value.id == "ukleg:ukpga/2006/46/section/1"
    assert text[law.start : law.end] == law.text
    assert law.text.startswith("section 1\n")
    assert law.text.endswith("Act 2006")
