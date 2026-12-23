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
