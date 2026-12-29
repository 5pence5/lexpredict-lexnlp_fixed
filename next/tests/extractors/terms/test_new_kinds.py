# ruff: noqa: E501  # the examples read best on one line
"""Codes, titles and signatures around defined terms and clauses. The texts are invented."""

from __future__ import annotations

from typing import Any

import pytest

import lexnext


def _all(text: str, kind: str) -> list[Any]:
    return list(lexnext.extract(text, locale="en", kinds=[kind]).extractions)


def test_codes_of_stations_are_no_terms() -> None:
    text = (
        "1. The Trader shall repair these stations: Eastmere Central (EM); Marlow Bridge (MB); "
        "Port Hill (PH)."
    )
    assert _all(text, "term.definition") == []


def test_names_in_a_list_that_have_their_letters_stay_terms() -> None:
    text = "It works with the Rural Water Board (RWB), Marlow Harbour Office (MHO) and others."
    assert [e.text for e in _all(text, "term.definition")] == ["RWB", "MHO"]


def test_the_letter_of_an_annex_is_no_term() -> None:
    assert _all('Annex "B" is a map of the site.', "term.definition") == []


@pytest.mark.parametrize(
    ("text", "meaning"),
    [
        (
            "Printed copy 41\nROWING LAKE AGREEMENT\nRates Table\n"
            "Yearly Lake Charge (YLC) for boats 12 dollars",
            "Yearly Lake Charge (YLC)",
        ),
        (
            "The work is overseen by the people of the Eastmere\nRowing Club (ERC) at all times.",
            "The work is overseen by the people of the Eastmere\nRowing Club (ERC)",
        ),
    ],
)
def test_a_meaning_leaves_out_titles(text: str, meaning: str) -> None:
    (found,) = _all(text, "term.definition")
    assert [text[p.start : p.end] for p in found.parts if p.role == "meaning"] == [meaning]


@pytest.mark.parametrize(
    ("text", "ends"),
    [
        (
            "7. Secrets\nThe Supplier shall keep the information secret from:\n(a) staff;\n"
            "(b) advisers.\nSigned by the parties\nGeneral price list\nBoats 20 dollars",
            "(b) advisers.",
        ),
        (
            "1. Pay\nThe Buyer shall pay.\n2. Law\nThe law of Lomaria applies.\n\n"
            "IN WITNESS WHEREOF the parties have signed.\nBy: ____",
            "applies.",
        ),
        (
            "1. Pay\nThe Buyer shall pay.\n2. Signatures\n\nSigned by the Buyer: ____",
            "Signed by the Buyer: ____",
        ),
        (
            "1. Pay\nThe Buyer shall pay.\n2. Form\nA notice must be\nsigned by the Buyer.",
            "signed by the Buyer.",
        ),
    ],
)
def test_the_last_clause_ends_before_the_signatures(text: str, ends: str) -> None:
    assert _all(text, "clause.numbered")[-1].text.endswith(ends)


@pytest.mark.parametrize(
    ("text", "title"),
    [
        (
            "LOAN NUMBER 41 LM\nLOAN AGREEMENT\nAGREEMENT, dated May 3, 2031, between A and B.",
            "LOAN AGREEMENT",
        ),
        ("MULTIPLE BOAT\nRENTAL AGREEMENT\nbetween A Ltd and B Ltd", "MULTIPLE BOAT\nRENTAL AGREEMENT"),
        ("AMENDMENT NUMBER 2\nTO SUPPLY AGREEMENT\nbetween A and B", "AMENDMENT NUMBER 2\nTO SUPPLY AGREEMENT"),
    ],
)  # fmt: skip
def test_title_lines(text: str, title: str) -> None:
    assert [e.text for e in _all(text, "contract.title")] == [title]
