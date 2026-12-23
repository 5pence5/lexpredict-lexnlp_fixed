"""Tests for the choice between American and British documents."""

from __future__ import annotations

import time

import pytest

from lexnext.packs.homeland import home

CASES = [
    ("This Agreement is governed by the laws of England and Wales. FOIA applies.", "gb"),
    ("This Deed shall be construed in accordance with English law.", "gb"),
    ("This Contract is governed by and construed under Scots law.", "gb"),
    ("Governing law: the law of Northern Ireland.", "gb"),
    ("governed by the internal laws of the State of Delaware, without regard to conflicts", "us"),
    ("GOVERNED BY THE LAWS OF THE STATE OF NEW YORK", "us"),
    ("This Note is governed by New York law. The Issuer is a company in England.", "us"),
    # The governing law outweighs any number of other signs.
    (
        "The United States, the United States, the SEC and New York. Governed by English law.",
        "gb",
    ),
    ("England, Scotland, Wales, the UK. Governed by the laws of the State of Texas.", "us"),
    # No clause: the words decide.
    ("The Company may seek confidential treatment under FOIA from the SEC.", "us"),
    ("See 5 U.S.C. 552 and 17 C.F.R. 200.80 on the Freedom of Information Act.", "us"),
    ("Smith v. Jones, 123 F.3d 456, applied the Copyright Act.", "us"),
    ("as filed on Form 10-K, subject to the Copyright Act", "us"),
    ("the Securities Exchange Act of 1934 and the Freedom of Information Act", "us"),
    ("The Council holds the data under the Data Protection Act 2018 and FOIA.", "gb"),
    ("The fee is \u00a35,000. FOIA applies.", "gb"),
    # Nothing to go by, both, or a third country.
    ("Requests under FOIA shall be passed on within five days.", None),
    ("offices in the United Kingdom and the United States", None),
    ("This Agreement is governed by the laws of Ireland.", None),
    ("governed by the laws of the Northern Territory. Petroleum Act 1984. England.", None),
    ("governed by the laws of the Republic of Ireland. The UK and England.", None),
    ("English law governs Part A and governed by New York law is Part B", None),
    ("", None),
    ("un document sans pays " * 300 + "UK", None),
]


@pytest.mark.parametrize(("text", "expected"), CASES)
def test_home(text: str, expected: str | None) -> None:
    assert home(text) == expected


@pytest.mark.parametrize("piece", [" ", "governed by ", "laws of the ", "law and ", "New ", "Act "])
def test_long_repeats_stay_fast(piece: str) -> None:
    start = time.perf_counter()
    home(piece * 100_000)
    assert time.perf_counter() - start < 3
