# SPDX-License-Identifier: MIT
"""Amendments that only show their changes in a copy, struck out and underlined."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from lexnext.inforce import Version, read_history
from tests.readers.word import build

CONTRACT = """SUPPLY AGREEMENT

This Supply Agreement (the "Agreement") is made on 10 January 2022 between Northmill Bakery LLC \
(the "Buyer") and Hartley Flour Inc. (the "Supplier").

1. Price

1.1 The Buyer shall pay $50 for each crate of flour that it orders from the Supplier.

1.2 The Buyer shall pay each invoice within 30 days of receiving it.

2. Delivery

2.1 The Supplier shall deliver 100 crates each week to the bakery at Mill Lane.

2.2 The Supplier shall insure the crates until the Buyer has signed for them.

3. Term

3.1 This Agreement ends on 31 December 2024 unless the parties agree in writing to extend it.
"""
LETTER = """FIRST AMENDMENT TO SUPPLY AGREEMENT

This First Amendment is made as of March 1, 2023 between Northmill Bakery LLC and Hartley Flour \
Inc. and amends the Supply Agreement dated January 10, 2022 (the "Agreement").

1. Amendment. The Agreement is hereby amended to delete the stricken text (shown as [stricken \
text]) and to add the double-underlined text (shown as {double-underlined text}) as set forth in \
the pages of the Agreement attached as Exhibit A hereto.

2. Governing law. This First Amendment is governed by the laws of the State of New York.

IN WITNESS WHEREOF, the parties have signed this First Amendment.

EXHIBIT A

"""
CHANGES = (
    ("$50", "[$50]{$54}"),
    ("within 30 days", "within [30]{45} days"),
    ("to the bakery at Mill Lane", "to the bakery[ at Mill Lane]"),
    ("signed for them.", "signed for them{, and shall give the Buyer proof of it}."),
)
MARK = re.compile(r"(\[[^\]]*\]|\{[^}]*\})")


def copy_of(contract: str) -> str:
    for old, new in CHANGES:
        contract = contract.replace(old, new)
    return contract


def settled(contract: str) -> str:
    """The wording that the marks lead to."""
    return MARK.sub(lambda m: m[0][1:-1] if m[0][0] == "{" else "", copy_of(contract))


def as_html(text: str, folder: Path) -> Path:
    looks = {
        "[": "<strike>{}</strike>",
        "{": '<u style="border-bottom:1pt double">{}</u>',
    }
    body = MARK.sub(lambda m: looks[m[0][0]].format(m[0][1:-1]), text)
    file = folder / "amendment-1.html"
    file.write_text("".join(f"<p>{p}</p>\n" for p in body.split("\n\n")), encoding="utf-8")
    return file


def as_docx(text: str, folder: Path) -> Path:
    looks = {"[": "<w:strike/>", "{": '<w:u w:val="double"/>'}

    def paragraph(words: str) -> str:
        parts = (p for p in MARK.split(words) if p)
        return build.para(
            "".join(
                build.run(p[1:-1], looks[p[0]]) if p[0] in looks else build.run(p) for p in parts
            )
        )

    file = folder / "amendment-1.docx"
    file.write_bytes(build.docx(*(paragraph(p.strip()) for p in text.split("\n\n"))))
    return file


def words(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture(params=[as_html, as_docx])
def version(request: pytest.FixtureRequest, tmp_path: Path) -> Version:
    file: Path = request.param(LETTER + copy_of(CONTRACT), tmp_path)
    return read_history(CONTRACT, [file]).on()


def test_the_marked_changes_are_made(version: Version) -> None:
    assert words(version.text) == words(settled(CONTRACT))
    assert not version.unclear


def test_each_change_is_traced_to_the_copy(version: Version) -> None:
    assert len(version.changes) == len(CHANGES)
    at = version.text.index("$54")
    source = version.source(at, at + 3)
    assert "amendment-1" in str(source)


def test_before_the_amendment_the_contract_is_as_it_was(tmp_path: Path) -> None:
    file = as_html(LETTER + copy_of(CONTRACT), tmp_path)
    assert read_history(CONTRACT, [file]).on("2022-06-30").text == CONTRACT


def test_a_change_with_no_clear_place_is_listed(tmp_path: Path) -> None:
    line = "\n\nThe Supplier shall keep a record of each delivery for five years after it.\n"
    twice = f"{CONTRACT}\n\n4. Records{line}\n\n5. Samples{line}"
    copy = copy_of(CONTRACT) + line.replace("five", "[five]{six}")
    version = read_history(twice, [as_html(LETTER + copy, tmp_path)]).on()
    assert "for six years" not in version.text
    assert any("“five”" in p.reason for p in version.unclear)
    assert "$54" in version.text


def test_a_copy_of_another_contract_is_refused(tmp_path: Path) -> None:
    other = "\n\n".join(
        f"{n}. The {{new}} Tenant of house {n} may [not] keep {n} dogs and paint its {n} doors."
        for n in range(1, 9)
    )
    version = read_history(CONTRACT, [as_html(LETTER + other, tmp_path)]).on()
    assert version.text == CONTRACT
    assert version.unclear


def test_struck_words_in_the_contract_itself_are_left_out(tmp_path: Path) -> None:
    file = as_html(CONTRACT.replace("each week", "each [day]{week}"), tmp_path)
    history = read_history(file, [])
    assert "100 crates each week" in words(history.on().text)
    assert any("struck out" in w for w in history.warnings)
