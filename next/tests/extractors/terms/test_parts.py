# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001, E501
"""References to parts that have a name and no number, in invented contracts."""

from __future__ import annotations

import pytest

from lexnext.extractors.terms.analysis import analyze


def pointed(text: str) -> list[tuple[str, str]]:
    """The words of each reference and the start of what it points at."""
    found = analyze(text)
    by_id = {c.id: c for c in found.clauses}
    return [
        (text[r.start : r.end], text[by_id[t].start :][:20].split("\n", maxsplit=1)[0])
        for r in found.references
        for t in r.targets
    ]


HEAD = "Hire of the Hall\n\nThis is made between the Parish and the Hirer.\n\n"


@pytest.mark.parametrize(
    ("cites", "title", "words"),
    [
        ("The Parish works to the Terms of Reference.", "Terms of Reference", "Terms of Reference"),
        ("The dates are in Table 2.", "Table 2: Dates of hire", "Table 2"),
        ("Read the attached terms and conditions.", "Terms and conditions of hire", ""),
        ("See the section headed “Payment”.", "Payment", "Payment"),
        ("The ‘General information’ details above name it.", "General information", ""),
        ("The work is set out in the SOW.", "STATEMENT OF WORK", "SOW"),
        ("Fees are set out in Ways to Pay.", "Ways to Pay", "Ways to Pay"),
        ("The Hirer is named in the Details.", "Details", "Details"),
    ],
)
def test_a_title_is_the_target(cites: str, title: str, words: str) -> None:
    text = f"{HEAD}{cites}\n\n{title}\n\nThe hall is open on each day of the week.\n"
    ((cited, target),) = pointed(text)
    assert title.startswith(target)
    assert words in cited


@pytest.mark.parametrize(
    "cites",
    [
        "The Hirer follows the Terms of Reference of the Council.",
        "The Hirer files Form 10-Q each year.",
        "The terms of reference are for the Parish to write.",
        "The price is in Table 7.",
        "Words have the meaning given in the Credit Agreement.",
    ],
)
def test_other_documents_and_ordinary_words(cites: str) -> None:
    title = "Credit Agreement\n\nTable 2: Dates\n\nForm 10\n\n"
    title += "Terms of Reference\n\n" if "Council" in cites else ""
    assert pointed(f"{HEAD}{cites}\n\n{title}The hall is open on each day.\n") == []


def test_no_clause_is_added_unless_it_is_cited() -> None:
    text = f"{HEAD}Payment\n\nThe Hirer pays ten pounds.\n\nTable 1: Fees\n\nTen pounds.\n"
    assert analyze(text).clauses == ()


def test_the_part_ends_at_the_next_title() -> None:
    text = f"{HEAD}See the section headed “Payment”.\n\nPayment\n\nTen pounds.\n\nKeys\n\nAsk us.\n"
    (part,) = analyze(text).clauses
    assert text[part.start : part.end].strip() == "Payment\n\nTen pounds."
    assert (part.kind, part.full) == ("part", "Payment")


@pytest.mark.parametrize(
    "text",
    [
        f"{HEAD}It is kept to the Specification.\n\n‘Specification’\n\n‘Specification’ means a list.\n",
        f"{HEAD}Rent is set out in the Commitment Schedule.\n\nCommitment Schedule\nSchedule 4.04 - Notes\n",
        f"{HEAD}The aims are set out in the Parish Council’s plan.\n\nParish Council\n\nIt is here.\n",
        "Hire of the Hall\n\nThe aims set out in the Hire of the Hall are kept by all of us.\n",
    ],
)
def test_a_defined_word_a_list_and_the_contracts_own_title(text: str) -> None:
    assert pointed(text) == []


@pytest.mark.parametrize("first", ["1. FEES", "1. The hall is open"])
def test_a_part_covers_the_numbered_terms_under_its_title(first: str) -> None:
    text = (
        f"{HEAD}Read the attached terms and conditions.\n\nTERMS AND CONDITIONS\n{first}\n"
        "The Hirer pays.\n2. CARE\nThe Hirer sweeps.\n\nSIGNATURES\nThe Parish signs.\n"
    )
    (part,) = [c for c in analyze(text).clauses if c.kind == "part"]
    assert text[part.start : part.end].startswith("TERMS AND CONDITIONS")
    assert text[part.end :].startswith("SIGNATURES")


def test_a_part_stops_before_the_number_of_the_next_clause() -> None:
    text = f"{HEAD}See Table 1.\n\nTABLE 1\nTen pounds a day.\n4. CARE\nThe Hirer sweeps.\n"
    (part,) = [c for c in analyze(text).clauses if c.kind == "part"]
    assert text[part.end :].startswith("4. CARE")
