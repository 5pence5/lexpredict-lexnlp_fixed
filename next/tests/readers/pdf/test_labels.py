"""Clause numbering from lines of text alone."""

from __future__ import annotations

import pytest

from lexnext.readers.pdf._labels import Hint, decode, readings, roman


def fulls(*lines: str, scanned: bool = False, heading: bool = False) -> list[str]:
    hints = [Hint(t, starts=0.9, scanned=scanned, heading=heading) for t in lines]
    return [f.full for f in decode(hints)]


@pytest.mark.parametrize(("text", "value"), [("iv", 4), ("XL", 40), ("iiii", None), ("abc", None)])
def test_roman(text: str, value: int | None) -> None:
    assert roman(text) == value


def test_nesting() -> None:
    assert fulls(
        "1. Definitions",
        "1.1 In this Agreement:",
        "(a) first;",
        "(b) second, being:",
        "(i) one; and",
        "(ii) two.",
        "(c) third.",
        "1.2 Headings are ignored.",
        "2. Term",
    ) == ["1", "1.1", "1.1(a)", "1.1(b)", "1.1(b)(i)", "1.1(b)(ii)", "1.1(c)", "1.2", "2"]


def test_letter_i_after_h_is_a_letter() -> None:
    lines = [f"({c}) item {c};" for c in "abcdefghij"]
    assert fulls("1. List", *lines) == ["1", *(f"1({c})" for c in "abcdefghij")]


def test_roman_i_opens_a_list() -> None:
    assert fulls("1. List", "(h) eight:", "(i) one;", "(ii) two;")[-1].endswith("(i)(ii)") is False


def test_numbering_starts_again_in_a_schedule() -> None:
    found = decode(
        [
            Hint("1. Term", starts=1),
            Hint("2. Fees", starts=1),
            Hint("Schedule 1", starts=1, heading=True),
            Hint("1. Services", starts=1),
            Hint("2. Prices", starts=1),
        ]
    )
    assert len(found) == 5
    assert [f.parent for f in found] == [None, None, None, 2, 2]


def test_article_holds_decimals() -> None:
    found = decode(
        [
            Hint("ARTICLE IV", starts=1, heading=True),
            Hint("4.1 Payment. The Buyer shall pay.", starts=1),
            Hint("4.2 Interest. Late sums bear interest.", starts=1),
        ]
    )
    assert [f.parent for f in found] == [None, 0, 0]


def test_prose_is_not_a_label() -> None:
    hints = [
        Hint("1. The Seller shall pay the sum named in clause", starts=1),
        Hint("7. of the Order, and no later than", starts=0.05),
        Hint("30 days after delivery.", starts=0.05),
        Hint("2. The Buyer shall accept.", starts=1),
    ]
    assert [f.full for f in decode(hints)] == ["1", "2"]


def test_scan_misreads_are_repaired() -> None:
    lines = ["1.1 First.", "l.2 Second.", "1.3 Third."]
    assert fulls("1. Terms", *lines, scanned=True) == ["1", "1.1", "1.2", "1.3"]


def test_misreads_are_not_repaired_in_digital_text() -> None:
    assert "1.2" not in fulls("1. Terms", "1.1 First.", "l.2 Second.")


def test_every_reading_has_an_end_inside_the_line() -> None:
    for text in ["(a)(i) x", "1.2(b) x", "Section 4. x", "IV. X", "a) x", "Schedule 2 - Fees", "1"]:
        found = readings(text)
        assert found
        assert all(0 < r.end <= len(text) for r in found)


def test_long_documents_stay_fast() -> None:
    lines = [Hint(f"{i // 40 + 1}.{i % 40 + 1} Some words here.", starts=0.9) for i in range(4000)]
    assert len(decode(lines)) == 4000


def test_no_lines() -> None:
    assert decode([]) == []
