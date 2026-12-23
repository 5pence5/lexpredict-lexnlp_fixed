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


def test_lettered_decimals() -> None:
    found = decode(
        [
            Hint("PART C - SERVICES", starts=1, heading=True),
            Hint("C1. SUPPLY", starts=1, heading=True),
            Hint("C1.1 The Contractor shall supply the Services.", starts=1),
            Hint("C1.2 In doing so it shall:", starts=1),
            Hint("C1.2.1 take care; and", starts=1),
            Hint("PART D - GOODS", starts=1, heading=True),
            Hint("D1. QUALITY", starts=1, heading=True),
        ]
    )
    assert [f.full for f in found][1:5] == ["C1", "C1.1", "C1.2", "C1.2.1"]
    assert [f.parent for f in found] == [None, 0, 1, 1, 3, None, 5]


def test_roman_number_and_dash() -> None:
    lines = [
        "IV - INDEMNITY",
        "4.1 LEO shall indemnify GALEN.",
        "V - SECRECY",
        "5.1 It is secret.",
    ]
    assert fulls(*lines) == ["IV", "4.1", "V", "5.1"]


def test_numbers_do_not_go_inside_the_list_of_parties() -> None:
    lines = ["(1) Alpha Limited; and", "(2) Beta Limited.", "1. The Supplier shall deliver."]
    assert fulls(*lines) == ["(1)", "(2)", "1"]


def test_attachment_label_is_written_one_way() -> None:
    assert fulls("SCHEDULE 1", "1. Fees", heading=True) == ["Schedule 1", "1"]


def test_filing_stamp_is_not_an_exhibit() -> None:
    assert fulls("EXHIBIT 10.21", "1. Term") == ["1"]


def test_inner_list_with_the_same_signs() -> None:
    found = decode(
        [
            Hint("9. Pay", starts=1, heading=True),
            Hint("The certificates are:", starts=1),
            Hint("1. the first;", starts=1, x=5, introduced=True),
            Hint("2. the second.", starts=1, x=5),
            Hint("10. Expenses", starts=1, heading=True),
        ]
    )
    assert [f.full for f in found] == ["9", "9.1", "9.2", "10"]


def test_no_lines() -> None:
    assert decode([]) == []
