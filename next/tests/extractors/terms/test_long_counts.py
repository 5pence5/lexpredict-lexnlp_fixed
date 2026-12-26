"""The outline and the references should follow the same numbered provisions."""

from __future__ import annotations

import pytest

from lexnext import Document
from lexnext.extractors.terms import analyze
from lexnext.structure import outline


def labels(text):
    return [b.label.full for b in outline(Document(text)).blocks if b.label]


@pytest.mark.parametrize(
    ("prefix", "start", "end", "dot"),
    [
        ("", 58, 65, "."),
        ("", 998, 1003, "."),
        ("Section ", 998, 1003, "."),
        ("Clause ", 3150, 3156, ""),
        ("", 1, 63, ""),
        ("", 1, 1003, "."),
    ],
)
def test_counts_and_their_targets(prefix, start, end, dot):
    numbers = [str(i) for i in range(start, end + 1)]
    text = "\n".join(f"{prefix}{n}{dot} Buyer shall pay £500." for n in numbers)
    text += f"\nSee Section {end - 1}."
    assert labels(text) == numbers
    result = analyze(text)
    assert [c.full for c in result.clauses] == numbers
    (ref,) = result.references
    assert ref.targets == (result.clauses[-2].id,)
    assert ref.status == "resolved"


def test_a_subsection_can_continue_a_long_count():
    text = "1. Fees.\n1.998 Orders.\n1.999 Delivery.\n1.1000 Payment.\nSee Section 1.1000."
    expected = ["1", "1.998", "1.999", "1.1000"]
    assert labels(text) == expected
    result = analyze(text)
    assert [c.full for c in result.clauses] == expected
    assert result.references[0].targets == (result.clauses[-1].id,)
    assert {c.parent for c in result.clauses[1:]} == {result.clauses[0].id}


@pytest.mark.parametrize(
    "text",
    [
        "2023. Expenses recorded.\n2024. Expenses recorded.",
        "2025 Fees paid: £500\n2026 Fees paid: £600",
        "2025.01.01 Fees paid.\n2025.01.02 Fees paid.",
        "31.12.2025 A deposit was paid.\n31.12.2026 A refund fell due.",
        "1.2025 Invoices.\n1.2026 Invoices.",
        "101 Annual Report\n102 Annual Report\n103 Annual Report",
        "Section 101 of the Act applies.\nSection 102 of the Act applies.",
        "§ 457.139 Tomatoes are insured.\n§ 457.140 Tomatoes are sold.",
        "Section 1300. Application.\nSee Section 1301 of the Act.",
    ],
)
def test_dates_pages_and_legal_citations_do_not_start_a_count(text):
    assert not labels(text)
    assert not analyze(text).clauses


def test_a_wrapped_schedule_number_does_not_replace_the_parent():
    text = (
        "1. Records.\n1.1 The accounts shall include:\n\n"
        "1.1.1 records required under this Schedule\r\n\r\n1.1;\n\n"
        "1.1.2 supporting notes; and\n\n1.1.3 quarterly statements.\n\n"
        "1.2 Timetable. Send them monthly."
    )
    expected = ["1", "1.1", "1.1.1", "1.1.2", "1.1.3", "1.2"]
    assert labels(text) == expected
    result = analyze(text)
    assert [c.full for c in result.clauses] == expected
    assert {c.parent for c in result.clauses[2:5]} == {result.clauses[1].id}
    (ref,) = result.references
    assert ref.keyword == "schedule"
    assert ref.label == "Schedule 1.1"
    assert text[ref.start : ref.end] == "1.1"
    assert not any(f.kind == "duplicate_number" for f in result.findings)
