"""When a term states two dates, the first starts it and the second ends it."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

import lexnext
from lexnext.extractors.deadlines.timeline import timeline

NOTICE = " File 15 days before the end of the initial term."


@pytest.mark.parametrize(
    ("period", "trigger", "written", "expected"),
    [
        (
            "12 weeks from February 8, 2018 to May 3, 2018",
            "February 8, 2018",
            "May 3, 2018",
            date(2018, 5, 3),
        ),
        (
            "12 months from July 1, 2026 to June 30, 2027",
            "July 1, 2026",
            "June 30, 2027",
            date(2027, 6, 30),
        ),
        (
            "2 months from the Effective Date on May 4, 2026 ending July 3, 2026",
            "the Effective Date on May 4, 2026",
            "July 3, 2026",
            date(2026, 7, 3),
        ),
        (
            "12 months from 1 June 2020 and expiring 31 May 2021",
            "1 June 2020",
            "31 May 2021",
            date(2021, 5, 31),
        ),
        (
            "30 days from and including July 1, 2026 through July 30, 2026",
            "July 1, 2026",
            "July 30, 2026",
            date(2026, 7, 30),
        ),
    ],
)
def test_dates_and_source_evidence(period: str, trigger: str, written: str, expected: date) -> None:
    text = f"The initial term is {period}." + NOTICE
    term, notice = timeline(text)
    assert term.trigger == trigger
    assert text[term.start : term.end] == period
    assert term.certain
    assert term.due is not None
    assert term.due.date == expected
    assert notice.due is not None
    assert notice.due.date == expected - timedelta(days=15)
    result = lexnext.extract(text, locale="en", kinds={"date", "deadline"})
    found = next(d for d in result if d.text == period)
    (first,) = found.parts_of("trigger")
    (last,) = found.parts_of("end")
    assert text[first.start : first.end] == trigger
    assert text[last.start : last.end] == written
    (link,) = [r for r in result.relations if r.source_id == found.id]
    assert link.kind == "anchored_to"
    anchor = next(d for d in result if d.id == link.target_id)
    assert anchor.text in trigger


@pytest.mark.parametrize(
    ("period", "counted"),
    [
        ("12 months from June 1, 2020 until May 31, 2022", "2021-06-01"),
        ("30 days from and including July 1, 2026 through July 31, 2026", "2026-07-30"),
    ],
)
def test_dependent_notice_keeps_the_disagreement(period: str, counted: str) -> None:
    entries = timeline(f"The initial term is {period}." + NOTICE)
    assert len(entries) == 2
    for entry in entries:
        assert not entry.certain
        assert entry.due is not None
        assert any(counted in note for note in entry.due.doubts)


@pytest.mark.parametrize(
    ("ending", "code"),
    [
        ("June 30, 2025", "conflict"),
        ("June 30, 2027 or July 31, 2027", "choice"),
    ],
)
def test_invalid_or_alternative_end_stays_open(ending: str, code: str) -> None:
    text = f"The initial term is 12 months from July 1, 2026 until {ending}." + NOTICE
    assert [entry.missing_code for entry in timeline(text)] == [code, code]


def test_expiry_without_on() -> None:
    (notice,) = timeline("The initial term expires May 31, 2026." + NOTICE)
    assert notice.due is not None
    assert notice.due.date == date(2026, 5, 16)
