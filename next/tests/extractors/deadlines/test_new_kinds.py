# ruff: noqa: E501  # the examples read best on one line
"""Faults that contracts of new kinds showed: permits, labour, loans and settlements.

The texts here are invented.
"""

from __future__ import annotations

from typing import Any

import pytest

import lexnext
from lexnext.core.values import DateValue
from lexnext.extractors.deadlines.events import event_type
from lexnext.extractors.deadlines.gaps import shorten
from lexnext.extractors.deadlines.plugin import TimeExtractor, register
from lexnext.testing import check_fragments, check_hostile, check_scaling


def _all(text: str, *kinds: str) -> list[Any]:
    return list(lexnext.extract(text, locale="en", kinds=list(kinds)).extractions)


def _trigger(text: str, found: Any) -> str:
    return next(text[p.start : p.end] for p in found.parts if p.role == "trigger")


@pytest.mark.parametrize(
    ("words", "kind"),
    [
        ("completion of the works", "other"),
        ("Practical Completion", "other"),
        ("completion of Milestone 2", "other"),
        ("the execution of the repairs", "other"),
        ("Completion", "closing"),
        ("completion of the sale", "closing"),
        ("completion of the proposed merger", "closing"),
        ("the execution of this Agreement", "signature"),
        ("execution of the Consent Order", "signature"),
    ],
)
def test_work_done_is_no_closing_and_no_signature(words: str, kind: str) -> None:
    assert event_type(words) == kind


@pytest.mark.parametrize(
    "text",
    [
        "An employee with less than 12 months of service before 1 July gets no bonus.",
        "The hourly rate is the yearly salary divided by 1,950.",
        "The plan sets out the actions for the next 5 years.",
        "The tenant paid rent within 5 days of each due date during the past year.",
        "The notice must be signed by 12 members.",
        "Children under 18 years of age may visit.",
        "[Drafting note: Insert the terms here. Delete within 10 days if not needed.]",
        'In May 2011 the manager wrote to the agent: "You must pay him within 3 days."',
        "Example\nThe Buyer shall pay within 10 days after delivery.",
    ],
)
def test_no_deadline(text: str) -> None:
    assert _all(text, "deadline") == []


@pytest.mark.parametrize(
    "text",
    [
        "The Supplier shall keep the records for the next 5 years.",
        "Please reply within the next 5 days.",
        "The Buyer shall pay within 5 days of each due date.",
        "The Employer shall confirm the post within 12 months of employment.",
        'The Buyer says: "I accept". It shall pay within 3 days.',
        "The Buyer shall pay for the examples within 10 days after delivery.",
    ],
)
def test_still_a_deadline(text: str) -> None:
    assert len(_all(text, "deadline")) == 1


@pytest.mark.parametrize(
    ("text", "event"),
    [
        ("Within 30 days after receiving the notice the Bank shall reply.", "receiving the notice"),
        ("Within 10 days after the hearing the panel shall decide.", "the hearing"),
        ("Pay within 5 days after delivery to the Buyer of the goods.", "delivery to the Buyer of the goods"),
        (
            "The Union shall reply within 5 days after receipt of the written answer, or, if there "
            "was no answer, the date of the meeting.",
            "receipt of the written answer, or, if there was no answer, the date of the meeting",
        ),
        ("Give notice at least 20 days before the meeting.", "the meeting"),
        ("Keep records for 7 years after the permit ends.", "the permit ends"),
    ],
)  # fmt: skip
def test_where_the_event_ends(text: str, event: str) -> None:
    (found,) = _all(text, "deadline")
    assert _trigger(text, found) == event


def test_two_events_are_a_choice() -> None:
    text = "Reply within 5 days after receipt of the answer, or, if there was none, the date of the meeting."
    assert _all(text, "deadline")[0].value.event == "choice"


@pytest.mark.parametrize(
    ("text", "event", "relation"),
    [
        (
            "The permit lasts until the end of the grant plus 2 years.",
            "the end of the grant plus 2 years",
            "until",
        ),
        ("The tenant may stay during and after the works.", "the works", "during_and_after"),
    ],
)
def test_event_periods(text: str, event: str, relation: str) -> None:
    (found,) = _all(text, "period.event")
    assert (_trigger(text, found), found.value.relation) == (event, relation)


@pytest.mark.parametrize(
    "text",
    [
        "The gate is open from 07:00 to 19:00 hours.",
        "The gate is open until 1800 hours.",
        "It runs to latitude 12 degrees 40 minutes south.",
        "It runs to 12 degrees 40 minutes 5 seconds and back.",
        "1. Pay.\n6.4 Hours of Work\nStaff work in shifts.",
        "It ends.\n12\nDay of rest\nSunday is free.",
    ],
)
def test_no_length(text: str) -> None:
    assert _all(text, "duration") == []


@pytest.mark.parametrize(
    "text", ["It lasts 6.4 hours.", "Work 1800 hours a year.", "Wait 40 minutes.", "Within 30\ndays."]
)  # fmt: skip
def test_still_a_length(text: str) -> None:
    assert len(_all(text, "duration")) == 1


def test_words_and_figures_that_differ_are_noted_on_the_deadline() -> None:
    (found,) = _all("The grant ends sixty (6) days after the audit.", "deadline")
    assert found.attribute("words_say") == "60"


def test_another_calendar_gives_no_day() -> None:
    (found,) = _all("It was signed on 05/11/2003 (Ethiopian Calendar).", "date")
    assert found.value is None
    assert found.attribute("calendar") == "Ethiopian"


def test_a_gap_in_the_day() -> None:
    (found,) = _all("The works start on 2 1 March 2031.", "date")
    assert found.value == DateValue(2031, 3, 21)
    assert found.alternatives == (DateValue(2031, 3, 1),)
    (found,) = _all("See Phase 2 1 March 2031.", "date")
    assert found.value == DateValue(2031, 3, 1)


@pytest.mark.parametrize(
    "text",
    [
        "Interest is 4% per annum.",
        "Staff get 20 days of annual leave.",
        "Hourly paid staff get the same leave.",
    ],
)
def test_no_repeating_event(text: str) -> None:
    assert _all(text, "recurrence") == []


def test_still_repeating() -> None:
    assert len(_all("The fee is paid monthly. Interest is paid per annum.", "recurrence")) == 2


def test_a_printed_footer_is_no_part_of_the_contract() -> None:
    text = (
        "The Holder shall pay within 30 days after the\n"
        "Printed from www.example.org on 04 Feb 2031            Page 12\n"
        "end of each month.\n\nPage last updated 3 March 2030\n"
    )
    assert _all(text, "date") == []
    (found,) = _all(text, "deadline")
    assert found.value.event == "period_end"
    assert text[found.start : found.end].startswith("30 days after the")
    assert text[found.start : found.end].endswith("end of each month")


def test_a_footer_does_not_join_two_paragraphs() -> None:
    assert shorten("It ends.\n\nPage 3 of 9\n\nPay now.").text == "It ends.\n\n\nPay now."
    assert shorten("after the\n\nPage 3 of 9\n\nClosing.").text == "after the\nClosing."
    assert shorten("see Page 3 of 9 here").text == "see Page 3 of 9 here"


def test_a_sample_date_is_marked() -> None:
    text = "Schedule 2: Example of a completed form\nExample\nDesk repair\t14 March 2031\n\n1. Terms\nPay on 2 May 2031."
    first, last = _all(text, "date")
    assert first.attribute("example") is True
    assert last.attribute("example") is None


def test_the_new_patterns_stay_fast() -> None:
    samples = [
        "\nPage 3\n", "\nPrinted on ", "[Drafting note ", 'wrote: "', "\nExample\n", " during the past ",
        "the hearing the panel ", ", or, if there was ", "12 degrees 40 minutes ", " on 2 1 March 2031",
    ]  # fmt: skip
    check_hostile(TimeExtractor(), samples=samples, setup=register)
    check_fragments(
        TimeExtractor(),
        ["Printed from www.example.org on 04 Feb 2031\nExample\n[Note to draft: x]"],
        setup=register,
    )
    check_scaling(
        TimeExtractor(),
        "Within 30 days after receiving the notice the Bank shall reply.\nPage 3 of 9\n",
        setup=register,
    )
