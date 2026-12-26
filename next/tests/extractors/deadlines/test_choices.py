"""Keep the words that decide which event starts a clock."""

from __future__ import annotations

from datetime import date

import pytest

import lexnext
from lexnext.extractors.deadlines.timeline import timeline

FIRST = "the merger or the sale, whichever occurs first"
LAST = "the merger or the sale, whichever is later"
EVENTS = {FIRST: date(2026, 3, 1), LAST: date(2026, 9, 1)}


@pytest.mark.parametrize(
    ("trigger", "expected"),
    [
        (FIRST, date(2026, 3, 11)),
        (LAST, date(2026, 9, 11)),
        ("the merger or the sale (whichever comes last)", date(2026, 9, 11)),
        ("the merger or the sale whichever happens earlier", date(2026, 3, 11)),
        ("THE MERGER OR THE SALE, WHICHEVER IS THE SOONER", date(2026, 3, 11)),
    ],
)
def test_opposite_choices_are_different_events(trigger: str, expected: date) -> None:
    text = f"Pay within 10 days after {trigger}."
    for events in (EVENTS, dict(reversed(EVENTS.items()))):
        (entry,) = timeline(text, events)
        assert entry.trigger == trigger
        assert text[entry.start : entry.end] == f"10 days after {trigger}"
        assert entry.due is not None
        assert entry.due.date == expected
    (limit,) = lexnext.extract(text, locale="en", kinds={"deadline"})
    (evidence,) = limit.parts_of("trigger")
    assert text[evidence.start : evidence.end] == trigger


@pytest.mark.parametrize("other", [LAST, "the merger or the sale", "sale", "merger"])
def test_a_different_event_cannot_settle_the_choice(other: str) -> None:
    (entry,) = timeline(f"Pay within 10 days after {FIRST}.", {other: date(2026, 9, 1)})
    assert entry.missing_code == "choice"
    assert not entry.certain


@pytest.mark.parametrize(
    "trigger",
    [
        "the earlier of Closing and May 31, 2026",
        "the later of June 1, 2026 and Closing",
        "the last of Closing and July 1, 2026",
        "July 2, 2026 or Closing, whichever is later",
        "Closing or May 1, 2026, whichever occurs first",
    ],
)
def test_a_single_written_date_among_choices_is_not_an_anchor(trigger: str) -> None:
    text = f"File 2 days after {trigger}."
    (entry,) = timeline(text)
    assert entry.trigger == trigger
    assert entry.missing_code == "choice"
    result = lexnext.extract(text, locale="en", kinds={"deadline", "date"})
    assert len(result.of_kind("deadline")) == 1
    assert len(result.of_kind("date")) == 1
    assert not any(r.kind == "anchored_to" for r in result.relations)


def test_a_choice_between_whole_deadlines_does_not_rename_their_events() -> None:
    text = "Pay within 30 days after delivery, or 5 days after receipt, whichever is sooner."
    entries = timeline(text, {"delivery": date(2026, 1, 1), "receipt": date(2026, 1, 2)})
    assert [e.trigger for e in entries] == ["delivery", "receipt"]
    assert [e.due.date for e in entries if e.due] == [date(2026, 1, 31), date(2026, 1, 7)]


@pytest.mark.parametrize("other", ["Closing", "The  CLOSING ", "closing   "])
def test_conflicting_event_dates_do_not_depend_on_input_order(other: str) -> None:
    text = "Pay 3 days after the Closing."
    events = {"the Closing": date(2026, 3, 1), other: date(2026, 5, 1)}
    for given in (events, dict(reversed(events.items()))):
        (entry,) = timeline(text, given)
        assert entry.due is None
        assert entry.missing_code == "conflict"
    events[other] = events["the Closing"]
    (entry,) = timeline(text, events)
    assert entry.due is not None
    assert entry.due.date == date(2026, 3, 4)


def test_repeated_event_does_not_hide_other_deadlines() -> None:
    text = "Pay 5 days after Closing. File 2 days after approval."
    events = {
        "the closing": date(2026, 1, 1),
        "Closing": date(2026, 1, 8),
        "approval": date(2026, 2, 2),
    }
    disputed, valid = timeline(text, events)
    assert disputed.missing_code == "conflict"
    assert valid.due is not None
    assert valid.due.date == date(2026, 2, 4)
