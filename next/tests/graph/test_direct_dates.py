# SPDX-License-Identifier: MIT
"""A graph preserves the written day and how the duty uses it."""

from dataclasses import dataclass, replace

import pytest

from lexnext import DateValue
from lexnext.graph import ContractGraph, Facts, ask, build_graph

from .test_read_result import Builder, DeadlineRule, only


@dataclass(frozen=True)
class Direct(DeadlineRule):
    event: str = "date"


def _delivery(when, limit="max", event="date"):
    b = Builder(f"The Supplier shall deliver {when}.")
    b.add("obligation", b.text[:-1], actor="The Supplier", action="deliver", timing=when)
    b.add("deadline", when, Direct("by", limit, event=event), trigger=when)
    return b


@pytest.mark.parametrize(
    ("cue", "limit", "relation"),
    [
        ("by", "max", "by"),
        ("on or before", "max", "by"),
        ("before", "max", "before"),
        ("prior to", "max", "before"),
        ("on", "exact", "on"),
        ("not before", "min", "not_before"),
        ("on or after", "min", "not_before"),
    ],
)
def test_written_date_survives_with_its_relation(cue, limit, relation):
    b = _delivery(f"{cue} 3 May 2029", limit)
    b.add("date", "3 May 2029", DateValue(2029, 5, 3))
    facts = Facts.from_json(b.facts().to_json())
    deadline = only(facts.deadlines)
    assert (deadline.date, deadline.relation) == ("2029-05-03", relation)
    assert deadline.trigger is deadline.caution is None
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    assert graph.node(deadline.id).attrs["relation"] == relation


@pytest.mark.parametrize("dates", [False, True])
@pytest.mark.parametrize("event", ["choice", "date"])
def test_neither_the_first_nor_the_last_of_two_dates_is_the_deadline(dates, event):
    when = "by 2029-05-03 or by 2029-05-06"
    b = _delivery(when, event=event)
    if dates:
        for day in (3, 6):
            b.add("date", f"2029-05-0{day}", DateValue(2029, 5, day))
    facts = b.facts()
    deadline = only(facts.deadlines)
    assert deadline.date is None
    assert b.text[slice(*deadline.trigger)] == when
    match = only(ask(build_graph(facts), "What must the Supplier do?").matches)
    assert only(match.deadlines).text == when
    assert "which date" in only(match.notes)


def test_one_written_date_does_not_decide_a_choice_with_a_different_event():
    b = _delivery("by the earlier of Closing and 3 May 2029", event="choice")
    b.add("date", "3 May 2029", DateValue(2029, 5, 3))
    assert only(b.facts().deadlines).date is None


def test_timing_words_alone_cannot_settle_a_choice_of_days():
    when = "by 3 May 2029 or by 6 May 2029"
    b = Builder(f"The Supplier shall deliver {when}.")
    b.add("obligation", b.text[:-1], timing=when)
    deadline = only(b.facts().deadlines)
    assert deadline.date is None
    assert "which date" in deadline.caution


@pytest.mark.parametrize("typed", [False, True])
def test_swappable_days_and_months_require_review(typed):
    b = _delivery("by 03/04/2029")
    if not typed:
        b.found.pop()
    b.add("date", "03/04/2029", DateValue(2029, 3, 4))
    b.found[-1] = replace(b.found[-1], alternatives=(DateValue(2029, 4, 3),))
    deadline = only(b.facts().deadlines)
    assert deadline.date is None
    assert "which date" in deadline.caution


@pytest.mark.parametrize("join", ["or", "and"])
def test_older_extractors_can_report_each_written_date_separately(join):
    b = Builder(f"The Supplier shall deliver by 3 May 2029 {join} by 6 May 2029.")
    for day in (3, 6):
        b.add("deadline", f"by {day} May 2029", DeadlineRule("by"))
        b.add("date", f"{day} May 2029", DateValue(2029, 5, day))
    dates = [d.date for d in b.facts().deadlines]
    assert dates == ([None, None] if join == "or" else ["2029-05-03", "2029-05-06"])


@pytest.mark.parametrize("cue", ["by", "before"])
def test_an_hour_cannot_be_read_as_the_start_of_the_day(cue):
    b = _delivery(f"{cue} 4:30 pm UTC on 3 May 2029")
    b.add("date", "3 May 2029", DateValue(2029, 5, 3))
    deadline = only(b.facts().deadlines)
    assert deadline.date == (None if cue == "before" else "2029-05-03")
    assert "time zone" in deadline.caution


def test_a_prohibition_can_give_the_direction_when_only_the_day_was_extracted():
    b = Builder("The Supplier shall not deliver before 2029-05-03.")
    b.add("prohibition", b.text[:-1], timing="before 2029-05-03")
    b.add("date", "2029-05-03", DateValue(2029, 5, 3))
    deadline = only(b.facts().deadlines)
    assert (deadline.date, deadline.relation) == ("2029-05-03", "not_before")


def test_a_clock_after_the_extracted_date_still_needs_checking():
    b = Builder("The Supplier shall deliver by 2029-05-03 at 4 pm.")
    b.add("obligation", b.text[:-1], timing="by 2029-05-03")
    b.add("date", "2029-05-03", DateValue(2029, 5, 3))
    assert "time zone" in only(b.facts().deadlines).caution
