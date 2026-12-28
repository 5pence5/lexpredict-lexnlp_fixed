# SPDX-License-Identifier: MIT
"""Which numbers in a duty can answer a question about its time limit?"""

import pytest

from lexnext import extract
from lexnext.graph import Length, Query, build_graph, facts_from_result, find

from .test_read_result import Builder, days, only


@pytest.mark.parametrize(
    "frequency",
    [
        "twice a year",
        "no more than twice a year",
        "not more than three (3) times a month",
        "at least once in any 12-month period",
        "24 hours per day, seven days each week",
    ],
)
def test_service_rates_do_not_set_a_deadline(frequency):
    text = f"The Seller shall provide support {frequency}."
    facts = facts_from_result(extract(text, locale="en"))
    duty = only(facts.norms)
    assert duty.timing
    assert not facts.deadlines
    assert not list(build_graph(facts).edges("due"))


def test_a_frequency_does_not_hide_a_separate_notice_requirement():
    text = "The Buyer may inspect records twice a year on ten days' notice."
    facts = facts_from_result(extract(text, locale="en"))
    due = only(facts.deadlines)
    assert (due.value, due.unit, due.relation) == (10, "day", "at_least_before")


@pytest.mark.parametrize(
    ("schedule", "relation", "within"),
    [
        ("every six months", "on", False),
        ("at least every six months", "within", True),
        ("within six months", "within", True),
    ],
)
def test_a_repeating_interval_and_an_upper_bound_answer_different_questions(
    schedule, relation, within
):
    text = f"The Seller shall send a report {schedule}."
    facts = facts_from_result(extract(text, locale="en"))
    due = only(facts.deadlines)
    assert (due.value, due.unit, due.relation) == (6, "month", relation)
    answer = find(build_graph(facts), Query(within=Length(6, "month")))
    assert bool(answer.matches) is within


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize(
    ("timing", "length", "unit", "n", "event", "relation"),
    [
        ("every six months from its start", "six months", "month", 6, "its start", "on"),
        (
            "within 30 days of receipt of notice",
            "30 days",
            "day",
            30,
            "receipt of notice",
            "within",
        ),
        ("at least 5 days prior to delivery", "5 days", "day", 5, "delivery", "at_least_before"),
    ],
)
def test_a_duration_keeps_the_event_that_starts_or_ends_it(
    typed, timing, length, unit, n, event, relation
):
    b = Builder(f"The Buyer shall pay {timing}.")
    b.add("obligation", b.text[:-1], action="pay", timing=timing)
    if typed:
        b.add("duration", length, days(n, unit))
    due = only(b.facts().deadlines)
    assert (due.relation, due.value, due.unit) == (relation, n, unit)
    assert b.text[slice(*due.range)] == timing
    assert b.text[slice(*due.trigger)] == event


@pytest.mark.parametrize(
    "clause",
    [
        "The Buyer shall reimburse expenses incurred in the twelve months prior to Closing.",
        "The Buyer shall reimburse costs incurred during the 30 days before Closing.",
    ],
)
def test_historical_expenses_do_not_determine_when_to_reimburse(clause):
    facts = facts_from_result(extract(clause, locale="en"))
    assert only(facts.norms).action is not None
    assert not facts.deadlines


@pytest.mark.parametrize(
    "clause",
    [
        "During the 30 days before Closing, the Buyer shall inspect the Goods.",
        "The Buyer shall inspect the Goods during the 30 days before Closing.",
    ],
)
def test_the_same_period_can_be_the_time_to_act(clause):
    facts = facts_from_result(extract(clause, locale="en"))
    due = only(facts.deadlines)
    assert (due.value, due.unit, due.relation) == (30, "day", "during")
    assert clause[slice(*due.trigger)] == "Closing"
    assert only(build_graph(facts).edges("due")).target == due.id
