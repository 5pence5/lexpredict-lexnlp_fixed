# SPDX-License-Identifier: MIT
"""Read the length and direction of an explicit end-of-period limit."""

from datetime import date

import pytest

from lexnext import extract
from lexnext.graph import Length, Query, build_graph, facts_from_result, find

from .test_read_result import Builder, DeadlineRule, days, only


@pytest.mark.parametrize(
    ("when", "relation", "n", "unit"),
    [
        (
            "by the date of expiry of the six (6) month period referred to in Section 4",
            "by",
            6,
            "month",
        ),
        ("by the end of the 10-day review period", "by", 10, "day"),
        ("by the end of 15 Business Days", "by", 15, "business_day"),
        ("by the last day of the 15-day notice period", "by", 15, "day"),
        ("no later than the end of the two (2) week cure period", "by", 2, "week"),
        ("on the expiration of the five (5) year term", "on", 5, "year"),
        ("on the last day of the 15-day notice period", "on", 15, "day"),
        ("prior to expiry of the 30 day period", "before", 30, "day"),
        ("after the expiry of the 14-day notice period", "after", 14, "day"),
    ],
)
def test_the_whole_phrase_sets_one_limit(when, relation, n, unit):
    text = f"The Seller shall pay the fee {when}."
    facts = facts_from_result(extract(text, locale="en"))
    deadline = only(facts.deadlines)
    assert text[slice(*deadline.range)] == when
    assert (deadline.relation, deadline.value, deadline.unit) == (relation, n, unit)
    graph = build_graph(facts)
    assert only(graph.edges("due")).target == deadline.id
    # A payment at the end of a notice period is not itself advance notice.
    assert not find(graph, Query(ahead=Length(n, unit))).matches
    assert bool(find(graph, Query(within=Length(n, unit))).matches) is (relation == "by")


@pytest.mark.parametrize(
    ("when", "trigger"),
    [
        ("by the expiry of the sixty (60) day period following notice", "notice"),
        ("by the end of the 60 day period starting on June 1, 2027", "June 1, 2027"),
    ],
)
def test_keep_the_starting_event_and_avoid_duplicate_deadlines(when, trigger):
    text = f"The Seller shall pay the fee {when}."
    facts = facts_from_result(extract(text, locale="en"))
    deadline = only(facts.deadlines)
    assert (deadline.relation, deadline.value, deadline.unit) == ("by", 60, "day")
    assert text[slice(*deadline.trigger)] == trigger
    assert deadline.date is None
    graph = build_graph(facts)
    assert not find(graph, Query(due_by=date(2027, 6, 30))).matches
    reply = only(find(graph, Query(within=Length(60, "day"))).matches)
    assert only(reply.deadlines).text == when


def test_keep_the_caution_when_the_length_disagrees():
    text = "The Buyer shall pay by the end of the five (15) day period."
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    answer = only(find(graph, Query(within=Length(15, "day"))).matches)
    assert "words give 5" in only(answer.notes)
    assert "digits give 15" in only(answer.notes)


@pytest.mark.parametrize("typed", [True, False])
def test_relative_limit_takes_precedence_over_its_anchors_length(typed):
    event = "the expiry of the 60-day review period"
    when = f"within 10 days after {event}"
    b = Builder(f"The Buyer shall pay {when}.")
    b.add("obligation", b.text, action="pay", timing=when)
    if typed:
        b.add("deadline", when, DeadlineRule("after", offset=days(10)), trigger=event)
    b.add("duration", "10 days", days(10))
    b.add("duration", "60-day", days(60))
    deadline = only(b.facts().deadlines)
    assert (deadline.value, deadline.unit, deadline.relation) == (10, "day", "within")
    assert b.text[slice(*deadline.trigger)] == event


@pytest.mark.parametrize(
    "event",
    [
        "the start of the 30-day period",
        "the earlier of the end of the 30-day period and Closing",
        "the end of the 30-day period or the next Business Day",
        "the end of the fiscal year in which the 30-day waiting period expires",
        "the expiration of the 30-day coupon",
    ],
)
def test_the_duration_of_a_mentioned_item_is_not_a_limit(event):
    when = f"by {event}"
    b = Builder(f"The Seller shall pay {when}.")
    b.add("obligation", b.text, action="pay", timing=when)
    b.add("deadline", when, DeadlineRule("by"), trigger=event)
    b.add("duration", "30-day", days(30))
    deadline = only(b.facts().deadlines)
    assert (deadline.value, deadline.unit) == (None, None)
    assert b.text[slice(*deadline.trigger)] == event
