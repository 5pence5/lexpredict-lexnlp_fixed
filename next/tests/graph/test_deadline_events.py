# SPDX-License-Identifier: MIT
"""Link an explicitly stated time even without a calendar date or a count of days."""

import pytest

from lexnext import extract
from lexnext.graph import build_graph, facts_from_result

from .test_read_result import Builder, only


@pytest.mark.parametrize(
    ("when", "relation", "anchor"),
    [
        ("on or after the Effective Date", "not_before", "the Effective Date"),
        ("no earlier than Closing", "not_before", "Closing"),
        ("after a contract has been awarded", "after", "a contract has been awarded"),
        ("following consultation with the Buyer", "after", "consultation with the Buyer"),
        ("prior to renewal", "before", "renewal"),
        ("on the first day of each month", "on", "the first day of each month"),
        ("on the day of payment", "on", "the day of payment"),
        ("on the same day", "on", "the same day"),
        ("at the outset of the project", "on", "the outset of the project"),
        ("at each annual review point", "on", "each annual review point"),
        ("at the end of each quarter", "on", "the end of each quarter"),
        ("concurrently with delivery of the Goods", "on", "delivery of the Goods"),
        ("simultaneously with receipt of payment", "on", "receipt of payment"),
        ("at 17:00 UTC", "on", "17:00 UTC"),
        ("on Friday", "on", "Friday"),
        ("within the period specified by the Buyer", "within", "the period specified by the Buyer"),
        ("within the agreed timetable", "within", "the agreed timetable"),
        ("within a reasonable time", "within", "a reasonable time"),
        ("within the time prescribed by law", "within", "the time prescribed by law"),
        ("within the time limits provided by us", "within", "the time limits provided by us"),
        (
            "within the time limits provided for in the rules",
            "within",
            "the time limits provided for in the rules",
        ),
    ],
)
def test_an_explicit_event_keeps_its_own_source_words(when, relation, anchor):
    text = f"The Seller shall send the documents {when}."
    facts = facts_from_result(extract(text, locale="en"))
    duty, deadline = only(facts.norms), only(facts.deadlines)
    assert deadline.relation == relation
    assert deadline.date is None
    assert deadline.value is None
    assert text[slice(*deadline.range)] == when
    assert text[slice(*deadline.trigger)] == anchor
    link = only(build_graph(facts).edges("due"))
    assert (link.source, link.target) == (duty.id, deadline.id)


@pytest.mark.parametrize(
    "tail", ["provided that the invoice is undisputed", "and at all times exercise due care"]
)
def test_the_next_condition_or_timing_phrase_stays_out_of_the_period(tail):
    text = f"The Seller shall respond within the time limits prescribed by law {tail}."
    facts = facts_from_result(extract(text, locale="en"))
    deadline = only(facts.deadlines)
    assert deadline.relation == "within"
    assert text[slice(*deadline.trigger)] == "the time limits prescribed by law"


@pytest.mark.parametrize(
    "words",
    [
        "by the Buyer",
        "by bank transfer",
        "by Friday Holdings",
        "on the first floor",
        "on its own behalf",
        "after paragraph (3)",
        "before Section 5",
        "at the end of this subsection",
        "at 1:10 scale",
        "at 25:00",
        "by 12:90",
        "by 13.30 pm",
        "at any time",
        "during which the fee is charged",
        "from time to time",
        "on a quarterly basis",
        "in advance",
    ],
)
def test_a_candidate_timing_part_alone_is_not_enough_to_create_a_deadline(words):
    b = Builder(f"The Seller shall act {words}.")
    b.add("obligation", b.text[:-1], action="act", timing=words)
    assert not b.facts().deadlines


def test_a_word_only_deadline_keeps_unicode_digits_and_line_breaks():
    when = "at \u0661\u0667:\u0663\u0660\nUTC"
    b = Builder(f"The Seller shall act {when}.")
    b.add("obligation", b.text[:-1], action="act", timing=when)
    deadline = only(b.facts().deadlines)
    assert deadline.relation == "on"
    assert b.text[slice(*deadline.range)] == when
    assert b.text[slice(*deadline.trigger)] == when[3:]
