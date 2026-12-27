# SPDX-License-Identifier: MIT
import pytest

from lexnext.graph import Length, ask, read_question
from lexnext.graph.timing import read_length

from .test_graph_query import pair


@pytest.mark.parametrize(
    "limit",
    ["under 30 days", "in less than 720 hours", "fewer than thirty (30) days", "in under 30 days"],
)
def test_exclusive_limit_does_not_include_equality(limit):
    answer = ask(pair(), f"What must Pike do {limit}?")
    assert answer.query.strict_within
    assert not answer.matches
    assert not answer.closest


@pytest.mark.parametrize(
    "limit",
    ["within 30 days", "by 30 days", "up to 720 hours", "in a month", "no later than 30 days"],
)
def test_inclusive_limits(limit):
    answer = ask(pair(), f"What must Pike do {limit}?")
    assert not answer.query.strict_within
    assert [m.duty for m in answer.matches] == ["invoice"]


@pytest.mark.parametrize(
    "limit",
    [
        "after 20 days",
        "within -10 days",
        "within 10-20 days",
        "between 10 and 20 days",
        "within 5 days and 12 hours",
        "within 5 days or 12 weeks",
        "in no   less than 30 days",
        "within thirty (90) days",
    ],
)
def test_a_limit_that_cannot_be_used_does_not_return_all_the_duties(limit):
    answer = ask(pair(), f"What must Pike do {limit}?")
    assert not answer
    assert "time limit" in answer.reason


def test_the_time_in_a_story_is_not_a_limit_on_the_answer():
    graph = pair()
    for question in (
        "Pike reported the fault within a week. Who must pay?",
        "What if we deliver the goods more than a week late?",
        "What happens if we miss the deadline by a week?",
    ):
        assert read_question(graph, question).within is None


@pytest.mark.parametrize(
    ("text", "length"),
    [
        ("zero days", Length(0, "day")),
        ("15 minutes", Length(0.25, "hour")),
        ("90 seconds", Length(0.025, "hour")),
        ("a quarter", Length(3, "month")),
        ("a fortnight", Length(2, "week")),
    ],
)
def test_units_in_the_graph_can_be_used_in_questions(text, length):
    assert read_length(text) == (length, (0, len(text)))
    assert read_question(pair(), f"What must Pike do within {text}?").within == length


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (Length(2.4, "hour"), Length(0.1, "day")),
        (Length(1, "week"), Length(7, "day")),
        (Length(1.2, "month"), Length(0.1, "year")),
    ],
)
def test_exclusive_cutoffs_treat_equivalent_units_the_same(left, right):
    assert left.fits(right) == right.fits(left) == "yes"
    assert left.fits(right, strict=True) == right.fits(left, strict=True) == "no"


def test_exclusive_cutoffs_preserve_calendar_uncertainty():
    assert Length(1, "month").fits(Length(28, "day"), strict=True) == "no"
    assert Length(1, "month").fits(Length(31, "day"), strict=True) == "depends"
    assert Length(1, "month").fits(Length(32, "day"), strict=True) == "yes"


def test_seconds_require_a_clock_unit():
    assert read_length("a second notice") is None
    assert read_length("a second Business Day") is None


def test_overflow_is_not_a_limit():
    assert read_length("9" * 500 + " hours") is None


@pytest.mark.parametrize(
    "amount",
    [
        "thirty business days",
        "half an hour",
        "six (6) MONTHS",
        "three weeks",
        "a couple of years",
        "six quarters",
        "two fortnights",
        "twenty minutes",
        "45 seconds",
        "one annum",
    ],
)
def test_a_long_passage_has_the_same_unit_and_exact_position_as_an_anchored_limit(amount):
    opening = "The Buyer shall supply the original supporting documents to the Seller within "
    text = opening + amount + " of receipt."
    result = read_length(text)
    assert result is not None
    assert result == read_length(text, at=len(opening))
    assert text[slice(*result[1])] == amount
