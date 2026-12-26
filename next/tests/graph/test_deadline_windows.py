# SPDX-License-Identifier: MIT
"""Duty questions use the last permitted day and keep the original distance."""

from dataclasses import dataclass, replace

import pytest

from lexnext import DateValue, DurationValue
from lexnext.graph import ContractGraph, Facts, Length, Query, ask, build_graph, find

from .test_read_result import Builder, DeadlineRule, days, only


@dataclass(frozen=True)
class Window(DeadlineRule):
    offset_min: DurationValue | None = None


def _duty(amount, rule, **flags):
    trigger = "December 31, 2028"
    time = f"{amount} {rule.relation} {trigger}"
    b = Builder(f"The Supplier shall deliver the goods {time}.")
    b.add("obligation", b.text[:-1], actor="The Supplier", action="deliver the goods", timing=time)
    b.add("deadline", time, rule, offset=amount, trigger=trigger)
    b.found[-1] = replace(b.found[-1], attributes=tuple(flags.items()))
    b.add("date", trigger, DateValue(2028, 12, 31))
    return b


def _read(b):
    facts = Facts.from_json(b.facts().to_json())
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    return only(facts.deadlines), graph


@pytest.mark.parametrize(
    ("words", "offset", "cutoff"),
    [
        ("less than 30 days", days(30), Length(29, "day")),
        ("less than two weeks", days(2, "week"), Length(13, "day")),
        ("fewer than 5 business days", days(5, business=True), Length(4, "business_day")),
    ],
)
def test_strict_after_excludes_one_day_from_the_time_filter(words, offset, cutoff):
    b = _duty(words, DeadlineRule("after", "max", offset), upper_open=True)
    limit, graph = _read(b)
    assert limit.value == offset.count
    assert limit.upper_open
    assert find(graph, Query(within=cutoff)).matches
    assert not find(graph, Query(within=cutoff, strict_within=True)).matches
    assert not find(graph, Query(ahead=cutoff)).matches


@pytest.mark.parametrize(("strict", "included"), [(True, True), (False, False)])
def test_the_question_and_the_stated_limit_can_each_exclude_the_endpoint(strict, included):
    words = "less than 30 days" if strict else "within 30 days"
    _, graph = _read(_duty(words, DeadlineRule("after", "max", days(30)), upper_open=strict))
    answer = ask(graph, "What must the Supplier do under 30 days?")
    assert bool(answer.matches) is included
    assert ask(graph, "What must the Supplier do within 30 days?").matches


@pytest.mark.parametrize("direction", ["before", "after"])
def test_both_limits_survive_but_only_one_sets_the_latest_day(direction):
    amount = "more than 2 weeks and less than 6 weeks"
    rule = Window(direction, "range", days(6, "week"), offset_min=days(2, "week"))
    found, graph = _read(_duty(amount, rule, lower_open=True, upper_open=True))
    assert (found.minimum, found.value, found.unit) == (2, 6, "week")
    assert found.lower_open
    assert found.upper_open
    if direction == "before":
        assert ask(graph, "What must the Supplier do at least 15 days before delivery?").matches
        assert ask(graph, "What must the Supplier do more than 2 weeks before delivery?").matches
        assert not find(graph, Query(ahead=Length(2, "week"))).matches
        assert not find(graph, Query(within=Length(6, "week"))).matches
    else:
        assert ask(graph, "What must the Supplier do under 6 weeks?").matches
        assert not find(graph, Query(within=Length(40, "day"))).matches
        assert not find(graph, Query(ahead=Length(15, "day"))).matches


@pytest.mark.parametrize(
    ("text", "low", "high", "unit", "wanted"),
    [
        ("between four weeks and ninety days", 28, 90, "day", Length(4, "week")),
        ("between one year and eighteen months", 12, 18, "month", Length(1, "year")),
    ],
)
def test_a_window_can_use_different_units_in_the_question(text, low, high, unit, wanted):
    rule = Window("before", "range", days(high, unit), offset_min=days(low, unit))
    _, graph = _read(_duty(text, rule))
    assert find(graph, Query(ahead=wanted)).matches
    assert not find(graph, Query(ahead=Length(high, unit))).matches


def test_a_clear_day_and_an_excluded_day_each_move_the_notice():
    rule = DeadlineRule("before", "min", days(30))
    b = _duty("more than 30 clear days", rule, lower_open=True, clear_days=True)
    _, graph = _read(b)
    assert find(graph, Query(ahead=Length(32, "day"))).matches
    assert ask(graph, "What must the Supplier do more than 30 clear days before delivery?").matches
    assert not find(graph, Query(ahead=Length(31, "day"))).matches


def test_the_question_can_exclude_a_count_of_clear_days():
    rule = DeadlineRule("after", "max", days(30))
    b = _duty("less than 30 clear days", rule, upper_open=True, clear_days=True)
    _, graph = _read(b)
    assert ask(graph, "What must the Supplier do under 30 clear days?").matches
    assert not ask(graph, "What must the Supplier do under 30 days?").matches


def test_a_conflict_keeps_the_trigger_without_making_it_the_due_date():
    b = _duty("between one month and 45 days", DeadlineRule("after", "range"))
    limit, graph = _read(b)
    assert limit.date is limit.value is None
    assert b.text[slice(*limit.trigger)] == "December 31, 2028"
    match = only(ask(graph, "What must the Supplier do?").matches)
    assert "both limits" in only(match.notes)
    assert "one month and 45 days" in only(match.deadlines).text
    assert not ask(graph, "What must the Supplier do within 90 days?").matches


@pytest.mark.parametrize("period", ["[***] days", "[30] or [60] days", "1 month and 3 days"])
def test_no_single_offset_does_not_make_the_event_date_due(period):
    limit, graph = _read(_duty(period, DeadlineRule("after", "max")))
    assert limit.date is None
    assert limit.trigger
    assert "time filter" in only(only(find(graph, Query()).matches).notes)


def test_an_upper_notice_limit_is_not_a_minimum_notice():
    time = "no more than 30 days' notice"
    b = Builder(f"The Supplier shall give {time}.")
    b.add("obligation", b.text[:-1], actor="The Supplier", action="give", timing=time)
    b.add("deadline", time, DeadlineRule("notice", "max", days(30)), offset="30 days")
    limit, graph = _read(b)
    assert limit.relation == "before"
    assert not find(graph, Query(ahead=Length(30, "day"))).matches


@pytest.mark.parametrize("lead", ["under", "no more than", "within", "at most"])
def test_questions_about_a_maximum_gap_before_do_not_find_a_deadline_after(lead):
    _, graph = _read(_duty("within 5 days", DeadlineRule("after", "max", days(5))))
    assert ask(graph, f"What must the Supplier do {lead} 7 days?").matches
    answer = ask(graph, f"What must the Supplier do {lead} 7 days before delivery?")
    assert not answer.matches
    assert "time limit" in answer.reason


@pytest.mark.parametrize(
    ("amount", "rule"),
    [
        ("less than one month", DeadlineRule("after", "max", days(1, "month"))),
        ("less than 3.5 days", DeadlineRule("after", "max", days("3.5"))),
        ("less than zero days", DeadlineRule("after", "max", days(0))),
        (
            "at least 5 days but less than 5 days",
            Window("after", "range", days(5), offset_min=days(5)),
        ),
    ],
)
def test_a_strict_limit_that_cannot_be_counted_still_quotes_the_duty(amount, rule):
    _, graph = _read(_duty(amount, rule, upper_open=True))
    assert not find(graph, Query(within=Length(365, "day"))).matches
    match = only(ask(graph, "What must the Supplier do?").matches)
    assert amount in only(match.deadlines).text
    assert "time filter" in only(match.notes)


def test_a_larger_offset_span_keeps_the_warning_about_the_digits():
    b = _duty("less than thirty (20) days", DeadlineRule("after", "max", days(20)), upper_open=True)
    b.add("duration", "thirty (20) days", days(20))
    b.found[-1] = replace(b.found[-1], attributes=(("words_say", "30"),))
    _, graph = _read(b)
    match = only(ask(graph, "What must the Supplier do under 20 days?").matches)
    assert "the digits give 20" in only(match.notes)


@pytest.fixture(scope="module")
def deliveries():
    clauses = [
        ("file the report", "more than 7 days before delivery", "before", "min"),
        ("send the plan", "at least 7 days before delivery", "before", "min"),
        ("pay", "within 7 days after delivery", "after", "max"),
    ]
    b = Builder(" ".join(f"The Supplier shall {action} {time}." for action, time, *_ in clauses))
    for action, time, relation, limit in clauses:
        b.add(
            "obligation",
            f"The Supplier shall {action} {time}",
            actor="The Supplier",
            action=action,
            timing=time,
        )
        b.add("deadline", time, DeadlineRule(relation, limit, days(7)), trigger="delivery")
        if time.startswith("more"):
            b.found[-1] = replace(b.found[-1], attributes=(("lower_open", True),))
    return build_graph(b.facts())


@pytest.mark.parametrize(
    "cue",
    ["more than", "longer than", "greater than", "in excess of", "earlier than", "sooner than"],
)
def test_a_strict_notice_question_finds_only_the_longer_notice(deliveries, cue):
    answer = ask(deliveries, f"What must the Supplier do {cue} 7 days before delivery?")
    assert answer.query.ahead == Length(8, "day")
    assert "file the report" in only(answer.matches).quote.text


@pytest.mark.parametrize("cue", ["at least", "not under", "no fewer than", "no later than"])
def test_an_inclusive_notice_question_keeps_the_endpoint(deliveries, cue):
    answer = ask(deliveries, f"What must the Supplier do {cue} 7 days prior to delivery?")
    assert answer.query.ahead == Length(7, "day")
    assert "send the plan" in only(answer.matches).quote.text


def test_a_question_about_notice_does_not_lose_the_subject(deliveries):
    answer = ask(deliveries, "Must the Supplier give at least 7 days' written notice of delivery?")
    assert answer.query.ahead == Length(7, "day")
    assert not answer.matches


@pytest.mark.parametrize("cue", ["no longer than", "not in excess of", "not greater than"])
def test_an_allowance_after_delivery_cannot_answer_a_notice_question(deliveries, cue):
    lead = f"What must the Supplier do {cue} 7 days"
    assert "pay" in only(ask(deliveries, f"{lead} after delivery?").matches).quote.text
    answer = ask(deliveries, f"{lead} before delivery?")
    assert not answer.matches
    assert "time limit" in answer.reason


@pytest.mark.parametrize(
    "words",
    [
        "no sooner than 7 days before delivery",
        "not earlier than 7 days before delivery",
        "sooner than a month before delivery",
        "in excess of 7 days after delivery",
        "longer than 7 days after filing but before delivery",
        "more than 7 days but less than 9 days before delivery",
        "at least 7 and at most 9 days after delivery",
        "at most nine and no less than seven days before delivery",
        "at least 7 days before or after delivery",
        "at least 7 days\u2019 notice after delivery",
        "within 7 days after delivery or 10 days before filing",
        "within 7 days of delivery or within 10 days of filing",
        "within the next week before delivery",
        "7 days before delivery",
        "7 days before delivery and what if they do not",
        "7 days or less before delivery",
        "twenty (7) days before delivery",
        "exactly seven days after delivery",
    ],
)
def test_a_limit_the_question_cannot_express_does_not_return_all_duties(deliveries, words):
    answer = ask(deliveries, f"What must the Supplier do {words}?")
    assert not answer.matches
    assert not answer.closest
    assert "time limit" in answer.reason
