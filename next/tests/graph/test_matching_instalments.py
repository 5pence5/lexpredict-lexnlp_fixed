# SPDX-License-Identifier: MIT
"""A payment filter can identify one row while preserving the entire schedule."""

from datetime import date

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Length,
    Query,
    ask,
    build_graph,
    describe,
    facts_from_result,
    find,
    to_markdown,
)

_OPEN = "Total fee: $550. Payment schedule: The Buyer shall pay the Seller as follows: "
_ROWS = "$150 on signing; $100 by 3 May 2030; $300 by 28 June 2030."
_MAY = date(2030, 5, 3)


def _read(rows=_ROWS):
    g = build_graph(facts_from_result(extract(_OPEN + rows, locale="en")))
    return ContractGraph.from_json(g.to_json())


def _matches(graph, query):
    (match,) = find(graph, query).matches
    for quote in match.matched_instalments:
        assert graph.quote(quote.span) == quote.text
        assert any(schedule.span.contains(quote.span) for schedule in match.amounts)
    return [q.text for q in match.matched_instalments]


def test_query_and_markdown_distinguish_the_matching_payment_from_the_total():
    graph = _read()
    answer = ask(graph, "Which payments are due by 3 May 2030?")
    (m,) = answer.matches
    assert [q.text for q in m.matched_instalments] == ["$100 by 3 May 2030"]
    assert [q.text for q in m.amounts] == [_OPEN + _ROWS]
    assert len(m.deadlines) == 3
    assert 'Matching instalment: "$100 by 3 May 2030"' in to_markdown(answer)
    assert not describe(graph, m.duty).matched_instalments
    assert not _matches(graph, Query())
    assert _matches(graph, Query(due_by=date.max)) == ["$100 by 3 May 2030", "$300 by 28 June 2030"]


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ("$150 before 4 May 2030; $400 on or after 1 May 2030.", ["$150 before 4 May 2030"]),
        (
            "50% ($275) by 3 May 2030. 50% ($275) by 5 May 2030.",
            ["50% ($275) by 3 May 2030"],
        ),
        ("$200 by 3 May 2030; $350 by 3 May 2030.", ["$200 by 3 May 2030", "$350 by 3 May 2030"]),
    ],
)
def test_calendar_cutoff_keeps_each_qualifying_row_once(rows, expected):
    assert _matches(_read(rows), Query(due_by=_MAY)) == expected


def test_duration_can_filter_shares_and_exclude_an_exact_limit():
    rows = "15% payable within 2 days of signing; and 85% payable within 1 week of delivery."
    graph = _read(rows)
    week = Length(7, "day")
    assert _matches(graph, Query(within=week)) == [
        "15% payable within 2 days of signing",
        "85% payable within 1 week of delivery",
    ]
    assert _matches(graph, Query(within=week, strict_within=True)) == [
        "15% payable within 2 days of signing"
    ]


def test_blank_prices_stay_blank_even_in_a_matching_row():
    rows = "$[***] within 5 days of approval; $[***] within 10 days of dispatch."
    m = find(_read(rows), Query(within=Length(7, "day"))).matches[0]
    assert [q.text for q in m.matched_instalments] == ["$[***] within 5 days of approval"]
    assert "blank" in " ".join(m.notes)


def test_a_month_may_fit_but_is_not_a_definite_thirty_day_match():
    graph = _read("$150 within 1 month of signing; $400 within 7 days of delivery.")
    assert _matches(graph, Query(within=Length(30, "day"))) == ["$400 within 7 days of delivery"]
    graph = _read("$150 within 1 month of signing; $400 within 2 months of delivery.")
    (m,) = find(graph, Query(within=Length(30, "day"))).matches
    assert not m.matched_instalments
    assert "calendar" in " ".join(m.notes)


def test_filters_can_match_a_duty_via_different_time_limits():
    graph = _read("$150 by 3 May 2030. $400 within 7 days of delivery.")
    (m,) = find(graph, Query(within=Length(7, "day"), due_by=_MAY)).matches
    assert not m.matched_instalments
    assert "Different instalments" in " ".join(m.notes)


@pytest.mark.parametrize("event", [None, 1, [], ["wrong", 20], [5, 5], [-1, 5], [81, 1_000]])
def test_missing_or_inconsistent_payment_times_do_not_assert_a_match(event):
    data = _read().to_dict()
    for edge in data["edges"]:
        if edge["rule"] == "instalments":
            if event is None:
                edge["attrs"].pop("payment_time", None)
            else:
                edge["attrs"]["payment_time"] = event
    graph = ContractGraph.from_dict(data)
    (m,) = find(graph, Query(due_by=_MAY)).matches
    assert not m.matched_instalments
    assert m.amounts[0].text == _OPEN + _ROWS
