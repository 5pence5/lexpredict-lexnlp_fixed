# SPDX-License-Identifier: MIT
"""Nested, coincident and crossing ranges can all occur in one contract."""

from random import Random

import pytest

from lexnext.graph import Clause, Deadline, Facts, build_graph
from lexnext.graph.intervals import Smallest, Within

from .helpers import at, norm


@pytest.mark.parametrize("count", [0, 1, 2, 15, 16, 17, 48, 127])
def test_indexed_results_match_exhaustive_search(count):
    rng = Random(256 + count)
    items = []
    for i in range(count):
        s = rng.randrange(32)
        items.append((s, rng.randrange(s + 1, 36), i))
    container = Smallest(items)
    spans = Within(iter(items))
    for start in range(38):
        for end in range(start + 1, 39):
            matches = [(b - a, n) for a, b, n in items if a <= start and end <= b]
            closest = min(matches)[1] if matches else None
            assert container.around(start, end) == closest
            overlap = sorted(i for i in items if i[0] < end and start < i[1])
            assert spans.overlapping(start, end) == overlap


def test_prefer_first_item_of_equal_width_even_when_it_starts_later():
    first = object()
    second = object()
    last = object()
    items = [(15, 30, first), (10, 25, second), (15, 30, last)]
    index = Smallest(items)
    assert index.around(15, 25) is first
    assert index.around(14, 25) is second
    assert index.around(11, 26) is None
    assert Within(items).overlapping(20, 22) == [items[1], items[0], items[2]]


def test_long_span_does_not_hide_sparse_later_overlaps():
    items = [(0, 10_000, "whole")]
    items.extend((i, i + 2, str(i)) for i in range(0, 10_000, 3))
    index = Within(items)
    assert index.overlapping(9_002, 9_003) == [items[0]]
    assert index.overlapping(9_001, 9_004) == [items[0], items[3001], items[3002]]


def test_shared_ancestors_can_be_checked_in_either_input_order():
    depth = 1_200
    clauses = tuple(
        Clause(
            id=str(n), start=n, end=2 * depth - n, parent=str(n - 1) if n else None, label=str(n)
        )
        for n in range(depth)
    )
    for order in (clauses, clauses[::-1]):
        Facts(doc="contract", text="x" * (depth * 2), clauses=order).check()


def test_cycle_in_later_branch_is_still_found():
    clauses = tuple(
        Clause(id=name, start=0, end=1, parent=parent, label=name)
        for name, parent in (("a", None), ("b", "a"), ("c", "b"), ("d", "e"), ("e", "d"))
    )
    with pytest.raises(ValueError, match="Clause 'd': is its own ancestor"):
        Facts(doc="contract", text="x", clauses=clauses).check()


def test_opening_deadline_prefers_shorter_duty_at_first_start():
    text = "By 1 May 2027, Jones shall paint and seal the floor."
    when = at(text, "By 1 May 2027")
    limit = Deadline(id="d", start=when[0], end=when[1], date="2027-05-01", relation="by")
    # The longer record sorts first by action, despite ending later.
    long = norm(text, "long", "Jones shall paint and seal the floor", action="paint and seal")
    short = norm(text, "short", "Jones shall paint and seal", action="seal")
    graph = build_graph(Facts(doc="doc", text=text, norms=(long, short), deadlines=(limit,)))
    assert [e.source for e in graph.into("d", "due")] == ["short"]


def test_repeated_act_prefers_first_duty_if_identical_ranges_precede_it():
    first = "Jones shall paint and seal"
    text = f"{first}. Jones will do this by 1 May 2027."
    when = at(text, "by 1 May 2027")
    limit = Deadline(id="d", start=when[0], end=when[1], date="2027-05-01", relation="by")
    one = norm(text, "paint", first, action="paint")
    two = norm(text, "seal", first, action="seal")
    graph = build_graph(Facts(doc="doc", text=text, norms=(two, one), deadlines=(limit,)))
    assert [e.source for e in graph.into("d", "due")] == ["paint"]
