# SPDX-License-Identifier: MIT
"""A clause ends before the next label outside its own subtree."""

from __future__ import annotations

import random

from .. import records


def _row(key: int, parent: int | None, start: int) -> dict:
    return {"id": str(key), "parent": None if parent is None else str(parent), "at": {"start": start}}


def _ends(clauses: list[dict], text: str, end: int) -> dict[str, dict]:
    """Small independent oracle using sets of ancestors, including out-of-order labels."""
    ordered = sorted(clauses, key=lambda row: row["at"]["start"])
    parents = {row["id"]: row["parent"] for row in clauses}
    paths = {}
    for name in parents:
        ancestors = set()
        step = parents[name]
        while step is not None:
            ancestors.add(step)
            step = parents[step]
        paths[name] = ancestors
    expected = {}
    for i, row in enumerate(ordered):
        name = row["id"]
        start = row["at"]["start"]
        last = end if start < end else len(text.rstrip())
        for other in ordered[i + 1 :]:
            if name not in paths[other["id"]]:
                if other["at"]["start"] > start:
                    last = min(last, other["at"]["start"])
                break
        quote = text[start:last].rstrip()
        expected[name] = {"start": start, "end": start + len(quote), "quote": quote}
    return expected


def test_clause_quotes_follow_source_order_and_the_parent_tree() -> None:
    rng = random.Random(6153)
    text = "Clause € two\t\n" * 24
    for size in range(30):
        for _ in range(12):
            rows = [
                _row(i, rng.randrange(i) if i and rng.random() < 0.8 else None, rng.randrange(24) * 14)
                for i in range(size)
            ]
            rng.shuffle(rows)
            limit = rng.choice((0, 79, len(text), len(text.rstrip())))
            expected = _ends(rows, text, limit)
            records._clause_ends(rows, text, limit, records._subtrees(rows))
            assert {row["id"]: row["at"] for row in rows} == expected


def test_missing_parent_and_a_cycle_with_a_dependent_clause_are_different() -> None:
    data = {layer: [] for layer in records.LAYERS}
    data["clauses"] = [_row(i, parent, i) for i, parent in enumerate([1, 0, 1, None, 99, 4])]
    problems = records._graph(data)
    assert len(problems) == 4
    assert any("clauses 4: parent" in p and "not found" in p for p in problems)
    assert [p for p in problems if "inside itself" in p] == [f"clauses {i}: is inside itself" for i in range(3)]


def test_deeply_nested_sections_need_no_recursion() -> None:
    size = 1500
    text = "x " * size
    data = {layer: [] for layer in records.LAYERS}
    rows = [_row(i, i - 1 if i else None, i * 2) for i in range(size)]
    data["clauses"] = rows
    assert not records._graph(data)
    records._clause_ends(rows, text, len(text) - 1, records._subtrees(rows))
    assert all(row["at"]["quote"] == text[i * 2 : -1] for i, row in enumerate(rows))
