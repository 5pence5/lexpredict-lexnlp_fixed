# SPDX-License-Identifier: MIT
"""A model may point at words. It may not write any, and doubt means no change."""

from __future__ import annotations

import json
from typing import Any

import pytest

from lexnext.graph.amend_apply import consolidate
from lexnext.graph.amend_ask import AskModel, Helper, Pointed, Puzzle, check
from lexnext.graph.amend_read import read_amendment
from lexnext.graph.facts import Clause, Facts

CLAUSE = "2.1 The Tenant shall pay the rent on Monday and the rates on Friday."
ORDER = 'The rent day in Section 2.1 is moved: "the rent on Tuesday" now applies.'
PUZZLE = Puzzle(amendment=ORDER, clause=CLAUSE, label="2.1")
GOOD = {
    "kind": "replace",
    "old_start": "the rent on Monday",
    "old_end": "the rent on Monday",
    "after": "",
    "new_start": "the rent on Tuesday",
    "new_end": "the rent on Tuesday",
}


class Fake:
    """Gives fixed replies and keeps what it was asked."""

    def __init__(self, *replies: object) -> None:
        self.replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]
        self.seen: list[str] = []

    def __call__(self, system: str, text: str, schema: dict[str, Any], limit: int) -> str:
        assert "never write" in system
        assert limit > 0
        assert schema["type"] == "object"
        self.seen.append(text)
        return self.replies[len(self.seen) - 1]


def test_two_equal_answers_count() -> None:
    fake = Fake(GOOD, GOOD)
    found = AskModel(fake)(PUZZLE)
    assert found is not None
    assert CLAUSE[slice(*found.old)] == "the rent on Monday"
    assert found.new is not None
    assert ORDER[slice(*found.new)] == "the rent on Tuesday"
    assert fake.seen[0] != fake.seen[1]


@pytest.mark.parametrize(
    "second",
    [
        GOOD | {"old_end": "the rates on Friday"},
        GOOD | {"kind": "delete"},
        {"kind": "none"},
        "not JSON",
        "[]",
    ],
)
def test_two_different_answers_do_not(second: object) -> None:
    assert AskModel(Fake(GOOD, second))(PUZZLE) is None


@pytest.mark.parametrize(
    "said",
    [
        GOOD | {"old_start": "the rent on Sunday"},  # not in the clause
        GOOD | {"old_start": "the", "old_end": "the rent on Monday"},  # there more than once
        GOOD | {"new_start": "the rent on Wednesday"},  # its own words
        GOOD | {"old_start": "the rates on Friday"},  # the end comes before the start
        GOOD | {"old_start": None},
        GOOD | {"old_start": "..."},
        {"kind": "insert", "after": "on"},
        {"kind": "rewrite"},
        {},
    ],
)
def test_words_that_cannot_be_found_once(said: dict[str, Any]) -> None:
    assert check(PUZZLE, said) is None


def test_insert_and_delete() -> None:
    at = CLAUSE.index(" and the rates")
    said = {
        "kind": "insert",
        "after": "rent on Monday",
        "new_start": "Tuesday",
        "new_end": "Tuesday",
    }
    found = check(PUZZLE, said)
    assert found == Pointed("insert", (at, at), found.new if found else None)
    gone = check(PUZZLE, GOOD | {"kind": "delete"})
    assert gone is not None
    assert gone.new is None


def test_long_texts_are_not_shown() -> None:
    fake = Fake()
    assert AskModel(fake)(Puzzle(ORDER, CLAUSE * 200, "2.1")) is None
    assert not fake.seen


BASE = f"LEASE\n\n{CLAUSE}\n\n2.2 The Landlord may enter.\n"
VAGUE = (
    "AMENDMENT\n\nThis Amendment is made on 3 March 2021 and amends the Lease.\n\n"
    'Section 2.1 is amended so that the Tenant pays "the rent on Tuesday" from now on.\n'
)


def changed(helper: Helper | None) -> tuple[str, int]:
    first, second = BASE.index("2.1"), BASE.index("2.2")
    clauses = (
        Clause(id="a", start=first, end=second - 2, label="2.1", heading="", parent=None),
        Clause(id="b", start=second, end=len(BASE) - 1, label="2.2", heading="", parent=None),
    )
    base = Facts(doc="base", text=BASE, clauses=clauses)
    pair = Facts(doc="a1", text=VAGUE, clauses=()), read_amendment(VAGUE)
    result = consolidate(base, [pair], None, helper)
    return result.text, len(result.problems)


def test_a_vague_change_stays_open_without_a_sure_answer() -> None:
    assert changed(None) == (BASE, 1)
    assert changed(lambda _: None) == (BASE, 1)


def test_a_sure_answer_is_carried_out_and_traced() -> None:
    text, open_points = changed(AskModel(Fake(GOOD, GOOD)))
    assert text == BASE.replace("the rent on Monday", "the rent on Tuesday")
    assert open_points == 0
