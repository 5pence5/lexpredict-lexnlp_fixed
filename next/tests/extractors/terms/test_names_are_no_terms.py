# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Drafting faults that were none: names, odd definitions and other capitals."""

from __future__ import annotations

import pytest

from lexnext.extractors.terms.analysis import analyze

TERMS = "1. In this Agreement:\n" + "".join(
    f"“{w}” means the {w.lower()} at the lake;\n" for w in ("Boat", "Lake", "Owner", "Race")
)


def said(text: str) -> set[tuple[str, str]]:
    found = analyze(f"{TERMS}2. The Owner opens the Lake for the Race and each Boat.\n{text}")
    return {(f.kind, f.subject) for f in found.findings}


@pytest.mark.parametrize(
    "text",
    [
        "3. The Marlow District Council sets the date. The Marlow District Council keeps a list.\n",
        "3. The Eastmere Rowing Club (Team) rows. The Team pays. The Team cleans each Boat.\n",
        "3. ‘Start Day” means May. The Start Day is fixed. After the Start Day the Owner pays.\n",
        "Lake Fund\tthe money kept\n3. The Lake Fund pays. The Owner fills the Lake Fund.\n",
        "3. “Repair Yard” means the yard. The Owner takes each Boat to the repair yard.\n",
    ],
)
def test_nothing_is_said(text: str) -> None:
    assert not {f for f in said(text) if f[0] in {"undefined_term", "unused_term"}}


def test_a_real_gap_is_still_said() -> None:
    text = "3. The Owner pays the Lake Levy each May. The Lake Levy is due on the Race day.\n"
    assert any(kind == "undefined_term" for kind, _ in said(text))
