# SPDX-License-Identifier: MIT
"""Keep retrieval scores distinct from the accuracy of a graph answer."""

from pathlib import Path

import pytest

from lexnext.graph import PickedFact

from .score_picks import measure, score, show


def passage(start: int, end: int) -> PickedFact:
    return PickedFact("passage", start, end, "x" * (end - start), "", None, 0.8)


def test_one_pick_may_cover_several_actions_but_an_action_counts_only_once() -> None:
    targets = {"a": (10, 20), "b": (20, 30), "c": (31, 36)}
    count, missed = measure(targets, (passage(0, 14), passage(14, 25), passage(25, 31)))
    assert missed == ["c"]
    assert count["first"] == 0
    assert count["any"] == 1
    assert count["complete"] == 0
    assert count["found"] == count["relevant"] == 2
    assert count["picks"] == count["targets"] == 3
    assert count["characters"] == 31


def test_no_picks_is_only_a_correct_refusal_when_there_are_no_targets() -> None:
    assert measure({}, ())[0]["empty"] == 1
    assert measure({}, (passage(0, 10),))[0]["empty"] == 0
    count, missed = measure({"a": (1, 10)}, ())
    assert count["complete"] == count["empty"] == 0
    assert missed == ["a"]


def test_an_empty_split_does_not_require_any_questions_or_contracts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "split.json").write_text('{"dev": [], "holdout": ["other"]}', encoding="utf-8")
    show(score(tmp_path))
    assert capsys.readouterr().out == "dev  0 questions\n"
