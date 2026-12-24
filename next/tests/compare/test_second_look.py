"""Tests of the second look by a language model. No model runs here."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from lexnext.ai.errors import ModelError
from lexnext.ai.models import Destination, Reply, Request
from lexnext.compare import SecondLook, compare
from lexnext.compare.__main__ import main
from lexnext.compare.report import to_html, to_markdown
from lexnext.compare.second_look import passages

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

OLD = """1. Payment. The Customer shall pay each invoice within 30 days of receipt.

2. Support. The Supplier shall promptly fix every fault that the Customer reports.
"""
NEW = """1. Payment. The Customer shall pay each invoice within 60 days of receipt.

2. Support. The Supplier shall swiftly repair every fault that the Customer reports.
"""


class Fake:
    """Answers from a function of the request."""

    name = "fake"
    destination = Destination("localhost", True)
    allow_send_to = None
    context_tokens = 8192

    def __init__(self, answer: Callable[[Request], str], finish: str = "done") -> None:
        self.answer, self.finish = answer, finish
        self.requests: list[Request] = []

    def generate(self, request: Request) -> Reply:
        self.requests.append(request)
        return Reply(text=self.answer(request), model="fake", finish=self.finish)  # type: ignore[arg-type]


def say(effect: str, verdict: object) -> str:
    return json.dumps({"effect": effect, "verdict": verdict})


def by_clause(request: Request) -> str:
    if "invoice" in request.document:
        return say("The Customer gets 60 days to pay instead of 30.", 9)
    return say("The Supplier's duty to fix faults stays the same.", 1)


def test_sets_aside_wording_and_explains_the_rest() -> None:
    result = compare(OLD, NEW, second_look=SecondLook(Fake(by_clause)))
    plain = compare(OLD, NEW)
    assert len(result.substantive) == len(plain.substantive)
    first = result.ranked()[0]
    assert first.in_practice == "The Customer gets 60 days to pay instead of 30."
    assert first.rating == 9
    assert not first.set_aside
    assert result.set_aside
    assert all("fault" in c.in_practice for c in result.set_aside)
    assert result.ranked()[-1].set_aside


def test_nothing_is_hidden_from_the_reports() -> None:
    result = compare(OLD, NEW, second_look=SecondLook(Fake(by_clause)))
    for report in (to_markdown(result), to_html(result)):
        assert "Probably only wording" in report
        assert "60 days to pay instead of 30" in report
    data = result.to_dict()["changes"]
    assert [c["rating"] for c in data if c["set_aside"]]
    assert "Probably only wording" not in to_markdown(compare(OLD, NEW))


@pytest.mark.parametrize(
    "reply",
    ["", "[]", "{", say("x", 10), say("x", True), say("x", "1"), json.dumps({"verdict": 0})],
)
def test_a_useless_reply_leaves_the_change_as_it_was(reply: str) -> None:
    assert compare(OLD, NEW, second_look=SecondLook(Fake(lambda _: reply))) == compare(OLD, NEW)


def test_a_reply_that_was_cut_short_is_not_used() -> None:
    model = Fake(lambda _: say("Nothing changes.", 0), finish="length")
    assert not compare(OLD, NEW, second_look=SecondLook(model)).set_aside


def test_a_sentence_with_a_made_up_figure_is_dropped() -> None:
    model = Fake(lambda _: say("The Customer gets 90 days to pay.", 8))
    result = compare(OLD, NEW, second_look=SecondLook(model))
    assert {c.in_practice for c in result.substantive} == {""}
    assert {c.rating for c in result.substantive} == {8}


@pytest.mark.parametrize("fatal", [True, False])
def test_model_errors(fatal: bool) -> None:
    def fail(_: Request) -> str:
        raise ModelError("gone", "no model", fatal=fatal)

    look = SecondLook(Fake(fail))
    if fatal:
        with pytest.raises(ModelError):
            compare(OLD, NEW, second_look=look)
    else:
        assert compare(OLD, NEW, second_look=look) == compare(OLD, NEW)


def test_passages_mark_the_change_and_find_the_other_side() -> None:
    old = "1. Term. This Agreement lasts for two years from the Start Date. It then ends.\n"
    new = (
        "1. Term. This Agreement lasts for two years from the Start Date, unless the Supplier "
        "ends it sooner. It then ends.\n"
    )
    result = compare(old, new)
    change = next(c for c in result.substantive if "sooner" in c.new_text)
    before, after = passages(result, change)
    assert "[[" in after
    assert "sooner" in after[after.index("[[") : after.index("]]")]
    assert "two years from the Start Date" in before


def test_progress_and_limits() -> None:
    seen: list[tuple[int, int]] = []
    look = SecondLook(Fake(by_clause), progress=lambda done, total: seen.append((done, total)))
    count = len(compare(OLD, NEW, second_look=look).substantive)
    assert seen == [(i, count) for i in range(1, count + 1)]
    with pytest.raises(ValueError, match="aside"):
        SecondLook(Fake(by_clause), aside=9)


def test_command_line_says_when_the_model_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(_: Request) -> str:
        raise ModelError("unreachable", "Ollama is not running", fatal=True)

    monkeypatch.setattr("lexnext.compare.__main__.Ollama", lambda _: Fake(fail))
    old, new = tmp_path / "old.txt", tmp_path / "new.txt"
    old.write_text(OLD, encoding="utf-8")
    new.write_text(NEW, encoding="utf-8")
    assert main([str(old), str(new), "--second-look", "some-model"]) == 2
    assert "Ollama is not running" in capsys.readouterr().err
    assert main([str(old), str(new)]) == 1


def test_one_swap_in_many_places_is_listed_once() -> None:
    clauses = [
        "The Supplier shall repair each machine.",
        "The Supplier shall insure the goods against loss.",
        "The Supplier shall train the operators every year.",
    ]
    old = "".join(f"{n}. {text}\n\n" for n, text in enumerate(clauses, 1))
    old += "4. The Agent and the Supplier may meet at any time.\n"
    new = old.replace("The Supplier shall", "The Agent shall")
    result = compare(old, new)
    swaps = [g for g in result.grouped() if len(g) > 1]
    assert [len(g) for g in swaps] == [3]
    assert sum(len(g) for g in result.grouped()) == len(result.substantive)
    assert "3 places: 1, 2, 3" in to_markdown(result)
    assert "3 places</summary>" in to_html(result)


def test_the_same_new_amount_is_listed_for_each_clause() -> None:
    old = "1. The fee is $500 per month.\n\n2. The late payment penalty is $500.\n"
    result = compare(old, old.replace("$500", "$900"))
    assert [len(g) for g in result.grouped()] == [1, 1]
