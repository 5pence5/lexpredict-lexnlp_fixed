"""The rules that decide whether labels agree with a find, on a made-up contract."""

import random
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

import pytest

from lexnext import (
    Candidate,
    DateValue,
    DurationValue,
    Engine,
    ExtractorSpec,
    MoneyValue,
    Part,
    RangeValue,
    Registry,
    TextValue,
)
from lexnext.calibration import Scored
from lexnext.core.plugins import Context
from lexnext.core.views import TextView
from tools.calibration.contracts import chance_gap, held_out, judge, observations, report

TEXT = (
    "Oak Ltd shall pay Elm Ltd $500 within 30 days of 1 March 2024. "
    "Neither party may assign. We follow the Data Act of 5 May 2018."
)


def at(words: str) -> dict[str, int]:
    start = TEXT.index(words)
    return {"start": start, "end": start + len(words)}


CONTRACT: dict[str, Any] = {
    "id": "c",
    "group": "oak",
    "type": "supply",
    "text": TEXT,
    "parties": [
        {"id": "p1", "name": "Oak Ltd", "mentions": [at("Oak Ltd")]},
        {"id": "p2", "name": "Elm Ltd", "mentions": [at("Elm Ltd")]},
    ],
    "times": [
        {"kind": "duration", "value": "30", "unit": "day", "at": at("30 days")},
        {"kind": "date", "value": "2024-03-01", "at": at("1 March 2024")},
    ],
    "amounts": [{"kind": "fixed", "value": "500", "currency": "USD", "at": at("$500")}],
    "norms": [
        {
            "type": "obligation",
            "trigger": at("shall"),
            "action": at("pay Elm Ltd $500"),
            "bearers": ["p1"],
        },
        {
            "type": "prohibition",
            "trigger": at("Neither party may"),
            "action": at("assign"),
            "bearers": ["p1", "p2"],
        },
    ],
}


class Says:
    """An extractor that says what it is told to."""

    def __init__(self, *finds: Candidate) -> None:
        self.spec = ExtractorSpec(
            id="says.it",
            version="1.0.0",
            kinds=frozenset(f.kind for f in finds),
            locales=frozenset({"en"}),
        )
        self._finds = finds

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        yield from self._finds


def rows(kind: str, words: str, value: Any, **parts: str) -> list[dict[str, Any]]:
    registry = Registry()
    find = Candidate(
        kind=kind,
        **at(words),
        value=value,
        rule_id="r",
        parts=tuple(Part(role, **at(said)) for role, said in parts.items()),
    )
    registry.add(Says(find))
    return judge(CONTRACT, Engine(registry).extract(TEXT, locale="en", overlaps="all"))


def days(low: int, high: int) -> RangeValue:
    return RangeValue(DurationValue(Decimal(low), "day"), DurationValue(Decimal(high), "day"))


@pytest.mark.parametrize(
    ("kind", "words", "value", "right"),
    [
        ("date", "1 March 2024", DateValue(2024, 3, 1), True),
        ("date", "1 March 2024", DateValue(2024, 1, 3), False),
        ("duration", "30 days", DurationValue(Decimal(30), "day"), True),
        ("duration", "30 days", DurationValue(Decimal(30), "month"), False),
        ("duration", "30 days", DurationValue(Decimal(30), "day", business=True), False),
        ("duration", "30 days", days(20, 30), True),
        ("duration", "30 days", days(20, 40), False),
        ("money", "$500", MoneyValue(Decimal(500), "USD"), True),
        ("money", "$500", MoneyValue(Decimal(5), "USD"), False),
        ("money", "$500", MoneyValue(Decimal(500), "CAD"), False),
        ("mention.party", "Oak Ltd", None, True),
        ("mention.party", "Data Act", None, False),
    ],
)
def test_place_and_value_must_both_agree(kind: str, words: str, value: Any, right: bool) -> None:
    (row,) = rows(kind, words, value)
    assert row["correct"] is right


@pytest.mark.parametrize(
    ("kind", "trigger", "actor", "right"),
    [
        ("obligation", "shall", "Oak Ltd", True),
        ("obligation", "shall", "Elm Ltd", False),
        ("prohibition", "shall", "Oak Ltd", False),
        ("prohibition", "may", "Neither party", True),
        ("prohibition", "may", "Oak Ltd", True),
        ("obligation", "follow", "We", False),
    ],
)
def test_a_duty_needs_the_right_type_and_party(
    kind: str, trigger: str, actor: str, right: bool
) -> None:
    (row,) = rows(kind, trigger, TextValue(trigger), trigger=trigger, actor=actor)
    assert row["correct"] is right


def test_what_the_labels_leave_out_is_not_counted() -> None:
    assert rows("date", "5 May 2018", DateValue(2018, 5, 5)) == []
    assert rows("mention.party", "We", None) == []
    assert rows("term.use", "Oak Ltd", None) == []


def test_every_find_is_scored_by_a_model_that_never_saw_its_contract() -> None:
    (row,) = rows("mention.party", "Oak Ltd", None)
    many = [row | {"unit": f"u{i}", "doc": f"d{i}", "correct": i != 0} for i in range(10)]
    scored = held_out(observations(many))["mention.party"]
    assert len(scored) == 10
    wrong = next(s for s in scored if not s.correct)
    assert wrong.confidence > max(s.confidence for s in scored if s.correct) - 0.05
    assert "mention.party" in report({"mention.party": scored})


def test_honest_scores_show_a_gap_by_chance_that_shrinks() -> None:
    rng = random.Random(1)
    few, many = ([Scored(rng.random(), True, "u") for _ in range(count)] for count in (30, 3000))
    assert chance_gap(few, 50) > 3 * chance_gap(many, 50)
