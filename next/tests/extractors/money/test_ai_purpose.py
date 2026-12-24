"""A second opinion on what an amount is for. Both models here are stand-ins."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, cast

import pytest

from lexnext.ai import Destination, ModelError, Reply, SendingNotAllowedError
from lexnext.extractors.money.ai_purpose import SecondOpinion
from lexnext.extractors.money.encoder import PurposeEncoder
from tests.ai.fakes import Fake

TEXT = "Supply Agreement\n\nRebates\nThe Supplier credits the Buyer with $500 a year."
PLACE = (TEXT.index("$500"), TEXT.index("$500") + 4)


class Small:
    """Gives the same chances to every amount."""

    labels = ("fee", "discount", "other")
    version = "3.0.0.abc"

    def __init__(self, *chances: float) -> None:
        self._chances = chances

    def chances(self, _: str, amounts: Sequence[object]) -> list[tuple[float, ...]]:
        return [self._chances] * len(amounts)


def reader(chances: Sequence[float], model: Fake) -> SecondOpinion:
    return SecondOpinion(cast("PurposeEncoder", Small(*chances)), model)


def test_a_sure_answer_is_not_checked() -> None:
    model = Fake({"purpose": "discount"})
    assert reader((0.6, 0.3, 0.1), model)(TEXT, [PLACE]) == [("fee", 0.6)]
    assert model.requests == []


def test_the_second_model_can_settle_a_doubt() -> None:
    [(purpose, probability)] = reader((0.4, 0.35, 0.25), Fake({"purpose": "discount"}))(
        TEXT, [PLACE]
    )
    assert purpose == "discount"
    assert probability == pytest.approx(0.5)


def test_an_unlikely_pick_does_not_win() -> None:
    [(purpose, _)] = reader((0.45, 0.5 - 0.02, 0.07), Fake({"purpose": "other"}))(TEXT, [PLACE])
    assert purpose == "discount"


def test_the_model_sees_what_stands_above() -> None:
    model = Fake({"purpose": "fee"})
    reader((0.4, 0.35, 0.25), model)(TEXT, [PLACE])
    [request] = model.requests
    assert request.document.startswith("Document begins: Supply Agreement")
    assert "with >>>$500<<< a year." in request.document
    assert "discount (discount, credit, rebate)" in request.system


@pytest.mark.parametrize("said", ["no idea", {"purpose": "rent"}, {}, []])
def test_a_bad_answer_is_an_error(said: str | dict[str, str] | list[str]) -> None:
    with pytest.raises(ModelError):
        reader((0.4, 0.35, 0.25), Fake(said))(TEXT, [PLACE])


@pytest.mark.parametrize("finish", ["length", "refusal"])
def test_only_a_finished_answer_can_vote(finish: Literal["length", "refusal"]) -> None:
    model = Fake(Reply('{"purpose":"discount"}', "second", finish=finish))
    with pytest.raises(ModelError, match="finish"):
        reader((0.4, 0.35, 0.25), model)(TEXT, [PLACE])


def test_another_machine_needs_consent() -> None:
    away = Destination("api.example.com", on_this_machine=False)
    with pytest.raises(SendingNotAllowedError):
        reader((1.0, 0.0, 0.0), Fake({}, destination=away))
