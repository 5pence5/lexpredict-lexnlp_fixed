"""What an amount is for, by a small linear model over the words around it.

The word lists in :mod:`.meaning` give a first opinion. This model weighs that opinion together with
the nearby words, and was trained on labels made by AI readers. Weights are in ``purpose.json``. It
needs nothing beyond the standard library, and also says which words decided.
"""

from __future__ import annotations

import json
from collections.abc import Container, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from importlib.resources import files
from math import exp
from typing import NamedTuple

from .read import Token

__all__ = ["Amount", "Feature", "PurposeModel", "features", "load_model"]

_BEFORE, _AFTER = 60, 40
_NEAR = 4
_TOP = 8


@dataclass(frozen=True, slots=True)
class Amount:
    """An amount to be explained: its tokens, and where the calculation around it ends."""

    first: int
    last: int
    end: int
    form: str
    value: Decimal | None = None


class Feature(NamedTuple):
    """One observation, how strongly it holds, and the token range it came from."""

    name: str
    strength: float
    first: int = 0
    last: int = 0


def features(
    tokens: Sequence[Token],
    inside: Mapping[int, int],
    amount: Amount,
    opinions: Mapping[str, float],
    bound: str,
) -> Iterator[Feature]:
    """Describe the surroundings of one amount.

    ``inside`` holds the tokens that belong to any amount, and ``opinions`` what the word lists
    make of it.
    """
    form = amount.form
    yield Feature("bias", 1.0)
    yield Feature(f"form={form}", 1.0)
    yield Feature(f"bound={bound}", 0.5)
    if amount.value is not None:
        magnitude = amount.value.adjusted() + (2 if form == "percent" else 0)
        digits = max(1, magnitude + 1) if amount.value else 1
        yield Feature(f"size={form}{digits}", 1.0)
        if form == "percent" and amount.value >= Decimal("0.5"):
            yield Feature("half", 1.0)
    best = max(opinions.values(), default=0.0)
    for name, score in opinions.items():
        yield Feature(f"list={name}", score / best)
        if score == best:
            yield Feature(f"first={name}", 1.0)
    if not opinions:
        yield Feature("list=none", 1.0)

    def word(k: int) -> str:
        if k in inside:
            return "#"
        return "0" if tokens[k].kind == "num" else tokens[k].low

    sentence = tokens[amount.first].sentence
    sides = (
        ("b", range(amount.first - 1, max(-1, amount.first - 1 - _BEFORE), -1)),
        ("a", range(amount.last, min(len(tokens), amount.last + _AFTER))),
    )
    for side, places in sides:
        previous = ""
        for n, k in enumerate(places):
            this = word(k)
            weight = 0.35
            if tokens[k].sentence == sentence:
                weight = 1.0 if n < 12 else 0.6
            yield Feature(f"{side}:{this}", weight, k, k + 1)
            yield Feature(f"w:{this}", weight, k, k + 1)
            if n < _NEAR:
                yield Feature(f"{side}n:{this}", 1.0, k, k + 1)
            if previous:
                pair = f"{this} {previous}" if side == "b" else f"{previous} {this}"
                begin = k if side == "b" else k - 1
                yield Feature(f"w:{pair}", weight, begin, begin + 2)
                if n < _NEAR + 2:
                    yield Feature(f"{side}n:{pair}", 1.0, begin, begin + 2)
            previous = this
    for k in range(amount.last, amount.end):
        yield Feature(f"in:{word(k)}", 0.7, k, k + 1)
    for k in range(min(_TOP, len(tokens))):
        yield Feature(f"top:{word(k)}", 0.4, k, k + 1)


class PurposeModel:
    """A linear model with one set of weights for each purpose."""

    def __init__(self, labels: Sequence[str], weights: Mapping[str, Sequence[float]]) -> None:
        """``weights`` lists, for each feature, label number and weight by turns."""
        self.labels = tuple(labels)
        self.weights = {
            name: tuple(zip(map(int, row[::2]), row[1::2], strict=True))
            for name, row in weights.items()
        }

    def predict(
        self, found: Iterator[Feature], ruled_out: Container[str] = ()
    ) -> tuple[str, int, int, float]:
        """Return the best purpose, the token range that spoke most for it, and its probability.

        A purpose in ``ruled_out`` is never returned.
        """
        weights = self.weights
        strongest: dict[str, Feature] = {}
        for feature in found:
            name, strength, _, _ = feature
            if name not in weights:
                continue
            known = strongest.get(name)
            if known is None or strength > known.strength:
                strongest[name] = feature
        scores = [0.0] * len(self.labels)
        for feature in strongest.values():
            strength = feature.strength
            for label, weight in weights[feature.name]:
                scores[label] += weight * strength
        open_to = [n for n, label in enumerate(self.labels) if label not in ruled_out]
        top = max(open_to, key=scores.__getitem__)
        total = sum(exp(s - scores[top]) for s in scores)
        first = last = 0
        most = 0.0
        for feature in strongest.values():
            if not feature.last:
                continue
            for label, weight in weights[feature.name]:
                if label == top and (gain := weight * feature.strength) > most:
                    most, first, last = gain, feature.first, feature.last
        return self.labels[top], first, last, 1 / total


@cache
def load_model() -> PurposeModel:
    """Read the weights, once, when they are first needed."""
    data = json.loads(files(__package__).joinpath("purpose.json").read_text(encoding="utf-8"))
    return PurposeModel(data["labels"], data["weights"])
