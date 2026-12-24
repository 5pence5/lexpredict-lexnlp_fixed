"""Add a second model's opinion of each claim to its measured confidence."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from .algebra import invert, logit, multiply, sigmoid
from .fit import Claim, Estimate
from .observations import Observation

_RIDGE: Final = 1.0
"""Pulls the slopes towards 1 and 0: trust the confidence until the labels say otherwise."""
_STEPS: Final = 50


@dataclass(frozen=True, slots=True)
class SecondOpinion:
    """How much to trust another model that reads each claim beside the text.

    The model's own score is not a probability. This learns, on the log-odds
    scale, what the score adds to the confidence a claim already has.
    """

    model: str
    """The name and version of the model whose scores were measured."""
    kinds: frozenset[str]
    """The kinds it gave an opinion on. Other kinds keep their confidence."""
    base: float
    trust: float
    """Weight of the confidence without the second model."""
    weight: float
    """Weight of the second model's score. 0 if it did not help."""

    def missing(self, item: Observation) -> bool:
        """Say whether a claim still needs the second model's opinion."""
        return item.source.kind in self.kinds and item.opinion is None

    def apply(self, claims: Iterable[Claim]) -> list[Claim]:
        """Return the claims with the opinion worked into their confidence.

        Where the model could not say, the confidence stays as it was.

        Raises ``ValueError`` when an opinion is missing, or comes from another
        model than the one that was measured.
        """
        return [self._combine(claim) for claim in claims]

    def _combine(self, claim: Claim) -> Claim:
        item = claim.item
        if item.source.kind not in self.kinds:
            return claim
        if item.opinion is None:
            raise ValueError(f"a claim of kind {item.source.kind!r} has no second opinion")
        if item.opinion.model != self.model:
            raise ValueError(f"{self.model!r} was measured, not {item.opinion.model!r}")
        if item.opinion.score is None:
            return claim
        push = self.base + self.weight * logit(item.opinion.score)

        def shift(p: float) -> float:
            return sigmoid(self.trust * logit(p) + push)

        old = claim.estimate
        new = Estimate(shift(old.confidence), shift(old.low), shift(old.high), old.known_type)
        return replace(claim, estimate=new)

    def to_dict(self) -> dict[str, Any]:
        """Return a form that survives JSON."""
        return {
            "model": self.model,
            "kinds": sorted(self.kinds),
            "base": self.base,
            "trust": self.trust,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SecondOpinion:
        """Read what :meth:`to_dict` wrote."""
        return cls(
            data["model"], frozenset(data["kinds"]), data["base"], data["trust"], data["weight"]
        )


def fit_second(claims: Sequence[Claim]) -> SecondOpinion | None:
    """Learn from labelled claims what the second model adds. ``None`` if it gave no opinion.

    It must have read every claim of the kinds it covers. If only the doubtful
    ones were read, the numbers would not fit claims read later.
    """
    kinds = frozenset(
        c.item.source.kind
        for c in claims
        if c.item.opinion is not None and c.item.opinion.score is not None
    )
    if not kinds:
        return None
    rows: list[tuple[float, float, float]] = []
    right: list[bool] = []
    models: set[str] = set()
    for claim in claims:
        item = claim.item
        if item.source.kind not in kinds:
            continue
        if item.opinion is None:
            raise ValueError(f"some claims of kind {item.source.kind!r} have no second opinion")
        if item.correct is None:
            raise ValueError("measuring needs claims that somebody marked right or wrong")
        models.add(item.opinion.model)
        if item.opinion.score is None:
            continue
        rows.append((1.0, logit(claim.confidence), logit(item.opinion.score)))
        right.append(item.correct)
    if len(models) > 1:
        raise ValueError(f"the opinions come from several models: {sorted(models)}")
    weights = _logistic(rows, right, (0, 1, 2))
    if weights[2] <= 0:  # a model that is wrong more often when it is sure is of no use
        weights = _logistic(rows, right, (0, 1))
        weights[2] = 0.0
    elif weights[1] < 0:
        weights = _logistic([(a, 0.0, c) for a, _, c in rows], right, (0, 2))
        weights[1] = 0.0
    return SecondOpinion(models.pop(), kinds, weights[0], max(0.0, weights[1]), weights[2])


def _logistic(
    rows: Sequence[tuple[float, float, float]], right: Sequence[bool], used: Sequence[int]
) -> list[float]:
    """Fit a logistic regression on the ``used`` columns, by Newton's method."""
    prior = (0.0, 1.0, 0.0)
    ridge = (1e-6, _RIDGE, _RIDGE)
    at = [prior[j] if j in used else 0.0 for j in range(3)]

    def loss(point: Sequence[float]) -> float:
        total = sum(ridge[j] * (point[j] - prior[j]) ** 2 / 2 for j in used)
        for row, y in zip(rows, right, strict=True):
            odds = math.sumprod(row, point)
            total += max(odds, 0.0) - odds * y + math.log1p(math.exp(-abs(odds)))
        return total

    best = loss(at)
    for _ in range(_STEPS):
        slope = [-ridge[j] * (at[j] - prior[j]) for j in used]
        bend = [[ridge[j] if j == k else 0.0 for k in used] for j in used]
        for row, y in zip(rows, right, strict=True):
            p = sigmoid(math.sumprod(row, at))
            for a, j in enumerate(used):
                slope[a] += row[j] * (y - p)
                for b, k in enumerate(used):
                    bend[a][b] += row[j] * row[k] * p * (1 - p)
        step = multiply(invert(bend), slope)
        size = 1.0
        while True:
            tried = list(at)
            for a, j in enumerate(used):
                tried[j] += size * step[a]
            now = loss(tried)
            if now <= best or size < 1e-6:
                break
            size /= 2
        done = best - now < 1e-9 * (1 + abs(best))
        if now <= best:
            at, best = tried, now
        if done:
            break
    return at
