"""Betting tests, which prove that an error rate is below a limit.

Every independent unit is one round of a bet that would be fair, or worse, if
the error rate were above the limit. Money can then grow twentyfold with
probability at most 1 in 20 (Ville's inequality). So a large final wealth is
evidence, with no assumption about the shape of the errors and no minimum
sample size. The mixture over stakes does not depend on the order of the units.
See Waudby-Smith and Ramdas (2024), https://doi.org/10.1093/jrsssb/qkad009.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

STAKES: Final = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 0.98)


@dataclass(frozen=True, slots=True)
class Tally:
    """What was accepted in one unit, and how much of it was wrong."""

    accepted: float
    wrong: float

    def __post_init__(self) -> None:
        if not 0 <= self.wrong <= self.accepted:
            raise ValueError("a tally needs 0 <= wrong <= accepted")


def log_mean_exp(logs: Sequence[float], weights: Sequence[float]) -> float:
    """Return the log of a weighted mean of exponentials."""
    top = max(logs)
    if top == -math.inf:
        return top
    return top + math.log(
        sum(w * math.exp(x - top) for x, w in zip(logs, weights, strict=True)) / sum(weights)
    )


def gains(tallies: Iterable[Tally], limit: float, cap: float) -> list[float]:
    """Return each unit's gain, scaled so that no unit can lose more than 1.

    A unit with more than ``cap`` accepted items counts as ``cap`` items.
    With a small cap every unit therefore counts the same.
    """
    out = []
    for t in tallies:
        if t.accepted > 0:
            share = min(1.0, cap / t.accepted)
            out.append(share * (limit * t.accepted - t.wrong) / ((1 - limit) * cap))
    return out


def log_evidence(values: Sequence[float], stake: float | None = None) -> float:
    """Return the log wealth of the mixture of stakes.

    ``stake`` is a guess at the best stake from other data. It gets half the money.
    """
    stakes = list(STAKES)
    weights = [1 / len(stakes)] * len(stakes)
    if stake is not None:
        stakes.append(stake)
        weights.append(1.0)
    return log_mean_exp([_grow(values, s) for s in stakes], weights)


def _grow(values: Sequence[float], stake: float) -> float:
    return math.fsum(math.log1p(stake * v) for v in values)


def best_stake(values: Sequence[float]) -> float:
    """Return the stake that would have earned most. Use it only on other data."""
    low, high = 0.0, 0.99
    for _ in range(40):
        middle = (low + high) / 2
        if sum(v / (1 + middle * v) for v in values) > 0:
            low = middle
        else:
            high = middle
    return min(0.98, max(0.01, low))


def error_limit(tallies: Sequence[Tally], risk: float, cap: float) -> float:
    """Return a bound that the error rate exceeds with probability at most ``risk``.

    Valid for one selection rule chosen without looking at these tallies.
    """
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        if log_evidence(gains(tallies, middle, cap)) >= math.log(1 / risk):
            high = middle
        else:
            low = middle
    return high


def units_needed(error: float, risk: float) -> int:
    """Return how many error-free units any test needs before it can certify this limit."""
    if not 0 < error < 1 or not 0 < risk < 1:
        raise ValueError("error and risk must be between 0 and 1")
    return math.ceil(math.log(risk) / math.log(1 - error))
