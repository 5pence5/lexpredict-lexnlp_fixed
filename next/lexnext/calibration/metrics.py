"""Measuring whether confidences are honest."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple


class Scored(NamedTuple):
    """A stated confidence and what turned out."""

    confidence: float
    correct: bool
    unit: str


@dataclass(frozen=True, slots=True)
class Bin:
    """Claims with about the same confidence."""

    stated: float
    actual: float
    count: int


@dataclass(frozen=True, slots=True)
class Quality:
    """How honest and how useful a set of confidences is. Lower is better."""

    count: int
    calibration_error: float
    """Average gap between stated and actual, over equally full bins."""
    brier: float
    log_loss: float


def reliability(items: Sequence[Scored], bins: int = 10) -> list[Bin]:
    """Group claims into equally full bins of rising confidence. Equal values stay together."""
    groups: defaultdict[float, list[bool]] = defaultdict(list)
    for item in items:
        groups[item.confidence].append(item.correct)
    out: list[Bin] = []
    stated = 0.0
    right = count = done = 0
    for confidence, outcomes in sorted(groups.items()):
        stated += confidence * len(outcomes)
        right += sum(outcomes)
        count += len(outcomes)
        done += len(outcomes)
        if done * bins >= len(items) * (len(out) + 1):
            out.append(Bin(stated / count, right / count, count))
            stated, right, count = 0.0, 0, 0
    return out


def quality(items: Sequence[Scored], bins: int = 10) -> Quality:
    """Score a set of confidences."""
    if not items:
        raise ValueError("nothing to score")
    n = len(items)
    gap = sum(b.count * abs(b.stated - b.actual) for b in reliability(items, bins)) / n
    brier = sum((i.confidence - i.correct) ** 2 for i in items) / n
    loss = 0.0
    for i in items:
        p = i.confidence if i.correct else 1 - i.confidence
        loss -= math.log(max(1e-6, p))
    return Quality(n, gap, brier, loss / n)


def interval(
    items: Sequence[Scored],
    measure: Callable[[Sequence[Scored]], float],
    *,
    level: float = 0.95,
    draws: int = 500,
    seed: int = 0,
) -> tuple[float, float]:
    """Return a bootstrap interval that redraws whole units, not single claims."""
    units: defaultdict[str, list[Scored]] = defaultdict(list)
    for item in items:
        units[item.unit].append(item)
    pool = [units[name] for name in sorted(units)]
    rng = random.Random(seed)  # noqa: S311  a bootstrap needs no secrets
    results = sorted(
        measure([i for unit in rng.choices(pool, k=len(pool)) for i in unit]) for _ in range(draws)
    )
    tail = (1 - level) / 2
    return results[int(tail * draws)], results[min(draws - 1, int((1 - tail) * draws))]
