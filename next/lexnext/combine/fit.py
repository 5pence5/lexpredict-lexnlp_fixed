# SPDX-License-Identifier: MIT
"""Learns from labelled contracts how far to trust each source."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations

from lexnext import Candidate

from .choose import Chooser, Weights
from .pool import Family, Group, pool
from .signals import Signals, signals

RIDGE = 3.0
"""How strongly weights are pulled to zero. Chosen on contracts left out of fitting."""
RARE = 5
"""A signal seen in fewer groups than this is ignored."""

type Judge = Callable[[Sequence[Group]], Sequence[bool]]
"""Says for the groups of one contract which are right. Two groups must not share one label."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Labelled:
    """One labelled contract with what each source found in it.

    A model's finds must come from a run that never trained on this contract.
    Otherwise the model looks better here than it is, and is trusted too much.
    """

    unit: str
    """What was sampled independently, such as the company. Never split over folds."""
    text: str
    finds: Sequence[tuple[str, Candidate]]
    judge: Judge
    facts: int
    """How many facts the labels hold, found or not."""
    checks: Mapping[tuple[int, int, str], float] = field(default_factory=dict)


@dataclass(slots=True)
class _Row:
    unit: str
    known: Signals
    right: bool


def rows_of(contract: Labelled, sources: Sequence[str], family: Family) -> list[_Row]:
    """Pool the finds of some sources and look up which groups are right."""
    finds = [(source, c) for source, c in contract.finds if source in sources]
    groups = pool(finds, sources, family)
    known = signals(groups, contract.text, contract.checks)
    right = contract.judge(groups)
    return [_Row(contract.unit, k, bool(r)) for k, r in zip(known, right, strict=True)]


def fit(
    contracts: Sequence[Labelled],
    *,
    family: Family,
    order: Sequence[str],
    versions: Mapping[str, str],
    dataset: str,
    precision: float = 0.85,
    folds: int = 5,
    ridge: float = RIDGE,
) -> Chooser:
    """Fit one model for every set of sources that includes at least one of ``order``.

    ``keep`` is the cut-off with the best balance of missed and wrong finds
    (F1). ``sure`` is the lowest one from which the share of right finds is
    ``precision``. Both are chosen on scores of contracts left out of fitting.
    """
    if folds < 2 or len({c.unit for c in contracts}) < folds:
        raise ValueError("fitting needs at least as many units as folds, and two folds")
    facts = sum(c.facts for c in contracts)
    fitted = {}
    for size in range(1, len(order) + 1):
        for some in combinations(order, size):
            rows = [row for c in contracts for row in rows_of(c, some, family)]
            if not any(row.right for row in rows) or all(row.right for row in rows):
                continue
            scored = held_out(rows, folds, ridge)
            keep, sure = cut_offs(scored, facts, precision)
            base, weights = logistic([(r.known, r.right) for r in rows], ridge)
            fitted[frozenset(some)] = Weights(base, weights, keep, sure)
    return Chooser(
        family=family, order=tuple(order), versions=dict(versions), fitted=fitted, dataset=dataset
    )


def held_out(rows: Sequence[_Row], folds: int, ridge: float) -> list[tuple[float, bool]]:
    """Score every row with a model that saw nothing of its unit."""
    units = sorted({row.unit for row in rows})
    random.Random(0).shuffle(units)  # noqa: S311
    fold = {unit: i % folds for i, unit in enumerate(units)}
    out: list[tuple[float, bool]] = []
    for k in range(folds):
        base, weights = logistic([(r.known, r.right) for r in rows if fold[r.unit] != k], ridge)
        model = Weights(base, weights, 0.0, 0.0)
        out += [(model.score(r.known), r.right) for r in rows if fold[r.unit] == k]
    return out


def cut_offs(
    scored: Iterable[tuple[float, bool]], facts: int, precision: float
) -> tuple[float, float]:
    """Return the cut-offs for keeping a find and for being sure of it."""
    keep, best, sure = 0.0, -1.0, 1.0
    right = 0
    ranked = sorted(scored, key=lambda item: -item[0])
    for n, (score, ok) in enumerate(ranked, 1):
        right += ok
        if n < len(ranked) and ranked[n][0] == score:
            continue
        if (f1 := 2 * right / (n + facts)) > best:
            keep, best = score, f1
        if right / n >= precision:
            sure = score
    return keep, max(sure, keep)


def logistic(
    rows: Sequence[tuple[Signals, bool]], ridge: float, steps: int = 12
) -> tuple[float, dict[str, float]]:
    """Fit a logistic model by Newton's method. The base is not pulled to zero."""
    seen = Counter(name for known, _ in rows for name in known)
    names = sorted(name for name, count in seen.items() if count >= RARE)
    top = dict.fromkeys(names, 0.0)
    for known, _ in rows:
        for name, value in known.items():
            if name in top:
                top[name] = max(top[name], abs(value))
    names = [name for name in names if top[name]]
    index = {name: i + 1 for i, name in enumerate(names)}
    data = [
        ([(0, 1.0), *((index[n], v / top[n]) for n, v in known.items() if n in index)], float(y))
        for known, y in rows
    ]
    w = [0.0] * (len(names) + 1)
    for _ in range(steps):
        step = _newton(data, w, ridge)
        w = [a + b for a, b in zip(w, step, strict=True)]
        if max(abs(b) for b in step) < 1e-6:
            break
    return w[0], {name: w[i] / top[name] for name, i in index.items()}


def _newton(
    data: Sequence[tuple[list[tuple[int, float]], float]], w: list[float], ridge: float
) -> list[float]:
    size = len(w)
    slope = [0.0, *(-ridge * x for x in w[1:])]
    curve = [[0.0] * size for _ in range(size)]
    for i in range(size):
        curve[i][i] = ridge if i else 1e-6
    for known, y in data:
        total = min(max(sum(w[i] * v for i, v in known), -30.0), 30.0)
        p = 1 / (1 + math.exp(-total))
        spread = p * (1 - p)
        for i, v in known:
            slope[i] += (y - p) * v
            row = curve[i]
            for j, u in known:
                row[j] += spread * v * u
    return _solve(curve, slope)


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``a x = b`` for a symmetric positive matrix, by Cholesky's method."""
    n = len(b)
    low: list[list[float]] = []
    for i in range(n):
        row: list[float] = []
        for j in range(i + 1):
            rest = a[i][j] - math.sumprod(row[:j], low[j][:j] if j < i else row[:j])
            row.append(math.sqrt(max(rest, 1e-12)) if i == j else rest / low[j][j])
        low.append(row)
    half: list[float] = []
    for i in range(n):
        half.append((b[i] - math.sumprod(low[i][:i], half)) / low[i][i])
    out = [0.0] * n
    for i in reversed(range(n)):
        rest = half[i] - math.fsum(low[k][i] * out[k] for k in range(i + 1, n))
        out[i] = rest / low[i][i]
    return out
