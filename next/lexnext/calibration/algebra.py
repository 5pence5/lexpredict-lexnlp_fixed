"""The little linear algebra and normal theory that fitting needs."""

from __future__ import annotations

import math
from collections.abc import Sequence

type Matrix = list[list[float]]

# Nine-point Gauss-Hermite rule for a standard normal: (point, weight).
_HERMITE = (
    (0.0, 0.4063492063492063),
    (1.0232556637891326, 0.2440975028949394),
    (2.0768479786778302, 0.04991640676521787),
    (3.2054290028564703, 0.0027891413212317675),
    (4.512745863399783, 0.00002234584400774658),
)


def sigmoid(x: float) -> float:
    """Return the logistic function, without overflow."""
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


def logit(p: float, margin: float = 1e-4) -> float:
    """Return the log odds of a probability kept ``margin`` away from 0 and 1."""
    p = min(1 - margin, max(margin, p))
    return math.log(p / (1 - p))


def mean_sigmoid(mean: float, variance: float) -> float:
    """Return the average of the logistic function over a normal distribution."""
    sd = math.sqrt(max(0.0, variance))
    total = _HERMITE[0][1] * sigmoid(mean)
    for point, weight in _HERMITE[1:]:
        total += weight * (sigmoid(mean - sd * point) + sigmoid(mean + sd * point))
    return min(1.0, max(0.0, total))


def invert(matrix: Matrix) -> Matrix:
    """Invert a symmetric positive definite matrix through its Cholesky factor."""
    n = len(matrix)
    low: Matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row = low[i]
        for j in range(i + 1):
            rest = matrix[i][j] - math.sumprod(row[:j], low[j][:j])
            if i == j:
                if rest <= 0:
                    raise ValueError("the matrix is not positive definite")
                row[i] = math.sqrt(rest)
            else:
                row[j] = rest / low[j][j]
    # Columns of the inverse factor, then their products.
    columns: Matrix = []
    for k in range(n):
        column = [0.0] * n
        column[k] = 1 / low[k][k]
        for i in range(k + 1, n):
            column[i] = -math.sumprod(low[i][k:i], column[k:i]) / low[i][i]
        columns.append(column)
    out: Matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            out[i][j] = out[j][i] = math.sumprod(columns[i][i:], columns[j][i:])
    return out


def multiply(matrix: Matrix, vector: Sequence[float]) -> list[float]:
    """Return a matrix times a vector."""
    return [math.sumprod(row, vector) for row in matrix]
