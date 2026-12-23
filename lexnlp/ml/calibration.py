"""Turn a linear classifier's scores into probabilities that can be trusted.

A model is calibrated when, of the answers it gives with 80% confidence, about
80% are right. The method here is temperature scaling: every score is multiplied
by one number, fitted on documents the model did not see. It changes how sure
the model is, never which class it prefers.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def fit_scale_and_none_score(
    scores: np.ndarray, labels: Sequence[int], weights: Sequence[float]
) -> tuple[float, float]:
    """Find the scale of the class scores and the fixed score of "none of the classes".

    A document that belongs to no class gets low scores everywhere. Giving "none"
    a constant score lets it win in that case, and keeps the result a set of
    probabilities that sum to one.

    Args:
        scores: One row per held-out document, one column per class.
        labels: The right column for each row, or -1 if the right class has none.
        weights: How much each row counts.

    Returns:
        The number to multiply ``scores`` by, and the score of "none".
    """
    matrix, truth, weight = np.asarray(scores, dtype=float), np.asarray(labels), np.asarray(weights, dtype=float)
    if matrix.ndim != 2 or not len(truth) or not len(matrix) == len(truth) == len(weight):
        raise ValueError("scores needs one row, one label and one weight per document")
    rows = np.arange(len(truth))
    columns = np.where(truth < 0, matrix.shape[1], truth)

    def loss(parameters: np.ndarray) -> float:
        extended = np.column_stack([np.exp(parameters[0]) * matrix, np.full(len(matrix), parameters[1])])
        return float(np.average(logsumexp(extended, axis=1) - extended[rows, columns], weights=weight))

    fitted = minimize(loss, x0=[np.log(5.0), 0.0], method="Nelder-Mead").x
    return float(np.exp(fitted[0])), float(fitted[1])


def scale_scores(pipeline: Pipeline, scale: float) -> Pipeline:
    """Return a copy of ``pipeline`` whose final linear model is scaled.

    The multiplier is folded into the coefficients, so the result is an ordinary
    scikit-learn pipeline and ``predict_proba`` is calibrated without extra steps.
    """
    if not scale > 0:
        raise ValueError(f"scale must be positive, got {scale}")
    name, estimator = pipeline.steps[-1]
    if not isinstance(estimator, LogisticRegression) or len(estimator.classes_) < 3:
        raise TypeError("scale_scores needs a pipeline ending in a multi-class LogisticRegression")
    scaled = copy(estimator)
    scaled.coef_ = estimator.coef_ * scale
    scaled.intercept_ = estimator.intercept_ * scale
    return Pipeline(steps=[*pipeline.steps[:-1], (name, scaled)])


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Average gap between stated confidence and observed accuracy."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if len(confidence) == 0:
        return 0.0
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(
        sum(
            (index == b).mean() * abs(confidence[index == b].mean() - correct[index == b].mean())
            for b in np.unique(index)
        )
    )
