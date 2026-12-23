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
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def fit_score_scale(scores: np.ndarray, labels: Sequence[int]) -> float:
    """Return the multiplier that makes softmax(scores) best fit the labels.

    Args:
        scores: Held-out scores, one row per document and one column per class.
        labels: The right column for each row.
    """
    scores = np.asarray(scores, dtype=float)
    rows = np.arange(len(scores))
    columns = np.asarray(labels, dtype=int)
    if scores.ndim != 2 or len(scores) == 0 or len(columns) != len(scores):
        raise ValueError("scores must be a non-empty matrix with one label per row")

    def loss(log_scale: float) -> float:
        return -float(log_softmax(scores * np.exp(log_scale), axis=1)[rows, columns].mean())

    return float(np.exp(minimize_scalar(loss, bounds=(-4.0, 6.0), method="bounded").x))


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
