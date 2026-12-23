"""Turning raw scores into measured probabilities.

This module only applies calibration tables. Fitting them needs labelled
documents and happens outside the core.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

SCHEMA: Final = "calibration/1"


def _probability(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("a calibration probability must be between 0 and 1")
    return float(value)


@dataclass(frozen=True, slots=True)
class Group:
    """The calibration of one rule: a constant, or a curve over raw scores."""

    constant: float | None = None
    scores: tuple[float, ...] = ()
    probabilities: tuple[float, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Group:
        """Read and check one group."""
        if set(data) == {"constant"}:
            return cls(constant=_probability(data["constant"]))
        if set(data) != {"knots"} or not data["knots"]:
            raise ValueError("a calibration group needs either 'constant' or 'knots'")
        scores: list[float] = []
        probabilities: list[float] = []
        for score, probability in data["knots"]:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError("calibration scores must be numbers")
            if not math.isfinite(score) or (scores and score <= scores[-1]):
                raise ValueError("calibration scores must be finite and strictly rising")
            checked = _probability(probability)
            if probabilities and checked < probabilities[-1]:
                raise ValueError("calibration probabilities must not fall")
            scores.append(float(score))
            probabilities.append(checked)
        return cls(scores=tuple(scores), probabilities=tuple(probabilities))

    def apply(self, raw_score: float | None) -> float | None:
        """Return the probability for a raw score."""
        if self.constant is not None:
            return self.constant
        if raw_score is None:
            return None
        upper = bisect_right(self.scores, raw_score)
        if upper == 0:
            return self.probabilities[0]
        if upper == len(self.scores):
            return self.probabilities[-1]
        low, high = self.scores[upper - 1], self.scores[upper]
        start, end = self.probabilities[upper - 1], self.probabilities[upper]
        return min(end, max(start, start + (end - start) * ((raw_score - low) / (high - low))))


@dataclass(frozen=True, slots=True)
class Calibration:
    """A table measured for one extractor version, kind and declared locale."""

    extractor_id: str
    extractor_version: str
    kind: str
    locale: str
    groups: tuple[tuple[str, Group], ...]
    dataset: str
    examples: int
    date: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Calibration:
        """Read and check a table in the ``calibration/1`` format."""
        if data.get("schema") != SCHEMA:
            raise ValueError(f"calibration schema must be {SCHEMA!r}")
        for name in ("extractor_id", "extractor_version", "kind", "locale"):
            if not isinstance(data.get(name), str) or not data[name]:
                raise ValueError(f"calibration needs {name!r}")
        fitted = data.get("fitted_on")
        if not isinstance(fitted, Mapping) or not {"dataset", "examples", "date"} <= set(fitted):
            raise ValueError("calibration must say which dataset it was fitted on")
        if not isinstance(fitted["examples"], int) or fitted["examples"] < 1:
            raise ValueError("calibration needs a positive number of examples")
        groups = data.get("groups")
        if not isinstance(groups, Mapping) or not groups:
            raise ValueError("calibration needs at least one group")
        return cls(
            extractor_id=data["extractor_id"],
            extractor_version=data["extractor_version"],
            kind=data["kind"],
            locale=data["locale"].lower(),
            groups=tuple((name, Group.from_dict(group)) for name, group in sorted(groups.items())),
            dataset=str(fitted["dataset"]),
            examples=fitted["examples"],
            date=str(fitted["date"]),
        )

    @property
    def key(self) -> tuple[str, str, str, str]:
        """What must match exactly for the table to apply."""
        return (self.extractor_id, self.extractor_version, self.kind, self.locale)

    def apply(self, rule_id: str | None, raw_score: float | None) -> float | None:
        """Return the measured probability, or ``None`` when nothing was measured."""
        groups = dict(self.groups)
        group = groups.get(rule_id) if rule_id is not None else None
        if group is None:
            group = groups.get("*")
        return None if group is None else group.apply(raw_score)
