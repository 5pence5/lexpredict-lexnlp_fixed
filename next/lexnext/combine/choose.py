# SPDX-License-Identifier: MIT
"""Decides which groups of finds to keep, and which of those to call doubtful."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from .pool import Family, Group
from .signals import Signals

FORMAT: Final = 1


@dataclass(frozen=True, slots=True)
class Weights:
    """A fitted logistic model for one set of sources."""

    base: float
    weights: Mapping[str, float]
    keep: float
    """Keep a group from this score on."""
    sure: float
    """Call it doubtful below this score."""

    def score(self, signals: Signals) -> float:
        """Return the estimated chance that a group is right. Unknown signals count for nothing."""
        total = self.base + math.fsum(
            self.weights[name] * value for name, value in signals.items() if name in self.weights
        )
        return 1 / (1 + math.exp(-min(max(total, -30.0), 30.0)))


@dataclass(frozen=True, slots=True)
class Decision:
    """What to do with one group."""

    group: Group
    keep: bool
    doubtful: bool | None
    """None when nothing was fitted for these sources, so nobody measured it."""
    score: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Chooser:
    """What was learned about one family of kinds.

    ``fitted`` has one model for each set of sources that may be there. Not
    having a source is different from a source that ran and found nothing, so
    each set needs its own weights.
    """

    family: Family
    order: tuple[str, ...]
    """The sources, most trusted first. The first that saw a fact gives its position and value."""
    versions: Mapping[str, str]
    """The version of each source that was measured."""
    fitted: Mapping[frozenset[str], Weights]
    dataset: str = ""

    def decide(
        self, groups: Sequence[Group], signals: Sequence[Signals], ran: Collection[str]
    ) -> list[Decision]:
        """Judge every group, given which sources ran.

        For a set of sources that nobody measured, only the finds of the most
        trusted source are kept, as if the others were not there.
        """
        weights = self.fitted.get(frozenset(ran))
        if weights is None:
            best = next((source for source in self.order if source in ran), None)
            return [Decision(group, best in group.sources, None, None) for group in groups]
        out = []
        for group, known in zip(groups, signals, strict=True):
            score = weights.score(known)
            out.append(Decision(group, score >= weights.keep, score < weights.sure, score))
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return plain data, ready for JSON."""
        family = self.family
        return {
            "format": FORMAT,
            "family": {
                "name": family.name,
                "kinds": sorted(family.kinds),
                "main": family.main,
                "cue": family.cue,
                "parts_from": [list(pair) for pair in family.parts_from],
            },
            "order": list(self.order),
            "versions": dict(sorted(self.versions.items())),
            "dataset": self.dataset,
            "fitted": [
                {
                    "sources": sorted(sources),
                    "base": w.base,
                    "keep": w.keep,
                    "sure": w.sure,
                    "weights": dict(sorted(w.weights.items())),
                }
                for sources, w in sorted(self.fitted.items(), key=lambda item: sorted(item[0]))
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Chooser:
        """Read what :meth:`to_dict` wrote."""
        if data.get("format") != FORMAT:
            raise ValueError(f"cannot read chooser format {data.get('format')!r}")
        family = data["family"]
        return cls(
            family=Family(
                name=family["name"],
                kinds=frozenset(family["kinds"]),
                main=family["main"],
                cue=family["cue"],
                parts_from=tuple((role, source) for role, source in family["parts_from"]),
            ),
            order=tuple(data["order"]),
            versions=dict(data["versions"]),
            dataset=data["dataset"],
            fitted={
                frozenset(row["sources"]): Weights(
                    float(row["base"]),
                    {name: float(value) for name, value in row["weights"].items()},
                    float(row["keep"]),
                    float(row["sure"]),
                )
                for row in data["fitted"]
            },
        )
