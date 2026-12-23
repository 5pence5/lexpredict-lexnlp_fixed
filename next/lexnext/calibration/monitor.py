"""Watching a certified policy after it goes live.

A certificate covers documents like those it was checked on. Whether new ones
are alike shows in two ways. :class:`AuditMonitor` uses answers: a person checks
a random sample of what was accepted. :func:`mix_change` uses none, and so can
only see that different claims arrive, not that they are wrong more often.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from .certify import Certificate
from .evidence import STAKES
from .fit import Claim


@dataclass(slots=True)
class AuditMonitor:
    """Raises an alarm when the live error rate is above the promise.

    Look after every audit, for ever: if the rate always stays within ``error``,
    the chance of ever seeing a false alarm is at most ``false_alarm``. Bets are
    opened anew at every step, so a long good record does not hide a change.
    """

    error: float
    cap: float = 1.0
    """The certificate's cap, so that the audit tests what was promised."""
    false_alarm: float = 0.05
    audits: int = 0
    checked: int = 0
    wrong: int = 0
    _wealth: list[float] = field(default_factory=lambda: [0.0] * len(STAKES))

    def __post_init__(self) -> None:
        if not 0 < self.cap < math.inf:
            raise ValueError("cap must be a positive number")
        if not 0 < self.error < 1 or not 0 < self.false_alarm < 1:
            raise ValueError("error and false_alarm must be between 0 and 1")

    @classmethod
    def of(cls, certificate: Certificate, *, false_alarm: float = 0.05) -> AuditMonitor:
        """Watch the promise of one certificate."""
        return cls(certificate.error, certificate.cap, false_alarm)

    def add(self, accepted: int, checked: int, wrong: int) -> bool:
        """Record one audited unit and return whether the alarm is on.

        Of ``accepted`` claims a person looked at ``checked``, chosen at random,
        and ``wrong`` of those were wrong. Choose the units at random too.
        """
        if not 0 <= wrong <= checked <= accepted:
            raise ValueError("an audit needs 0 <= wrong <= checked <= accepted")
        if checked:
            self.audits += 1
            self.checked += checked
            self.wrong += wrong
            step = self.audits
            opening = 1 / (step * (step + 1))
            weight = min(1.0, accepted / self.cap)
            gain = weight * (wrong / checked - self.error) / self.error
            self._wealth = [
                (w + opening) * (1 + stake * gain)
                for w, stake in zip(self._wealth, STAKES, strict=True)
            ]
        return self.alarm

    @property
    def evidence(self) -> float:
        """How strongly the audits speak against the promise. Alarm at ``1 / false_alarm``."""
        return math.fsum(self._wealth) / len(STAKES) + 1 / (self.audits + 1)

    @property
    def alarm(self) -> bool:
        """Whether the promise should be withdrawn now."""
        return self.evidence >= 1 / self.false_alarm


@dataclass(frozen=True, slots=True)
class MixChange:
    """How different new documents look from the checked ones."""

    distance: float
    """0: the same mix of kinds, rules and confidences. 1: nothing in common."""
    p_value: float
    """How often chance alone gives this distance or more."""


def mix_change(
    checked: Sequence[Claim], new: Sequence[Claim], *, draws: int = 999, seed: int = 0
) -> MixChange:
    """Compare two sets of claims by rule and confidence, document by document."""
    profiles: list[dict[object, float]] = []
    sides: list[bool] = []
    for side, items in ((False, checked), (True, new)):
        units: defaultdict[str, Counter[object]] = defaultdict(Counter)
        for claim in items:
            cell = (claim.item.source, claim.item.rule_id, min(9, int(claim.confidence * 10)))
            units[claim.item.unit][cell] += 1
        for _, unit in sorted(units.items()):
            total = sum(unit.values())
            profiles.append({cell: count / total for cell, count in unit.items()})
            sides.append(side)
    if not any(sides) or all(sides):
        raise ValueError("both sides need at least one claim")
    seen = _distance(profiles, sides)
    rng = random.Random(seed)  # noqa: S311  a permutation test needs no secrets
    beaten = 0
    for _ in range(draws):
        rng.shuffle(sides)
        beaten += _distance(profiles, sides) >= seen - 1e-12
    return MixChange(seen, (beaten + 1) / (draws + 1))


def _distance(profiles: Sequence[dict[object, float]], sides: Sequence[bool]) -> float:
    gap: defaultdict[object, float] = defaultdict(float)
    new = sum(sides)
    old = len(sides) - new
    for profile, side in zip(profiles, sides, strict=True):
        weight = 1 / new if side else -1 / old
        for cell, share in profile.items():
            gap[cell] += weight * share
    return min(1.0, sum(abs(g) for g in gap.values()) / 2)
