"""Choosing what may be accepted without a person, with a proven error limit."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from .evidence import (
    Tally,
    best_stake,
    error_limit,
    gains,
    log_evidence,
    units_needed,
)
from .fit import Claim
from .observations import Observation

type Unit = Literal["unit", "contract_type"]
type Per = Literal["all", "kind", "contract_type"]

_GRID: Final = 20
_MARGIN: Final = 1.2
_CAPS: Final = (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0)
ANY: Final = "*"


@dataclass(frozen=True, slots=True)
class Certificate:
    """What was proven about accepting claims above a threshold."""

    segment: str
    """A kind, a contract type, or ``*`` for everything."""
    threshold: float | None
    """Accept at or above this confidence. ``None``: nothing may be accepted."""
    error: float
    """At most this share of what is accepted is wrong, averaged over units that
    each count for their accepted claims, but for no more than ``cap`` ..."""
    risk: float
    """... except with this probability, over the choice of the checked documents."""
    units: int
    """Checked units with at least one accepted claim."""
    accepted: int
    offered: int
    wrong: int
    cap: float
    """A unit with more accepted claims than this counts as this many."""
    reason: str

    def __post_init__(self) -> None:
        if self.threshold is not None and not 0 <= self.threshold <= 1:
            raise ValueError("a threshold must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class Policy:
    """The certificates of one error limit, one per segment."""

    error: float
    risk: float
    per: Per
    unit: Unit
    certificates: tuple[Certificate, ...]

    def threshold(self, item: Observation) -> float | None:
        """Return the confidence this claim needs, or ``None`` if a person must see it."""
        segment = _segment(self.per)(item)
        for certificate in self.certificates:
            if certificate.segment == segment:
                return certificate.threshold
        return None

    def accepts(self, claim: Claim) -> bool:
        """Return whether the claim may pass without a person."""
        threshold = self.threshold(claim.item)
        return threshold is not None and claim.confidence >= threshold


def _segment(per: Per) -> Callable[[Observation], str]:
    if per == "kind":
        return lambda o: o.source.kind
    if per == "contract_type":
        return lambda o: o.contract_type or ""
    return lambda _: ANY


def certify(
    tuning: Sequence[Claim],
    checking: Sequence[Claim],
    *,
    error: float = 0.1,
    risk: float = 0.1,
    per: Per = "all",
    unit: Unit = "unit",
    floor: float | None = None,
    cap: float | None = None,
) -> Policy:
    """Find the lowest thresholds that provably keep the error rate under ``error``.

    The error rate is an average over units. A unit counts for as many claims as
    it had accepted, but for at most ``cap``, because no proof can bound what one
    endless document may do. So a few very long and very bad documents can lift
    the plain share of wrong claims above ``error``. As a guard against that, a
    threshold is also refused when the plain share in ``checking`` is too high.

    ``tuning`` picks a starting threshold and the size of the bets. ``checking``
    then tests thresholds from there downwards and stops at the first failure, so
    testing many of them costs nothing. The proof needs the two to share no unit,
    and the model must not have seen ``checking``.

    Args:
        tuning: Labelled claims for choosing. May be those the model was fitted on.
        checking: Labelled claims for proving, from other units.
        error: The largest acceptable share of wrong claims among those accepted.
        risk: The largest acceptable probability that the promise is false.
        per: Prove the limit for everything together, or for each kind or type.
            With several segments, all promises hold together.
        unit: ``"unit"`` covers new documents from the same mix of contract types.
            ``"contract_type"`` covers the average contract type not seen before; then
            no type may be on both sides, and each type counts once.
        floor: Never accept below this confidence, whatever the average allows.
            By default a claim may be twice as doubtful as ``error``.
        cap: Most claims for which one unit counts. By default whatever
            promises the strongest proof in ``tuning``. Raise it to make long
            documents count more; that takes more documents to prove.
    """
    if not 0 < error < 1 or not 0 < risk < 1:
        raise ValueError("error and risk must be between 0 and 1")
    if cap is not None and not 0 < cap < math.inf:
        raise ValueError("cap must be a positive number")
    if unit == "contract_type" and per == "contract_type":
        raise ValueError("a type not seen before has no certificate of its own")
    key = _unit_key(unit)
    for claim in (*tuning, *checking):
        if claim.item.correct is None:
            raise ValueError("certifying needs claims that somebody marked right or wrong")
    shared = {c.item.unit for c in tuning} & {c.item.unit for c in checking}
    if shared or {key(c) for c in tuning} & {key(c) for c in checking}:
        raise ValueError("tuning and checking share documents, companies or contract types")
    segment_of = _segment(per)
    names = {segment_of(c.item) for c in tuning}
    if per == "contract_type":
        names.discard("")
    segments = sorted(names)
    lowest = max(0.0, 1 - 2 * error) if floor is None else floor
    share = risk / max(1, len(segments))
    certificates = tuple(
        _certify_one(
            name,
            [c for c in tuning if segment_of(c.item) == name],
            [c for c in checking if segment_of(c.item) == name],
            error,
            share,
            lowest,
            1.0 if unit == "contract_type" else cap,
            key,
            equal=unit == "contract_type",
        )
        for name in segments
    )
    return Policy(error, risk, per, unit, certificates)


def _unit_key(unit: Unit) -> Callable[[Claim], str]:
    if unit == "unit":
        return lambda c: c.item.unit

    def contract_type(claim: Claim) -> str:
        if claim.item.contract_type is None:
            raise ValueError("this certificate needs the contract type of every claim")
        return claim.item.contract_type

    return contract_type


def tally(
    items: Iterable[Claim], threshold: float, key: Callable[[Claim], str], *, equal: bool = False
) -> list[Tally]:
    """Count accepted and wrong claims per unit. With ``equal``, as shares of one claim."""
    counts: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    for claim in items:
        if claim.confidence >= threshold:
            count = counts[key(claim)]
            count[0] += 1
            count[1] += not claim.item.correct
    if equal:
        return [Tally(1.0, wrong / accepted) for accepted, wrong in counts.values()]
    return [Tally(accepted, wrong) for accepted, wrong in counts.values()]


def _certify_one(
    name: str,
    tuning: Sequence[Claim],
    checking: Sequence[Claim],
    error: float,
    risk: float,
    floor: float,
    cap: float | None,
    key: Callable[[Claim], str],
    *,
    equal: bool,
) -> Certificate:
    grid = _thresholds([c.confidence for c in tuning if c.confidence >= floor], floor)
    needed = math.log(1 / risk)
    caps = _CAPS if cap is None else (cap,)
    limit, start = _plan(grid, tuning, error, needed, caps, key, equal=equal)

    def values(claims_: Sequence[Claim], threshold: float) -> list[float]:
        return gains(tally(claims_, threshold, key, equal=equal), error, limit)

    def certificate(threshold: float | None, reason: str) -> Certificate:
        kept = [c for c in checking if threshold is not None and c.confidence >= threshold]
        return Certificate(
            segment=name,
            threshold=threshold,
            error=error,
            risk=risk,
            units=len({key(c) for c in kept}),
            accepted=len(kept),
            offered=len(checking),
            wrong=sum(not c.item.correct for c in kept),
            cap=limit,
            reason=reason,
        )

    if not grid:
        return certificate(None, "no claim is confident enough")
    best: float | None = None
    for threshold in grid[start:]:
        stake = best_stake(values(tuning, threshold))
        if not log_evidence(values(checking, threshold), stake) >= needed:
            break
        kept = [c for c in checking if c.confidence >= threshold]
        if sum(not c.item.correct for c in kept) > error * len(kept):
            break
        best = threshold
    if best is not None:
        return certificate(best, "certified")
    units = len(tally(checking, grid[start], key))
    least = units_needed(error, risk)
    if units < least:
        return certificate(None, f"only {units} checked units; at least {least} are needed")
    return certificate(None, "the checked documents do not support this error limit")


def _plan(
    grid: Sequence[float],
    tuning: Sequence[Claim],
    error: float,
    needed: float,
    caps: Sequence[float],
    key: Callable[[Claim], str],
    *,
    equal: bool,
) -> tuple[float, int]:
    """Choose the cap, and the threshold to test first.

    A high cap lets one long contract decide the bet. A low one wastes what long
    contracts tell. This rehearses the test on ``tuning`` with every cap, and
    takes the one that gets furthest. ``checking`` is not touched, so the choice
    does not weaken the proof.
    """
    best = (-1, -math.inf)
    choice = (caps[0], 0)
    if not grid:
        return choice
    tallies = [tally(tuning, t, key, equal=equal) for t in grid]
    for cap in caps:
        promise = [log_evidence(gains(t, error, cap)) for t in tallies]
        start = max(range(len(grid)), key=promise.__getitem__)
        reached = start
        while reached < len(grid) and promise[reached] >= _MARGIN * needed:
            reached += 1
        found = (reached if reached > start else -1, promise[start])
        if found > best:
            best, choice = found, (cap, start)
    return choice


def _thresholds(confidences: Sequence[float], floor: float) -> list[float]:
    """Return falling thresholds that cut the claims into equal steps, ending at the floor."""
    ranked = sorted(confidences, reverse=True)
    if not ranked:
        return []
    picks = {ranked[round((len(ranked) - 1) * k / _GRID)] for k in range(1, _GRID + 1)}
    return sorted(picks | {floor}, reverse=True)


@dataclass(frozen=True, slots=True)
class Fact:
    """Something that really is in a checked document."""

    unit: str
    confidence: float | None
    """Confidence of the best right claim about it that :meth:`ConfidenceModel.claims`
    returns, or ``None`` if there is none. Not of a claim that lost to another."""

    def __post_init__(self) -> None:
        if self.confidence is not None and not 0 <= self.confidence <= 1:
            raise ValueError("a confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class MissLimit:
    """How low a claim's confidence may be before it is thrown away."""

    threshold: float | None
    """Show a person everything from here up. ``None``: the limit cannot be met."""
    missed: float
    risk: float
    units: int
    never_found: float
    """Bound on the share of facts no extractor claims, at the same risk."""

    def __post_init__(self) -> None:
        if self.threshold is not None and not 0 <= self.threshold <= 1:
            raise ValueError("a threshold must be between 0 and 1")


def limit_missed(
    facts: Iterable[Fact],
    *,
    fitted_units: Collection[str],
    missed: float = 0.1,
    risk: float = 0.1,
) -> MissLimit:
    """Find how many weak claims can be dropped while few real facts are lost.

    The promise is about the average unit: with probability ``1 - risk``, at most
    the share ``missed`` of its facts is neither accepted nor shown to a person.
    Facts that no extractor found count as lost.

    ``fitted_units`` names the units the model was fitted on. Their facts look
    easier to find than new ones will be, so they are refused here.
    """
    if not 0 < missed < 1 or not 0 < risk < 1:
        raise ValueError("missed and risk must be between 0 and 1")
    by_unit: defaultdict[str, list[float]] = defaultdict(list)
    for fact in facts:
        if fact.unit in fitted_units:
            raise ValueError("a miss limit needs facts from units the model was not fitted on")
        by_unit[fact.unit].append(-1.0 if fact.confidence is None else fact.confidence)

    def tallies(threshold: float) -> list[Tally]:
        return [Tally(1.0, sum(c < threshold for c in u) / len(u)) for u in by_unit.values()]

    best: float | None = None
    for step in range(101):
        if log_evidence(gains(tallies(step / 100), missed, 1.0)) < math.log(1 / risk):
            break
        best = step / 100
    return MissLimit(best, missed, risk, len(by_unit), error_limit(tallies(0.0), risk, 1.0))
