"""Measuring confidence: one small hierarchical model per source.

The log odds that a claim is right are

    base + rule + rising curve of the raw score + agreement + contract type

Rules and contract types are random effects. That does three jobs. A rule seen
five times is pulled towards its siblings. A contract type that was measured
gets its own correction. And for a type nobody has measured, the spread between
the known types is averaged in, which moves the confidence towards the middle
by as much as types have really differed.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from itertools import pairwise
from statistics import NormalDist, quantiles
from typing import Any, Final

from lexnext import Span

from .algebra import Matrix, invert, logit, mean_sigmoid, multiply, sigmoid
from .observations import MAX_SUPPORT, Observation, Source, overlapping

SCHEMA: Final = "confidence-model/1"

# Priors, on the log-odds scale. They matter only while there is little data.
_BASE_SD: Final = 3.0
_RULE_SD: Final = 1.5
_SLOPE: Final = (0.5, 1.0)  # mean and spread
_SUPPORT_SD: Final = 1.0
_TYPE_SD: Final = 0.5
_TYPE_WEIGHT: Final = 2.0  # how many contract types the prior on their spread is worth
_SEGMENTS: Final = 3
_STEPS: Final = 40
_FOLDS: Final = 5

type Row = list[tuple[int, float]]


@dataclass(frozen=True, slots=True)
class Estimate:
    """A confidence and how well it is known."""

    confidence: float
    low: float
    """The true rate is above this with about 90% probability, if the model holds."""
    high: float
    known_type: bool
    """Whether this contract type was measured."""


@dataclass(frozen=True, slots=True)
class Curve:
    """How raw scores enter the model: log odds, cut into rising segments."""

    probability: bool
    cuts: tuple[float, ...]
    low: float
    high: float

    @classmethod
    def through(cls, scores: Sequence[float]) -> Curve:
        """Choose the segments from the scores seen."""
        probability = all(0 <= s <= 1 for s in scores)
        low, high = min(scores), max(scores)
        base = cls(probability, (), low, high)
        points = sorted({round(base.scale(s), 9) for s in scores})
        cuts = quantiles(points, n=_SEGMENTS) if len(points) >= 10 * _SEGMENTS else []
        return cls(probability, tuple(cuts), low, high)

    def scale(self, score: float) -> float:
        """Put a raw score on the log-odds scale, or on a unit scale if it is no probability."""
        inside = min(self.high, max(self.low, score))  # nothing was measured outside
        if self.probability:
            return logit(inside)
        width = self.high - self.low
        return 0.0 if width <= 0 else 4 * (inside - self.low) / width - 2

    def marks(self) -> list[float]:
        """Return raw scores at even steps through the measured range."""
        steps = [k / 8 for k in range(9)]
        if self.probability:
            low, high = logit(self.low), logit(self.high)
            inner = [sigmoid(low + (high - low) * s) for s in steps[1:-1]]
        else:
            inner = [self.low + (self.high - self.low) * s for s in steps[1:-1]]
        return [self.low, *inner, self.high]

    def features(self, score: float) -> list[float]:
        """Return the part of the score that falls in each segment."""
        x = self.scale(score)
        edges = [-math.inf, *self.cuts, math.inf]
        out = []
        for start, end in pairwise(edges):
            anchor = start if math.isfinite(start) else (end if math.isfinite(end) else 0.0)
            out.append(min(max(x, start), end) - anchor)
        return out


@dataclass(frozen=True, slots=True)
class SourceModel:
    """The fitted model of one source."""

    names: tuple[str, ...]
    weights: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    curve: Curve | None
    type_sd: float
    dependence: float
    """Correlation between mistakes inside one unit."""
    examples: int
    units: int
    uses_support: bool
    scored_rules: tuple[str | None, ...] = ()
    """Rules that ever gave a raw score."""

    def estimate(
        self,
        rule_id: str | None,
        raw_score: float | None,
        support: int = 0,
        contract_type: str | None = None,
    ) -> Estimate:
        """Return the confidence of one claim. It never falls when the score rises."""
        found = self._at(rule_id, raw_score, support, contract_type)
        if self.curve is None or not _usable(raw_score):
            return found
        # Where data ends, doubt grows and pulls the average down. A higher score
        # must not lose by that, so it keeps what the lower ones had.
        x = self.curve.scale(raw_score or 0.0)
        best = max(
            [found.confidence]
            + [
                self._at(rule_id, score, support, contract_type).confidence
                for score in self.curve.marks()
                if self.curve.scale(score) < x
            ]
        )
        return replace(found, confidence=best, high=max(best, found.high))

    def _at(
        self, rule_id: str | None, raw_score: float | None, support: int, contract_type: str | None
    ) -> Estimate:
        index = {name: i for i, name in enumerate(self.names)}
        row, extra = _row(index, self.curve, rule_id, raw_score, support)
        type_name = f"type:{contract_type}"
        known = contract_type is not None and type_name in index
        if known:
            row.append((index[type_name], 1.0))
        else:
            extra += self.type_sd**2
        mean = sum(self.weights[i] * x for i, x in row)
        variance = extra + sum(self.covariance[i][j] * x * y for i, x in row for j, y in row)
        margin = NormalDist().inv_cdf(0.9) * math.sqrt(max(0.0, variance))
        return Estimate(
            mean_sigmoid(mean, variance), sigmoid(mean - margin), sigmoid(mean + margin), known
        )


def _rule(rule_id: str | None) -> str:
    return "no rule" if rule_id is None else f"rule:{rule_id}"


def _usable(score: float | None) -> bool:
    return score is not None and abs(score) < 1e100  # false for NaN too


def _row(
    index: Mapping[str, int],
    curve: Curve | None,
    rule_id: str | None,
    raw_score: float | None,
    support: int,
) -> tuple[Row, float]:
    """Return the non-zero features, and the variance of what is unknown."""
    row: Row = [(0, 1.0)]
    extra = 0.0
    rule = index.get(_rule(rule_id))
    if rule is None:
        extra += _RULE_SD**2
    else:
        row.append((rule, 1.0))
    if curve is not None:
        if raw_score is None or not _usable(raw_score):
            row.append((index["unscored"], 1.0))
        else:
            for k, value in enumerate(curve.features(raw_score)):
                row.append((index[f"score:{k}"], value))
    if "support" in index:
        row.append((index["support"], float(min(MAX_SUPPORT, max(0, support)))))
    return row, extra


def _fit_source(
    items: Sequence[Observation], *, use_support: bool, use_types: bool = True
) -> SourceModel:
    scores = [o.raw_score for o in items if o.raw_score is not None and _usable(o.raw_score)]
    curve = Curve.through(scores) if scores else None
    names = ["base", *sorted({_rule(o.rule_id) for o in items})]
    slopes: list[int] = []
    if curve is not None:
        names.append("unscored")
        slopes = [len(names) + k for k in range(len(curve.cuts) + 1)]
        names += [f"score:{k}" for k in range(len(slopes))]
    if use_support:
        names.append("support")
        slopes.append(len(names) - 1)  # agreement may never count against a claim
    first_type = len(names)
    names += [
        f"type:{name}"
        for name in sorted({o.contract_type for o in items if o.contract_type is not None})
        if use_types
    ]
    index = {name: i for i, name in enumerate(names)}
    rows: list[Row] = []
    for o in items:
        row, _ = _row(index, curve, o.rule_id, o.raw_score, o.support)
        if use_types and o.contract_type is not None:
            row.append((index[f"type:{o.contract_type}"], 1.0))
        rows.append(row)
    labels = [1.0 if o.correct else 0.0 for o in items]
    units: defaultdict[str, list[int]] = defaultdict(list)
    for i, o in enumerate(items):
        units[o.unit].append(i)

    center = [0.0] * len(names)
    precision = [0.0] * len(names)
    for i, name in enumerate(names):
        if name == "base":
            sd = _BASE_SD
        elif name == "support":
            sd = _SUPPORT_SD
        elif name.startswith("score:"):
            center[i], sd = _SLOPE
        else:
            sd = _RULE_SD
        precision[i] = 1 / sd**2

    problem = _Problem(rows, labels, center, precision, slopes, first_type)
    # First every unit counts once, so that a huge one cannot hide how its mistakes
    # hang together. Then each claim counts for as much as it adds.
    shares = [0.0] * len(items)
    for members in units.values():
        for i in members:
            shares[i] = 1 / len(members)
    problem.solve(shares)
    dependence = _dependence(problem, units.values())
    for members in units.values():
        for i in members:
            shares[i] = 1 / (1 + (len(members) - 1) * dependence)
    problem.solve(shares)
    return SourceModel(
        names=tuple(names),
        weights=tuple(problem.weights),
        covariance=tuple(tuple(row) for row in problem.covariance),
        curve=curve,
        type_sd=problem.type_sd if use_types else 0.0,
        dependence=dependence,
        examples=len(items),
        units=len(units),
        uses_support=use_support,
        scored_rules=tuple(sorted({o.rule_id for o in items if _usable(o.raw_score)}, key=_rule)),
    )


class _Problem:
    """Penalised logistic regression, with the spread of the types estimated along the way."""

    def __init__(
        self,
        rows: list[Row],
        labels: list[float],
        center: list[float],
        precision: list[float],
        rising: list[int],
        first_type: int,
    ) -> None:
        # Claims that look the same are counted, not repeated.
        places: dict[tuple[tuple[int, float], ...], int] = {}
        self.where = [places.setdefault(tuple(row), len(places)) for row in rows]
        self.rows = [list(row) for row in places]
        self.labels = labels
        self.right: list[float] = []
        self.total: list[float] = []
        self.center = center
        self.precision = precision
        self.rising = rising
        self.first_type = first_type
        self.type_sd = _TYPE_SD
        self.weights = list(center)
        self.covariance: Matrix = []

    def _odds(self) -> list[float]:
        w = self.weights
        return [sum([w[i] * x for i, x in row]) for row in self.rows]

    def chances(self) -> list[float]:
        """Return the fitted probability of every claim."""
        chances = [sigmoid(eta) for eta in self._odds()]
        return [chances[i] for i in self.where]

    def _objective(self, odds: Sequence[float]) -> float:
        total = 0.0
        for eta, right, count in zip(odds, self.right, self.total, strict=True):
            total += count * (max(0.0, eta) + math.log1p(math.exp(-abs(eta)))) - right * eta
        for w, c, p in zip(self.weights, self.center, self.precision, strict=True):
            total += 0.5 * p * (w - c) ** 2
        return total

    def solve(self, shares: Sequence[float]) -> None:
        self.right = [0.0] * len(self.rows)
        self.total = [0.0] * len(self.rows)
        for i, y, share in zip(self.where, self.labels, shares, strict=True):
            self.right[i] += share * y
            self.total[i] += share
        odds = self._odds()
        size = len(self.weights)
        fixed: set[int] = set()
        for _ in range(_STEPS):
            for i in range(self.first_type, size):
                self.precision[i] = 1 / self.type_sd**2
            hessian: Matrix = [[0.0] * size for _ in range(size)]
            gradient = [
                p * (c - w)
                for p, c, w in zip(self.precision, self.center, self.weights, strict=True)
            ]
            for row, eta, right, count in zip(self.rows, odds, self.right, self.total, strict=True):
                p = sigmoid(eta)
                curvature = count * p * (1 - p)
                pull = right - count * p
                for i, x in row:
                    gradient[i] += pull * x
                    line = hessian[i]
                    for j, z in row:
                        line[j] += curvature * x * z
            for i in range(size):
                hessian[i][i] += self.precision[i]
            # A slope at zero that wants to go negative stays at zero.
            fixed = {i for i in self.rising if self.weights[i] <= 0 and gradient[i] <= 0}
            for i in fixed:
                gradient[i] = 0.0
                for j in range(size):
                    hessian[i][j] = hessian[j][i] = 0.0
                hessian[i][i] = 1.0
            self.covariance = invert(hessian)
            step = multiply(self.covariance, gradient)
            before = list(self.weights)
            start = self._objective(odds)
            scale = 1.0
            while True:
                self.weights = [w + scale * s for w, s in zip(before, step, strict=True)]
                for i in self.rising:
                    self.weights[i] = max(0.0, self.weights[i])
                odds = self._odds()
                if self._objective(odds) <= start + 1e-9 or scale < 1e-4:
                    break
                scale /= 2
            old_sd = self.type_sd
            count = size - self.first_type
            if count:
                spread = sum(
                    self.weights[i] ** 2 + self.covariance[i][i]
                    for i in range(self.first_type, size)
                )
                self.type_sd = math.sqrt(
                    (spread + _TYPE_WEIGHT * _TYPE_SD**2) / (count + _TYPE_WEIGHT)
                )
            change = max(abs(a - b) for a, b in zip(before, self.weights, strict=True))
            if change < 1e-4 and abs(old_sd - self.type_sd) < 1e-3:
                break
        for i in fixed:
            self.covariance[i][i] = 0.0


def _dependence(problem: _Problem, units: Iterable[list[int]]) -> float:
    """Estimate the correlation between two mistakes in the same unit."""
    residuals = []
    for chance, y in zip(problem.chances(), problem.labels, strict=True):
        p = min(0.99, max(0.01, chance))
        residuals.append((y - p) / math.sqrt(p * (1 - p)))
    products = pairs = 0.0
    for members in units:
        m = len(members)
        if m > 1:
            total = sum(residuals[i] for i in members)
            # Every unit counts by its size, so that one huge unit does not decide.
            products += (total**2 - sum(residuals[i] ** 2 for i in members)) / (m - 1)
            pairs += m
    return min(1.0, max(0.0, products / pairs)) if pairs else 0.0


@dataclass(frozen=True, slots=True)
class Claim:
    """One place in a document, with the best claim about it and its confidence."""

    item: Observation
    estimate: Estimate

    @property
    def confidence(self) -> float:
        """The probability that the claim is right."""
        return self.estimate.confidence


@dataclass(frozen=True, slots=True)
class ConfidenceModel:
    """Measured confidence for every source that had labelled examples.

    Extractors often claim the same words. Taking the most confident claim picks
    the overconfident ones, so its number is too high. The model therefore works
    in two steps: ``votes`` rates each claim alone, and ``places`` learns, from
    votes made without their own document, how often the winner is really right.
    """

    sources: Mapping[Source, SourceModel]
    """Confidence of a claim on its own. This is what the core's tables hold."""
    votes: Mapping[Source, SourceModel]
    places: Mapping[str, SourceModel]
    """By kind."""
    dataset: str
    date: str

    def estimate(self, item: Observation) -> Estimate | None:
        """Return the confidence of a claim alone, or ``None`` if it was never measured."""
        model = self.sources.get(item.source)
        if model is None:
            return None
        return model.estimate(item.rule_id, item.raw_score, item.support, item.contract_type)

    def claims(self, observations: Iterable[Observation]) -> list[Claim]:
        """Settle overlapping claims of one kind and rate each place that is left.

        A person decides about a place once, not once per extractor, and an error
        found by three rules is still one error. Unmeasured claims are left out.
        """
        return [
            Claim(
                item,
                self.places[item.source.kind].estimate(
                    _name(item), vote, item.support, item.contract_type
                ),
            )
            for item, vote in _winners(self.votes, observations)
        ]

    def tables(self, *, knots: int = 33) -> list[dict[str, Any]]:
        """Return ``calibration/1`` tables for :meth:`lexnext.Registry.add_calibration`.

        The core knows neither contract types nor agreement, so the tables hold
        the confidence for a contract type that was not measured. Fit with
        ``use_support=False`` first: a table cannot say that agreement is missing.
        """
        out = []
        for source, model in sorted(self.sources.items()):
            if model.uses_support:
                raise ValueError("fit with use_support=False to make tables for the core")
            groups = {
                name.removeprefix("rule:"): _table_group(model, [name.removeprefix("rule:")], knots)
                for name in model.names
                if name.startswith("rule:")
            }
            # The core reads "*" for claims without a rule and for rules never seen.
            # When both can happen, the more careful number holds.
            others: list[str | None] = [None] if "no rule" in model.names else []
            if groups or not others:
                others.append("*")
            groups["*"] = _table_group(model, others, knots)
            out.append(
                {
                    "schema": "calibration/1",
                    **source._asdict(),
                    "groups": groups,
                    "fitted_on": {
                        "dataset": self.dataset,
                        "examples": model.examples,
                        "date": self.date,
                    },
                }
            )
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return a form that survives JSON."""
        return {
            "schema": SCHEMA,
            "dataset": self.dataset,
            "date": self.date,
            "sources": [{**k._asdict(), **_write(m)} for k, m in sorted(self.sources.items())],
            "votes": [{**k._asdict(), **_write(m)} for k, m in sorted(self.votes.items())],
            "places": [{"kind": k, **_write(m)} for k, m in sorted(self.places.items())],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConfidenceModel:
        """Read what :meth:`to_dict` wrote."""
        if data.get("schema") != SCHEMA:
            raise ValueError(f"the confidence model is not in the {SCHEMA!r} format")

        def read(name: str) -> dict[Source, SourceModel]:
            return {Source(*(m[f] for f in Source._fields)): _read(m) for m in data[name]}

        places = {m["kind"]: _read(m) for m in data["places"]}
        return cls(read("sources"), read("votes"), places, data["dataset"], data["date"])


def _write(model: SourceModel) -> dict[str, Any]:
    data = asdict(model)
    data["names"] = list(model.names)
    data["scored_rules"] = list(model.scored_rules)
    data["weights"] = list(model.weights)
    data["covariance"] = [list(row) for row in model.covariance]
    if model.curve is not None:
        data["curve"]["cuts"] = list(model.curve.cuts)
    return data


def _read(data: Mapping[str, Any]) -> SourceModel:
    values = {f.name: data[f.name] for f in fields(SourceModel)}
    size = len(values["names"])
    if len(values["weights"]) != size or [len(r) for r in values["covariance"]] != [size] * size:
        raise ValueError("the confidence model is damaged")
    values["names"] = tuple(values["names"])
    values["weights"] = tuple(values["weights"])
    values["covariance"] = tuple(tuple(row) for row in values["covariance"])
    if values["curve"] is not None:
        values["curve"] = Curve(**{**values["curve"], "cuts": tuple(values["curve"]["cuts"])})
    values["scored_rules"] = tuple(values["scored_rules"])
    numbers = [*values["weights"], *(x for row in values["covariance"] for x in row)]
    if not all(map(math.isfinite, [*numbers, values["type_sd"]])):
        raise ValueError("the confidence model is damaged")
    return SourceModel(**values)


def _name(item: Observation) -> str:
    return f"{item.source.extractor_id}/{item.rule_id}"


def _winners(
    votes: Mapping[Source, SourceModel], observations: Iterable[Observation]
) -> list[tuple[Observation, float]]:
    """Return the most confident of each group of overlapping claims, with its vote."""
    scored = [
        (o, votes[o.source].estimate(o.rule_id, o.raw_score).confidence)
        for o in observations
        if o.source in votes
    ]
    groups: defaultdict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, (item, _) in enumerate(scored):
        if item.place is not None:
            groups[(item.unit, item.place[0], item.source.kind)].append(i)
    lost: set[int] = set()
    for members in groups.values():
        rivals: defaultdict[int, list[int]] = defaultdict(list)
        spans = [Span(*(scored[i][0].place or ("", 0, 0))[1:]) for i in members]
        for one, other in overlapping(spans):
            if _nested(spans[one], spans[other]) and (
                scored[members[one]][0].source == scored[members[other]][0].source
            ):
                continue  # a clause inside a clause is not a second opinion
            rivals[members[one]].append(members[other])
            rivals[members[other]].append(members[one])
        for i in sorted(members, key=lambda i: (-scored[i][1], _order(scored[i][0]))):
            if i not in lost:
                lost.update(rivals[i])
    return [pair for i, pair in enumerate(scored) if i not in lost]


def _nested(one: Span, other: Span) -> bool:
    """Return whether one span lies in the other and is less than half its size."""
    small, large = sorted((one, other), key=len)
    return large.contains(small) and 2 * len(small) < len(large)


def _order(item: Observation) -> tuple[object, ...]:
    return (item.place, item.source, _rule(item.rule_id), item.key)


def _table_group(model: SourceModel, rules: Sequence[str | None], knots: int) -> dict[str, Any]:
    """Return one group of a core table: the lowest confidence among these rules."""

    def confidence(score: float | None) -> float:
        return min(model.estimate(rule, score).confidence for rule in rules)

    curve = model.curve
    # The core gives a claim without a score no confidence if there is a curve.
    known = [rule for rule in rules if _rule(rule) in model.names]
    unscored = bool(known) and not set(known) & set(model.scored_rules)
    if curve is None or unscored or curve.high <= curve.low:
        return {"constant": confidence(None if curve is None or unscored else curve.low)}
    low, high = curve.scale(curve.low), curve.scale(curve.high)
    steps = [k / (knots - 1) for k in range(knots)]
    if curve.probability:
        inner = [sigmoid(low + (high - low) * s) for s in steps]
    else:
        inner = [curve.low + (curve.high - curve.low) * s for s in steps]
    points = {curve.low, *(s for s in inner if curve.low < s < curve.high), curve.high}
    out: list[list[float]] = []
    best = 0.0
    for score in sorted(points):
        best = max(best, confidence(score))
        out.append([score, best])
    return {"knots": out}


def fit(
    observations: Iterable[Observation], *, dataset: str, date: str, use_support: bool = True
) -> ConfidenceModel:
    """Measure the confidence of every source in the labelled observations.

    Args:
        observations: Labelled extractions. Those with ``correct=None`` are refused.
        dataset: Name of the labelled data, kept for the record.
        date: The day of the measurement, kept for the record.
        use_support: Whether agreement between extractors may raise confidence.
    """
    items = list(observations)
    if any(o.correct is None for o in items):
        raise ValueError("fitting needs observations that somebody marked right or wrong")
    if not items:
        raise ValueError("fitting needs at least one observation")
    if any(o.rule_id == "*" for o in items):
        raise ValueError("a rule may not be called '*'; the core uses it for all other rules")
    sources = {
        source: _fit_source(group, use_support=use_support)
        for source, group in _by_source(items).items()
    }
    votes = _fit_votes(items)
    # Every place is rated by votes that never saw its unit, as new documents will be.
    parts: list[list[Observation]] = [[] for _ in range(_FOLDS)]
    units = sorted({o.unit for o in items}, key=lambda u: hashlib.sha256(u.encode()).digest())
    part_of = {unit: i % _FOLDS for i, unit in enumerate(units)}
    for o in items:
        parts[part_of[o.unit]].append(o)
    by_kind: defaultdict[str, list[Observation]] = defaultdict(list)
    for i, part in enumerate(parts):
        others = [o for j, other in enumerate(parts) if j != i for o in other]
        for item, vote in _winners(_fit_votes(others), part):
            by_kind[item.source.kind].append(replace(item, rule_id=_name(item), raw_score=vote))
    for source in votes:
        if source.kind not in by_kind:  # a kind seen in one part only
            for item, vote in _winners(votes, [o for o in items if o.source.kind == source.kind]):
                by_kind[source.kind].append(replace(item, rule_id=_name(item), raw_score=vote))
    places = {
        kind: _fit_source(group, use_support=use_support) for kind, group in sorted(by_kind.items())
    }
    return ConfidenceModel(sources, votes, places, dataset, date)


def _by_source(items: Iterable[Observation]) -> dict[Source, list[Observation]]:
    out: defaultdict[Source, list[Observation]] = defaultdict(list)
    for item in items:
        out[item.source].append(item)
    return dict(sorted(out.items()))


def _fit_votes(items: Iterable[Observation]) -> dict[Source, SourceModel]:
    return {
        source: _fit_source(group, use_support=False, use_types=False)
        for source, group in _by_source(items).items()
    }
