"""Sorting the claims about a document: accept, show to a person, or drop."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final

from lexnext import Document, Engine, Extraction, ExtractionResult

from .certify import Certificate, MissLimit, Per, Policy, Unit, certify
from .fit import Claim, ConfidenceModel, fit
from .observations import Observation, Opinion, observe, split_units
from .second import SecondOpinion, fit_second

SCHEMA: Final = "review-policy/1"
SCHEMA_SECOND: Final = "review-policy/2"
"""With a second model. Its own name, so that older code refuses it and never ignores it."""

NO_OPINION: Final = "no second opinion"


@dataclass(frozen=True, slots=True)
class Decision:
    """What happens to one extraction, and why."""

    extraction: Extraction[object]
    confidence: float | None
    """``None`` when this extractor version was never measured for this kind."""
    reason: str


@dataclass(frozen=True, slots=True)
class Review:
    """A document's extractions, sorted. Every extraction is in exactly one list.

    Relations are not sorted; read them from the result. Kinds are settled one by
    one, so ``date`` and ``date.effective`` may both appear for the same words.
    """

    accepted: tuple[Decision, ...]
    to_review: tuple[Decision, ...]
    """The least certain first: there a person's time changes most."""
    dropped: tuple[Decision, ...]
    superseded: tuple[Decision, ...]
    """Lost to a more confident claim about the same words."""
    known_type: bool
    """Whether this contract type was measured. If not, confidences allow for that."""


@dataclass(frozen=True, slots=True)
class Reviewer:
    """A confidence model with a certified policy. Ready to use on new documents."""

    model: ConfidenceModel
    policy: Policy
    misses: MissLimit | None = None
    second: SecondOpinion | None = None
    """Set when a second model's opinions were part of what was measured."""

    def review_text(
        self,
        engine: Engine,
        text: str | Document,
        *,
        locale: str,
        contract_type: str | None,
        accept_unseen_types: bool = False,
    ) -> Review:
        """Extract and sort in one go, with the setup that was certified.

        Raises ``ValueError`` when the engine lacks an extractor, in the exact
        version, that was there when the promise was proven. Without its
        opinion, other claims would win that used to lose.
        """
        kinds = sorted({s.kind for s in self.model.votes})
        steps = engine.plan(locale, kinds).steps
        present = {(step.spec.id, step.spec.version) for step in steps}
        missing = {(s.extractor_id, s.extractor_version) for s in self.model.votes} - present
        if missing:
            raise ValueError(f"the promise was proven with other extractors: {sorted(missing)}")
        result = engine.extract(text, locale=locale, kinds=kinds, overlaps="all")
        return self.review(
            result, contract_type=contract_type, accept_unseen_types=accept_unseen_types
        )

    def review(
        self,
        result: ExtractionResult,
        *,
        contract_type: str | None,
        accept_unseen_types: bool = False,
        opinions: Mapping[str, Opinion] | None = None,
    ) -> Review:
        """Sort the extractions of one document.

        Prefer :meth:`review_text`. The result must come from the same extractors
        as the labelled documents, with ``overlaps="all"`` and without
        ``min_confidence``; that cannot be checked here. Nothing is dropped
        unless a limit on missed facts was set.

        Args:
            result: What was extracted.
            contract_type: Spelled as in the labelled documents, or ``None``.
            accept_unseen_types: A promise for the measured mix of contract types
                does not cover other types, so by default nothing in them is
                accepted. ``True`` accepts on confidence alone. See
                :func:`leave_one_type_out` for how well that would have gone.
            opinions: What the second model said, by the id of the extraction. Needed
                when the reviewer was built with one. Claims without an opinion go to
                a person, with the reason ``"no second opinion"``: ask the model about
                those and call this again.
        """
        if self.policy.unit == "contract_type":
            contract_type = None  # proven for types the model does not know
        known = contract_type is not None and any(
            f"type:{contract_type}" in m.names for m in self.model.places.values()
        )
        typed = any(n.startswith("type:") for m in self.model.places.values() for n in m.names)
        covered = known or not typed or self.policy.unit == "contract_type" or accept_unseen_types
        items = observe(result, unit="", contract_type=contract_type, opinions=opinions)
        by_item = dict(zip(map(id, items), result.extractions, strict=True))
        accepted: list[Decision] = []
        to_review: list[Decision] = []
        dropped: list[Decision] = []
        strangers: list[Observation] = []
        for item in items:
            if item.source not in self.model.votes:
                strangers.append(item)
                to_review.append(Decision(by_item[id(item)], None, "never measured"))
        scored = self.model.claims(items)
        drop_below = None if self.misses is None else self.misses.threshold
        for first in scored:
            unread = self.second is not None and self.second.missing(first.item)
            claim = first if self.second is None or unread else self.second.apply([first])[0]
            extraction = by_item[id(claim.item)]
            needed = self.policy.threshold(claim.item)
            if any(_same_place(claim.item, other) for other in strangers):
                reason = "an unmeasured extractor claims the same words"
                to_review.append(Decision(extraction, claim.confidence, reason))
            elif not covered:
                reason = "contract type not measured"
                to_review.append(Decision(extraction, claim.confidence, reason))
            elif unread:
                to_review.append(Decision(extraction, claim.confidence, NO_OPINION))
            elif needed is not None and claim.confidence >= needed:
                accepted.append(Decision(extraction, claim.confidence, "above the limit"))
            elif drop_below is not None and claim.confidence < drop_below:
                dropped.append(Decision(extraction, claim.confidence, "too unlikely"))
            else:
                reason = "no certificate" if needed is None else "below the limit"
                to_review.append(Decision(extraction, claim.confidence, reason))
        kept = {id(claim.item) for claim in scored} | {id(item) for item in strangers}
        superseded = [
            Decision(by_item[id(item)], None, "lost to a more confident claim")
            for item in items
            if id(item) not in kept
        ]
        to_review.sort(key=lambda d: abs((d.confidence if d.confidence is not None else 0.5) - 0.5))
        return Review(
            tuple(accepted),
            tuple(to_review),
            tuple(dropped),
            tuple(superseded),
            known,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a form that survives JSON."""
        return {
            "schema": SCHEMA if self.second is None else SCHEMA_SECOND,
            "model": self.model.to_dict(),
            "policy": {
                "error": self.policy.error,
                "risk": self.policy.risk,
                "per": self.policy.per,
                "unit": self.policy.unit,
                "certificates": [asdict(c) for c in self.policy.certificates],
            },
            "misses": None if self.misses is None else asdict(self.misses),
            **({} if self.second is None else {"second": self.second.to_dict()}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Reviewer:
        """Read what :meth:`to_dict` wrote."""
        if data.get("schema") not in {SCHEMA, SCHEMA_SECOND}:
            raise ValueError(f"the reviewer is not in the {SCHEMA!r} or {SCHEMA_SECOND!r} format")
        policy = data["policy"]
        misses = data["misses"]
        return cls(
            ConfidenceModel.from_dict(data["model"]),
            Policy(
                policy["error"],
                policy["risk"],
                policy["per"],
                policy["unit"],
                tuple(Certificate(**c) for c in policy["certificates"]),
            ),
            None if misses is None else MissLimit(**misses),
            SecondOpinion.from_dict(data["second"]) if data["schema"] == SCHEMA_SECOND else None,
        )


def _same_place(one: Observation, other: Observation) -> bool:
    if one.place is None or other.place is None or one.source.kind != other.source.kind:
        return False
    return one.place[1] < other.place[2] and other.place[1] < one.place[2]


def build_reviewer(
    observations: Sequence[Observation],
    *,
    dataset: str,
    date: str,
    error: float = 0.1,
    risk: float = 0.1,
    per: Per = "all",
    unit: Unit = "unit",
    use_support: bool = True,
) -> Reviewer:
    """Measure confidence on half of the labelled units and certify on the other half.

    If the observations carry a second model's opinions, the limit is proven for the
    two together. The model must then have read every claim of the kinds it covers.
    """
    if unit == "contract_type":
        by_type = [_as_unit(o) for o in observations]
        first, _ = split_units(by_type)
        types = {o.unit for o in first}
        fitting = [o for o in observations if o.contract_type in types]
        companies = {o.unit for o in fitting}
        checking = [
            o for o in observations if o.contract_type not in types and o.unit not in companies
        ]
    else:
        fitting, checking = split_units(observations)
    model = fit(fitting, dataset=dataset, date=date, use_support=use_support)
    tuning, proving = model.claims(fitting), model.claims(checking)
    second = fit_second(tuning)
    if second is not None:
        tuning, proving = second.apply(tuning), second.apply(proving)
    policy = certify(tuning, proving, error=error, risk=risk, per=per, unit=unit)
    return Reviewer(model, policy, second=second)


def _as_unit(item: Observation) -> Observation:
    if item.contract_type is None:
        raise ValueError("this certificate needs the contract type of every claim")
    return Observation(item.contract_type, item.source)


@dataclass(frozen=True, slots=True)
class TypeResult:
    """What happened to one contract type that had been kept out."""

    contract_type: str
    claims: tuple[Claim, ...]
    policy: Policy

    @property
    def accepted(self) -> tuple[Claim, ...]:
        """The claims that would have passed without a person."""
        return tuple(c for c in self.claims if self.policy.accepts(c))

    @property
    def error(self) -> float | None:
        """The share of wrong claims among those, or ``None`` if there are none."""
        accepted = self.accepted
        if not accepted:
            return None
        return sum(not c.item.correct for c in accepted) / len(accepted)


def leave_one_type_out(
    observations: Sequence[Observation], *, error: float = 0.1, risk: float = 0.1, per: Per = "all"
) -> list[TypeResult]:
    """Treat every contract type in turn as unseen: measure and certify without it."""
    types = sorted({o.contract_type for o in observations if o.contract_type is not None})
    out = []
    for name in types:
        rest = [o for o in observations if o.contract_type != name]
        reviewer = build_reviewer(
            rest, dataset="leave one type out", date="", error=error, risk=risk, per=per
        )
        held_out = [o for o in observations if o.contract_type == name]
        claims = reviewer.model.claims(held_out)
        if reviewer.second is not None:
            claims = reviewer.second.apply(claims)
        out.append(TypeResult(name, tuple(claims), reviewer.policy))
    return out
