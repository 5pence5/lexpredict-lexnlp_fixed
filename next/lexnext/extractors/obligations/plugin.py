# SPDX-License-Identifier: MIT
"""Connects the obligations reader to the core."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from lexnext import Candidate, Context, ExtractorSpec, Part, Registry, TextValue, TextView

from .engine import extract
from .model import Consequence, Norm, Span

KINDS = {
    "obligation": "obligation",
    "prohibition": "prohibition",
    "right": "permission",
    "exemption": "exemption",
}


@dataclass(frozen=True, slots=True)
class NormValue:
    """The gist of a norm. The exact words are in the parts."""

    verb: str
    trigger: str
    actor: str | None = None
    """Who is bound or free. A pronoun is replaced by what it stands for, if found."""
    label: str | None = None
    """The list label the norm came from, such as ``(a)``."""


class ObligationExtractor:
    """Finds who must, may, must not and need not do what."""

    spec = ExtractorSpec(
        id="obligations.rules",
        version="1.0.0",
        kinds=frozenset({*KINDS.values(), "consequence"}),
        locales=frozenset({"en"}),
        nested=True,
    )

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:  # noqa: ARG002
        """Yield one candidate for each norm and each consequence."""
        result = extract(view.text)
        for norm in result.norms:
            yield _norm(norm)
        for effect in result.consequences:
            yield _consequence(effect)


def _parts(*roles: tuple[str, tuple[Span | None, ...]]) -> tuple[Part, ...]:
    return tuple(Part(role, s.start, s.end) for role, spans in roles for s in spans if s)


def _norm(norm: Norm) -> Candidate:
    actor = norm.bearer_resolved or norm.bearer
    return Candidate(
        kind=KINDS[norm.kind],
        start=norm.span.start,
        end=norm.span.end,
        value=NormValue(
            verb=norm.verb.text.lower(),
            trigger=" ".join(norm.trigger.text.lower().split()),
            actor=" ".join(actor.text.split()) if actor else None,
            label=norm.label,
        ),
        raw_score=norm.confidence,
        rule_id=norm.rule,
        parts=_parts(
            ("actor", (norm.bearer,)),
            ("subject", (norm.subject,)),
            ("trigger", (norm.trigger,)),
            ("action", (norm.action,)),
            ("counterparty", norm.counterparties),
            ("condition", norm.conditions),
            ("exception", norm.exceptions),
            ("timing", norm.timing),
        ),
    )


def _consequence(effect: Consequence) -> Candidate:
    return Candidate(
        kind="consequence",
        start=effect.span.start,
        end=effect.span.end,
        value=TextValue(" ".join(effect.effect.text.split())),
        raw_score=effect.confidence,
        rule_id="consequence",
        parts=_parts(
            ("trigger", (effect.cue,)),
            ("action", (effect.effect,)),
            ("condition", (effect.condition,)),
        ),
    )


def register(registry: Registry) -> None:
    """Add the extractor and its value type."""
    registry.add_value("obligation.norm", NormValue)
    registry.add(ObligationExtractor())
