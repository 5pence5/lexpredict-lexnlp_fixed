# SPDX-License-Identifier: MIT
"""Connects the obligations reader to the core."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from lexnext import Candidate, Context, ExtractorSpec, Part, Registry, TextValue, TextView
from lexnext.core.plugins import LazyResource
from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.plugin import PartyRecord, to_record
from lexnext.models import read_manifest

from . import neural
from .bearers import Bearers, KnownParty, find_bearers, points_only, with_actors, with_other_side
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
    parties: tuple[str, ...] = ()
    """The parties to the contract that it falls on, by name. Only the model fills this in."""
    parties_named: bool | None = None
    """Whether the text names them. If not, the model worked them out, and is wrong more often."""
    owed_to: tuple[str, ...] = ()
    """The parties on the other side: who gets what is owed, or who gave the leave."""


class ObligationExtractor:
    """Finds who must, may, must not and need not do what.

    By default this uses the rules alone. Give it the folder of the trained
    model, or anything with a ``guess`` method, to use both together. The version
    then ends in the first eight signs of the model's fingerprint.
    """

    spec = ExtractorSpec(
        id="obligations.rules",
        version="1.27.0",
        kinds=frozenset({*KINDS.values(), "consequence"}),
        locales=frozenset({"en"}),
        nested=True,
    )

    def __init__(self, model: neural.Model | str | Path | None = None) -> None:
        self._model: LazyResource[neural.Model] | None = None
        if model is None:
            return
        version, self._model = _lazy("3.19.0", model)
        self.spec = replace(
            self.spec,
            id="obligations.model",
            version=version,
            uses=frozenset({"party"}),
        )

    def load(self) -> None:
        """Load the model now, if there is one, instead of on first use."""
        if self._model:
            self._model.get()

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield one candidate for each norm and each consequence."""
        text = view.text
        model = self._model.get() if self._model else None
        result = neural.extract(text, model) if model else extract(text)
        judge = getattr(model, "judge", None)
        found: Sequence[Bearers | None] = [None] * len(result.norms)
        if judge:
            parties = with_actors(_parties(text, context), result.norms)
            found = find_bearers(text, parties, result.norms, judge)
            found = with_other_side(text, parties, result.norms, found)
        for norm, bearers in zip(result.norms, found, strict=True):
            yield _norm(norm, bearers)
        for effect in result.consequences:
            yield _consequence(effect)


class GuessExtractor:
    """Yields every guess of the model on its own, unsure ones included.

    This is for code that weighs several sources against each other. Most guesses
    with a low score are wrong. For norms to rely on, use ``ObligationExtractor``.
    """

    spec = replace(ObligationExtractor.spec, id="obligations.guesses", version="1.1.0")

    def __init__(self, model: neural.Model | str | Path) -> None:
        version, self._model = _lazy(self.spec.version, model)
        self.spec = replace(self.spec, version=version)

    def load(self) -> None:
        """Load the model now instead of on first use."""
        self._model.get()

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:  # noqa: ARG002
        """Yield one candidate for each guess, scored with what the model said."""
        for guess in self._model.get().guess(view.text):
            norm = neural.as_norm(view.text, guess)
            yield replace(_norm(norm), raw_score=min(1.0, max(0.0, guess.score)))


def _lazy(version: str, model: neural.Model | str | Path) -> tuple[str, LazyResource[neural.Model]]:
    """Use the same fingerprint for the extractor version and the deferred load."""
    if isinstance(model, (str, Path)):
        fingerprint = read_manifest(model).fingerprint
        return f"{version}+{fingerprint[:8]}", LazyResource(
            lambda: neural.OnnxModel(model, expected_fingerprint=fingerprint)
        )
    return version, LazyResource(lambda: model)


def _parts(*roles: tuple[str, tuple[Span | None, ...]]) -> tuple[Part, ...]:
    return tuple(Part(role, s.start, s.end) for role, spans in roles for s in spans if s)


def _parties(text: str, context: Context) -> list[KnownParty]:
    """Take the parties that another extractor found, or else look for them here."""
    records = [e.value for e in context.results("party") if isinstance(e.value, PartyRecord)]
    records = records or [to_record(p) for p in extract_parties(text).parties]
    return [
        KnownParty(name, tuple(n for n in (r.role, *r.aliases, *r.short_names) if n))
        for r in records
        if (name := r.name or r.role)
    ]


def _norm(norm: Norm, bearers: Bearers | None = None) -> Candidate:
    words = norm.bearer_resolved or norm.bearer
    actor = " ".join(words.text.split()) if words else ""
    if bearers and points_only(actor):
        actor = " and ".join(bearers.parties)
    return Candidate(
        kind=KINDS[norm.kind],
        start=norm.span.start,
        end=norm.span.end,
        value=NormValue(
            verb=norm.verb.text.lower(),
            trigger=" ".join(norm.trigger.text.lower().split()),
            actor=actor or None,
            label=norm.label,
            parties=bearers.parties if bearers else (),
            parties_named=bearers.named if bearers else None,
            owed_to=bearers.owed_to if bearers else (),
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


def register(registry: Registry, model: neural.Model | str | Path | None = None) -> None:
    """Add the extractor and its value type. With ``model``, it reads together with the rules."""
    registry.add_value("obligation.norm", NormValue)
    registry.add(ObligationExtractor(model))
