# SPDX-License-Identifier: MIT
"""Connects the party extractor to the engine."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Final, Literal

from lexnext import Candidate, ExtractorSpec, Registry, TextValue
from lexnext.ai.models import Model
from lexnext.core.model import Part, Span
from lexnext.core.plugins import Context, Link
from lexnext.core.views import TextView

from .ai_reader import PROMPT_VERSION, read_parties
from .extract import extract_parties
from .records import Party, PartyKind, PartyResult

VERSION: Final = "1.1.2"
_MODEL_VERSION: Final = "1.1.3"
REFERS_TO: Final = "mention.refers_to"


@dataclass(frozen=True, slots=True)
class SignatoryRecord:
    """A person who signs, with their job title when it is printed."""

    name: str
    title: str | None


@dataclass(frozen=True, slots=True)
class PartyRecord:
    """Everything the contract says about one party. Positions are in the parts."""

    name: str | None
    kind: PartyKind
    role: str | None
    """The role word the contract gives, such as ``Supplier``."""
    capacity: str | None
    """What the party does, in our own terms, such as ``licensor``."""
    capacity_source: Literal["role", "text", "title"] | None
    """``role`` when the role word says it. Otherwise it was worked out."""
    aliases: tuple[str, ...]
    """Labels the contract defines."""
    short_names: tuple[str, ...]
    """Short forms the contract uses without defining them."""
    entity_type: str | None
    jurisdiction: str | None
    jurisdiction_code: str | None
    """ISO 3166 code of the place of formation."""
    address: str | None
    registration_number: str | None
    former_names: tuple[str, ...]
    signatories: tuple[SignatoryRecord, ...]


def to_record(party: Party) -> PartyRecord:
    """Return the values of a party without their positions."""
    return PartyRecord(
        name=party.name,
        kind=party.kind,
        role=party.role,
        capacity=party.capacity,
        capacity_source=party.capacity_source,
        aliases=tuple(a.text for a in party.aliases if a.stated),
        short_names=tuple(a.text for a in party.aliases if not a.stated),
        entity_type=party.entity_type.text if party.entity_type else None,
        jurisdiction=party.jurisdiction.text if party.jurisdiction else None,
        jurisdiction_code=party.jurisdiction_code,
        address=party.address.text if party.address else None,
        registration_number=party.registration_number.text if party.registration_number else None,
        former_names=party.former_names,
        signatories=tuple(SignatoryRecord(s.name, s.title) for s in party.signatories),
    )


def _parts(party: Party) -> tuple[Part, ...]:
    parts = [Part("name", party.start, party.end)] if party.name else []
    parts += [
        Part("role" if a.text == party.role else "alias", a.start, a.end)
        for a in party.aliases
        if a.stated
    ]
    parts += [
        Part(role, value.start, value.end)
        for role, value in (
            ("entity_type", party.entity_type),
            ("jurisdiction", party.jurisdiction),
            ("address", party.address),
            ("registration_number", party.registration_number),
        )
        if value
    ]
    parts += [Part("signatory", s.start, s.end, TextValue(s.name)) for s in party.signatories]
    return tuple(parts)


class PartyExtractor:
    """Finds the parties to a contract and every place that refers to them."""

    spec = ExtractorSpec(
        id="parties.contract",
        version=VERSION,
        kinds=frozenset({"party", "mention.party", "mention.reference"}),
        locales=frozenset({"en"}),
        relations=frozenset({REFERS_TO}),
    )

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:  # noqa: ARG002
        """Yield one ``party`` for each record, then its mentions, linked to it."""
        yield from _candidates(self._read(view.text))

    def _read(self, text: str) -> PartyResult:
        return extract_parties(text)


class ModelPartyExtractor(PartyExtractor):
    """The same, where a language model gives the list of parties. See :mod:`.ai_reader`.

    It is never registered for you. Build it with a model and add it to a registry
    in the place of :class:`PartyExtractor`.
    """

    spec = replace(
        PartyExtractor.spec, id="parties.model", version=f"{_MODEL_VERSION}+prompt.{PROMPT_VERSION}"
    )

    def __init__(self, model: Model, *, trained: bool = False) -> None:
        self._model: Final = model
        self._trained: Final = trained

    def _read(self, text: str) -> PartyResult:
        return read_parties(text, model=self._model, trained=self._trained)


def _rule_of(party: Party) -> str:
    """Say which reading found a party."""
    if party.rules_agree is not None:
        return "model_and_rules" if party.rules_agree else "model_only"
    return "introduction" if party.in_introduction else "signature"


def _candidates(found: PartyResult) -> Iterator[Candidate]:
    for party in found.parties:
        yield Candidate(
            kind="party",
            start=party.start,
            end=party.end,
            value=to_record(party),
            raw_score=party.score,
            rule_id=_rule_of(party),
            evidence=tuple(Span(s.start, s.end) for s in party.signatories),
            parts=_parts(party),
            key=party.id,
        )
    for mention in found.mentions:
        yield Candidate(
            kind="mention.party",
            start=mention.start,
            end=mention.end,
            rule_id=mention.kind,
            links=tuple(Link(kind=REFERS_TO, key=i) for i in mention.party_ids),
        )
    for reference in found.references:
        yield Candidate(
            kind="mention.reference",
            start=reference.start,
            end=reference.end,
            raw_score=reference.score,
            rule_id=reference.kind,
            links=tuple(Link(kind=REFERS_TO, key=i) for i in reference.party_ids),
        )


def register(registry: Registry) -> None:
    """Add the extractor and its value type."""
    registry.add_value("party.record", PartyRecord)
    registry.add(PartyExtractor())


def register_with_model(registry: Registry, model: Model, *, trained: bool = False) -> None:
    """Add the reader that asks a model, in the place of the usual extractor.

    Set ``trained`` when it is the small party model. See :func:`.read_parties`.
    """
    registry.add_value("party.record", PartyRecord)
    registry.add(ModelPartyExtractor(model, trained=trained))
