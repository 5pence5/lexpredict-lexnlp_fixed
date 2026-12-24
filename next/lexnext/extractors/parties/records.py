# SPDX-License-Identifier: MIT
"""Records returned by the party extractor.

Every value keeps the half-open character range it was read from, so
``text[value.start:value.end]`` always shows the evidence. Values that a rule
worked out instead of reading (such as a capacity) say so in ``source``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Literal

PartyKind = Literal["company", "individual", "government", "other"]
MentionKind = Literal["name", "alias", "short_name"]
ReferenceKind = Literal["collective", "other_party", "such_party", "pronoun", "either_role"]


@dataclass(frozen=True, slots=True)
class Value:
    """A piece of text read from the contract."""

    text: str
    start: int
    end: int
    source: str = "introduction"


@dataclass(frozen=True, slots=True)
class Alias:
    """A label for a party.

    ``stated`` is true when the contract defines the label, and false when it is
    a short form of the name that the contract uses without defining it.
    """

    text: str
    start: int
    end: int
    is_role: bool = False
    stated: bool = True


@dataclass(frozen=True, slots=True)
class Signatory:
    """A person who signs for a party."""

    name: str
    start: int
    end: int
    title: str | None = None


@dataclass(frozen=True, slots=True)
class Mention:
    """A place where the contract names a party. Joint labels carry several ids."""

    start: int
    end: int
    party_ids: tuple[str, ...]
    kind: MentionKind


@dataclass(frozen=True, slots=True)
class Reference:
    """A place that points at parties without naming them ("each party", "it").

    ``either_role`` marks labels such as "Receiving Party", which any of the
    listed parties can fill depending on the facts.
    """

    start: int
    end: int
    party_ids: tuple[str, ...]
    kind: ReferenceKind
    score: float


@dataclass(frozen=True, slots=True)
class Party:
    """One party to the contract."""

    id: str
    name: str | None
    start: int
    end: int
    kind: PartyKind
    aliases: tuple[Alias, ...] = ()
    role: str | None = None
    capacity: str | None = None
    capacity_source: Literal["role", "text", "title"] | None = None
    entity_type: Value | None = None
    jurisdiction: Value | None = None
    jurisdiction_code: str | None = None
    address: Value | None = None
    registration_number: Value | None = None
    former_names: tuple[str, ...] = ()
    signatories: tuple[Signatory, ...] = ()
    in_introduction: bool = True
    """False when only the signature pages name the party."""
    score: float = 1.0
    """How much of the expected wording was found. A rule score, not a probability."""
    rules_agree: bool | None = None
    """When a model gave the list: whether the rules found this party too. Check those they
    did not find first. ``None`` when no model was used."""


@dataclass(frozen=True, slots=True)
class PartyResult:
    """All parties of one contract, with every place that refers to them."""

    parties: tuple[Party, ...]
    mentions: tuple[Mention, ...] = ()
    references: tuple[Reference, ...] = ()

    def mentions_of(self, party_id: str) -> tuple[Mention, ...]:
        """Return the mentions of one party, joint mentions included."""
        return tuple(m for m in self.mentions if party_id in m.party_ids)

    def to_dict(self) -> dict[str, Any]:
        """Return plain dictionaries and lists, ready for JSON."""
        return dataclasses.asdict(self)
