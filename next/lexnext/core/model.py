"""The public result types.

All of them are frozen, slotted dataclasses with value equality and hashing.
Positions are Python string indexes into the original text: Unicode code
points, start included, end excluded.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from operator import attrgetter
from typing import Final, Literal

type Scalar = str | int | bool | None
type Attributes = tuple[tuple[str, Scalar], ...]
type TargetType = Literal["extraction", "block"]

KIND_PATTERN: Final = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*")


def is_kind(name: str) -> bool:
    """Return whether ``name`` is a well-formed kind, such as ``date.effective``."""
    return KIND_PATTERN.fullmatch(name) is not None


def kind_matches(requested: str, kind: str) -> bool:
    """Return whether asking for ``requested`` also returns ``kind``."""
    return kind == requested or kind.startswith(requested + ".")


def freeze_attributes(items: Mapping[str, Scalar] | Iterable[tuple[str, Scalar]]) -> Attributes:
    """Check attributes and sort them by key."""
    mapping = dict(items)
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError("attribute names must be str")
        if value is not None and not isinstance(value, (str, int)):
            raise TypeError("attribute values must be str, int, bool or None")
    return tuple(sorted(mapping.items()))


@dataclass(frozen=True, slots=True, order=True)
class Span:
    """A half-open range of positions."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if not 0 <= self.start <= self.end:
            raise ValueError("a span needs 0 <= start <= end")

    def __len__(self) -> int:
        return self.end - self.start

    def contains(self, other: Span) -> bool:
        """Return whether ``other`` lies completely inside this span."""
        return self.start <= other.start and other.end <= self.end

    def overlaps(self, other: Span) -> bool:
        """Return whether the two spans share at least one position."""
        return max(self.start, other.start) < min(self.end, other.end)


@dataclass(frozen=True, slots=True)
class Provenance:
    """What produced a result."""

    extractor_id: str
    extractor_version: str
    rule_id: str | None
    """Which rule or model head fired."""
    locale: str
    """The locale the extractor declared."""
    view: str
    """The view it read."""


@dataclass(frozen=True, slots=True)
class Part:
    """A named piece of an extraction, such as the ``actor`` of an obligation.

    Roles may repeat, so a list of conditions is several parts with one role.
    A part may lie outside the main span.
    """

    role: str
    start: int
    end: int
    value: object | None = None

    def __post_init__(self) -> None:
        if not is_kind(self.role):
            raise ValueError("a part role must look like a kind, for example 'actor'")

    @property
    def span(self) -> Span:
        """The position of the part."""
        return Span(self.start, self.end)


@dataclass(frozen=True, slots=True)
class Extraction[V]:
    """One typed fact with its exact source position."""

    id: str
    kind: str
    start: int
    end: int
    text: str
    value: V | None
    """``None`` means it was found, but its value could not be determined."""
    alternatives: tuple[V, ...]
    """Other valid readings, best first."""
    locale: str
    """The locale the caller asked for."""
    confidence: float | None
    """Measured probability of being right, or ``None`` when nobody measured it."""
    raw_score: float | None
    """Whatever the extractor reported. Not comparable between extractors."""
    evidence: tuple[Span, ...]
    parts: tuple[Part, ...]
    attributes: Attributes
    provenance: Provenance

    def __reduce__(self) -> tuple[object, ...]:
        # Half the time of the default. Batches send very many of these between processes.
        return Extraction, _extraction_fields(self)

    @property
    def span(self) -> Span:
        """The position of the extraction."""
        return Span(self.start, self.end)

    def attribute(self, name: str, default: Scalar = None) -> Scalar:
        """Return one attribute."""
        return dict(self.attributes).get(name, default)

    def parts_of(self, role: str) -> tuple[Part, ...]:
        """Return the parts with this role, in the order the extractor gave them."""
        return tuple(part for part in self.parts if part.role == role)


_extraction_fields: Final = attrgetter(*(f.name for f in fields(Extraction)))


@dataclass(frozen=True, slots=True)
class Relation:
    """A link from one extraction to another extraction or to a document block."""

    id: str
    kind: str
    source_id: str
    target_id: str
    target_type: TargetType
    confidence: float | None
    raw_score: float | None
    evidence: tuple[Span, ...]
    provenance: Provenance


@dataclass(frozen=True, slots=True)
class Issue:
    """Something the caller should know about. Never contains document text."""

    code: str
    """Stable and machine readable."""
    message: str
    extractor_id: str | None = None
