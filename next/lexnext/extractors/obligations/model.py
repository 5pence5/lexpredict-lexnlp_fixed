# SPDX-License-Identifier: MIT
"""Record types. Every position is a half-open code point offset into the input text."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

type NormKind = Literal["obligation", "prohibition", "right", "exemption"]


@dataclass(frozen=True, slots=True, order=True)
class Span:
    """A piece of the source, where ``text == source[start:end]`` always holds."""

    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Norm:
    """One rule about conduct: who must, may, must not or need not do what."""

    id: str
    kind: NormKind
    span: Span
    """From the first to the last piece of this norm."""
    trigger: Span
    """The words that carry the force, such as "shall not" or "is entitled to"."""
    verb: Span
    action: Span
    subject: Span | None = None
    """What the sentence is about. In "The Fees shall be paid by Acme" it is "The Fees"."""
    bearer: Span | None = None
    """Who must, may or must not act. None when the text does not say."""
    bearer_resolved: Span | None = None
    """What a pronoun or "such party" in ``bearer`` stands for, if found."""
    counterparties: tuple[Span, ...] = ()
    """Who the action is directed to."""
    conditions: tuple[Span, ...] = ()
    exceptions: tuple[Span, ...] = ()
    timing: tuple[Span, ...] = ()
    label: str | None = None
    """The list label this norm came from, such as "(a)"."""
    rule: str = ""
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Return plain dictionaries, ready for JSON."""
        return asdict(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class Consequence:
    """What follows from a failure or breach when no party is told to act.

    "Overdue sums bear interest at 4%" is one. A consequence that is itself a
    duty or a right ("if the Supplier fails to deliver, the Buyer may
    terminate") is a :class:`Norm` with the failure in ``conditions``.
    """

    id: str
    span: Span
    cue: Span
    effect: Span
    condition: Span | None = None
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Return plain dictionaries, ready for JSON."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Result:
    """Everything found in one text."""

    norms: tuple[Norm, ...] = field(default=())
    consequences: tuple[Consequence, ...] = field(default=())
