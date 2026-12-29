# SPDX-License-Identifier: MIT
"""Working records passed between the reading steps."""

from __future__ import annotations

from dataclasses import dataclass, field

from .model import NormKind
from .phrases import Phrase
from .tokens import Item


@dataclass(slots=True)
class Trigger:
    """Words of force, as token positions, and the verb they apply to."""

    a: int
    b: int
    kind: NormKind
    verb: int
    rule: str
    act: int = -1
    """Where the action starts, if not at the verb."""
    passive: bool = False
    modal: str = ""
    soft: bool = False
    """The verb alone does not show a duty, so the subject has to."""
    mid: list[tuple[int, int]] = field(default_factory=list)
    inverted: tuple[int, int] | None = None
    negative: bool = False
    list_next: bool = False
    grantee: tuple[int, int] | None = None
    times: list[tuple[int, int]] = field(default_factory=list)


@dataclass(slots=True)
class Subject:
    """Whose rule it is, as token positions."""

    a: int
    b: int
    clause: int
    """Where this clause begins, its linking words included."""
    person: bool
    negative: bool = False
    inherited: bool = False
    promisor: tuple[int, int] | None = None
    relative: bool = False


@dataclass(slots=True)
class Draft:
    """A norm in the making."""

    trig: Trigger
    subj: Subject | None
    kind: NormKind
    act: int
    end: int
    fronted: list[Phrase]
    bearer: tuple[int, int] | None
    counter: list[tuple[int, int]]
    score: float
    label: str | None = None
    clause: int = 0
    spread: list[Item] = field(default_factory=list)
    carved: tuple[int, int] | None = None
    """A whole carve-out after a ban: "except that: (a) ...; and (b) ..."."""
