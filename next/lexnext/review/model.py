"""What a review returns."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Final, Literal

type Group = Literal["contradiction", "one_sided", "money", "time", "gap"]

GROUPS: Final[dict[Group, str]] = {
    "contradiction": "Contradictions",
    "one_sided": "One-sided terms",
    "money": "Money at risk",
    "time": "Time traps",
    "gap": "Gaps",
}
"""Group to title, in reading order."""


@dataclass(frozen=True, slots=True)
class Quote:
    """Words of the contract. ``text`` is exactly ``contract[start:end]``."""

    start: int
    end: int
    text: str
    clause: str = ""
    """The number of the clause it stands in, or empty when it has none."""


@dataclass(frozen=True, slots=True)
class Point:
    """One thing worth a reader's attention."""

    check: str
    """Which check found it, such as ``renewal``. :data:`~lexnext.review.CHECKS` lists them."""
    group: Group
    title: str
    """What was found, in one sentence."""
    why: str
    """Why it may matter, or what to look at."""
    quotes: tuple[Quote, ...] = ()
    """The words it rests on. Empty only when the point is that something was not found."""
    sure: bool = True
    """False when the words can well be read another way."""
    weight: int = 50
    """What to read first, from 0 to 100. Set by hand. It is no probability."""
    party: str = ""
    """The party a one-sided term favours, by the name the contract uses."""

    def to_dict(self) -> dict[str, Any]:
        """Return plain data, ready for JSON."""
        return {
            "check": self.check,
            "group": self.group,
            "title": self.title,
            "why": self.why,
            "sure": self.sure,
            "weight": self.weight,
            "party": self.party,
            "quotes": [
                {"start": q.start, "end": q.end, "text": q.text, "clause": q.clause}
                for q in self.quotes
            ],
        }


@dataclass(frozen=True, slots=True)
class Review:
    """The points of one contract, the most important first."""

    kind: str
    """What sort of contract it seems to be, or ``unknown``. The gaps depend on it."""
    points: tuple[Point, ...] = ()
    """What to read first."""
    doubtful: tuple[Point, ...] = ()
    """What may be nothing. Show it apart from ``points``."""
    not_checked: tuple[str, ...] = field(default=())
    """What was left out for this contract, and why."""

    def __iter__(self) -> Iterator[Point]:
        yield from self.points
        yield from self.doubtful

    def of(self, check: str) -> tuple[Point, ...]:
        """Return the points of one check, doubtful ones included."""
        return tuple(p for p in self if p.check == check)

    def to_dict(self) -> dict[str, Any]:
        """Return plain data, ready for JSON. The quotes hold words of the contract."""
        return {
            "schema": "review/1",
            "offset_unit": "codepoint",
            "kind": self.kind,
            "points": [p.to_dict() for p in self.points],
            "doubtful": [p.to_dict() for p in self.doubtful],
            "not_checked": list(self.not_checked),
        }
