# SPDX-License-Identifier: MIT
"""Puts finds of the same fact from several sources together."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from lexnext import Candidate, Span

SAME = 0.5
"""Share of two spans' joint length that must be common before they are the same find."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Family:
    """Kinds that compete for the same words, and where to look to compare two finds."""

    name: str
    kinds: frozenset[str]
    main: str | None = None
    """The part to compare, such as ``action``. The whole find if None or missing."""
    cue: str | None = None
    """A short part that marks the same fact when both sources point at it, such as ``trigger``."""
    parts_from: tuple[tuple[str, str], ...] = ()
    """Roles to take from one source when it saw the fact too: ``(("condition", "x.model"),)``."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "kinds", frozenset(self.kinds))
        if not self.kinds:
            raise ValueError("a family needs at least one kind")


@dataclass(frozen=True, slots=True)
class Find:
    """One candidate, with the source that made it."""

    source: str
    candidate: Candidate
    main: Span
    cue: Span | None


@dataclass(frozen=True, slots=True)
class Group:
    """The finds of one fact, at most one from each source, best source first."""

    finds: tuple[Find, ...]
    sources: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", tuple(find.source for find in self.finds))

    @property
    def first(self) -> Find:
        """The find of the most trusted source."""
        return self.finds[0]


def share(a: Span, b: Span) -> float:
    """Return how much of their joint length two spans have in common."""
    common = min(a.end, b.end) - max(a.start, b.start)
    return max(0, common) / max(1, max(a.end, b.end) - min(a.start, b.start))


def find_of(source: str, candidate: Candidate, family: Family) -> Find:
    """Wrap a candidate."""

    def place(role: str | None) -> Span | None:
        return next((part.span for part in candidate.parts if part.role == role), None)

    main = place(family.main) or Span(candidate.start, candidate.end)
    return Find(source, candidate, main, place(family.cue))


def closeness(a: Find, b: Find) -> float:
    """Return above 0 if two finds are about the same fact, and more for a better match."""
    common = share(a.main, b.main)
    cues = a.cue is not None and b.cue is not None and a.cue.overlaps(b.cue)
    return cues + common if common > SAME or (cues and a.main.overlaps(b.main)) else 0.0


def pool(
    finds: Iterable[tuple[str, Candidate]], order: Sequence[str], family: Family
) -> list[Group]:
    """Group finds that are about the same fact, one from each source at most.

    Sources join in ``order``. Each find goes to the group it fits best, and
    two finds of one source always stay apart.
    """
    by_source: dict[str, list[Find]] = {source: [] for source in order}
    for source, candidate in finds:
        if candidate.kind in family.kinds:
            by_source[source].append(find_of(source, candidate, family))
    groups: list[list[Find]] = []
    for source in order:
        new = sorted(by_source[source], key=_position)
        pairs = sorted(_pairs(groups, new), reverse=True)
        taken: set[int] = set()
        placed: set[int] = set()
        for _, minus_group, minus_find in pairs:
            group, find = -minus_group, -minus_find
            if group not in taken and find not in placed:
                groups[group].append(new[find])
                taken.add(group)
                placed.add(find)
        groups += [[find] for i, find in enumerate(new) if i not in placed]
        groups.sort(key=lambda group: _position(group[0]))
    return [Group(tuple(group)) for group in groups]


def _position(find: Find) -> tuple[int, int, int, int, str, str]:
    c = find.candidate
    return find.main.start, find.main.end, c.start, c.end, c.kind, c.rule_id or ""


def _pairs(groups: list[list[Find]], new: list[Find]) -> Iterable[tuple[float, int, int]]:
    """Yield every match between a group and a new find. Only nearby ones are compared."""
    if not groups or not new:
        return
    starts = [find.main.start for find in new]
    longest = max(find.main.end - find.main.start for find in new)
    for g, group in enumerate(groups):
        low = min(find.main.start for find in group) - longest
        high = max(find.main.end for find in group)
        for n in range(bisect_left(starts, low), bisect_left(starts, high)):
            fit = max(closeness(find, new[n]) for find in group)
            if fit:
                yield fit, -g, -n
