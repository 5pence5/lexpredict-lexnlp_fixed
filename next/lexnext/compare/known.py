"""Uses what is known to be unchanged, such as the words of a redline that no edit touched."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from lexnext.compare.tokens import Token


class Stretch(Protocol):
    """The same words in both texts: ``old_text[old:old + length]`` and the same in the new one."""

    @property
    def old(self) -> int:
        """Where the words start in the old text."""

    @property
    def new(self) -> int:
        """Where the words start in the new text."""

    @property
    def length(self) -> int:
        """How many characters there are."""


class Known:
    """Finds the place in the new text of a word of the old one."""

    def __init__(self, stretches: Iterable[Stretch], old_text: str, new_text: str) -> None:
        """Check the stretches and put them in order."""
        self._items = sorted((s.old, s.new, s.length) for s in stretches)
        self._starts = [s[0] for s in self._items]
        for old, new, length in self._items:
            fits = old >= 0 and new >= 0 and length >= 0
            if not fits or old_text[old : old + length] != new_text[new : new + length]:
                msg = f"The texts differ at {old} in the old and {new} in the new version."
                raise ValueError(msg)

    def __bool__(self) -> bool:
        """Return whether anything is known."""
        return bool(self._items)

    def twin(self, token: Token) -> tuple[int, int] | None:
        """Return the place in the new text of a word that no change touched."""
        n = bisect_right(self._starts, token.start) - 1
        if n < 0:
            return None
        old, new, length = self._items[n]
        if token.end > old + length:
            return None
        return token.start - old + new, token.end - old + new

    def pairs(self, old: Sequence[Token], new: Sequence[Token]) -> list[tuple[int, int]]:
        """Return the positions in two lists of the words that are the same words."""
        places = {(t.start, t.end): n for n, t in enumerate(new)}
        found = []
        for i, token in enumerate(old):
            place = self.twin(token)
            j = places.get(place) if place else None
            # A reference can point to another clause although its own words are the same.
            if j is not None and new[j].key == token.key:
                found.append((i, j))
        return _rising(found)

    def shares(
        self, old: Sequence[Sequence[Token]], new: Sequence[Sequence[Token]]
    ) -> dict[tuple[int, int], float]:
        """Return for two clauses which part of the larger one is known to be in both."""
        home = {(t.start, t.end): j for j, unit in enumerate(new) for t in unit if not t.light}
        found: dict[tuple[int, int], float] = {}
        for i, unit in enumerate(old):
            heavy = [t for t in unit if not t.light]
            hits: Counter[int] = Counter()
            for token in heavy:
                place = self.twin(token)
                if place in home:
                    hits[home[place]] += 1
            for j, count in hits.items():
                size = max(len(heavy), sum(1 for t in new[j] if not t.light))
                found[i, j] = count / size
        return found


def _rising(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the longest run of pairs that keeps the order on both sides."""
    ends: list[int] = []
    last: list[int] = []
    before = [-1] * len(pairs)
    for n, (_, j) in enumerate(pairs):
        at = bisect_left(ends, j)
        if at == len(ends):
            ends.append(j)
            last.append(n)
        else:
            ends[at], last[at] = j, n
        before[n] = last[at - 1] if at else -1
    result = []
    n = last[-1] if last else -1
    while n >= 0:
        result.append(pairs[n])
        n = before[n]
    return result[::-1]
