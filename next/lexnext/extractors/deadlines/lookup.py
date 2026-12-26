"""Find the dates a deadline can refer to, in their original order in the contract."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from operator import attrgetter

from .contract import DefinedDate, DefinedPeriod, names_term
from .dates import DateMention
from .scan import PeriodItem


def dates_starting(
    dates: tuple[DateMention, ...], first: int, last: int
) -> tuple[DateMention, ...]:
    """Return the mentions starting between the two positions, inclusive."""
    start = bisect_left(dates, first, key=attrgetter("start"))
    end = bisect_right(dates, last, lo=start, key=attrgetter("start"))
    return dates[start:end]


def periods_at(periods: tuple[PeriodItem, ...], position: int) -> tuple[PeriodItem, ...]:
    """Several periods can start at the same place."""
    key = attrgetter("quantity.start")
    start = bisect_left(periods, position, key=key)
    end = bisect_right(periods, position, lo=start, key=key)
    return periods[start:end]


class Definitions[T: (DefinedDate, DefinedPeriod)]:
    """Narrow the search for a named date before checking the surrounding words."""

    def __init__(self, definitions: Sequence[T]) -> None:
        self._by_name: dict[str, list[tuple[int, T]]] = {}
        self._all: Sequence[T] = definitions
        for i, entry in enumerate(definitions):
            self._by_name.setdefault(entry.term.lower(), []).append((i, entry))
        self._ascii = all(name.isascii() for name in self._by_name)

    def matching(self, words: str) -> list[T]:
        """Match a trigger with spaces already normalized, keeping duplicate definitions."""
        if not self._by_name:
            return []
        # IGNORECASE can match letters that lower() treats differently.
        if not self._ascii or not words.isascii() or len(self._by_name) == 1:
            return [entry for entry in self._all if names_term(entry.term, words)]
        # names_term permits up to "the date of the" before the name, and
        # "hereof" or "of this Agreement" after it. Check all possible names,
        # including ones that themselves start with "The".
        parts = words.lower().split()
        names = {
            " ".join(parts[start:end])
            for start in range(min(len(parts), 5))
            for end in (len(parts), len(parts) - 1, len(parts) - 3)
            if start < end
        }
        candidates = [pair for name in names for pair in self._by_name.get(name, ())]
        return [entry for _, entry in sorted(candidates) if names_term(entry.term, words)]
