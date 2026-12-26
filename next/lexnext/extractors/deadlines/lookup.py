"""Find the dates a deadline can refer to, in their original order in the contract."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Mapping, Sequence
from datetime import date
from operator import attrgetter

from .contract import DefinedDate, DefinedPeriod, names_term
from .dates import DateMention
from .events import choice_name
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


type Given = tuple[str, date | None]  # None when two names for one event give different dates


class GivenEvents:
    """The dates supplied by the caller, longest name first when several suit."""

    def __init__(self, events: Mapping[str, date]) -> None:
        names = {raw: " ".join(raw.lower().split()) for raw in events}
        self._keys = {name: choice_name(name.removeprefix("the ")) for name in names.values()}
        self._originals = {raw: self._keys[name] for raw, name in names.items()}
        self._matched: set[tuple[str, str]] = set()
        given = sorted(names.items(), key=lambda pair: -len(pair[1]))
        self._exact: dict[tuple[str, str], Given] = {}
        self._plain: list[Given] = []
        lengths = set()
        for raw, name in given:
            day = events[raw]
            if not name:
                raise ValueError("an event needs a name")
            if not isinstance(day, date):
                raise TypeError("an event needs a date or datetime")
            key = self._keys[name]
            if key in self._exact:
                old_name, old_day = self._exact[key]
                # Local times with different offsets can compare equal in a repeated hour.
                if old_day is not None and old_day.isoformat() != day.isoformat():
                    self._exact[key] = old_name, None
            else:
                self._exact[key] = name, day
            if not key[1]:
                lengths.add(len(key[0]))
        self._lengths = sorted(lengths, reverse=True)
        for _, name in given:
            key = self._keys[name]
            if not key[1]:
                self._plain.append((name, self._exact[key][1]))

    def record(self, name: str) -> None:
        """Remember a match, including equivalent names and conflicting dates."""
        self._matched.add(self._keys[name])

    def unmatched(self) -> tuple[str, ...]:
        """Return unused names as supplied by the caller, in order."""
        return tuple(raw for raw, key in self._originals.items() if key not in self._matched)

    def match(self, words: str, text: str, start: int, end: int) -> Given | None:
        """Find this event, including any continuation in the contract."""
        if not self._exact:
            return None
        key = choice_name(words.lower().removeprefix("the "))
        match = self._exact.get(key)
        if key[1] or not self._lengths or self._lengths[0] <= end - start:
            return match
        # The reader can stop before the end of a longer name supplied by the caller.
        ahead = " ".join(text[start : end + 2 * self._lengths[0]].lower().split())
        ahead = ahead.removeprefix("the ")
        for size in self._lengths:
            if size <= end - start:
                break
            if size > len(ahead):
                continue
            tail = ahead[size : size + 1]
            if tail.isalnum() or tail == "_":
                continue
            longer = self._exact.get((ahead[:size], ""))
            if longer and (match is None or len(longer[0]) > len(match[0])):
                match = longer
        return match

    def parts(self, words: str) -> Iterator[Given]:
        """Try partial names only when they carry no first or last condition."""
        lowered = words.lower()
        for name, day in self._plain:
            if name in lowered or not (name.isascii() and words.isascii()):
                yield name, day
