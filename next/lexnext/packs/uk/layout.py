"""Closes up the spaces that page layouts put inside sentences.

Contracts turned from PDF into text often have a deep indent in the middle of "Courts of England
and Wales". The finders work on a copy without those spaces, and their positions are then moved
back to the original.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import replace
from functools import lru_cache

from lexnext import Candidate
from lexnext.scanning import Scanner

_WIDE = re.compile(r"(?P<indent>\n)[ \t\u00a0]{2,}(?=\S)|(?P<gap>[ \u00a0]{2})[ \u00a0]+")

_BLANKS = ("   ", "\n ", "\n\t", "\u00a0")
"""One of these stands in every match."""


class Closed:
    """A text without layout spaces, and the way back to the original positions."""

    def __init__(self, original: str) -> None:
        parts: list[str] = []
        self._new = [0]
        self._old = [0]
        done = size = 0
        wide = any(blanks in original for blanks in _BLANKS)
        for match in _WIDE.finditer(original) if wide else ():
            kept = match.end("indent") if match["indent"] else match.end("gap")
            parts.append(original[done:kept])
            size += kept - done
            done = match.end()
            self._new.append(size)
            self._old.append(done)
        parts.append(original[done:])
        self.text = "".join(parts) if done else original

    def start(self, place: int) -> int:
        """Return the original position of the character at ``place``."""
        index = bisect_right(self._new, place) - 1
        return self._old[index] + place - self._new[index]

    def end(self, place: int) -> int:
        """Return the original position right after the character before ``place``."""
        return self.start(place - 1) + 1

    def inside(self, place: int) -> int:
        """Return where an original position is in the closed text."""
        index = bisect_right(self._old, place) - 1
        after = self._new[index] + place - self._old[index]
        return min(after, self._new[index + 1]) if index + 1 < len(self._new) else after

    def restore(self, candidates: Iterable[Candidate]) -> Iterator[Candidate]:
        """Move each candidate back to its original position."""
        if len(self._new) == 1:
            yield from candidates
            return
        for item in candidates:
            yield replace(item, start=self.start(item.start), end=self.end(item.end))


@lru_cache(maxsize=2)
def closed_up(text: str) -> Closed:
    """Return the text without layout spaces. Several finders ask for the same one."""
    return Closed(text)


_DATE = Scanner(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r",?\s{1,3}(?P<year>(?:19|20)[0-9]{2})\b"
)


def latest_date(text: str) -> int | None:
    """Return the year of the latest date written with its month, or ``None``."""
    return max((int(m["year"]) for m in _DATE.finditer(text)), default=None)
