# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # lists use dashes and dots as marks
"""Joining an item of a list to the words that open the list.

"The Port shall have the right:" and "(b) to inspect the books" say something only together.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Final

from lexnext import Span

from .term import Lasting, lengths_in


@dataclass(frozen=True, slots=True)
class Item:
    """An item with the words before the list, and where its own words stand."""

    text: str
    """The opening words, a space and the item."""
    sentence: Span
    """The sentence that holds the item."""
    start: int
    """Where the item starts in the contract."""
    opening: int
    """How many characters come before the item in ``text``."""

    def place(self, start: int, end: int) -> tuple[int, int]:
        """Return a place in the contract for a place in ``text``."""
        move = self.start - self.opening
        return max(start, self.opening) + move, max(end, self.opening + 1) + move

    def lengths(self, lengths: Sequence[Lasting]) -> list[Lasting]:
        """Return the lengths of time in the item, with their places in ``text``."""
        move = self.start - self.opening
        stop = self.start + len(self.text) - self.opening
        return [
            replace(x, start=x.start - move, end=x.end - move)
            for x in lengths_in(lengths, self.start, stop)
        ]


_LONGEST_OPENING: Final = 320
_LONGEST_ITEM: Final = 1200
_MOST: Final = 40
_REACH: Final = 6000
_MARK: Final = (
    r"(?:\(?(?:\d{1,2}(?:\.\d{1,2}){0,3}|[a-z]|[ivxl]{1,5}|[A-Z])[.)]"
    r"|\d{1,2}(?:\.\d{1,2}){1,3}|[•·▪●–—*-])"
)
_FIRST_MARK: Final = re.compile(rf":\s*(?={_MARK}\s)")
_NEXT: Final = re.compile(rf"[;,]\s*(?:(?:and|or|and/or)\s*)?\n?\s*(?={_MARK}\s)")
_OPEN_END: Final = re.compile(r"(?:[;,:]|\b(?:and|or))\s*$")


def items(text: str, sentences: Sequence[Span]) -> Iterator[Item]:
    """Yield every item of every list whose opening words end with a colon."""
    opening: Span | None = None
    count = 0
    goes_on = False
    style = ""
    for s in sentences:
        words = text[s.start : s.end].rstrip()
        if words.endswith(":"):
            # "The Tenant shall: ... (b) the following repairs:" keeps the outer words out
            cut = max(s.start, s.end - _LONGEST_OPENING)
            opening, count, goes_on = Span(cut, s.end), 0, True
            continue
        if first := _FIRST_MARK.search(text, s.start, s.end):
            yield from _inside(text, s, first.end())
        if opening is None:
            continue
        kind = _style(text, s)
        if count == 0:
            style = kind
        if (
            (not goes_on and (not kind or kind != style))
            or count == _MOST
            or s.start - opening.end > _REACH
        ):
            opening = None
            continue
        count += 1
        goes_on = _OPEN_END.search(words) is not None
        yield _item(text, opening, s, s.start, s.end)


def _style(text: str, s: Span) -> str:
    """Return the shape of the mark before a sentence: "(b)" and "(c)" have the same."""
    mark = re.search(rf"(?:^|\s)({_MARK})\s*$", text[max(0, s.start - 12) : s.start])
    mark = mark or re.match(rf"\s*({_MARK})\s", text[s.start : s.start + 14])
    if mark is None:
        return ""
    return re.sub(r"[ivxl]+|[a-z]", "a", re.sub(r"[A-Z]+", "A", re.sub(r"\d+", "1", mark[1])))


def _inside(text: str, s: Span, at: int) -> Iterator[Item]:
    """Split a sentence that holds a whole list."""
    opening = Span(max(s.start, at - _LONGEST_OPENING), at)
    places = [at, *(m.end() for m in _NEXT.finditer(text, at, s.end))][:_MOST]
    for i, start in enumerate(places):
        stop = places[i + 1] if i + 1 < len(places) else s.end
        yield _item(text, opening, s, start, stop)


def _item(text: str, opening: Span, s: Span, start: int, end: int) -> Item:
    before = " ".join(text[opening.start : opening.end].split()).rstrip(":") + " "
    mark = re.match(rf"\s*{_MARK}\s+", text[start:end])
    start += mark.end() if mark else 0
    words = text[start : min(end, start + _LONGEST_ITEM)].rstrip("; \n\t")
    return Item(before + words, s, start, len(before))
