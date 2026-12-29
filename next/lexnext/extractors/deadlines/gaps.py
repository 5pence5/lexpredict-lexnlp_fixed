"""Shortening long blank gaps, so that every pattern reads them quickly.

Text taken from PDF files can hold thousands of spaces or line breaks in a row. Many
patterns here allow white space in several places, and each of them would try every
way to share out such a gap. No rule needs more than a few characters of it, and "thirty",
a wide gap, "(30) days" is still one amount.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Final

_LONGEST: Final = 3
# A line that the printer or the web page put between two lines of the contract. It is no part
# of either: "30 days after the", "Printed from www.example.org on 4 Feb 2031 Page 12", "end of".
_FURNITURE: Final = (
    r"(?i:(?:printed|downloaded|retrieved)\s(?:from|on|by|at)\b[^\n]{0,160}|"
    r"(?:this\s)?page\slast\s(?:updated|modified|changed|reviewed)\b[^\n]{0,60}|"
    r"page\s\d{1,4}(?:\s(?:of|/)\s\d{1,4})?)(?=[^\S\n]*(?:\n|\Z))\s*+"
)
_LONG_GAP: Final = re.compile(
    rf"(?<!\s)(?:(?P<furniture>(?:\A|[^\S\n]*+\n\s*+)(?:{_FURNITURE}){{1,3}})"
    rf"|\s{{{_LONGEST + 1},}}+)"
)
_UNFINISHED: Final = re.compile(
    r"\b(?:the|an?|of|to|and|or|by|in|on|for|from|with|after|before|within|than|such|any|each|its)\Z",
    re.IGNORECASE,
)
_MOST_LINES: Final = 3
"""Rules tell a wrapped line, a blank line and a page gap apart, and nothing longer."""


@dataclass(frozen=True, slots=True)
class ShortText:
    """A text with its long gaps cut, and the way back to the first text."""

    text: str
    starts: tuple[int, ...] = ()
    """Where each cut is, in the short text: the first character after the gap."""
    removed: tuple[int, ...] = ()
    """How many characters are gone up to and including each cut."""

    def start(self, position: int) -> int:
        """Return where a span that starts at ``position`` starts in the first text."""
        index = bisect_right(self.starts, position)
        return position + (self.removed[index - 1] if index else 0)

    def end(self, position: int) -> int:
        """Return where a span that ends before ``position`` ends in the first text."""
        return self.start(position - 1) + 1 if position else 0


def _runs_on(text: str, before: int, after: int) -> bool:
    """Return whether one sentence goes on from one page to the next."""
    last = text[max(0, before - 12) : before]
    return (last[-1:].isalnum() or last[-1:] == ",") and (
        text[after : after + 1].islower() or _UNFINISHED.search(last) is not None
    )


def shorten(text: str) -> ShortText:
    """Cut every long gap to a few characters, and take out what a printer or web page added.

    Line breaks stay line breaks.
    """
    pieces: list[str] = []
    starts: list[int] = []
    removed: list[int] = []
    last = length = gone = 0
    for gap in _LONG_GAP.finditer(text):
        lines = min(gap[0].count("\n"), _MOST_LINES)
        if gap["furniture"]:
            lines = 1 if _runs_on(text, gap.start(), gap.end()) else _MOST_LINES
        kept = "\n" * lines + " " * (0 if lines else _LONGEST)
        pieces += [text[last : gap.start()], kept]
        length += gap.start() - last + len(kept)
        gone += gap.end() - gap.start() - len(kept)
        starts.append(length)
        removed.append(gone)
        last = gap.end()
    if not pieces:
        return ShortText(text)
    return ShortText("".join([*pieces, text[last:]]), tuple(starts), tuple(removed))
