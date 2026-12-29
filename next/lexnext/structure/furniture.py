# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use long dashes
"""Finds page furniture: footers, running heads and website menus around the text itself.

These lines are printed on a page, and are no words of the contract. Each test asks for
wording that a term would not use, or for a line that comes back with a higher number.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import pairwise
from typing import Final

_BLANK: Final = " \t\xa0"
_LONGEST: Final = 160
# What a line of the contract says, and a footer does not
_SAYS: Final = re.compile(
    r"\b(?:shall|will|must|(?-i:may|MAY\b(?! \d))|agrees?|"
    r"means?|is|are|was|has|have|not|named|pursuant|provided)\b",
    re.IGNORECASE,
)
_PAGE: Final = re.compile(
    r"^[-–—|\[(\s]*page\s*:?\s*\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?[-–—|\])\s.]*$"
    r"|(?:\s{2,}|[|\t]\s*|\d\s)page\s*:?\s*\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?[\s.|]*$"
    r"|\bpage\s+\d{1,4}\s*(?:of|/)\s*\d{1,4}\s*$"
    r"|^page\s+\d{1,4}\s*(?:of|/)\s*\d{1,4}\b",
    re.IGNORECASE,
)
_SITE: Final = re.compile(
    r"^(?:printed|downloaded|retrieved|generated)\s+(?:from|on|by|at)\b[^\n]*(?:\bwww\.|https?:|\d{4}|\.(?:com|org|gov|net)\b)"
    r"|^(?:this\s+)?page\s+(?:was\s+)?last\s+(?:updated|modified|reviewed)\b|^last\s+(?:updated|modified|reviewed)(?:\s+on)?\s*:?\s*\d"
    r"|^skip\s+to\s+(?:the\s+)?(?:main\s+)?(?:content|navigation)\b|^back\s+to\s+(?:the\s+)?top\b"
    r"|^(?:print|share|email|bookmark)\s+this\s+page\b"
    r"|^(?:copyright\b|©|\(c\)\s+(?:copyright\s+)?\d{4})[^\n]*\ball\s+rights\s+reserved\W*$"
    r"|^(?:https?://|www\.)\S+\s+\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?$",
    re.IGNORECASE,
)
_MENU: Final = re.compile(
    r"\b(?:home|about(?:\s+us)?|contact(?:\s+us)?|site\s*map|search|menu|cookies?|privacy(?:\s+(?:policy|notice))?|"
    r"accessibility|log\s?in|sign\s+in|register|help|faqs?|news|careers|terms(?:\s+(?:and|&)\s+conditions|\s+of\s+use)?)\b",
    re.IGNORECASE,
)
_WORDS: Final = re.compile(r"[^\W\d_]+")
_DIGITS: Final = re.compile(r"\d+")
_FEWEST: Final = 3
_APART: Final = 800
_MONTH: Final = re.compile(
    r"\b(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*\b", re.IGNORECASE
)
_REFERS: Final = re.compile(r"\b(?:on|see|at|to|from|and|of|in|the|by)\s*$", re.IGNORECASE)


def _lines(text: str) -> Iterator[tuple[str, int]]:
    """Yield each line that is short enough, without the blanks around it, and its place."""
    start = 0
    for whole in text.split("\n"):
        opened = whole.lstrip(_BLANK)
        line = opened.removesuffix("\r").rstrip(_BLANK)
        if 0 < len(line) <= _LONGEST and "\r" not in line and not line[0].isspace():
            yield line, start + len(whole) - len(opened)
        start += len(whole) + 1


def footers(text: str) -> tuple[tuple[int, int], ...]:
    """Return the lines that belong to the page and not to the contract, in order."""
    found: list[tuple[int, int]] = []
    repeats: dict[str, list[tuple[int, int, int]]] = {}
    for line, start in _lines(text):
        at = (start, start + len(line))
        if _SAYS.search(line):
            continue
        if _SITE.search(line) or _is_menu(line):
            found.append(at)
        elif _PAGE.search(line):
            if not _REFERS.search(text, max(0, at[0] - 12), at[0]):
                found.append(at)
        elif len(line) <= 100 and (
            ends := re.search(r"(?:^|\s)[-–—]?\s?(\d{1,4})\s?[-–—]?$|^(\d{1,4})\s", line)
        ):
            words = _DIGITS.sub("#", " ".join(line.split()).lower())
            if len(_WORDS.findall(words)) >= 2 and _MONTH.search(words) is None:
                repeats.setdefault(words, []).append((*at, int(ends[1] or ends[2])))
    for lines in repeats.values():
        if len(lines) >= _FEWEST and all(
            a[2] < b[2] <= a[2] + 9 and b[0] - a[0] >= _APART for a, b in pairwise(lines)
        ):
            found += [(start, end) for start, end, _ in lines]
    return tuple(sorted(found))


def _is_menu(line: str) -> bool:
    """Tell whether a line is little but the names of the usual pages of a website."""
    named = _MENU.findall(line)
    return len(named) >= _FEWEST and len(_WORDS.findall(line)) <= 2 * sum(
        len(_WORDS.findall(name)) for name in named
    )


def without_furniture(text: str) -> str:
    """Return the text with its page furniture as spaces, and every position unchanged.

    The line break before a footer goes too, so that a sentence that goes on over the page
    reads as one, with a single break in it.
    """
    lines = footers(text)
    if not lines:
        return text
    out, position = [], 0
    for start, end in lines:
        cut = start
        while cut > position and text[cut - 1].isspace():
            cut -= 1
        out += [text[position:cut], " " * (end - cut)]
        position = end
    out.append(text[position:])
    return "".join(out)
