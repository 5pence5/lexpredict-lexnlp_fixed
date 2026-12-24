"""Where in the document an amount stands: under which title, headings and table caption.

"£5,000" in a table says little by itself. The heading "Schedule 2: Rebates" three rows up says
what it is for, so a model that was trained to look at these lines is given them.
"""

from __future__ import annotations

import re

__all__ = ["headings", "title"]

_SOURCE = re.compile(r"\bsource:.*", re.IGNORECASE)
_FIGURE = re.compile(r"[$£€]\s?\d|\d,\d{3}|\d\.\d\d")
_TITLE_CHARS, _TITLE_WORDS = 1500, 28
_LOOK_BACK = 12_000
_HEADINGS = 2
_LEAD_WORDS = 45


def title(text: str) -> str:
    """Return the words a document begins with."""
    return " ".join(_SOURCE.sub("", text[:_TITLE_CHARS]).split()[:_TITLE_WORDS])


def headings(text: str, at: int) -> tuple[list[str], str]:
    """Return the nearest lines above ``at`` that look like headings, and the last sentence.

    The headings are in the order of the document. A table row is neither.
    """
    found: list[str] = []
    lead = ""
    for row in reversed(text[max(0, at - _LOOK_BACK) : at].split("\n")[:-1]):
        words = row.split()
        if not words:
            continue
        line = row.strip()
        letters = sum(c.isalpha() for c in line) / len(line)
        if not lead and len(words) >= 8 and letters > 0.6 and line.count("|") < 2:
            lead = " ".join(words[-_LEAD_WORDS:])
        if len(found) < _HEADINGS and _is_heading(line, words, letters):
            found.append(line)
        if lead and len(found) >= _HEADINGS:
            break
    return found[::-1], lead


def _is_heading(line: str, words: list[str], letters: float) -> bool:
    return (
        len(words) <= 10
        and len(line) <= 80
        and letters > 0.55
        and letters * len(line) >= 4
        and line[-1] not in ".;,"
        and (line[0].isupper() or line[0].isdigit())
        and not _FIGURE.search(line)
    )
