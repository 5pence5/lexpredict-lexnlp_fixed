# SPDX-License-Identifier: MIT
"""Reading the end of a contract from a sentence that a model says holds it.

The rules in ``term`` must both find the sentence and read it, so they are
strict. Here the sentence is known, so the words may stand in any order.
"""

from __future__ import annotations

import re
from typing import Final

from .term import EndFind, Lasting, Times, read_after, read_end
from .values import EndValue

_NO_END_DATE: Final = re.compile(
    r"\b(?:dated|made|entered\s+into|executed|effective|beginning|begins?|commenc\w+|starts?|starting|"
    r"from|since|(?:takes?|in(?:to)?)\s+effect|as\s+of|filed|amended|originally|prior\s+to|before|"
    r"scheduled\s+to\s+(?:expire|end)(?:\s+on)?|by)"
    r"\s+(?:on\s+|as\s+of\s+|and\s+including\s+)?(?:the\s+)?(?:close\s+of\s+business\s+on\s+)?$",
    re.IGNORECASE,
)
_TO_DATE: Final = re.compile(
    r"\b(?:until|till|through|thru|to|on|ending|ends?|expir\w+|terminat\w+|later\s+than|matur\w+|"
    r"and|or|earlier\s+of|"
    r"date\s*:?|is|be|means?)\b[^.;]{0,30}$|[-\u2013:]\s*$|\)\s*$",
    re.IGNORECASE,
)
_OPEN: Final = re.compile(
    r"\b(?:at[\s-]+will|indefinite\w*|perpetual\w*|perpetuity|continuous|evergreen|without\s+limit\w*|no\s+fixed\s+term|"
    r"month[\s-]+to[\s-]+month|at\s+any\s+time|"
    r"(?:until|unless(?:\s+and\s+until)?)\s+"
    r"(?:(?:it|this\s+\w+|the\s+\w+|sooner|earlier|otherwise)\s+(?:is\s+)?)?"
    r"(?:terminated|cancel\w+|revoked)|"
    r"until\s+(?:either|any|one)\s+(?:party|of)|"
    r"(?:effective\s+date|date)\s+of\s+(?:cancell?ation|termination))\b",
    re.IGNORECASE,
)
_GOES_ON: Final = re.compile(r"(?:\b(?:or|and|of)|:|;|,)\s*$", re.IGNORECASE)
_STOP: Final = re.compile(r"\.(?=\s)|\n\s*\n(?!\s*\()")
_MONTH: Final = 27


def _dates(text: str, start: int, end: int, times: Times) -> EndFind | None:
    best: tuple[int, int, EndFind] | None = None
    for d in times.dates:
        if not (start <= d.start and d.end <= end) or d.value.year is None:
            continue
        before = text[max(start, d.start - 70) : d.start]
        if _NO_END_DATE.search(before):
            continue
        weight = 1 if _TO_DATE.search(before) else 0
        find = EndFind(EndValue("date", d.value), 0, part=(d.start, d.end))
        if best is None or (weight, d.start) > best[:2]:
            best = (weight, d.start, find)
    return best[2] if best else None


def _long(item: Lasting) -> bool:
    value = item.value
    return value is not None and (
        value.unit in ("month", "quarter", "year")
        or (value.unit == "week" and value.count >= 4)
        or (value.unit == "day" and value.count >= _MONTH)
    )


def read_pointed_end(text: str, start: int, end: int, times: Times) -> EndFind | None:
    """Return the end that a sentence states, when it is known to state one."""
    end = min(end, start + 1500)
    if _GOES_ON.search(text, max(start, end - 12), end):
        end = min(len(text), end + 400)  # a list whose next item is a sentence of its own
        if stop := _STOP.search(text, max(start, end - 380), end):
            end = stop.end()
    if (found := read_end(text, start, end, times)) and found.value.outcome != "event":
        return found
    words = text[start:end]
    said = read_after(text, words, start, (0, 0), 0, times)
    if said is not None and said.value.outcome not in ("event", "blank"):
        return said
    if dated := _dates(text, start, end, times):
        return dated
    if found is not None:
        return found
    if _OPEN.search(words):
        return EndFind(EndValue("open"), 0)
    for item in times.lengths:
        if start <= item.start and item.end <= end and _long(item) and item.value is not None:
            if re.search(r"\bnotice\b", text[max(start, item.start - 60) : item.end + 60]):
                continue
            origin = times.starts or times.made
            return EndFind(
                EndValue("length", length=item.value, start=origin), 0, part=(item.start, item.end)
            )
    return said or EndFind(EndValue("event"), 0)
