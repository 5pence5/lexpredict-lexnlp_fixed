"""Finds page numbers left behind in plain text."""

from __future__ import annotations

import re
from functools import lru_cache
from itertools import pairwise

_MARKED = re.compile(
    r"(?im)^[ \t]*(?:-+[ \t]*\d{1,4}[ \t]*-+|page[ \t]+\d{1,4}(?:[ \t]+of[ \t]+\d{1,4})?)[ \t]*$"
)
_BARE = re.compile(r"(?m)^[ \t]*(\d{1,4})[ \t]*$")
_PAGE_LENGTH = 600
"""Fewer characters than this between two numbers means they are not on pages of their own."""


@lru_cache(maxsize=8)
def page_numbers(text: str) -> frozenset[tuple[int, int]]:
    """Return the spans of lines that hold only a page number.

    A bare number counts only as part of a sequence 1, 2, 3 at page distance.
    Otherwise it may be an amount in a table, and dropping it would hide a change.
    """
    found = {m.span() for m in _MARKED.finditer(text)}
    bare = list(_BARE.finditer(text))
    for one, two in pairwise(bare):
        if int(two[1]) == int(one[1]) + 1 and two.start() - one.end() >= _PAGE_LENGTH:
            found |= {one.span(), two.span()}
    return frozenset(found)
