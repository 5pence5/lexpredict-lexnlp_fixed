"""Finds page numbers and running heads left behind in plain text."""

from __future__ import annotations

import re
from functools import lru_cache
from itertools import pairwise

_MARKED = re.compile(
    r"(?im)^[ \t\xa0]*(?:-+[ \t\xa0]*\d{1,4}[ \t\xa0]*-+"
    r"|page[ \t\xa0]+\d{1,4}(?:[ \t\xa0]+of[ \t\xa0]+\d{1,4})?)[ \t\xa0]*$"
)
_BARE = re.compile(r"(?m)^[ \t\xa0]*(\d{1,4})[ \t\xa0]*$")
# Only the first dot or tab of a row can start a match, or a long row would take minutes.
_LEADER = re.compile(
    r"(?m)(?:(?<!\.)(?<!\.[ \t\xa0])(?:\.[ \t\xa0]?){4,}+|(?<!\t)\t++)"
    r"[ \t\xa0]{0,200}(\d{1,3})[ \t\xa0]*$"
)
_HEAD = re.compile(
    r"(?im)^[ \t\xa0]*(\S[^\n]{3,110}?)[ \t\xa0]*+(?:\bpage[ \t\xa0]*)?"
    r"(?:\b(\d{1,4})(?:[ \t\xa0]+of[ \t\xa0]+\d{1,4})?)?[ \t\xa0]*$"
)
_SAYS = re.compile(
    r"(?i)\b(?:shall|will|must|may|not|agrees?|is|are)\b|[$%\u00a3\u20ac|;,]"
    r"|^\W*(?:\d|\(?\w{1,3}[.)])"
)
_PAGE_OF = re.compile(r"\b[Pp](?:age|AGE)\s+\d{1,4}\s+of\s+(\d{1,4})\b")
_PAGES = 4
_CONTENTS = 5
_CONTENTS_GAP = 200
_PAGE_LENGTH = 600
"""Fewer characters than this between two numbers means they are not on pages of their own."""


@lru_cache(maxsize=8)
def page_numbers(text: str) -> frozenset[tuple[int, int]]:
    """Return the spans of page numbers and of titles printed at the top or foot of each page.

    A bare number counts only as part of a sequence 1, 2, 3 at page distance.
    Otherwise it may be an amount in a table, and dropping it would hide a change.
    """
    found = {m.span() for m in _MARKED.finditer(text)}
    bare = list(_BARE.finditer(text))
    for one, two in pairwise(bare):
        if int(two[1]) == int(one[1]) + 1 and two.start() - one.end() >= _PAGE_LENGTH:
            found |= {one.span(), two.span()}
    counted = list(_PAGE_OF.finditer(text))
    if len(counted) >= _PAGES and len({m[1] for m in counted}) == 1:
        # Such a mark is no part of a sentence, even where the line around it was lost.
        found |= {m.span() for m in counted}
    return frozenset(found | _contents(text) | _running_heads(text))


def _contents(text: str) -> set[tuple[int, int]]:
    """Return the page numbers in a table of contents: lines whose last number never goes down."""
    found: set[tuple[int, int]] = set()
    run: list[re.Match[str]] = []

    def close() -> None:
        if len(run) >= _CONTENTS and int(run[0][1]) < int(run[-1][1]):
            found.update(m.span() for m in run)
        run.clear()

    for m in _LEADER.finditer(text):
        if run and (
            m.start() - run[-1].end() > _CONTENTS_GAP or not 0 <= int(m[1]) - int(run[-1][1]) <= 15
        ):
            close()
        run.append(m)
    close()
    return found


def _running_heads(text: str) -> set[tuple[int, int]]:
    """Return lines that come back at page distance at least four times."""
    places: dict[str, list[re.Match[str]]] = {}
    for m in _HEAD.finditer(text):
        if not _SAYS.search(m[1]):
            places.setdefault(" ".join(m[1].split()).lower(), []).append(m)
    found: set[tuple[int, int]] = set()
    for lines in places.values():
        if len(lines) < _PAGES:
            continue
        # A number at the end that does not count the pages is a figure of the contract.
        pages = {int(b[2]) - int(a[2]) if a[2] and b[2] else 0 if a[2] == b[2] else -1
                 for a, b in pairwise(lines)}  # fmt: skip
        if pages <= {0, 1} and all(b.start() - a.end() >= _PAGE_LENGTH for a, b in pairwise(lines)):
            # The first one may be the title of the document.
            found.update(m.span() for m in lines[1:])
    return found
