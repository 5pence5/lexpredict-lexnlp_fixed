"""Finds tables of contents by their page numbers."""

from __future__ import annotations

import re
from itertools import islice
from typing import Final

_NEXT_LINE: Final = r"[ \t\r\xa0]*(?:\n[ \t\r\xa0]*){1,3}"  # one cell of a table on each line
_ROW: Final = re.compile(
    r"^[ \t\xa0]*(?P<label>"
    r"(?:(?:ARTICLE|SECTION|CLAUSE|SCHEDULE|EXHIBIT|ANNEX|APPENDIX|PART)[ \t\xa0]+)?"
    r"(?:\d{1,3}(?:\.\d{1,3}){0,3}|[IVXL]{1,7}|[A-Z])\b[.):]?"
    rf"(?:{_NEXT_LINE}|[ \t\xa0]+))?"
    r"(?P<title>[^\W\d_][^\n]{1,150}?)"
    rf"(?:[ \t\xa0]*\.[ \t\xa0]*\.[. \t\xa0]*|{_NEXT_LINE}|[ \t\xa0]+)"
    r"(?P<page>\d{1,3})[ \t\r\xa0]*$",
    re.IGNORECASE | re.MULTILINE,
)
_ENDS_IN_NUMBER: Final = re.compile(r"\d[ \t\r\xa0]*$", re.MULTILINE)
_DUTY: Final = re.compile(r"\b(?:shall|will|must|agrees?)\b")
_FEWEST: Final = 4
_GAP: Final = 160


def contents(text: str) -> tuple[tuple[int, int], ...]:
    """Return the places that list titles with page numbers that never go down.

    At least four rows are needed, and half of them must have a number of their own.
    """
    if len(list(islice(_ENDS_IN_NUMBER.finditer(text), _FEWEST))) < _FEWEST:
        return ()  # a cheap look first, as most texts have no such list
    found: list[tuple[int, int]] = []
    run: list[re.Match[str]] = []

    def close() -> None:
        labelled = sum(bool(row["label"]) for row in run)
        duties = sum(bool(_DUTY.search(row["title"])) for row in run)  # clauses, not titles
        if len(run) >= _FEWEST and 2 * labelled >= len(run) and 4 * duties <= len(run):
            found.append((run[0].start(), run[-1].end()))
        run.clear()

    for row in _ROW.finditer(text):
        if run and (row.start() - run[-1].end() > _GAP or int(row["page"]) < int(run[-1]["page"])):
            close()
        run.append(row)
    close()
    return tuple(found)
