# SPDX-License-Identifier: MIT
"""Say when a duty is due if no single date or length of time does.

Some duties repeat ("shall account monthly"). Some give only a manner of speed ("in a
timely manner"). Others point at a list of days ("on the following dates:").
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from typing import Final

from .facts import Norm, Range

_OFTEN: Final = (
    r"(?:(?:bi|semi)-?(?:annual|month|week)ly|half-yearly|annually|yearly|quarterly|monthly"
    r"|fortnightly|weekly|daily)"
)
_SPEED: Final = r"(?:early|promptly|quickly|expeditiously|soon|speedily)"
_WHEN: Final = re.compile(
    rf"(?:\bon\s+an?\s+(?:\w+\s+)?(?:annual|yearly|quarterly|monthly|weekly|daily|regular)\s+basis\b"
    rf"|(?:\bat\s+least\s+)?\b{_OFTEN}\b"
    r"|\b(?:each|every)\s+(?:calendar\s+|financial\s+)?(?:year|quarter|month|week|day)\b"
    rf"|\bas\s+{_SPEED}\s+as\s+(?:(?:is\s+)?(?:reasonably\s+)?(?:possible|practicable|feasible)|may\s+be)\b"
    r"|\bat\s+the\s+earliest\s+(?:possible|practicable)\s+(?:moment|time|date|opportunity)\b"
    r"|\bin\s+a\s+timely\s+(?:manner|fashion|way)\b"
    r"|\bwith\s+all\s+(?:convenient|due|possible|reasonable)\s+(?:speed|haste|dispatch|despatch)\b"
    r"|\bforthwith\b|\bthereupon\b)",
    re.I,
)
_GOES_ON: Final = re.compile(
    r"\s*(?:$|[,;:.)(\u2014]|(?:and|or|but|by|to|for|from|in|on|at|of|with|under|via|until|unless"
    r"|if|as|the|an?|all|any|its|his|her|their|our|your|each|such|during|between|through|within"
    r"|thereafter|in\s+advance|after|before|against|into|upon|be|shall|will|must)\b)",
    re.I,
)
"""What follows an adverb. In "the monthly fee" and "daily rate", a noun does."""
_OF_THE_SPAN: Final = re.compile(r"\b(?:of|in|for|per|during|on|days?|hours?|times?)\s+$", re.I)
"""What comes before "each month" when it counts something: "the 5th day of each month"."""
_COMPOUND: Final = re.compile(r"\bcompound(?:ed|ing|s)?\s+$", re.I)
"""Interest "compounded monthly" is not paid monthly."""


def regular_times(text: str, places: Iterable[Range]) -> Iterator[Range]:
    """Yield the words such as "monthly" or "in a timely manner" in the duties at ``places``."""
    done = 0
    for start, end in sorted(places):
        for match in _WHEN.finditer(text, max(start, done), max(end, done)):
            if not _GOES_ON.match(text, match.end()):
                continue
            if match[0][:1].lower() == "e" and _OF_THE_SPAN.search(
                text, max(0, match.start() - 10), match.start()
            ):
                continue
            if _COMPOUND.search(text, max(0, match.start() - 15), match.start()):
                continue
            yield match.span()
        done = max(done, end)


_ANNOUNCES: Final = re.compile(
    r"\b(?:following\s+(?:dates|days|instal{1,2}ments?|schedule)|as\s+follows"
    r"|instal{1,2}ments?\s+of|dates?\s+(?:set\s+out\s+)?below)\b",
    re.I,
)
_NEXT_SENTENCE: Final = re.compile(r"\.\s+(?=[\"\u201c(]?[A-Z])|\n\s*\n")
_LEAST_DAYS: Final = 3
_FURTHEST: Final = 6000
_HEADER: Final = 90


def listed_days(text: str, duty: Norm, days: list[Range]) -> list[Range]:
    """Return the days in the list or table that a duty announces, or none if there is none.

    ``days`` are the dates of the document in reading order. A list has three days or more.
    It stops at the first line that has no date, apart from a short heading.
    """
    act = duty.action or duty.range
    ends = _NEXT_SENTENCE.search(text, max(duty.end - 1, act[1] - 1))
    stop = ends.start() if ends else len(text)
    found_words = list(_ANNOUNCES.finditer(text, act[0], min(stop, act[0] + 1000)))
    announced = found_words[-1] if found_words else None
    if not announced or stop - act[0] > _FURTHEST:
        return []
    same = [d for d in days if announced.end() <= d[0] and d[1] <= stop]
    if len(same) >= _LEAST_DAYS:
        return same
    found: list[Range] = []
    at, headers = stop + 1, 0
    limit = min(len(text), stop + _FURTHEST)
    while at < limit:
        line_end = text.find("\n", at)
        line_end = len(text) if line_end < 0 else line_end
        here = [d for d in days if at <= d[0] and d[1] <= line_end]
        if here and line_end - at < _HEADER * 2:
            found += here
        elif text[at:line_end].strip():
            headers += 1
            if found or headers > 2 or line_end - at > _HEADER:
                break
        at = line_end + 1
    return found if len(found) >= _LEAST_DAYS else []
