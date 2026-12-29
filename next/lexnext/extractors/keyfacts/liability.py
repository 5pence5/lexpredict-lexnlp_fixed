# SPDX-License-Identifier: MIT
"""Reading which types of loss a contract rules out, with no amount."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal

from .exclusive import each_by_name
from .values import LiabilityExclusion


@dataclass(frozen=True, slots=True)
class ExclusionFind:
    """The losses that one sentence rules out, and where it names them."""

    value: LiabilityExclusion
    start: int
    end: int


_LOSSES: Final = re.compile(
    r"\b(?:(?P<consequential>consequential)|(?P<indirect>indirect)|(?P<incidental>incidental)|"
    r"(?P<special>special)|(?P<punitive>punitive)|(?P<exemplary>exemplary)|"
    r"(?P<multiplied>multiplied|multiple|treble)|"
    r"(?P<lost_profits>los(?:t|s(?:es)?\s+of)\s+(?:(?:in)?direct\s+(?:or|and)\s+(?:in)?direct\s+|(?:\w+\s+){0,2}?)profits?|profits?\s+los(?:t|s))|"
    r"(?P<lost_revenue>los(?:t|s(?:es)?\s+of)\s+(?:\w+\s+){0,2}?(?:revenues?|income|sales))|"
    r"(?P<lost_business>los(?:t|s(?:es)?\s+of)\s+(?:\w+\s+){0,2}?business|business\s+interruption|interruption\s+of\s+business)|"
    r"(?P<lost_data>los(?:t|s(?:es)?\s+of)\s+(?:\w+\s+){0,3}?data)|"
    r"(?P<lost_goodwill>los(?:t|s(?:es)?\s+of)\s+(?:\w+\s+){0,2}?(?:goodwill|reputation))|"
    r"(?P<other_than_direct>(?:other\s+than|limited\s+to|only\s+(?:\w+\s+){0,8}?for)\s+(?:\w+\s+){0,2}?direct(?=\s+(?:damages?|loss(?:es)?|costs?)\b)))\b",
    re.IGNORECASE,
)
_NOUN: Final = re.compile(
    r"\b(?:damages?|loss(?:es)?|profits?|costs?|liabilit(?:y|ies))\b", re.IGNORECASE
)
# Words that take the right to damages away. What follows is ruled out.
_DENIES: Final = re.compile(
    r"\b(?:neither|nor|no(?:t|ne|body)?|never|(?:in|under)\s+no\s+(?:event|circumstances?|case)|without)\b"
    r"[^;]{0,330}?\b(?:liab(?:le|ility|ilities)|responsib(?:le|ility)|"
    r"(?:entitled|able|right|permitted|allowed|seek)\s+to\s+(?:\w+\s+){0,3}?(?:recover|claim|seek|receive)|accountable|recover|award|assert|claim)\b"
    r"|\bwaiv(?:e|es|ed|ing)\b|\b(?:disclaims?|excludes?)\b|\b(?:is|are|be)\s+(?:hereby\s+)?(?:expressly\s+)?(?:excluded|waived|disclaimed)\b"
    r"|\bliab(?:le|ility)\b(?=[^;]{0,200}?\b(?:excluded|limited\s+to))|\bonly\s+be\s+liable\b",
    re.IGNORECASE,
)
_AFTER: Final = re.compile(
    r"\b(?:is|are|be)\s+(?:hereby\s+)?(?:expressly\s+)?(?:excluded|waived|disclaimed)\b",
    re.IGNORECASE,
)
_BOTH: Final = re.compile(
    r"\b(?:neither|either|no|any|each|the|both|all)\s+(?:(?:of\s+)?the\s+)?part(?:y|ies)\b|\bother\s+party\b",
    re.IGNORECASE,
)
# "shall not be released from liability for loss of profit": the loss must be paid
_STAYS: Final = re.compile(
    r"\bnot\s+(?:be\s+)?(?:released|relieved|exempt(?:ed)?|excused|discharged|free(?:d)?)\s+(?:of|from)\b"
    r"|^\W*(?:\d[\d.]*\s+)?nothing\b[^.;]{0,80}?\b(?:excludes?|limits?|restricts?)\b"
    r"|\bwaives?\s+(?:\w+\s+){0,3}?(?:subrogation|rights?\s+of\s+recovery)\b",
    re.IGNORECASE,
)
_LONGEST: Final = 3000


def find_exclusion(text: str, start: int, end: int) -> ExclusionFind | None:
    """Return the types of loss that a sentence says nobody can claim."""
    end = min(end, start + _LONGEST)
    named = list(_LOSSES.finditer(text, start, end))
    if not named or _NOUN.search(text, start, end) is None or _STAYS.search(text[start:end]):
        return None
    denies = _DENIES.search(text, start, end)
    if denies is None:
        return None
    if _AFTER.search(text, start, end) is None:
        named = [m for m in named if m.start() >= denies.start()]
    if not named:
        return None
    losses = tuple(dict.fromkeys(m.lastgroup for m in named if m.lastgroup))
    if set(losses) <= {"special", "multiplied", "indirect", "incidental"} and not _damages_follow(
        text, named, end
    ):
        return None
    scope: Literal["both", "one"] = (
        "both" if _BOTH.search(text, start, end) or each_by_name(text, start, end) else "one"
    )
    return ExclusionFind(LiabilityExclusion(losses, scope), named[0].start(), named[-1].end())


def _damages_follow(text: str, named: list[re.Match[str]], end: int) -> bool:
    """Tell "special damages" from "special equipment"."""
    return any(_NOUN.search(text, m.end(), min(end, m.end() + 40)) for m in named)
