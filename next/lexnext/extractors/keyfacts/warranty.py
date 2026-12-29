# SPDX-License-Identifier: MIT
"""Reading how long goods, software or work are under warranty."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from lexnext import DurationValue

from .scope import MONEY_GUARANTEE
from .term import Lasting, lengths_in

_LONGEST: Final = 2500
_MENTION: Final = re.compile(r"\bwarrant|\bguarant", re.IGNORECASE)
_IN: Final = r"(?:[^.;]|\.(?=\w))"
_BEFORE: Final = re.compile(
    # "warrants that for a period of one year", "Warranty Period means the period ending 90 days"
    rf"\b(?:warrant(?:s|ed)|guarantees?|warrant(?:y|ies)\b(?!\s+of\s+(?:title|authority)))\b{_IN}{{0,900}}$",
    re.IGNORECASE,
)
_AFTER: Final = re.compile(
    rf"^{_IN}{{0,60}}?\b(?:warranty|guarantee)\b|^{_IN}{{0,160}}?\b(?:warrants\s+that|is\s+warranted)\b",
    re.IGNORECASE,
)
_LASTS: Final = re.compile(
    r"\b(?:for|within|during|of|ending|be|is|expires?|least|to|than|continue|a|an|the|limited)\s*(?:\w+\s+){0,3}?\(?$|\bperiod\b[^.;]{0,60}$",
    re.IGNORECASE,
)
_ABOUT: Final = re.compile(
    r"\b(?:defects?|free\s+(?:from|of)|perform(?:s|ance)?|conform\w*|substantial\w*|materials?|workmanship|warranty\s+period|warranty|guarantee|operate|repair|replace)\b",
    re.IGNORECASE,
)
_NOT_THIS: Final = re.compile(
    r"\brepresentations?,?\s+(?:and|or)\s+warrant(?:y|ies)\b|\b(?:terminate|termination\s+of)\s+this\s+agreement\b|\bdefaults?\b|\bwarranty\s+or\s+covenant\b|\bguarantee\s+(?:payment|that|the\s+greater)\b|\brepresents?\s+and\s+warrants?\b(?![^.;]{0,400}\b(?:defect|workmanship))|\bsurviv\w+|\bwarrants?\s+(?:to\s+purchase|exercis\w+|shares)\b|\bindemnif\w+|\bpayments?\s+(?:shall|will|is|are)\b|\bshelf[\s-]life\b",
    re.IGNORECASE,
)
# A guarantee of money, work or time. A bare "guarantee" has to speak of goods or defects.
_OF_MONEY: Final = re.compile(
    rf"\b{MONEY_GUARANTEE}\b|\bguarantee\s+(?:deposit|fund|amount|sum)s?\b", re.IGNORECASE
)
_WARRANTS: Final = re.compile(r"\bwarrant", re.IGNORECASE)
_OF_GOODS: Final = re.compile(
    r"\b(?:defect\w*|free\s+(?:from|of)|conform\w*|workmanship|repair\w*|replace\w*|goods|products?|"
    r"equipment|materials?|quality|manufactur\w+|software)\b",
    re.IGNORECASE,
)
_SHORT: Final = frozenset(["hour", "minute", "second"])


def find_warranty(text: str, start: int, end: int, lengths: Sequence[Lasting]) -> Lasting | None:
    """Return the length of the warranty that a sentence gives."""
    end = min(end, start + _LONGEST)
    if _MENTION.search(text, start, end) is None:
        return None
    if _NOT_THIS.search(text, start, end) or _ABOUT.search(text, start, end) is None:
        return None
    if _WARRANTS.search(text, start, end) is None and (
        _OF_MONEY.search(text, start, end) or _OF_GOODS.search(text, start, end) is None
    ):
        return None
    for item in lengths_in(lengths, start, end):
        if item.start < start or item.end > end or not isinstance(item.value, DurationValue):
            continue
        if item.value.unit in _SHORT or not _LASTS.search(
            text, max(start, item.start - 80), item.start
        ):
            continue
        if _BEFORE.search(text[start : item.start]) or _AFTER.search(text[item.end : end]):
            return item
    return None
