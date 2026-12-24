# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""Reading who gets the inventions, works and other rights that somebody makes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal

from .chain import Step, find_chain
from .values import OwnershipValue


@dataclass(frozen=True, slots=True)
class OwnershipFind:
    """A rule on who gets new rights and where its words stand."""

    value: OwnershipValue
    start: int
    end: int


_LONGEST: Final = 2500
_IN: Final = r"(?:[^.;]|\.(?=\w))"
_MADE: Final = (
    r"(?:inventions?|discover(?:y|ies)|improvements?|modifications?|enhancements?|derivative\s+works?|developments?|work\s+products?|deliverables?|works?\s+of\s+authorship|"
    r"works|copyrights?|patents?|patent\s+(?:rights|applications?)|intellectual\s+property|trademarks?|trade\s+dress|know-how|domain\s+names?|moral\s+rights|goodwill|materials|software|"
    r"results|data\s+package|regulatory\s+(?:approvals?|filings?)|product\s+filings?|technolog(?:y|ies)|ideas|designs?|trade\s+secrets?|foreground\s+\w+|(?-i:IP))"
)
_HIRE: Final = re.compile(
    r"\bworks?[\s-]+(?:made[\s-]+)?for[\s-]+hire\b|\bwork[\s-]made[\s-]for[\s-]hire\b",
    re.IGNORECASE,
)
_NOW: Final = re.compile(
    rf"\b(?:hereby|does\s+hereby|hereby\s+do(?:es)?)\b(?:\s+(?!waive|grant|acknowledg|agree\s+that|represent|warrant)[\w,]+){{0,5}}?\s+(?:assign|transfer|convey)s?\b{_IN}{{0,500}}?\b{_MADE}\b"
    rf"|\b(?:irrevocably|unconditionally)\s+(?:and\s+\w+\s+)?(?:transfers|assigns)\b{_IN}{{0,400}}?\b{_MADE}\b"
    rf"|\bassigns\s+(?:and\s+\w+\s+)?to\b{_IN}{{0,200}}?\bright,?\s+title{_IN}{{0,300}}?\b{_MADE}\b"
    rf"|\b{_MADE}\b{_IN}{{0,300}}?\b(?:is|are)\s+hereby\s+(?:\w+\s+)?(?:assigned|transferred|conveyed)\b",
    re.IGNORECASE,
)
# "Birch shall assign to Alder all inventions"
_MUST: Final = re.compile(
    r"\b(?:shall|will|agrees?\s+to|must|obligat\w+\s+to|undertakes?\s+to)\b", re.IGNORECASE
)
_PASSES: Final = re.compile(
    rf"\b(?:assign|convey|transfer(?={_IN}{{0,120}}?\b(?:title|ownership|assign|rights)\b))\b"
    r"(?!\s+(?:this|its\s+rights\s+(?:and|or)\s+(?:obligations|duties)))",
    re.IGNORECASE,
)
_THINGS: Final = re.compile(rf"\b{_MADE}\b", re.IGNORECASE)
_PROMISED: Final = (Step(_MUST), Step(_PASSES, 160), Step(_THINGS, 500))
_LATER: Final = re.compile(
    rf"\b{_MADE}\b{_IN}{{0,240}}?\b(?:shall|will)\s+be\s+(?:\w+\s+)?"
    r"(?:assigned|transferred|conveyed)\b"
    rf"|\b(?:execute|sign)\b{_IN}{{0,260}}?\b(?:assignments?|assign|vest|perfect|evidence)\b"
    rf"{_IN}{{0,300}}?\b{_MADE}\b",
    re.IGNORECASE,
)
# "all improvements shall be the sole property of Alder", "Alder shall own all inventions"
_WHOSE: Final = re.compile(
    rf"\b{_MADE}\b{_IN}{{0,400}}?\b(?:shall|will|is|are|to)\s+(?:\w+,?\s+){{0,5}}?"
    r"(?:owned\s+(?:\w+\s+)?by|(?:the\s+)?(?:\w+\s+(?:and\s+)?){0,3}?property\s+of|"
    r"vest(?:ed)?\s+(?:\w+\s+)?in|belong\s+(?:\w+\s+)?to)\b"
    r"|\b(?:shall|will)\s+(?:\w+\s+(?:and\s+)?){0,4}?"
    r"(?:(?<!its )(?<!their )own|be\s+the\s+(?:\w+\s+(?:and\s+)?){0,2}?owner\s+of)\b"
    rf"{_IN}{{0,240}}?\b{_MADE}\b",
    re.IGNORECASE,
)
_NEW: Final = re.compile(
    r"\b(?:creat\w+|develop(?:ed|s|ments?)?|conceiv\w+|made|mak(?:es|ing)|deriv\w+|discover\w+|inventions?|reduc\w+\s+to\s+practice|produced|prepared|improvements?|modifications?|enhancements?|"
    r"generat\w+|author\w*|result(?:s|ing)|arising|work\s+products?|deliverables?|invented)\b",
    re.IGNORECASE,
)
# Whose something already was, the contract itself, and the owner's own marks
_NOT_THIS: Final = re.compile(
    r"\b(?:retains?|reserves?|remains?)\b|\b(?:assign|transfer|delegate)\w*\s+(?:or\s+\w+\s+)?(?:this|the)\s+agreement\b|\bnot\s+(?:\w+\s+){0,3}?(?:assign|transfer|convey)\b|\bneither\b|"
    r"\bwithout\s+the\s+(?:prior\s+)?(?:written\s+)?consent\b|\bconfidential\s+information\s+(?:shall|will|is|are)\b|\btitle\s+to\s+(?:the\s+)?products?\s+(?:shall|will)\s+pass\b|\brepresents?\s+(?:and\s+warrants?\s+)?that\b|\bnothing\b|\bnot\s+(?:be\s+)?(?:deemed|construed|required|operate)\b|\bmeans\b|\brepresentation\s+or\s+warranty\b|\bchange\s+of\s+control\b|\bsecurity\s+(?:interest|agreements?)\b|\blien\b",
    re.IGNORECASE,
)
_DENIED: Final = re.compile(
    r"\bnothing\b|\bnot\s+be\s+(?:deemed|construed|considered)\s+(?:an?\s+|to\s+)?(?:works?|assign|transfer|convey)\b|\bno\s+(?:\w+\s+){0,3}?(?:is|are)\s+(?:hereby\s+)?(?:assigned|transferred)\b",
    re.IGNORECASE,
)
_BOTH: Final = re.compile(
    r"\b(?:either|each|both|neither)\s+(?:of\s+the\s+)?part(?:y|ies)\b(?!['’])|\bthe\s+parties\s+(?:shall|will|agree)\b|\bjointly\s+own",
    re.IGNORECASE,
)


def find_ownership(text: str, start: int, end: int) -> OwnershipFind | None:
    """Return the rule on who gets new rights that a sentence sets."""
    end = min(end, start + _LONGEST)
    if _THINGS.search(text, start, end) is None and _HIRE.search(text, start, end) is None:
        return None
    how: Literal["assigned", "promised", "for_hire", "owned"]
    denied = _DENIED.search(text, start, end) is not None
    if not denied and (found := _NOW.search(text, start, end)):
        how, at = "assigned", found.span()
    elif not denied and (found := _HIRE.search(text, start, end)):
        how, at = "for_hire", found.span()
    elif _NOT_THIS.search(text, start, end):
        return None
    elif passes := find_chain(text, start, end, _PROMISED):
        how, at = "promised", passes
    elif found := _LATER.search(text, start, end):
        how, at = "promised", found.span()
    elif (found := _WHOSE.search(text, start, end)) and _NEW.search(text, start, end):
        how, at = "owned", found.span()
    else:
        return None
    scope: Literal["both", "one"] = "both" if _BOTH.search(text, start, at[1]) else "one"
    return OwnershipFind(OwnershipValue(how, scope), *at)
