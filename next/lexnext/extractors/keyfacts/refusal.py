# SPDX-License-Identifier: MIT
"""Reading rights to be asked first: first refusal, first offer, first negotiation, matching."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from lexnext import DurationValue

from .term import Lasting, lengths_in
from .values import FirstRefusalValue


@dataclass(frozen=True, slots=True)
class RefusalFind:
    """A right to be asked first, where its words stand, and where its length stands."""

    value: FirstRefusalValue
    start: int
    end: int
    length: tuple[int, int] | None


_LONGEST: Final = 2500
_IN: Final = r"(?:[^.;]|\.(?=\w))"
_MENTION: Final = re.compile(
    r"\b(?:first|match|matching|rofr|rofo|rofn|last|negotiat\w+|before|prior\s+to)\b", re.IGNORECASE
)
_FIRST: Final = r"(?:first|last|1st)"
_FORMS: Final = re.compile(
    rf"(?P<refusal>\b(?:rights?|options?|opportunity)\s+(?:of|to)\s+(?:a\s+|the\s+)?{_FIRST}\s+(?:and\s+last\s+)?refusal\b|\b{_FIRST}\s+(?:rights?|option)\s+(?:of|to)\s+(?:first\s+)?refus(?:al|e)\b|\b{_FIRST}\s+refusal\b|\bROFR\b)"
    rf"|(?P<negotiation>\b(?:rights?|options?|opportunity|period)\s+(?:of|to|for)\s+(?:a\s+|the\s+)?(?:exclusive\s+)?{_FIRST}\s+negotiat\w+|\b{_FIRST}\s+(?:(?:exclusive\s+)?(?:right|option|opportunity)\s+(?:to|of)\s+)?negotiat\w+|\bROFN\b|"
    rf"\bexclusive\s+(?:right|option|period|first\s+right)\s+(?:to|of|in\s+which\s+to)\s+negotiat\w+)"
    rf"|(?P<offer>\b(?:rights?|options?)\s+(?:of|to)\s+(?:a\s+|the\s+)?{_FIRST}\s+(?:offer|opportunity|purchase|notice|look)\b|\bROFO\b|"
    rf"\b(?:shall|will|must|agrees?\s+to)\b{_IN}{{0,120}}?\b(?:first\s+(?:offer|make\s+(?:an?\s+)?offer|(?:give|provide|notify|present)\b(?={_IN}{{0,260}}?\b(?:opportunity|negotiat\w+|match|offer|purchase)\b))|(?:offer|give|grant|provide|afford|make)\b{_IN}{{0,120}}?\b(?:the\s+)?first\s+(?:right|option|opportunity|chance|offer))\b|"
    rf"\b(?:shall\s+|will\s+)?(?:have|has|be\s+given|be\s+offered|grants?)\b{_IN}{{0,100}}?\b(?:the|a|its)\s+first\s+(?:right|option|opportunity)\b|"
    # "before it offers the rights to anybody else, Alder shall offer them to Birch"
    rf"\b(?:before|prior\s+to)\s+(?:\w+\s+){{0,3}}?(?:offer|negotiat|enter|sell|grant|licens|transfer|appoint)\w*\b{_IN}{{0,200}}?\b(?:third\s+part(?:y|ies)|others?|anyone)\b{_IN}{{0,200}}?\b(?:shall|will|must)\b{_IN}{{0,60}}?\b(?:offer|notify|give|present)\b)"
    rf"|(?P<match>\b(?:rights?|option|opportunity|entitled|elects?)\s+(?:to|of)\s+(?:\w+\s+){{0,3}}?match(?:ing)?\b(?!\s+(?:funds|contribut\w+))|\bmatching\s+rights?\b|\bmay\s+(?:\w+\s+)?match\s+(?:the|such|any)\b)",
    re.IGNORECASE,
)
# "the first right to prosecute patents" is about who acts, not about who is asked
_NOT_THIS: Final = re.compile(
    r"\bfirst\s+(?:right|option|opportunity|priority)\b[^.;]{0,120}?\b(?:to|of)\s+(?:\w+,?\s+){0,3}?(?:prosecut\w+|enforce|defen[ds]\w*|control|institute|bring|initiate|file|cure|remedy|correct|repair|respond|review|comment|abate|contest|settle|prepare|take\s+action)\b|"
    r"\b(?:waives?|no|not\s+(?:be\s+)?subject\s+to(?:\s+any)?|free\s+of|without|none\s+of|does\s+not\s+(?:contain|have|create))\s+(?:\w+,?\s+){0,16}?(?:rights?\s+of\s+first|first\s+refusal|preemptive)\b|"
    r"\bpre-?emptive\s+rights?\b[^.;]{0,120}?\b(?:none|no)\b|\brepresents?\s+(?:and\s+warrants?\s+)?that\b|\bfirst\s+(?:give|provide|notify)\b[^.;]{0,160}?\b(?:default|breach|dispute|claim|infring\w+)\b|\bfirst\s+offered\b|"
    r"\bfirst\s+right\b[^.;]{0,300}?\b(?:infring\w+|prosecut\w+|abate|litigation)\b",
    re.IGNORECASE,
)

_SAYS: Final = re.compile(
    r"\b(?:shall|will|may|must|has|have|had|grants?|granted|gives?|agrees?|is|are|elects?|exercises?|does)\b",
    re.IGNORECASE,
)
_FEWEST: Final = 8


def find_first_refusal(
    text: str, start: int, end: int, lengths: Sequence[Lasting]
) -> RefusalFind | None:
    """Return the right to be asked first that a sentence speaks of."""
    end = min(end, start + _LONGEST)
    if _MENTION.search(text, start, end) is None or len(text[start:end].split()) < _FEWEST:
        return None
    right = _FORMS.search(text, start, end)
    if right is None or _NOT_THIS.search(text, start, end) or not _SAYS.search(text, start, end):
        return None
    named = any(m["refusal"] for m in _FORMS.finditer(text, start, end))
    form: Literal["refusal", "offer", "negotiation", "match"] = (
        "refusal"
        if named
        else "negotiation"
        if right["negotiation"]
        else "offer"
        if right["offer"]
        else "match"
    )
    for item in lengths_in(lengths, right.start(), end):
        if (
            right.start() <= item.start
            and item.end <= end
            and isinstance(item.value, DurationValue)
        ):
            part = (item.start, item.end)
            return RefusalFind(
                FirstRefusalValue(form, item.value), right.start(), right.end(), part
            )
    return RefusalFind(FirstRefusalValue(form), right.start(), right.end(), None)
