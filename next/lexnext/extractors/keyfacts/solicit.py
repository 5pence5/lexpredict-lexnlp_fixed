# SPDX-License-Identifier: MIT
# contracts use curly quotes
"""Reading bans on hiring away staff and on taking customers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from .chain import Step, find_chain
from .exclusive import goes_on_after, how_long, names_both
from .term import Lasting
from .values import NonSolicitValue


@dataclass(frozen=True, slots=True)
class NonSolicitFind:
    """A ban on soliciting, where its words stand, and where its length stands."""

    value: NonSolicitValue
    start: int
    end: int
    length: tuple[int, int] | None


_LONGEST: Final = 2500
_MENTION: Final = re.compile(
    r"\b(?:solicit|hir(?:e|ing)|recruit|employ|induc|entic|divert|interfer|persuad|lur(?:e|ing)|encourag)",
    re.IGNORECASE,
)
# "(a) ...; or (b) ..." is still one ban
_BREAK: Final = re.compile(r";(?!\s*(?:\(?\w{1,3}\)|or\b|and\b|nor\b))")
_BAN: Final = re.compile(
    r"\b(?:(?:shall|will|may|must|agrees?|covenants?|undertakes?)\b[^.;]{0,300}?\bnot|"
    r"neither|nor|refrain\s+from|prohibited\s+from|none\s+of)\b",
    re.IGNORECASE,
)
_STAFF: Final = (
    r"(?:employees?|personnel|staff|officers?|consultants?|workers?|"
    r"(?:any\s+)?persons?\s+(?:who|employed|that)|individuals?\s+(?:who|employed)|"
    r"to\s+leave\b|employ(?:ment)?\s+(?:with|of)|contractors?)"
)
_BUYERS: Final = (
    r"(?:customers?|clients?|accounts?|members?|users?|subscribers?|suppliers?|purchasers?|"
    r"patients?|policy\s*holders?|certificate\s+owners?)"
)
_ASKS: Final = (
    r"(?:solicit\w*|induc\w+|entic\w+|recruit\w*|persuad\w+|lur(?:e|ing)|encourag\w+|canvass\w*)"
)
_TAKES: Final = (
    rf"(?:{_ASKS}|hir(?:e|ing)|employ(?:ing)?|engag(?:e|ing)|offer\s+employment|seek\s+to\s+employ)"
)
_TAKES_STAFF: Final = re.compile(rf"\b{_TAKES}\b", re.IGNORECASE)
_ANY_STAFF: Final = re.compile(rf"\b{_STAFF}", re.IGNORECASE)
_TAKES_BUYERS: Final = re.compile(
    rf"\b(?:{_ASKS}|divert\w*|call\s+(?:up)?on|take\s+away|do\s+business\s+with|"
    r"accept\s+business\s+from|"
    r"interfer\w+\s+(?:\w+\s+){0,3}?with\s+(?=[^;]{0,160}?\b(?:relation|business)))\b",
    re.IGNORECASE,
)
_ANY_BUYERS: Final = re.compile(rf"\b{_BUYERS}\b", re.IGNORECASE)
_NO_HIRING: Final = (
    Step(_BAN),
    Step(_TAKES_STAFF, 420, _BREAK),
    Step(_ANY_STAFF, 260, _BREAK),
)
_NO_TAKING: Final = (
    Step(_BAN),
    Step(_TAKES_BUYERS, 420, _BREAK),
    Step(_ANY_BUYERS, 200, _BREAK),
)
_LEAVES: Final = re.compile(
    r"\b(?:leave|terminate|resign|accept\s+employment|for\s+employment|hire|recruit|entice|solicit\w*|induce|seek\s+to\s+employ|employ\s+(?:or|any)|offer\s+employment)\b",
    re.IGNORECASE,
)
# Proxies, bids and brokers are solicited too
_NOT_THIS: Final = re.compile(
    r"\bsolicit\w*\s+(?:any\s+)?(?:tips|gratuit\w+|donations|gifts)\b|"
    r"\b(?:prox(?:y|ies)|securities|shares|tender\s+offers?|acquisition\s+proposal|bids?|purchasers?\s+of\s+the|broker|finder|bona\s+fide|harass\w*|discriminat\w+|bribe\w*|government\s+officials?|third\s+party\s+(?:proposal|offer)|unlawful\w*|debarred|disqualified|convicted|kickbacks?|debtors?|annual\s+meeting|directors?\s+for\s+election|promotional\s+act\w*|reconfigure|"
    r"employ\s+(?:reasonable|commercially|its\s+(?:best|reasonable))|not\s+(?:be\s+)?(?:deemed\s+)?(?:an\s+)?employees?\b(?!\s+of\s+the\s+other)|spam|unsolicited|competing\s+(?:transaction|proposal))\b",
    re.IGNORECASE,
)

_FREE: Final = re.compile(
    r"\bnot\s+(?:be\s+)?(?:\w+\s+){0,2}?(?:prevent|prohibit|restrict|preclude)\w*\b|\bnothing\b|"
    r"\bsolicit\w*\s+(?:n?or)\s+accept\b|\bgratuit(?:y|ies)\b",
    re.IGNORECASE,
)


# What a union may do during working hours
_UNION: Final = re.compile(r"\b(?:unions?|dues|shop\s+stewards?)\b", re.IGNORECASE)


def find_non_solicit(
    text: str, start: int, end: int, lengths: Sequence[Lasting]
) -> NonSolicitFind | None:
    """Return the ban on soliciting staff or customers that a sentence sets."""
    end = min(end, start + _LONGEST)
    if _MENTION.search(text, start, end) is None:
        return None
    staff = find_chain(text, start, end, _NO_HIRING)
    if staff and not _LEAVES.search(text, staff[0], min(end, staff[1] + 160)):
        staff = None
    buyers = find_chain(text, start, end, _NO_TAKING)
    first = staff or buyers
    if (
        first is None
        or _UNION.search(text, start, end)
        or _FREE.search(text, start, first[1])
        or _NOT_THIS.search(text, max(start, first[0] - 40), min(end, first[1] + 60))
    ):
        return None
    whom: tuple[Literal["staff", "customers"], ...] = (
        *(("staff",) if staff else ()),
        *(("customers",) if buyers else ()),
    )
    lasts = how_long(lengths, text, start, end)
    value = NonSolicitValue(
        whom,
        names_both(text, start, min(end, first[0] + 80)),
        goes_on_after(text, start, end),
        lasts.value if lasts else None,
    )
    part = (lasts.start, lasts.end) if lasts else None
    return NonSolicitFind(value, first[0], first[1], part)
