# ruff: noqa: E501, RUF001  # long word lists, and contracts use curly quotes
"""Words without which a type is not meant, whatever single word made the model think of it.

"A change in duties" is no change of control, and "the default language" is no
default. Written by hand, and checked against 122,000 clauses of public filings:
at least 98 of 100 clauses of a type hold one of its words.
"""

from __future__ import annotations

import re
from typing import Final

NEEDS: Final[dict[str, re.Pattern[str]]] = {
    kind: re.compile(words, re.IGNORECASE)
    for kind, words in {
        "change_of_control": r"\b(?:merg|consolidat|acqui|reorgani|amalgamat|takeover|successor|surviving)\w*"
        r"|\bsales?\s+of\b|\bsells?\b|\bownership\b"
        r"|\b(?:voting|beneficial\w*|shareholders?|stockholders?|stock|shares?|equity|directors?|outstanding|assets)\b"
        r"|\bchang(?:es?|ed|ing)[\s-]+(?:of|in)[\s-]+(?:\w+\s+)?control\b",
        "registration_rights": r"\b(?:securities|shares?|stock|registrable|prospectus\w*|commission|sec|underwrit\w+|holders?|notes?|bonds?|certificates?|shelf)\b"
        r"|\bregistration[\s-]+(?:statements?|rights|obligations?)\b|\bregistered\s+exchange\b",
        "equity_exercise": r"\b(?:shares?|stock|securities|warrants?|optionee|holders?|notes?|debentures?|awards?|sars?|units?|preferred|participant|grantee|loans?|borrowings?)\b"
        r"|\bexercise\s+price\b|\bconver\w+\s+(?:price|rate|ratio)\b"
        r"|\bexercisable\b|\bth(?:e|is)\s+options?\b|\boptions?\s+(?:shall|may|is|are|will|granted|holder|price)\b",
        "events_of_default": r"\bevents?\s+of\s+(?:default|termination)\b|\bin\s+default\b|\bdefaulting\b|\bupon\s+(?:\w+\s+)?default\b"
        r"|\bdefault(?:s|ed)?\s+(?:under|in|by|on|shall|has|or)\b"
        r"|\b(?:breach|fail|accelerat|cure|insolv|bankrupt|non-?pay|remed|obligat|terminat|payment|debt|violat|perform|occur|continuing|creditor|liquidat|receiver|winding|wound|resolution|petition)\w*",
        "interest": r"\b(?:rates?|per\s+(?:annum|cent)|accru\w+|percent\w*|principal|bears?|bearing|unpaid|overdue|late|libor|sofr|loans?|notes?|compounded|usur\w+|payable|paid|pay|days?|periods?|ratio|certificates?|earned|earns?|credited)\b|%"
        r"|\binterest\s+(?:will|shall|may|must)\s+(?:also\s+)?(?:apply|be\s+(?:added|charged|due))\b",
        "death_disability": r"\b(?:death|die[sd]?|dying|deceased|decedent|surviv\w+|retire\w*|incapaci\w+|illness|sick\w*|injur\w+|disabled|physician|beneficiar\w+)\b"
        r"|\b(?:total|permanent|long[\s-]term|short[\s-]term)\s+(?:\w+\s+){0,2}?disabilit(?:y|ies)\b|\bdisability\s+(?:benefits?|insurance|plan|payments?|income|date|period|leave|termination)\b"
        r"|\b(?:of|to|such|under|during|by|upon|for|or|[’']s?)\s+(?:\w+\s+)?disability\b",
    }.items()
}


def may_be(kind: str, text: str, start: int, end: int, heading: str | None) -> bool:
    """Tell whether the clause holds a word that its type cannot do without."""
    needed = NEEDS.get(kind)
    return (
        needed is None
        or needed.search(text, start, end) is not None
        or (heading is not None and needed.search(heading) is not None)
    )
