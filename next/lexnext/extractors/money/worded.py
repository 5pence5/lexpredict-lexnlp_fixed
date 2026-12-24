"""Find payments that are given only in words, such as "the balance of the Licence Fee".

No figure is printed, so the readers that start from amounts pass over them. Only wordings that
nearly always name a sum or a rate are read here: an unnamed rate of interest, a part of a named
fee, someone's current charges, and an amount "equal to" a named fee.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .expr import Var

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["worded_payments"]

_PURPOSES = {
    "fee": "fee",
    "fees": "fee",
    "charge": "fee",
    "charges": "fee",
    "rent": "rent",
    "rents": "rent",
    "rental": "rent",
    "rentals": "rent",
    "price": "price",
    "prices": "price",
    "royalty": "royalty",
    "royalties": "royalty",
    "commission": "commission",
    "commissions": "commission",
    "deposit": "deposit",
}
_NOUN = rf"(?P<noun>{'|'.join(_PURPOSES)})"
_WORDS = r"(?:[\w'\u2019&-]+\s+)"

_RATE = re.compile(
    r"\binterest\b(?:[^.;:%\d]{0,80}?\s)?at\s+(?:(?:a|an|the|such)\s+)?"
    r"(?P<sum>(?:[\w'\u2019-]+\s+){0,5}?"
    r"(?:maximum|highest|prime|base|statutory|legal|lawful|underpayment|prevailing|current|"
    r"lending|reasonable|judgment|judgement)\s+(?:[\w'\u2019-]+\s+){0,4}?rates?\b"
    r"(?:\s+(?:of\s+interest|(?:then\s+)?(?:permitted|allowed|permissible|fixed|set|charged|"
    r"established|prescribed|published|quoted)\s+(?:by|under)\s+"
    r"(?:(?!(?:on|plus|and|or|from|for|until|in|at|to|as|which|that|per|if|"
    r"shall|will|must|may|is|are|accrues?|applies)\b)[\w'\u2019-]+\s*){1,6}"
    r"))?)",
    re.IGNORECASE,
)
_PART = re.compile(
    r"\b(?P<sum>(?:(?:remaining|outstanding|unpaid)\s+)?"
    r"(?:balance(?:\s+(?:owing|outstanding|remaining|due|payable))?|"
    r"(?:pro[- ]?rat(?:a|ed)|proportionate)\s+(?:portion|share|part|amount|proportion))"
    rf"\s+of\s+(?:the|any|all|such|its|that)\s+{_WORDS}{{0,5}}?{_NOUN})\b",
    re.IGNORECASE,
)
_CURRENT = re.compile(
    rf"\bat\s+(?:the\s+)?(?P<sum>{_WORDS}{{0,4}}?(?:then|then[- ]current|then[- ]prevailing|"
    rf"prevailing|current|standard|usual)\s+{_WORDS}{{0,3}}?(?:rates|(?P<noun>fees?|charges?)))\b",
    re.IGNORECASE,
)
_EQUAL = re.compile(
    r"\b(?:amount|sum)\s+(?:equal|equivalent)\s+to\s+"
    rf"(?P<sum>(?:the|any|all)\s+{_WORDS}{{0,5}}?{_NOUN})\b"
    r"(?!\s+(?:multiplied|times|divided|plus|less|minus|and|or)\b)",
    re.IGNORECASE,
)
_EXCHANGE = re.compile(r"\b(?:exchange|conversion|tax)\s+rates?\b", re.IGNORECASE)
_REFUND = re.compile(r"\b(?:refund|credit)\w*\b[^.;]{0,60}$", re.IGNORECASE)
_COMPARED = re.compile(
    r"\b(?:excess|lower|higher|either|time|than|greater|less|equal|above|or|to|such|below|secure)\b",
    re.IGNORECASE,
)
_GOES_ON = re.compile(
    r"\s+(?!Act\b)(?:[A-Z][a-z]+|loans?|claims?|premiums?|percentages?|amounts?)\b"
)
_NEXT_FIGURE = re.compile(r"\s*(?:,\s*)?(?:plus|less|minus|of|\+|being|\()\s*[^.;]{0,25}\d")


def worded_payments(text: str) -> Iterator[tuple[int, int, str, Var]]:
    """Yield the place, the purpose and the named input of each payment given only in words."""
    found: list[tuple[int, int, str, str]] = []
    for pattern in (_RATE, _PART, _CURRENT, _EQUAL):
        for match in pattern.finditer(text):
            start, end = match.span("sum")
            words = match["sum"].rstrip()
            end = start + len(words)
            if "\n\n" in match[0] or any(c.isdigit() for c in words):
                continue
            if pattern is not _PART and _COMPARED.search(words):
                continue
            if _GOES_ON.match(text, end):  # "the Service Charge Percentage", "Base Rate Loans"
                continue
            if _EXCHANGE.search(words) or _NEXT_FIGURE.match(text, end):
                continue
            noun = "" if pattern is _RATE else (match["noun"] or "").lower()
            purpose = "interest" if pattern is _RATE else _PURPOSES.get(noun, "fee")
            if pattern is _PART and _REFUND.search(text, max(0, start - 80), start):
                purpose = "discount"
            found.append((start, end, purpose, "rate" if pattern is _RATE else "amount"))
    done = 0
    # Keep pattern order at the same start: "interest at prevailing rates" beats generic rates.
    for start, end, purpose, hint in sorted(found, key=lambda item: item[0]):
        if start < done:
            continue
        done = end
        words = text[start:end]
        yield start, end, purpose, Var(" ".join(words.split()), words, start, end, hint=hint)
