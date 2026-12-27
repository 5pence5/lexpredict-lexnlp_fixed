# SPDX-License-Identifier: MIT
"""Identify a recipient explicitly named in a payment event."""

from __future__ import annotations

import re
from typing import Final

_PAY: Final = re.compile(r"\b(?:pay(?:s|ing)?|paid)\s+", re.I)
# “Pay any sum due to Pike” names the recipient. “Pay a fee after sending
# notice to Pike” names a recipient of notice, so avoid skipping free text.
_TO: Final = re.compile(
    r"(?:(?:(?:an?|the|each|all|any|such|that|its|our|their|remaining|outstanding|unpaid|"
    r"monthly|annual|service|purchase|principal|undisputed)\s+){0,5}"
    r"(?:sums?|amounts?|balances?|debts?|fees?|charges?|invoices?|bills?|rent|royalties|"
    r"interest|damages|costs?|payments?|price|money|funds)\s+"
    r"(?:(?:due|owed|payable)\s+)?)?to\s+",
    re.I,
)
# A name can be a modifier in “pay the Pike invoice”. Require a break or a
# clear start to the next phrase in “pay Pike the invoice amount”.
_AFTER: Final = re.compile(
    r"\s*(?:$|[?;,.!:£$€)]|(?:an?|the|each|all|any|such|that|its|our|their|this|"
    r"rent|interest|damages|compensation|royalties|in|on|by|for|within|after|before|"
    r"under|when|late|promptly|immediately|directly|as|at|upon|from)\b)",
    re.I,
)
_JOINT: Final = re.compile(r"\s*,?\s*(?:&|(?:and|or)\b)", re.I)


_PREDICATE: Final = re.compile(
    r"(?:(?:(?:has|have|had)\s+)?fail(?:s|ed)?\s+to\s+"
    r"|(?:does|do|did|has|have|had|will|would)(?:\s+not|n['\u2019]t)\s+"
    r"|(?:can(?:not|['\u2019]t|\s+not)|won['\u2019]t|never|has|have|had)\s+)?"
    r"(?:(?:fully|promptly|timely|directly|immediately)\s+){0,2}(?:pay|pays|paid)\b",
    re.I,
)


def direct(text: str, known: str) -> bool:
    """Check that the payment is the actor's own act, not one it reports or requests."""
    subject = re.match(
        rf"^\s*(?:(?:if|when|unless)\s+)?(?:the\s+)?(?:{known or r'(?!)'}|I|we|it|they|you)\s+",
        text,
        re.I,
    )
    return bool(subject and _PREDICATE.match(text, subject.end()))


def recipient(text: str, known: str) -> re.Match[str] | None:
    """Return one payee in the first payment phrase, preserving its literal span.

    `known` is an escaped alternation of party names, longest first. Resolve
    the `name` group with the caller's party table, including “us” or “me”
    only when the speaker is known.
    """
    if not (pay := _PAY.search(text)):
        return None
    to = _TO.match(text, pay.end())
    return named_at(text, to.end() if to else pay.end(), known)


def named_at(text: str, pos: int, known: str) -> re.Match[str] | None:
    """Require one complete party name after a payment or a destination marker."""
    name = re.compile(
        rf"(?:the\s+)?(?P<name>{known or r'(?!)'}|(?-i:us|Us|me|Me))(?![\w'\u2019-])",
        re.I,
    )
    party = name.match(text, pos)
    if not party or not _AFTER.match(text, party.end()) or _JOINT.match(text, party.end()):
        return None
    if (comma := re.compile(r"\s*,\s*").match(text, party.end())) and name.match(text, comma.end()):
        return None
    return party
