# SPDX-License-Identifier: MIT
"""Distinguish remitting funds from sending financial paperwork."""

from __future__ import annotations

import re
from typing import Final

from .facts import Norm, Range
from .who import Parties

_FUNDS: Final = (
    r"(?:tax(?:es)?|withholdings?|contributions?|premiums?|royalties|rent|deposits?"
    r"|amounts?|sums?|fees?|payments?|mon(?:ey|ies)|funds?)"
)
_PAPER: Final = (
    r"(?:cop(?:y|ies)|receipts?|registers?|statements?|records?|forms?|reports?"
    r"|details?|advice|instructions?|notices?|schedules?|confirmations?|returns?|calculations?"
    r"|certificates?|filings?|information|proof|evidence|lists?)"
)
_REMIT: Final = re.compile(
    r"\b(?:not|fail(?:s|ed|ure|ing)?\s+to)\s+(?:promptly\s+)?remit\s+"
    rf"(?:(?:a|the|each|any|all|full|monthly)\s+){{0,3}}{_FUNDS}\b",
    re.I,
)
_DOCUMENT: Final = re.compile(rf"\b{_PAPER}\b", re.I)
_FORMS: Final = re.compile(rf"\bremit(?:ted)?\s+(?:[\w-]+\s+){{0,4}}{_PAPER}\b", re.I)
_SENT: Final = re.compile(
    rf"\b(?:invoices?|{_PAPER})\s+(?:is|are|has|have)\s+not\s+(?:been\s+)?remitted\b", re.I
)
_SEND: Final = re.compile(r"\b(?:remit|send|provide|forward|submit)\s+(?:the\s+)?invoices?\b", re.I)
_BILL: Final = re.compile(
    r"\bremit\s+payments?\s+(?:of|for|under|(?:according|pursuant)\s+to"
    r"(?:\s+the\s+terms\s+of)?)\s+(?:(?:an|the|any|each)\s+)?"
    r"(?:(?P<issuer>[\w-]+(?:\s+[\w-]+){0,3}?)['\u2019]s\s+)?invoices?\s*[,.;]?\s*$",
    re.I,
)
INVOICED: Final = re.compile(
    r"^\s*(?:be\s+)?(?:invoiced|billed)\s+and\s+(?:(?:are|is|be)\s+)?payable\b", re.I
)
UNREMITTED: Final = re.compile(
    r"\b(?:(?:if|when|where|in\s+the\s+event\s+that)\s+)?"
    r"(?:these|those|such|this|that)\s+(?:amounts?|sums?|payments?)\s+"
    r"(?:(?:is|are|were|was)\s+not|(?:has|have)\s+not\s+been)\s+remitted"
    r"(?:\s+(?:on\s+time|when\s+due))?\b",
    re.I,
)
_NEXT: Final = re.compile(
    r"[\s,.;:]*(?:\d+(?:\.\d+)*\.?\s+)?(?:(?:furthermore|moreover|and|however)\s*,?\s+)?",
    re.I,
)
_TRANSFER: Final = re.compile(
    r"\s*(?:(?:shall|must|will)\s+)?(?:(?:deduct|withhold)\s+and\s+)?remit\s+"
    r"|\s*(?:(?:is|be)\s+(?:solely\s+)?responsible\s+for\s+)?(?:the\s+)?"
    r"(?:deductions?|withholding)\s+and\s+(?:remittances?|remissions?)\s+of\s+",
    re.I,
)
_MONEY: Final = re.compile(rf"\b{_FUNDS}\b", re.I)
_REMEDY: Final = re.compile(r"\s*(?:indemnify|reimburse|pay|compensate|bear)\b", re.I)
_DENIAL: Final = re.compile(r"\b(?:not|never|no)\b|n[\'\u2019]t\b", re.I)
_LIMIT: Final = re.compile(r"\b(?:unless|except|never|notwithstanding|without)\b", re.I)


def missed_payment(said: str) -> bool:
    """Recognise an express failure to remit money."""
    return bool(_REMIT.search(said) and not _FORMS.search(said))


def paperwork(said: str) -> bool:
    """Require an actual document for 'remit the invoice copies'."""
    return bool(_FORMS.search(said) or _SENT.search(said))


def describes_form(action: str) -> bool:
    """Whether the action mentions the paperwork itself."""
    return bool(_DOCUMENT.search(action) or _SEND.search(action))


def invoice(said: str, parties: Parties, holder: tuple[str, ...]) -> bool:
    """Require an unqualified invoice or one issued by the holder of the remedy."""
    bill = _BILL.search(said)
    return bool(bill and (not bill["issuer"] or holder == (parties.lookup(bill["issuer"]),)))


def follows(text: str, duty: Norm, remedy: Norm, trigger: Range) -> bool:
    """Resolve 'these amounts' only after an unqualified duty to remit actual funds."""
    if (
        duty.kind != "obligation"
        or duty.conditions
        or duty.exceptions
        or remedy.kind != "obligation"
        or remedy.conditions != (trigger,)
        or remedy.exceptions
        or not duty.action
        or not remedy.action
        or not (duty.end <= remedy.start <= trigger[0] < trigger[1] <= remedy.action[0])
        or not _NEXT.fullmatch(text, duty.end, trigger[0])
        or not UNREMITTED.fullmatch(text, *trigger)
        or not _REMEDY.match(text, *remedy.action)
        or _DENIAL.search(text, duty.start, duty.action[0])
        or _DENIAL.search(text, trigger[1], remedy.action[0])
        or _LIMIT.search(text, *duty.range)
        or _LIMIT.search(text, *remedy.range)
    ):
        return False
    transfer = _TRANSFER.match(text, *duty.action)
    if not transfer or _DOCUMENT.search(text, *duty.action):
        return False
    return bool(_MONEY.search(text, transfer.end(), min(transfer.end() + 75, duty.action[1])))
