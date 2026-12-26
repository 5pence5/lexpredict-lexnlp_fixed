# SPDX-License-Identifier: MIT
"""Separate the payment that was late from the interest claimed on it."""

from __future__ import annotations

import re
from typing import Final

from .facts import Range
from .who import Parties
from .words import FAILURE, UNPAID

_DENIED: Final = re.compile(
    r"\b(?:no|without|free\s+of)\s+(?:default\s+)?interest\b"
    r"|\b(?:shall|will|may|must|need|is|are)\s+(?:not|never)\s+(?:be\s+)?"
    r"(?:(?:entitled|required|have)\s+to\s+)?"
    r"(?:bear|accrue|charge|claim|recover|pay)\s+(?:any\s+)?(?:default\s+)?interest\b"
    r"|\binterest\s+(?:shall|will|is|may|must)\s+not\s+(?:be\s+)?"
    r"(?:payable|due|paid|charged|claimed|recovered|accrue)\b",
    re.I,
)
_STATUTE: Final = re.compile(
    r"\blate\s+payment\s+(?:of\s+(?:\w+\s+){1,4})?(?:act|regulations?|directive)\b",
    re.I,
)
_SUM: Final = re.compile(
    r"\b(?:payments?|amounts?|sums?|invoices?|balances?|fees?|charges?|rent|mon(?:ey|ies)"
    r"|costs?|royalt(?:y|ies)|debt|instal?lments?)\b",
    re.I,
)
# A payment can discharge a debt. Discharging a security or settling a
# disagreement does not imply that money changed hands.
_OTHER_ACT: Final = re.compile(
    r"\b(?:discharged?|settled?)\s+"
    r"(?:(?:all|of|the|a|an|any|its|their|each|every|such|this)\s+){0,5}"
    r"(?:obligations?|duties|security|mortgage|disputes?|disagreements?|differences?|amicably)\b",
    re.I,
)
_PAYMENT: Final = re.compile(r"\b(?:pay|paid|payable|make\s+(?:\w+\s+){0,3}payments?)\b", re.I)
_ON: Final = re.compile(
    r"\binterest\s+(?:(?:shall|will|automatically|be|accrue|payable|due|charged|paid)\s+){0,4}"
    r"(?:on|upon|for|in\s+respect\s+of)\s+",
    re.I,
)
_CONDITION: Final = re.compile(r"\binterest\s+(?P<if>if|when|where)\b", re.I)
_BEARS: Final = re.compile(
    r"\s+(?:(?:shall|will|must|is|are)\s+)?(?:bear|accrue|incur|carry|attract|bears|accrues)"
    r"\s+(?:default\s+)?interest\b"
    r"|,\s+(?:\w+\s+){1,5}(?:may|shall|will|must)\s+"
    r"(?:claim|charge|recover|pay|collect|demand)\s+(?:default\s+)?interest\b",
    re.I,
)
_WITHHELD: Final = re.compile(
    r"\b(?:other\s+than|except(?:\s+for)?|excluding)\s+(?:(?:any|the|a|an)\s+)?"
    r"(?:payments?|amounts?|sums?)\s+(?:properly\s+)?(?:withheld|disputed|retained)\b",
    re.I,
)


def denied(said: str) -> bool:
    """Reject both a denial and a statute title that is the only mention of lateness."""
    if _DENIED.search(said):
        return True
    return bool(_STATUTE.search(said)) and not UNPAID.search(_STATUTE.sub(" ", said))


def unpaid(said: str) -> bool:
    """Distinguish monetary failures from other overdue items such as reports."""
    late = UNPAID.search(said)
    if not late:
        return False
    return not re.fullmatch(r"overdue|past[\s-]due", late[0], re.I) or bool(_SUM.search(said))


def other_act(action: str) -> bool:
    """Exclude nonfinancial acts, preserving joined promises that also require payment."""
    return bool(_OTHER_ACT.search(action)) and not _PAYMENT.search(action)


def trigger(text: str, place: Range) -> Range:
    """Find the unpaid sum in 'may charge interest on any late payment under 3.1'."""
    start, end = place
    lead = _ON.search(text, start, end)
    if lead and not FAILURE.search(text, start, lead.start()):
        start = lead.end()
    elif condition := _CONDITION.search(text, start, end):
        start = condition.start("if")
    late = UNPAID.search(text, start, end)
    if not late:
        return place
    if tail := _BEARS.search(text, late.end(), end):
        end = tail.start()
    # A reference here concerns the right to withhold. It neither selects
    # nor excludes the whole clause as a source of unpaid sums.
    if aside := _WITHHELD.search(text, late.end(), end):
        end = start + len(text[start : aside.start()].rstrip(" \n\r\t,("))
    return start, end


_CLAIM: Final = re.compile(
    r"\b(?:(?:may|can|shall|will|is\s+entitled\s+to)\s+"
    r"(?:charge|claim|recover|collect|demand)|is\s+entitled\s+to)\s+"
    r"(?:default\s+)?interest\b",
    re.I,
)
_PAY: Final = re.compile(r"\b(?:shall|must|will)\s+pay\s+(?:default\s+)?interest\b", re.I)
_BY: Final = re.compile(r"\s+by\s+(?:the\s+)?", re.I)
_ACTIVE: Final = re.compile(r"(?:fail|neglect|refus|does\s+not\s+pay\b)", re.I)


def payer(text: str, sentence: Range, late: Range, parties: Parties) -> tuple[str, ...]:
    """Identify the late payer even in passages with no extracted norm."""
    start, end = sentence
    if _ACTIVE.match(text, *late):
        if condition := _CONDITION.search(text, start, late[0]):
            start = condition.start("if")
        return parties.subject((start, late[0])).parties
    if by := _BY.match(text, late[1], end):
        named = parties.named_in(by.end(), min(end, by.end() + 80))
        if named and named[0][0] == by.end():
            return (named[0][2],)
    if claim := _CLAIM.search(text, start, late[0]):
        holder = parties.subject((start, claim.start()))
        if len(holder.parties) == 1:
            return parties.other_than([holder]).parties
    if pays := _PAY.search(text, start, late[0]):
        return parties.subject((start, pays.start())).parties
    return ()
