# SPDX-License-Identifier: MIT
"""Read the two sides of a payment without treating the recipient as the actor."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final

DEBT: Final = re.compile(
    r"\b(?:owes?(?:\s+to)?|(?:owed|paid|payable)\s+to)\s+(?P<article>the\s+)?", re.I
)
DIRECT: Final = re.compile(
    r"\b(?P<act>pays?|repays?|refunds?|reimburses?|compensates?)(?:\s+to)?\s+(?P<article>the\s+)?",
    re.I,
)
MISSED: Final = re.compile(
    r"\b(?P<act>pay(?:s|ing)?|miss(?:es|ed)?\s+(?:(?:a|the)\s+)?payment)"
    r"(?:\s+to)?\s+(?P<article>the\s+)?",
    re.I,
)
_PASSIVE_PAY: Final = re.compile(r"\b(?:paid|owed|payable)\b", re.I)
_AFTER_NAME: Final = re.compile(
    r"\s*(?:$|[?;,.!]|(?:if|for|by|when|within|under|on|upon|in|after|before|late)\b)", re.I
)


def could_name_recipient(question: str) -> bool:
    """Skip building links for passage searches without a payment and a recipient."""
    return bool(DIRECT.search(question) or DEBT.search(question) or _PASSIVE_PAY.search(question))


def _party(name: str, names: Mapping[str, str | None], asked_by: str | None) -> str | None:
    word = name.lower()
    if name in ("Us", "us", "me", "Me", "we", "We", "I") and asked_by:
        return asked_by
    return names.get(word)


def _joint(tail: str, known: str) -> str | None:
    """Ask for clarification when the question needs more than one party in a role."""
    if second := re.match(
        rf"(?:,\s*|\s+(?:and|or|and/or)\s+)(?:to\s+)?(?:the\s+)?(?:{known}|me|us)(?!\w)",
        tail,
        re.I,
    ):
        return second[0]
    return None


def passive(
    question: str, names: Mapping[str, str | None], known: str, asked_by: str | None
) -> tuple[str | None, str | None, str | None, str] | None:
    """Read a named payee before 'owed' or a 'by ... to ...' pair in either order."""
    if not known or not _PASSIVE_PAY.search(question):
        return None
    payer = rf"by\s+(?:the\s+)?(?P<payer>{known}|us|me)(?!\w)"
    payee = rf"(?:the\s+)?(?P<payee>{known}|us|me)(?!\w)"
    subject = rf"(?:the\s+)?(?P<payee>{known}|we|I)(?!\w)"
    for form in (
        rf"\b(?:owed|paid|payable)\s+{payer}\s+to\s+{payee}",
        rf"\b(?:owed|paid|payable)\s+to\s+{payee}\s+{payer}",
        rf"\b(?:am|is|are|must|shall)\s+{subject}\s+(?:be\s+)?(?:owed|paid)\b(?:\s+{payer})?",
    ):
        match = re.search(form, question, re.I)
        if not match:
            continue
        tail = question[match.end() :]
        payer_name, payee_name = match["payer"], match["payee"]
        if other := _joint(tail, known):
            return None, None, match[match.lastgroup or "payee"] + other, question
        if not _AFTER_NAME.match(tail):
            continue
        if not payer_name and re.match(r"\s+by\b", tail, re.I):
            # Do not drop a payer we could not read.
            continue
        actor = _party(payer_name, names, asked_by) if payer_name else None
        recipient = _party(payee_name, names, asked_by)
        ambiguous = (
            payer_name if payer_name and not actor else payee_name if not recipient else None
        )
        rest = f"{question[: match.start()]} {tail}"
        return (None if ambiguous else actor), recipient, ambiguous, rest
    return None


def recipient(
    question: str,
    names: Mapping[str, str | None],
    known: str,
    asked_by: str | None,
    active: re.Match[str] | None,
) -> tuple[str | None, str | None, str]:
    """Read the recipient in 'What does Pike owe Orla if ...?' after masking the actor."""
    debt = DEBT.search(question) or active
    if not debt or not known:
        return None, None, question
    rest = question[debt.end() :]
    if found := re.match(rf"(?:{known}|us|me)(?!\w)", rest, re.I):
        name = found[0]
        party = _party(name, names, asked_by)
    elif debt["article"] and (short := re.match(r"[A-Z][a-z]{2,}", rest)):
        # “The Bank” for “North Bank of Orla” is a clue only in the payment
        # position. It cannot identify the actor or match without payment evidence.
        name = short[0]
        word = name.lower()
        if not any(re.search(rf"\b{word}\s+(?:of|for)\b", n) for n in names):
            return None, None, question
        ids = {p for n, p in names.items() if word in n.split()}
        party = ids.pop() if len(ids) == 1 else None
    else:
        return None, None, question
    tail = rest[len(name) :]
    if second := _joint(tail, known):
        return None, name + second, question
    if not _AFTER_NAME.match(tail):
        return None, None, question
    # Keep narrower verbs like "refund" in the topic. "Pay" asks for any payment.
    start = debt.start()
    if debt is active and active.re is DIRECT and active["act"].lower() not in ("pay", "pays"):
        start = active.end("act")
    return party, name if party is None else None, question[:start] + tail
