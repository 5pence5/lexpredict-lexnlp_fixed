# SPDX-License-Identifier: MIT
"""Read the two sides of a payment without treating the recipient as the actor."""

from __future__ import annotations

import re
from collections.abc import Mapping, Set
from typing import Final, NamedTuple

from .timing import read_length
from .words import PAYMENT_MADE, content, fold_literals

# In “settle an invoice dispute” the object is the dispute.
SETTLE: Final = re.compile(
    r"\bsettl(?:e[ds]?|ing)\s+(?=(?:(?:the|an?|each|all|any|its|our|their|these|those|"
    r"such|valid|approved|open|remaining|outstanding|annual|monthly|service|licen[cs]e|"
    r"undisputed|overdue|unpaid|final)\s+){0,5}"
    r"(?:invoices?|bills?|balances?|fees?|debts?|charges?|prices?|amounts?|sums?|"
    r"rent|tax(?:es)?|instal{1,2}ments?)\b"
    r"(?![\s-]+(?:claims?|disputes?|objections?|appeals?|complaints?|questions?|"
    r"records?|schedules?|notices?|differences?|of\s+lading)\b))",
    re.I,
)
PASSIVE: Final = re.compile(
    r"\b(?:payments?|invoices?|bills?)\s+"
    r"(?:(?:shall|must|will|is|are|be|becomes?|fully|only|not)\s+){1,4}"
    r"(?:due|payable|made|paid)\b",
    re.I,
)
# A payment can be sent or made. “Send payment instructions” deals with
# a document. Check the word following “payment” in either word order.
PAYMENT_END: Final = (
    r"(?=\s*(?:$|[.,;:!?$£€]|(?:to|of|for|by|on|in|with|within|no|under|after|before|"
    r"as|and|or|each|every|unless|if|when|upon|annually|weekly|monthly|quarterly)\b))"
)
_SEND: Final = (
    r"\b(?:makes?|making|made|send(?:s|ing)?|sent|issue[ds]?|provide[ds]?|give[sn]?|gave)"
    r"\s+(?:with\s+)?(?:(?:the|an?|all|any|such|each|its|their|our|monthly|annual|final|first|"
    r"last|remaining|outstanding|full|due|advance)\s+){0,4}payments?\b"
)
SEND_TO: Final = re.compile(_SEND + r"\s+to\s+(?:the\s+)?$", re.I)
# These two tests only see text normalized with fold_literals.
_PAY: Final = re.compile(
    r"\bpay(?:s|ing)?\b(?![\s-]+(?:attention|regard|respects?|heed|tribute|"
    r"(?:a\s+)?visit|slips?|stubs?|scales?|rates?|grades?|records?)\b)"
    r"|(?:^\s*|\b(?:be|is|are|been)\s+(?:fully\s+)?)paid\b",
)
TRANSFER: Final = _SEND + PAYMENT_END
_TRANSFER: Final = re.compile(TRANSFER)
_MONEY: Final = frozenset(content("pay payment"))
BILLS: Final = frozenset(content("invoice bill"))
_PAYMENT_TOPIC: Final = _MONEY | BILLS

# A second question about lateness can follow “When is payment due?”.
# Keep the event narrow so “if delivery is late” stays a separate subject.
LATE_FOLLOW_UP: Final = re.compile(
    r"(?<!\s)(?:\s*+,)?\s++and\s+"
    r"(?:what\s+(?:happens?|follows|(?:rate\s+of\s+)?interest(?:\s+(?:runs|applies|accrues|is\s+(?:charged|due|payable)))?)"
    r"|how\s+much\s+(?:do|will)\s+(?:I|we|they)\s+(?:owe|pay)"
    r"|(?:is|are)\s+there\s+(?:(?:an?|any)\s+)?(?:interest|penalt(?:y|ies)|late\s+(?:fees?|charges?)))"
    r"\s+if\s+(?:(?:(?:the|our|a)\s+)?(?:it|they|payments?)\s+slips?"
    r"|(?:(?:the|our|a)\s+)?(?:I|we|it|they|payments?)(?:\s+(?:is|are|am)|['\u2019](?:m|re|s))\s+(?:late|overdue)"
    r"|(?:I|we|they)\s+miss\s+(?:it|the\s+(?:deadline|payment)))\s*\??\s*$",
    re.I,
)


def seeks_payment(topic: Set[str]) -> bool:
    """Require evidence of a payment for a request about paying or settling a bill."""
    return not _MONEY.isdisjoint(topic) and topic <= _PAYMENT_TOPIC


def pays(text: str) -> bool:
    """Check for an act of making a payment."""
    lower = fold_literals(text)
    payment = "payment" in lower
    return bool(
        (("pay" in lower or "paid" in lower) and _PAY.search(lower))
        or (payment and _TRANSFER.search(lower))
        or ("settl" in lower and SETTLE.search(text))
        or ((payment or "invoice" in lower or "bill" in lower) and PASSIVE.search(text))
        or (payment and "made" in lower and PAYMENT_MADE.search(text))
    )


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
ITEM_FIRST: Final = re.compile(
    r"^(?:what|which)\s+(?P<item>[\w-]+(?:\s+[\w-]+){0,3})\s+"
    r"(?:must|shall)\s+(?P<actor>[^?;]{1,120})\s+pay\s*\??$",
    re.I,
)
_PASSIVE_PAY: Final = re.compile(r"\b(?:paid|owed|payable)\b", re.I)
_AFTER_NAME: Final = re.compile(
    r"\s*(?:$|[?;,.!]|(?:if|for|by|when|within|under|on|upon|in|after|before|late)\b)", re.I
)


def could_name_recipient(question: str) -> bool:
    """Skip building links for passage searches without a payment and a recipient."""
    return bool(
        DIRECT.search(question)
        or DEBT.search(question)
        or _PASSIVE_PAY.search(question)
        or ITEM_FIRST.match(question)
    )


def _party(name: str, names: Mapping[str, str | None], asked_by: str | None) -> str | None:
    word = name.lower()
    if name in ("Us", "us", "me", "Me", "we", "We", "I") and asked_by:
        return asked_by
    return names.get(word)


# A party before an unmarked noun may be a modifier (“pay Pike invoices”).
# Some objects, e.g. “pay Pike rent”, ordinarily take no article.
_ARTICLE: Final = r"(?:an?|the|its|my|our|their|each|any|all|some)"
_BARE_ITEM: Final = (
    r"(?:rent|damages|interest|compensation|royalties|fees?|rebates?|bonuses|commissions?)"
)
_PAYEE_OBJECT: Final = re.compile(
    rf"\s*(?:$|[?.!$£€]|(?:{_ARTICLE}|as\s+(?:an?|the)|{_BARE_ITEM})\b)", re.I
)


def named_payee(
    question: str, names: Mapping[str, str | None], known: str, asked_by: str | None
) -> tuple[str | None, str | None]:
    """Keep the name in a direct 'pay Pike a fee' or 'pay a fee to Pike' question."""
    body = re.split(r"\bpay\s+", question, maxsplit=1, flags=re.I)[-1]
    word = rf"(?<!\w)(?:the\s+)?(?P<name>{known or r'(?!)'}|us|me)(?!\w|['\u2019]s)"
    parties = list(re.finditer(word, body, re.I))
    if len(parties) > 1 and re.search(
        r"\b(?:and|or)\b", body[parties[0].end() : parties[-1].start()], re.I
    ):
        return None, " and ".join(p["name"] for p in parties)
    for match in parties:
        before, after = body[: match.start()], body[match.end() :]
        if (not before and _PAYEE_OBJECT.match(after)) or (
            re.search(r"\bto\s+$", before, re.I) and _AFTER_NAME.match(after)
        ):
            name = match["name"]
            party = _party(name, names, asked_by)
            return party, name if not party else None
    return None, None


def _joint(tail: str, known: str) -> str | None:
    """Ask for clarification when the question needs more than one party in a role."""
    if second := re.match(
        rf"(?:,\s*|\s+(?:and|or|and/or)\s+)(?:to\s+)?(?:the\s+)?(?:{known}|me|us)(?!\w)",
        tail,
        re.I,
    ):
        return second[0]
    return None


class Roles(NamedTuple):
    """Parties parsed before reading the command, including unresolved payment roles."""

    party: str | None
    payee: str | None
    ambiguous: str | None
    rest: str
    missed: bool = False
    paid_item: bool = False
    problem: str | None = None


# In “paid a rebate by Orla”, keep the item separate from the sender.
# A following limit or condition still belongs to the question.
_PAID_ITEM: Final = (
    rf"(?P<item>{_ARTICLE}"
    r"(?:\s+(?!(?:by|from|to|within|in|on|under|before|after|unless|when|if|and|or)\b)[\w-]+){1,6}"
    rf"|{_BARE_ITEM})\b"
)
OTHER_ACT: Final = re.compile(
    r"\b(?:for|after|before|upon|on|if|unless|about|against|from|by|regarding)\b"
    r"|\b(?:approved|billed|calculated|signed|requested|issued|performed|supplied|"
    r"certified|prepared|completed|determined|provided|earned|charged|ordered)\s*$",
    re.I,
)


def _timed_payer(tail: str, payer: str) -> tuple[str, str, str] | None:
    """Keep the sender even when a limit intervenes in “within ten days by Pike”."""
    lead = re.match(r"\s+(?:within|in|under)\s+", tail, re.I)
    if not lead or not (found := read_length(tail, at=lead.end())):
        return None
    _, (_, end) = found
    if by := re.match(rf"\s+{payer}", tail[end:], re.I):
        return by["payer"], tail[:end], by.string[by.end() :]
    return None


def passive(
    question: str, names: Mapping[str, str | None], known: str, asked_by: str | None
) -> Roles | None:
    """Read a named payee before 'owed' or a 'by ... to ...' pair in either order."""
    if not known or not _PASSIVE_PAY.search(question):
        return None
    payer = rf"by\s+(?:the\s+)?(?P<payer>{known}|us|me)(?!\w|['\u2019]s)"
    payee = rf"(?:the\s+)?(?P<payee>{known}|us|me)(?!\w)"
    subject = rf"(?:the\s+)?(?P<payee>{known}|we|I)(?!\w)"
    joint = rf"(?P<joint>\s+(?:and|or|&)\s+(?:the\s+)?(?:{known}|we|I)(?!\w))?"
    for form in (
        rf"\b(?:owed|paid|payable)\s+{payer}\s+to\s+{payee}",
        rf"\b(?:owed|paid|payable)\s+to\s+{payee}\s+{payer}",
        rf"\b(?:am|is|are|must|shall)\s+{subject}{joint}\s+(?P<negative>(?:not|never)\s+)?"
        rf"(?:be\s+)?(?:owed|paid)\b(?:\s+{_PAID_ITEM})?(?:\s+{payer})?",
        rf"\bwho\s+(?:is|must be|shall be)\s+(?:owed|paid)\s+{_PAID_ITEM}\s+{payer}",
    ):
        match = re.search(form, question, re.I)
        if not match:
            continue
        tail = question[match.end() :]
        parts = match.groupdict()
        payer_name, payee_name, item = match["payer"], parts.get("payee"), parts.get("item")
        if other := parts.get("joint"):
            return Roles(None, None, match["payee"] + other, question)
        if parts.get("negative"):
            return Roles(
                None,
                None,
                None,
                question,
                problem="Ask who must pay, or ask separately about a prohibition or nonpayment.",
            )
        limit = ""
        if item and not payer_name and (timed := _timed_payer(tail, payer)):
            payer_name, limit, tail = timed
        if other := _joint(tail, known):
            return Roles(None, None, (payer_name or payee_name or "") + other, question)
        unclear = not _AFTER_NAME.match(tail) or re.match(r"\s+by\b", tail, re.I)
        if ("item" in parts and unclear) or (
            item and (re.search(r"\bby\b", tail, re.I) or (payer_name and OTHER_ACT.search(item)))
        ):
            # “A rebate approved by Orla” does not name the payer.
            return Roles(
                None,
                None,
                None,
                question,
                problem="Specify one payment and name its payer directly after the item.",
            )
        if unclear:
            continue
        actor = _party(payer_name, names, asked_by) if payer_name else None
        recipient = _party(payee_name, names, asked_by) if payee_name else None
        ambiguous = (
            payer_name if payer_name and not actor else payee_name if not recipient else None
        )
        act = f"pay {item}" if item else ""
        rest = f"{question[: match.start()]} {act}{limit} {tail}"
        return Roles(None if ambiguous else actor, recipient, ambiguous, rest, paid_item=bool(item))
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
