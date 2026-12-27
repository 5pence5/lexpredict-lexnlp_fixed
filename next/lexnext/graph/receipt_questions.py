# SPDX-License-Identifier: MIT
"""Read a requested item separately from who gives it and who receives it."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final

from . import payment_questions
from .topics import subject
from .words import stem

# “Get out of a lease”, “get access to” and “get the deposit back”
# have their own subject. Keep recovery after a breach in the remedy search.
_GET: Final = (
    r"get(?!\s+(?:to|out|back|rid|on|off|paid|started|access\s+to|into|away|up|down|through)\b)"
    r"(?!(?:\s+[\w'\u2019-]+){1,8}\s+back\b)"
)
GET_ITEM: Final = re.compile(rf"^{_GET}\s+", re.I)
_TIME: Final = r"(?:(?:by\s+)?when|how\s+(?:soon|quickly|fast))\s+"
# A passage may use a short company name that only the graph knows.
CUE: Final = re.compile(
    rf"(?:^|,)\s*(?:{_TIME})?(?:do|does|will|can|could|may|is|are|am|must|shall)\b"
    rf"[^?;]*?\b(?:receive|{_GET})\s+",
    re.I,
)
ASKS: Final = re.compile(
    rf"^(?:{_TIME})?(?:do|does|will|can|could|may)\s+(?:the\s+)?(?:it|we|I)\s+"
    rf"(?P<verb>{_GET}|receive)\s+",
    re.I,
)
_MODAL: Final = (
    r"^\W*(?:(?:shall|must|will|may|can|should|not|never|also|each)\s+|"
    r"(?:is|are)\s+(?:entitled|permitted|required|allowed|obliged)\s+to\s+){0,4}"
)
_PAST: Final = {
    "paid": "pay",
    "sent": "send",
    "given": "give",
    "issued": "issue",
    "granted": "grant",
    "provided": "provide",
}
_TRANSFERRED: Final = "|".join(_PAST)
TRANSFER_BY: Final = re.compile(
    rf"\bbe\s+(?:{_TRANSFERRED})\b(?P<object>[^;!?]{{0,160}})(?P<by>\bby\s+(?:the\s+)?)$", re.I
)
_OTHER_ACT: Final = re.compile(
    r"\b(?:for|after|before|upon|on|if|unless|about|against|from|by|regarding)\b"
    r"|\b(?:approved|billed|calculated|signed|requested|issued|performed|supplied|"
    r"certified|prepared|completed|determined|provided|earned|charged|ordered)\s*$",
    re.I,
)
_RECEIVE: Final = re.compile(
    _MODAL + rf"(?:get|receive|(?P<passive>be\s+(?:{_TRANSFERRED})))\s+",
    re.I,
)
_NOUN: Final = re.compile(
    _MODAL + r"(?=(?:an?|the|its|their|each|every|all|written|annual|monthly|quarterly)\s+)", re.I
)
_SEND: Final = re.compile(
    r"^\W*(?:(?:shall|must|will|also|each)\s+|(?:is|are)\s+required\s+to\s+){0,3}"
    rf"(?:{payment_questions.TRANSFER}(?:\s+of)?|"
    r"pay|give|send|deliver|grant|transfer|supply|return|submit|refund|reimburse|"
    r"provide|issue|remit|release|furnish|convey|post|mail|assign|ship|award|credit)\s+",
    re.I,
)
_END: Final = re.compile(
    r"(?<!\d)[.,]|[.,](?!\d)|[;:]|\b(?:issued|submitted|sent|received|approved)(?=\s+by\b)"
    r"|\b(?:within|before|after|by|under|when|if|unless|for|at|about|concerning|"
    r"regarding|against|from|on|upon|subject\s+to|in\s+respect\s+of|worth|equal\s+to|and|or|but)\b",
    re.I,
)


def item(verb: str | None, topic: frozenset[str]) -> frozenset[str] | None:
    """Separate an explicit receipt verb from the requested object."""
    if verb in {"get", "receive"} and stem(verb) in topic:
        return topic - {stem(verb)}
    return None


def sender(
    tail: str, names: Mapping[str, str | None], known: str, asked_by: str | None = None
) -> str | None:
    """Resolve a single source. “Orla Services” need not be “Orla”."""
    found = re.match(
        rf"(?:the\s+)?({known or r'(?!)'}|us|me)(?!\w|['\u2019]s)"
        r"\s*(?:$|[.,;?!]$|(?:within|in|under|by|before|after|upon|during|on|for|at|unless|if)\b)",
        tail,
        re.I,
    )
    if not found:
        return None
    name = found[1].lower()
    return asked_by if name in {"us", "me"} else names.get(name)


def stated_sender(text: str, names: Mapping[str, str | None], known: str) -> str | None:
    """“Paid by Pike” identifies a sender. “Approved by Pike” identifies an approver."""
    receive = _RECEIVE.match(text)
    part = _END.search(text, receive.end() if receive else 0)
    if part and (
        part[0].lower() == "from"
        or (
            receive
            and receive["passive"]
            and part[0].lower() == "by"
            and not _OTHER_ACT.search(text, receive.end(), part.start())
        )
    ):
        return sender(text[part.end() :].lstrip(), names, known)
    return None


# A copy of a report supplies the report. A summary of the report
# or proof of a payment supplies a different item.
_DESCRIPTION: Final = re.compile(
    r"\b(proof|evidence|certificates?|statements?|summar(?:y|ies)|records?|lists?|"
    r"schedules?|confirmations?|reports?|acknowledg(?:e)?ments?|notices?|receipts?)\s+of\b",
    re.I,
)


def _describes(text: str, wanted: frozenset[str]) -> bool:
    # “A rebate request” and “an invoice for a rebate” do not give a rebate.
    obj = _END.split(text, 1)[0].strip()
    head = re.split(r"\s+of\s+", obj, maxsplit=1, flags=re.I)[0]
    if head != obj:
        if wanted <= subject(head):
            obj = head
        elif any(stem(ref[1]) not in wanted for ref in _DESCRIPTION.finditer(obj)):
            return False
    if not wanted <= subject(obj):
        return False
    last = re.search(r"\b([^\W\d_]+)\W*$", obj)
    return bool(last and stem(last[1]) in wanted)


def holder(text: str, kind: str, wanted: frozenset[str], *, passive_recipient: bool) -> bool:
    """Require receipt in the action itself and keep a right to charge separate."""
    start = _RECEIVE.match(text)
    if start and start["passive"] and not passive_recipient:
        return False
    if not start and kind in {"right", "permission"}:
        start = _NOUN.match(text)
        # An extracted entitlement can consist of a bare noun such as
        # “compensation” in “is entitled to compensation”.
        if not start and (noun := re.match(r"\W*(\w+)", text)) and stem(noun[1]) in wanted:
            return _describes(text, wanted)
    return bool(start and _describes(text[start.end() :], wanted))


_PAY: Final = re.compile(
    _MODAL
    + r"(?:(?:collect\s+and\s+)?(?:pay|settle|remit)\b|"
    + rf"{payment_questions.TRANSFER}(?:\s+of\b)?)\s*",
    re.I,
)
_PAY_TERMS: Final = re.compile(
    r"\s+(?:directly|in\s+(?:full|(?:(?:\d+|one|two|three|four|equal)\s+)?instal{1,2}ments?))"
    r"\s*(?=to\b|$)",
    re.I,
)
_PASSIVE: Final = re.compile(
    r"^\W*(?P<subject>[\w'\u2019&.,$£€\s-]{1,120}?)\s+(?:must|shall|may|will)\s+"
    rf"(?:not\s+)?be\s+(?P<verb>{_TRANSFERRED})\b",
    re.I,
)


def active_transfer(text: str, before_by: str) -> str:
    """Put the passive subject back into an action with a named sender."""
    if _OTHER_ACT.search(before_by):
        return ""  # “a rebate for services by Pike” need not be paid by Pike.
    passive = _PASSIVE.match(text)
    if not passive or re.search(r"\b(?:shall|must|may|will|if|unless)\b", passive["subject"], re.I):
        return ""
    verb = _PAST[passive["verb"].lower()]
    return f"{verb} {passive['subject']} {text[passive.end() :].strip()}"


def payment(
    text: str,
    recipient: str | None,
    wanted: frozenset[str],
    names: Mapping[str, str | None],
    known: str,
) -> bool:
    """Require a requested payment itself, excluding a request or receipt for one."""
    if not (start := _PAY.match(text)):
        return False
    rest = _PAY_TERMS.sub(" ", text[start.end() :])
    # Treat an invoice and a bill as equivalent here. A party can also
    # be called “Bill”, so leave the original words in the transfer.
    bills = payment_questions.BILLS
    items = (
        (wanted,) if wanted.isdisjoint(bills) else tuple(wanted - bills | {name} for name in bills)
    )
    if recipient:
        return any(_transfer(rest, recipient, obj, names, known) for obj in items)
    if not wanted:
        return True
    for number, part in enumerate(re.split(r"\s+and\s+", rest, flags=re.I)):
        if number and not (_NOUN.match(part) or (known and re.match(known, part, re.I))):
            continue
        obj = re.split(r"\s+to\b", part, maxsplit=1, flags=re.I)[0]
        if any(_describes(obj, words) for words in items):
            return True
    return False


def sends(
    text: str, recipient: str, wanted: frozenset[str], names: Mapping[str, str | None], known: str
) -> bool:
    """Check 'pay Pike a rebate' and 'pay a rebate to Pike' in the same action."""
    if not known or not (start := _SEND.match(text)):
        return False
    rest = _PAY_TERMS.sub(" ", text[start.end() :])
    if _transfer(rest, recipient, wanted, names, known):
        return True
    # A second verb can share the sender, as in “pay Pike a fee
    # and give Tor a rebate”.
    for part in re.split(r"\s+and\s+", rest, maxsplit=3, flags=re.I)[1:]:
        if (next_act := _SEND.match(part)) and _transfer(
            part[next_act.end() :], recipient, wanted, names, known
        ):
            return True
    return False


# Do not split “Pike Services a fee” after Pike. Prepositions and
# conjunctions may already belong to the object, e.g. “notice of the claim”.
_LONGER_NAME: Final = re.compile(
    r"^\s+(?:(?!(?:with|an?|the|its|their|each|all|any|of|and|or|for|to|from|by|in|at|on)\b)"
    r"[\w&.'\u2019-]+\s+){1,4}(?:(?:an?|the|its|their|each|all|any)\b|[$£€])"
    r"|^\s+(?-i:[A-Z][\w.&-]*\s+)(?:rent|damages|interest|compensation|fees?|rebates?)\b",
    re.I,
)


def _transfer(
    rest: str, recipient: str, wanted: frozenset[str], names: Mapping[str, str | None], known: str
) -> bool:
    if not known:
        return False
    # Match whole names before separating “Pike a fee and Tor a rebate”.
    # The word “and” may also be part of the name “Pike and Sons”.
    party = rf"(?:^|\band\s+|(?P<to>\bto\s+))(?:the\s+)?(?P<name>{known})(?!\w|['\u2019]s)"
    for match in re.finditer(party, rest, re.I):
        if names.get(match["name"].lower()) != recipient:
            continue
        if match["to"]:
            parts = re.split(r"\s+and\s+", rest[: match.start()], flags=re.I)
            obj = parts[-1]
            # In “pay a fee for delivery to Pike”, Pike receives a
            # delivery. A name inside that purpose cannot bind the fee.
            if (len(parts) > 1 and not _NOUN.match(obj)) or re.search(
                r"\b(?:to|for|by|after|before|upon|when|if|unless|about|against|from|on)\b",
                obj,
                re.I,
            ):
                continue
            tail = rest[match.end() :].lstrip()
            if tail and not (_END.match(tail) or re.match(r"(?:only|each|every|in)\b", tail, re.I)):
                continue
        else:
            obj = rest[match.end() :]
            if not _NOUN.match(obj) and _LONGER_NAME.match(obj):
                continue
        if not wanted or _describes(obj, wanted):
            return True
    return False
