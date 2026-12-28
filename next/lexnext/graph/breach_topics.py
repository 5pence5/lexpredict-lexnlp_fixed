# SPDX-License-Identifier: MIT
"""Check whether a shared topic can identify the act that was not performed."""

from __future__ import annotations

import re
from typing import Final

from .words import content, stem

# “Finds a broken lock” describes an object. Preserve “has broken
# clause 4”, a broken promise and any independent failure in the sentence.
_DESCRIBES: Final = re.compile(
    r"(\b(?:a|the|any|each|such|these|those|finds?|discovers?|observes?)\s+)broken"
    r"(?=\s+[a-z])(?!(?:\s+[\w-]+){0,2}\s+(?:contracts?|agreements?|covenants?|terms?|"
    r"promises?|undertakings?|clauses?|articles?|sections?|paragraphs?|provisions?|conditions?|"
    r"requirements?|duties|duty|obligations?|rules?|laws?|warrant(?:y|ies))\b)",
    re.I,
)

# "The damage is not due to the equipment" rules out a cause. "The
# overpayment is due to a default" leaves the breached duty unnamed.
_STATUS: Final = re.compile(
    r"\b(?:is|are|was|were|has|have)\s+(?:still\s+)?not\s+(?:been\s+)?"
    r"(?:due\s+to|caused\s+by|attributable\s+to|satisfied\s+(?:that|with))\b"
    r"|\b(?:due\s+to|caused\s+by|attributable\s+to)\s+(?:an?|the|any)\s+"
    r"(?:default|breach)\s+(?:of|by)\b"
    r"|\b(?:is|are|was|were|be|been|or|and)\s+otherwise\s*[,;]?\s*$",
    re.I,
)
_REPORT: Final = re.compile(
    r"\b(?:notif(?:y|ies|ied)|inform(?:s|ed)?|confirm(?:s|ed)?"
    r"|report(?:s|ed|ing)?(?=\s+(?:an?|any|the|all|such)\s+"
    r"(?:[\w-]+\s+){0,2}?(?:breach(?:es)?|defaults?|violations?)\b)"
    r"|(?:giv(?:es?|en)|gave|provid(?:es?|ed)|issu(?:es?|ed)|serv(?:es?|ed)|sent|sends?)\b"
    r"[^.;]{0,90}?\b(?:notices?|notifications?))\b",
    re.I,
)
_NEGATIVE: Final = re.compile(
    r"(?:\b(?:fail(?:s|ed|ure|ing)?\s+(?:promptly\s+)?to|not|never|no|without)|n['\u2019]t)\s+"
    r"(?:(?:yet|been|already|duly|previously|properly|promptly|timely)\s+){0,3}$",
    re.I,
)
_BAD_NOTICE: Final = re.compile(
    r"\b(?:late|untimely|defective|insufficient)\s+(?:written\s+)?(?:notices?|notifications?)\b"
    r"|\b(?:notices?|notifications?)(?:\s+of\s+default)?\s+(?:late|after\s+the\s+deadline)\b",
    re.I,
)
_CHOICE: Final = r"(?:accept|approve|confirm|consent|authori[sz]e)"
_DECISION: Final = re.compile(
    r"\b(?:(?:do|does|did)\s+not|fail(?:s|ed|ure|ing)?\s+to)\s+"
    rf"(?:timely\s+)?({_CHOICE})\b",
    re.I,
)
_ACT: Final = re.compile(rf"\b{_CHOICE}\b", re.I)
_DECLINED: Final = re.compile(r"\bnot\s+(?:been\s+)?(?:approved|accepted|authori[sz]ed)\b", re.I)
_REVISION: Final = re.compile(r"\b(?:amended|revised|resubmitted|replacement)\b", re.I)
# "Promptly supply the records" has one adverb. Keep the verb even
# where a second word ending in -ly follows the first.
_ADVERB: Final = r"(?!(?:supply|comply|(?:re)?apply|reply|rely|fly|multiply)\b)[a-z]+ly"
_MISSED: Final = re.compile(
    r"\b(?:(?:fail(?:s|ed|ure|ing)?|refus(?:es?|ed|al)|neglect(?:s|ed)?|"
    r"omi(?:ts?|tted|ssion)|forgets?|forgot)\s+to|not|never|no\s+longer|cannot|\w+n['\u2019]t)\s+"
    rf"(?:(?:yet|been|being|be|then|{_ADVERB})\s+){{0,3}}([a-z]+)\b",
    re.I,
)
_PROMISE: Final = re.compile(r"\b(?:shall|must|will|undertakes?\s+to|agrees?\s+to)\s+", re.I)
_ACTS: Final = re.compile(rf"\s*(?:(?:also|first|{_ADVERB})\s+){{0,3}}([a-z]+)\b", re.I)
_BAN: Final = re.compile(
    r"(?:^\s*|\b(?:must|shall|may|will|can)\s+)(?:not|never)\s+|\bcannot\s+", re.I
)

# The same invoice may have separate requirements for issuing it, sending
# it to a customer, checking it and paying it. Keep common synonyms together.
_INVOICE: Final = re.compile(
    r"\s+(?:(?:an?|the|this|that|any|each|every|all|its|such|correct|valid|proper|tax|"
    r"original|monthly|quarterly|final|electronic|signed|itemi[sz]ed|revised)\s+){0,5}invoices?\b"
    r"(?!\s+(?:amounts?|balances?|numbers?|references?|copies|copy|details|reports?)\b)",
    re.I,
)
_OPERATIONS: Final = {
    word: group
    for group in (
        "send sent mail mailed transmit transmitted forward forwarded deliver delivered",
        "submit submitted present presented",
        "issue issued raise raised",
        "approve approved authorise authorised authorize authorized",
        "review reviewed check checked verify verified examine examined",
        "accept accepted",
        "dispute disputed contest contested challenge challenged",
        "refuse refused reject rejected",
        "return returned",
        "record recorded log logged",
        "file filed",
        "retain retained keep kept archive archived",
        "alter altered amend amended change changed modify modified",
        "process processed",
        "correct corrected",
    )
    for word in group.split()
}
_PAY: Final = frozenset(
    [
        "pay",
        "paid",
        "settle",
        "settled",
        "discharge",
        "discharged",
        "remit",
        "remitted",
        "repay",
        "repaid",
        "reimburse",
        "reimbursed",
    ]
)


def handles_invoice(verb: str) -> bool:
    """Read the same actions in a reported default as in a direct omission."""
    word = verb.lower()
    return word in _OPERATIONS or word in _PAY


def invoice_operation(failure: str) -> str:
    """Read a missed processing step with an invoice as its direct object."""
    if "invoice" not in failure.lower():
        return ""
    missed = _MISSED.search(failure)
    if not missed or not _INVOICE.match(failure, missed.end()):
        return ""
    return _OPERATIONS.get(missed[1].lower(), "")


def compatible_invoice(operation: str, action: str, kind: str) -> bool:
    """Exclude a different handling step or a command to pay the bill."""
    if kind == "prohibition":
        return invoice_operation(action) == operation
    modal = _PROMISE.search(action)
    head = _ACTS.match(action, modal.end() if modal else 0)
    if not head:
        return True
    verb = head[1].lower()
    if verb not in _PAY and _OPERATIONS.get(verb, operation) == operation:
        return True
    # A compound instruction can require both acts.
    return any(
        m[1].lower() in operation.split()
        for m in re.finditer(r"\band\s+([a-z]+)\b", action[head.end() :], re.I)
    )


def without_description(said: str) -> str:
    """Mask an attributive 'broken' without changing positions in the text."""
    return _DESCRIBES.sub(r"\1      ", said)


def missed_position(failure: str) -> int | None:
    """Locate the omitted verb itself, allowing forms such as "fails to promptly pay"."""
    missed = _MISSED.search(failure)
    return missed.start(1) if missed else None


def missed_act(failure: str) -> str:
    """Read the verb in phrases such as 'is not inspected' or 'fails to inspect'."""
    missed = _MISSED.search(failure)
    return stem(missed[1]) if missed else ""


def _same_verb(verb: str, head: str) -> bool:
    act = stem(head)
    # Short verbs such as "cure" and "file" keep their final e when stemmed.
    return act == verb or (act.endswith("e") and act + "d" == verb)


def forbids(verb: str, action: str) -> bool:
    """Check whether a prohibition forbids the very act that was omitted.

    The action may omit the modal. Compare its head, so that a ban on
    *failing* to send records can still match the omission.
    """
    modal = _BAN.search(action)
    head = _ACTS.match(action, modal.end() if modal else 0)
    return bool(head and _same_verb(verb, head[1]))


def same_act(verb: str, words: set[str], action: str) -> bool:
    """Require the same verb and object before preferring an exact match.

    An instruction to test the pumps after inspection mentions inspection
    but does not itself require it. A nearby instruction to inspect some
    other product is no better.
    """
    if verb not in words or len(words) < 2:
        return False
    modal = _PROMISE.search(action)
    head = _ACTS.match(action, modal.end() if modal else 0)
    if not head or not _same_verb(verb, head[1]):
        return False
    return words - {verb} <= content(action[head.end() :])


def missed_report(text: str, start: int, end: int) -> bool:
    """Keep a missing, late or defective notice as a possible failure in its own right."""
    return bool(
        _NEGATIVE.search(text, max(0, start - 160), start) or _BAD_NOTICE.search(text, start, end)
    )


def consistent(failure: str, act: str, kind: str) -> bool:
    """Reject a different decision or a report that the party already made."""
    if _STATUS.search(failure):
        return False
    if kind == "prohibition":
        return True  # Reporting something may itself be forbidden.
    decision = _DECISION.search(failure)
    if decision and decision[1].lower() not in {m[0].lower() for m in _ACT.finditer(act)}:
        return False
    declined = _DECLINED.search(failure)
    if (
        (decision or declined)
        and (revision := _REVISION.search(failure))
        and revision[0].lower() not in act.lower()
    ):
        return False
    report = _REPORT.search(failure)
    return not (
        report
        and not missed_report(failure, report.start(), len(failure))
        and (declined or _REPORT.search(act))
    )
