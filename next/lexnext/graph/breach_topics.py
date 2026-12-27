# SPDX-License-Identifier: MIT
"""Check whether a shared topic can identify the act that was not performed."""

from __future__ import annotations

import re
from typing import Final

from .words import content, stem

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
_MISSED: Final = re.compile(
    r"\b(?:fail(?:s|ed|ure|ing)?\s+to|not|never|no\s+longer)\s+"
    r"(?:(?:yet|been|being|be|then|duly|[a-z]+ly)\s+){0,3}([a-z]+)\b",
    re.I,
)
_PROMISE: Final = re.compile(r"\b(?:shall|must|will|undertakes?\s+to|agrees?\s+to)\s+", re.I)
_ACTS: Final = re.compile(r"\s*(?:(?:also|first|[a-z]+ly)\s+){0,3}([a-z]+)\b", re.I)


def missed_act(failure: str) -> str:
    """Read the verb in phrases such as 'is not inspected' or 'fails to inspect'."""
    missed = _MISSED.search(failure)
    return stem(missed[1]) if missed else ""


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
    if not head:
        return False
    act = stem(head[1])
    # Short verbs such as "cure" and "file" keep their final e when stemmed.
    if act != verb and not (act.endswith("e") and act + "d" == verb):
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
