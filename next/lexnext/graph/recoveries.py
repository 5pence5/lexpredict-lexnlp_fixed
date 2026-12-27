# SPDX-License-Identifier: MIT
"""Match grant recovery to a missed information deadline or denial of access."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .facts import Norm, Range
from .who import Parties

_NAME: Final = r"(?:(?:the|an?|another)\s+)?[\w-]+"
_FUND: Final = re.compile(r"\b(?:grant|funds|award|advance|financial\s+assistance)\b", re.I)
_HEAD: Final = re.compile(
    r"\b(?:may|can|shall|will)\s+(?:(?:not|never)\s+)?(?P<act>be\s+recovered)"
    r"(?:\s+on\s+demand)?\s*,?\s*(?:where|if|when)\b",
    re.I,
)
_LIMIT: Final = re.compile(
    r"\b(?:not|never|no|unless|except|subject\s+to|provided\s+that|waiv\w*|another|different)\b",
    re.I,
)
_OWNER: Final = (
    rf"\b(?P<owner>{_NAME})\s+(?:(?:and(?:/or)?|or)\s+"
    r"(?:(?:its|his|her|their)\s+)?representative\s+)?"
    r"(?:(?:has|have|had)\s+)?(?:(?:not|never)\s+)?fail(?:ed|s)?"
)
_DUE: Final = (
    r"within\s+the\s+(?:period|time)\s+(?:specified|set|fixed)\s+"
    rf"by\s+(?P<setter>{_NAME})\b"
)
_SUPPLY: Final = (
    r"(?:supply|provide|submit|deliver)\s+(?:(?:all|any|the)\s+)?"
    rf"information\s+requested\s+by\s+(?P<requester>{_NAME})\b"
)
_EARLY: Final = re.compile(rf"{_OWNER},?\s+{_DUE},?\s+to\s+{_SUPPLY}", re.I)
_LATE: Final = re.compile(rf"{_OWNER}\s+to\s+{_SUPPLY},?\s+{_DUE}", re.I)
_RESPONSE: Final = re.compile(rf"\s*{_SUPPLY},?\s+{_DUE}\s*\.?", re.I)
_DEADLINE: Final = re.compile(
    r"\s*(?:meet|comply\s+with)\s+(?:(?:all|the|any)\s+)?deadlines?\s+"
    rf"(?:(?:that\s+)?(?P<active>{_NAME})\s+sets?|set\s+by\s+(?P<passive>{_NAME}))"
    r"\s+for\s+(?:(?:all|the|any)\s+)?requests?\s+for\s+information\b",
    re.I,
)
_PLACE: Final = r"(?P<place>(?:project\s+)?site|premises|facility|records|documents)"
_DENIED: Final = re.compile(
    rf"\baccess\s+to\s+(?:(?:the|any)\s+)?{_PLACE}"
    r"(?P<also>\s+or\s+(?:(?:any|the)\s+)?(?:records|documents))?\s+"
    r"(?:(?:has|have|had)\s+(?:not\s+)?been|(?:is|was)(?:\s+not)?)\s+"
    r"(?:denied|refused)\s+to\s+"
    r"(?P<staff>(?:personnel|officials|inspectors)\s+authori[sz]ed\s+by\s+)?"
    rf"(?P<recipient>{_NAME})\b"
    r"(?P<others>\s+or\s+persons\s+referred\s+to\s+(?:at|in)\s+(?:clause\s+)?\d+(?:\.\d+)*)?",
    re.I,
)
_ENTER: Final = re.compile(
    rf"\s*(?:grant|give|allow|provide)\s+(?P<recipient>{_NAME})\s+(?:with\s+)?"
    rf"access\s+to\s+(?:(?:the|any)\s+)?{_PLACE}\s*\.?",
    re.I,
)
_INSPECT: Final = re.compile(
    r"\s*(?:allow|permit)\s+(?:representatives|officials|inspectors)\s+(?:of|from)\s+"
    r"[^;.]{1,180}\s+to\s+inspect\s+the\s+(?P<place>project|site|premises|facility)\s*\.?",
    re.I,
)
_BOOKS: Final = re.compile(
    r"\s*provide\s+them\s+with\s+(?:information\s+(?:and(?:/or)?|or)\s+)?"
    r"access\s+to\s+(?:(?:the|original)\s+){0,2}(?:documentation|records|documents)\b",
    re.I,
)
_NEXT: Final = re.compile(r"\s*[.;]?\s*(?:on\s+request\s*,?\s*)?", re.I)
_LEAD: Final = re.compile(r"\s*:?\s*(?:\([\da-z]+\)\s*)?", re.I)
_NEXT_GROUND: Final = re.compile(r"(?:[ \t]*\n|\s+there\s+(?:is|has|are)\b)", re.I)
_END: Final = re.compile(r"[\s.,;]*")
_REPORT: Final = re.compile(
    r"\b(?:reports?|claims?|alleges?|suspects?|believes?|not)\b[^;.\n]{0,70}$", re.I
)


@dataclass(frozen=True, slots=True)
class Request:
    """Failure to meet the deadline set by the party requesting information."""

    trigger: Range
    owner: str | None
    requester: str | None
    clear: bool

    def requires(self, text: str, norm: Norm, parties: Parties) -> bool | None:
        """Keep 'we set' tentative when the contract has not resolved that pronoun."""
        if (
            norm.kind != "obligation"
            or not norm.action
            or norm.conditions
            or norm.exceptions
            or _LIMIT.search(text, *norm.range)
        ):
            return None
        if duty := _DEADLINE.match(text, *norm.action):
            named = duty["active"] or duty["passive"]
            actor = parties.lookup(named)
            if actor == self.requester and actor:
                return self.clear
            if not actor and named.lower() == "we":
                return False
        # The timing can sit outside the action but inside the same quotation.
        if (
            (duty := _RESPONSE.fullmatch(text, norm.action[0], norm.end))
            and self.requester
            and self.requester
            == parties.lookup(duty["requester"])
            == parties.lookup(duty["setter"])
        ):
            return self.clear
        return None


@dataclass(frozen=True, slots=True)
class Access:
    """An identified recipient or authorised staff who lacked access."""

    trigger: Range
    place: str
    recipient: str | None
    delegated: bool
    records: bool
    alternatives: bool
    clear: bool

    def requires(self, text: str, norm: Norm, parties: Parties) -> bool:
        """Require explicit access to this place for the same named person."""
        if self.delegated or not self.recipient or not norm.action or norm.conditions:
            return False
        entry = _ENTER.fullmatch(text, *norm.action)
        return bool(
            entry
            and entry["place"].lower() == self.place
            and parties.lookup(entry["recipient"]) == self.recipient
            and not _LIMIT.search(text, *norm.range)
        )

    def pair(self, text: str, prior: Norm, other: Norm, parties: Parties) -> bool:
        """Check adjacent inspection and record access promised to one group."""
        if (
            not self.delegated
            or not self.records
            or not prior.action
            or not other.action
            or prior.conditions
            or any(text[slice(*c)].lower().strip() != "on request" for c in other.conditions)
            or not _NEXT.fullmatch(text, prior.end, other.start)
            or not _BOOKS.match(text, *other.action)
            or _LIMIT.search(text, prior.start, other.end)
        ):
            return False
        visit = _INSPECT.fullmatch(text, *prior.action)
        if not visit or visit["place"].lower() != self.place.removesuffix(" site"):
            return False
        inspectors = {p for _, _, p in parties.named_in(*prior.action)}
        return bool(inspectors) and (self.alternatives or self.recipient in inspectors)


def _ground(text: str, start: int, stop: int, case: re.Match[str]) -> bool | None:
    """Allow run-on list items only as suggestions. Reject a partial party name."""
    first = _LEAD.fullmatch(text, start, case.start())
    last = _END.fullmatch(text, case.end(), stop)
    if _LIMIT.search(text, case.start(), case.end()):
        return None
    if first and last:
        return True
    if (
        not text[start:stop].lstrip().startswith(":")
        or (not last and not _NEXT_GROUND.match(text, case.end(), stop))
        or _REPORT.search(text, max(start, case.start() - 70), case.start())
    ):
        return None
    return False


def read(text: str, norm: Norm, parties: Parties, end: int) -> list[Request | Access]:
    """Read listed grounds for recovery and an interrupted 'failed, within ..., to'."""
    if not norm.action or text[norm.action[0] : norm.action[0] + 2].lower() != "be":
        return []
    head = _HEAD.search(text, norm.start, norm.end)
    if (
        not head
        or head.start("act") != norm.action[0]
        or not _FUND.search(text, norm.start, head.start())
    ):
        return []
    allowed = (
        norm.kind in {"permission", "right"}
        and not norm.exceptions
        and not _LIMIT.search(text, norm.start, head.end())
    )
    # Plain extraction may stop after the first comma in "failed, within
    # the period specified by Orla, to supply ...". Never cross a sentence.
    last = norm.end
    if text[norm.end : end].lstrip().startswith(","):
        last = end
    areas = [(head.end(), last), *(c for c in norm.conditions if c[0] >= last)]
    results: list[Request | Access] = []
    for start, stop in areas:
        for pattern in (_EARLY, _LATE, _DENIED):
            for case in pattern.finditer(text, start, stop):
                clear = _ground(text, start, stop, case) if allowed else None
                if pattern is _DENIED:
                    results.append(
                        Access(
                            case.span(),
                            case["place"].lower() if clear is not None else "",
                            parties.lookup(case["recipient"]),
                            bool(case["staff"]),
                            bool(case["also"]),
                            bool(case["others"]),
                            bool(clear),
                        )
                    )
                    continue
                owner = parties.lookup(case["owner"])
                requester = parties.lookup(case["requester"])
                if (
                    clear is None
                    or owner == requester
                    or (
                        not requester
                        and case["requester"].lower() not in {"the grantor", "grantor"}
                    )
                    or case["setter"].casefold() != case["requester"].casefold()
                ):
                    owner = None
                results.append(Request(case.span(), owner, requester, bool(clear)))
    return results
