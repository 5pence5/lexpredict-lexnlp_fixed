# SPDX-License-Identifier: MIT
"""Relate the consequences of defective or overdue submissions to the required documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .facts import Norm, Range
from .who import Parties

_NAME: Final = r"[\w-]+(?:\s+[\w-]+){0,4}?"
_INVOICE: Final = r"(?:valid(?:\s+form)?|(?:properly|correctly)\s+formatted)\s+invoice"
_DOCUMENT: Final = r"(?:[\w-]+\s+){1,4}(?:pack(?:age)?|statement|certificate|schedule|report|sheet)"
_HOLDER: Final = re.compile(rf"\s*(?:\d+(?:\.\d+)*\.?\s+)?(?P<holder>{_NAME})\s*", re.I)
_REJECT: Final = re.compile(
    r"\s*(?:may|can|(?:shall\s+be|is)\s+entitled\s+to|has\s+the\s+right\s+to)\s+"
    r"(?P<verb>reject|refuse)\s+(?:any|an)\s+invoice\s+(?:received\s+from|submitted\s+by)\s+"
    rf"(?P<sender>{_NAME})\s*,?\s+(?:which|that)\s+(?P<fault>is\s+not\s+a\s+"
    rf"(?P<invoice>{_INVOICE})(?:\s+(?:with|accompanied\s+by)\s+(?:an?|the)\s+"
    rf"(?P<document>{_DOCUMENT}))?)\s*\.?",
    re.I,
)
_SEND: Final = re.compile(
    r"\s*(?:submit|deliver|provide|send|issue)\s+"
    rf"(?:(?:to\s+(?P<to>{_NAME})\s+)?(?:an?|the)\s+)?"
    rf"(?:(?P<invoice>{_INVOICE}s?)|(?P<document>{_DOCUMENT}))\b",
    re.I,
)
_TO: Final = re.compile(
    rf"\s+to\s+(?P<recipient>{_NAME})(?=\s*[,.;:]|\s+(?:for|in|on|by|within)\b|\s*$)", re.I
)
_ADDRESSED: Final = re.compile(r"\s+to\b", re.I)
_END: Final = re.compile(r"\s*(?:[.;]|$)")
_FILING: Final = r"(?P<kind>report|claim|application|invoice)s?(?:\s+forms?)?\b"
_RESULT: Final = r"(?:may|will|shall|can)\s+(?:result\s+in|lead\s+to)\s+"
_LOSS: Final = r"(?:suspension|termination|revocation|cancellation|forfeiture)"
_EFFECT: Final = (
    rf"(?:{_LOSS}(?:\s+or\s+{_LOSS})?\s+of\s+(?:(?:the|this)\s+)?"
    r"(?:lease|contract|agreement|grant|licen[cs]e)"
    r"|non[\s-]?payment\s+of\s+(?:(?:a|the)\s+)?(?:grants?|fees?|claims?)"
    r"|ineligibility\s+for\s+(?:future|further)\s+(?:leases|grants|contracts|licen[cs]es)"
    r"(?:\s+or\s+(?:legal\s+)?authori[sz]ations)?)"
)
_LATE: Final = re.compile(
    r"\s*(?P<fault>failure\s+to\s+(?:submit|file|deliver|provide)\s+"
    rf"(?:(?:the|an?|any|such)\s+)?(?:required\s+)?{_FILING}\s*,?\s+"
    r"(?:on\s+time|in\s+a\s+timely\s+(?:fashion|manner)|by\s+the\s+(?:deadline|due\s+date)))"
    rf"\s*,?\s+{_RESULT}(?P<effect>{_EFFECT}(?:\s+or\s+(?:{_RESULT})?{_EFFECT})?)"
    r"(?=\s*(?:\.|$))",
    re.I,
)
_ACTIVE: Final = re.compile(
    r"\s*(?:submit|file|deliver|provide)\s+(?:(?:an?|the|its|all|each)\s+)?"
    rf"(?:(?P<period>monthly|weekly|annual|quarterly|daily|yearly)\s+)?{_FILING}",
    re.I,
)
_PASSIVE: Final = re.compile(
    rf"\s*(?:(?:the|an?|each|all)\s+)?{_FILING}\s+"
    r"(?:must|shall)\s+be\s+(?:submitted|filed|delivered|provided)\b",
    re.I,
)
_DUE: Final = re.compile(
    r"\s+(?:(?:no\s+later\s+than|on\s+or\s+before)\s+\S"
    r"|by\s+(?:\d|(?:the\s+)?(?:due\s+)?date\b|the\s+deadline\b)"
    r"|within\s+(?:\d+|[\w-]+)\s+(?:(?:business|working)\s+)?(?:days?|weeks?|months?)\b)",
    re.I,
)
_CONTRACT_DATE: Final = re.compile(
    r"\b(?:date|deadline)\s+(?:set|provided|stated|specified)\s+(?:in|by|under)\s+"
    r"(?:the|this)\s+(?:agreement|lease|contract)\b",
    re.I,
)
_QUALIFIES: Final = re.compile(
    r"\b(?:not|no|never|unless|except|subject\s+to|provided\s+that)\b[^.;]{0,70}$",
    re.I,
)
_OUTCOME: Final = re.compile(rf"\b(?:{_LOSS}|non[\s-]?payment|ineligibility)\b", re.I)


def _normalized(value: str) -> str:
    return " ".join(value.lower().split())


@dataclass(frozen=True, slots=True)
class Rejection:
    """The sender and the specific defect for which an invoice can be refused."""

    holder: Range
    sender: Range
    fault: Range
    invoice: Range
    document: Range | None

    def requires(
        self, text: str, norm: Norm, holder: str, parties: Parties
    ) -> tuple[Range, Range] | None:
        """Match the required form or the named enclosure, excluding later resubmission."""
        if norm.kind != "obligation" or not norm.action:
            return None
        action = _SEND.match(text, *norm.action)
        if not action:
            return None
        recipient = action["to"]
        if _ADDRESSED.match(text, action.end(), norm.action[1]):
            after = _TO.match(text, action.end(), norm.action[1])
            if not after or recipient:
                return None
            recipient = after["recipient"]
        if recipient and parties.lookup(recipient) != holder:
            return None
        if action["invoice"]:
            return self.invoice, action.span("invoice")
        if self.document and _normalized(text[slice(*self.document)]) == _normalized(
            action["document"]
        ):
            return self.document, action.span("document")
        return None


def rejection(text: str, norm: Norm) -> Rejection | None:
    """Require both the named sender and a complete grant to reject the invoice."""
    if norm.kind not in {"permission", "right"} or not norm.action or not norm.bearer:
        return None
    if norm.exceptions or norm.conditions or not _END.match(text, norm.end):
        return None
    holder = _HOLDER.fullmatch(text, norm.start, norm.bearer[1])
    result = _REJECT.fullmatch(text, norm.bearer[1], norm.end)
    if not holder or not result or result.start("verb") != norm.action[0]:
        return None
    if result.end("fault") > norm.action[1]:
        return None
    return Rejection(
        holder.span("holder"),
        result.span("sender"),
        result.span("fault"),
        result.span("invoice"),
        result.span("document") if result["document"] else None,
    )


@dataclass(frozen=True, slots=True)
class LateFiling:
    """A missed filing deadline and the result expressly attached to it."""

    fault: Range
    kind: str

    def submission(self, text: str, norm: Norm, *, local: bool) -> Range | None:
        """Require a filing deadline, or an immediately preceding periodic report."""
        if norm.kind != "obligation" or not norm.action or norm.exceptions:
            return None
        end = min(norm.end, self.fault[0])  # flattened text can run into the next sentence
        active = _ACTIVE.match(text, norm.action[0], min(norm.action[1], end))
        sent = active or _PASSIVE.match(text, norm.start, end)
        if not sent or sent["kind"].lower() != self.kind:
            return None
        if _DUE.match(text, sent.end(), end) and (
            local or _CONTRACT_DATE.search(text, sent.end(), end)
        ):
            return sent.start(), end
        if local and active and active["period"]:
            gap = text[end : self.fault[0]]
            if not gap.strip(" \r\n\t.;"):
                return sent.span()
        return None


def late_filing(text: str, norm: Norm) -> LateFiling | None:
    """Recognize a positive consequence even when only one of several outcomes was tagged."""
    if norm.exceptions or norm.kind == "prohibition" or not norm.action:
        return None
    failure = _LATE.match(text, norm.start)
    if not failure or failure.start("effect") >= norm.end:
        return None
    if _QUALIFIES.search(text, max(0, norm.start - 85), norm.start):
        return None
    if any(c != failure.span("fault") for c in norm.conditions):
        return None
    start = max(norm.action[0], failure.start("effect"))
    end = min(norm.action[1], failure.end("effect"))
    if not _OUTCOME.search(text, start, end):
        return None
    return LateFiling(failure.span("fault"), failure["kind"].lower())
