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
_DECISION: Final = re.compile(
    r"\s*(?:(?P<allow>grant|approve|accept|process|pay)|reject|refuse|deny|decline)\s+"
    r"(?:an?|the|any|your|its)\s+(?:[\w-]+\s+){0,2}(?:application|claim|request)\b",
    re.I,
)
_MODAL: Final = re.compile(r"\s*(may|can|will|must|shall)\s+(?:(not)\s+)?", re.I)
_IF: Final = re.compile(r"\s*,?\s*(?:if|where|when)\s*:?\s*(?:\([\da-z]+\)\s*)?", re.I)
_MISSED: Final = re.compile(
    rf"(?P<sender>{_NAME})\s+(?:(?:(?:has|have|had)\s+)?(?:not\s+)?fail(?:s|ed)?\s+to"
    r"|(?:does|do|did)\s+not)\s+",
    re.I,
)
_SUBMIT: Final = re.compile(
    rf"\s*(?:submit|provide|send|deliver|file)\s+(?:(?:to\s+)?(?P<to>{_NAME})\s+(?:with\s+)?)??"
    r"(?:an?|the|its|your)\s+"
    r"(?P<document>(?:(?!(?:of|to|for|with|and|or|the|an?)\b)[\w-]+\s+){1,4}?"
    r"(?:plan|form|report|certificate|statement|schedule|declaration|checklist))\b",
    re.I,
)
_SENT_TO: Final = re.compile(
    rf"\s+(?:to|with)\s+(?P<to>{_NAME})(?=\s*(?:$|[.;,]|\b(?:within|before|by)\b))", re.I
)
_DETAIL: Final = re.compile(
    r"\s*(?:[.;,(]?\s*$|(?:setting\s+out|which|that|showing|detailing|listing|"
    r"including|containing|specifying|describing|by|within|before)\b)",
    re.I,
)
_LIMIT: Final = re.compile(
    r"\b(?:unless|except|subject\s+to|provided\s+that|waiv\w*|another|different|separate)\b", re.I
)
_TIME: Final = re.compile(r"\b(?:within|before|by)\b.*", re.I | re.S)
_LATER: Final = re.compile(r";\s*or\s+\([\da-z]+\)\s*$", re.I)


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


def _addressed(item: re.Match[str], holder: str, parties: Parties, *, required: bool) -> bool:
    """Match an explicit recipient on either side of the document title."""
    recipient, start = item["to"], item.end()
    if after := _SENT_TO.match(item.string, start, item.endpos):
        if recipient:
            return False
        recipient, start = after["to"], after.end()
    if not _DETAIL.match(item.string, start, item.endpos):
        return False
    return parties.lookup(recipient) == holder if recipient else not required


def _deadline(text: str, start: int, end: int) -> str:
    due = _TIME.search(text, start, end)
    return _normalized(due[0]).rstrip(",.;") if due else ""


@dataclass(frozen=True, slots=True)
class Decision:
    """A refusal for a missing document. Keep ambiguous cases out of word matching."""

    fault: Range
    sender: str | None
    document: str
    deadline: str

    def requires(self, text: str, norm: Norm, holder: str, parties: Parties) -> bool:
        """Check for a duty to send this document to the decision maker."""
        if norm.kind != "obligation" or not norm.action or norm.exceptions or norm.conditions:
            return False
        item = _SUBMIT.match(text, *norm.action)
        return bool(
            item
            and _normalized(item["document"]) == self.document
            and (not self.deadline or self.deadline == _deadline(text, item.end(), norm.end))
            and not _LIMIT.search(text, *norm.range)
            and not _QUALIFIES.search(text, norm.start, norm.action[0])
            and _addressed(item, holder, parties, required=True)
        )


def decision(text: str, norm: Norm, holder: str, parties: Parties) -> Decision | None:
    """Read a refusal, including 'will not grant an application where (a) ...'."""
    if not norm.action or not norm.bearer or not norm.conditions:
        return None
    act = _DECISION.match(text, *norm.action)
    if not act:
        return None
    fault = min(norm.conditions)
    if fault[1] <= norm.bearer[0]:
        if text[fault[1] : norm.bearer[0]].strip(" \t\n\r,"):
            return None
        condition = _IF.match(text, *fault)
    else:
        condition = _IF.match(text, norm.action[1], fault[1])
    if not condition or condition.end() < fault[0]:
        return None
    missed = _MISSED.match(text, condition.end(), fault[1])
    if not missed or not (item := _SUBMIT.match(text, missed.end(), fault[1])):
        return None
    modal = _MODAL.fullmatch(text, norm.bearer[1], norm.action[0])
    sender = parties.lookup(missed["sender"])
    # An exception expressly attached to a later list item need not
    # disqualify the first. Leave all other exclusions unresolved.
    excluded = any(
        not any(
            other[0] > fault[1]
            and 0 <= start - other[1] <= 2
            and _LATER.search(text, fault[1], other[0])
            for other in norm.conditions
        )
        for start, _ in norm.exceptions
    )
    if (
        not modal
        or bool(modal[2]) != bool(act["allow"])
        or bool(modal[2]) != (norm.kind in {"prohibition", "exemption"})
        or (modal[2] and modal[1].lower() in {"may", "can"})
        or not holder
        or sender == holder
        or excluded
        or _LIMIT.search(text, norm.start, max(fault[1], norm.end))
        or not _addressed(item, holder, parties, required=False)
        or re.search(r"\bnot\s+fail", missed[0], re.I)
    ):
        sender = None
    return Decision(
        fault, sender, _normalized(item["document"]), _deadline(text, item.end(), fault[1])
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
