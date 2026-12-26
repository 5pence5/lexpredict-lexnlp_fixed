# SPDX-License-Identifier: MIT
"""Relate a rejection of a defective submission to the required documents."""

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
