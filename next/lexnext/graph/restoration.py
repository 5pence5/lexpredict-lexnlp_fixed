# SPDX-License-Identifier: MIT
"""Connect repairs to the harm named in a care duty and fees to a disconnection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .facts import Norm, Range
from .who import Parties

_ITEM: Final = (
    r"(?:(?:the|any)\s+)?(?P<item>[\w-]+(?:\s+[\w-]+){0,4}?)"
    r"(?=\s*(?:$|[,.;])|\s+(?:caused|and|or)\b)"
)
_REPAIR: Final = re.compile(
    r"\s*(?:make\s+good|repair(?:\s+\(including\s+replacement\))?(?:\s+of)?"
    r"|(?:pay|bear)\s+the\s+costs?\s+of\s+(?:repairing|repair\s+of))\s+"
    rf"(?:(?:any|the|all)\s+)?(?P<harm>damage\s+to\s+{_ITEM})",
    re.I,
)
_CAUSE: Final = re.compile(
    r"\s*(?:,\s*or\s+loss\s+of\s+[^;.]{1,130}?,\s*)?caused\s+"
    r"(?:(?P<fault>(?:through|by|due\s+to)\s+(?:the\s+)?(?:fault|negligence)\s+of)|by)"
    r"\s+(?:the\s+)?",
    re.I,
)
_OWNER_END: Final = re.compile(r"(?:\(s\))?(?=\s*(?:$|[,.;]))", re.I)
_CARE: Final = re.compile(
    r"\s*(?P<care>take\s+(?:all\s+)?reasonable\s+care\s+not\s+to\s+)?"
    r"(?:(?:cause(?:\s+or\s+allow)?|allow)\s+damage\s+(?:to\s+be\s+caused\s+)?to\s+"
    rf"|damage\s+){_ITEM}",
    re.I,
)
_RECONNECT: Final = re.compile(
    r"\s*(?:(?:(?:pay|bear)\s+)?(?:the\s+)?costs?\s+of|pay\s+for)\s+"
    r"(?:reconnecting|reconnection\s+of)\s+(?:any\s+of\s+)?(?:these|those|such)\s+"
    r"(?:services|utilities)\s*\.?",
    re.I,
)
_DISCONNECT: Final = re.compile(
    r"\s*(?:disconnect|(?:(?:seek,?\s+or\s+)?allow,?\s+)?disconnection\s+of)\s+"
    r"(?:any\s+(?:of\s+the\s+)?|the\s+)(?:utility|utilities)\b(?=\s*[,.;]|\s*$)",
    re.I,
)
_LIMIT: Final = re.compile(
    r"\b(?:unless|except|subject\s+to|provided\s+that|other|another|different|waiv\w*)\b", re.I
)
_DENIAL: Final = re.compile(r"\b(?:not|no|never|without|neither)\b", re.I)
_CONSENT: Final = re.compile(r"\b(?:without|consent|permission|approval)\b", re.I)


def _item(match: re.Match[str]) -> str:
    return " ".join(match["item"].casefold().split())


@dataclass(frozen=True, slots=True)
class Restoration:
    """An express repair obligation or a charge for reconnecting 'these services'."""

    trigger: Range
    item: str = ""
    fault: bool = False

    def follows(self, text: str, source: Norm, *, local: bool) -> bool:
        """Require fault for a care duty and an adjacent prohibition for reconnection."""
        if not source.action or source.conditions or _LIMIT.search(text, *source.range):
            return False
        if not self.item:
            return bool(
                local and source.kind == "prohibition" and _DISCONNECT.match(text, *source.action)
            )
        care = _CARE.match(text, *source.action)
        if not care or source.exceptions or _item(care) != self.item:
            return False
        if care["care"]:
            return source.kind == "obligation" and self.fault
        return source.kind == "prohibition"

    def certain(self, text: str, source: Norm) -> bool:
        """Leave reconnection charges for review if disconnection can be authorised."""
        return not source.exceptions and bool(self.item or not _CONSENT.search(text, *source.range))


def read(text: str, norm: Norm, owner: str, parties: Parties) -> Restoration | None:
    """Check that the named party caused the damage it must repair."""
    if norm.kind != "obligation" or not norm.action or norm.conditions or norm.exceptions:
        return None
    repair = _REPAIR.match(text, *norm.action)
    if not repair and not _RECONNECT.fullmatch(text, *norm.action):
        return None
    if _LIMIT.search(text, *norm.range) or _DENIAL.search(text, *norm.range):
        return None
    if not repair:
        return Restoration(norm.action)
    if _item(repair) in {"it", "them", "this", "that", "these", "those"}:
        return None
    cause = _CAUSE.match(text, repair.end(), norm.action[1])
    if not cause:
        return None
    named = parties.named_in(cause.end(), norm.action[1])
    if (
        not named
        or named[0][0] != cause.end()
        or named[0][2] != owner
        or (len(named) > 1 and named[1][0] == cause.end())
    ):
        return None
    end = _OWNER_END.match(text, named[0][1], norm.action[1])
    if not end:
        return None
    return Restoration((repair.start("harm"), end.end()), _item(repair), bool(cause["fault"]))
