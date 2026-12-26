# SPDX-License-Identifier: MIT
"""An injunction expressly enforcing the preceding confidentiality restrictions."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from .facts import Clause, Norm, Range

_TITLE: Final = re.compile(
    r"\s*(?:(?:(?:article|section)\s+)?(?:\d+(?:\.\d+)*|[ivxlcdm]+|\([a-z]\)|[a-z]\))"
    r"[:.]?\s+)?"
    r"(?P<title>confidentiality|(?:protection\s+of\s+)?confidential\s+information|non[\s-]?disclosure)\b",
    re.I,
)
_ENFORCE: Final = re.compile(
    r"\bthe\s+(?:foregoing|preceding|above)\s+(?:confidentiality\s+)?"
    r"(?:restrictions|obligations|covenants)\s+(?:may|can|shall|will)\s+be\s+enforced\s+"
    r"(?:by|through|with)\s+(?:an?\s+)?"
    r"(?:(?:temporary|permanent|interim|preliminary)\s+(?:(?:and|or)\s+)?){0,2}"
    r"(?:injunctive\s+relief|injunctions?)"
    r"(?:\s+without\s+(?:(?:the\s+)?necessity\s+of\s+)?posting\s+(?:a\s+)?bond)?(?=\s*(?:\.|$))",
    re.I,
)
_ACT: Final = r"(?:use|disclosure|commerciali[sz]ation|publication)"
_EVENT: Final = re.compile(
    r"\b(?:redress|prevent|restrain|remedy|upon|on|following|in\s+the\s+event\s+of)\s+"
    r"(?:(?:the|an?|any)\s+)?(?P<event>(?:(?:actual(?:\s+or\s+threatened)?|threatened)\s+)?"
    rf"unauthori[sz]ed\s+{_ACT}(?:(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+){_ACT}){{0,3}}"
    r"\s+of\s+(?:(?:the|such|any)\s+)?(?:other\s+party['\u2019]s\s+)?confidential\s+information)"
    r"(?:\s*,\s*|\s+and\s+(?:that\s+)?)$",
    re.I,
)
_QUALIFIED: Final = re.compile(
    r"\b(?:not|never|no|except|unless|if|subject\s+to|provided\s+that|limited\s+to"
    r"|waiv\w*|den(?:y|ies|ied)|disclaim\w*)\b",
    re.I,
)
_COSTS: Final = re.compile(
    r"\s*\.\s*(?:in\s+addition\s*,\s*)?"
    r"(?P<award>(?:any|each|an)\s+award\s+of\s+injunctive\s+relief\s+(?:shall|must|will)\s+"
    r"(?:include|cover)\s+(?:recovery\s+of\s+)?(?:(?:associated|related|reasonable)\s+)?"
    r"costs(?:\s+and\s+expenses)?(?:\s+\(including\s+[^.;()]{1,90}\))?)(?=\s*(?:\.|$))",
    re.I,
)
_KEEP: Final = re.compile(
    r"\s*(?:comply\s+with\s+[^.;]{1,130}?\s+and\s+)?"
    r"(?:(?:be\s+)?(?:maintain(?:ed)?|keep|kept|hold|held)\s+(?:in\s+confidence"
    r"|(?:the\s+)?confidentiality\s+of\s+[^.;]{0,80}?\binformation)"
    r"|keep\s+(?:all\s+)?confidential\s+information\s+confidential)\b",
    re.I,
)
_RESTRICTIONS: Final = (
    (
        re.compile(r"\b(?:disclosure|publication)\b", re.I),
        re.compile(r"\s*(?:disclose|publish|divulge|reveal)\b", re.I),
        re.compile(r"\b(?:disclosure|disclosed|publication)\b", re.I),
    ),
    (
        re.compile(r"\buse\b", re.I),
        re.compile(r"\s*use\b", re.I),
        re.compile(r"\bunauthori[sz]ed\s+use\b", re.I),
    ),
    (
        re.compile(r"\bcommerciali[sz]ation\b", re.I),
        re.compile(r"\s*commerciali[sz]e\b", re.I),
        re.compile(r"\bcommerciali[sz]ation\b", re.I),
    ),
)
_CARE: Final = re.compile(
    r"\s*(?:take|use|exercise)\s+(?:[\w-]+\s+){0,5}care\s+to\s+"
    r"(?:(?:prevent|avoid)\b"
    r"|ensure\b[^.;]{0,120}?\bnot\s+(?:be\s+)?disclosed)\b",
    re.I,
)
_INFORMATION: Final = re.compile(r"\bconfidential\s+information\b", re.I)
_INJUNCTION: Final = re.compile(r"\binjunctive\s+relief\b|\binjunctions?\b", re.I)
_EXPENSES: Final = re.compile(r"\bcosts\b", re.I)


@dataclass(frozen=True, slots=True)
class Grant:
    """The unauthorized act, grant of relief and optional consequence of an award."""

    event: Range
    grant: Range
    award: Range | None

    def supports(self, text: str, norm: Norm, where: Range) -> bool:
        """Confirm that the extracted action is the actual grant or award of costs."""
        if not norm.action or norm.exceptions or any(c != self.event for c in norm.conditions):
            return False
        left = max(norm.action[0], where[0])
        right = min(norm.action[1], where[1])
        if where == self.grant:
            return norm.kind in {"right", "permission"} and bool(
                _INJUNCTION.search(text, left, right)
            )
        return norm.kind == "obligation" and bool(_EXPENSES.search(text, left, right))


def grants(text: str) -> Iterator[Grant]:
    """Keep all three passages verbatim, with the costs dependent on an award."""
    for m in _ENFORCE.finditer(text):
        start = max(0, m.start() - 450)
        start = max(start, text.rfind(".", start, m.start()) + 1)
        event = _EVENT.search(text, start, m.start())
        if not event or _QUALIFIED.search(text, start, m.start()):
            continue
        costs = _COSTS.match(text, m.end())
        award = costs.span("award") if costs and not _QUALIFIED.search(costs[0]) else None
        yield Grant(event.span("event"), m.span(), award)


def title(text: str, section: Clause) -> Range | None:
    """Require a printed confidentiality heading before following 'the foregoing'."""
    match = _TITLE.match(text, section.start, min(section.start + 90, section.end))
    if match and " ".join(match["title"].lower().split()) == " ".join(
        section.heading.lower().split()
    ):
        return match.span("title")
    return None


def protects(text: str, norm: Norm, event: Range) -> bool:
    """Identify a confidentiality restriction by its action within the section."""
    if not norm.action:
        return False
    if norm.kind == "obligation" and _KEEP.match(text, *norm.action):
        return True
    if not _INFORMATION.search(text, *norm.action):
        return False
    care = norm.kind == "obligation" and _CARE.match(text, *norm.action)
    for act, ban, risk in _RESTRICTIONS:
        if not act.search(text, *event):
            continue
        if norm.kind == "prohibition" and ban.match(text, *norm.action):
            return True
        if care and risk.search(text, *norm.action):
            return True
    return False
