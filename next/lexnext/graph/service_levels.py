# SPDX-License-Identifier: MIT
"""Match a failure to meet a named service level to the promise to achieve it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .facts import Norm, Range

_ITEM: Final = r"(?:\d+(?:\.\d+)*[.)]?|\(\w{1,4}\))\s+"
_FAILS: Final = (
    r"\b(?P<event>(?:if|when|where)\s+(?:(?:the\s+)?(?:level\s+of\s+)?performance\s+of\s+)?"
    r"(?P<actor>[\w-]+(?:\s+[\w-]+){0,5}?)"
    rf"(?:\s*:\s*{_ITEM}|\s+)(?:(?:is|are)\s+likely\s+to\s+or\s+)?"
    r"(?:fails?\s+to|failed\s+to|does\s+not|do\s+not)\s+(?:meet|achieve|attain)"
    r"\s+(?:(?:the|an?|any|each)\s+)?(?P<measure>(?:[\w-]+\s+){0,4}?"
    r"(?:service\s+(?:level|standard)|performance\s+(?:measure|level|indicator|target|standard)"
    r"|KPI)s?))"
)
_CAUSE: Final = re.compile(rf"\s*{_FAILS}\s*[,;]?\s*", re.I)
_LEAD: Final = re.compile(
    rf"(?:^|(?<=[.?!\n]))[ \t]*{_FAILS}"
    rf"(?:\s*;\s*or\s+{_ITEM}(?P<other>(?:(?:is|are)\s+likely\s+to\s+cause\s+or\s+)?"
    r"causes?\s+(?:a|an|any)\s+(?:[\w-]+\s+){1,4}failure\s+to\s+occur))?\s*,\s*\Z",
    re.I,
)
_RESPONSE: Final = re.compile(
    r"\s*(?:notify|inform|require|instruct|exercise|claim|deduct|retain|recover|withhold"
    r"|terminate|suspend|compensate|rectify|remedy|give\s+notice|pay|credit)\b",
    re.I,
)
_TARGET: Final = re.compile(
    r"\s*(?:(?:provide|supply|deliver|perform)\s+(?:[\w-]+\s+){0,3}"
    r"(?:services?|deliverables?|goods|products?|work)\s+to\s+)?"
    r"(?:meet|achieve|attain|maintain)(?:\s+or\s+exceed)?\s+(?:(?:the|each|any)\s+)?",
    re.I,
)
_QUALIFIED: Final = re.compile(
    r"\b(?:unless|except|other\s+than|subject\s+to|provided\s+that|not|never|efforts?|endeavou?rs?)\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class Miss:
    """The identified performer and the passages that set out the failure."""

    actor: str
    trigger: Range
    measure: Range
    conditions: tuple[Range, ...]


def missed(text: str, remedy: Norm) -> Miss | None:
    """Keep the actor before a numbered alternative and any further conditions on the remedy."""
    if (
        not remedy.action
        or remedy.kind not in {"obligation", "permission", "right"}
        or remedy.exceptions
        or not _RESPONSE.match(text, *remedy.action)
    ):
        return None
    if remedy.conditions:
        found = _CAUSE.fullmatch(text, *remedy.conditions[0])
        other = remedy.conditions[1:]
    else:
        # A list of conditions may end just before the extracted promise.
        found = _LEAD.search(text, max(0, remedy.start - 400), remedy.start)
        if not found:
            return None
        other = (found.span("other"),) if found["other"] else ()
    if not found or any(_QUALIFIED.search(text, *c) for c in other):
        return None
    # "Does not meet" is the trigger. "Shall not deduct" denies the consequence.
    if _QUALIFIED.search(text, remedy.start, min(remedy.end, found.start())) or _QUALIFIED.search(
        text, max(remedy.start, found.end()), remedy.end
    ):
        return None
    return Miss(found["actor"], found.span("event"), found.span("measure"), other)


def promised(text: str, norm: Norm, use: Range) -> bool:
    """Require an undertaking to achieve the level and exclude reporting or best efforts."""
    return bool(
        norm.kind == "obligation"
        and norm.action
        and norm.action[0] < use[0]
        and use[1] <= norm.action[1]
        and not norm.conditions
        and not norm.exceptions
        and _TARGET.fullmatch(text, norm.action[0], use[0])
        and not _QUALIFIED.search(text, *norm.range)
    )
