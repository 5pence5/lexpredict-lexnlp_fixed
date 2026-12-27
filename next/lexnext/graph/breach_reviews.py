# SPDX-License-Identifier: MIT
"""Distinguish an adverse assessment from a failure by the assessor."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from . import breach_topics
from .facts import Range, Reference
from .words import content, stem

ASSESSMENT: Final = re.compile(
    r"\b(?:is|are|was|were)\s+(?:still\s+)?not\s+satisfied\s+that\s+"
    r"(?P<party>[\w-]+(?:\s+[\w-]+){0,4}?)\s+(?:has|have|had)\s+",
    re.I,
)
REFERRAL: Final = re.compile(r"\bbe\s+referred\s+to\b", re.I)
FINDING: Final = re.compile(r"\b(?:has|have|had)\s+not\s++(?!(?:been\s+)?referred\b)", re.I)
_LINK: Final = re.compile(
    r"\s+(?:in\s+accordance\s+with|as\s+required\s+by|pursuant\s+to|under)\s+$", re.I
)
_QUALIFIED: Final = re.compile(
    r"[\d.;:]|\b(?:not|never|no|been|failed|or|unless|except|without|but|if|whether"
    r"|section|clause|article|paragraph|under|pursuant)\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class Performance:
    """The act under review, and any clause expressly requiring it."""

    act: str
    ref: Reference | None

    def matches(self, action: str) -> bool:
        """Require the verb and its object in the actual promise."""
        return breach_topics.same_act(stem(self.act.split()[0]), content(self.act), action)


def statements(text: str) -> Iterator[Range]:
    """Keep 'not satisfied that Pike has failed' from being read as an established failure."""
    for review in ASSESSMENT.finditer(text):
        stop = text.find(",", review.end())
        yield review.start(), stop if stop >= 0 else len(text)


def performance(text: str, where: Range, refs: list[Reference]) -> Performance | None:
    """Follow only a citation qualifying the act, ignoring evidence supplied to the assessor."""
    start, end = where
    ref = None
    if refs:
        if len(refs) != 1 or len(refs[0].targets) != 1:
            return None
        ref = refs[0]
        link = _LINK.search(text, start, ref.start)
        if not link or text[ref.end : end].strip(" \t\r\n:,."):
            return None
        end = link.start()
    act = text[start:end].strip(" \t\r\n:,.")
    if not act or _QUALIFIED.search(act):
        return None
    return Performance(act, ref)
