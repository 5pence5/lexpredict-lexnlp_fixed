# SPDX-License-Identifier: MIT
"""Resolve a failure to supply work named in the promise that defines it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .facts import Norm, Range, Term

_SHORTFALL: Final = re.compile(
    r"\b(?:(?:if|when|where|in\s+the\s+event\s+that)|(?P<period>for\s+"
    r"(?:any|each|every|the)\s+(?:period|day|week|month|hour)\b[^,.;:]{0,75}?"
    r"\b(?:during|in|for)\s+which))\s+"
    r"(?P<actor>[\w-]+(?:\s+[\w-]+){0,4}?)\s+"
    r"(?:fails?\s+to(?:\s+or\s+(?:is|are)\s+unable\s+(?:for\s+any\s+reason\s+)?to)?"
    r"|(?:does|do)\s+not)\s+(?P<verb>provide|supply|deliver|perform|furnish)\b",
    re.I,
)
_LABEL: Final = re.compile(
    r"""\(\s*(?:(?:collectively|together)\s*,?\s*)?(?:the\s+)?["'\u201c\u2018]"""
    r"""(?P<name>[\w-]+(?:\s+[\w-]+){0,6})["'\u201d\u2019]\s*\)\s*[,;.]?\s*$""",
    re.I,
)
_FIRST: Final = re.compile(r"\s+(?:the\s+)?", re.I)
_NEXT: Final = re.compile(r"\s+or\s+(?:the\s+)?", re.I)
_TAIL: Final = re.compile(
    r"(?:\s+(?:(?:called\s+for|required)\s+)?under\s+this\s+(?:agreement|contract)"
    r"|\s+(?:on\s+time|when\s+due))?[\s,.;]*",
    re.I,
)
_RETURN: Final = r"(?:refund|reimburse|credit|repay|compensate)\b"
_REFUND: Final = re.compile(rf"\s*{_RETURN}", re.I)
_MAY_REFUND: Final = re.compile(rf"\s*(?:not\s+)?{_RETURN}", re.I)
_LIMIT: Final = re.compile(
    r"\b(?:except|unless|without|never|efforts?|endeavou?rs?|attempts?|try|not(?!\s+limited\b))\b",
    re.I,
)
_EXCLUSION: Final = re.compile(r"\b(?:except|excluding|unless|other\s+than)\b", re.I)
_ABOUT: Final = re.compile(
    r"\b(?:evidence|information|details|reports?|estimates?|summar(?:y|ies)|statements?"
    r"|descriptions?)\s+(?:of|on|for|concerning|about|covering|regarding|relating\s+to)\b",
    re.I,
)


def declared(text: str, source: Norm, term: Term) -> bool:
    """Require a parenthetical naming the work at the end of the promise."""
    label = _LABEL.search(text, *source.range)
    return bool(
        label
        and term.start <= label.start("name") < label.end("name") <= term.end
        and " ".join(label["name"].split()) == term.term
    )


@dataclass(frozen=True, slots=True)
class Shortfall:
    """An express failure to provide something, including any qualifying period."""

    trigger: Range
    actor: str
    verb: str
    after: int

    def names(self, text: str, uses: list[Range]) -> bool:
        """Accept direct objects like 'the Services or Repairs', excluding a report about them."""
        cursor = self.after
        for i, (start, end) in enumerate(uses):
            if not (_NEXT if i else _FIRST).fullmatch(text, cursor, start):
                return False
            cursor = end
        return bool(uses and _TAIL.fullmatch(text, cursor, self.trigger[1]))

    def wording(self, text: str) -> str:
        """Return the whole act, retaining phrases like 'a report on' before the term."""
        act = self.verb + text[self.after : self.trigger[1]]
        return " ".join(act.lower().split()).rstrip(",.;")

    def promised(self, text: str, source: Norm) -> bool:
        """Require the same act, excluding efforts and reporting duties."""
        if (
            source.kind != "obligation"
            or not source.action
            or source.conditions
            or source.exceptions
            or source.end > self.trigger[0]
            or _LIMIT.search(text, *source.range)
            or _ABOUT.search(text, *source.action)
        ):
            return False
        label = _LABEL.search(text, *source.range)
        if not label or text[source.action[1] : label.start()].strip(" \t\n\r,"):
            return False
        action = text[slice(*source.action)].lstrip().lower()
        return action.split(maxsplit=1)[:1] == [self.verb]

    def refund(self, text: str, remedy: Norm) -> bool:
        """Confirm that an affirmative refund is conditioned on this failure."""
        return bool(
            remedy.kind == "obligation"
            and remedy.action
            and not remedy.exceptions
            and _REFUND.match(text, *remedy.action)
            and not _EXCLUSION.search(text, *self.trigger)
            and not _LIMIT.search(text, remedy.start, self.trigger[0])
            and not _LIMIT.search(text, self.trigger[1], remedy.end)
        )


def shortfall(text: str, remedy: Norm) -> Shortfall | None:
    """Read a supplied condition or a trailing 'for any period during which …'."""
    if (
        len(remedy.conditions) > 1
        or not remedy.action
        or not _MAY_REFUND.match(text, *remedy.action)
    ):
        return None
    place = remedy.conditions[0] if remedy.conditions else remedy.range
    event = _SHORTFALL.search(text, *place)
    if not event:
        return None
    if remedy.conditions:
        if event.start() != place[0] or not remedy.start <= event.start() < remedy.end:
            return None
    elif not event["period"] or remedy.action[0] >= event.start():
        return None
    return Shortfall((event.start(), place[1]), event["actor"], event["verb"].lower(), event.end())
