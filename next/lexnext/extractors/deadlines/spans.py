"""Times set by an event alone, with no amount: "during the Term", "until the Closing"."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final, Literal

from .quantities import QUANTITY
from .trigger import event_at

type SpanRelation = Literal["during", "until", "from", "after", "upon", "during_and_after"]


@dataclass(frozen=True, slots=True)
class EventSpan:
    """A time tied to an event and to no amount of time."""

    start: int
    end: int
    relation: SpanRelation
    event: tuple[int, int]
    """Position of the event or period: "the Term"."""


_LASTING: Final = (
    r"(?:(?:the|this|such|any|its|each|their|entire|full|whole|initial|then[\s-]current|current|"
    r"remaining|(?-i:[A-Z][\w-]*))\s+){0,4}(?:term|period|pendency|duration|remainder|life|continuance|existence)\b"
)
_HAPPENS: Final = (
    r"(?:(?:the|such|any|its|a|full|final|mutual|written|early|successful|effective)\s+){0,3}"
    r"(?:terminat|expir|complet|clos(?:ing|ure)|consummat|execut|signature|signing|receipt|deliver|"
    r"approv|accept|request|demand|occurrence|payment|cessation|dissolution|"
    r"commencement|notice|end\s+of|date\s+(?:of|on|when)|(?:earlier|earliest|later|latest|latter)\s+of|"
    r"(?-i:(?:[A-Z][\w-]*\s+){0,3}(?:Date|Period|Term|Closing))\b)"
)
# "on" and "at" have many other uses, so only what can hardly be anything but a time.
_ON_THIS: Final = (
    r"(?:the\s+|any\s+|such\s+|early\s+|each\s+){0,2}(?:termination|expir(?:y|ation)|completion|"
    r"drawdown|demand|closing|signature|due\s+dates?|review\s+dates?|commencement|"
    r"(?-i:(?:[A-Z][\w-]*\s+){0,3}(?:Date|Closing|Completion))\b)\b"
)
_SPAN: Final = re.compile(
    r"(?<![\w-])(?:"
    rf"(?P<whole>throughout)\s+(?={_LASTING}|(?:the\s+)?(?:[\w-]+\s+)?(?:year|month|week|day|process)\b)"
    r"|(?P<both>during)\s+(?:and|or)\s+(?:after|following)\s+"
    r"|(?P<during>during)\s+(?!which\b|that\s+time\b|such\s+time\b)"
    rf"|(?P<lasting>for)\s+(?={_LASTING})"
    r"|(?P<until>until|till)\s+(?!now\b|then\b|recently\b)(?:such\s+(?:time|date)\s+(?:as|that)\s+)?"
    rf"|(?P<from>(?:beginning|commencing|starting|effective)\s+(?:on|upon|with|from|as\s+of|at)\s+)"
    rf"|(?P<after>after|following)\s+(?={_HAPPENS})"
    rf"|(?P<upon>upon)\s+(?={_HAPPENS})"
    rf"|(?P<on>on|at)\s+(?={_ON_THIS})"
    r")",
    re.IGNORECASE,
)
_RELATION: Final[dict[str, SpanRelation]] = {
    "during": "during",
    "both": "during_and_after",
    "whole": "during",
    "lasting": "during",
    "until": "until",
    "from": "from",
    "after": "after",
    "upon": "upon",
    "on": "upon",
}
# "based upon delivery", "30 days after", "promptly upon": another reading, or found as a deadline.
_NOT_BEFORE: Final = re.compile(
    r"\b(?:based|agreed|rel(?:y|ies|ied|iance)|depend(?:s|ent|ing)?|condition(?:ed|al)|contingent|"
    r"incumbent|binding|impos(?:ed|es)|conferr?ed|reasonable|unreasonable|"
    r"days?|weeks?|months?|years?|hours?|minutes?|period|"
    r"promptly|immediately|soon|shortly|date|day|or|on)\s*$",
    re.IGNORECASE,
)


_PERIOD_ONLY: Final = re.compile(
    rf"{_LASTING}|(?:(?:normal|regular|ordinary|usual)\s+)?(?:business|working|office|opening)\s+(?:days|hours)\b",
    re.IGNORECASE,
)
# "have received at the Closing Time a certificate"
_POINT_ONLY: Final = re.compile(
    r"(?:[Tt]he\s+|[Ss]uch\s+|[Aa]ny\s+|[Ee]ach\s+)?(?:[A-Z][\w-]*\s+){0,4}(?:Date|Time|Closing)\b"
)
# What still belongs to the period: "the term of this Agreement", "the Term and any renewal".
_MORE_OF_IT: Final = re.compile(
    r"\s+(?:of|in|and|or|under|when|while|which|that|between|from|following|after|before|"
    r"commencing|beginning|starting|ending|set|specified|described|provided|covered|for\s+which|"
    r"hereof|thereof|as|(?:hours|days|months?|years?|dates?|end)\b)\b|\s*[-(\"“'\u2019]",
    re.IGNORECASE,
)


_PLUS: Final = re.compile(
    r"\s*,?\s+plus\s+(?:(?:an?\s+)?(?:further|additional|period\s+of)\s+)?", re.IGNORECASE
)


def find_spans(text: str, taken: Iterable[tuple[int, int]]) -> list[EventSpan]:
    """Return times tied to an event alone. ``taken`` holds the deadlines already found."""
    found: list[EventSpan] = []
    blocked = sorted(taken)
    cursor = 0
    reach = 0  # where the furthest deadline so far ends
    for match in _SPAN.finditer(text):
        name = match.lastgroup or "during"
        begin = match.start()
        while cursor < len(blocked) and blocked[cursor][0] <= begin:
            reach = max(reach, blocked[cursor][1])
            cursor += 1
        if begin < reach:
            continue
        if name in ("after", "upon", "from", "on") and _NOT_BEFORE.search(
            text, max(0, begin - 16), begin
        ):
            continue
        event = event_at(text, match.end())
        if event:
            lasts = name in ("during", "lasting", "whole")
            period = (_PERIOD_ONLY if lasts else _POINT_ONLY).match(text, match.end())
            if period and period.end() < event[1] and not _MORE_OF_IT.match(text, period.end()):
                event = (event[0], period.end())  # "during the Term purchase from FCC"
        if event is None or not re.search(r"[^\W_]|\[", text[event[0] : event[1]]):
            continue
        if cursor < len(blocked) and blocked[cursor][0] < event[1]:
            continue  # "during the 30 days after X" is a deadline or a lookback
        # "until the end of the grant plus 2 years"
        more = _PLUS.match(text, event[1]) if name != "during" else None
        if more and (extra := QUANTITY.match(text, more.end())):
            event = (event[0], extra.end())
        relation: SpanRelation = _RELATION[name]
        found.append(EventSpan(begin, event[1], relation, event))
        reach = max(reach, event[1])
    return found
