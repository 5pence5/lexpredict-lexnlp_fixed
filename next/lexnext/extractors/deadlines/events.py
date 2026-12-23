"""Sorting events into types, and deadlines into roles."""

from __future__ import annotations

import re
from typing import Final, Literal

type EventType = Literal[
    "receipt", "notice", "delivery", "signature", "effective_date", "termination", "expiry",
    "breach", "invoice", "period_end", "closing", "approval", "request", "payment", "filing",
    "award", "date", "earlier_reference", "choice", "period", "other",
]  # fmt: skip
type Role = Literal["performance", "notice", "cure", "survival", "lookback", "payment"]

_CHOICE: Final = re.compile(
    r"(?:the\s+)?(?:date\s+(?:that|which)\s+is\s+)?(?:the\s+)?(?:earlier|earliest|later|latest|first|sooner|soonest)"
    r"(?:\s+to\s+occur)?\s+(?:of|between)\b",
    re.IGNORECASE,
)
_REFERENCE: Final = re.compile(
    r"(?:thereafter|hereafter|afterwards?|thereof|thereto|there\s+after|(?:such|that|said)\s+\w+)$",
    re.IGNORECASE,
)
_PERIOD_END: Final = re.compile(
    r"\b(?:end|close|last\s+day|first\s+day|beginning|start|expiration|conclusion)\s+of\s+(?:\w+\s+){0,3}?"
    r"(?:(?:calendar|fiscal|contract)\s+)?(?:day|week|month|quarter|year|period)\b",
    re.IGNORECASE,
)
# The word that comes first in the text decides: "receipt of notice of breach" is a receipt.
_WORDS: Final[tuple[tuple[EventType, str], ...]] = (
    ("receipt", r"receipt|receiv\w+"),
    (
        "effective_date",
        r"effective\s+date|commencement\s+date|date\s+hereof|date\s+of\s+this\s+\w+|start\s+date",
    ),
    ("signature", r"execut(?:ion|ed|es|ing)|sign(?:ing|ed|ature|s)"),
    ("termination", r"terminat\w+|cancel\w+"),
    ("expiry", r"expir\w+|renewal|end\s+of\s+the\s+(?:\w+\s+){0,3}term"),
    ("breach", r"breach\w*|default\w*|fail\w*|violat\w+"),
    ("invoice", r"invoic\w+|bill(?:ing)?|statement"),
    ("payment", r"pa(?:y|id|yment)\w*|due\s+date"),
    ("delivery", r"deliver\w*|ship\w*|deposit\w*|mail(?:ed|ing)|sen[td]|dispatch\w*|posted"),
    ("closing", r"closing|completion|consummation"),
    ("approval", r"approv\w+|accept\w+|consent"),
    ("award", r"award|decision|judgment|ruling|referral"),
    ("filing", r"fil(?:ing|ed)|submi\w+"),
    ("request", r"request\w*|demand\w*"),
    ("notice", r"noti(?:ce|ces|fied|fies|fy|fication|fications)"),
)
_ANY: Final = re.compile(
    "|".join(rf"(?P<{name}>\b(?:{words})\b)" for name, words in _WORDS), re.IGNORECASE
)
_MONTH_DATE: Final = re.compile(
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d|\d{1,2}/\d"
)


def event_type(text: str) -> EventType:
    """Return what kind of event the words describe."""
    if _CHOICE.match(text):
        return "choice"
    if _MONTH_DATE.match(text):
        return "date"
    if _PERIOD_END.search(text[:80]):
        return "period_end"
    match = _ANY.search(text)
    if match is not None and match.lastgroup is not None:
        return match.lastgroup  # type: ignore[return-value]  # the group names are event types
    return "earlier_reference" if _REFERENCE.match(" ".join(text.split())) else "other"


_FIX: Final = r"(?:un)?(?:cur(?:e|es|ed|ing)|remed(?:y|ied|ies)|rectif\w+|correct(?:s|ed)?)"
_CURE: Final = re.compile(rf"\b{_FIX}\b", re.IGNORECASE)
_TO_CURE: Final = re.compile(
    rf"\W*(?:(?:with)?in\s+which\s+)?(?:to\s+)?(?:\w+ly\s+)?{_FIX}\b", re.IGNORECASE
)
_NOTIFY: Final = re.compile(r"\b(?:notice|notif\w+)\b", re.IGNORECASE)
_GIVES_NOTICE: Final = re.compile(
    r"\W*(?:s\s+)?(?:(?:advance|prior|written|in|the|other|party|a|or|more|days)\s+){0,5}(?:notice|notification)\b",
    re.IGNORECASE,
)
_SURVIVE: Final = re.compile(
    r"\b(?:surviv\w+|shall\s+not|will\s+not|retain|maintain|keep|preserve)\b", re.IGNORECASE
)
_PAY: Final = re.compile(
    r"\b(?:pay(?:s|ment|ments|able)?|paid|remit\w*|invoice[sd]?|reimburse\w*)\b", re.IGNORECASE
)
_LOOKS_BACK: Final = re.compile(
    r"(?:\b(?:the|any|each|such|last|previous)\s+(?:\w+\s+){0,2}|\b(?:period|term)\s+of\s+)[\[(]?\s*$",
    re.IGNORECASE,
)
_PRECEDING: Final = re.compile(
    r"(?:['\u2019]?s?\s*)(?:period\s+)?(?:immediately\s+)?(?:preceding|ending)\b", re.IGNORECASE
)
_THE_DATE: Final = re.compile(r"\b(?:date|day)\s+(?:that\s+is\s+|which\s+is\s+|falling\s+)?$")
_LAST_SENTENCE: Final = re.compile(r"[.;]\s+(?=[A-Z(])")
_NEXT_PART: Final = re.compile(
    r"[.;]\s+(?=[A-Z(\d])|,?\s+and\s+(?=(?:the\s+)?[A-Z]\w+\s+(?:shall|will|must|may)\b)"
)


def role_of(text: str, span: tuple[int, int], trigger_end: int, relation: str, limit: str) -> Role:
    """Return what a deadline is for, judged by the words around it.

    ``span`` is the position of the amount or cue.
    """
    start, end = span
    before = text[max(0, start - 200) : start]
    after = _NEXT_PART.split(text[end : end + 200])[0]
    near = _LAST_SENTENCE.split(before[-160:])[-1]
    beyond = text[max(end, trigger_end) : max(end, trigger_end) + 60]
    if _CURE.search(near) or _TO_CURE.match(after) or _TO_CURE.match(beyond):
        return "cure"
    if relation == "notice":
        return "notice"
    pays = _PAY.search(near) or _PAY.search(after[:120])
    if relation == "before":
        if _NOTIFY.search(near) or _GIVES_NOTICE.match(after):
            return "notice"
        looks_back = trigger_end < end or _LOOKS_BACK.search(before) or _PRECEDING.match(after)
        if limit != "min" and looks_back and not _THE_DATE.search(before):
            return "lookback"
        return "payment" if _PAY.search(near) else "performance"
    if limit == "exact" and (
        _SURVIVE.search(near) or re.search(r"\b(?:for|period\s+of)\s*$", before)
    ):
        return "survival"
    return "payment" if pays else "performance"
