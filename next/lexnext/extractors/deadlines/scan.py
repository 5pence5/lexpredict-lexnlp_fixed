"""Tying each period to the event it is measured from.

The scan works clause by clause around each amount of time. It looks at the
words just before it ("no later than"), the words just after it ("following"),
and then reads how far the event goes ("receipt of written notice from the
Licensor"). When nothing after the amount names an event, it looks back in the
sentence: "Upon receipt of notice, the Licensee shall have 10 days to cure".
"""

# ruff: noqa: RUF001  # contracts use curly quotes
from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass, replace
from decimal import Decimal
from operator import attrgetter
from typing import Final, Literal

from lexnext.scanning import Scanner

from .dates import DateMention, RecurringMention, find_dates, find_recurring
from .quantities import COUNT, NTH, RESTATED, Quantity, bounded, find_quantities, read_count
from .stated_time import CLOCK_AFTER, CLOCK_ON, clock_end
from .trigger import ABBREVIATIONS, ACTIONS, event_at, event_end, trim

type Relation = Literal["after", "before", "notice", "by"]
type Limit = Literal["max", "min", "exact", "range", "prompt"]

_BEFORE_CHARS: Final = 600


@dataclass(frozen=True, slots=True)
class Link:
    """How a period or cue is tied to an event."""

    relation: Relation
    limit: Limit
    trigger: tuple[int, int] | None
    """Position of the event, or ``None`` when the text leaves it unsaid."""
    rule: str
    inclusive: bool = False
    """Whether the event's own day counts: "from and including", "beginning on"."""
    bounds: tuple[DateMention, DateMention] | None = None
    """Both written dates of a period such as "12 weeks from 1 April to 24 June"."""
    clock: tuple[int, int] | None = None
    """The time of day, including any written time zone, in a fixed deadline."""


@dataclass(frozen=True, slots=True)
class PeriodItem:
    """An amount of time, and what it is measured from if anything."""

    quantity: Quantity
    link: Link | None


@dataclass(frozen=True, slots=True)
class CueItem:
    """A deadline without an amount: "promptly after X", "no later than X"."""

    start: int
    end: int
    link: Link


@dataclass(frozen=True, slots=True)
class TimeScan:
    """Everything about time in one text."""

    periods: tuple[PeriodItem, ...]
    cues: tuple[CueItem, ...]
    dates: tuple[DateMention, ...]
    recurring: tuple[RecurringMention, ...]


# ---------------------------------------------------------------- words around an amount

_FILLER: Final = (
    r"(?:['’]\s*s?|s?['’])?(?:\s+(?:period|time|time\s+period|term|window))?(?:\s+or\s+(?:more|less|longer|sooner))?"
    r"(?:\s*\((?!\s*(?:[a-z]|[ivx]+|\d)\s*\))[^()]{0,80}(?:\([^()]{0,20}\)[^()]{0,80}){0,2}\))?\s*,?\s*(?:\(?or\s+(?:more|less|such\s+(?:longer|shorter|other)\s+"
    r"(?:period|time)[^,.;]{0,60}?)\)?\s*,?\s+)?"
)
_CONNECT: Final = re.compile(
    _FILLER + r"(?:"
    r"(?P<there>(?:immediately\s+)?thereafter|hereafter|afterwards?|there\s+after)\b"
    r"|(?P<elapsed>(?:(?:shall\s+|will\s+)?(?:have|has|had)\s+)?(?:elapsed|passed|expired|lapsed)\s+(?:since|from|after|following)\b\s*)"
    r"|(?P<late>(?:past\s+due|overdue|delinquent|in\s+arrears|late|old)\b)"
    r"|(?P<before>(?:immediately\s+|next\s+)?(?:prior\s+to|before|preceding|in\s+advance\s+of|ahead\s+of|previous\s+to)\s+|(?:period\s+)?(?:immediately\s+)?ending\s+(?:on\s+|upon\s+|with\s+|at\s+)?(?:and\s+including\s+)?)"
    r"|(?P<advance>(?:in\s+advance|beforehand|prior\s+(?=thereto)|in\s+advance\s+(?=thereof)|before\s*(?=hand))\b)"
    r"|(?P<after>(?:(?:immediately|next|calculated|measured|counted|running|counting)\s+)?(?:after|following|from\s+and\s+after|from|since|upon|subsequent\s+to|as\s+from|as\s+of)(?:\s+|\s*,\s*(?=and\s+incl))(?:\(?and\s+including\)?\s*,?\s+)?(?:(?=prior))?"
    r"|(?:period\s+)?(?:beginning|commencing|starting|that\s+(?:begins|commences|starts)|to\s+commence|to\s+begin|begins|commences)\s+(?:on\s+|upon\s+|with\s+|from\s+|as\s+of\s+|immediately\s+(?:after|following|upon)\s+|after\s+|at\s+)?(?:and\s+including\s+)?)"
    r"|(?P<anniversary>anniversar(?:y|ies)\s+(?:date\s+)?(?:of|after|following|from)\s+)"
    r"|(?P<of>of\s+)"
    r")",
    re.IGNORECASE,
)
_INCLUSIVE: Final = re.compile(
    r"\bincluding\b|(?:beginning|commencing|starting|begins?|commences?|starts|ending)\s+(?:(?:on|upon|with|from|as\s+of|at)\s+)?$",
    re.IGNORECASE,
)
_NOTICE: Final = re.compile(
    r"(?:\s*['’]\s*s?|s['’])?\s*,?\s*(?:or\s+(?:more|less)\s+)?(?P<noun>(?:(?:prior|advance|advanced|written|previous|formal|express|irrevocable|further|"
    r"and|or|electronic|additional|actual|oral|reasonable|in|a|,|the|other|party|by|email|preliminary)\s+){0,6}"
    r"(?:notices?|notifications?|warning)\b)",
    re.IGNORECASE,
)
_NOTICE_OF_EVENT: Final = re.compile(
    r"\b(?:at\s+least\s+)?(?:prior\s+to|before|in\s+advance\s+of|preceding)\s+", re.IGNORECASE
)

_MAX: Final = (
    r"within|in(?!\s+the\b)|no\s+later\s+than|not\s+(?:be\s+)?later\s+than|no\s+more\s+than|not\s+more\s+than|not\s+(?:to\s+)?exceed(?:ing)?|"
    r"(?:up|out)\s+to|at\s+most|less\s+than|fewer\s+than|under|on\s+or\s+(?:before|prior\s+to)(?:\s+(?:the|that))?|by(?:\s+the)?|not\s+longer\s+than|"
    r"no\s+longer\s+than|no\s+greater\s+than|not\s+greater\s+than|maximum\s+of|prior\s+to\s+the\s+expir(?:ation|y)\s+of|later\s+than"
)
_MIN: Final = (
    r"at\s+least|not?\s+less\s+than|not?\s+fewer\s+than|(?:a\s+)?minimum\s+of|(?:a\s+)?minimum|(?:not?\s+)?earlier\s+than|"
    r"(?:not?\s+)?sooner\s+than|more\s+than|greater\s+than|in\s+excess\s+of|exceed(?:s|ing)?|longer\s+than|not\s+(?:be\s+)?less\s+than"
)
_CUE_GAP: Final = (
    r"(?:\s+(?:-{2,}|_{2,}|\([a-z]\)|the|a|an|any|each|such|full|initial|further|additional|period|periods|of|date|which|that|is|about|"
    r"approximately|or|on|falling|occurring|commercially|reasonable|first|day))*\s*[\[(]?\s*$"
)
_CUE_MAX: Final = re.compile(rf"\b(?:{_MAX}){_CUE_GAP}", re.IGNORECASE)
_CUE_MIN: Final = re.compile(rf"\b(?:{_MIN}){_CUE_GAP}", re.IGNORECASE)
_BOUND: Final = (
    r"(?:at\s+(?:least|most)|(?:a\s+)?(?:minimum|maximum)\s+of|up\s+to|"
    r"(?:not\s+)?(?:under|in\s+excess\s+of)|"
    r"(?:not?\s+)?(?:more|less|fewer|greater|longer|earlier|later|sooner)\s+than)"
)
_TWO_SIDED: Final = re.compile(
    rf"\b(?:between\s+)?(?P<left>{_BOUND})\s+(?P<first>{COUNT}{RESTATED}|an?)(?:[\s-]{{1,3}}(?P<same>(?:\w+\s+){{0,2}}(?:second|minute|hour|day|week|month|quarter|year)s?))?"
    rf"['’]?\s*[,(]?\s*(?P<join>and|nor|or|but)\s+(?:in\s+no\s+event\s+|in\s+any\s+event\s+)?(?P<right>{_BOUND})\s+$",
    re.IGNORECASE,
)
_EXCLUSIVE: Final = re.compile(
    r"(?:(?:more|greater|longer|less|fewer|earlier|later|sooner)\s+than|under|in\s+excess\s+of)\b",
    re.IGNORECASE,
)
_STRICT_LENGTH: Final = re.compile(
    r"\b(?:(?P<lower>(?:more|greater|longer)\s+than|in\s+excess\s+of)|(?:less|fewer)\s+than|under)\s+$",
    re.IGNORECASE,
)
_STRICT_DATE: Final = re.compile(
    r"\b(?:(?P<negative>no|not(?:\s+be)?)\s+)?(?P<which>earlier|sooner|later)\s+than\s+$",
    re.IGNORECASE,
)
_NEGATED: Final = re.compile(
    r"\b(?:in\s+no\s+(?:event|case)|not|never|cannot|no\s+\w+)\b(?!.*\b(?:if|unless|where|when|until|provided)\b)[^.;]*$",
    re.IGNORECASE | re.DOTALL,
)
_FLIPS: Final = re.compile(
    r"(?P<over>more|greater|longer|in\s+excess|exceed)|(?P<under>(?:less|fewer)\s+than|under\b)",
    re.IGNORECASE,
)
_CLOCK: Final = (
    r"(?:(?:\d{1,2}(?:[:.]\d\d)?\s*(?:[ap]\.?\s?m\b\.?|noon|midnight)|\d{1,2}[:.]\d\d|noon|midnight|"
    r"(?:the\s+)?(?:close|end)\s+of\s+(?:business|trading))(?:\s*,)?(?:\s+(?:[A-Z][\w.]*\s+){1,4}time)?"
    r"(?:\s*\([^()]{0,40}\))?\s*,?\s+(?:on\s+|of\s+)?)"
)
_AT_A_TIME: Final = re.compile(
    rf"(?<=\s){_CLOCK}(?P<rest>(?:the\s+)?(?:date\s+(?:that|which)\s+is\s+)?)$", re.IGNORECASE
)
_BY_DATE: Final = re.compile(
    r"\b(?:by|no\s+later\s+than|not\s+later\s+than|on\s+or\s+(?:before|prior\s+to)|before|prior\s+to|until)\s+"
    r"(?:(?:\d|the\s+close|close)(?:[^.;,]|[ap]\.m\.,?|\d,){0,60}\s(?:on|of)\s+)?(?:the\s+)?(?:date\s+(?:that|which)\s+is\s+)?$",
    re.IGNORECASE,
)
_WITHIN: Final = re.compile(
    r"\bwithin\s+(?:(?:a|an|period|time|of|further|reasonable|no\s+more\s+than|up\s+to|about|approximately|additional|full|not\s+more\s+than)\s+)*[\[(]?\s*$",
    re.IGNORECASE,
)
_NOT_A_CLOCK: Final = re.compile(
    r"\b(?:such|said|that|this|these|those|foregoing|any|each|every|per|same|applicable|initial|first|last|"
    r"consecutive|successive|renewal|additional|aforesaid|aforementioned|subsequent|further|one\s+or\s+more|its|their|rolling)\s+(?:(?!within\b)\w+\s+)?[\[(]?\s*$",
    re.IGNORECASE,
)
_PRECEDING: Final = re.compile(
    r"\b(?:preceding|previous|prior|past)\s*$|\b(?:the|for)\s+last\s*$", re.IGNORECASE
)
_FOLLOWING: Final = re.compile(
    r"\b(?:the|for|over)\s+(?:immediately\s+)?(?:following|next|ensuing|succeeding)\s*$",
    re.IGNORECASE,
)
_WITHIN_NEXT: Final = re.compile(r"\bwithin\s+(?:the\s+)?[\w\s]{0,30}$", re.IGNORECASE)
_AFTER_ONLY: Final = re.compile(
    r"(?:^|[\s,;(])after\s+(?:a\s+(?:further\s+)?period\s+of\s+|the\s+expiration\s+of\s+|)$",
    re.IGNORECASE,
)
_HAS: Final = re.compile(
    r"\b(?:has|have|had|allowed|given|granted|with|giving|providing|grant|give|allow)(?:\s+(?!notice)[\w’']+){0,4}?\s*(?:a\s+(?:further\s+)?period\s+of\s+|a\s+|an?\s+additional\s+|up\s+to\s+|at\s+least\s+|only\s+|the\s+)?[\[(]?\s*$",
    re.IGNORECASE,
)
_TO_ACT: Final = re.compile(
    rf"(?:['’]\s*s?)?(?:\s+period)?\s*,?\s*(?:in\s+which\s+)?to\s+(?:\w+ly\s+)?(?:{ACTIONS}|\w+)\b|\s+(?:cure|grace|remedy|response)\s+period",
    re.IGNORECASE,
)
_UNRESOLVED: Final = re.compile(
    r"\b(?:for|period\s+of|continues?|continuing|remains?|persists?)\b[^.;,]{0,40}$", re.IGNORECASE
)
_SURVIVES: Final = re.compile(
    r"(?P<verb>surviv\w+|continue[sd]?\s+(?:in\s+\w+\s+(?:and\s+\w+\s+)?)?(?:after|following|beyond))\s+(?P<event>(?:the\s+|any\s+)?(?:expir|terminat|closing|completion|cancel)(?:(?!\sand\s+(?:continue|shall|remain))[^,.;]){0,90}?)(?:\s+and\s+(?:continue|shall|remain)[^,.;]{0,60}?)?\s+(?:for|by)\s+"
    r"(?:a\s+)?(?:further\s+|additional\s+)?(?:(?:period|term)\s+of\s+)?(?:up\s+to\s+|at\s+least\s+|not\s+less\s+than\s+)?$",
    re.IGNORECASE,
)
_MONTHS: Final = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)
_LEAD_CUE: Final = re.compile(
    r"(?:^|(?<=[\s,;(\"“]))(?:(?:immediately\s+|promptly\s+)?(?P<after>after|following|upon)|(?P<on>on|by)\s+(?=(?:the\s+)?(?:receipt|receiving|notice|written|expir|terminat))|(?P<if>if|should|where|when|once|in\s+the\s+event\s+(?:that|of)))\s+",
    re.IGNORECASE,
)
_CONDITION_TO: Final = re.compile(r"\b(?:shall|will|may|must|has|have)\b", re.IGNORECASE)


_OPENS_CLAUSE: Final = re.compile(r"(?:^|[.,;:(\n\"“)]|\b(?:and|that|or|if|but|then|\d))\s*$")


_NOTICE_LASTING: Final = re.compile(
    r"\b(?P<event>(?:(?:prior|advance|previous|formal)\s+)?(?:written\s+)?(?:notice|notification)(?:\s+in\s+writing)?"
    r"(?:\s+to\s+(?:the\s+)?[\w’']+(?:\s+[\w’']+){0,3}?)?)\s*,?\s+of\s+"
    r"(?:(?:not|no|at|less|fewer|than|least|a|an|minimum|period|of)\s+)*[\[(]?\s*$",
    re.IGNORECASE,
)
_TO_FIX: Final = re.compile(
    r"(?:['’]\s*s?)?(?:\s+period)?\s+(?:in\s+which\s+)?(?:[^,.;]{1,60}?\s(?:opportunity|right|chance|time)\s+)?to\s+(?:cure|remedy|correct|rectify)\b",
    re.IGNORECASE,
)
_TOLD_AND_GIVEN: Final = re.compile(
    r"\b(?P<event>(?:prior\s+)?(?:written\s+)?notice\s+(?:to\s+[^,.;]{1,50}?\s)?(?:of|specifying|describing)\s+[^,.;]{1,80}?)\s*,?\s+and\s+"
    r"(?:(?:at|least|a|an|the|period|of|not|less|than|up|to|further|additional)\s+)*[\[(]?\s*$",
    re.IGNORECASE,
)


def _sentence_start(text: str, position: int) -> int:
    floor = max(0, position - _BEFORE_CHARS)
    best = floor
    for match in re.compile(r"[.;](?=\s+[A-Z(“\"])|\n\s*\n(?=\s*[A-Z(“\"])").finditer(
        text, floor, position
    ):
        word = re.search(r"([\w.]+)$", text[max(floor, match.start() - 12) : match.start()])
        if match[0] == "." and word and (word[1].lower() in ABBREVIATIONS or len(word[1]) == 1):
            continue
        best = match.end()
    return best


def _lead_in(text: str, quantity: Quantity) -> tuple[int, int] | None:
    """Find the event earlier in the sentence that starts the clock."""
    start = _sentence_start(text, quantity.start)
    cues = list(_LEAD_CUE.finditer(text, start, quantity.start))
    for cue in reversed(cues):
        begin = cue.end()
        conditional = cue["if"] is not None
        if re.match(
            r"(?:the\s+)?(?:terms|foregoing|time\s+to)|such\s+(?:time|terms)|which|(?:the\s+)?(?:Licensor|Company)\b,?$",
            text[begin : begin + 40],
            re.IGNORECASE,
        ):
            continue
        end = event_end(text, begin)
        if end >= quantity.start or end <= begin:
            continue
        between = text[end : quantity.start]
        if len(between) > 200 or not _OPENS_CLAUSE.search(
            text[max(0, cue.start() - 12) : cue.start()]
        ):
            continue
        if re.search(r"[;]|\.\s+[A-Z]", between):
            continue
        if conditional:
            follows = re.match(r"\s*(?:,|then\b)", between)
            if not follows or not _HAS.search(text, max(0, quantity.start - 60), quantity.start):
                continue
            if re.search(r"\b(?:not|fail\w*)\b", text[begin:end]) and cue["if"]:
                return begin, end
        elif re.search(r"\b(?:if|unless)\b", between, re.IGNORECASE):
            continue
        if text[begin:end].lower().split()[:1] in (["which"], ["that"], ["time"]):
            continue
        return begin, end
    return None


def _limit_before(text: str, start: int) -> tuple[Limit | None, str]:
    """Return the limit set by the words before an amount, and those words."""
    window_start = max(0, start - 110)
    head = _without_time(text[window_start:start])
    cut = max(head.rfind(";"), head.rfind(". "))
    if cut >= 0:
        head = head[cut + 1 :]
    low = _CUE_MIN.search(head)
    high = _CUE_MAX.search(head)
    if low and high:
        # The longer phrase wins: "not more than" contains "more than".
        low, high = (low, None) if low.start() < high.start() else (None, high)
    cue = low or high
    if cue is None:
        return None, ""
    limit: Limit = "min" if low else "max"
    flips = _FLIPS.match(cue[0])
    if flips and _NEGATED.search(head[: cue.start()]):
        limit = "max" if flips["over"] else "min"  # "in no event more than 15 days"
    return limit, cue[0]


def _without_time(head: str) -> str:
    """Drop a time of day: "no later than 5.00 pm on the" becomes "no later than the"."""
    return _AT_A_TIME.sub(lambda match: match["rest"], head)


_THE_DATE: Final = re.compile(
    r"\b(?:date|day)\s+(?:that|which)?\s*(?:is\s+)?(?:falling\s+)?$", re.IGNORECASE
)
_ON_THE: Final = re.compile(r"\b(?:on|until)\s+(?:the\s+)?$", re.IGNORECASE)
_LATER: Final = re.compile(r"\blater\s+than|on\s+or\s+(?:before|prior)|\bby\b", re.IGNORECASE)
_EARLIER: Final = re.compile(r"(?:earlier|sooner)\s+than", re.IGNORECASE)
_THEREOF: Final = re.compile(r"\s*(?:of\s+)?(thereof|thereto|such\s+\w+)\b", re.IGNORECASE)
_UP_TO: Final = re.compile(r"\b(?:up\s+to|exceed\w*)\s+\W*$", re.IGNORECASE)
_FROM_TIME_TO_TIME: Final = re.compile(r"time\s+to\s+time", re.IGNORECASE)
_AFTER_A_PERIOD: Final = re.compile(r"\bafter\s+(?:a\s+period\s+of\s+)?$", re.IGNORECASE)


_OR_MORE: Final = re.compile(r"\s+or\s+(?:(?P<more>more|longer)|less|fewer)\b", re.IGNORECASE)


def _or_more(text: str, end: int) -> Limit | None:
    match = _OR_MORE.match(text, end)
    return None if match is None else "min" if match["more"] else "max"


# "within [XX days - agreed with the authority] of X": what the bracket adds is no event.
_NOTED: Final = re.compile(r"[^\[\]\n]{0,90}\]")


# "paid rent within 5 days of each due date during the past year" tells what happened.
_PAST_HABIT: Final = re.compile(
    r"[^.;\n]{0,80}\b(?:during|in|over|throughout)\s+the\s+(?:past|last|previous|preceding)\s+"
    r"(?:[\w()-]+\s+){0,3}(?:years?|months?|quarters?|weeks?)\b",
    re.IGNORECASE,
)


def _is_past_habit(text: str, quantity: Quantity) -> bool:
    if not _PAST_HABIT.match(text, quantity.end):
        return False
    begin = max(_sentence_start(text, quantity.start), quantity.start - 300)
    return _MUST.search(text, begin, quantity.start) is None


def link_period(text: str, quantity: Quantity) -> Link | None:
    """Return what the period is measured from, or ``None`` when it stands alone."""
    if _is_past_habit(text, quantity):
        return None
    limit, cue = _limit_before(text, quantity.start)
    if quantity.low is not None and limit is None:
        limit = "range"
    head = _without_time(text[max(0, quantity.start - 80) : quantity.start])[-60:]
    if limit is None:
        limit = quantity.open or _or_more(text, quantity.end)
    by_date = quantity.ordinal and _BY_DATE.search(head) is not None
    if quantity.ordinal:
        # "on the third day after" is exact, "by the third day after" is a limit.
        limit = "max" if by_date else None
        if _ON_THE.search(head) and not re.search(r"or\s+before", head):
            limit = None
    elif (notice := _NOTICE.match(text, quantity.end)) and (
        event := event_at(text, notice.start("noun"))
    ):
        inner = _NOTICE_OF_EVENT.search(text, notice.end("noun"), event[1])
        if inner and (target := event_at(text, inner.end())):
            return Link("before", limit or "exact", target, "notice-before-event")
        return Link("notice", limit or "exact", event, "notice")
    if connect := _CONNECT.match(text, quantity.end):
        if connect["before"] or connect["advance"]:
            return _link_before(text, connect, _limit_back(limit, cue, by_date=by_date), head)
        if link := _link_after(text, connect, quantity, limit, head):
            return link
    return _link_by_context(text, quantity, limit, head)


def _in_subject(*, ordinal: bool, head: str) -> bool:
    return ordinal or _THE_DATE.search(head) is not None


def _limit_back(limit: Limit | None, cue: str, *, by_date: bool) -> Limit:
    """Turn a limit on a date into a limit on a gap that is counted back.

    "No later than 30 days before X" leaves at least 30 days.
    """
    if limit == "max" and (by_date or _LATER.search(cue)):
        return "min"
    if limit == "min" and _EARLIER.search(cue):
        return "max"
    return limit or "exact"


def _link_before(text: str, connect: re.Match[str], limit: Limit, head: str) -> Link:
    if connect["advance"]:
        there = _THEREOF.match(text, connect.end("advance"))
        return Link("before", limit, there.span(1) if there else None, "in-advance")
    subject = _THE_DATE.search(head) is not None
    event = event_at(text, connect.end("before"), subject=subject)
    inclusive = _INCLUSIVE.search(connect["before"]) is not None
    return Link("before", limit, event, "before-event", inclusive)


def _link_after(
    text: str, connect: re.Match[str], quantity: Quantity, limit: Limit | None, head: str
) -> Link | None:
    subject = _in_subject(ordinal=quantity.ordinal, head=head)
    if connect["there"]:
        return Link("after", limit or "exact", connect.span("there"), "thereafter")
    if connect["late"]:
        if connect["late"].lower() == "old":
            return None
        return Link("after", limit or "exact", None, "overdue")
    if connect["anniversary"]:
        event = event_at(text, connect.end("anniversary"), subject=subject)
        return Link("after", limit or "exact", event, "anniversary-event") if event else None
    if connect["elapsed"]:
        event = event_at(text, connect.end("elapsed"))
        return Link("after", "min", event, "elapsed") if event else None
    if connect["of"]:
        if quantity.ordinal:
            return None  # "the fifth day of the month following the Closing"
        # "within 10 days of X" is a deadline. "The first 10 days of X" is not.
        if _FOLLOWING.search(head):
            event = event_at(text, connect.end("of"))
            return Link("after", "max", event, "following-of") if event else None
        if _WITHIN_FIRST.search(head):
            event = event_at(text, connect.end("of"))
            return Link("after", "max", event, "within-of") if event else None
        if limit != "max" or _UP_TO.search(head) or _NOT_A_CLOCK.search(head):
            return None
        if _EXPERIENCE.match(text, connect.end("of")) and not _WITHIN.search(head):
            return None  # "less than 12 months of service"
        event = event_at(text, connect.end("of"))
        return Link("after", "max", event, "within-of") if event else None
    begin = connect.end("after")
    if _FROM_TIME_TO_TIME.match(text, begin):
        return None
    if connect["after"].lower().startswith("upon") and limit != "max":
        return None  # "a period of one year upon renewal"
    event = event_at(text, begin, subject=subject)
    if event is None:
        return None
    usual: Limit = "max" if _HAS.search(head) and not quantity.ordinal else "exact"
    if _AFTER_A_PERIOD.search(head):
        limit = "min"
    inclusive = _INCLUSIVE.search(connect["after"]) is not None
    return Link("after", limit or usual, event, "after-event", inclusive)


_EXPERIENCE: Final = re.compile(
    r"(?:(?:continuous|unbroken|completed|qualifying|relevant|active|full-time|paid|unpaid|prior|"
    r"total|work|working|professional|practical|actual|cumulative)\s+){0,3}"
    r"(?:service|employment|experience|work|residence|age|membership|study|training|seniority|"
    r"leave|absence|occupation|use|operation|practice)\b",
    re.IGNORECASE,
)
# "within the first 6 months of your employment"
_WITHIN_FIRST: Final = re.compile(
    r"\bwithin\s+(?:the|your|his|her|its|their)\s+(?:first\s+)?$", re.IGNORECASE
)


def _link_by_context(text: str, quantity: Quantity, limit: Limit | None, head: str) -> Link | None:
    """Link a period that no event follows, from the words before it."""
    survives = _SURVIVES.search(text, max(0, quantity.start - 200), quantity.start)
    if survives:
        event = trim(text, *survives.span("event"))
        return Link("after", limit or "exact", event, "survival")
    if quantity.ordinal:
        nth = text[quantity.start : quantity.start + 4].lower()
        return Link("after", limit or "exact", None, "next-day") if nth == "next" else None
    near = max(0, quantity.start - 160)
    if (of := _NOTICE_LASTING.search(text, near, quantity.start)) and not _TO_FIX.match(
        text, quantity.end
    ):
        return Link("notice", limit or "exact", trim(text, *of.span("event")), "notice-of")
    if (told := _TOLD_AND_GIVEN.search(text, near, quantity.start)) and _TO_FIX.match(
        text, quantity.end
    ):
        return Link("after", limit or "max", trim(text, *told.span("event")), "notice-and-time")
    if _PRECEDING.search(head):
        return Link("before", "exact", None, "preceding")
    if _FOLLOWING.search(head):
        if _WITHIN_NEXT.search(head):
            return Link("after", "max", None, "following")
        # "The plan sets out the actions for the next 5 years" tells nobody to do anything.
        begin = max(_sentence_start(text, quantity.start), quantity.start - 300)
        if not _MUST.search(text, begin, quantity.start) and not _MUST.search(
            _LAST_WORDS.split(text[quantity.end : quantity.end + 160])[0]
        ):
            return None
        return Link("after", "exact", None, "following")
    if _AFTER_ONLY.search(head):
        return Link("after", "min", _lead_in(text, quantity), "after-period")
    if _WITHIN.search(head):
        if _rate_follows(text, quantity.end):
            return None
        singular = text[quantity.end - 1] not in "sS]" and quantity.count != 1
        if singular and not re.search(r"(?i)within\s+an?\s*$", head):
            return None  # "within thirty (30) day cure period" names a period
        event = _lead_in(text, quantity)
        return Link("after", "max", event, "lead-in" if event else "within")
    if _HAS.search(head) and _TO_ACT.match(text, quantity.end) and not _NOT_A_CLOCK.search(head):
        event = _lead_in(text, quantity)
        return Link("after", limit or "max", event, "lead-in" if event else "time-to-act")
    return None


_LAST_WORDS: Final = re.compile(r"[.;]\s|\n\s*\n")


def _rate_follows(text: str, position: int) -> bool:
    return (
        re.match(r"\s*(?:per|a|each)\s+(?:day|week|month|year)\b", text[position : position + 20])
        is not None
    )


# ---------------------------------------------------------------- deadlines without an amount

_CUE: Final = re.compile(
    r"\b(?:(?P<prompt>(?:promptly|immediately|forthwith|"
    r"as\s+soon\s+(?:there(?P<soon>after)\s+)?as\s+(?:is\s+)?(?:(?:commercially|reasonably)\s+)?(?:practicable|practical|possible|reasonable|practicably\s+possible)|"
    r"without\s+(?:(?:undue|unreasonable|further|any)\s+)?delay)"
    r"(?(soon)|\s*,?\s*(?:thereafter\b|(?:(?:after|upon|following|when|on)\s+))))"
    r"|(?P<late>(?:(?:but|and)\s+)?(?:in\s+(?:any|no)\s+(?:event|case)\s+)?(?P<latecore>(?:no|not)\s+(?:be\s+)?later\s+than|on\s+or\s+(?:before|prior\s+to))\s+)"
    rf"|(?P<before>before)\s+(?=(?-i:(?:{_MONTHS})\s+\d|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTHS})\b)"
    r"|\d{1,2}(?:[:.]\d\d)?\s*[ap]\.?m\b|noon\b|midnight\b)"
    r"|(?P<by>by)\s+(?=(?:the\s+)?(?-i:(?:[A-Z][\w-]+\s+){1,3}Date\b)|(?:(?:the\s+)?(?:(?:end|close)(?=\s+of)|expiration|expiry|beginning|start|date|time|earlier|later|first|last|\d|\d{1,2}(?:st|nd|rd|th)|\d{1,2}(?=\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))|(?:tenth|fifteenth|twentieth|fifth|thirtieth|twenty)[\w-]*)\b|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d|\d{1,2}[:/]\d|noon|midnight)))",
    re.IGNORECASE,
)
# "immediately after the merger, holders have a majority" describes and sets no deadline.
_AFTERWARDS: Final = re.compile(
    r"\s*,\s*(?!(?:[^,.;]{0,80}\s)?(?:shall|will|must|agrees?|to)\b)[^,.;]{3,80}?\s(?:has|have|had|is|are|was|were|owns?|owned|holds?|held)\b",
    re.IGNORECASE,
)
_BY_NUMBER: Final = re.compile(r"\d{1,3}(?:,\d{3})+(?![\d/])|\d{1,3}\s*(?:[.;]\s|\n|\Z)")
_SUM_BEFORE: Final = re.compile(r"\b(?:divided|multiplied)\s+$", re.IGNORECASE)
_BY_AGENT: Final = re.compile(
    r"(?:the\s+)?(?:first|last|later|earlier|\d+)\s+(?:party|parties|person|class|named|paragraph|sentence|clause|and\s+second)|\d+(?:\.\d+)?\s*(?:%|percent)|first-class|\d+/\d+(?!/)|\d+\s+(?!a\.?m|p\.?m|noon|(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z.]*\b)[a-z]|(?:the\s+)?(?:date|time)\s+of\s+manufacture|\d[\d,]*\s*(?:dollars|shares)",
    re.IGNORECASE,
)


_MUST: Final = re.compile(
    r"\b(?:shall|will|must|may|should|agrees?|undertakes?|required|due|payable|pay|to\s+be)\b",
    re.IGNORECASE,
)
# "30 days before 1 May" is a counted period, and "the period before 1 May" is no limit.
_COUNTED_BACK: Final = re.compile(
    r"\b(?:days?|weeks?|months?|years?|hours?|minutes?|seconds?|quarters?|period|immediately"
    r"|ever|arising|incurred)"
    r"\s*$",
    re.IGNORECASE,
)
_TIMED: Final = re.compile(r"\d{1,2}(?:[:.]\d\d)?\s*[ap]\.?m|noon|midnight", re.IGNORECASE)


def _cue_rule(match: re.Match[str], limit: Limit) -> str:
    if limit == "prompt":
        return "prompt"
    whole_day = match["before"] and not _TIMED.match(match.string, match.end())
    return "before-date" if whole_day else "by-event"


# "by mail on the next business day", "terminate with immediate effect", "by the year 2010".
_ALONE: Final = Scanner(
    r"\b(?:with\s+immediate\s+effect|(?P<stated>within\s+the\s+times?(?:\s+(?:periods?|limits?|frames?|scales?))?\s+"
    r"(?=(?:set\s+(?:out|forth)|specified|stated|given|prescribed|provided|agreed|required)\b))|(?P<day>on\s+(?=the\s+(?:last|first|\d{1,2}(?:st|nd|rd|th)|\w+th)\s+(?:(?:business|working|banking|calendar)\s+)?day\s+of\s+"
    r"(?:the|each)\s+(?:calendar\s+)?(?:week|month|quarter|year)\s+(?:immediately\s+)?(?:following|after|in\s+which)\b))"
    r"|(?P<year>by\s+(?:the\s+)?(?:end\s+of\s+)?(?:the\s+)?year\s+(?:19|20)\d\d)\b)",
    re.IGNORECASE,
)


def _cues_alone(text: str) -> list[CueItem]:
    """Return limits that name no event or are a whole year."""
    found = []
    for match in _ALONE.finditer(text):
        start, end = match.span()
        if match["stated"]:
            if event := event_at(text, start + len("within")):
                found.append(CueItem(start, start + 6, Link("by", "max", event, "by-event")))
        elif match["day"]:  # "on the last working day of the month following delivery"
            if event := event_at(text, end):
                found.append(CueItem(start, start + 2, Link("by", "exact", event, "on-day")))
        elif match["year"]:
            inner = trim(text, start + 2, end)
            found.append(CueItem(start, start + 2, Link("by", "max", inner, "by-event")))
        else:
            found.append(CueItem(start, end, Link("after", "prompt", None, "prompt")))
    return found


_LISTED: Final = re.compile(
    rf"(?<![\w$£€.,])(?:{COUNT}\s*,\s*){{1,8}}(?:and|or)?\s*$", re.IGNORECASE
)
_LISTED_ONE: Final = re.compile(COUNT, re.IGNORECASE)
_LISTED_LAST: Final = re.compile(rf"(?P<low>{COUNT})\s+(?:and|or)\s+", re.IGNORECASE)


_PRICED: Final = re.compile(r"[$£€]\s?$|\d[,.]$")


def _listed(text: str, item: PeriodItem) -> list[PeriodItem]:
    """Read "60, 90 and 120 days after X" as three deadlines with one event."""
    quantity = item.quantity
    if item.link is None or quantity.count is None or quantity.ordinal:
        return [item]
    before = _LISTED.search(text, max(0, quantity.start - 60), quantity.start)
    if before is None or re.search(
        r"[$£€]\s?$|\d[,.]$", text[max(0, before.start() - 2) : before.start()]
    ):
        return [item]  # "pay $5,000, 30 days after the Closing"
    counts = [(m.start(), m.end()) for m in _LISTED_ONE.finditer(text, *before.span())]
    limit: Limit = "exact" if item.link.limit == "range" else item.link.limit
    last = quantity
    if quantity.low is not None:
        first = _LISTED_LAST.match(text, quantity.start)
        if first is None:
            return [item]
        counts.append(first.span("low"))
        last = replace(quantity, start=first.end(), low=None)
    parts = [
        replace(last, start=start, end=end, count=read_count(text[start:end])[0], conflict=None)
        for start, end in counts
    ]
    link = replace(item.link, limit=limit)
    return [PeriodItem(part, link) for part in [*parts, last] if part.count is not None]


def find_cues(text: str, quantities: list[Quantity]) -> list[CueItem]:
    """Return deadlines set by an event or date and not by an amount of time."""
    found = []
    for match in _CUE.finditer(text):
        if match["prompt"]:
            begin, end = match.span("prompt")
            words = match["prompt"].lower()
            if there := re.search(r"thereafter$", words):
                found.append(
                    CueItem(
                        begin, end, Link("after", "prompt", (begin + there.start(), end), "prompt")
                    )
                )
                continue
            if match["soon"]:
                found.append(
                    CueItem(
                        begin,
                        end,
                        Link(
                            "after",
                            "prompt",
                            (match.start("soon") - 5, match.end("soon")),
                            "prompt",
                        ),
                    )
                )
                continue
            if words.split()[-1] == "on" and not re.match(
                r"(?:the\s+)?(?:receipt|receiv|terminat|expir|request|demand|becoming|notice)",
                text[match.end() : match.end() + 30],
                re.IGNORECASE,
            ):
                continue
            limit: Limit = "prompt"
            relation: Relation = "after"
        else:
            name = "latecore" if match["late"] else "before" if match["before"] else "by"
            begin, end = match.span(name)
            relation, limit = "by", "max"
            if match["before"] and (
                _COUNTED_BACK.search(text, max(0, begin - 24), begin)
                or not _MUST.search(text, max(_sentence_start(text, begin), begin - 160), begin)
            ):
                continue  # "costs incurred before January 1, 2020"
            if match["by"] and (
                _BY_AGENT.match(text, match.end())
                or _BY_NUMBER.match(text, match.end())
                or _SUM_BEFORE.search(text, max(0, begin - 20), begin)
            ):
                continue  # "divided by 1,950"
        while text[end - 1].isspace():
            end -= 1
        event = event_at(text, match.end())
        if match["prompt"] and event and _AFTERWARDS.match(text, event[1]):
            continue
        if event is None or not re.search(r"[^\W_]", text[event[0] : event[1]]):
            continue
        if relation == "by" and _amount_governs(text, match.end(), event[1], quantities):
            continue
        found.append(
            CueItem(
                begin,
                end,
                Link(relation, limit, event, _cue_rule(match, limit)),
            )
        )
    return found


# DateMention is the authority for numeric formats, ordinals and abbreviations.
# Trying to recognise the date again at "by" can lose "12/31/2028" to a
# fraction, or stop the event at the full stop in "1 Jan. 2029".
_AT_DATE: Final = re.compile(
    r"\b(?P<cue>"
    r"(?P<minimum>(?:not|no)\s+(?:(?:earlier|sooner)\s+than|before|prior\s+to)|not\s+until|on\s+or\s+after)"
    r"|(?P<maximum>(?:no|not)\s+(?:be\s+)?later\s+than|on\s+or\s+(?:before|prior\s+to)|by)"
    r"|(?P<before>before|prior\s+to|until)"
    r"|(?P<due>due(?:\s+date|\s+and\s+payable)?|payable)(?:\s+(?:on|is|at))?(?:\s*:)?"
    rf"|(?P<at>at)|on)\s+(?:{CLOCK_ON})?(?P<the>the\s+)?\Z",
    re.IGNORECASE,
)
_DUE_NOW: Final = re.compile(
    r"\b(?:is|are|(?:shall|will|must)\s+be|becomes?|falls?)\s*$", re.IGNORECASE
)
_DUE_LABEL: Final = re.compile(
    r"(?:payment|invoice|rent|balance|amount|fee|report|filing|delivery)?\s*", re.IGNORECASE
)
# Only attach "on" to an act with a duty. "Pay the invoice received on ..."
# dates the receipt. "The parties signed on ..." dates a past event.
_ACT_ON: Final = (
    r"(?:(?:make\s+(?:the\s+)?payment|pay|repay|remit|deliver|submit|file|provide|"
    r"give|notify|transfer|return|send|issue|arrive)|"
    r"be\s+(?:made|paid|repaid|remitted|delivered|submitted|filed|provided|given|"
    r"transferred|returned|sent|issued))"
    r"(?:\s+(?!(?:for|in|from|under|which|that|if|by|on|or|and|before|at|than|\w+ed)\b)"
    r"[\w$£€.,'-]+){0,8}\s*$"
)
_DO_ON: Final = re.compile(
    r"\b(?:shall|must|will|(?:is|are)\s+required\s+to|agrees?\s+to)\s+" + _ACT_ON,
    re.IGNORECASE,
)
_AND_DO: Final = re.compile(r"\s*,?\s+and\s+" + _ACT_ON, re.IGNORECASE)
_BARRED: Final = re.compile(
    r"\b(?:(?:shall|may|must|can|do|does|will|is|are)\s+(?:not|never)|cannot|"
    r"(?:is|are)\s+(?:prohibited|barred)\s+from|no\s+(?:fees?|payments?|rent)\s+(?:is|are)\s+due|"
    r"in\s+no\s+(?:event|case)|(?:neither|no)\s+party\s+(?:may|shall|will)|"
    r"(?:must|shall|do|does|ca|wo)n['’]t)\b[^.;]*$",
    re.IGNORECASE,
)
_NO_DUTY: Final = re.compile(
    r"\b(?:no\s+(?:duty|obligation)|(?:not|never)\s+(?:be\s+)?(?:required|obliged|"
    r"obligated|bound|have\s+to)|need\s+not|fails?\s+to|failed\s+to|was|were|would|"
    r"increases?|decreases?)\b[^.;]*$",
    re.IGNORECASE,
)
_NEGATIVE: Final = re.compile(
    r"\b(?:(?:not|no)(?!\s+(?:less|more|earlier|later|sooner)\s+than)|never|cannot|neither)\b|n['’]t\b",
    re.IGNORECASE,
)
_NEXT_DUTY: Final = re.compile(
    r"\s*(?:[,;]|\b(?:and|but)\b)\s+(?=(?:[\w'-]+\s+){0,4}?(?:shall|must|will|is|are|agrees?)\b)",
    re.IGNORECASE,
)
_AFTER_DATE: Final = re.compile(r"\s+(?:that|for)\s+", re.IGNORECASE)
_OR_DATE: Final = re.compile(
    r"\s*,?\s+or\s+(?:(?:by|on|before|prior\s+to|no\s+later\s+than)\s+)?(?:the\s+)?",
    re.IGNORECASE,
)


def _dated_limit(
    text: str, match: re.Match[str], previous: CueItem | None
) -> tuple[int, int, Limit, str] | None:
    """Decide whether the words attach a duty or a restriction to this date."""
    start, end = match.span("cue")
    if match["at"] and not match["clock"]:
        return None
    floor = max(_sentence_start(text, start), start - 160)
    before = text[floor:start]
    if before.count('"') % 2 or before.count("“") > before.count("”"):
        return None
    # A restriction in a previous duty need not apply to this one.
    for boundary in _NEXT_DUTY.finditer(before):
        floor = start - len(before) + boundary.end()
    before = text[floor:start]
    if _NO_DUTY.search(before):
        return None
    if match["before"]:
        if _COUNTED_BACK.search(before):
            return None
        if barred := _BARRED.search(before):
            return floor + barred.start(), end, "min", "not-before-date"
        if match["before"].lower() == "until" or not _MUST.search(before):
            return None
    if _NEGATIVE.search(before) or _BARRED.search(before):
        return None
    if match["before"]:
        return start, end, "max", "before-date"
    if match["minimum"]:
        if match["minimum"].lower().startswith("on") and not _MUST.search(before):
            return None
        return start, end, "min", "not-before-date"
    if match["maximum"]:
        return start, end, "max", "by-date"
    if match["due"]:
        label = before.rsplit("\n", 1)[-1].strip()
        if not (_DUE_NOW.search(before) or _DUE_LABEL.fullmatch(label)):
            return None
    elif not _DO_ON.search(before) and not (
        previous
        and previous.link.trigger
        and previous.link.rule in ("by-date", "before-date", "on-date")
        and _AND_DO.fullmatch(text, previous.link.trigger[1], start)
    ):
        return None
    return start, end, "exact", "on-date"


def _dated_cues(text: str, dates: list[DateMention], cues: list[CueItem]) -> list[CueItem]:
    """Use the scanned dates for direct limits, leaving other events alone."""
    covered: set[int] = set()
    found: list[CueItem] = []
    skip_to = 0
    for i, mention in enumerate(dates):
        match = _AT_DATE.search(text, max(0, mention.start - 80), mention.start)
        if not match:
            continue
        clock = match.span("clock") if match["clock"] else None
        at = match.start("the") if match["the"] else mention.start
        if clock:
            at = clock[0]
        covered.add(at)
        if mention.start < skip_to or not (
            limit := _dated_limit(text, match, found[-1] if found else None)
        ):
            continue
        start, end, bound, rule = limit
        # Include any further qualification, such as a clock time or a choice.
        # Start on the final digit so punctuation inside the date cannot cut it.
        stop = mention.end
        if (suffix := CLOCK_AFTER.match(text, stop)) and (timed := event_at(text, suffix.end())):
            stop = clock_end(text, timed[1])
            # Two clock times on the same date must not resolve to just one.
            clock = (clock[0] if clock else timed[0], stop)
        elif not (_NEXT_DUTY.match(text, stop) or _AFTER_DATE.match(text, stop)) and (
            event := event_at(text, stop - 1)
        ):
            stop = max(stop, event[1])
        # "By X or by Y" is a choice, not two independent calendar entries.
        following = i + 1
        while following < len(dates) and (
            _OR_DATE.fullmatch(text, dates[following - 1].end, dates[following].start)
            or _OR_DATE.fullmatch(text, stop, dates[following].start)
        ):
            skip_to = stop = dates[following].end
            following += 1
            rule = "alternative-date"
        trigger = (at, stop)
        found.append(CueItem(start, end, Link("by", bound, trigger, rule, clock=clock)))
    return [
        cue
        for cue in cues
        if cue.link.relation != "by" or not cue.link.trigger or cue.link.trigger[0] not in covered
    ] + found


_TO_AMOUNT: Final = re.compile(
    r"(?:the\s+)?(?:(?:date|day)\s+(?:(?:that|which)\s+)?(?:is\s+|falls\s+)?)?(?:(?:at\s+least|within|a\s+period\s+of|close\s+of\s+business\s+on\s+the|end\s+of\s+the|the)\s+)*$"
    rf"|{_CLOCK}(?:the\s+)?$"
    r"|(?:noon|midnight|\d{1,2}(?::\d\d)?)\s*[^;]{0,60}\s(?:on|of)\s+(?:the\s+)?$",
    re.IGNORECASE,
)


def _amount_governs(text: str, start: int, end: int, quantities: list[Quantity]) -> bool:
    """Return whether an amount follows the cue, as in "no later than 10 days after X"."""
    for quantity in quantities:
        if start <= quantity.start < max(end, start + 100) and _TO_AMOUNT.fullmatch(
            text[start : quantity.start]
        ):
            return True
        if quantity.start > max(end, start + 100):
            break
    return False


_ANNIVERSARY: Final = Scanner(
    r"\banniversary\s+(?:date\s+)?(?:of|after|following|from)\s+", re.IGNORECASE
)
_NTH_BEFORE: Final = re.compile(rf"(?P<nth>{NTH})\s+(?:(?:annual|year)\s+)?$", re.IGNORECASE)


def _anniversaries(text: str) -> list[PeriodItem]:
    """Return "the third (3rd) anniversary of X" as three years after X."""
    found = []
    for match in _ANNIVERSARY.finditer(text):
        nth = _NTH_BEFORE.search(text, max(0, match.start() - 60), match.start())
        event = event_at(text, match.end(), subject=True)
        if nth is None or event is None:
            continue
        limit, _ = _limit_before(text, nth.start())
        count, conflict = read_count(nth["nth"])
        end = match.start() + len("anniversary")
        quantity = Quantity(nth.start(), end, count, None, "year", False, False, True, conflict)
        found.append(PeriodItem(quantity, Link("after", limit or "exact", event, "anniversary")))
    return found


# ---------------------------------------------------------------- the whole text


def _lower_bound(phrase: str, *, before: bool, nor: bool = False) -> bool:
    """Return whether the phrase sets a minimum length. A later date is a shorter notice."""
    words = phrase.lower().split()
    if words[-1] != "than":
        if "excess" in words or "under" in words:
            return ("excess" in words) != (nor or words[0] == "not")
        return "least" in words or "minimum" in words
    qualifier = words[-2]
    if qualifier in ("later", "earlier", "sooner"):
        more = (qualifier == "later") != before
    else:
        more = qualifier in ("more", "greater", "longer")
    return more != (nor or words[0] in ("no", "not"))


def _two_sided(
    text: str, quantity: Quantity, previous: Quantity | None
) -> tuple[Quantity, bool] | None:
    """Read "not less than 30 nor more than 60 days" as one range.

    Also returns whether the first amount had a unit of its own.
    """
    if quantity.low is not None or quantity.count is None:
        return None
    match = _TWO_SIDED.search(text, max(0, quantity.start - 120), quantity.start)
    if match is None:
        return None
    unresolved = replace(quantity, unresolved_from=match.start()), False
    join = match["join"].lower()
    if join == "or":
        return unresolved
    if match["same"]:
        if previous is None or previous.start != match.start("first"):
            return unresolved
        first = previous
    else:
        count, conflict = read_count(match["first"])
        first = replace(quantity, start=match.start("first"), count=count, conflict=conflict)
    connect = _CONNECT.match(text, quantity.end)
    before = bool(connect and (connect["before"] or connect["advance"]))
    left = _lower_bound(match["left"], before=before)
    right = _lower_bound(match["right"], before=before, nor=join == "nor")
    if left == right or not (pair := bounded(first, quantity, low_first=left)):
        return unresolved
    # "Not more than 60 nor less than 30" shares its first negative.
    a = _EXCLUSIVE.match(match["left"]) is not None
    b = join != "nor" and _EXCLUSIVE.match(match["right"]) is not None
    low, high = (a, b) if left else (b, a)
    pair = replace(pair, lower_open=low, upper_open=high, qualifier=match.start())
    return pair, match["same"] is not None


_OF_NEXT: Final = re.compile(r"\s+of\b")
_FROM_DATE: Final = re.compile(
    r"\s+(?:from(?:\s+and\s+including)?|(?:beginning|commencing|starting)\s+on)\s+",
    re.IGNORECASE,
)
_DATE_LABEL: Final = re.compile(
    r"(?:the\s+)?(?:(?:effective|commencement|start)\s+date\s+(?:on|of|as\s+of)\s+)?",
    re.IGNORECASE,
)
_THROUGH_DATE: Final = re.compile(
    r"\s*,?\s*(?:and\s+)?(?:to|until|through|(?:ending|expiring|terminating)(?:\s+on)?)"
    r"(?:\s+and\s+including)?\s+",
    re.IGNORECASE,
)
_ALTERNATIVE: Final = re.compile(r"(?:\s*,\s*|\s+)or\b", re.IGNORECASE)


def alternative_end(text: str, last: DateMention) -> bool:
    """Return whether the contract gives an alternative to this end date."""
    return _ALTERNATIVE.match(text, last.end) is not None


def _with_bounds(text: str, item: PeriodItem, dates: list[DateMention]) -> PeriodItem:
    """Keep the end of a stated period out of the event that starts it."""
    link, quantity = item.link, item.quantity
    if (
        link is None
        or link.trigger is None
        or link.relation != "after"
        or link.limit != "exact"
        or quantity.unit not in ("day", "week", "month", "quarter", "year")
        or quantity.business
        or quantity.mixed
        or quantity.low is not None
    ):
        return item
    start = link.trigger[0]
    if not _FROM_DATE.fullmatch(text, quantity.end, start):
        return item
    pos = bisect_left(dates, start, key=attrgetter("start"))
    if pos + 1 >= len(dates):
        return item
    first, last = dates[pos : pos + 2]
    if (
        first.start - start > 80
        or last.start - first.end > 80
        or not _DATE_LABEL.fullmatch(text, start, first.start)
        or not _THROUGH_DATE.fullmatch(text, first.end, last.start)
    ):
        return item
    if alternative_end(text, last):
        return replace(item, link=replace(link, rule="alternative-end"))
    return replace(item, link=replace(link, trigger=(start, first.end), bounds=(first, last)))


def _strict_length(text: str, quantity: Quantity, link: Link | None) -> PeriodItem:
    """Exclude the limit for “more than”, unless negated as in “not more than”."""
    if not link or quantity.low is not None or link.limit not in ("min", "max"):
        return PeriodItem(quantity, link)
    start = max(0, quantity.start - 36)
    if dated := _STRICT_DATE.search(text, start, quantity.start):
        if not dated["negative"] and not _NEGATED.search(text, max(0, start - 60), dated.start()):
            lower = _lower_bound(dated[0], before=link.relation in ("before", "notice"))
            link = replace(link, limit="min" if lower else "max")
            quantity = replace(
                quantity, lower_open=lower, upper_open=not lower, qualifier=dated.start()
            )
        return PeriodItem(quantity, link)
    strict = _STRICT_LENGTH.search(text, start, quantity.start)
    if strict and bool(strict["lower"]) == (link.limit == "min"):
        quantity = replace(
            quantity,
            lower_open=link.limit == "min",
            upper_open=link.limit == "max",
            qualifier=strict.start(),
        )
    return PeriodItem(quantity, link)


_OR: Final = re.compile(r"\bor\b", re.IGNORECASE)
_OR_GAP: Final = re.compile(
    r"(?:\s*,)?\s+or(?:\s+alternatively|,\s*[^.;,]{1,50},)?\s+(?:within\s+)?", re.IGNORECASE
)
_CHOICE_LEAD: Final = re.compile(r"\b(?:within|either)\s+$", re.IGNORECASE)


def _or_between(text: str, first: Quantity, last: Quantity) -> bool:
    """Require the disjunction to connect the two amounts in the same clause."""
    return last.start - first.end <= 120 and bool(_OR_GAP.fullmatch(text, first.end, last.start))


def _alternatives(text: str, items: list[PeriodItem]) -> None:
    """Keep the choice in '30 or 60 days' distinct from '30 to 60 days'."""
    for i, item in enumerate(items):
        q = item.quantity
        link = item.link
        previous = items[i - 1] if i else None
        if q.low is not None and q.count is not None and _OR.search(text, q.start, q.end):
            prefix = _LISTED.search(text, max(0, q.start - 60), q.start)
            choices: tuple[Decimal, ...] = (q.low, q.count)
            start = q.start
            if prefix:
                start = prefix.start()
                if not _CHOICE_LEAD.search(text, max(0, start - 30), start):
                    continue  # preserve explicit reporting milestones in a numbered list
                more = (read_count(m[0])[0] for m in _LISTED_ONE.finditer(text, *prefix.span()))
                choices = (*(number for number in more if number is not None), *choices)
            q = replace(
                q, start=start, low=None, count=None, choices=choices, unresolved_from=start
            )
        elif (
            previous
            and (not previous.link or not previous.link.trigger)
            and _or_between(text, previous.quantity, q)
        ):
            items[i - 1] = replace(previous, link=None)
            q = replace(q, unresolved_from=previous.quantity.limit_start)
            link = link or previous.link
        else:
            continue
        if link:
            link = replace(link, limit="range", rule="alternative-periods")
        items[i] = PeriodItem(q, link)


def scan(text: str, *, day_first: bool = False, cues: bool = True) -> TimeScan:
    """Find all periods, deadlines, dates and recurring times.

    ``day_first`` says how to read "03/04/2020" when no other date in the text shows it.
    Without ``cues``, deadlines that have no amount of time are left out.
    """
    dates = find_dates(text, day_first=day_first)
    recurring = find_recurring(text)
    taken = [
        (r.start, r.end)
        for r in recurring
        if text[r.start : r.start + 5].lower().startswith(("every", "each "))
    ]
    days = [(r.start, r.end) for r in recurring if re.search(r"\sof\s", text[r.start : r.end])]
    quantities = []
    cursor = 0
    blocked = sorted([*taken, *days, *((d.start, d.end) for d in dates)])
    for quantity in find_quantities(text):
        while cursor < len(blocked) and blocked[cursor][1] <= quantity.start:
            cursor += 1
        if (
            cursor < len(blocked)
            and blocked[cursor][0] < quantity.end
            and blocked[cursor][0] <= quantity.start
        ):
            inside = text[blocked[cursor][0] : quantity.start].lower()
            if (blocked[cursor] in taken and inside.startswith("every")) or blocked[
                cursor
            ] not in taken:
                continue
        quantities.append(quantity)
    periods: list[PeriodItem] = []
    dropped: set[int] = set()
    for index, quantity in enumerate(quantities):
        if both := _two_sided(text, quantity, quantities[index - 1] if index else None):
            if both[1] and periods and periods[-1].quantity.start == quantities[index - 1].start:
                periods.pop()  # the first amount has its own unit and was added on its own
            joined = both[0]
            # "(but not more than 60 days) before X": step over the bracket
            reach = replace(joined, end=joined.end + (text[joined.end : joined.end + 1] == ")"))
            link = link_period(text, reach)
            periods.append(PeriodItem(joined, replace(link, limit="range") if link else None))
            continue
        reach = quantity
        if text[max(0, quantity.start - 1) : quantity.start] == "[" and (
            noted := _NOTED.match(text, quantity.end)
        ):
            reach = replace(quantity, end=noted.end())
        link = link_period(text, reach)
        if link and quantity.unresolved_from is not None:
            link = replace(link, limit="range", rule="incompatible-bounds")
        if (
            link is None
            and quantity.low is None
            and re.fullmatch(r"(?i)a", text[quantity.start : quantity.start + 2].strip())
            and (
                index + 1 == len(quantities)
                or not _or_between(text, quantity, quantities[index + 1])
            )
        ):
            continue  # "a year" with nothing tied to it: "seven days a week", "a calendar year"
        if link is None and quantity.ordinal and _OF_NEXT.match(text, quantity.end):
            dropped.add(quantity.start)
            continue  # "the first day of the month in which"
        periods.append(_strict_length(text, quantity, link))
    _alternatives(text, periods)
    periods = [part for item in periods for part in _listed(text, item)]
    periods = sorted([*periods, *_anniversaries(text)], key=lambda p: p.quantity.start)
    if len(dates) >= 2:
        periods = [_with_bounds(text, p, dates) for p in periods]
    limits: list[CueItem] = []
    if cues:
        limits = find_cues(text, [q for q in quantities if q.start not in dropped])
        limits = _dated_cues(text, dates, limits)
        limits = sorted([*limits, *_cues_alone(text)], key=lambda cue: cue.start)
    return TimeScan(tuple(periods), tuple(limits), tuple(dates), tuple(recurring))
