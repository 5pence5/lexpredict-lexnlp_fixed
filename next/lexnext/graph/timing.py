# SPDX-License-Identifier: MIT
"""Read a length of time or a date, and compare lengths written in different units.

This is a small reader for questions ("within a month") and a stand-in for
contracts when no deadline extractor is installed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from itertools import pairwise
from math import isfinite
from operator import le, lt
from typing import Final

from .facts import Range, Relation, Unit

_SMALL: Final = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS: Final = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_NUMBERS: Final = {
    **{w: i for i, w in enumerate(_SMALL)},
    **{w: 20 + 10 * i for i, w in enumerate(_TENS)},
}
_NUMBER: Final = "|".join(sorted(map(re.escape, _NUMBERS), key=len, reverse=True))
# Only the dictionary keys use ASCII case folding. With unrestricted re.I a
# long s matches the letter s but lower() cannot recover the dictionary key.
_WORDS: Final = rf"(?a:{_NUMBER}|hundred|thousand)\b"
_HALF: Final = r"(?:[\s-]++and[\s-]++a[\s-]++half\b)"
UNITS: Final[dict[str, tuple[Unit, float]]] = {
    "second": ("hour", 1 / 3600),
    "minute": ("hour", 1 / 60),
    "hour": ("hour", 1),
    "day": ("day", 1),
    "business_day": ("business_day", 1),
    "week": ("week", 1),
    "fortnight": ("week", 2),
    "month": ("month", 1),
    "quarter": ("month", 3),
    "year": ("year", 1),
    "annum": ("year", 1),
}
_SECOND: Final = (
    r"(?a:second)(?=s\b|\s*+(?:$|[.,:;!?)]|(?:of|after|before|from|following|prior|per)\b))"
)
TIME_UNIT: Final = "|".join(
    _SECOND if k == "second" else f"(?a:{k})" for k in UNITS if k != "business_day"
)
_LENGTH: Final = re.compile(
    rf"""(?<![\w.,/+\u2212-])(?:
          (?P<half>half\s++an?)\b
        | (?P<word>(?:a\s++couple\s++of|couple\s++of|(?:an?[\s-]++)?{_WORDS}
              (?:[\s-]++(?:and[\s-]++)?{_WORDS}){{0,8}}+|an?)\b)
          \s*+(?:\(\s*+(?P<paren>\d+(?:,\d{{3}})*)\s*+\))?
        | (?P<digits>\d{{1,3}}(?:,\d{{3}})+|\d+(?:\.\d+)?)
        )
        (?P<more>and\s++a\s++half\b|{_HALF})?
        [\s-]*+(?:(?:calendar|consecutive|full|clear|whole)\s++)?
        (?P<business>(?:business|working|banking)\s++)?
        (?P<unit>{TIME_UNIT})s?\b (?P<after>{_HALF})?""",
    re.I | re.X,
)
_MONTHS: Final = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
_MONTH_NUM: Final = {word: i for i, m in enumerate(_MONTHS, 1) for word in (m, m[:3])}
_MONTH_NUM["sept"] = 9
_MONTH: Final = "(?a:" + "|".join(sorted(_MONTH_NUM, key=len, reverse=True)) + r")\.?"
_YEAR_SEP: Final = r"(?:\s*+,\s*+|\s++)"
_DATE: Final = re.compile(
    rf"(?<![\w./-])(?:(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:(?:day\s+)?of\s+)?({_MONTH}){_YEAR_SEP}(\d{{4}})"
    rf"|({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?{_YEAR_SEP}(\d{{4}})"
    r"|(\d{4}|\d{1,2})(?P<sep>[-/])(\d{1,2})(?P=sep)(\d{4}|\d{1,2}))"
    r"(?!\w|[./-]\d)",
    re.I,
)
_DATE_START: Final = (
    rf"(?:{_MONTH}\s+\d|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:(?:day\s+)?of\s+)?{_MONTH}(?!\w)"
    r"|\d{1,4}[-/.]\d{1,2}[-/.]\d|\d{4}(?=\s*(?:[?.!,]|$)))"
)
_CUTOFF: Final = re.compile(
    r"\b(?:on\s+or\s+(?:before|prior\s+to)|(?:by\s+)?not?\s+later\s+than|by"
    r"|(?P<strict>before|prior\s+to)"
    r"|(?P<other>not\s+(?:before|prior\s+to)|not?\s+(?:earlier|sooner)\s+than|on\s+or\s+after"
    r"|on|after|from|between|until|since|through|as\s+of))\s+(?:the\s+)?"
    r"(?P<qualified>(?:earlier|later|start|end|beginning|close)\s+of\s+)?"
    rf"(?={_DATE_START})",
    re.I,
)
_COUNT_TO_DATE: Final = re.compile(rf"\b(?:{TIME_UNIT})s?\s+$", re.I)
_NOT_DUE: Final = re.compile(r"\b(?:not|never)\s+(?:(?:due|payable)\s+)?$", re.I)
_ALSO_DATE: Final = re.compile(
    rf"\s*(?:,?\s*(?:and|or|to|until|through)\s+|[-\u2013\u2014]\s*){_DATE_START}", re.I
)
_LEADS: Final[tuple[tuple[str, Relation], ...]] = (
    (r"for|during|throughout|through|until|while|between", "during"),
    (r"(?:on|at)\s+or\s+(?:before|by|prior\s+to)|by|not?\s+later\s+than", "by"),
    (
        r"(?:on|at)\s+or\s+after|not?\s+(?:earlier|sooner)\s+than|not\s+(?:before|prior\s+to|until)",
        "not_before",
    ),
    (r"after|from|following|starting|commencing|beginning|more\s+than", "after"),
    (r"before|prior\s+to|in\s+advance\s+of", "before"),
    (r"on|at(?!\s+(?:least|most)\b)|upon|as\s+of|(?:concurrently|simultaneously)\s+with", "on"),
    (r"within|inside|in|not?\s+more\s+than", "within"),
)
_RELATIONS: Final = [(re.compile(rf"\s*(?:{lead})\b", re.I), rel) for lead, rel in _LEADS]
_NOTICE: Final = re.compile(
    r"\b(?:hour|day|week|month|year)(?:s['\u2019]?|['\u2019]s)?\s+"
    r"(?:(?:prior|written|advance|advanced|formal|oral)\s+){0,3}(?:notice|notification)\b",
    re.I,
)
_BEFORE: Final = re.compile(r"\b(?:before|prior\s+to|in\s+advance\s+of)\b", re.I)
_MINIMUM: Final = re.compile(r"\s*(?:at\s+least|not?\s+(?:less|fewer)\s+than)\b", re.I)
_LATEST: Final = re.compile(r"\s*(?:by\s+)?not?\s+later\s+than\b", re.I)
_SCHEDULE: Final = re.compile(
    r"\s*(?:(?P<minimum>at\s+least|not?\s+less\s+than)\s+)?(?:once\s+)?(?:each|every)\s+", re.I
)
_OCCURRENCES: Final = re.compile(
    r"\s*(?:(?:at\s+(?:least|most)|(?:not?\s+)?(?:more|fewer|less)"
    r"(?:\s+(?:often|frequently))?\s+than)\s+)?"
    r"(?:once|twice|(?:[\w-]+\s+|\(\d+\)\s+){1,4}times?)\s+"
    r"(?:(?:in|for|within|during)\s+)?(?:an?|per|each|every|any|the)\b",
    re.I,
)
_PER_PERIOD: Final = re.compile(r"\s+(?:per|each|every)\s+", re.I)
CLOCK: Final = re.compile(
    r"\b(?:\d{1,2}:\d{2}(?::\d{2})?(?![\d:])|\d{1,2}(?:\.\d{2})?\s*[ap]\.?m\b|noon\b|midnight\b"
    r"|(?:close\s+of\s+business|end\s+of\s+day)\b)",
    re.I,
)
CHECK_CLOCK: Final = "Check the time and time zone. A date alone cannot describe this cutoff."
_CALENDAR_POINT: Final = re.compile(
    r"(?:(?:the|this|next)\s+)?(?:"
    r"(?:mon|tues|wednes|thurs|fri|satur|sun)day(?=$|,|\s+at\b)"
    r"|(?:[\w-]+\s+){0,4}(?:date|deadline|anniversary|day)"
    r"|(?:each|every|first|final|last)\s+(?:[\w-]+\s+){0,3}review\s+point"
    r"|closing|completion|expiry|expiration|termination"
    r"|(?:start|end|beginning|close|outset)\s+of)"
    r"\b",
    re.I,
)
_EVENT_WORD: Final = re.compile(
    r"\b(?:acceptance|approval|award|cancellation|closing|closeout|commencement|completion"
    r"|confirmation|consultation|consideration|default|delivery|demand|disclosure|event"
    r"|execution|expiry|expiration|filing|notice|payment|receipt|registration|release|renewal"
    r"|request|review|sale|settlement|shipment|signature|signing|submission|termination"
    r"|transfer|is|has|are|have|was|were)\b",
    re.I,
)
_DOCUMENT_PART: Final = re.compile(
    r"(?:(?:the\s+)?(?:end|start|beginning)\s+of\s+)?(?:(?:the|this)\s+)?"
    r"(?:sections?|sub-?sections?|sub-?paragraphs?|paragraphs?|clauses?|articles?|pages?|lines?)\b",
    re.I,
)
_REFERENCE: Final = re.compile(
    r"(?:which\b|the\s+date\s+covered\b|the\s+time\s+whether\b)|"
    r".{0,60}\b(?:shall|must)\b|\d+:\d+\s+(?:ratio|scale|proportion)\b",
    re.I,
)
_BILLING_EVENT: Final = (
    r"(?:delivery|completion|execution|shipment|signature|signing"
    r"|(?:achievement\s+of|achieving)\s+(?:[\w-]+\s+){0,4}milestones?)"
)
BILLING_POINT: Final = re.compile(rf"upon\s+(?:the\s+)?{_BILLING_EVENT}\b", re.I)
_ON_EVENT: Final = re.compile(
    rf"(?:the\s+|each\s+)?(?:{_BILLING_EVENT}|receipt|payment"
    r"|acceptance|approval|commencement|launch|termination|demand|time\s+(?:of|when))\b",
    re.I,
)
_NAMED_PERIOD: Final = re.compile(
    r"(?:[\w-]+\s+){0,4}(?:time|timeline|timeframe|timetable|term|period|deadline|date)\b", re.I
)
_CHOICE: Final = r"\b(?:(?:earlier|later|sooner)\s+of|first\s+to\s+occur\s+of)\s+"
_EITHER: Final = re.compile(_CHOICE + r"(?:(?!\b(?:shall|must|will)\b)[^.;]){0,100}$", re.I)
_CHOICE_TRIGGER: Final = re.compile(
    r"\b(?:after|following|before|prior\s+to|of|from)\s+(?:the\s+)?" + _CHOICE, re.I
)
_BRANCH: Final = (
    r"(?:(?:(?:upon|by|on)\s+)?(?:at\s+(?:least|most)|not?\s+(?:later|earlier|more|less)\s+than)"
    r"|within|in|by|upon|on|at|before|after|prior\s+to)\s+"
)
_OR: Final = re.compile(
    r"\bor(?:\s+\((?:[a-z]|[ivx]{2,6}|\d{1,2})\))?"
    r"(?:,?\s+\(?(?:if|where)\b[^,.;)]{1,64}[,)])?\s+",
    re.I,
)
_OTHER_DATE: Final = re.compile(r"\bif\s+(?:earlier|later)\b", re.I)
_PREVIOUS: Final = re.compile(rf"{_OR.pattern}(?:{_BRANCH})?(?:the\s+)?$", re.I)
_EARLIER_TIME: Final = re.compile(
    r"\b(?:date|deadline|closing|expiry|immediately|promptly)\b"
    rf"|\b(?:up)?on\s+{_ON_EVENT.pattern}|\bwithin\s+{_NAMED_PERIOD.pattern}",
    re.I,
)
_NEXT: Final = re.compile(r"\s*+[,;]?\s*+\(?\s*+" + _OR.pattern, re.I)
_NEXT_CUE: Final = re.compile(_BRANCH, re.I)
_AS_AGREED: Final = re.compile(
    r"(?:within\s+)?such\s+(?:other|longer|later|further|extended)\s+(?:period|time|date)\s+as\s+"
    r"(?:(?:the\s+)?(?:[\w-]+\s+){1,4})?(?:agreed?|agrees?)\b",
    re.I,
)
_OTHER_PERIOD: Final = re.compile(
    r"(?:(?:such|a|the)\s+)?(?:other|longer|shorter|later|earlier|extended|further)"
    r"\s+(?:period|time|date)\b|(?:later|earlier)\s+(?:as|if)\b"
    r"|(?:immediately|promptly|forthwith|as\s+soon\s+as)\b",
    re.I,
)
_DAY_LEAD: Final = (
    r"(?:(?:on\s+or\s+(?:before|prior\s+to|by)|by|on|at|before|prior\s+to|not?\s+later\s+than"
    r"|such\s+(?:later|earlier)\s+date\s+as)\s+)?"
    rf"(?:{CLOCK.pattern}\.?\s+on\s+)?"
)
_DAY_CLOCK: Final = rf"(?:\s+at\s+{CLOCK.pattern}\.?)?"
_DATE_COMMA: Final = re.compile(rf"{_DAY_CLOCK}\s*,\s*{_DAY_LEAD}", re.I)
_OR_DAY: Final = re.compile(rf"{_DAY_CLOCK}\s*+[,;]?\s*+{_OR.pattern}{_DAY_LEAD}", re.I)
_BY: Final = re.compile(r"\b(?:on|at)\s+or\s+(?:before|prior\s+to|by)\b", re.I)

_DAYS: Final[dict[str, tuple[float, float]]] = {
    "hour": (1 / 24, 1 / 24),
    "day": (1, 1),
    "week": (7, 7),
    "month": (28, 31),
    "year": (365, 366),
}


_HOURS: Final = {"hour": 1, "day": 24, "week": 168}


@dataclass(frozen=True, slots=True)
class Length:
    """A length of time as written, never converted."""

    value: float
    unit: Unit

    def days(self) -> tuple[float, float]:
        """Return the fewest and most calendar days it can come to, leaving out public holidays."""
        if self.unit == "business_day":
            weeks, rest = divmod(self.value, 5)
            low = weeks * 7 + rest
            return (low, low + 2 if rest else low)
        low, high = _DAYS[self.unit]
        if self.unit == "month":
            return (
                max(low * self.value, 30.4 * self.value - 3),
                min(31 * self.value, 30.5 * self.value + 2),
            )
        return (low * self.value, high * self.value)

    def fits(self, limit: Length, *, strict: bool = False) -> str:
        """Return "yes", "no" or "depends" on the calendar. A strict limit excludes equality."""
        fits = lt if strict else le
        if self.unit == limit.unit:
            return "yes" if fits(self.value, limit.value) else "no"
        if self.unit in _HOURS and limit.unit in _HOURS:
            # 2.4 hours and 0.1 days must tie even at a strict boundary.
            mine_h, most_h = (Fraction(str(x.value)) * _HOURS[x.unit] for x in (self, limit))
            return "yes" if fits(mine_h, most_h) else "no"
        if {self.unit, limit.unit} == {"month", "year"}:
            mine, most = (
                Fraction(str(x.value)) * (12 if x.unit == "year" else 1) for x in (self, limit)
            )
            return "yes" if fits(mine, most) else "no"
        low, high = self.days()
        limit_low, limit_high = limit.days()
        if fits(high, limit_low):
            return "yes"
        return "depends" if fits(low, limit_high) else "no"

    def __str__(self) -> str:
        unit = self.unit.replace("_", " ")
        number = f"{self.value:g}"
        return f"{number} {unit}" if self.value == 1 else f"{number} {unit}s"


def _count(words: str) -> float:
    """Return the number that words such as "one hundred and twenty" stand for."""
    total = part = 0
    for word in re.split(r"[\s-]+", words.lower()):
        if word in {"a", "an", "of", "and"}:
            continue
        if word == "couple":
            return 2
        if word == "hundred":
            part = max(part, 1) * 100
        elif word == "thousand":
            total, part = total + max(part, 1) * 1000, 0
        else:
            value = _NUMBERS[word]
            fits = part % 100 == 0 or (part % 100 >= 20 and part % 10 == 0 and value < 10)
            if not fits:  # "twenty or thirty": two numbers, of which the last counts
                total = part = 0
            part += value
    return 1 if words.lower() in {"a", "an"} else total + part


def read_length(text: str, *, at: int | None = None) -> tuple[Length, Range] | None:
    """Return the first length of time and its range, or require one to start at ``at``."""
    # Passage searches often test every sentence in a contract. The grammar
    # always requires a literal unit, even after a count written in words.
    if at is None and 48 <= len(text) <= 8192:
        lower = text.lower()
        if not any(unit in lower for unit in UNITS):
            return None
    match = _LENGTH.search(text) if at is None else _LENGTH.match(text, at)
    if not match:
        return None
    digits = match["digits"] or match["paren"]
    if match["half"]:
        value = 0.5
    else:
        value = float(digits.replace(",", "")) if digits else _count(match["word"])
        if match["paren"] and value != _count(match["word"]):
            return None
    if match["more"] or match["after"]:
        value += 0.5
    unit = match["unit"].lower()
    if match["business"]:
        if unit != "day":
            return None  # "two working weeks" has no agreed length
        unit = "business_day"
    name, scale = UNITS[unit]
    value *= scale
    if not isfinite(value):
        return None
    return Length(value, name), match.span()


def read_date(text: str) -> tuple[date, Range] | None:
    """Return the first full calendar date in a text, and where it is."""
    for match in _DATE.finditer(text):
        day, month, year, us_month, us_day, us_year, a, _, b, c = match.groups()
        try:
            if not a:
                name = (month or us_month).lower().rstrip(".")
                found = date(int(year or us_year), _MONTH_NUM[name], int(day or us_day))
            elif len(a) == 4 and len(c) <= 2:
                found = date(int(a), int(b), int(c))
            elif len(c) == 4 and len(a) <= 2:
                # Without a locale only one ordering may be possible.
                first, second = int(a), int(b)
                if first != second and max(first, second) <= 12:
                    continue
                found = date(int(c), min(first, second), max(first, second))
            else:
                continue
        except ValueError:
            continue
        return found, match.span()
    return None


def last_day(day: date, *, before: bool) -> date | None:
    """Return the last calendar day allowed by 'before' or 'by' a given date."""
    if not before:
        return day
    return date.fromordinal(day.toordinal() - 1) if day > date.min else None


def date_choices(text: str, dates: Iterable[Range]) -> set[Range]:
    """Find all dates in 'by A, B or C', even if read as separate deadlines."""
    choices: set[Range] = set()
    pending: list[Range] = []
    for a, b in pairwise(sorted(dates)):
        if _DATE_COMMA.fullmatch(text, a[1], b[0]):
            pending.append(a)
            continue
        if _OR_DAY.fullmatch(text, a[1], b[0]):
            choices.update(pending)
            choices.update((a, b))
        pending.clear()
    return choices


def _another_limit(text: str, join: str) -> bool:
    """Distinguish 'or by Friday' from 'or by bank transfer'."""
    text = _BY.sub("by", text)
    if _AS_AGREED.match(text):
        return False  # The stated limit holds until the parties agree another.
    cue = _NEXT_CUE.match(text)
    body = text[cue.end() :] if cue else text
    return bool(
        read_length(body, at=0)
        or _DATE.match(body)
        or _OTHER_PERIOD.match(body)
        or (_OTHER_DATE.search(join) and _CALENDAR_POINT.match(body))
        or (cue and (_CALENDAR_POINT.match(body) or CLOCK.match(body)))
        or (cue and cue[0].strip().lower() == "within" and _NAMED_PERIOD.match(body))
        or (cue and cue[0].strip().lower() in ("on", "upon") and _ON_EVENT.match(body))
    )


def competing_time(before: str, words: str, after: str) -> bool:
    """Check for competing limits, keeping one limit on alternative events."""
    before = _BY.sub("by", before)
    if _EITHER.search(before):
        return True
    if previous := _PREVIOUS.search(before):
        earlier = before[: previous.start()]
        if read_date(earlier) or read_length(earlier) or _EARLIER_TIME.search(earlier):
            return True
    # A reader can stop at the first date in 'by A, B or C'.
    pos = 0
    while (comma := _DATE_COMMA.match(after, pos)) and (item := _DATE.match(after, comma.end())):
        pos = item.end()
    if (following := _NEXT.match(after, pos)) and _another_limit(
        after[following.end() :], following[0]
    ):
        return True
    # '30 days after the earlier of A or B' gives the same offset for both.
    if choice := _CHOICE_TRIGGER.search(words):
        words = words[: choice.start()]
    words = _BY.sub("by", words)
    if not _OR.search(words):
        return False
    first = _DATE.search(words)
    anchor = first.end() if first and _LENGTH.search(words, 0, first.start()) else None
    for link in _OR.finditer(words):
        other = words[link.end() : link.end() + 120]
        # '30 days after A or B' can name two dates as the same trigger.
        if anchor is not None and anchor < link.start() and _DATE.match(other):
            continue
        if _another_limit(other, link[0]):
            return True
    return False


def read_cutoff(text: str) -> tuple[date | None, str, str | None]:
    """Read one explicit upper date limit and return the remaining words or a problem."""
    cue = _CUTOFF.search(text)
    if not cue:
        return None, text, None
    if (
        cue["other"]
        or cue["qualified"]
        or _COUNT_TO_DATE.search(text, 0, cue.start())
        or _NOT_DUE.search(text, 0, cue.start())
    ):
        return None, text, 'Calendar searches need an upper limit such as "by" or "before" a date.'
    if CLOCK.search(text):
        return None, text, "Calendar searches can compare dates only to the day."
    raw = _DATE.match(text, cue.end())
    parsed = read_date(raw[0]) if raw else None
    if not raw or not parsed:
        return None, text, "Use a complete, unambiguous date such as 2027-06-30."
    if (
        _DATE.search(text, 0, cue.start())
        or _DATE.search(text, raw.end())
        or _ALSO_DATE.match(text, raw.end())
        or _CUTOFF.search(text, raw.end())
    ):
        return None, text, "Use a single calendar cutoff for this search."
    cutoff = last_day(parsed[0], before=bool(cue["strict"]))
    if cutoff is None:
        return None, text, "The requested cutoff precedes the earliest calendar date."
    return cutoff, f"{text[: cue.start()]} {text[raw.end() :]}", None


def frequency_only(text: str) -> bool:
    """Return whether a count is only a frequency or a service rate."""
    if _SCHEDULE.match(text):
        return False  # 'every six months' sets an interval
    length = _LENGTH.match(text)
    return bool(_OCCURRENCES.match(text) or (length and _PER_PERIOD.match(text, length.end())))


def _clock(text: str) -> bool:
    """Check time-of-day bounds even for digits outside the ASCII range."""
    match = CLOCK.match(text)
    if not match:
        return False
    values = [int(n) for n in re.findall(r"\d+", match[0])]
    if not values:
        return True
    if any(n >= 60 for n in values[1:]):
        return False
    return values[0] < 24 if ":" in match[0] else 1 <= values[0] <= 12


def _names_event(cue: str, relation: Relation, body: str) -> bool:
    """Do not turn 'by the Buyer', 'on the first floor' or a cross-reference into a time."""
    if cue == "as of" or _DOCUMENT_PART.match(body) or _REFERENCE.match(body):
        return False
    return bool(
        relation == "before"
        or _CALENDAR_POINT.match(body)
        or _clock(body)
        or (relation in ("within", "during") and _NAMED_PERIOD.match(body))
        or (relation in ("after", "not_before", "during") and _EVENT_WORD.search(body, 0, 100))
        or (relation == "on" and _ON_EVENT.match(body))
        or cue in ("simultaneously with", "concurrently with")
    )


def event_trigger(text: str) -> Range | None:
    """Read the anchor in a duty's timing phrase if no date or length was found."""
    for pattern, relation in _RELATIONS:
        if lead := pattern.match(text):
            body = text[lead.end() :].lstrip()
            cue = " ".join(lead[0].lower().split())
            if body and _names_event(cue, relation, body):
                return len(text) - len(body), len(text)
            break
    return None


def read_relation(text: str) -> Relation:
    """How a phrase uses its length or date: "within", "by", "during" and so on."""
    if schedule := _SCHEDULE.match(text):
        return "within" if schedule["minimum"] else "on"
    if (notice := _NOTICE.search(text)) and not read_length(text[: notice.start()]):
        return "at_least_before"  # 'ten days' notice', unlike 'ten days after notice'
    if _MINIMUM.match(text):
        return "at_least_before" if _BEFORE.search(text) else "after"
    if _LATEST.match(text) and read_length(text):
        return "at_least_before" if _BEFORE.search(text) else "within"
    for pattern, relation in _RELATIONS:
        if pattern.match(text):
            return relation
    if _BEFORE.search(text):
        return "before"
    return "within"
