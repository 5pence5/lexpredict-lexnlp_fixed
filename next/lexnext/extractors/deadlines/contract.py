"""What the contract itself says about counting time.

Three things matter for a due date: how the contract defines a Business Day,
what happens when a due date falls on another day, and which dates its defined
terms stand for ("dated as of March 5, 2020 (the "Effective Date")").
"""

# ruff: noqa: RUF001  # contracts use curly quotes
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Final, Literal

from lexnext.core.values import DateValue

from .calendars import BusinessCalendar, get_calendar, joint
from .dates import DateMention
from .places import match_places
from .scan import PeriodItem

type Roll = Literal["next", "previous", "modified_next"]
type RollScope = Literal["payment", "notice", "any"]


@dataclass(frozen=True, slots=True)
class BusinessDayRule:
    """A contract's definition of Business Day, matched to built-in calendars."""

    start: int
    end: int
    term: str
    calendars: tuple[str, ...]
    """Codes that ``get_calendar`` accepts. All of them must be open."""
    unknown_places: tuple[str, ...]
    """Places the definition names that have no built-in calendar."""
    weekend: tuple[int, ...] = (5, 6)
    """Weekdays that are never business days. Monday is 0."""
    notes: tuple[str, ...] = ()
    """What the calendar leaves out of the definition."""

    def calendar(self) -> BusinessCalendar:
        """Return the joint calendar of the places that are known."""
        known = joint(*(get_calendar(code) for code in self.calendars))
        return replace(known, weekend=frozenset(self.weekend))


@dataclass(frozen=True, slots=True)
class RollRule:
    """What happens to a date that is not a Business Day."""

    start: int
    end: int
    roll: Roll
    scope: RollScope
    subject: str | None = None
    """The one date the clause is about, such as "Closing Date". ``None`` for any due date."""


@dataclass(frozen=True, slots=True)
class DefinedDate:
    """A defined term that stands for a calendar date."""

    start: int
    end: int
    term: str
    date: DateValue
    date_start: int
    date_end: int


@dataclass(frozen=True, slots=True)
class DefinedPeriod:
    """A defined term for a date that is counted from another: "Outside Date"."""

    term: str
    item: PeriodItem


@dataclass(frozen=True, slots=True)
class ContractTime:
    """Everything the contract says about counting time."""

    business_days: tuple[BusinessDayRule, ...] = ()
    rolls: tuple[RollRule, ...] = ()
    defined_dates: tuple[DefinedDate, ...] = ()
    defined_periods: tuple[DefinedPeriod, ...] = ()

    def in_roll(self, position: int) -> bool:
        """Return whether a position is inside a roll clause, where no deadline is set."""
        return any(rule.start <= position < rule.end for rule in self.rolls)


_DEFINITION: Final = re.compile(
    r"[\"“”](?P<term>(?:business|working|banking|trading)\s+days?)[\"“”]\s*(?:\([^)]{0,80}\)\s*)?"
    r"(?:shall\s+mean|means?|refers?\s+to|is\s+defined\s+as|shall\s+refer\s+to|:)\s*",
    re.IGNORECASE,
)
_DEFINITION_END: Final = re.compile(
    r"\.(?=\s+[A-Z\"“(]|\s*$|\s*\n)|;(?!\s*(?:and\s+|or\s+)?\([a-z\d]{1,4}\))(?=\s+[A-Z\"“(]|\s*$|\s*\n)"
    r"|\n\s*\n|\n(?=\s*[\"“])"
)
_ABBREVIATED: Final = re.compile(r"\b(?:U\.S|U\.K|U\.S\.A|St|Inc|No|N\.A|[ap]\.m|D\.C)$")

_WEEKDAYS: Final = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY: Final = "|".join(_WEEKDAYS)
_OPEN_RANGE: Final = re.compile(
    rf"\b(?P<first>{_WEEKDAY})s?\s*(?:to|through|thru|-|–|until)\s*(?P<last>{_WEEKDAY})",
    re.IGNORECASE,
)
_INCLUDING: Final = re.compile(
    rf"\bincluding\s+(?:any\s+|a\s+)?(?P<days>(?:(?:{_WEEKDAY})s?(?:\s*,\s*|\s+and\s+|\s+or\s+)?)+)",
    re.IGNORECASE,
)
_NAMED_DAY: Final = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s+)?(?:January|February|March|April|June|July|August|September|October|"
    r"November|December)\b(?:\s+\d{1,2})?|\b(?:Christmas|New\s+Year|Easter|Thanksgiving)\b"
)

_BD: Final = r"(?:business|working|banking)\s+day"
_ROLL_IF: Final = re.compile(
    r"(?:(?:falls?|falling|occurs?|due|is|are|be|ends?|expires?|day)\s+(?:due\s+)?(?:on\s+)?(?:a\s+day\s+)?(?:(?:that|which)\s+)?"
    rf"(?:is\s+|on\s+)?(?:(?:not\s+(?:on\s+)?a|other\s+than\s+a|not\s+be\s+a)\s+{_BD}|a\s+non-{_BD})"
    r"|(?:on|is)\s+(?:a\s+)?(?:weekend|saturday)[^.;]{0,80}?(?:holiday|sunday|business\s+day))",
    re.IGNORECASE,
)
_OF_THAT: Final = r"\s+(?:immediately\s+|next\s+)?"
_FORWARD: Final = re.compile(
    rf"\b(?:next|following|succeeding|first)\s+(?:(?:succeeding|following|occurring|subsequent)\s+)?"
    rf"(?:day\s+(?:that|which)\s+is\s+an?\s+)?{_BD}(?!{_OF_THAT}(?:before|preceding|prior))"
    rf"|\b{_BD}{_OF_THAT}(?:following|after|succeeding|thereafter)\b",
    re.IGNORECASE,
)
_BACKWARD: Final = re.compile(
    rf"\b(?:preceding|previous|prior)\s+(?:day\s+(?:that|which)\s+is\s+an?\s+)?{_BD}"
    rf"|\b{_BD}{_OF_THAT}(?:before|preceding|prior)\b",
    re.IGNORECASE,
)
_NOT_THIS: Final = re.compile(r"\bnot\b(?!.*\bbut\b)[^,.;]*$", re.IGNORECASE | re.DOTALL)
_UNLESS_MONTH: Final = re.compile(
    r"\bunless\b[^.;]{0,80}\bmonth\b|\bexcept\s+(?:that\s+)?(?:if|where|when)\b[^.;]{0,80}\bmonth\b",
    re.IGNORECASE,
)
_CONVENTION: Final = re.compile(
    r"\b(?:modified\s+following)\s+(?:business\s+day\s+)?(?:convention|adjustment)|\bmodified\s+following\s+business\s+day\b",
    re.IGNORECASE,
)
_ROLL_END: Final = re.compile(r"[.;](?=\s|$)|\n\s*\n")
_CARRIES_ON: Final = re.compile(
    r"[.;]\s+(?:however|provided|but|except|if\s+(?:that|the\s+(?:next|following)))\b[^.;]{0,250}\bmonth\b",
    re.IGNORECASE,
)
_ROLL_SUBJECT: Final = re.compile(
    r"\b(?i:if|where|when|should|in\s+the\s+event(?:\s+that)?)\s+(?:the\s+|any\s+|such\s+|an?\s+)?"
    r"(?P<subject>[A-Z][\w-]+(?:\s+[A-Z][\w-]+){0,3})\s+(?:shall\s+|would\s+|will\s+|should\s+)?(?:otherwise\s+)?$"
)
_ANY_DUE_DATE: Final = re.compile(r"payment|due|performance|business|party", re.IGNORECASE)

_TERM_AFTER: Final = re.compile(
    r"\s*,?\s*(?:\((?:the|this|its|hereinafter|herein|collectively|such\s+date(?:\s+being)?|,|\s|called|referred|to|as|date)*\s*"
    r"[\"“”](?P<term>[A-Z][\w’' -]{2,40})[\"“”][^)]{0,40}\)?)"
)
_TERM_BEFORE: Final = re.compile(
    r"[\"“”](?P<term>[A-Z][\w’' -]{2,40}(?:Date|Deadline|Closing|Day))[\"“”]\s*"
    r"(?:(?:shall\s+)?(?:mean|be)s?|is|:)\s*(?:on\s+)?$"
)


_TERM_BEFORE_PERIOD: Final = re.compile(
    r"[\"“”](?P<term>[A-Z][\w’' -]{2,40})[\"“”]\s*(?:(?:shall\s+)?(?:mean|be)s?|is|:)\s*"
    r"(?:the\s+)?(?:(?:date|day)\s+)?(?:(?:that|which)\s+is\s+|falling\s+)?(?:the\s+)?$"
)
_NOT_A_DATE_TERM: Final = re.compile(r"Agreement|Contract|Party|Company|Buyer|Seller|Period|Term\b")
_NO_HOLIDAYS: Final = (
    "the definition matches no built-in holiday calendar, so only weekends are skipped"
)
_MAX_CLAUSE: Final = 350


def _definition_end(text: str, start: int) -> int:
    end = min(len(text), start + 900)
    for match in _DEFINITION_END.finditer(text, start, end):
        if not _ABBREVIATED.search(text, start, match.start()):
            end = match.start()
            break
    while end > start and text[end - 1].isspace():
        end -= 1
    return end


def _weekend(words: str) -> tuple[int, ...]:
    """Return the weekdays the definition closes."""
    if span := _OPEN_RANGE.search(words):
        first, last = (_WEEKDAYS.index(span[name].lower()) for name in ("first", "last"))
        is_open = {(first + step) % 7 for step in range((last - first) % 7 + 1)}
        return tuple(day for day in range(7) if day not in is_open) if len(is_open) < 7 else ()
    added = {
        _WEEKDAYS.index(day.lower())
        for match in _INCLUDING.finditer(words)
        for day in re.findall(_WEEKDAY, match["days"], re.IGNORECASE)
    }
    outside = _INCLUDING.sub(" ", words)
    closed = {_WEEKDAYS.index(day.lower()) for day in re.findall(_WEEKDAY, outside, re.IGNORECASE)}
    if not closed or re.search(r"\bweekend", outside, re.IGNORECASE):
        closed |= {5, 6}
    return tuple(sorted(closed - added))


def _business_day_rule(text: str, match: re.Match[str]) -> BusinessDayRule | None:
    end = _definition_end(text, match.end())
    words = text[match.end() : end]
    if not re.search(rf"\b(?:{_WEEKDAY}|weekend|holiday|bank|open)", words, re.IGNORECASE):
        return None  # "has the meaning given in the Credit Agreement"
    codes, unknown = match_places(words)
    notes = []
    if unknown:
        notes.append(f"holidays in {', '.join(unknown)} are not included")
    elif not codes and re.search(r"\b(?:holiday|bank|open|clos)", words, re.IGNORECASE):
        notes.append(_NO_HOLIDAYS)
    if _NAMED_DAY.search(words):
        notes.append("days the definition names by date are not read")
    weekend = _weekend(words)
    if 5 not in weekend:
        notes.append("Saturdays count as business days, as the definition is worded")
    term = " ".join(match["term"].split())
    return BusinessDayRule(
        match.start(), end, term, codes or ("WEEKENDS",), unknown, weekend, tuple(notes)
    )


def _first_direction(pattern: re.Pattern[str], clause: str) -> re.Match[str] | None:
    for match in pattern.finditer(clause):
        if not _NOT_THIS.search(clause[: match.start()]):
            return match
    return None


def _roll_rule(text: str, condition: re.Match[str]) -> RollRule | None:
    begin = condition.end()
    limit = min(len(text), begin + _MAX_CLAUSE)
    stop = _ROLL_END.search(text, begin, limit)
    end = stop.start() if stop else limit
    if stop and (more := _CARRIES_ON.match(text, stop.start())):
        after = _ROLL_END.search(text, more.end(), more.end() + _MAX_CLAUSE)
        end = after.start() if after else more.end()
    clause = text[begin:end]
    forward, backward = (_first_direction(p, clause) for p in (_FORWARD, _BACKWARD))
    first = min((m for m in (forward, backward) if m), key=lambda m: m.start(), default=None)
    if first is None:
        return None
    roll: Roll = "next" if first is forward else "previous"
    last = first.end()
    if first is forward:
        month = re.search(r"\bmonth\b", clause[first.start() :], re.IGNORECASE)
        unless = _UNLESS_MONTH.search(clause, first.end())
        if (backward and month) or unless:
            roll = "modified_next"
            last = max(m.end() for m in (first, backward, unless) if m)
    near = text[max(0, condition.start() - 200) : begin + last]
    subject = _ROLL_SUBJECT.search(text, max(0, condition.start() - 80), condition.start())
    name = " ".join(subject["subject"].split()) if subject else None
    if name and _ANY_DUE_DATE.search(name):
        name = None
    return RollRule(condition.start(), begin + last, roll, _roll_scope(near), name)


def _roll_scope(near: str) -> RollScope:
    if re.search(
        r"\b(?:facsimile|fax\w*|e-?mail|sent|transmi\w+|deemed\s+(?:\w+\s+){0,3}(?:given|received|effective))\b",
        near,
        re.IGNORECASE,
    ):
        return "notice"
    if re.search(r"\bpa(?:y|yment|yments|yable|id)\b", near, re.IGNORECASE) and not re.search(
        r"\b(?:any|other)\s+(?:act|action|date|period|obligation|performance)\b",
        near,
        re.IGNORECASE,
    ):
        return "payment"
    return "any"


def _defined_periods(text: str, periods: Sequence[PeriodItem]) -> list[DefinedPeriod]:
    found = []
    for item in periods:
        if item.link is None or item.link.trigger is None or item.link.relation == "notice":
            continue
        start, end = item.quantity.start, max(item.quantity.end, item.link.trigger[1])
        named = _TERM_AFTER.match(text, end) or _TERM_BEFORE_PERIOD.search(
            text, max(0, start - 110), start
        )
        if named and not _NOT_A_DATE_TERM.search(named["term"]):
            found.append(DefinedPeriod(" ".join(named["term"].split()), item))
    return found


def read_contract_time(
    text: str, dates: tuple[DateMention, ...], periods: Sequence[PeriodItem] = ()
) -> ContractTime:
    """Read the contract's own rules about time.

    With ``periods``, terms such as "Outside Date" that are counted from another
    date are found too, and are not mistaken for that date.
    """
    definitions = [
        rule for match in _DEFINITION.finditer(text) if (rule := _business_day_rule(text, match))
    ]
    rolls = [roll for match in _ROLL_IF.finditer(text) if (roll := _roll_rule(text, match))]
    rolls += [
        RollRule(match.start(), match.end(), "modified_next", "any")
        for match in _CONVENTION.finditer(text)
    ]
    rolls.sort(key=lambda rule: rule.start)
    counted = _defined_periods(text, periods)
    inside = [
        item.link.trigger
        for item in periods
        if item.link and item.link.trigger and item.link.relation != "notice"
    ]

    defined = []
    for mention in dates:
        value = mention.value
        if value is None or value.year is None or value.month is None or value.day is None:
            continue
        if any(start <= mention.start and mention.end == end for start, end in inside):
            continue  # "90 days after March 2, 2026 (the "Outside Date")"
        after = _TERM_AFTER.match(text, mention.end)
        before = (
            None if after else _TERM_BEFORE.search(text, max(0, mention.start - 90), mention.start)
        )
        found = after or before
        if found is None or _NOT_A_DATE_TERM.search(found["term"]):
            continue
        start = min(mention.start, found.start())
        term = " ".join(found["term"].split())
        defined.append(
            DefinedDate(
                start,
                max(mention.end, found.end("term") + 1),
                term,
                value,
                mention.start,
                mention.end,
            )
        )
    return ContractTime(tuple(definitions), tuple(rolls), tuple(defined), tuple(counted))


def plain_date(value: DateValue) -> date | None:
    """Return a ``date``, or ``None`` when the text gives only part of one."""
    if value.year is None or value.month is None or value.day is None:
        return None
    return date(value.year, value.month, value.day)
