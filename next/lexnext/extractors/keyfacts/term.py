# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""Reading when a contract ends, whether it renews, and how a renewal is stopped."""

from __future__ import annotations

import calendar
import re
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal
from itertools import pairwise
from typing import Final, Literal

from lexnext import DateValue, DurationValue
from lexnext.extractors.deadlines.quantities import COUNT, RESTATED, read_count

from .scope import names_another, speaks_of_another
from .values import EndValue, RenewalValue


@dataclass(frozen=True, slots=True)
class Dated:
    """A date in the text."""

    start: int
    end: int
    value: DateValue
    alternatives: tuple[DateValue, ...] = ()


@dataclass(frozen=True, slots=True)
class Lasting:
    """A length of time in the text."""

    start: int
    end: int
    value: DurationValue | None
    """``None`` when the number is blank."""
    doubt: str | None = None
    """A reason this quantity cannot safely set a date."""
    clear: bool = False
    """Both end days must be left out of the interval."""
    maximum: DurationValue | None = None
    """The longer duration if this is a window."""
    lower_open: bool = False
    upper_open: bool = False


def lengths_in(lengths: Sequence[Lasting], start: int, end: int) -> Sequence[Lasting]:
    """Select lengths starting in [start, end), preserving ties and source order."""
    low = bisect_left(lengths, start, key=lambda item: item.start)
    high = bisect_left(lengths, end, lo=low, key=lambda item: item.start)
    return lengths[low:high]


@dataclass(frozen=True, slots=True)
class Times:
    """All that other extractors know about time in a contract."""

    dates: Sequence[Dated]
    lengths: Sequence[Lasting]
    made: Dated | None = None
    """The day the contract is dated."""
    starts: Dated | None = None
    """The day it takes effect."""
    loan: bool = False
    """Whether it is a loan or a note, which ends on the day it falls due."""
    windows: Sequence[Lasting] = ()
    """The shorter length of each range: 30 days of "not less than 30 nor more than 90 days"."""

    def doubt_at(self, part: tuple[int, int] | None) -> str | None:
        """Return the warning for the chosen length, never one for a nearby duration."""
        if part is not None:
            a, b = part
            for item in lengths_in(self.lengths, a, a + 1):
                if item.end == b and item.doubt:
                    return item.doubt
        return None


@dataclass(frozen=True, slots=True)
class EndFind:
    """What one sentence says about the end."""

    value: EndValue
    score: int
    doubt: str | None = None
    worked_out: bool = False
    part: tuple[int, int] | None = None
    """The words for the end or the length."""
    alternatives: tuple[EndValue, ...] = ()

    @classmethod
    def stated(cls, day: Dated, score: int, doubt: str | None = None) -> EndFind:
        """Keep other readings of this particular date, even for a form or extension."""
        return cls(
            EndValue("date", day.value),
            score,
            doubt,
            part=(day.start, day.end),
            alternatives=tuple(EndValue("date", other) for other in day.alternatives),
        )

    @property
    def date_doubt(self) -> str | None:
        """Explain the two readings of a date used directly or as a starting point."""
        if not self.alternatives:
            return None
        which = "start" if self.value.start else "end"
        readings = [
            day.isoformat()
            for value in (self.value, *self.alternatives)
            if (day := whole(value.start or value.date))
        ]
        return f"the {which} date could mean {' or '.join(readings)}"


@dataclass(frozen=True, slots=True)
class RenewalFind:
    """What one sentence says about renewal."""

    value: RenewalValue
    score: int
    part: tuple[int, int] | None = None
    max_renewals: int | None = None
    doubt: str | None = None


_PAPER: Final = (
    r"(?:agreement|contract|lease|licen[cs]e|franchise|venture|arrangement|appointment|engagement|deed|mandate|"
    r"memorandum(?:\s+of\s+understanding)?|mou(?!\s+agreement)|cooperation|employment|sponsorship|amendment|addendum|stipulation|term\s+sheet|escrow(?!\s+(?:agent|account|amount|fund|deposit|agreement))|sub-?lease|guarant(?:y|ee))"
)
_SUBJECT: Final = re.compile(
    rf"\b(?P<first>(?:initial|original|primary|base|basic|first|fixed)\s+"
    r"(?:(?:fixed|contract|agreement|lease|licen[cs]e|franchise|service|subscription|employment|"
    r"\w+[- ]year)\s+){0,2}?(?:term|period|duration)\b)"
    rf"|\b(?P<whole>(?:term|duration|period|validity)\s+(?:of\s+(?:the\s+)?validity\s+)?of\s+(?:this|the|your|such|his|her|their|\w+(?:['’]s|s['’]))\s+(?:[\w-]+\s+){{0,4}}?{_PAPER}\b"
    rf"|(?:this|the)\s+(?:(?!(?:of|to|in|for|and|or|under|by|with|on|from)\b)[\w’'-]+\s+){{0,4}}?{_PAPER}(?:['’]s\s+(?:term|duration))?\b"
    r"|this\s+(?:\w+\s+){0,2}?letter\b"
    rf"|(?:{_PAPER}|effective|exclusivity|service|services)\s+(?:term|period)\b)"
    r"|(?P<job>\b(?:employment|engagement|appointment)\s+(?:of|with|by|as|hereunder)\b"
    r"|\b(?:your|his|her|their|\w+(?:['’]s|s['’]))\s+employment\b(?=[^,.;]{0,80}?\b(?:shall|will|is|commence[sd]?|began|continues?)\b))"
    r"|(?P<term>(?:\bthe\s+)?[\"“”']?\bterm\b[\"“”']?(?!\s+(?:sheet|loan)|\s+of\s+(?:(?:the|such|any|each|your|this|an?)\s+)?(?:[\w-]+\s+){0,2}?(?:options?|awards?|warrants?|sars?|patents?)\b))"
    r"|(?P<other>^\W*it(?=\s+(?:shall|will)\b)|\b(?:rights|obligations|covenants|licen[cs]es?)\s+(?:\w+\s+){0,4}?(?:hereunder|granted|pursuant|under\s+this\s+\w+|contained\s+herein|set\s+forth\s+herein|herein)\b|\brights(?=\s+under\s+this\b)|\b(?:this|the)\s+plan\b|\bthis\s+(?:warrant|option|policy)\b)",
    re.IGNORECASE,
)
_ASIDE: Final = re.compile(
    r"\([^()]{0,160}\)"
    r"|(?:,\s*|\b)(?:and\s*,?\s*)?(?:unless|except\s+as|subject\s+to(?!\s+(?:automatic|successive|renew|exten))|if\s+not)\b(?:(?!\b(?:this|the)\s+(?:initial\s+)?(?:agreement|term)\s+(?:shall|will|is))[^,;]){0,260},"
    r"|\bunless\s+(?:sooner|earlier|previously)\s+terminated,[^;.]{0,120}?,(?=\s+(?:through|until|for|on)\b)"
    r"|\bunless\s+(?:sooner|earlier|otherwise|previously)\s+terminated(?:\s+(?:as|in|under|pursuant|by)\b[^,;.]{0,80}?(?=\s+(?:shall|will|and|,)))?",
    re.IGNORECASE,
)
_SAYS: Final = re.compile(
    r"\b(?:commenc\w+|begin\w*|start\w*|effective|remain\w*|continu\w+|in\s+(?:full\s+)?(?:force|effect)|shall\s+(?:be|have|run|last|end|expire|extend|terminate)|"
    r"will\s+(?:be|have|run|last|end|expire|extend|terminate)|is|means?|lasts?|runs?|has|expires?|ends?|terminates?|for\s+an?|valid)\b|:|[\"”]\s",
    re.IGNORECASE,
)
_NOT_THE_TERM: Final = re.compile(
    r"\b(?:surviv\w+|confidential\w*|warrant(?:y|ies)|severance|compet\w+|solicit\w*|records|audit\w*|insurance|invoices?|payable|payments?\s+shall|"
    r"escrow|statute|limitation|cure[ds]?|breach|default|interest|indemnif\w+|sell-off|wind-?down|"
    r"following\s+(?:the\s+)?(?:expiration|termination)|after\s+(?:the\s+)?(?:expiration|termination|end))\b",
    re.IGNORECASE,
)
_RENEWS: Final = re.compile(
    r"\b(?:renew\w*|prolong\w*|roll(?:s|ed)?\s+over|extend(?:ed|s)?|extensions?|thereafter|successive|additional|year[\s-]+to[\s-]+year|month[\s-]+to[\s-]+month)\b",
    re.IGNORECASE,
)
_LATER: Final = re.compile(
    r"\b(?:renew\w*|prolong\w*|roll(?:s|ed)?\s+over|(?:be|is|automatically|may|and|or)\s+(?:\w+\s+)?extend(?:ed|s)?|extensions?|(?<!years\s)(?<!year\s)(?<!months\s)thereafter\s+(?!commenc|for\s+(?:an?|the)\s+(?:initial\s+)?(?:period|term)\b)|"
    r"successive|additional|further\s+(?:periods?|terms?)|year[\s-]+to[\s-]+year|month[\s-]+to[\s-]+month|provided,?\s+(?:however|that)|unless)\b",
    re.IGNORECASE,
)
_UNTIL: Final = re.compile(
    r"\b(?:until|through(?:\s+to)?|till|to|ends?|ending|end(?:ed)?|expir\w+|terminat\w+|conclud\w+|clos\w+|no\s+later\s+than)\s*[,:]?\s+"
    r"(?:(?:on|upon|as\s+of|at|and|including|automatically|midnight|the|close|of|business|11:59|12:00|a\.?m\.?|p\.?m\.?|\w+\s+time,?|scheduled|to|end|by)\s+){0,8}$",
    re.IGNORECASE,
)
_FOR: Final = re.compile(
    r"(?:\b(?:for|of|is|be|has|have|a|an|the|last|least|in|until|expires?|end|ends|ending|terminates?|concluding|on|upon|full|means|continue|extend|exceed|fixed|term|period|through|primary|initial|minimum|total|duration)|[:\"”])\s+"
    r"(?:(?:approximately|at|least|a|an|the|for|period|term|of|initial|total|full|first|next|on|day|date|before|prior|to|immediately|preceding|end|conclusion|completion)\s+){0,8}[(\[]?$",
    re.IGNORECASE,
)
_NOT_A_LENGTH: Final = re.compile(
    r"\s+of\s+(?:the|each)\s+(?:project|implementation|funding|work|construction)\s+(?:period|programme|program|plan)\b|\s*(?:['’]\s*)?(?:prior|advance|written|before|notice|in\s+advance|of\s+(?:receipt|the\s+date\s+of\s+receipt))\b",
    re.IGNORECASE,
)
_OPEN: Final = re.compile(
    r"\buntil\s+(?:an?\s+|the\s+)?(?:written\s+)?notice\s+(?:revoking|terminating|cancel\w+|of\s+(?:its\s+)?(?:revocation|termination|cancellation))\b|"
    r"\buntil\s+(?:and\s+unless\s+)?(?:(?:it|this\s+\w+|the\s+\w+|same)\s+(?:is|has\s+been|shall\s+be)\s+)?(?:so\s+|earlier\s+|sooner\s+|otherwise\s+|duly\s+)?"
    r"(?:terminat\w+|cancel\w+|revoked|(?:either|any|one|a)\s+(?:of\s+the\s+)?part(?:y|ies)\b[^.;]{0,60}\b(?:terminat\w+|notice|cancel\w+))"
    r"|\buntil\s+(?:its\s+|their\s+)?termination\s+(?:as|in|under|pursuant|of\s+this)\b"
    r"|\bexcept\s+as\s+(?:it\s+)?(?:may\s+be\s+)?terminated\b"
    r"|\b(?:indefinite(?:ly)?|perpetual(?:ly)?|in\s+perpetuity|evergreen|no\s+fixed\s+(?:term|end))\b",
    re.IGNORECASE,
)
_MONTHLY: Final = re.compile(
    r"(?:month|year|week)[\s-]+to[\s-]+(?:month|year|week)\b", re.IGNORECASE
)
# "will expire on __________, ____"
_GAP: Final = re.compile(
    r"\b(?:until|through|(?:end|expir|terminat)\w*\s+(?:in\s+full\s+)?on)\s+(?:and\s+including\s+)?"
    r"(?:the\s+)?(?:[A-Z][a-z]+\s*)?(?:_{2,}|\[\s*[_●•*]*\s*\])"
)
# "through the end of the Purchase Term, or until earlier terminated"
_TO_ITS_END: Final = re.compile(
    r"\b(?:through|until|to)\s+(?:the\s+)?(?:end|expir\w+|completion)\s+of\s+the\s+(?:\w+\s+){1,3}?(?:term|period)\b",
    re.IGNORECASE,
)
_EVENT: Final = re.compile(
    r"\b(?:until|(?:(?:expire|end|terminate|conclude)s?|ending|be\s+(?:\w+ly\s+)?terminated)(?:\s+(?:automatically|immediately|and))*(?:\s+(?:and\s+)?be\s+of\s+no\s+further\s+(?:force|effect)(?:\s+(?:or|and)\s+effect)?)?,?\s+(?:on|upon|at|when|with|in\s+the\s+event(?=\s+that\b))|expire\s+as"
    r"|terminates?\s+(?:as\s+to|with\s+respect\s+to)\s[^.;]{1,160}?\s(?:up)?on(?=\s+the\s+(?:earl|first))|terminates?\s+(?=\(\w{1,3}\)\s)"
    r"|(?:continu\w+|remain|effect)(?:\s+thereafter)?\s+(?:for\s+the\s+duration\s+of|(?:for\s+)?(?:so|as)\s+long\s+as|(?:during|throughout)\s+the\s+(?:period|time|term)))"
    r"\s+(?!(?:the\s+)?(?:giving|(?:prior\s+|written\s+)*(?:notice|request|consent|mutual))\b)(?=\w)",
    re.IGNORECASE,
)
# What may cut a contract short, and is not its end
_MISHAP: Final = re.compile(
    r"\b(?:death|dies|disabilit(?:y|ies)|breach\w*|default|cured?|discharge\s+of|bankruptcy|insolvency|for\s+cause)\b",
    re.IGNORECASE,
)
_SURVIVES: Final = re.compile(r"\bsurviv\w+", re.IGNORECASE)
_LASTS: Final = re.compile(
    r"\b(?:remain|continu|effect|valid|expire|terminat|end|ends|cease)\w*\b", re.IGNORECASE
)
_WHICHEVER_FIRST: Final = re.compile(
    r"\b(?:earlier|earliest|first|sooner)\s+(?:to\s+occur\s+)?of\b|\bwhichever\s+(?:is|occurs|comes|happens)\s+(?:the\s+)?(?:first|earlier|sooner)",
    re.IGNORECASE,
)
_WHICHEVER_LAST: Final = re.compile(
    r"\b(?:later|latest|last|longer)\s+(?:to\s+occur\s+)?of\b|\bwhichever\s+(?:is|occurs|comes)\s+(?:the\s+)?(?:later|last|longer)",
    re.IGNORECASE,
)
_BEGINS: Final = re.compile(
    r"\b(?:commenc\w+|begin\w*|start\w*|effective|(?:take|took)\s+effect|in\s+(?:force|effect)|enter\w*\s+into\s+(?:force|effect)|dated|from|as\s+of|with(?=\s+(?:immediate\s+)?effect))\s+"
    r"(?:(?:effect|on|upon|as|of|from|with|at|and|is|the\s+day\s+of|immediately)\s+){0,4}",
    re.IGNORECASE,
)
_FROM: Final = re.compile(
    r"\s*+(?:[,)]\s*+)?(?:(?:period|term)\s++)?(?:,\s*+)?(?:from|after|of|following|as\s+of|commencing\s+(?:on|upon|from|as\s+of)|beginning\s+(?:on|upon|from|as\s+of)|starting\s+(?:on|from)|with(?=\s+(?:effect|the)\b))\s+(?:and\s+after\s+)?(?:the\s+)?(?:date\s+of\s+(?:the\s+)?(?=[\"“]?(?i:effective|commencement)))?",
    re.IGNORECASE,
)
_THIS_DAY: Final = re.compile(
    r"(?:the\s+)?(?:first\s+)?(?:date\s+(?:hereof|above|(?:first\s+)?(?:above|set\s+forth|stated|written|specified|mentioned)|of\s+this\s+\w+)|(?:execution|signing|signature)\b|"
    rf"date\s+of\s+the\s+(?:[\w-]+\s+){{0,2}}?{_PAPER}\b|"
    r"(?:date\s+of\s+(?:its\s+|the\s+)?(?:execution|signing|signature|signed))|hereof\b|(?:agreement|contract)\s+date\b|day\s+and\s+year)",
    re.IGNORECASE,
)
_THAT_DAY: Final = re.compile(r"(?:that|such|said)\s+(?:date|day)\b", re.IGNORECASE)
_THE_START: Final = re.compile(
    r"(?:the\s+)?[\"“]?(?:effective\s+date|commencement\s+date|start\s+date|effective\s+time|commencement)[\"”]?|(?:the\s+)?date\s+(?:it\s+)?(?:becomes\s+)?effective",
    re.IGNORECASE,
)
_NAMED_DATE: Final = re.compile(
    r"(?:the\s+)?[\"“]?(?P<name>(?:\d{4}\s+)?(?:[A-Z][\w-]*\s+){1,4}?Date)\b"
)
_AGAIN: Final = re.compile(
    r"\b(?:successive|consecutive|subsequent|renewal\s+(?:terms|periods)|periods|(?<!\bon\s)(?<!similar\s)(?<!same\s)(?<!such\s)(?<!these\s)(?<!the\s)terms|each|every|any\s+(?:renewal|subsequent|extension)|further\s+\w+\s+(?:terms|periods)|annual(?:ly)?|"
    r"year[\s-]+to[\s-]+year|month[\s-]+to[\s-]+month|yearly|monthly)\b",
    re.IGNORECASE,
)
_YEARLY: Final = re.compile(
    r"\b(?P<year>year[\s-]+to[\s-]+year|annual(?:ly)?|yearly|on\s+each\s+anniversary)\b|\b(?P<month>month[\s-]+to[\s-]+month|monthly)\b",
    re.IGNORECASE,
)
_AUTOMATIC: Final = re.compile(
    r"\bautomatic\w*|\b(?:shall|will)\s+(?:be\s+)?(?:deemed\s+)?(?:renew(?:ed)?|extend(?:ed)?|continue|roll)\b|\bthereafter\b|\bmonth[\s-]+to[\s-]+month\b|\byear[\s-]+to[\s-]+year\b"
    r"|\brenews\b(?=[^.;]{0,160}\b(?:unless|successive)\b)",
    re.IGNORECASE,
)
_CHOICE: Final = re.compile(
    r"\b(?:option|right|elect\w*|entitled|permitted|request)\s+(?:\w+\s+){0,4}?(?:to\s+)?(?:\w+\s+)?(?:renew\w*|exten\w+|obtain)|\boption\s+for\s+[^.;]{0,40}?renewal|\bmay,?\s+(?:[\w,]+\s+){0,6}?(?:renew|extend|be\s+(?:renewed|extended))|\brenewable\b",
    re.IGNORECASE,
)
_BOTH: Final = re.compile(
    r"\b(?:mutual(?:ly)?\s+(?:prior\s+|written\s+)?(?:consent|agreement|approval|agree[ds]?)"
    r"|(?:by|upon|with|without|in)\s+(?:the\s+)?(?:written\s+|prior\s+){0,2}"
    r"(?:(?:common|unanimous|joint|mutual)\s+)?(?:agreement|consent|addendum|amendment)"
    r"|parties\s+(?:\w+\s+){0,3}agree[ds]?|negotiat\w+|good\s+faith"
    r"|(?:consent|approval|agreement|discretion)\s+of\s+(?:both|all|the)\s+(?:the\s+)?parties"
    r"|(?:other|both)\s+part(?:y['’]s|ies['’])\s+(?:written\s+)?(?:consent|approval)"
    r"|(?:signed|agreed(?:\s+(?:to|in\s+writing|upon)){0,3})\s+by\s+(?:both|each|all|the)\s+(?:the\s+)?part(?:y|ies))\b",
    re.IGNORECASE,
)
# "may be automatically extended" is no choice
_BY_ITSELF: Final = re.compile(
    r"\bautomatic(?:ally)?\s+(?:\w+\s+){0,2}(?:renew\w*|exten\w+|continu\w+)|\b(?:renew\w*|extend\w*)\s+automatically\b",
    re.IGNORECASE,
)
# A default or the background is not a promise about the term
_BACKGROUND: Final = re.compile(
    r"^\W*(?:(?:and\s+)?whereas\b)|\bevents?\s+of\s+default\b", re.IGNORECASE
)
_NO: Final = re.compile(
    r"\b(?:(?:not|never|cannot)\s+(?:be\s+)?(?:automatically\s+)?(?:renew\w*|extend\w*)"
    r"|no\s+(?:automatic\s+)?(?:renewal|extension)\b"
    r"|no\s+(?:right|option)\s+(?:of|to)\s+(?:renew\w*|exten\w*)"
    r"|(?:neither|no)\s+party\s+(?:may|shall|can)\s+(?:renew|extend))\b",
    re.IGNORECASE,
)
_EXCEPT: Final = re.compile(r"\b(?:except|unless|without|but|however|only)\b", re.IGNORECASE)
_NOTIFY: Final = re.compile(
    r"\b(?:notice|notifi\w*|notify\w*)\b[^.;]{0,100}\bthat\b[^.;,]{0,70}$", re.IGNORECASE
)
_OPT_OUT: Final = re.compile(r"\bunless\b", re.IGNORECASE)
_LEADING_EXCEPTION: Final = re.compile(r"^\W*unless\b[^,;]{0,300}[,;]", re.IGNORECASE)
_ONE_SIDE: Final = re.compile(
    r"\bat\s+(?:the\s+)?(?:(?:\w+['’]s|sole|absolute|exclusive)\s+){0,3}(?:option|discretion)\b",
    re.IGNORECASE,
)
NOTICE_LENGTH: Final = re.compile(
    r"\s*[)\]]?\s*(?:['’]\s*)?(?:calendar\s+|business\s+)?(?:days?\s+)?(?:or\s+more\s+)?(?:advance|written|prior|before|notice|in\s+advance|ahead|preceding|previous)\b",
    re.IGNORECASE,
)
_DRAWN: Final = re.compile(r"(?:the\s+)?[-_]{3,}\s*", re.IGNORECASE)
# How far into a sentence "the plan" or "this warrant" can still be what it is about
_WEAK_REACH: Final = 150
_SHORT: Final = frozenset(["hour", "minute", "second"])


def _move(day: date, unit: str, count: int) -> date | None:
    """Move by signed whole units. Clamp month ends and decline dates outside years 1 to 9999."""
    if unit in ("day", "week"):
        number = day.toordinal() + count * (7 if unit == "week" else 1)
        return date.fromordinal(number) if 1 <= number <= date.max.toordinal() else None
    months = {"month": 1, "quarter": 3, "year": 12}.get(unit)
    if months is None:
        return None
    year, month = divmod(day.year * 12 + day.month - 1 + count * months, 12)
    if not 1 <= year <= 9999:
        return None
    return date(year, month + 1, min(day.day, calendar.monthrange(year, month + 1)[1]))


def add(start: date, length: DurationValue) -> date | None:
    """Return the day the same length later, or ``None`` when it cannot be counted."""
    count = length.count
    if length.business or not 0 <= count <= 1200:
        return None
    if count == count.to_integral_value():
        return _move(start, length.unit, int(count))
    # A finite decimal fraction of a year can represent whole months only in quarters.
    if length.unit != "year" or not Decimal("0.25") <= count <= 100:
        return None
    top, bottom = count.as_integer_ratio()
    months, part = divmod(top * 12, bottom)
    return None if part else _move(start, "month", months)


def whole(value: DateValue | None) -> date | None:
    """Return a full date, or ``None`` when a part is missing."""
    if value is None or value.year is None or value.month is None or value.day is None:
        return None
    return date(value.year, value.month, value.day)


def _value(day: date) -> DateValue:
    return DateValue(day.year, day.month, day.day)


def last_day(end: DateValue | None, notice: DurationValue, *, clear: bool = False) -> date | None:
    """Return the last day to give notice, so that the notice is at least as long as asked."""
    day = whole(end)
    count = notice.count
    limit = 9998 if notice.unit in ("day", "week") else 1200
    if day is None or notice.business or not 0 <= count <= limit:
        return None
    if count != count.to_integral_value():
        return None
    if clear and notice.unit != "day":
        return None
    return _move(day, notice.unit, -int(count) - int(clear))


# "ten (10) Contract Years", which are not calendar years but last as long
_OWN_YEARS: Final = re.compile(
    r"(?:\b[A-Za-z-]{1,40}\s+)?\((?P<count>\d{1,2})\)\s+(?:[A-Z][a-z]+|contract|fiscal|license|full)\s+[Yy]ears?\b"
)


# "three (3) consecutive twelve (12)-month periods"
_TIMES_OVER: Final = re.compile(
    r"\b(?P<often>two|three|four|five|six|ten)\s+(?:\(\d+\)\s+)?(?:consecutive|successive)\s+"
    r"(?:one|twelve)?\s*\(?(?P<count>1|12)?\)?[\s-]*(?P<unit>month|year)\s+(?:periods|terms)\b",
    re.IGNORECASE,
)
_OFTEN: Final = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "ten": 10}


def own_lengths(text: str) -> list[Lasting]:
    """Return lengths in the contract's own years, and those that are given several times over."""
    own = [
        Lasting(m.start(), m.end(), DurationValue(Decimal(m["count"]), "year"))
        for m in _OWN_YEARS.finditer(text)
        if "alendar" not in m[0]
    ]
    own += [
        Lasting(m.start(), m.end(), DurationValue(Decimal(_OFTEN[m["often"].lower()]), "year"))
        for m in _TIMES_OVER.finditer(text)
        if "twelve" in m[0].lower() or m["count"] == "12" or m["unit"].lower() == "year"
    ]
    return own


def _mask(words: str) -> str:
    """Blank out asides, so that the words around them stand together. Length stays the same."""
    for _ in range(2):
        words = _ASIDE.sub(lambda m: " " * len(m[0]), words)
    return re.sub(r"-{3,}|_{3,}(?=\s*[A-Z])", lambda m: " " * len(m[0]), words)


# What comes before the words when they are not the subject: "during the term of this Agreement"
_MENTIONED: Final = re.compile(
    r"\b(?:during|throughout|within|for|of|after|following|upon|until|if|by|in|under|on|to|than|with|from|at|per|extend\w*|"
    r"renew\w*|terminat\w*|any|every|each|event|remainder|before|prior|pursuant\s+to|between|execut\w+|enter\w*|when|where|breach\w*|perform\w*|"
    r"assign\w*|amend\w*|modif\w+|not|as)\s+(?:that\s+)?"
    r"(?:(?:the|said|such|then[- ]current|entire|an?|or|and)\s+){0,3}[\"“”']?$",
    re.IGNORECASE,
)
# A masked parenthesis can leave a long run of spaces. None of the tokens
# after each optional space needs one, so consume the whole run once.
_VERB: Final = re.compile(
    r"(?:\s+of\s+(?:employment|engagement|services?)\b)?[\"“”')]*\s*+(?:\([^()]*\)\s*+)?,?\s*+(?:(?:(?:of|under|for|with|by|pursuant\s+to)\s+(?:this|the|each|(?:your|his|her|their|\w+(?:['’]s|s['’]))(?!\s+option))|granted|hereunder)\s+(?:(?!not\b)[\w’'-]+\s+){0,9}?(?:\([^()]{0,80}\)\s*+)?)?[\"”)]*\s*+,?\s*+(?:and\s+(?:all|the)\s+(?:[\w’'-]+\s+){1,8}?)?"
    r"(?:shall|will|is|are|means?|commence[sd]?|begins?|began|start(?:s|ed)?|becomes?|takes|remains?|continues?|expires?|ends?|terminates|has|have|:|for|from|runs?|lasts?|refers?\s+to|to\s+(?:last|remain|continue|run))"
    r"(?=\W)(?!\s+(?:\w+ly\s+)?(?:be\s+)?(?:\w+ly\s+)?(?:early\s+|earlier\s+)?(?:terminated(?!\s+(?:\w+ly\s+)?(?:up)?on\s+(?:the|any)\s+(?!part)|\s+at\s+the\s+earl|\s+in\s+the\s+event\s+that\b)|(?:here(?:by|in)\s+)?amended\s+(?:\w+ly\s+)?to\s+provide|surviv\w+|not\b|binding|governed|constru\w+|deemed|subject|appointed|made\b))",
    re.IGNORECASE,
)
# "Expiration Date: 31 May 2020", or "Contract end: 04-01-08" on a form
_FORM_END: Final = re.compile(
    r"(?:\b(?:contract|agreement|term|initial\s+term)\s+(?:end|expir\w+|termination)(?:\s+date)?|\b(?:expir(?:y|ation)|end|termination)\s+date|\bdate\s+of\s+(?:expiry|expiration|termination|end)(?:\s+of\s+(?:the\s+|this\s+)?(?:lease|agreement|contract|licen[cs]e|term))?(?=\s*[:|\n]))[\"”]?"
    r"\s*(?::|\||(?:shall\s+)?(?:be|means?|is)\b|[-–]|\n|(?<=[\"”])(?=\s))\s*(?:the\s+)?$",
    re.IGNORECASE,
)
# "The term of the letter of credit", "the term of office of a director"
_OF_ANOTHER: Final = re.compile(
    r"\s+of\s+(?:(?:the|each|any|every|such|an?|his|her|their|all)\s+)?(?:[\w-]+\s+){0,2}?"
    r"(?:letters?\s+of\s+credit|bonds?|office|polic(?:y|ies)|permits?|visas?|leaves?|probation|membership|"
    r"commissions?|directors?|members?|chair\w*|trustees?|arbitrators?|officers?|delegates?|stewards?|apprentic\w+|committees?|mandate|sub-?contractors?)\b",
    re.IGNORECASE,
)
_A_JOB: Final = re.compile(r"the\s+employment", re.IGNORECASE)
_ENDS: Final = re.compile(
    r"\b(?:until|expir\w+|end(?:s|ing)?|terminat\w+|conclud\w+|through)\b", re.IGNORECASE
)
_IF: Final = re.compile(
    r"\bterminates?\s+(?:automatically\s+|immediately\s+)*(?:if|by|at\s+any\s+time)\b|\bmay\s+(?:be\s+)?terminat",
    re.IGNORECASE,
)


def _dates_in(times: Times, start: int, end: int) -> Sequence[Dated]:
    """Select dates starting in [start, end), preserving ties and source order."""
    low = bisect_left(times.dates, start, key=lambda d: d.start)
    return times.dates[low : bisect_left(times.dates, end, lo=low, key=lambda d: d.start)]


# '"The 2007 Agreement": the agreement that was in force until'
_OLDER: Final = re.compile(
    r"\W*[\"“][^\"”]{3,80}[\"”]\W{0,3}(?:means?\s+|shall\s+mean\s+)?(?:the|an?)\s+[^.;]{0,200}?\b(?:was|were|had\s+been)\s+in\s+force\b",
    re.IGNORECASE,
)
# "Should the parties not agree by 1 March, this Agreement shall expire on"
_ON_CONDITION: Final = re.compile(
    r"\W*(?:\d[\d.]*\s+)?(?:should|if|in\s+the\s+event|in\s+case|unless|where)\b[^.;]{5,300}?,",
    re.IGNORECASE,
)
# "It is concluded for a period of four years", as treaties say
_CONCLUDED: Final = re.compile(
    r"\W*(?:\d[\d.]*\s+)?it\s+(?:is|shall\s+be|has\s+been)\s+(?:concluded|made|entered\s+into|valid|signed)\s+(?=for|until)",
    re.IGNORECASE,
)


# A date that is a cell of its own in a form, below or beside "Date of termination"
_ALONE: Final = 3
_TO_THE_NEXT: Final = re.compile(r"\s*(?:[-–—]|to)\s*", re.IGNORECASE)


def read_end(text: str, start: int, end: int, times: Times) -> EndFind | None:
    """Return what a sentence says about when the contract ends."""
    end = min(end, start + 1500)
    if speaks_of_another(text, start, end) or names_another(text, start, end):
        return None
    if _OLDER.match(text, start, end):
        return None
    for d in _dates_in(times, start, end):
        if (
            _FORM_END.search(
                text, max(0 if d.start - start < _ALONE else start, d.start - 60), d.start
            )
            and _OTHERS_END.search(text, max(start, d.start - 250), d.start) is None
        ):
            return EndFind.stated(d, 6)
    words = _mask(text[start:end])
    found: EndFind | None = None
    for subject in _SUBJECT.finditer(words, 0, 700):
        if _MENTIONED.search(words, max(0, subject.start() - 50), subject.start()):
            continue
        if subject["other"] and subject.start() > _WEAK_REACH:
            continue
        if _VERB.match(words, subject.end()) is None:
            continue
        if subject["term"] and not times.loan and _OF_ANOTHER.match(words, subject.end()):
            continue
        strength = 4 if subject["first"] else 3 if subject["whole"] or subject["term"] else 1
        said = read_after(text, words, start, subject.span(), strength, times)
        if said is not None and said.value.outcome == "event":
            if subject["job"] or _A_JOB.fullmatch(words, *subject.span()):
                continue  # "Your employment shall end upon your death"
            if subject["other"] and _LASTS.search(words, subject.end()) is None:
                continue  # "The plan will describe the work to be done until"
        if said is not None and (found is None or said.score > found.score):
            found = said
    if found is not None and _ON_CONDITION.match(words):
        found = replace(found, score=found.score - 6)
    if found is None and (concluded := _CONCLUDED.match(words)):
        at = concluded.end()
        found = read_after(text, words, start, (at - 1, at - 1), 3, times)
    called = _CALLED.search(text, start, end)
    if called and (found is None or found.value.outcome in ("event", "open")):
        said = read_after(text, words[: called.start() - start], start, (0, 0), 4, times)
        if said is not None and said.value.outcome != "event":
            return said
        found = found or said
    if extended := _extension(text, start, end, times):
        return extended
    return (
        found
        or _without_subject(text, words, start, end, times)
        or _loosely(text, words, start, times)
    )


_EXTENDED: Final = re.compile(
    r"\b(?:term|lease|agreement|contract|period)\b[^.;]{0,120}?\b(?:is|are|be)\s+(?:hereby\s+)?extended\b"
    r"[^.;]{0,160}?\b(?:to(?:\s+end)?|through|until|ending\s+on)\s+(?:and\s+including\s+)?$",
    re.IGNORECASE,
)


_MAY: Final = re.compile(r"\b(?:may|elects?|option|request|if)\b", re.IGNORECASE)


def _extension(text: str, start: int, end: int, times: Times) -> EndFind | None:
    """Read the new end: "the term of the Lease is hereby extended through May 1, 2020"."""
    for d in _dates_in(times, start, end):
        said = _EXTENDED.search(text, max(start, d.start - 320), d.start)
        if said and _MAY.search(text, start, d.start) is None:
            return EndFind.stated(d, 8)
    return None


# The end of something the contract deals with, and not of the contract
_OTHERS_END: Final = re.compile(
    r"\b(?:warrants|options|offers?|offering|polic(?:y|ies)|letters?\s+of\s+credit|registration|permits?)\b",
    re.IGNORECASE,
)
# "remain effective unless terminated in accordance with Article 6"
_STAYS_UNLESS: Final = re.compile(
    rf"\b(?:this|the)\s+(?:[\w-]+\s+){{0,3}}?(?:{_PAPER}|term)\s+(?:shall|will)\s+(?:remain|maintain|continue|be|stay)"
    r"(?:\s+(?:in|full|force|and|effect|effective|valid|binding)){0,6}\s*(?:,\s+(?:with|as|subject\s+to)\s[^,.;]{1,60},|,)?\s+unless\s+(?:and\s+until\s+)?"
    r"(?:(?:it|this\s+\w+|the\s+\w+)\s+(?:is|has\s+been)\s+)?(?:earlier\s+|sooner\s+|otherwise\s+)?(?:terminated|cancell?ed)\b",
    re.IGNORECASE,
)
# "Once the last shipment is received, this Agreement is no longer in force"
_ONCE: Final = re.compile(
    rf"^\W*(?:\(?\w{{1,3}}\)\s+)?(?:once|when|at\s+such\s+time\s+(?:as|that)|upon(?!\s+(?:the\s+|any\s+|such\s+)?(?:termination|expiration|expiry)\b)|as\s+soon\s+as)\b[^.;]{{5,250}}?,\s*this\s+(?:[\w-]+\s+){{0,3}}?{_PAPER}\s+"
    r"(?:(?:is|shall\s+be|will\s+be)\s+(?:no\s+longer\s+(?:in\s+(?:force|effect)|effective|valid|binding)|of\s+no\s+further\s+(?:force|effect))"
    r"|(?:shall|will)\s+(?:\w+ly\s+)?(?:terminate|expire|end|cease)\b)",
    re.IGNORECASE,
)
# "leases the Premises to the Tenant for a term of"
_GIVEN_FOR: Final = re.compile(
    r"\bfor\s+(?:an?|the)\s+(?:[\w-]+\s+){0,2}?(?:term|period)\s+(?:of|commencing|beginning|starting)\b",
    re.IGNORECASE,
)
_GIVES: Final = re.compile(
    r"\b(?:(?:sub)?leases|lets|demises|rents|employs|engages|appoints|hires"
    r"|(?:agrees?|agreed)\s+to\s+(?:(?:be\s+)?employ(?:ed)?|engage|appoint|continue\s+the\s+\w+\s+in\s+its\s+employ)|(?:shall|will)\s+(?:be\s+)?employ(?:ed)?"
    r"|hereby\s+(?:sub-?)?(?:lease|let|demise|rent|employ|engage|appoint|hire))\b",
    re.IGNORECASE,
)
# "All Obligations are due and payable in full on"
_FALLS_DUE: Final = re.compile(
    r"\b(?:principal|obligations|loans?|notes?|indebtedness|balance)\b[^.;]{0,200}?\b(?:due(?:\s+and\s+payable)?|repaid|paid|matures?)"
    r"(?:\s+in\s+full)?,?\s+(?:on|no\s+later\s+than|on\s+or\s+before|by)\s+(?:the\s+)?$"
    r"|\bmaturity\s+date\b[\"”)]*\s*(?:shall\s+)?(?:means?|be|is|:)\s*(?:the\s+)?$",
    re.IGNORECASE,
)


# "commencing on August 1, 2010, and ending on July 31, 2015"
_FROM_ONE: Final = re.compile(
    r"\b(?:(?:commenc|begin|start)\w*\s+(?:on|as\s+of|from)?|from)\s*(?:the\s+)?$", re.IGNORECASE
)
_TO_ONE: Final = re.compile(
    r"[\s,;]*(?:\([^()]{0,60}\)[\s,]*)?(?:and\s+)?(?:ending|terminating|expiring|continuing\s+(?:until|through)|until|through|to(?=\s+the)|[-–](?=\s))"
    r"\s+(?:on\s+|at\s+)?(?:midnight\s+(?:on\s+)?)?(?:the\s+)?",
    re.IGNORECASE,
)
_YEARS: Final = re.compile(
    r"\b(?:fiscal|quarter|calendar|audited|statements?|option|budget|holiday|rent|interest|bonus|performance)\b",
    re.IGNORECASE,
)
# What a person or a place is given for those months
_TAKEN: Final = re.compile(
    r"\b(?:lease[sd]?|let|premises|employs?|engages?d?|appoints?(?:ed)?|consultant|tenant|term)\b",
    re.IGNORECASE,
)
_A_MONTH: Final = 31


# "shall automatically terminate if the Merger Agreement terminates"
_AUTOMATIC_END: Final = re.compile(
    rf"\b(?:this|the)\s+(?:[\w-]+\s+){{0,3}}?{_PAPER}\b[^.;]{{0,160}}?\b(?:shall|will)\s+(?:\w+\s+)?"
    r"(?:automatically\s+(?:terminate|expire|end)|(?:terminate|expire|end)\s+automatically|be\s+automatically\s+terminated)\b",
    re.IGNORECASE,
)
_WHEN: Final = re.compile(
    r"\b(?:if|upon|when|in\s+the\s+event|at\s+such\s+time|as\s+of|on\s+the)\b", re.IGNORECASE
)
# "is terminable at any time by either party", in a contract that names no end
_AT_WILL: Final = re.compile(
    rf"\bthis\s+(?:[\w-]+\s+){{0,2}}?{_PAPER}\s+(?:is|shall\s+be|will\s+be)\s+terminable\b[^.;]{{0,60}}?\bat\s+any\s+time\b"
    r"|\bno\s+(?:time\s+limit\s+on\s+the\s+duration|(?:fixed|definite)\s+(?:duration|term))\b",
    re.IGNORECASE,
)
# What a sentence that ends on a date has to speak of, near its start
_ABOUT: Final = re.compile(
    rf"\bterm\b(?!\s+(?:loan|sheet))|\b(?:this|the)\s+(?:[\w-]+\s+){{0,3}}?{_PAPER}\b(?!\s+(?:date|agreement\s+dated))"
    r"|\bthe\s+period\b",
    re.IGNORECASE,
)
_RUNS_TO: Final = re.compile(
    r"\b(?:shall|will)\s+(?:[\w-]+\s+){0,2}?(?:continue|remain|extend|run|last|expire|end|terminate)\b[^.;]{0,90}$",
    re.IGNORECASE,
)


# 'The period of the services (the "Consulting Period") shall commence'
_PERIOD_CALLED: Final = re.compile(
    r"\bthe\s+period\b[^.;()]{0,160}\((?:the\s+)?[\"“](?:[\w-]+\s+){0,2}(?:Period|Term)[\"”]\)\s+(?=(?:shall|will|is)\b)",
    re.IGNORECASE,
)
# "during the six month term of this Agreement"
_ITS_TERM: Final = re.compile(
    rf"\s+(?:initial\s+)?term\s+of\s+(?:this|the)\s+(?:{_PAPER}|campaign|project|programme?)\b",
    re.IGNORECASE,
)


# "an extension of the 25 year term": the length it has now
_PRESENT: Final = re.compile(
    r"\b(?:extension|renewal)\s+of\s+(?:the|this)\s+(?:(?:initial|original|first)\s+)?$",
    re.IGNORECASE,
)
_TERM_AFTER: Final = re.compile(r"\s+(?:initial\s+)?term\b", re.IGNORECASE)


def _present_term(text: str, start: int, a: int, b: int) -> bool:
    return (
        _PRESENT.search(text, max(start, a - 60), a) is not None
        and _TERM_AFTER.match(text, b) is not None
    )


def _loosely(text: str, words: str, start: int, times: Times) -> EndFind | None:
    """Read an end when the sentence has the right words, but not in an order known above."""
    about = _ABOUT.search(words, 0, _WEAK_REACH)
    if about is not None and _YEARS.search(words) is None:
        for d in _dates_in(times, start, start + len(words)):
            a = d.start - start
            low = max(0, a - 120)
            if (
                _UNTIL.search(words, max(0, a - 90), a)
                and _RUNS_TO.search(words, about.end(), a)
                and _NOT_THE_TERM.search(words, low, a) is None
                and _OTHERS_END.search(words, low, a) is None
                and _IF.search(words, 0, a) is None
                and _A_START.match(text, d.end) is None
            ):
                return EndFind.stated(d, 0)
    if period := _PERIOD_CALLED.search(text, start, start + len(words)):
        at = period.end() - start
        if (
            said := read_after(text, words, start, (at, at), 0, times)
        ) and said.value.outcome != "event":
            return said
    for item in lengths_in(times.lengths, start, start + len(words)):
        if item.value and (
            _ITS_TERM.match(text, item.end) or _present_term(text, start, item.start, item.end)
        ):
            return EndFind(EndValue("length", length=item.value), 0, part=(item.start, item.end))
    ends = _AUTOMATIC_END.search(words)
    if ends and _WHEN.search(words) and _MISHAP.search(words) is None:
        return EndFind(EndValue("event"), 1)
    if _AT_WILL.search(words):
        return EndFind(EndValue("open"), 0)
    return None


def _without_subject(text: str, words: str, start: int, end: int, times: Times) -> EndFind | None:
    """Read an end from a sentence that does not speak of the contract's own term."""
    for given in _GIVEN_FOR.finditer(text, start, min(end, start + 900)):
        if _GIVES.search(text, start, given.start()) is None:
            continue
        said = read_after(
            text, words, start, (given.start() - start, given.end() - start), 1, times
        )
        if said is not None and said.value.outcome in ("date", "length"):
            return said
    inside = _dates_in(times, start, end)
    for first, last in pairwise(inside):
        if _FROM_ONE.search(text, max(start, first.start - 30), first.start) and _TO_ONE.fullmatch(
            text, first.end, last.start
        ):
            a, b = whole(first.value), whole(last.value)
            if not (a and b) or (b - a).days <= _A_MONTH:
                continue
            if _TAKEN.search(text, start, first.start) and not _YEARS.search(
                text, start, first.start
            ):
                return EndFind.stated(last, 1)
    if times.loan:
        for d in inside:
            if _FALLS_DUE.search(text, max(start, d.start - 260), d.start):
                return EndFind.stated(d, 2)
    if _STAYS_UNLESS.search(text, start, end):
        return EndFind(EndValue("open"), 2)
    if (once := _ONCE.search(text[start:end])) and _MISHAP.search(once[0]) is None:
        return EndFind(EndValue("event"), 2)
    return None


# "shall terminate 60 days after the date of such notification"
_AFTER_NOTICE: Final = re.compile(
    r"\s*(?:after|following|from|of)\s+[^.;,]{0,70}?\b(?:notices?|notification|request|receiv\w+|receipt)\b",
    re.IGNORECASE,
)
_RIGHT_AFTER: Final = re.compile(
    r"\W*(?:(?:is|shall\s+be|runs?|of\s+this\s+\w+)\W+)*(?:from\s+)?(?:the\s+)?", re.IGNORECASE
)
_UNTIL_WORD: Final = re.compile(r"\b(?:until|upon)\b", re.IGNORECASE)
# "no later than June 1, 2004 (the "Commencement Date")"
_A_START: Final = re.compile(
    r"\W{0,4}(?:the\s+|hereinafter\s+)?[\"“]?(?:commencement|effective|start|closing)\b",
    re.IGNORECASE,
)
# "the earlier of the closing and April 30, 2008"
_ONE_OF: Final = re.compile(
    r"(?:\b(?:and|or|on)|\(\w{1,3}\)|[,;])\s+(?:\(\w{1,3}\)\s+)?(?:on\s+)?$", re.IGNORECASE
)
_BARE_TO: Final = re.compile(r"\bto\s+(?:the\s+)?$", re.IGNORECASE)
_SPAN: Final = re.compile(
    r"\b(?:from|between|commenc\w*|begin\w*|start\w*|extend\w*|continu\w*|run\w*|effective|term|period)\b",
    re.IGNORECASE,
)
# 'for a period of three years (the "Term")'
_CALLED: Final = re.compile(
    r"\((?:(?:the|such|hereinafter|herein|collectively|as|period|referred|to|called|being|this|initial)[\s,]+){0,7}"
    r"[\"“](?:(?:initial|original|primary|employment|lease|contract|agreement|consulting|consultancy|service|"
    r"services|licen[cs]e|base)\s+)?(?:term|employment\s+period|contract\s+period|initial\s+period|"
    r"service\s+period|consulting\s+period|period\s+of\s+employment|term\s+of\s+employment)[.,]?[\"”]",
    re.IGNORECASE,
)


def read_after(
    text: str, words: str, start: int, subject: tuple[int, int], strength: int, times: Times
) -> EndFind | None:
    """Read the words after one subject."""
    begin, named_to = subject
    stop = len(words)
    monthly = False
    if (later := _LATER.search(words, named_to)) is not None:
        stop = later.start()
        monthly = _MONTHLY.match(words, stop) is not None
    until = _UNTIL_WORD.search(words, named_to, stop)
    near = min(stop, named_to + 100, until.start() if until else stop)
    if _NOT_THE_TERM.search(words, max(0, begin - 80), begin) or _NOT_THE_TERM.search(
        words, named_to, near
    ):
        return None
    stopping = _ENDS.search(words, begin, stop)
    last = stopping is not None and _WHICHEVER_LAST.search(words, stopping.end(), stop) is not None
    either = _WHICHEVER_FIRST.search(words, stopping.end(), stop) if stopping else None
    first = _WHICHEVER_FIRST.search(words, begin, stop) is not None
    doubt = "it ends sooner if another event in the sentence comes first" if first else None
    inside = [
        d for d in _dates_in(times, start + begin, start + stop) if d.end <= start + len(words)
    ]
    if last:
        return EndFind(EndValue("event"), strength)
    for first_day, last_day_ in pairwise(inside):
        if _TO_THE_NEXT.fullmatch(text, first_day.end, last_day_.start) and _RIGHT_AFTER.fullmatch(
            words, named_to, first_day.start - start
        ):
            return EndFind.stated(last_day_, strength + 3, doubt)
    for day in inside:
        a = day.start - start
        if day.value.year is None or _A_START.match(text, day.end):
            continue
        if (to := _BARE_TO.search(words, max(begin, a - 40), a)) and not _SPAN.search(
            words, begin, to.start()
        ):
            continue  # "an amendment to the May 1, 2010 Agreement"
        if _IF.search(words, begin, a):
            return None  # "shall terminate if the closing has not taken place by 1 May"
        if _UNTIL.search(words, max(begin, a - 90), a):
            return EndFind.stated(day, strength + 3, doubt)
        if either and either.end() <= a <= either.end() + 260 and _ONE_OF.search(words, begin, a):
            return EndFind.stated(day, strength + 1, doubt)
    for item in lengths_in(times.lengths, start + begin, start + stop):
        a, b = item.start - start, item.end - start
        if b > len(words):
            continue
        if _AFTER_NOTICE.match(words, b):
            continue
        if _NOT_A_LENGTH.match(words, b) or not _FOR.search(words, max(0, a - 90), a):
            continue
        part = (item.start, item.end)
        if item.value is None:
            return EndFind(EndValue("blank"), strength, part=part)
        if item.value.unit in _SHORT or (item.value.unit == "day" and item.value.count < 30):
            continue
        named = "anniversary" in words[a : b + 14].lower()
        return _count(
            text,
            words,
            (start, begin, stop),
            (a, b),
            item.value,
            inside,
            times,
            strength,
            doubt,
            named=named,
        )
    if _TO_ITS_END.search(words, begin, stop):
        return EndFind(EndValue("event"), strength - 1)
    if _GAP.search(text, start + begin, start + stop):
        return EndFind(EndValue("blank"), strength)
    lasting = _OPEN.search(words, begin, stop)
    if monthly or (lasting and not _SURVIVES.search(words, begin, lasting.start())):
        return EndFind(EndValue("open"), strength)
    if (
        (event := _EVENT.search(words, begin, stop))
        and not _IF.search(words, begin, stop)
        and _MISHAP.search(words, max(0, begin - 200), begin) is None
        and _MISHAP.search(words, event.end(), min(stop, event.end() + 60)) is None
    ):
        return EndFind(EndValue("event"), strength - 1)
    return None


def _count(
    text: str,
    words: str,
    reach: tuple[int, int, int],
    at: tuple[int, int],
    length: DurationValue,
    dates: list[Dated],
    times: Times,
    strength: int,
    doubt: str | None,
    *,
    named: bool,
) -> EndFind:
    """Count the length from the day the sentence says, or else from the contract's own."""
    offset, begin, stop = reach
    part = (offset + at[0], offset + at[1])
    after = at[1]
    if named:
        after = words.lower().find("anniversary", at[0]) + len("anniversary")
    where: int | None = None
    if link := _FROM.match(words, after):
        where = link.end()
        if _THAT_DAY.match(words, link.end()):
            where = None  # "on the second anniversary of that date", named before
    if where is None:
        for match in _BEGINS.finditer(words, begin, stop):
            if _names_a_day(text, offset + match.end(), times) or where is None:
                where = match.end()
                if _names_a_day(text, offset + where, times):
                    break
    origin: Dated | None = None
    if where is not None:
        near = next((d for d in dates if where - 2 <= d.start - offset <= where + 12), None)
        origin = near or _resolve(text, offset + where, times)
        if origin is None and not _names_a_day(text, offset + where, times):
            return EndFind(EndValue("length", length=length), strength + 2, doubt, part=part)
    elif (origin := times.starts or times.made) is not None:
        doubt = (
            doubt
            or "the sentence names no start for the length, so the contract's own date is used"
        )
    value = _ending(origin.value if origin else None, length, named=named)
    others = origin.alternatives if origin else ()
    if value.date and not named:
        doubt = doubt or "it can also be read as ending one day later, on the anniversary"
    return EndFind(
        value,
        strength + 2,
        doubt,
        worked_out=value.date is not None,
        part=part,
        alternatives=tuple(_ending(other, length, named=named) for other in others),
    )


def _ending(origin: DateValue | None, length: DurationValue, *, named: bool) -> EndValue:
    day = whole(origin)
    until = add(day, length) if day and length.count > 0 else None
    if until is None:
        return EndValue("length", length=length, start=origin)
    if not named:
        until -= timedelta(days=1)
    return EndValue("date", _value(until), length, origin)


def _past_rules(text: str, at: int) -> int:
    """Step over a drawn line: "effective upon the ------------ Effective Date"."""
    line = _DRAWN.match(text, at)
    return line.end() if line else at


def _names_a_day(text: str, at: int, times: Times) -> bool:
    at = _past_rules(text, at)
    return (
        _THE_START.match(text, at) is not None
        or _THIS_DAY.match(text, at) is not None
        or bool(_dates_in(times, at - 2, at + 13))
        or (
            (m := _NAMED_DATE.match(text, at)) is not None
            and _defined(text, m["name"], times) is not None
        )
    )


def _resolve(text: str, at: int, times: Times) -> Dated | None:
    """Return the date that words such as "the Effective Date" stand for."""
    at = _past_rules(text, at)
    if _THIS_DAY.match(text, at):
        return times.made or times.starts
    named = _NAMED_DATE.match(text, at)
    if named and (value := _defined(text, named["name"], times)):
        return value
    if _THE_START.match(text, at) and not (named and _is_an_event(text, named["name"], times)):
        return times.starts or times.made
    return None


def _quoted(name: str) -> re.Pattern[str]:
    words = r"\s+".join(re.escape(w) for w in name.split())
    return re.compile(rf"[\"“”']?\b{words}[\"“”']", re.IGNORECASE)


def _defined(text: str, name: str, times: Times) -> Dated | None:
    """Return the date beside a defined term: "May 1, 2020 (the "Launch Date")"."""
    for match in _quoted(name).finditer(text):
        if _HEREOF.search(text, max(0, match.start() - 60), match.start()):
            return times.made or times.starts
        for d in reversed(times.dates):
            if 0 <= match.start() - d.end <= 40:
                if not re.search(r"[.;]\s", text[d.end : match.start()]):
                    return d
                break
        for d in times.dates:
            if 0 <= d.start - match.end() <= 70:
                if _MEANS.match(text, match.end()):
                    return d
                break
    return None


# 'the date hereof (the "Employment Date")'
_HEREOF: Final = re.compile(
    r"\bdate\s+(?:hereof|of\s+this\s+\w+|first\s+\w+\s+above)[\s,]*\((?:the\s+)?$", re.IGNORECASE
)
_MEANS: Final = re.compile(r"\)?\s*(?:(?:shall\s+)?(?:mean|be)s?|is|:)(?!\w)", re.IGNORECASE)


def _is_an_event(text: str, name: str, times: Times) -> bool:
    """Tell whether the contract defines the day by an event: "the date the Site opens"."""
    for match in _quoted(name).finditer(text):
        low, high = max(0, match.start() - 300), match.end() + 200
        if any(low <= d.start <= high for d in times.dates) or _THIS_DAY.search(text, low, high):
            return False
        return (
            re.search(r"\bdate\b|\bday\b", text[max(low, match.start() - 60) : match.end() + 60])
            is not None
        )
    return False


# "may ask for an extension of the 25 year term for further periods of 5 years"
_ASKED: Final = re.compile(
    r"\b(?:may|can|entitled\s+to)\s+(?:\w+\s+){0,2}?(?:ask|apply|request)\w*\s+(?:for\s+)?(?:an?\s+|the\s+)?(?:\w+\s+)?(?:renewal|extension)\b",
    re.IGNORECASE,
)
_RENEWING: Final = re.compile(
    r"\b(?:renew(?:ed|s|able(?!\s+(?:energ\w+|power|resources?|electric\w*|fuels?|sources?|gas|heat))|ing)?|renewal(?=\s+option\b)|prolong\w*|extend(?:ed|s)?(?!,?\s+(?:for\s+a\s+period|until|to|from|beyond|past|upon|limit|or\s+(?:limit|describe|interpret)))|"
    r"automatic(?:ally)?\s+(?:[\w()-]+\s+){0,5}?(?:renew\w*|exten\w+|continu\w+)|"
    r"(?:effective|continu\w+|remain\w*)\s+(?:[\w,’'-]+\s+){0,12}?(?:successive|year[\s-]+to|month[\s-]+to|annual|additional\s+(?:term|period)s?\s+of)|"
    r"on\s+a\s+(?:month[\s-]+to[\s-]+month|year[\s-]+to[\s-]+year)|successor\s+franchise|be\s+continued\s+on|(?:renewal|extension)\s+of\s+(?:this|the))\b",
    re.IGNORECASE,
)
_SAME: Final = re.compile(
    r"\b(?:unless|if\s+not)\b(?:(?!\b(?:shall|will|automatically)\b)[^.;]){0,120}\b(?:extended|renewed)|\bsurviv\w+|\bor\s+(?:is\s+)?(?:extended|renewed)\b",
    re.IGNORECASE,
)
_COUNTS_NOT: Final = re.compile(
    r"\b(?:at\s+least|less\s+than|within|later\s+than|fewer\s+than|end\s+of\s+(?:the|each)|expir\w+\s+of\s+(?:the|such)|upon|notice\s+of|(?:initial|original)\s+(?:\w+\s+)?(?:of|is|for)|end\s+of\s+the\s+(?:\w+\s+)?(?:term|period)\s+of)"
    r"\s+(?:(?:the|an?|initial|such|sixty|thirty|ninety)\s+)*[(\[]?$",
    re.IGNORECASE,
)


# Words for a renewal that comes about when nobody acts
_ON_ITS_OWN: Final = re.compile(
    r"\bautomatic\w*|\bthereafter\b|\bsuccessive\b|\bunless\b|\b(?:month|year)[\s-]+to[\s-]+(?:month|year)\b|"
    r"\b(?:additional|further|another|succeeding|subsequent)\s+(?:[\w()-]+\s+){0,4}?(?:periods?|terms?|years?|months?)\b",
    re.IGNORECASE,
)
# "This Agreement shall be renewed": the contract itself, right before the verb
_ITSELF: Final = re.compile(
    rf"\b(?:this|the)\s+(?:[\w-]+\s+){{0,3}}?(?:{_PAPER}|term)\s+(?:shall|will)\s+(?:\w+\s+){{0,2}}?(?:renew\w*|exten\w+)$",
    re.IGNORECASE,
)
# "determine whether the agreement will be renewed", and a heading such as "Renewal of agreements"
_UNDECIDED: Final = re.compile(
    r"\b(?:if|whether|determine|consider\w*)\b[^,;]{0,80}$", re.IGNORECASE
)
_SPEAKS: Final = re.compile(
    r"\b(?:shall|will|may|must|can|cannot|is|are|has|have|renews?|extends?|continues?|remains?|unless|option)\b",
    re.IGNORECASE,
)


# "its election not to extend the Term": what stops a renewal, and no choice to renew
_NOT_TO: Final = re.compile(
    r"\b(?:elect\w*|intent\w*|decision|desire|wish\w*|option|right)\s+not\s+to\s+(?:renew|extend)\b",
    re.IGNORECASE,
)
# "may be amended, modified, renewed or extended only in writing" is about changes
_CHANGED: Final = re.compile(
    r"\b(?:amend(?:ed)?|modif(?:y|ied)|waived?|supersede[ds]?)\b[^.;]{0,50}$", re.IGNORECASE
)


# "The opening hours may be extended", "extend the Conditions Date", "does not extend the Term"
_SOMETHING_ELSE: Final = re.compile(
    r"\b(?:hours?|shifts?|dates?|deadlines?|milestones?|schedules?|(?:engagement|employment|appointment|contract)\s+of\s+(?:an?|any|each)\s+[\w-]+)\s+"
    r"(?:(?:under|in|of|for)\s+(?:this|the)\s+[\w-]+\s+)?(?:may|shall|can|will)\s+(?:\w+\s+)?be\s+(?:\w+\s+)?(?:extended|prolonged|renewed)\b"
    r"|\b(?:extend|prolong)\s+(?:the|such|any|this|that)\s+(?:(?!(?:term|terminat\w+|expir\w+|end|ending|completion)\b)[\w-]+\s+){0,3}?(?:dates?|deadlines?|hours|shifts?|time(?:\s+for)?|due\s+date|cure\s+period|notice\s+period)\b"
    r"|\b(?:does|do|shall|will|would)\s+not\s+(?:[\w]+\s+(?:[\w]+\s+){0,5}?(?:and|or)\s+(?:does\s+not\s+)?)?(?:operate\s+to\s+)?extend\s+the\s+term\b(?=[^;]{0,40}$)",
    re.IGNORECASE,
)


def read_renewal(text: str, start: int, end: int, times: Times) -> RenewalFind | None:
    """Return what a sentence says about renewing the contract."""
    end = min(end, start + 1500)
    words = _NOT_TO.sub(lambda m: " " * len(m[0]), text[start:end])
    if _RENEWS.search(words) is None or _SPEAKS.search(words) is None:
        return None
    if _BACKGROUND.search(words, 0, 200) or speaks_of_another(text, start, end):
        return None
    if names_another(text, start, end) or _SOMETHING_ELSE.search(words):
        return None
    for acts in _RENEWING.finditer(words):
        if _NOTIFY.search(words, max(0, acts.start() - 185), acts.start()):
            continue  # "give notice that the Lease is not renewed" describes a message
        if _elsewhere(words, acts) or _SAME.search(words, max(0, acts.start() - 130), acts.end()):
            continue
        if _UNDECIDED.search(words, max(0, acts.start() - 100), acts.start()):
            continue
        if _CHANGED.search(words, max(0, acts.start() - 60), acts.start()):
            continue
        near = words[max(0, acts.start() - 260) : acts.end() + 60]
        if _SUBJECT.search(near) is None and not re.match(r"\W*it\b", words, re.IGNORECASE):
            continue
        return _renewal(words, start, acts, times)
    return None


# A count of terms is distinct from the length of each one. In "two
# successive one-year terms", "two" limits renewals and "one" measures time.
_TERM_COUNT: Final = re.compile(
    rf"\b(?P<count>{COUNT}{RESTATED}|single)\s+"
    r"(?:(?:successive|consecutive|additional|further|renewal|extension|optional|possible)\s+){0,3}"
    rf"(?:(?:{COUNT}{RESTATED}[\s-]{{1,3}}(?:month|quarter|week|year)s?|annual|yearly|monthly)\s+)?"
    r"(?:(?:renewal|extension)\s+)?(?:terms?|periods?|renewals?|extensions?)\b",
    re.I,
)
_COUNT_BOUND: Final = re.compile(
    r"\b(?:(?P<upper>not?\s+more\s+than)|at\s+least|minimum\s+of|not?\s+(?:less|fewer)\s+than"
    r"|more\s+than)\s+$",
    re.I,
)
_EXPLICIT_CAP: Final = re.compile(
    r"\b(?:up\s+to|not?\s+more\s+than|at\s+most|maximum\s+of|not\s+to\s+exceed"
    r"|in\s+no\s+(?:event|case)\s+more\s+than)\s+"
    rf"(?P<count>once\b|twice\b|{COUNT}{RESTATED}(?=\s+(?:times|renewals?|extensions?)\b))"
    r"(?!(?:\s+times)?\s+(?:per|each|every|an?)\b)",
    re.I,
)
_AFTER_TERM: Final = re.compile(
    r"\b(?:terms?|periods?|years?|months?|annually|monthly)\s*,?\s*"
    r"(?:but|for|subject\s+to\s+a)?\s*$",
    re.I,
)
_ONCE_TWICE: Final = re.compile(r"\s+(?P<count>once|twice)\s+(?:for|only|in\s+total)\b", re.I)
_OTHER_CHOICE: Final = re.compile(
    r"\b(?:optional|options?\s+(?:to|for)|may\s+(?:also\s+|further\s+)?(?:renew|extend))\b",
    re.I,
)
_TOTAL_LIMIT: Final = re.compile(
    r"\b(?:maximum\s+of|(?:not|in\s+no\s+event)\s+to\s+exceed|up\s+to|no\s+more\s+than)\s+"
    rf"(?:a\s+total\s+of\s+)?{COUNT}{RESTATED}\s+(?:years?|months?|quarters?)\b",
    re.I,
)
_END_LIMIT: Final = re.compile(r"\b(?:until|through|beyond|ending\s+on)\s+$", re.I)


def _ceiling(words: str, begin: int, stop: int) -> re.Match[str] | None:
    """Read a count beside the renewal, separating later notice requirements."""
    if terms := _TERM_COUNT.search(words, begin, stop) or _ONCE_TWICE.match(words, begin, stop):
        return terms
    if limit := _EXPLICIT_CAP.search(words, begin):
        # A proviso after "unless" must explicitly count renewals. Elsewhere,
        # "up to two times" must describe the term, not billing or another act.
        if re.match(r"\s+(?:renewals?|extensions?)\b", words[limit.end() :], re.I):
            return limit
        lead = words[begin : limit.start()]
        if limit.start() < stop and (not lead.strip() or _AFTER_TERM.search(lead)):
            return limit
    return None


def _term_count(match: re.Match[str] | None) -> tuple[int | None, str | None]:
    """Return an explicit limit, declining counts that need a human reading."""
    if match is None:
        return None, None
    before = match.string[max(0, match.start() - 40) : match.start()]
    if (bound := _COUNT_BOUND.search(before)) and not bound["upper"]:
        return None, None
    if re.search(r"\bor\s+$", before, re.I):
        return None, "the text gives alternative renewal counts"
    if match["count"].lower() in ("single", "once"):
        return 1, None
    if match["count"].lower() == "twice":
        return 2, None
    count, conflict = read_count(match["count"])
    if conflict is not None:
        return None, f"the renewal count is {conflict} in words and {count} in figures"
    if count is None or count <= 0 or count != count.to_integral_value():
        return None, "the renewal count is missing or is not a positive whole number"
    return int(count), None


def _renewal(words: str, start: int, acts: re.Match[str], times: Times) -> RenewalFind | None:
    how = _how(words, acts)
    if how is None:
        return None
    if how == "none":
        return RenewalFind(RenewalValue("none"), 1)
    stop = _OPT_OUT.search(words, acts.end()) if how == "automatic" else None
    limit = _ceiling(words, acts.end(), stop.start() if stop else len(words))
    if stop:
        words = words[: stop.start()]  # "unless each party ..." says nothing about repetition
    maximum, doubt = _term_count(limit)
    if limit and how == "automatic" and _OTHER_CHOICE.search(words, acts.end()):
        maximum, doubt = None, "the clause also gives a separate choice to renew"
    part: tuple[int, int] | None = None
    length: DurationValue | None = None
    for item in lengths_in(times.lengths, start, start + len(words)):
        a, b = item.start - start, item.end - start
        if b > len(words) or item.value is None or item.value.unit in _SHORT:
            continue
        if limit and a == limit.start("count"):
            continue  # own_lengths also supplies the total of all successive periods
        if _present_term(words, 0, a, b):
            continue
        before = a < acts.start()
        if before and not re.match(
            r"\W{0,3}(?:renewal|extension|successive|additional)", words[b:]
        ):
            continue
        if not NOTICE_LENGTH.match(words, b) and not _COUNTS_NOT.search(words, max(0, a - 50), a):
            length, part = item.value, (item.start, item.end)
            break
    repeat = _YEARLY.search(words, acts.start())
    if repeat and (part is None or start + repeat.start() < part[0]):
        length = DurationValue(Decimal(1), "year" if repeat["year"] else "month")
        part = (start + repeat.start(), start + repeat.end())
    score = 4 * (how == "automatic") + 2 * (length is not None) + (how == "optional")
    repeats = maximum > 1 if maximum is not None else _AGAIN.search(words, acts.start()) is not None
    if repeats and part:
        if _TOTAL_LIMIT.search(words, part[1] - start):
            doubt = doubt or "the contract limits the total time for renewals"
        for d in _dates_in(times, part[1], start + len(words)):
            if _END_LIMIT.search(words, max(0, d.start - start - 40), d.start - start):
                doubt = doubt or "the contract sets a separate end date for renewals"
    return RenewalFind(RenewalValue(how, length, repeats), score, part, maximum, doubt)


# "The parties agree that this lease shall automatically renew"
_IT_IS_AGREED: Final = re.compile(r"\bparties\s+(?:\w+\s+){0,2}?agree\w*\s+that\b", re.IGNORECASE)


def _how(
    words: str, acts: re.Match[str]
) -> Literal["automatic", "optional", "agreed", "none"] | None:
    """Distinguish consent to renew from a notice or agreement to stop renewal."""
    refusal = _NO.search(words)
    if refusal and refusal.start() < acts.end():
        # "Will not renew unless both parties agree" still offers a way to renew.
        if exception := _EXCEPT.search(words, refusal.end()):
            if _BOTH.search(words, exception.start()):
                return "agreed"
            if _CHOICE.search(words, exception.end()) or _ONE_SIDE.search(words, exception.end()):
                return "optional"
        return "none"
    # "Unless either party gives notice that it will not renew" describes opting out.
    stop = _OPT_OUT.search(words, acts.end())
    lead = _LEADING_EXCEPTION.match(words, 0, acts.start())
    main = words[lead.end() if lead else 0 : stop.start() if stop else len(words)]
    automatic = _BY_ITSELF.search(main)
    if _BOTH.search(_IT_IS_AGREED.sub("", main) if automatic else main):
        return "agreed"
    if not automatic and (_CHOICE.search(main) or _ONE_SIDE.search(main) or _ASKED.search(main)):
        return "optional"
    if (automatic or _AUTOMATIC.search(words)) and (
        _ON_ITS_OWN.search(words) or _ITSELF.search(words, 0, acts.end())
    ):
        return "automatic"
    return None


def _elsewhere(words: str, acts: re.Match[str]) -> bool:
    """Tell whether something other than the contract is renewed or extended."""
    before = words[max(0, acts.start() - 60) : acts.end() + 60]
    return (
        re.search(
            r"\b(?:insurance|polic(?:y|ies)|patents?|registrations?|trademarks?|domain|credit|warrant(?:y|ies)|deadline|holding\s+period|"
            r"time\s+for|delivery|loan|letter\s+of\s+credit|lc|such\s+period|period\s+of\s+time|decision|indemnity|closing|offer(?:ing)?|benefits?|lien|certificates?|bonds?|permits?|visas?|probation\w*|leaves?(?:\s+of\s+absence)?|term\s+of\s+office|time\s+limits?|grievances?|membership|seniority|force\s+majeure|suspended|suspension|protections|duties|(?:this|the)\s+period|subsequent\s+parties)\b",
            before,
            re.IGNORECASE,
        )
        is not None
    )


_LOAN: Final = re.compile(
    r"\b(?:loan|credit|note|indenture|debenture|mortgage|forbearance|lender|borrower)\b",
    re.IGNORECASE,
)


def is_loan(text: str) -> bool:
    """Tell whether the opening words are those of a loan or a note."""
    return len(_LOAN.findall(text, 0, 1500)) > 2


# Speaks of the end of a term, and not of ending the contract at any time
_AT_THE_END: Final = re.compile(
    r"\b(?:renew\w*|nonrenewal|(?:end|expir\w+|conclusion|anniversary|completion)\s+(?:date\s+)?of|then[\s-]current|expiration\s+date|initial\s+term)\b",
    re.IGNORECASE,
)


def ends_a_term(words: str) -> bool:
    """Tell whether a sentence is about a renewal or the end of a term."""
    return _AT_THE_END.search(words) is not None
