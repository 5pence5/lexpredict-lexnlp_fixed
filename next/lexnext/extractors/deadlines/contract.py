"""What the contract itself says about counting time.

Three things matter for a due date: how the contract defines a Business Day,
what happens when a due date falls on another day, and which dates its defined
terms stand for ("dated as of March 5, 2020 (the "Effective Date")").
"""

# ruff: noqa: RUF001  # contracts use curly quotes
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Final, Literal

from lexnext.core.values import DateValue

from .calendars import BusinessCalendar, get_calendar, joint
from .dates import DateMention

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

    def calendar(self) -> BusinessCalendar:
        """Return the joint calendar of the places that are known."""
        return joint(*(get_calendar(code) for code in self.calendars))


@dataclass(frozen=True, slots=True)
class RollRule:
    """What happens to a date that is not a Business Day."""

    start: int
    end: int
    roll: Roll
    scope: RollScope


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
class ContractTime:
    """Everything the contract says about counting time."""

    business_days: tuple[BusinessDayRule, ...] = ()
    rolls: tuple[RollRule, ...] = ()
    defined_dates: tuple[DefinedDate, ...] = ()


_US_STATES: Final = (
    "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|"
    "Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|"
    "Mississippi|Missouri|Montana|Nebraska|Nevada|New\\s+Hampshire|New\\s+Jersey|New\\s+Mexico|North\\s+Carolina|"
    "North\\s+Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode\\s+Island|South\\s+Carolina|South\\s+Dakota|"
    "Tennessee|Texas|Utah|Vermont|Virginia|Washington|West\\s+Virginia|Wisconsin|Wyoming|San\\s+Francisco|"
    "Los\\s+Angeles|Chicago|Boston|Houston|Dallas|Atlanta|Philadelphia"
)
# Banks across the United States close on Federal Reserve holidays.
_PLACES: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("US-NYSE", re.compile(r"New\s+York\s+Stock\s+Exchange|\bNYSE\b|\bNasdaq\b", re.IGNORECASE)),
    ("US-NY", re.compile(r"New\s+York(?!\s+Stock)", re.IGNORECASE)),
    ("US-FED", re.compile(r"Federal\s+Reserve", re.IGNORECASE)),
    ("US-FEDERAL", re.compile(r"\bfederal\s+(?:legal\s+|public\s+|bank\s+)?holiday", re.IGNORECASE)),  # noqa: E501
    ("US-FED", re.compile(rf"\b(?:{_US_STATES})\b|\bUnited\s+States\b|\bU\.S\.(?:A\.)?|\bUSA\b")),
    ("GB-ENG", re.compile(r"\bLondon\b|\bEngland\b|\bWales\b|\bUnited\s+Kingdom\b|\bU\.?K\.?\b")),
    ("GB-SCT", re.compile(r"\bScotland\b|\bEdinburgh\b|\bGlasgow\b|\bScottish\b")),
    ("GB-NIR", re.compile(r"\bNorthern\s+Ireland\b|\bBelfast\b")),
    ("EU-TARGET", re.compile(r"\bTARGET\s?2?\b|\bT2\b")),
    ("DE", re.compile(r"\bGermany\b|\bFrankfurt\b|\bBerlin\b|\bMunich\b")),
    ("CA-ON", re.compile(r"\bToronto\b|\bOntario\b")),
)  # fmt: skip
_ELSEWHERE: Final = re.compile(
    r"\b(?:Tokyo|Japan|Paris|France|Rome|Italy|Milan|Hong\s+Kong|Singapore|China|PRC|Beijing|Shanghai|Taiwan|Taipei|"
    r"Korea|Seoul|India|Mumbai|Sydney|Melbourne|Australia|New\s+Zealand|Auckland|Switzerland|Zurich|Geneva|Basel|"
    r"Sweden|Stockholm|Denmark|Copenhagen|Norway|Oslo|Finland|Helsinki|Netherlands|Amsterdam|Belgium|Brussels|"
    r"Luxembourg|Spain|Madrid|Portugal|Lisbon|Ireland(?<!Northern\sIreland)|Dublin|Austria|Vienna|Israel|Tel\s+Aviv|Dubai|"
    r"Mexico(?<!New\sMexico)|Brazil|S[ãa]o\s+Paulo|Argentina|Colombia|Bogot[áa]|Chile|Montreal|Montr[ée]al|Qu[ée]bec|Vancouver|"
    r"British\s+Columbia|Calgary|Alberta|Canada|Moscow|Russia|Cyprus|Nicosia|Bermuda|Cayman\s+Islands|South\s+Africa|"
    r"Johannesburg|Poland|Warsaw|Greece|Athens|Turkey|Istanbul|Malaysia|Thailand|Bangkok|Philippines|Manila|Indonesia)\b"
)
_DEFINITION: Final = re.compile(
    r"[\"“”](?P<term>(?:business|working|banking|trading)\s+days?)[\"“”]\s*(?:\([^)]{0,80}\)\s*)?"
    r"(?:shall\s+mean|means?|refers?\s+to|is\s+defined\s+as|shall\s+refer\s+to|:)\s*",
    re.IGNORECASE,
)
_DEFINITION_END: Final = re.compile(r"[.;](?=\s+[A-Z\"“(]|\s*$|\s*\n)|\n\s*\n")
_ABBREVIATED: Final = re.compile(r"\b(?:U\.S|U\.K|U\.S\.A|St|Inc|No)$")

_ROLL: Final = re.compile(
    r"(?:(?:falls?|falling|occurs?|due|is|are|be|ends?|expires?|day)\s+(?:due\s+)?(?:on\s+)?(?:a\s+day\s+)?(?:(?:that|which)\s+)?"
    r"(?:is\s+|on\s+)?(?:not\s+(?:on\s+)?a|other\s+than\s+a|not\s+be\s+a)\s+(?:business|working|banking)\s+day"
    r"|(?:on|is)\s+(?:a\s+)?(?:weekend|saturday)[^.;]{0,80}?(?:holiday|sunday|business\s+day))"
    r"[^.;]{0,200}?\b(?:the\s+|to\s+|on\s+|until\s+)?(?:immediately\s+|first\s+|next\s+|then\s+)?"
    r"(?P<direction>next|following|succeeding|first|preceding|previous|prior)\s+(?:(?:succeeding|following|occurring|day\s+that\s+is\s+a)\s+)?"
    r"(?:business|working|banking)\s+day"
    r"(?P<modified>[^.;]{0,60}?(?:unless|except)[^.;]{0,60}?(?:next|following)\s+(?:calendar\s+)?month)?",
    re.IGNORECASE,
)

_TERM_AFTER: Final = re.compile(
    r"\s*,?\s*(?:\((?:the|this|its|hereinafter|herein|collectively|such\s+date(?:\s+being)?|,|\s|called|referred|to|as|date)*\s*"
    r"[\"“”](?P<term>[A-Z][\w’' -]{2,40})[\"“”][^)]{0,40}\)?)"
)
_TERM_BEFORE: Final = re.compile(
    r"[\"“”](?P<term>[A-Z][\w’' -]{2,40}(?:Date|Deadline|Closing|Day))[\"“”]\s*"
    r"(?:(?:shall\s+)?(?:mean|be)s?|is|:)\s*(?:on\s+)?$"
)


def _definition_end(text: str, start: int) -> int:
    limit = min(len(text), start + 900)
    for match in _DEFINITION_END.finditer(text, start, limit):
        if not _ABBREVIATED.search(text, start, match.start()):
            return match.start()
    return limit


def _calendars(words: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    codes: list[str] = []
    for code, pattern in _PLACES:
        if pattern.search(words) and code not in codes:
            codes.append(code)
    if (
        "US-NY" in codes
        and "US-FED" in codes
        and not re.search(rf"\b(?:{_US_STATES})\b|Federal\s+Reserve", words)
    ):
        codes.remove("US-FED")  # "New York, New York, USA" is one place
    if "GB-NIR" in codes and "GB-ENG" in codes and not re.search(r"London|England|Wales", words):
        codes.remove("GB-ENG")
    if not codes and re.search(r"\bfederal\b", words, re.IGNORECASE):
        codes.append("US-FEDERAL")
    unknown = tuple(dict.fromkeys(" ".join(m[0].split()) for m in _ELSEWHERE.finditer(words)))
    return tuple(codes) or ("WEEKENDS",), unknown


def read_contract_time(text: str, dates: tuple[DateMention, ...]) -> ContractTime:
    """Read the contract's own rules about time."""
    definitions = []
    for match in _DEFINITION.finditer(text):
        end = _definition_end(text, match.end())
        words = text[match.end() : end]
        if not re.search(r"\b(?:sunday|weekend|holiday|bank|friday|open)", words, re.IGNORECASE):
            continue  # "has the meaning given in the Credit Agreement"
        codes, unknown = _calendars(words)
        term = " ".join(match["term"].split())
        definitions.append(BusinessDayRule(match.start(), end, term, codes, unknown))

    rolls = []
    for match in _ROLL.finditer(text):
        word = match["direction"].lower()
        roll: Roll = "previous" if word in ("preceding", "previous", "prior") else "next"
        if roll == "next" and match["modified"]:
            roll = "modified_next"
        near = text[max(0, match.start() - 200) : match.end()]
        scope: RollScope = "any"
        if re.search(
            r"\b(?:facsimile|fax\w*|e-?mail|sent|transmi\w+|deemed\s+(?:\w+\s+){0,3}(?:given|received|effective))\b",
            near,
            re.IGNORECASE,
        ):
            scope = "notice"
        elif re.search(r"\bpa(?:y|yment|yments|yable|id)\b", near, re.IGNORECASE) and not re.search(
            r"\b(?:any|other)\s+(?:act|action|date|period|obligation|performance)\b",
            near,
            re.IGNORECASE,
        ):
            scope = "payment"
        rolls.append(RollRule(match.start(), match.end(), roll, scope))

    defined = []
    for mention in dates:
        value = mention.value
        if value is None or value.year is None or value.month is None or value.day is None:
            continue
        after = _TERM_AFTER.match(text, mention.end)
        before = (
            None if after else _TERM_BEFORE.search(text, max(0, mention.start - 90), mention.start)
        )
        found = after or before
        if found is None or re.search(
            r"Agreement|Contract|Party|Company|Buyer|Seller", found["term"]
        ):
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
    return ContractTime(tuple(definitions), tuple(rolls), tuple(defined))


def plain_date(value: DateValue) -> date | None:
    """Return a ``date``, or ``None`` when the text gives only part of one."""
    if value.year is None or value.month is None or value.day is None:
        return None
    return date(value.year, value.month, value.day)
