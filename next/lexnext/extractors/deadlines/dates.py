"""Finding calendar dates and recurring times."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise
from typing import Final

from lexnext.core.values import DateValue
from lexnext.scanning import Scanner

from .quantities import COUNT, RESTATED, YEAR_WORDS, read_count, read_year

_MONTHS: Final = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
_MONTH_NUMBER: Final = {
    **{name.lower(): number for number, name in enumerate(_MONTHS, 1)},
    **{name[:3].lower(): number for number, name in enumerate(_MONTHS, 1)},
    "sept": 9,
}
_MONTH: Final = (
    r"(?:(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"(?:\.(?=\s+\d))?|JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER"
    r"|(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\b\.?)"
)
_BLANK: Final = r"\[[\s*_●•·.X-]{0,12}\]|_{2,40}|●|\*{2,6}"
_DAY: Final = r"(?:3[01]|[12]\d|0?[1-9])"
# Raised letters come out as "14^(th)", "14/th/" or "14th^" when a web page is made plain text.
_RAISED: Final = r"\s?(?:\^\(?|/|\()(?i:st|nd|rd|th)(?:\)|/|\^|(?![^\W_]))"
_SUFFIX: Final = rf"(?:\s{{0,3}}(?:s\s?t|n\s?d|r\s?d|t\s?h)\b\^?|(?:ST|ND|RD|TH)\b|{_RAISED})?"
_YEAR: Final = r"(?:1[89]\d\d|20\d\d|21\d\d)(?!\d)"
_YEAR_IN_WORDS: Final = rf"(?i:{YEAR_WORDS})"
_WORD_DAYS: Final = [
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
    "twentieth",
    "twenty-first",
    "twenty-second",
    "twenty-third",
    "twenty-fourth",
    "twenty-fifth",
    "twenty-sixth",
    "twenty-seventh",
    "twenty-eighth",
    "twenty-ninth",
    "thirtieth",
    "thirty-first",
]
_WORD_DAY: Final = "|".join(
    name.replace("-", r"[-\s]") for name in sorted(_WORD_DAYS, key=len, reverse=True)
)

_WEEKDAY: Final = r"(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day"

# "14th day of", a ruled line, "March, 1997": the line under a blank that was filled in by hand
_RULE: Final = r"(?:[^\S\n]*\n[^\S\n]*(?:[-_]{2,80}+[^\S\n]*){1,4}+(?=\n))?"

# A page number above a date is no day: "1", a blank line, "May 3, 2016".
_PAGE_BREAK: Final = r"[^\S\n]*\n[^\S\n]*\n"
_MONTH_FIRST: Final = rf"{_MONTH}\s+{_DAY}{_SUFFIX}\s*,?\s*{_YEAR}"

_DATE: Final = re.compile(
    r"(?=[\dJFMASONDtsfenTE\[_●*\u017f])"  # the first characters possible, which is quick to check
    rf"(?:(?<![\w/.])|(?<=\bthe)(?=\d)|(?<=__)|(?<=\s_)(?=[A-Z]))(?<![\w/.]-)(?:"
    # "the 5th day of March, 1999", "____ day of June, 2001"
    rf"(?:(?P<d1>{_DAY}){_SUFFIX}|(?P<w1>(?i:{_WORD_DAY}))(?:\s*\(\d+[a-z ]*\))?"
    rf"|(?P<b1>{_BLANK}))"
    rf"\s+(?i:day)\s+(?i:of){_RULE}\s*,?\s*(?:{_WEEKDAY}\s*,?\s*)?(?:(?P<m1>{_MONTH})|(?P<bm1>{_BLANK}))"
    rf"\s*[,.]?\s*(?:(?:in\s+the\s+year\s+(?:of\s+(?i:our)\s+Lord\s*,?\s+)?)?(?P<y1>{_YEAR}|{_YEAR_IN_WORDS})|(?P<by1>(?:20)?(?:{_BLANK})))"
    # "the 1st day of July", with no year and no list of months after it
    rf"|(?:(?P<d9>{_DAY}){_SUFFIX}|(?P<w9>(?i:{_WORD_DAY})))\s+(?i:day)\s+(?i:of)\s+(?P<m9>{_MONTH})"
    rf"(?!\s*(?:,|and\b|or\b)\s*(?:(?:and|or)\s+)?{_MONTH})(?!\s*,?\s*(?:\d|{_BLANK}))"
    # "March 5, 1999", "March 5", "March [●], 2018"
    rf"|(?P<m2>{_MONTH})\s+(?:(?P<d2>{_DAY}){_SUFFIX}(?![\d%:])|(?P<b2>{_BLANK}))"
    rf"(?:_?\s*,?\s*(?P<y2>{_YEAR}|{_YEAR_IN_WORDS}))?"
    # "5 March 1999", "5th of March 1999"
    rf"|(?P<d3>{_DAY}){_SUFFIX}(?!{_PAGE_BREAK})\s+(?!{_MONTH_FIRST})(?:of\s+)?(?P<m3>{_MONTH})(?:\s*,?\s*(?:of\s+)?(?P<y3>{_YEAR}|{_YEAR_IN_WORDS}))?"
    # "1July 2015"
    rf"|(?P<d8>{_DAY})(?P<m8>{_MONTH})\s+(?P<y8>{_YEAR})"
    # "March 1999"
    rf"|(?P<m4>{_MONTH})\s*,?\s+(?:of\s+)?(?P<y4>{_YEAR})"
    # "15-Mar-2021"
    rf"|(?P<d7>{_DAY})-(?P<m7>{_MONTH})-(?P<y7>{_YEAR}|\d\d)"
    # "1999-03-05", and the "2024.12.16" of digital signatures
    rf"|(?P<y5>{_YEAR})(?P<sep5>[-./])(?P<m5>0[1-9]|1[0-2])(?P=sep5)(?P<d5>0[1-9]|[12]\d|3[01])"
    # "3/5/1999", "3-5-98", "05.03.1999"
    rf"|(?P<n1>\d{{1,2}})(?P<sep>[/.-])(?P<n2>\d{{1,2}})(?P=sep)(?P<y6>{_YEAR}|(?<!\.)(?<!\.\d)(?<!\.\d\d)\d\d)"
    rf")(?![^\W_]|/)"
)
# "Date: 4.5.20". Elsewhere such a number is a clause.
_DOTTED: Final = Scanner(
    r"\b(?i:dated?|signed|agreement|contract)(?:\s+(?:on|of\s+signature))?[^\S\n]*[:-]?[^\S\n]*"
    r"(?P<d>\d{1,2})\.(?P<m>\d{1,2})\.(?P<y>\d\d)(?![\w.])(?=\.?\s|,|$)"
)
# "25 / 05 / 2023", as a form prints it
_SPACED: Final = re.compile(
    r"(?<![\d/])(?P<d>\d{1,2})[^\S\n]/[^\S\n](?P<m>\d{1,2})[^\S\n]/[^\S\n](?P<y>20\d\d)(?!\d|[^\S\n]?/)"
)
_BLANK_DATE: Final = re.compile(rf"(?<!\w)(?:{_BLANK}\s*)?day\s+of\s*(?:{_BLANK})?\s*,\s*{_YEAR}")
# Page furniture that filings repeat: "ACME INC, 10-K, 3/30/2020". It is not contract text.
_FOOTER: Final = re.compile(
    r"\b(?:10-?[KQ]|8-?K|S-?[1348]|F-?[134]|20-?F|6-?K|10-?12[BG]|10-?KSB|10-?QSB|SB-?2|424B\d|N-?\w{1,5}|POS\s\w{2,4}|40-?F|11-?K|T-?3|1-[AK]|DEF\s?14A|SC\s?\w{1,5})"
    r"(?:/A|12G|SB|405)?(?:/A)?,\s*$"
)
_TWO_DIGIT_PIVOT: Final = 50
# "05/11/2003 (Ethiopian Calendar)" is another day in ours.
_OTHER_CALENDAR: Final = re.compile(
    r"\s*,?\s*(?:in\s+the\s+|according\s+to\s+the\s+)?[(\[]?\s*(?:"
    r"(?P<name>Ethiopian|Hijri|Hijra|Islamic|Hebrew|Jewish|Persian|Iranian|Coptic|Buddhist|Julian)"
    r"\s+(?:calendar|era)\b|(?P<letters>E\.C\.|A\.H\.|B\.E\.))",
    re.IGNORECASE,
)
_CALENDAR_LETTERS: Final = {"ec": "ethiopian", "ah": "hijri", "be": "buddhist"}
# "on 2 1 March 2031": a scan put a gap in "21".
_SPLIT_DAY: Final = re.compile(
    r"\b(?:on|from|dated?|of|by|until|before|after|to|and|is|the|till)[^\S\n](?P<ten>[123])[^\S\n]\Z",
    re.IGNORECASE,
)
# "4% per annum" is a rate, "annual leave" a kind of leave and "hourly paid" a kind of staff.
_RATE_BEFORE: Final = re.compile(
    r"(?:%|\bper\s?cent(?:age)?|\bbasis\s+points)\s*\)?\s*$", re.IGNORECASE
)
_NAMES_LEAVE: Final = re.compile(
    r"\s+(?:(?:paid|sick|holiday)\s+)?(?:leave|holidays?|vacation)\b|(?:\s+|-)(?:paid|rated)\b(?!\s+(?:in|by|on|to)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class DateMention:
    """A calendar date as written. ``value`` is ``None`` when part of it is blank."""

    start: int
    end: int
    value: DateValue | None
    alternatives: tuple[DateValue, ...] = ()
    calendar: str | None = None
    """The other calendar that the text names, such as "Ethiopian". Then there is no value."""


def _value(year: int | None, month: int | None, day: int | None) -> DateValue | None:
    try:
        return DateValue(year, month, day)
    except ValueError:
        return None


def _month(name: str) -> int:
    return _MONTH_NUMBER[name.rstrip(".").lower()]


def _word_day(name: str) -> int:
    return _WORD_DAYS.index("-".join(name.lower().replace("-", " ").split())) + 1


def _full_year(year: int) -> int:
    if year >= 100:
        return year
    return year + (1900 if year >= _TWO_DIGIT_PIVOT else 2000)


def _day_leads(written: list[re.Match[str]]) -> bool | None:
    """Return whether the text writes the day first, if a date like 25/12/2019 shows it."""
    leads = set()
    for match in written:
        if match["n1"] and match["sep"] != ".":
            first, second = int(match["n1"]), int(match["n2"])
            if (first > 12) != (second > 12):
                leads.add(first > 12)
    return leads.pop() if len(leads) == 1 else None


def _forms(text: str, *, day_leads: bool) -> list[DateMention]:
    """Return the dates that forms print in their own ways: "4.5.20", "25 / 05 / 2023"."""
    found: list[DateMention] = []
    for match in _DOTTED.finditer(text):
        value = _value(_full_year(int(match["y"])), int(match["m"]), int(match["d"]))
        if value is not None:
            found.append(DateMention(match.start("d"), match.end("y"), value))
    for match in _SPACED.finditer(text):
        first, second, year = int(match["d"]), int(match["m"]), int(match["y"])
        us_order, uk_order = _value(year, first, second), _value(year, second, first)
        readings = [r for r in (us_order, uk_order)[:: -1 if day_leads else 1] if r is not None]
        if readings:
            others = tuple(r for r in readings[1:] if r != readings[0])
            found.append(DateMention(match.start(), match.end(), readings[0], others))
    return found


def _mention(
    text: str, match: re.Match[str], value: DateValue | None, others: tuple[DateValue, ...]
) -> DateMention:
    """Return a date, after a look at the words on both sides of it."""
    start, end = match.span()
    if other := _OTHER_CALENDAR.match(text, end):
        name = other["name"] or _CALENDAR_LETTERS[other["letters"].replace(".", "").lower()]
        return DateMention(start, end, None, calendar=name.capitalize())
    day = match["d3"]
    if (
        value is not None
        and day
        and len(day) == 1
        and (split := _SPLIT_DAY.search(text, max(0, start - 14), start))
        and (whole := _value(value.year, value.month, int(split["ten"] + day)))
    ):
        return DateMention(split.start("ten"), end, whole, (value,))
    return DateMention(start, end, value, others)


def find_dates(text: str, *, day_first: bool = False) -> list[DateMention]:
    """Return every calendar date, in order. Bare years are not dates.

    "03/04/2020" is read as the other numeric dates in the text show. When they
    show nothing, ``day_first`` decides. The other reading is kept as an alternative.
    """
    written = list(_DATE.finditer(text))
    shown = _day_leads(written)
    day_leads = day_first if shown is None else shown
    found: list[DateMention] = []
    for match in written:
        if _FOOTER.search(text, max(0, match.start() - 24), match.start()):
            continue
        value: DateValue | None = None
        others: tuple[DateValue, ...] = ()
        if match["n1"]:
            first, second = int(match["n1"]), int(match["n2"])
            year = _full_year(int(match["y6"]))
            us_order, uk_order = _value(year, first, second), _value(year, second, first)
            if match["sep"] == "." or day_leads:
                us_order, uk_order = uk_order, us_order
            readings = [r for r in (us_order, uk_order) if r is not None]
            if not readings:
                continue
            value = readings[0]
            others = tuple(r for r in readings[1:] if r != value)
        elif match["m1"] or match["bm1"]:
            if match["m1"] and match["y1"] and not match["b1"]:
                day = int(match["d1"]) if match["d1"] else _word_day(match["w1"])
                value = _value(read_year(match["y1"]), _month(match["m1"]), day)
        elif match["m2"]:
            if match["d2"]:
                year_text = match["y2"]
                value = _value(
                    read_year(year_text) if year_text else None,
                    _month(match["m2"]),
                    int(match["d2"]),
                )
        elif match["m3"]:
            value = _value(
                read_year(match["y3"]) if match["y3"] else None,
                _month(match["m3"]),
                int(match["d3"]),
            )
        elif match["m9"]:
            day = int(match["d9"]) if match["d9"] else _word_day(match["w9"])
            value = _value(None, _month(match["m9"]), day)
        elif match["m8"]:
            value = _value(int(match["y8"]), _month(match["m8"]), int(match["d8"]))
        elif match["m4"]:
            value = _value(int(match["y4"]), _month(match["m4"]), None)
        elif match["m7"]:
            value = _value(_full_year(int(match["y7"])), _month(match["m7"]), int(match["d7"]))
        elif match["y5"]:
            value = _value(int(match["y5"]), int(match["m5"]), int(match["d5"]))
            if value is None:
                continue
        found.append(_mention(text, match, value, others))
    found += _forms(text, day_leads=day_leads)
    taken = {(m.start, m.end) for m in found}
    for match in _BLANK_DATE.finditer(text):
        if not any(s < match.end() and match.start() < e for s, e in taken):
            found.append(DateMention(match.start(), match.end(), None))
    return sorted(found, key=lambda m: m.start)


@dataclass(frozen=True, slots=True)
class RecurringMention:
    """A repeated time: every ``interval`` ``unit``s."""

    start: int
    end: int
    interval: int
    unit: str
    times: int = 1
    """How often in each interval: 2 for "twice a year" and "semi-monthly"."""


_ADJECTIVES: Final[dict[str, tuple[int, str]]] = {
    "quarterannual": (1, "quarter"),
    "quarterannually": (1, "quarter"),
    "semiweekly": (1, "week"),
    "semiyearly": (6, "month"),
    "biyearly": (6, "month"),
    "halfmonthly": (1, "month"),
    "halfweekly": (1, "week"),
    "halfannual": (6, "month"),
    "halfannually": (6, "month"),
    "hourly": (1, "hour"),
    "daily": (1, "day"),
    "weekly": (1, "week"),
    "monthly": (1, "month"),
    "quarterly": (1, "quarter"),
    "annual": (1, "year"),
    "annually": (1, "year"),
    "yearly": (1, "year"),
    "per annum": (1, "year"),
    "biweekly": (2, "week"),
    "fortnightly": (2, "week"),
    "semiannual": (6, "month"),
    "semiannually": (6, "month"),
    "biannual": (6, "month"),
    "biannually": (6, "month"),
    "halfyearly": (6, "month"),
    "bimonthly": (2, "month"),
    "semimonthly": (1, "month"),
}
_PERIOD: Final = (
    r"(?:(?:such|relevant|applicable|preceding|prior|current|then-current|next|appropriate|full|complete|succeeding|subsequent|following|successive|partial|given|one|"
    r"calendar|fiscal|contract|license|agreement|financial|accounting|operating|sales|business|working|"
    r"trading|billing|reporting|royalty|payment|service|policy|program|holiday|selling)\s+){0,3}"
)
_UNIT: Final = r"(?P<unit>hour|day|week|month|quarter|year)"
_NTH: Final = (
    r"(?:first|last|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|fifteenth|twentieth|"
    r"twenty-fifth|thirtieth|final|1?\d\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)|[23]\d\s?(?:s\s?t|n\s?d|r\s?d|t\s?h))\b"
    r"(?:\s*\(\d+\s*[a-z]*\s?[a-z]?\))?"
)
_TWICE: Final = frozenset(["semiweekly", "semimonthly", "halfmonthly", "halfweekly"])
_TIMES: Final = re.compile(
    rf"\b(?:(?P<once>once)|(?P<twice>twice)|(?P<count>{COUNT}){RESTATED}\s+times)\s+(?:in\s+)?$",
    re.IGNORECASE,
)
_ONE_OFF: Final = re.compile(
    r"\s+(?:immediately\s+|next\s+)?(?:following|after|in\s+which|during\s+which|preceding|before|prior\s+to|that)\b",
    re.IGNORECASE,
)
_RECURRING: Final = re.compile(
    r"(?=[\dtafslneopmywbhdq(])(?:(?=\d)|(?<![^\W_]))(?:"  # quick to check, and most places fail it
    # "the first day of each month", "the 15th of the month"
    rf"(?:(?:the|a)\s+)?(?:\(?{_NTH}\)?\s+)(?:(?:business|working|calendar|trading)\s+)?(?:days?\s+)?of\s+"
    rf"(?:(?:the\s+)?(?:last|first|second)\s+(?:month|week)\s+(?:of|in)\s+)?"
    rf"(?:(?P<all>each|every|any)|the|such|a)\s+(?:and\s+every\s+)?(?:immediately\s+)?{_PERIOD}{_UNIT}\b"
    # "first day of January, April, July and October"
    rf"|(?:the\s+)?{_NTH}\s+days?\s+of\s+(?P<months>{_MONTH}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+){_MONTH}){{1,11}})(?:\s*,?\s*{_YEAR})?(?!\s*,?\s*\d)"
    # "every six months", "every other week"
    rf"|(?:every|each)\s+(?P<count>\d{{1,3}}(?!\d)|{COUNT}{RESTATED}|other)\s*"
    rf"(?:calendar\s+|consecutive\s+)?(?P<unit2>hour|day|week|month|quarter|year)s?\b"
    # "each calendar quarter", "per year", "in any fiscal year"
    rf"|(?:(?:each|every)\s+(?:and\s+every\s+)?|per\s+|any\s+(?=(?:such\s+)?(?:calendar|fiscal|contract|given|one)\s)){_PERIOD}(?P<unit3>hour|day|week|month|quarter|year)\b"
    # English quarter days: "quarterly in advance on the usual quarter days"
    rf"|(?:(?:each\s+of\s+)?the\s+(?:usual|four|four\s+usual|English)|each(?:\s+usual)?)\s+(?P<unit8>quarter)\s+days?\b"
    # "five days a week"
    rf"|(?<=hours\s)a\s+(?P<unit4>day|week)\b|(?<=days\s)a\s+(?P<unit5>week|month|year)\b|(?<=times\s)an?\s+(?P<unit6>day|week|month|year)\b|once\s+an?\s+(?P<unit7>day|week|month|year)\b"
    rf"|\b(?P<onto>month|year|week)(?:-|\s)to(?:-|\s)(?:month|year|week)\b"
    rf"|(?<![\w-])(?P<adjective>per\s+annum|(?:(?:semi|bi|half)[\s-]?)?(?:annual(?:ly)?|monthly|weekly|yearly)|hourly|daily|quarterly|quarter-annual(?:ly)?|fortnightly)\b(?![\w-]))",
    re.IGNORECASE,
)
_NAME_FOLLOWS: Final = re.compile(r"\s+(?:[A-Z][\w&]*)")


def _spacing(months: str) -> tuple[int, str]:
    numbers = [_month(m) for m in re.findall(_MONTH, months)]
    gaps = {(b - a) % 12 for a, b in zip(numbers, [*numbers[1:], numbers[0]], strict=True)}
    if len(gaps) == 1 and (gap := gaps.pop()):
        return (1, "quarter") if gap == 3 else (gap, "month")
    if all((b - a) % 12 == 1 for a, b in pairwise(numbers)):
        return 1, "month"
    return 1, "year"


def find_recurring(text: str) -> list[RecurringMention]:
    """Return every repeated time, in order."""
    found = []
    for match in _RECURRING.finditer(text):
        if match.start() and text[match.start() - 1].isalnum():
            continue
        if _RATE_BEFORE.search(text, max(0, match.start() - 24), match.start()) and (
            match["unit3"] or (match["adjective"] or "").lower().startswith("per")
        ):
            continue
        interval, unit, times = 1, "day", 1
        if match["adjective"]:
            word = match["adjective"]
            if _NAMES_LEAVE.match(text, match.end()):
                continue
            if word[0].isupper() and not word.isupper() and _NAME_FOLLOWS.match(text, match.end()):
                before = text[: match.start()].rstrip()[-1:]
                if before not in ("", "."):
                    continue  # "Annual Fee" is a name
            if word.isupper() and re.match(
                r"\s+(?!(?:IN|ON|BY|AND|OR|AT|TO|FOR)\b)[A-Z]{2}",
                text[match.end() : match.end() + 8],
            ):
                continue  # "ANNUAL PERCENTAGE RATE"
            key = " ".join(word.lower().split())
            key = key if key == "per annum" else re.sub(r"[\s-]", "", key)
            interval, unit = _ADJECTIVES[key]
            times = 2 if key in _TWICE else 1
        elif match["months"]:
            interval, unit = _spacing(match["months"])
        elif match["count"]:
            word = match["count"].lower()
            number = Decimal(2) if word == "other" else read_count(word)[0]
            unit = match["unit2"].lower()
            if not number or number != int(number):
                continue
            interval = int(number)
        else:
            unit = next(
                match[name].lower()
                for name in ("unit", "unit3", "unit4", "unit5", "unit6", "unit7", "unit8", "onto")
                if match[name]
            )
            if match["unit"] and not match["all"] and _ONE_OFF.match(text, match.end()):
                continue  # "the first day of the month following the Closing"
            if not match["unit"] and (
                often := _TIMES.search(text, max(0, match.start() - 40), match.start())
            ):
                count = read_count(often["count"])[0] if often["count"] else None
                times = 1 if often["once"] else 2 if often["twice"] else int(count or 1)
        found.append(RecurringMention(match.start(), match.end(), interval, unit, times))
    return found
