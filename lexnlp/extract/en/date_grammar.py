"""
Grammar for the dates of English contracts.

Three kinds of mentions are read, each at its exact position:
    - complete dates: "the 22nd day of August, 2005", "10/02/2019", "20-Dec-16", with or without a time of day;
    - dates which leave out what the next one says: "June 1 through June 30, 2017", "15 and 16 December 2021";
    - partial dates: "June 2017" has no day, "March 31" has no year, "by June" has neither.

What the text leaves out is filled in, and named in ``DateMention.implied_parts``.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import datetime
from dataclasses import dataclass

import regex as re
from num2words import num2words

from lexnlp.extract.en.times import find_time_zone

MONTH_NUMBERS = {
    name: number
    for number, names in enumerate(
        (
            ("january", "jan"),
            ("february", "febr", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sept", "sep"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}
ORDINAL_DAYS = {num2words(day, ordinal=True): day for day in range(1, 32)}

# Two-digit years from here on are of the 20th century
CENTURY_PIVOT = 50


@dataclass(frozen=True)
class DateMention:
    date: datetime.date | datetime.datetime
    coords: tuple[int, int]
    # "day", "month", "year": the parts which the text does not state
    implied_parts: tuple[str, ...] = ()
    # IANA name of the zone of a time of day, such as "America/New_York"
    time_zone: str | None = None


_MONTH_NAME = rf"(?P<month>{'|'.join(MONTH_NUMBERS)})"
_MONTH = rf"{_MONTH_NAME}(?![^\W\d_])\.?"
_ORDINAL_WORDS = "|".join(sorted(ORDINAL_DAYS, key=len, reverse=True)).replace("-", r"[\s\-]+")
# "20t h": converters of PDF files split raised ordinal endings
_ORDINAL_ENDING = r"\s{0,2}(?:s\s?t|n\s?d|r\s?d|t\s?h)(?![^\W\d_])"
_DAY = rf"(?:(?P<day>\d{{1,2}})(?!\d)(?:{_ORDINAL_ENDING})?|(?P<day_word>{_ORDINAL_WORDS})(?![^\W\d_]))"
_YEAR = r"(?P<year>(?:1[6-9]|2[01])\d{2}|(?<=['’])\d{2})(?!\d|[.,]\d|\s?%)"
# "March 5, 2019.1": behind a day and a month a footnote number may follow
_YEAR_AFTER_DAY = r"(?P<year>(?:1[6-9]|2[01])\d{2}|(?<=['’])\d{2})(?!\d)"
# Plain text filings underline words with a row of dashes on the next line, which can fall inside a date
_UNDERLINE = r"(?:[\-=]{3,}\s++)*+"
_COMMA = rf"\s*+(?:,\s*+)?{_UNDERLINE}(?:of\s++)?['’]?"
_WEEKDAY = r"(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day\s*+(?:,\s*+)?)?"
_DAY_OF = rf"(?:\s+day)?(?:\s+of(?:\s+the\s+month\s+of)?)?[\s,\-]*+{_WEEKDAY}"

COMPLETE_DATE_RE = re.compile(
    rf"""
    (?<![^\W\d_]){_MONTH}(?:-|\s*+(?:,\s*+)?{_UNDERLINE}(?:the\s+)?){_DAY}(?:-|{_COMMA}){_YEAR_AFTER_DAY}
    |
    (?<![^\W_]|[./])(?<!\w-)(?:
        {_DAY}{_DAY_OF}{_MONTH}(?:-\s?|(?:\s+day(?=\s+of\b))?{_COMMA}){_YEAR_AFTER_DAY}
        |
        (?P<day>\d{{1,2}})(?P<separator>[\-/]){_MONTH}(?P=separator)(?P<year>\d{{2}})(?![\w/\-])
        |
        (?P<day>\d{{1,2}}){_MONTH_NAME}(?P<year>\d{{2}}|(?:19|20)\d{{2}})(?!\w)
        |
        (?P<first>\d{{1,2}})(?P<separator>[/\-])(?P<second>\d{{1,2}})(?P=separator)
            (?P<year>(?:19|20)\d{{2}}|\d{{2}})(?![\d/\-]|\.\d)
        |
        (?P<year>(?:1[6-9]|2[01])\d{{2}})(?P<separator>[/\-])(?P<first>\d{{1,2}})(?P=separator)(?P<second>\d{{1,2}})
            (?![\d/\-]|\.\d|[^\W\dT_])
        |
        (?P<first>\d{{1,2}})\.(?P<second>\d{{1,2}})\.(?P<year>(?:19|20)\d{{2}})(?![\d/\-]|\.\d)
    )""",
    re.IGNORECASE | re.VERBOSE,
)

# Partial dates need the capital letter: "the parties may 5 times ..."
_CAPITAL_MONTH = rf"(?=(?-i:[A-Z])){_MONTH}"
YEARLESS_DATE_RE = re.compile(
    rf"(?<![\w./\-$])(?:{_DAY}(?:\s+day)?(?:\s+of)?\s+{_CAPITAL_MONTH}|{_CAPITAL_MONTH}\s*{_DAY}(?![/\-]?\d|[.,]\d|\s?%))",
    re.IGNORECASE,
)
MONTH_AND_YEAR_RE = re.compile(rf"(?<![\w/])(?<!\d-){_CAPITAL_MONTH}(?:-|{_COMMA}){_YEAR}", re.IGNORECASE)
MONTH_RE = re.compile(
    rf"(?<!\w)(?:by|until|till|before|after|since|through|in|during|from|the\s+month\s+of)\s+(?:the\s+end\s+of\s+)?"
    rf"(?P<mention>{_CAPITAL_MONTH})(?!\s*\d|\s+[A-Z])",
    re.IGNORECASE,
)

# "15 and 16 December 2021", "March 5 and 6, 2021"
_JOINT = r"\s*+(?:,?+\s*+(?:and|or|to|through|until)\b|[\-–—])\s*+(?:the\s+)?"
DAY_BEFORE_DATE_RE = re.compile(rf"(?<![\w.,/$\-]){_DAY}(?:\s+day)?{_JOINT}$", re.IGNORECASE)
DAYS_OF_MONTH_RE = re.compile(
    rf"(?<!\w)(?P<first_date>{_MONTH}\s*(?P<first>\d{{1,2}})(?:{_ORDINAL_ENDING})?){_JOINT}"
    rf"(?P<second_date>(?P<second>\d{{1,2}})(?:{_ORDINAL_ENDING})?{_COMMA}{_YEAR})",
    re.IGNORECASE,
)
# "13-14 April 2016"
DAY_RANGE_RE = re.compile(
    rf"(?<![\w./\-])(?P<first_date>(?P<first>\d{{1,2}})(?:{_ORDINAL_ENDING})?)\s?[\-–—]\s?"
    rf"(?P<second_date>(?P<second>\d{{1,2}})(?:{_ORDINAL_ENDING})?{_DAY_OF}{_MONTH}{_COMMA}{_YEAR_AFTER_DAY})",
    re.IGNORECASE,
)
# "9/28/12-10/31/12"
_NUMERIC_DATE = r"\d{1,2}/\d{1,2}/(?:(?:19|20)\d{2}|\d{2})"
NUMERIC_RANGE_RE = re.compile(rf"(?<![\w./\-]){_NUMERIC_DATE}\s?(?P<dash>[\-–—])\s?{_NUMERIC_DATE}(?![\w/\-]|\.\d)")
YEAR_FOLLOWS_RE = re.compile(
    r"\s*+(?:,?+\s*+(?:and(?:\s+ending(?:\s+on)?)?|or|to|through|until)\b|,|[\-–—])\s*+", re.IGNORECASE
)

# Mentions without a date: the day or the year is still to be filled in
_BLANK = r"(?:[_\u2022\u25cf]+|\[[\s_\u2022\u25cf*]*\])"
BLANK_DATE_RE = re.compile(
    rf"""
    (?<!\w)(?:
        {_BLANK}(?:\s?(?:st|nd|rd|th))?\s{{0,2}}(?:day\s+)?(?:of\s+)?{_MONTH}{_COMMA}\d{{4}}
        |
        {_MONTH}\s{{0,2}}{_BLANK}\s?(?:st|nd|rd|th)?\s*+(?:,\s*+)?\d{{4}}
        |
        {_MONTH}\s*+{_DAY}\s*+,\s*+\d{{0,3}}{_BLANK}
    )""",
    re.IGNORECASE | re.VERBOSE,
)
# "March 31 of each year", "April 1 of a particular calendar year", "every January 1"
RECURS_AFTER_RE = re.compile(
    r"[\s,]*(?:(?:of|in|during)\s+)?(?:each|every|any|such|that|a|the)\b[^.;:()\d]{0,40}?\b(?:years?|anniversary)\b",
    re.IGNORECASE,
)
RECURS_BEFORE_RE = re.compile(r"\b(?:each|every)\s+$", re.IGNORECASE)

_CLOCK_TIME = (
    r"(?:(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2})(?:\.\d+)?)?(?:\s*(?P<half>[ap])\.?\s?m\b\.?)?"
    r"|(?P<hour>\d{1,2})\s*(?P<half>[ap])\.?\s?m\b\.?)"
)
# "29MAY19 1350", in telex style
COMPACT_DATE_RE = re.compile(r"\d{1,2}[A-Z]{3,4}\d{2,4}", re.IGNORECASE)
COMPACT_TIME_RE = re.compile(r"\s+(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>)(?P<half>)(?![\w,.])")
_TIME_ZONE = r"(?:\s*+(?:,\s*+)?(?:\(?[A-Z]{2,4}\)?|(?:\w+\s+){1,3}time)\b)?"
TIME_BEFORE_RE = re.compile(rf"(?<![\w:.])(?P<time>{_CLOCK_TIME}){_TIME_ZONE}[\s,]*(?:on\s+)?$", re.IGNORECASE)
TIME_AFTER_RE = re.compile(rf"(?:[\s,]*(?:at\s+)?|T){_CLOCK_TIME}Z?(?!\w)", re.IGNORECASE)
MAX_TIME_LENGTH = 60

# In tables and page footers wide gaps separate numbers from dates: "Page 24   May 2004"
WIDE_GAP_RE = re.compile(r"(?<=\S)[^\S\n]{3,}(?=\S)|\n\s*\n")
PAGE_NUMBER_RE = re.compile(r"\bpage\s+$", re.IGNORECASE)


def _get_year(match: re.Match) -> int:
    year = int(match.group("year"))
    if year < 100:
        year += 1900 if year >= CENTURY_PIVOT else 2000
    return year


def _get_day(match: re.Match) -> int:
    day_word = match.group("day_word")
    return ORDINAL_DAYS[re.sub(r"[\s\-]+", "-", day_word.lower())] if day_word else int(match.group("day"))


def _get_month(match: re.Match) -> int:
    return MONTH_NUMBERS[match.group("month").lower()]


def _make_date(year: int, month: int, day: int) -> datetime.date | None:
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def _get_complete_date(match: re.Match, day_first: bool) -> datetime.date | None:
    if not match.group("first"):
        return _make_date(_get_year(match), _get_month(match), _get_day(match))
    month, day = int(match.group("first")), int(match.group("second"))
    year_first = match.start("year") < match.start("first")
    if not year_first and (month > 12 or (day_first and day <= 12)):
        month, day = day, month
    return _make_date(_get_year(match), month, day)


def _get_time(match: re.Match) -> datetime.time | None:
    hour, minute = int(match.group("hour")), int(match.group("minute") or 0)
    if match.group("half"):
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if match.group("half").lower() == "p" else 0)
    try:
        return datetime.time(hour, minute, int(match.group("second") or 0))
    except ValueError:
        return None


def _add_time(text: str, mention: DateMention) -> DateMention:
    """
    The time is the one which the text states, and its zone is named beside it.
    """
    start, end = mention.coords
    offset = max(0, start - MAX_TIME_LENGTH)
    after = TIME_AFTER_RE.match(text, end)
    if not after and COMPACT_DATE_RE.fullmatch(text, start, end):
        after = COMPACT_TIME_RE.match(text, end)
    before = None if after else TIME_BEFORE_RE.search(text[offset:start])
    if after:
        time, coords, time_end = _get_time(after), (start, after.end()), after.end()
    elif before:
        time, coords, time_end = _get_time(before), (offset + before.start(), end), offset + before.end("time")
    else:
        return mention
    if not time:
        return mention
    # Midnight is no different from a date without a time
    date = datetime.datetime.combine(mention.date, time) if time != datetime.time() else mention.date
    zone = find_time_zone(text, time_end)
    return DateMention(date, coords, mention.implied_parts, zone[0] if zone else None)


class _Mentions:
    """
    Mentions found so far, none of which overlap.
    """

    def __init__(self, text: str) -> None:
        self.found: list[DateMention] = []
        self.taken = bytearray(len(text))

    def is_free(self, start: int, end: int) -> bool:
        return not any(self.taken[start:end])

    def take(self, start: int, end: int) -> None:
        self.taken[start:end] = b"\x01" * (end - start)

    def add(self, date: datetime.date | None, coords: tuple[int, int], implied_parts: tuple[str, ...] = ()) -> None:
        if date and self.is_free(*coords):
            self.found.append(DateMention(date, coords, implied_parts))
            self.take(*coords)


def _find_complete_dates(text: str, mentions: _Mentions, day_first: bool) -> None:
    for match in NUMERIC_RANGE_RE.finditer(text):
        sides = [
            (start, COMPLETE_DATE_RE.fullmatch(text[start:end].strip()))
            for start, end in ((match.start(), match.start("dash")), (match.end("dash"), match.end()))
        ]
        dates = [_get_complete_date(side, day_first) if side else None for _, side in sides]
        if all(dates) and dates[0] <= dates[1]:
            for (start, side), date in zip(sides, dates, strict=True):
                start += text[start].isspace()
                mentions.add(date, (start, start + side.end()))

    for match in (*DAYS_OF_MONTH_RE.finditer(text), *DAY_RANGE_RE.finditer(text)):
        year, month = _get_year(match), _get_month(match)
        first, second = (_make_date(year, month, int(match.group(group))) for group in ("first", "second"))
        if first and second and first < second:
            mentions.add(first, match.span("first_date"))
            mentions.add(second, match.span("second_date"))

    position = 0
    while match := COMPLETE_DATE_RE.search(text, position):
        start, position = match.span()
        if match.group("month") and match.start("day") == start:
            between = text[match.end("day") : match.start("month")]
            if (WIDE_GAP_RE.search(f"0{between}0") and between.isspace()) or PAGE_NUMBER_RE.search(
                text[max(0, start - 10) : start]
            ):
                # The number is not the day; there may be a date behind it
                position = match.end("day")
                continue
        date = _get_complete_date(match, day_first)
        if not date or not mentions.is_free(start, position):
            continue
        mentions.add(date, (start, position))
        if match.group("month") and match.start("month") > start:
            offset = max(0, start - 40)
            earlier = DAY_BEFORE_DATE_RE.search(text[offset:start])
            if earlier and (day := _get_day(earlier)) < date.day:
                end = offset + max(earlier.end("day"), earlier.end("day_word"))
                mentions.add(_make_date(date.year, date.month, day), (offset + earlier.start(), end))


def _find_partial_dates(text: str, mentions: _Mentions, base_year: int) -> None:
    for match in MONTH_AND_YEAR_RE.finditer(text):
        mentions.add(_make_date(_get_year(match), _get_month(match), 1), match.span(), ("day",))

    # From the last one, as "March 31, June 30 and September 30, 2020" states the year at the end
    dated = {mention.coords[0]: mention.date for mention in mentions.found}
    recurring = set()
    for match in reversed(list(YEARLESS_DATE_RE.finditer(text))):
        start, end = match.span()
        if not mentions.is_free(start, end):
            continue
        joint = YEAR_FOLLOWS_RE.match(text, end)
        if (
            RECURS_AFTER_RE.match(text, end)
            or RECURS_BEFORE_RE.search(text[max(0, start - 10) : start])
            or (joint and joint.end() in recurring)
        ):
            recurring.add(start)
            continue
        month, day = _get_month(match), _get_day(match)
        following = dated.get(joint.end()) if joint else None
        if following:
            year = following.year - ((month, day) > (following.month, following.day))
            date = _make_date(year, month, day)
            mentions.add(date, (start, end))
            if date:
                dated[start] = date
        else:
            mentions.add(_make_date(base_year, month, day), (start, end), ("year",))

    for match in MONTH_RE.finditer(text):
        if not RECURS_AFTER_RE.match(text, match.end()):
            mentions.add(_make_date(base_year, _get_month(match), 1), match.span("mention"), ("day", "year"))


def find_date_mentions(
    text: str, day_first: bool = False, base_date: datetime.date | None = None, strict: bool = False
) -> list[DateMention]:
    """
    :param day_first: read 09/12/2022 as the 9th of December
    :param base_date: its year is used where the text states none; by default the current year
    :param strict: leave out partial dates
    :return: mentions in the order of the text
    """
    mentions = _Mentions(text)
    for match in BLANK_DATE_RE.finditer(text):
        mentions.take(*match.span())
    _find_complete_dates(text, mentions, day_first)
    if not strict:
        _find_partial_dates(text, mentions, (base_date or datetime.date.today()).year)
    return sorted(
        (m if m.implied_parts else _add_time(text, m) for m in mentions.found), key=lambda mention: mention.coords
    )
