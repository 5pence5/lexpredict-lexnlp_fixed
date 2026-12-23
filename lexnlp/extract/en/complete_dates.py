"""
Complete English dates: a day, a month and a year, "the 22nd day of August, 2005" or "10/02/2019".

DateFinder collects every number, month name and filler word in a row into one fragment, so it misreads
or drops such dates when they stand next to other dates or numbers. They are located here beforehand,
and DateFinder then only sees the rest of the text.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import datetime
from collections.abc import Generator

import regex as re
from num2words import num2words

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

_MONTH = rf"(?P<month>{'|'.join(MONTH_NUMBERS)})(?![^\W\d_])\.?"
_ORDINAL_WORDS = "|".join(sorted(ORDINAL_DAYS, key=len, reverse=True)).replace("-", r"[\s\-]+")
# "20t h": converters of PDF files split raised ordinal endings
_ORDINAL_ENDING = r"\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)(?![^\W\d_])"
_DAY = rf"(?:(?P<day>\d{{1,2}})(?!\d)(?:{_ORDINAL_ENDING})?|(?P<day_word>{_ORDINAL_WORDS})(?![^\W\d_]))"
_YEAR = r"(?P<year>(?:1[6-9]|2[01])\d{2}|(?<=['’])\d{2})(?!\d|[.,]\d|\s?%)"
_COMMA = r"\s*,?\s*(?:of\s+)?['’]?"

COMPLETE_DATE_RE = re.compile(
    rf"""
    (?<![\w./\-])(?:
        {_DAY}(?:\s+day)?(?:\s+of(?:\s+the\s+month\s+of)?)?[\s,\-]*{_MONTH}(?:-|{_COMMA}){_YEAR}
        |
        {_MONTH}(?:-|\s*,?\s*(?:the\s+)?){_DAY}(?:-|{_COMMA}){_YEAR}
        |
        (?P<first>\d{{1,2}})(?P<separator>[/\-])(?P<second>\d{{1,2}})(?P=separator)(?P<year>(?:19|20)\d{{2}})(?![\d/\-]|\.\d)
        |
        (?P<year>(?:19|20)\d{{2}})(?P<separator>[/\-])(?P<first>\d{{2}})(?P=separator)(?P<second>\d{{2}})(?![\w/\-]|\.\d)
        |
        (?P<first>\d{{2}})\.(?P<second>\d{{2}})\.(?P<year>(?:19|20)\d{{2}})(?![\d/\-]|\.\d)
    )""",
    re.IGNORECASE | re.VERBOSE,
)

_CLOCK_TIME = r"(?:\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?m\b\.?)?|\d{1,2}\s*[ap]\.?m\b\.?|noon|midnight)"
# A date with a time is left to DateFinder, which reads both
TIME_BEFORE_RE = re.compile(
    rf"{_CLOCK_TIME}(?:\s*\(?[A-Z]{{2,4}}\)?|\s+(?:eastern|central|mountain|pacific)(?:\s+(?:standard|daylight))?\s+time)?"
    r"[\s,]*(?:on\s+)?$",
    re.IGNORECASE,
)
TIME_AFTER_RE = re.compile(rf"[\s,]*(?:at\s+|T)?{_CLOCK_TIME}", re.IGNORECASE)

# Mentions of a month without a date: the day is still to be filled in, or it recurs every year
NOT_A_DATE_RE = re.compile(
    rf"""
    (?<!\w)(?:
        (?:[_\u2022\u25cf]+|\[[\s_\u2022\u25cf]*\])\s*(?:st|nd|rd|th)?\s*(?:day\s+)?(?:of\s+)?{_MONTH}{_COMMA}\d{{4}}
        |
        {_MONTH}\s*(?:[_\u2022\u25cf]+|\[[\s_\u2022\u25cf]*\])\s*(?:st|nd|rd|th)?\s*,?\s*\d{{4}}
        |
        (?:{_MONTH}\s*{_DAY}|{_DAY}(?:\s+day)?(?:\s+of)?\s+{_MONTH})
            (?:\s*(?:,|and|or)\s*(?:{_MONTH}\s*{_DAY}|{_DAY}(?:\s+day)?(?:\s+of)?\s+{_MONTH}))*
            \s*,?\s*(?:of|in)\s+(?:each|every|any|such|that|the\s+(?:following|next|preceding|same))
            (?:\s+[^\W\d_]+)?\s+years?
    )""",
    re.IGNORECASE | re.VERBOSE,
)
# DateFinder joins what stands on both sides of these: "April 2020.\n\n22777 Foo Road", "December 31. 1.10 Term"
SEPARATOR_RE = re.compile(r"\n(?=[^\S\n]*\n)|\.(?=\s+\d{1,3}\.\d)")

# Neither a part of a date nor a letter; keeps the positions in the text
MASK = "\x00"


def _get_date(match: re.Match, day_first: bool) -> datetime.date | None:
    year = int(match.group("year"))
    if year < 100:
        year += 1900 if year >= 50 else 2000
    if match.group("first"):
        month, day = int(match.group("first")), int(match.group("second"))
        year_first = match.start("year") < match.start("first")
        if month > 12 or (day_first and day <= 12 and not year_first):
            month, day = day, month
    else:
        month = MONTH_NUMBERS[match.group("month").lower()]
        day_word = match.group("day_word")
        day = ORDINAL_DAYS["-".join(re.split(r"[\s\-]+", day_word.lower()))] if day_word else int(match.group("day"))
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def get_complete_dates(text: str, day_first: bool = False) -> Generator[tuple[datetime.date, tuple[int, int]]]:
    """
    :param day_first: read 09/12/2022 as the 9th of December
    :return: dates with their positions
    """
    for match in COMPLETE_DATE_RE.finditer(text):
        start, end = match.span()
        if TIME_BEFORE_RE.search(text[max(0, start - 50) : start]) or TIME_AFTER_RE.match(text, end):
            continue
        date = _get_date(match, day_first)
        if date:
            yield date, (start, end)


def mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """
    Blank out the spans, and whatever looks like a date to DateFinder without being one.
    """
    spans = [
        *spans,
        *(m.span() for m in NOT_A_DATE_RE.finditer(text)),
        *(m.span() for m in SEPARATOR_RE.finditer(text)),
    ]
    chars = list(text)
    for start, end in spans:
        chars[start:end] = MASK * (end - start)
    return "".join(chars)
