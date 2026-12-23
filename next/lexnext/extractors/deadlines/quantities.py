"""Finding amounts of time ("thirty (30) Business Days", "60th day", "six to nine months")."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Final, Literal

_ONES: Final = [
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
_ORDINAL_ONES: Final = [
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
]
_ORDINAL_TENS: Final = [
    "twentieth",
    "thirtieth",
    "fortieth",
    "fiftieth",
    "sixtieth",
    "seventieth",
    "eightieth",
    "ninetieth",
]

_WORDS: Final[dict[str, int]] = {
    **{word: number for number, word in enumerate(_ONES, 1)},
    **{word: 10 * number for number, word in enumerate(_TENS, 2)},
    "fourty": 40,
    "ninty": 90,
    "a": 1,
    "an": 1,
    "dozen": 12,
}
_ORDINALS: Final[dict[str, int]] = {
    **{word: number for number, word in enumerate(_ORDINAL_ONES, 1)},
    **{word: 10 * number for number, word in enumerate(_ORDINAL_TENS, 2)},
    "hundredth": 100,
}


def _alternatives(words: list[str]) -> str:
    return "|".join(sorted(words, key=len, reverse=True))


_ONE: Final = _alternatives([*_ONES])
_TEN: Final = _alternatives([*_TENS, "fourty", "ninty"])
_BELOW_100: Final = rf"(?:(?:{_TEN})(?:[\s-]{{1,3}}(?:{_alternatives(_ONES[:9])}))?|{_ONE})"
_CARDINAL: Final = (
    rf"(?:(?:{_alternatives(_ONES[:9])}|a)\s+hundred(?:\s+(?:and\s+)?{_BELOW_100})?|{_BELOW_100})"
)
_ORDINAL: Final = (
    rf"(?:(?:(?:one|a)\s+hundred\s+(?:and\s+)?)?"
    rf"(?:(?:{_TEN})[\s-]{{1,3}}(?:{_alternatives(_ORDINAL_ONES[:9])})"
    rf"|{_alternatives([*_ORDINAL_ONES, *_ORDINAL_TENS])})|(?:one|a)\s+hundredth)"
)
_DIGITS: Final = r"\d{1,3}(?:,\d{3})+(?!\d)|\d{1,5}(?:\.\d{1,2})?"
_BLANK: Final = r"\[[\s*_●•·.X-]{0,12}\]|\*{2,6}|_{2,40}|●"
# Scanned filings split suffixes: "60t h", "10t h".
_SUFFIX: Final = r"\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)\b"

_HALF: Final = r"(?:\d{1,3}\s?(?:1/2|\u00bd)|\u00bd)"
_AND_A_HALF: Final = r"(?:[\s-]+and[\s-]+(?:one|a)[\s-]half\b)?"
COUNT: Final = (
    rf"(?:{_HALF}|(?:{_CARDINAL})(?:\s+thousand)?\b{_AND_A_HALF}"
    rf"|(?:{_DIGITS})(?![\d/%]){_AND_A_HALF}|{_BLANK})"
)
RESTATED: Final = rf"(?:[\s-]{{0,3}}\(\s*(?:{COUNT}|_+\s*\d+\s*_+)\s*\))?"
NTH: Final = (
    rf"(?:(?:{_ORDINAL})\b|\d{{1,3}}{_SUFFIX})"
    rf"(?:\s{{0,3}}\(\s*(?:\d{{1,3}}(?:{_SUFFIX})?|(?:{_ORDINAL}))\s*\))?"
)
_QUALIFIER: Final = (
    r"(?:(?:(?:full|whole|additional|more|further|complete|(?P<clear>clear)|"
    r"(?P<calendar>calendar|consecutive|continuous|successive|running)|"
    r"(?P<business>(?:[A-Z][\w.]{1,15}\s+)?(?P<word>business|working|banking|trading)))"
    r"[\s-]{1,3}){1,3})?"
)
_UNIT: Final = r"(?P<unit>minute|hour|day|week|fortnight|month|quarter|year)s?\b"

QUANTITY: Final = re.compile(
    rf"(?<![\w$£€.,/%-])(?:"
    rf"(?:(?P<low>{COUNT}{RESTATED})\s{{0,3}}(?:to|or|-|\u2013|and|through)\s{{0,3}})?"
    rf"(?P<count>{COUNT}{RESTATED}|half\s+an?|an?)"
    rf"|(?P<nth>{NTH}))"
    rf"(?:\s+or\s+(?P<open>more|longer|less|fewer))?(?:[\s-]{{0,4}}){_QUALIFIER}{_UNIT}",
    re.IGNORECASE,
)
_COMPOUND: Final = re.compile(
    rf"(?:(?:{_TEN})[\s-]{{1,3}}(?:{_alternatives(_ONES[:9])})|\w+\s+hundred\s+(?:and\s+)?{_BELOW_100})\b",
    re.IGNORECASE,
)
_INNER: Final = re.compile(r"\(([^()]*)\)")
_HALF_WORDS: Final = re.compile(
    r"\b(?:and[\s-]+)?(?:one|an?)[\s-]half\b|\bhalf(?:\s+an?)?\b", re.IGNORECASE
)
_HALF_DIGITS: Final = re.compile(r"(\d{1,3})?\s?(?:1/2|\u00bd)")
_NUMBER: Final = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_WORD: Final = re.compile(r"[a-z]+")


@dataclass(frozen=True, slots=True)
class Quantity:
    """An amount of time as written. ``count`` is ``None`` when it is blank or redacted."""

    start: int
    end: int
    count: Decimal | None
    low: Decimal | None
    unit: str
    business: bool
    calendar: bool
    ordinal: bool
    conflict: Decimal | None = None
    """What the words say when they disagree with the digits: "thirty (60) days"."""
    term: str | None = None
    """The word before "day": business, working, banking or trading."""
    clear: bool = False
    """Whether these are "clear days", which leave out both end days."""
    open: Literal["min", "max"] | None = None
    """``min`` for "30 or more days", ``max`` for "30 or fewer days"."""
    mixed: bool = False
    """Whether months and days are added together, which one count cannot say."""


def _digits(text: str) -> Decimal | None:
    if half := _HALF_DIGITS.search(text):
        return Decimal(half[1] or 0) + Decimal("0.5")
    match = _NUMBER.search(text)
    return Decimal(match[0].replace(",", "")) if match else None


def _in_words(text: str) -> Decimal | None:
    half = _HALF_WORDS.search(text)
    if half:
        text = text[: half.start()] + text[half.end() :]
    total = 0
    found = half is not None
    for word in _WORD.findall(text.lower()):
        if word == "hundred":
            total = (total or 1) * 100
            found = True
        elif word == "thousand":
            total = (total or 1) * 1000
            found = True
        elif (value := _WORDS.get(word, _ORDINALS.get(word))) is not None:
            total += value
            found = True
    return Decimal(total) + (Decimal("0.5") if half else 0) if found else None


YEAR_WORDS: Final = (
    rf"(?:(?:one|two)\s+thousand(?:\s*,?\s+(?:and\s+)?(?:{_alternatives(_ONES[:9])})\s+hundred\b)?"
    rf"(?:\s*,?\s+(?:and\s+)?{_BELOW_100}\b)?"
    rf"|(?:seventeen|eighteen|nineteen)\s+hundred\b(?:\s+(?:and\s+)?{_BELOW_100}\b)?"
    rf"|(?:eighteen|nineteen|twenty)\s+(?:{_TEN})(?:[\s-]{{1,3}}(?:{_alternatives(_ONES[:9])}))?\b)"
)


def read_year(text: str) -> int | None:
    """Return the year in "1960", "one thousand nine hundred and sixty" or "nineteen sixty"."""
    if text.strip().isdigit():
        return int(text)
    words = _WORD.findall(text.lower())
    if "thousand" not in words and "hundred" not in words:
        words = [words[0], "hundred", *words[1:]]
    total = part = 0
    for word in words:
        if word == "thousand":
            total, part = part * 1000, 0
        elif word == "hundred":
            total, part = total + part * 100, 0
        else:
            part += _WORDS.get(word, 0)
    year = total + part
    return year if 1700 <= year < 2200 else None


def read_count(text: str) -> tuple[Decimal | None, Decimal | None]:
    """Return the number, and what the words say if they disagree with the digits."""
    digits = _digits(text)
    outside = _INNER.sub(" ", text)
    words = _in_words(outside)
    if words is None and (inner := _INNER.search(text)):
        words = _in_words(inner[1])
    if digits is None:
        return words, None
    return digits, (words if words is not None and words != digits else None)


def find_quantities(text: str) -> list[Quantity]:
    """Return every amount of time, in order."""
    found = []
    for match in QUANTITY.finditer(text):
        written = match["count"] or match["nth"]
        bare = written.lower() in ("a", "an")
        start = match.start()
        if match["low"] and _COMPOUND.match(text, start):
            # "twenty-four" is one number, not a range from twenty to four.
            written = text[start : match.end("count")]
            low = None
        else:
            low = read_count(match["low"])[0] if match["low"] else None
        count, conflict = read_count(written)
        if (
            match["low"]
            and written == match["count"]
            and (low is None or count is None or low >= count)
        ):
            # "10 and 5 days" is not a range: keep the amount next to the unit.
            start, low = match.start("count"), None
        if _YEAR_BEFORE.fullmatch(written) and match["unit"][-1] not in "sS":
            continue  # "the Building Regulations 2010 Business Day means"
        if written == "1" and "\n\n" in match[0]:
            continue  # a page number above "business day"
        unit = match["unit"].lower()
        if unit == "fortnight":
            unit, count = "week", None if count is None else count * 2
            low = None if low is None else low * 2
        if bare and (unit == "day" or match["business"]):
            continue  # "a day" and "a Business Day" are rates or plain nouns
        if match["unit"][0].isupper() and (bare or (count is None and match[0][-1] not in "sS")):
            continue  # "a Contract Year" is a defined term, "[●] Week" a table heading
        if match["nth"] and unit not in ("day",):
            continue  # "first year", "second quarter": positions in a sequence
        more = (match["open"] or "").lower()
        if more and written.lower() == "one":
            continue  # "one or more days"
        found.append(
            Quantity(
                start=start,
                end=match.end(),
                count=count,
                low=low,
                unit=unit,
                business=match["business"] is not None,
                calendar=match["calendar"] is not None and unit == "day",
                ordinal=match["nth"] is not None,
                conflict=conflict,
                term=match["word"].lower() if match["word"] else None,
                clear=match["clear"] is not None,
                open=None if not more else "min" if more in ("more", "longer") else "max",
            )
        )
    return _joined(text, found)


_YEAR_BEFORE: Final = re.compile(r"(?:19|20)\d\d")
_PLUS: Final = re.compile(r"\s*,?\s*(?:and|plus)\s+|\s*,\s*", re.IGNORECASE)
_IN_MONTHS: Final = {"year": 12, "quarter": 3, "month": 1}
_IN_DAYS: Final = {"week": 7, "day": 1}
_SIZE: Final = ["minute", "hour", "day", "week", "month", "quarter", "year"]


def _joined(text: str, found: list[Quantity]) -> list[Quantity]:
    """Make one period of "1 year and 6 months"."""
    result: list[Quantity] = []
    for item in found:
        last = result[-1] if result else None
        if (
            last is None
            or last.ordinal
            or item.ordinal
            or last.business
            or item.business
            or last.low is not None
            or item.low is not None
            or _SIZE.index(item.unit) >= _SIZE.index(last.unit)
            or not _PLUS.fullmatch(text, last.end, item.start)
        ):
            result.append(item)
            continue
        whole = replace(item, start=last.start, count=None, mixed=True)
        for sizes in (_IN_MONTHS, _IN_DAYS):
            if last.unit in sizes and item.unit in sizes and not last.mixed:
                small = sizes[item.unit]
                if last.count is not None and item.count is not None:
                    count = last.count * (sizes[last.unit] // small) + item.count
                    whole = replace(item, start=last.start, count=count)
        result[-1] = whole
    return result
