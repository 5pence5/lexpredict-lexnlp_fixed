"""Finding amounts of time ("thirty (30) Business Days", "60th day", "six to nine months")."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Final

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

_COUNT: Final = rf"(?:(?:{_CARDINAL})\b|(?:{_DIGITS})(?![\d/%])|{_BLANK})"
_RESTATED: Final = rf"(?:[\s-]{{0,3}}\(\s*(?:{_COUNT}|_+\s*\d+\s*_+)\s*\))?"
NTH: Final = (
    rf"(?:(?:{_ORDINAL})\b|\d{{1,3}}{_SUFFIX})"
    rf"(?:\s{{0,3}}\(\s*(?:\d{{1,3}}(?:{_SUFFIX})?|(?:{_ORDINAL}))\s*\))?"
)
_QUALIFIER: Final = (
    r"(?:(?:(?:full|whole|additional|more|further|complete|clear|"
    r"(?P<calendar>calendar|consecutive|continuous|successive|running)|"
    r"(?P<business>(?:[A-Z][\w.]{1,15}\s+)?(?:business|working|banking|trading)))"
    r"[\s-]{1,3}){1,3})?"
)
_UNIT: Final = r"(?P<unit>hour|day|week|month|quarter|year)s?\b"

QUANTITY: Final = re.compile(
    rf"(?<![\w$£€.,/%-])(?:"
    rf"(?:(?P<low>{_COUNT}{_RESTATED})\s{{0,3}}(?:to|or|-|\u2013|and|through)\s{{0,3}})?"
    rf"(?P<count>{_COUNT}{_RESTATED}|half\s+an?|an?)"
    rf"|(?P<nth>{NTH}))"
    rf"(?:[\s-]{{0,4}}){_QUALIFIER}{_UNIT}",
    re.IGNORECASE,
)
_COMPOUND: Final = re.compile(
    rf"(?:(?:{_TEN})[\s-]{{1,3}}(?:{_alternatives(_ONES[:9])})|\w+\s+hundred\s+(?:and\s+)?{_BELOW_100})\b",
    re.IGNORECASE,
)
_INNER: Final = re.compile(r"\(([^()]*)\)")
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


def _digits(text: str) -> Decimal | None:
    match = _NUMBER.search(text)
    return Decimal(match[0].replace(",", "")) if match else None


def _in_words(text: str) -> Decimal | None:
    total = 0
    found = False
    for word in _WORD.findall(text.lower()):
        if word == "hundred":
            total = (total or 1) * 100
            found = True
        elif word == "half":
            return Decimal("0.5")
        elif (value := _WORDS.get(word, _ORDINALS.get(word))) is not None:
            total += value
            found = True
    return Decimal(total) if found else None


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
        unit = match["unit"].lower()
        if bare and (unit == "day" or match["business"]):
            continue  # "a day" and "a Business Day" are rates or plain nouns
        if match["unit"][0].isupper() and (bare or (count is None and match[0][-1] not in "sS")):
            continue  # "a Contract Year" is a defined term, "[●] Week" a table heading
        if match["nth"] and unit not in ("day",):
            continue  # "first year", "second quarter": positions in a sequence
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
            )
        )
    return found
