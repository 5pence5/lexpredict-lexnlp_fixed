# SPDX-License-Identifier: MIT
"""Read a length of time or a date, and compare lengths written in different units.

This is a small reader for questions ("within a month") and a stand-in for
contracts when no deadline extractor is installed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Final, cast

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
_WORDS: Final = rf"(?:{_NUMBER}|hundred|thousand)\b"
_HALF: Final = r"(?:[\s-]++and[\s-]++a[\s-]++half\b)"
_LENGTH: Final = re.compile(
    rf"""(?<![\w.,/])(?:
          (?P<half>half\s++an?)\b
        | (?P<word>(?:a\s++couple\s++of|couple\s++of|(?:an?[\s-]++)?{_WORDS}
              (?:[\s-]++(?:and[\s-]++)?{_WORDS}){{0,8}}+|an?)\b)
          \s*+(?:\(\s*+(?P<paren>\d+(?:,\d{{3}})*)\s*+\))?
        | (?P<digits>\d{{1,3}}(?:,\d{{3}})+|\d+(?:\.\d+)?)
        )
        (?P<more>and\s++a\s++half\b|{_HALF})?
        [\s-]*+(?:(?:calendar|consecutive|full|clear|whole)\s++)?
        (?P<business>(?:business|working|banking)\s++)?
        (?P<unit>hour|day|week|fortnight|month|year)s?\b (?P<after>{_HALF})?""",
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
_MONTH: Final = "|".join(_MONTHS)
_DATE: Final = re.compile(
    rf"\b(?:(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?({_MONTH})\s*,?\s*(\d{{4}})"
    rf"|({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(\d{{4}})|(\d{{4}})-(\d{{2}})-(\d{{2}}))\b",
    re.I,
)
_RELATIONS: Final = (
    (r"\b(?:notice|notification)\b", "at_least_before"),
    (
        r"\b(?:at\s+least|not\s+less\s+than|no\s+(?:fewer|less)\s+than).*\b(?:before|prior)\b",
        "at_least_before",
    ),
    (r"\bmore\s+than\b", "after"),
    (r"^\s*(?:for|during|throughout)\b", "during"),
    (r"\b(?:within|in|inside|not?\s+(?:later|more)\s+than)\b", "within"),
    (r"\bon\s+or\s+before\b|\bby\b", "by"),
    (r"^\s*(?:before|prior\s+to)\b", "before"),
    (r"^\s*(?:on)\b", "on"),
    (r"\b(?:after|from|following)\b", "within"),
)  # fmt: skip

_DAYS: Final[dict[str, tuple[float, float]]] = {
    "hour": (1 / 24, 1 / 24),
    "day": (1, 1),
    "week": (7, 7),
    "month": (28, 31),
    "year": (365, 366),
}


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

    def fits(self, limit: Length) -> str:
        """Whether this is no longer than a limit: "yes", "no" or "depends" on the calendar."""
        if self.unit == limit.unit:
            return "yes" if self.value <= limit.value else "no"
        if {self.unit, limit.unit} == {"month", "year"}:
            mine, most = (x.value * (12 if x.unit == "year" else 1) for x in (self, limit))
            return "yes" if mine <= most else "no"
        low, high = self.days()
        limit_low, limit_high = limit.days()
        if high <= limit_low:
            return "yes"
        return "no" if low > limit_high else "depends"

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
    return total + part or 1


def read_length(text: str) -> tuple[Length, Range] | None:
    """Return the first length of time in a text, and where it is."""
    match = _LENGTH.search(text)
    if not match:
        return None
    digits = match["digits"] or match["paren"]
    if match["half"]:
        value = 0.5
    else:
        value = float(digits.replace(",", "")) if digits else _count(match["word"])
    if match["more"] or match["after"]:
        value += 0.5
    unit = match["unit"].lower()
    if unit == "fortnight":
        value, unit = value * 2, "week"
    if match["business"]:
        if unit != "day":
            return None  # "two working weeks" has no agreed length
        unit = "business_day"
    return Length(value, cast("Unit", unit)), match.span()


def read_date(text: str) -> tuple[date, Range] | None:
    """Return the first full calendar date in a text, and where it is."""
    for match in _DATE.finditer(text):
        day, month, year, us_month, us_day, us_year, y, m, d = match.groups()
        try:
            if y:
                found = date(int(y), int(m), int(d))
            else:
                name = (month or us_month).lower()
                found = date(int(year or us_year), _MONTHS.index(name) + 1, int(day or us_day))
        except ValueError:
            continue
        return found, match.span()
    return None


def read_relation(text: str) -> Relation:
    """How a phrase uses its length or date: "within", "by", "during" and so on."""
    for pattern, relation in _RELATIONS:
        if re.search(pattern, text, re.I):
            return cast("Relation", relation)
    return "within"
