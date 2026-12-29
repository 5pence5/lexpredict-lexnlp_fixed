"""Finding amounts of time ("thirty (30) Business Days", "60th day", "six to nine months")."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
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
    "next": 1,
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
# "[insert number] years" and "[XX days, agreed with the authority]" are blanks in a template.
_BLANK: Final = (
    r"\[\s*(?:tb[acd]|to\s+be\s+(?:agreed|confirmed|determined))\s*\]|(?-i:\bTB[ACD]\b)|"
    r"\[\s*(?:insert|enter|fill|specify|state|number|no\.|xx+)[^\[\]\n]{0,40}\]|(?-i:(?<!\w)X{2,3})(?!\w)|"
    r"\[[\s*_●•·.X-]{0,12}\]|\*{2,6}|_{2,40}|●|[….]{4,60}|…{1,60}"
)
# Scanned filings split suffixes: "60t h", "10t h".
_SUFFIX: Final = r"\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)\b"

_HALF: Final = r"(?:\d{1,3}\s?(?:1/2|\u00bd)|\u00bd)"
_AND_A_HALF: Final = r"(?:[\s-]+and[\s-]+(?:one|a)[\s-]half\b)?"
# "[five (5)] Business Days", "[30][60] OR [90] days", and a footnote mark: "[5]6 years".
_BRACKETED: Final = (
    rf"\[\s*{_CARDINAL}\s*\(\s*\d{{1,3}}\s*\)\s*\]\s\d{{1,3}}(?=\s+(?:\w+\s+)?(?:day|week|month|year))|"
    rf"\[\s*(?:{_CARDINAL}|\d{{1,3}})(?:\s*\(\s*\d{{1,3}}\s*\))?\s*\]"
    r"(?:\d{1,3}(?=\s)|[\u00b9\u00b2\u00b3\u2070-\u2079]+)?"
)
COUNT: Final = (
    rf"(?:{_BRACKETED}|{_HALF}|(?:{_CARDINAL})(?:\s+thousand)?\b{_AND_A_HALF}"
    rf"|(?:{_DIGITS})(?![\d/%]){_AND_A_HALF}|{_BLANK})"
)
RESTATED: Final = rf"(?:(?:\s-{{3,40}}\s|[\s-]{{0,3}})\(\s*(?:{COUNT}|_+\s*\d+\s*_+)\s*\))?"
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
# "a second notice" and "a second Business Day" use an ordinal, not a clock.
_SECOND: Final = (
    r"second(?=s\b|\s*+(?:$|[.,:;!?)\]]|(?:of|after|before|from|following|prior|per)\b|"
    r"(?:and|to|through|[-\u2013])\s+(?:[\w.()-]+\s+){1,5}(?:second|minute|hour)s?\b))"
)
_UNIT: Final = rf"(?P<unit>{_SECOND}|minute|hour|day|week|fortnight|month|quarter|year)s?\b"

# "on the next business day": the first one after. "The next 5 days" is no position.
_NEXT: Final = (
    r"(?:(?<=\bon\sthe\s)|(?<=\bby\sthe\s)|(?<=\bthan\sthe\s))next"
    r"(?=\s+(?:business|working|banking|trading)\s+day\b)"
)

QUANTITY: Final = re.compile(
    r"(?=[\dtsfenohax(*.\[_●…½])"  # the first characters possible, which is quick to check
    rf"(?:(?<![\w$£€.,/%-])|(?<=\b[Ww]ithin))(?:"
    rf"(?:(?P<low>{COUNT}{RESTATED})\s{{0,3}}(?P<join>to|or|-|\u2013|and|through)\s{{0,3}})?"
    rf"(?P<count>{COUNT}{RESTATED}|\(\s*\d{{1,3}}\s*\)|half\s+an?|an?)"
    rf"|(?P<nth>{NTH}|{_NEXT}))"
    rf"(?:\s+or\s+(?P<open>more|longer|less|fewer))?(?:[\s-]{{0,4}}|\s{{5,30}}){_QUALIFIER}{_UNIT}",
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
    choices: tuple[Decimal, ...] = ()
    """The numbers to choose from in a template: "[30] [60] OR [90] days"."""
    unresolved_from: int | None = None
    """Start of a pair whose two bounds cannot safely be put on the same scale."""
    lower_open: bool = False
    upper_open: bool = False
    """Whether the lower or upper bound excludes the stated length."""
    qualifier: int | None = None
    """Where the words introducing a pair of bounds or excluding an endpoint begin."""

    @property
    def limit_start(self) -> int:
        """Include the limiting words in the deadline, leaving the duration unchanged."""
        if self.unresolved_from is not None:
            return self.unresolved_from
        return self.qualifier if self.qualifier is not None else self.start


def _digits(text: str) -> Decimal | None:
    if half := _HALF_DIGITS.search(text):
        return Decimal(f"{half[1] or 0}.5")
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
    if not found:
        return None
    return Decimal(f"{total}.5") if half else Decimal(total)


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


_CLOCK_BEFORE: Final = re.compile(r"\d:$|(?:\bat|\buntil|\btill)\s+$", re.IGNORECASE)
# "12 degrees 40 minutes 5 seconds south"
_ANGLE_BEFORE: Final = re.compile(
    r"(?:\bdeg(?:rees?|\.)?|[°º])\s{0,3}(?:and\s+)?(?:\d[\d.]{0,8}\s*(?:minutes?|['\u2019\u2032])\s*(?:and\s+)?)?$",
    re.IGNORECASE,
)
_COMPASS: Final = re.compile(r"\s+(?:north|south|east|west)\b", re.IGNORECASE)
# "6.4 Hours of Work", the heading of a clause
_NUMBERED_HEADING: Final = re.compile(
    r"\d{1,2}(?:\.\d{1,2})?[^\S\n]+(?-i:[A-Z])[a-z]+[^\S\n]+(?:of|and|for|&)[^\S\n]+(?-i:[A-Z])[^\n.;:]{0,60}(?=\n|$)"
)
# "12", the number of a page, and on the next line "Day of rest"
_PAGE_ABOVE: Final = re.compile(r"\d{1,4}[^\S\n]*\n\s*(?-i:[A-Z])[a-z]+[^\S\n]+\w")


def _is_no_length(text: str, match: re.Match[str]) -> bool:
    """Return whether the number is a clock time, a place on the map, a clause or a page."""
    start = match.start()
    unit = match["unit"].lower()
    first = text[start]
    if not first.isdigit():
        return False
    before = text[max(0, start - 30) : start]
    if unit == "hour" and (clock := _CLOCK_BEFORE.search(before)):
        if clock[0][0].isdigit() or re.match(r"\d{4}\s", text[start : start + 5]):
            return True  # "07:00 to 19:00 hours", "until 1800 hours"
    elif unit == "hour" and re.match(r"0\d{3}\s", text[start : start + 5]):
        return True
    if unit in ("minute", "second") and (
        _ANGLE_BEFORE.search(before) or _COMPASS.match(text, match.end())
    ):
        return True
    return (start == 0 or before.rstrip(" \t").endswith("\n")) and (
        _NUMBERED_HEADING.match(text, start) is not None
        or _PAGE_ABOVE.match(text, start) is not None
    )


def find_quantities(text: str) -> list[Quantity]:
    """Return every amount of time, in order."""
    found = []
    for match in QUANTITY.finditer(text):
        if _is_no_length(text, match):
            continue
        written = match["count"] or match["nth"]
        bare = written.lower() in ("a", "an")
        start = match.start()
        disputed = None
        if match["low"] and _COMPOUND.match(text, start):
            # "twenty-four" is one number, not a range from twenty to four.
            written = text[start : match.end("count")]
            low = None
        else:
            low, disputed = read_count(match["low"]) if match["low"] else (None, None)
        count, conflict = read_count(written)
        between = _BETWEEN.search(text, max(0, start - 30), start) if low is not None else None
        if between and low is not None and count is not None and low > count:
            low, count = count, low
        if _ONE_DIGIT.fullmatch(written) and not _LIMITS.search(text, max(0, start - 12), start):
            continue  # "(1) days on which": the number of an item in a list
        if (
            match["low"]
            and written == match["count"]
            and (
                low is None
                or count is None
                or (low >= count and not between and match["join"].lower() != "or")
            )
        ):
            # "10 and 5 days" is not a range: keep the amount next to the unit.
            start, low = match.start("count"), None
        if _YEAR_BEFORE.fullmatch(written) and match["unit"][-1] not in "sS":
            continue  # "the Building Regulations 2010 Business Day means"
        if _NO_AMOUNT.match(text, match.start()):
            continue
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
        # "within the first month of your employment" is a period of one month
        first = (
            written.lower() == "first"
            and unit != "day"
            and _WITHIN_THE.search(text, max(0, start - 30), start) is not None
        )
        if match["nth"] and unit != "day" and not first:
            continue  # "first year", "second quarter": positions in a sequence
        more = (match["open"] or "").lower()
        if more and written.lower() == "one":
            continue  # "one or more days"
        choices: tuple[Decimal, ...] = ()
        if text[start] == "[" and (
            options := _OPTIONS.search(text, max(0, start - 60), match.end(match.lastgroup or 0))
        ):
            numbers = _OPTION.findall(options[0])
            if len(numbers) > 1 and options.end() > start:
                start, low, count = options.start(), None, None
                choices = tuple(Decimal(number) for number in numbers)
        found.append(
            Quantity(
                start=start,
                end=match.end(),
                count=count,
                low=low,
                unit=unit,
                business=match["business"] is not None,
                calendar=match["calendar"] is not None and unit == "day",
                ordinal=match["nth"] is not None and not first,
                conflict=conflict,
                unresolved_from=(
                    start
                    if low is not None and (disputed is not None or conflict is not None)
                    else None
                ),
                term=match["word"].lower() if match["word"] else None,
                clear=match["clear"] is not None,
                choices=choices,
                open=None if not more else "min" if more in ("more", "longer") else "max",
            )
        )
    return _joined(text, found)


_WITHIN_THE: Final = re.compile(r"\bwithin\s+(?:the|your|his|her|its|their)\s+$", re.IGNORECASE)
_OPTION: Final = re.compile(r"\[\s*(\d{1,3})\s*\]")
_OPTIONS: Final = re.compile(
    r"\[\s*\d{1,3}\s*\](?:\s{0,3}(?:or|/|,)?\s{0,3}\[\s*\d{1,3}\s*\]){1,6}", re.IGNORECASE
)
_ONE_DIGIT: Final = re.compile(r"\(\s*\d\s*\)")
_LIMITS: Final = re.compile(r"\b(?:within|than|least|of|for|to|every|in|by)\s+$", re.IGNORECASE)
# "one-quarter of the total" and "on a month to month basis"
_NO_AMOUNT: Final = re.compile(r"one-quarter\b|an?\s+(\w+)[\s-]+to[\s-]+\1\b", re.IGNORECASE)
_YEAR_BEFORE: Final = re.compile(r"(?:19|20)\d\d")
_PLUS: Final = re.compile(r"\s*,?\s*(?:and|plus)\s+|\s*,\s*", re.IGNORECASE)
_IN_MONTHS: Final = {"year": 12, "quarter": 3, "month": 1}
_IN_DAYS: Final = {"week": 7, "day": 1}
_IN_SECONDS: Final = {"hour": 3600, "minute": 60, "second": 1}
_SIZE: Final = ["second", "minute", "hour", "day", "week", "month", "quarter", "year"]
_BETWEEN: Final = re.compile(r"\bbetween\s+$", re.IGNORECASE)
_AND: Final = re.compile(r"(?:\s*,)?\s+and\s+", re.IGNORECASE)
_TO: Final = re.compile(r"\s+(?:to|through)\s+|\s*[-\u2013]\s*", re.IGNORECASE)
_RELATIVE: Final = re.compile(
    r"\s+(?:before|prior\s+to|after|following|from|in\s+advance\s+of)\b", re.IGNORECASE
)


def bounded(first: Quantity, last: Quantity, *, low_first: bool | None = None) -> Quantity | None:
    """Read two stated units on one scale. A month cannot be turned into days."""
    if (
        first.count is None
        or last.count is None
        or first.low is not None
        or last.low is not None
        or first.unresolved_from is not None
        or first.term != last.term
        or first.business != last.business
        or first.clear != last.clear
        or first.conflict is not None
        or last.conflict is not None
        or first.open
        or last.open
    ):
        return None
    a, b = first.count, last.count
    unit = first.unit
    if first.unit != last.unit:
        for scale in (_IN_MONTHS, _IN_DAYS, _IN_SECONDS):
            if first.unit in scale and last.unit in scale:
                unit = min((first.unit, last.unit), key=scale.__getitem__)
                with localcontext() as context:
                    context.prec = max(context.prec, last.end - first.start + 12)
                    a *= scale[first.unit] // scale[unit]
                    b *= scale[last.unit] // scale[unit]
                break
        else:
            return None
    if low_first is not None and (a > b if low_first else a < b):
        return None
    return replace(
        last,
        start=first.start,
        unit=unit,
        low=min(a, b),
        count=max(a, b),
        calendar=first.calendar or last.calendar,
    )


def _joined(text: str, found: list[Quantity]) -> list[Quantity]:
    """Make one period of "1 year and 6 months"."""
    result: list[Quantity] = []
    for item in found:
        last = result[-1] if result else None
        if (
            last is not None
            and not (last.ordinal or item.ordinal)
            and (
                (
                    _AND.fullmatch(text, last.end, item.start)
                    and _BETWEEN.search(text, max(0, last.start - 30), last.start)
                )
                or (_TO.fullmatch(text, last.end, item.start) and _RELATIVE.match(text, item.end))
            )
        ):
            if pair := bounded(last, item):
                result[-1] = pair
            else:
                # Keep both source durations. The second alone is not a deadline.
                result.append(replace(item, unresolved_from=last.start))
            continue
        if (
            last is None
            or last.ordinal
            or item.ordinal
            or last.unresolved_from is not None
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
        scales = (_IN_MONTHS, _IN_DAYS, _IN_SECONDS)
        units = next((scale for scale in scales if last.unit in scale and item.unit in scale), None)
        if units and not last.mixed and last.count is not None and item.count is not None:
            factor = units[last.unit] // units[item.unit]
            # Keep exact counts even when the caller has set a short decimal precision.
            with localcontext() as context:
                context.prec = max(context.prec, item.end - last.start + 12)
                count = last.count * factor + item.count
                words = last.conflict if last.conflict is not None else last.count
                more = item.conflict if item.conflict is not None else item.count
                written = words * factor + more
            whole = replace(
                item,
                start=last.start,
                count=count,
                conflict=written if written != count else None,
            )
        result[-1] = whole
    return result
