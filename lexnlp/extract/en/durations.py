"""
This module implements duration extraction functionality in English.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator
from decimal import Decimal
from fractions import Fraction

import regex as re
from num2words import num2words

from lexnlp.extract.common.annotations.duration_annotation import DurationAnnotation
from lexnlp.extract.common.durations.durations_parser import DurationParser
from lexnlp.extract.en.amounts import NUM_CORE_PTN, get_amounts, quantize_by_float_digit
from lexnlp.extract.en.date_grammar import COMPLETE_DATE_RE


class EnDurationParser(DurationParser):
    DURATION_MAP = {
        "second": Fraction(1, (60 * 60 * 24)),
        "minute": Fraction(1, (60 * 24)),
        "hour": Fraction(1, 24),
        "day": Fraction(1),
        # five of them pass in a week; holidays differ by place and are not counted
        "business day": Fraction(7, 5),
        "week": Fraction(7),
        "month": Fraction(30),  # 365.25/12.,
        "quarter": Fraction(365, 4),
        "year": Fraction(365),  # 365.25,
        "annum": Fraction(365),
        "anniversary": Fraction(365),
        "anniversaries": Fraction(365),
    }

    # Build alternation longest-first — sort **raw** keys (pre-escape) so
    # precedence is based on token length, not on how many extra backslashes
    # ``re.escape`` adds. Then escape each key when joining so metacharacters
    # in future unit keys stay safe.
    _DURATION_KEYS = sorted(DURATION_MAP.keys() - {"business day"}, key=len, reverse=True)
    _DURATION_ALTS = "|".join(re.escape(k) for k in _DURATION_KEYS)
    # Words which may stand between the number and the unit without changing the number: "10 business days"
    _DAY_KINDS = (
        "calendar|business|actual|banking|working|trading|consecutive|successive|continuous|"
        "additional|full|complete|whole|entire|fiscal|financial|contract"
    )
    # "two London Banking Days", "three U.S. Government Securities Business Days"
    _PLACE_OF_BUSINESS = (
        r"(?!(?:The|A|An|Any|Each|Every|No|If|Such|All|Other)\b)(?:(?-i:[A-Z])[\w.]*+\s+){1,3}?"
        r"(?=(?-i:Business|Banking|Working|Trading|business|banking|working|trading)\s+days?\b)"
    )
    DURATION_PTN = rf"""
    (?P<text>
        (?P<number>{NUM_CORE_PTN})
        (?:\s*\(\s*(?P<number_in_digits>{NUM_CORE_PTN})\s*\)|\s*\))?      # thirty (30) days
        (?:\s+(?:{_PLACE_OF_BUSINESS}))?
        (?P<kinds>(?:[\s-]*(?:{_DAY_KINDS})(?!\w)){{0,2}})
        [\s-]*(?P<unit>{_DURATION_ALTS})s?
    )(?!-?\w)
    """
    DURATION_PTN_RE = re.compile(DURATION_PTN, re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)

    # Numbers which only stand in front of the one that counts: "the first four weeks" are four, not five, and
    # "April 1, 2020. Six months" are six
    _ORDINAL_WORDS = "|".join(num2words(number, ordinal=True) for number in range(1, 21))
    _CARDINAL_WORDS = "|".join(num2words(number) for number in range(1, 21))
    LEADING_NUMBER_RE = re.compile(
        rf"(?:{_ORDINAL_WORDS})\s+(?=\w)|\d[\d,.]*\s+(?=(?:{_CARDINAL_WORDS})(?!\w|[\s\-]+(?:half|third|quarter)))",
        re.IGNORECASE,
    )
    # "the fifth day" and "the third anniversary" are points in time, not periods
    POSITION_RE = re.compile(r"(?:first|second|third|(?:\w*[a-z]|\d)(?:st|nd|rd|th))\s*$", re.IGNORECASE)
    # "$250,000 Year 2", "Year 1"
    MONEY_BEFORE_RE = re.compile(r"[$€£¥]\s*$")
    # "the 2010 calendar year"
    YEAR_NUMBER_RE = re.compile(r"(?:19|20)\d{2}")
    YEAR_UNITS = frozenset(("year", "anniversary", "anniversaries"))
    BUSINESS_DAY_RE = re.compile(r"business|banking|working|trading", re.IGNORECASE)

    INNER_CONJUNCTIONS = ["and", "plus"]
    INNER_PUNCTUATION = re.compile(r"[\s\,]")

    @classmethod
    def get_all_annotations(cls, text: str, float_digits: int = 4) -> list[DurationAnnotation]:
        all_annotations: list[DurationAnnotation] = []
        for match in cls.DURATION_PTN_RE.finditer(text):
            duration_type: str = match.group("unit").lower()
            if duration_type == "day" and cls.BUSINESS_DAY_RE.search(match.group("kinds")):
                duration_type = "business day"
            # In "thirty (30) days" the digits are the less ambiguous of the two spellings.
            number_text: str = match.group("number_in_digits") or match.group("number")
            start, end = match.span("text")
            if leading := cls.LEADING_NUMBER_RE.match(match.group("number")):
                start += leading.end()
                number_text = match.group("number_in_digits") or match.group("number")[leading.end() :]
            amount = list(get_amounts(number_text, extended_sources=False, float_digits=float_digits))
            if len(amount) != 1 or cls._is_other_number(text, start, number_text, duration_type):
                continue
            amount = amount[0]
            _duration_fraction: Fraction = cls.DURATION_MAP[duration_type]
            duration_days: Decimal = Decimal(_duration_fraction.numerator * amount / _duration_fraction.denominator)
            if float_digits:
                duration_days: Decimal = quantize_by_float_digit(amount=duration_days, float_digits=float_digits)
            if duration_type == "anniversaries":
                duration_type = "anniversary"
            ant: DurationAnnotation = DurationAnnotation(
                coords=(start, end),
                amount=amount,
                duration_type=duration_type,
                duration_days=duration_days,
                text=text[start:end].lower(),
                value_dict={duration_type: float(amount)},
                is_position=amount == int(amount) and bool(cls.POSITION_RE.search(number_text)),
            )
            all_annotations.append(ant)
        return all_annotations

    @classmethod
    def _is_other_number(cls, text: str, start: int, number: str, unit: str) -> bool:
        """
        Whether the number in front of the unit is a year, a price or the end of a date.
        """
        if unit in cls.YEAR_UNITS and cls.YEAR_NUMBER_RE.fullmatch(number.strip()):
            return True
        if not text[start : start + 1].isdigit():
            return False
        if cls.MONEY_BEFORE_RE.search(text, max(0, start - 5), start):
            return True
        end = start + len(number.rstrip())
        # A date starts in front of the number: "01-Jun-21\nBusiness Days: ..."
        offset = max(0, start - 30)
        return any(
            match.start() + offset < start < match.end() + offset
            for match in COMPLETE_DATE_RE.finditer(text[offset:end])
        )


def get_durations(
    text: str, return_sources: bool = False, float_digits: int = 4, include_positions: bool = False
) -> Generator[tuple[str, Decimal, Decimal] | tuple[str, Decimal, Decimal, str]]:
    """
    :param include_positions: also give points in time, such as "the fifth day" and "the third anniversary"
    """
    for ant in get_duration_annotations(text, float_digits, include_positions):
        yield (
            (ant.duration_type, ant.amount, ant.duration_days, ant.text)
            if return_sources
            else (ant.duration_type, ant.amount, ant.duration_days)
        )


def get_duration_list(
    text: str, return_sources: bool = False, float_digits: int = 4, include_positions: bool = False
) -> list[tuple[str, Decimal, Decimal] | tuple[str, Decimal, Decimal, str]]:
    return list(get_durations(text, return_sources, float_digits, include_positions))


def get_duration_annotations(
    text: str, float_digits: int = 4, include_positions: bool = False
) -> Generator[DurationAnnotation]:
    """
    :param include_positions: also give points in time, such as "the fifth day". ``is_position`` marks them
    """
    for ant in EnDurationParser.get_annotations(text, float_digits):
        if include_positions or not ant.is_position:
            yield ant


def get_duration_annotations_list(
    text: str, float_digits: int = 4, include_positions: bool = False
) -> list[DurationAnnotation]:
    return list(get_duration_annotations(text, float_digits, include_positions))
