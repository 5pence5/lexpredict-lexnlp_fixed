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
    DURATION_PTN = rf"""
    (?P<text>
        (?P<number>{NUM_CORE_PTN})
        (?:\s*\(\s*(?P<number_in_digits>{NUM_CORE_PTN})\s*\)|\s*\))?      # thirty (30) days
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
            if len(amount) != 1:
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
            )
            all_annotations.append(ant)
        return all_annotations


def get_durations(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> Generator[tuple[str, Decimal, Decimal] | tuple[str, Decimal, Decimal, str]]:
    for ant in EnDurationParser.get_annotations(text, float_digits):
        yield (
            (ant.duration_type, ant.amount, ant.duration_days, ant.text)
            if return_sources
            else (ant.duration_type, ant.amount, ant.duration_days)
        )


def get_duration_list(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> list[tuple[str, Decimal, Decimal] | tuple[str, Decimal, Decimal, str]]:
    return list(get_durations(text, return_sources, float_digits))


def get_duration_annotations(text: str, float_digits: int = 4) -> Generator[DurationAnnotation]:
    yield from EnDurationParser.get_annotations(text, float_digits)


def get_duration_annotations_list(text: str, float_digits: int = 4) -> list[DurationAnnotation]:
    return EnDurationParser.get_annotations(text, float_digits)
