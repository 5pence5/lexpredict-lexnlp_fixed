"""Ratio extraction for English.

This module implements ratio extraction functionality in English.

Todo:
  * Improved unit tests and case coverage
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator
from decimal import Decimal

import regex as re

from lexnlp.extract.common.annotations.ratio_annotation import RatioAnnotation
from lexnlp.extract.en.amounts import NUM_CORE_PTN, get_amounts

# "10 to 15 percent" and "5 to 10 days" are ranges, not ratios
_RANGE_UNITS = (
    r"[\s\)-]*(?:%|(?:(?:calendar|business|working|trading|consecutive)\s+)?"
    r"(?:per\s?cent|basis\s+points?|bps|seconds?|minutes?|hours?|days?|weeks?|months?|quarters?|years?)(?!\w))"
)
# "3/1" is a ratio, "1/3" is a fraction unless the text calls it a ratio
_SLASH_RATIO = (
    r"(?<![\w/.,])(?P<left>\d+(?:\.\d+)?)/(?P<right>1(?:\.0+)?(?![\d/]|\.\d)|"
    r"(?<=\bratio\b[^\d.;]{0,60}[\d.]+/)\d+(?:\.\d+)?(?![\d/]))"
)
RATIO_PTN = rf"""
(?<![:/]\s?)
(?P<text>(?P<left>{NUM_CORE_PTN})\s*
(?P<separator>to|\:|/)\s*
(?P<right>{NUM_CORE_PTN})|{_SLASH_RATIO})
(?!\w|\s*[ap]\.?m(?:\W|$)|\s?[:/]\s?\d|\.\.\d|{_RANGE_UNITS})
"""
RATIO_PTN_RE = re.compile(RATIO_PTN, re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)

# "at 10:30", "by 17:00": a clock time, not a ratio
CLOCK_TIME_RE = re.compile(r"(?:[01]?\d|2[0-3]):[0-5]\d")
CLOCK_TIME_CONTEXT_RE = re.compile(r"(?:^|\W)(?:at|by|until|till|from|before|after|between)\s+$", re.IGNORECASE)
CLOCK_TIME_ZONE_RE = re.compile(r"\s*(?:noon|midnight|hours|hrs|o'clock|GMT|UTC|[ECMP][SD]?T)(?!\w)")


def _is_clock_time(text: str, start: int, end: int) -> bool:
    if not CLOCK_TIME_RE.fullmatch(text[start:end]):
        return False
    return bool(CLOCK_TIME_CONTEXT_RE.search(text[max(0, start - 12) : start]) or CLOCK_TIME_ZONE_RE.match(text, end))


def get_ratios(
    text: str,
    return_sources: bool = False,
    float_digits: int = 4,
) -> Generator[tuple[Decimal, Decimal, Decimal] | tuple[Decimal, Decimal, Decimal, str]]:
    for ant in get_ratio_annotations(text, float_digits=float_digits):
        if return_sources:
            yield ant.left, ant.right, ant.ratio, ant.text
        else:
            yield ant.left, ant.right, ant.ratio


def get_ratio_list(
    text: str,
    return_sources: bool = False,
    float_digits: int = 4,
) -> list[tuple[Decimal, Decimal, Decimal] | tuple[Decimal, Decimal, Decimal, str]]:
    """ """
    return list(get_ratios(text, return_sources, float_digits))


def get_ratio_annotations(
    text: str,
    float_digits: int = 4,
) -> Generator[RatioAnnotation]:
    for match in RATIO_PTN_RE.finditer(text):
        if _is_clock_time(text, *match.span("text")):
            continue
        amount_1: list[Decimal] = list(
            get_amounts(match.group("left"), extended_sources=False, float_digits=float_digits)
        )
        amount_2: list[Decimal] = list(
            get_amounts(match.group("right"), extended_sources=False, float_digits=float_digits)
        )
        if len(amount_1) != 1 or len(amount_2) != 1:
            continue
        amount_1: Decimal = amount_1[0]
        amount_2: Decimal = amount_2[0]
        if amount_1 == 0 or amount_2 == 0:
            continue
        total = amount_1 / amount_2
        ant = RatioAnnotation(
            coords=match.span("text"),
            text=match.group("text").lower(),
            left=amount_1,
            right=amount_2,
            ratio=total,
        )
        yield ant


def get_ratio_annotation_list(
    text: str,
    float_digits: int = 4,
) -> list[RatioAnnotation]:
    return list(get_ratio_annotations(text, float_digits))
