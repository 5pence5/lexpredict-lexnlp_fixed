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
from lexnlp.extract.en.amounts import _NUMBER_WORDS, NUM_CORE_PTN, get_amounts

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
(?P<separator>to|\:|/|[\s-]for[\s-])\s*
(?P<right>{NUM_CORE_PTN})|{_SLASH_RATIO})
(?!\w|\s*[ap]\.?m(?:\W|$)|\s?[:/]\s?\d|\.\.\d|{_RANGE_UNITS})
"""
RATIO_PTN_RE = re.compile(RATIO_PTN, re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)

# "at 10:30", "by 17:00": a clock time, not a ratio
CLOCK_TIME_RE = re.compile(r"(?:[01]?\d|2[0-3]):[0-5]\d")
CLOCK_TIME_CONTEXT_RE = re.compile(r"(?:^|\W)(?:at|by|until|till|from|before|after|between)\s+$", re.IGNORECASE)
CLOCK_TIME_ZONE_RE = re.compile(r"\s*(?:noon|midnight|hours|hrs|o'clock|GMT|UTC|[ECMP][SD]?T)(?!\w)")

# "months 25 to 36" and "ages 60 to 64" are ranges, so any numbers but "x to 1" need a word that tells of a ratio
RATIO_CONTEXT_RE = re.compile(
    r"\b(?:ratios?|scales?|leverage|proportions?|odds|splits?|gearing|exchange\s+rate)\b", re.IGNORECASE
)
SPLIT_CONTEXT_RE = re.compile(r"\b(?:ratio|splits?|basis|exchange[ds]?|conversion|dividend)\b", re.IGNORECASE)
ONE_RE = re.compile(r"(?:1(?:\.0+)?|one)", re.IGNORECASE)
MAP_SCALE_RE = re.compile(r"1\s?:\s?[1-9]\d{0,2}(?:[,. ]?\d00|00)(?:[,. ]?000)?")
LEADING_ZERO_RE = re.compile(r"0\d")
_CONTEXT_BEFORE, _CONTEXT_AFTER = 150, 40

# numbers are slow to look for, so they are only looked for around a separator with a number behind it
SEPARATOR_RE = re.compile(rf"(?:to|\:|/|for)[\s-]*(?=[\d.]|{_NUMBER_WORDS})", re.IGNORECASE)
_MAX_NUMBER_LENGTH = 100
_OWN_RATIO_PTN_RE = RATIO_PTN_RE


def _find_ratios(text: str) -> Generator[re.Match]:
    if RATIO_PTN_RE is not _OWN_RATIO_PTN_RE:
        # replaced by the user, perhaps with separators SEPARATOR_RE doesn't know
        yield from RATIO_PTN_RE.finditer(text)
        return
    position = 0
    for separator in SEPARATOR_RE.finditer(text):
        start = max(position, separator.start() - _MAX_NUMBER_LENGTH)
        for match in RATIO_PTN_RE.finditer(text, start, min(len(text), separator.end() + _MAX_NUMBER_LENGTH)):
            if match.start() > separator.start():
                break
            position = match.end()
            yield match


def _is_ratio(text: str, match: re.Match) -> bool:
    start, end = match.span("text")
    left, right = match.group("left"), match.group("right")
    separator = (match.group("separator") or "/").strip(" -\n").lower()
    around = text[max(0, start - _CONTEXT_BEFORE) : start] + "\n" + text[end : end + _CONTEXT_AFTER]
    if separator == "for":
        # "at least $1.20 for thirty (30) consecutive trading days"
        is_price = text[max(0, start - 1) : start].endswith("$") or text[end : end + 3].lstrip().startswith("(")
        return not is_price and SPLIT_CONTEXT_RE.search(around) is not None
    if LEADING_ZERO_RE.match(left) or LEADING_ZERO_RE.match(right):
        return False
    if RATIO_CONTEXT_RE.search(around):
        return True
    if separator == "/":
        return False
    if separator == ":" and MAP_SCALE_RE.fullmatch(match.group("text")):
        return True
    if not ONE_RE.fullmatch(right):
        return False
    # "Article 4: 1. The Company"
    return not (separator == ":" and match.group("text")[len(left) :].startswith(": ") and "." not in right)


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
    for match in _find_ratios(text):
        if not _is_ratio(text, match) or _is_clock_time(text, *match.span("text")):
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
