"""Percent extraction for English.

This module implements percent extraction functionality in English.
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

from lexnlp.extract.common.annotations.percent_annotation import PercentAnnotation

from .amounts import NUM_CORE_PTN, get_amounts, quantize_by_float_digit
from .money import CURRENCY_PREFIX_MAP, CURRENCY_SYMBOL_MAP

PERCENT_UNIT_MAP: dict[str, Decimal] = {
    "%": Decimal("0.01"),
    "percent": Decimal("0.01"),
    "percents": Decimal("0.01"),
    "per cent": Decimal("0.01"),
    "percentage point": Decimal("0.01"),
    "percentage points": Decimal("0.01"),
    "bps": Decimal("0.0001"),
    "basis point": Decimal("0.0001"),
    "basis points": Decimal("0.0001"),
}

PERCENT_UNIT_LIST: list[str] = list(PERCENT_UNIT_MAP.keys())
PERCENT_UNIT_LIST.sort(key=len, reverse=True)

_CURRENCY = "|".join(re.escape(i) for i in [*CURRENCY_PREFIX_MAP, *CURRENCY_SYMBOL_MAP])
PERCENT_PTN = rf"""
(?P<text>
    (?:(?P<share>{NUM_CORE_PTN})(?:\s*\([^()]{{1,20}}\))?\s+of\s+)?     # "one-half (1/2) of" one percent
    (?P<number>
        (?P<currency>(?:{_CURRENCY})\s*)?
        {NUM_CORE_PTN}
    )
    [\s\)-]*
    (?P<unit>{"|".join(re.escape(i).replace(chr(92) + " ", chr(92) + "s+") for i in PERCENT_UNIT_LIST)})
)(?!\w)
"""
PERCENT_PTN_RE = re.compile(PERCENT_PTN, re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)


def _get_single_amount(text: str, float_digits: int) -> Decimal | None:
    amounts: list[Decimal] = list(get_amounts(text, extended_sources=False, float_digits=float_digits))
    return amounts[0] if len(amounts) == 1 else None


def get_percents(
    text: str,
    return_sources: bool = False,
    float_digits: int = 4,
) -> Generator[tuple[str, Decimal, Decimal] | tuple[str, Decimal, Decimal, str]]:
    """
    Get percent usages within text.
    :param text:
    :param return_sources:
    :param float_digits:
    :return:
    """
    ant: PercentAnnotation
    for ant in get_percent_annotations(text, float_digits):
        if return_sources:
            yield ant.sign, ant.amount, ant.fraction, ant.text
        else:
            yield ant.sign, ant.amount, ant.fraction


def get_percent_list(
    text: str,
    return_sources: bool = False,
    float_digits: int = 4,
) -> list[tuple[str, Decimal, Decimal] | tuple[str, Decimal, Decimal, str]]:
    """ """
    return list(get_percents(text, return_sources, float_digits))


def get_percent_annotations(
    text: str,
    float_digits: int = 4,
) -> Generator[PercentAnnotation]:
    """
    Get percent usages within text.
    """
    for match in PERCENT_PTN_RE.finditer(text):
        if match.group("currency"):
            continue

        val: Decimal | None = _get_single_amount(match.group("number"), float_digits)
        if val is None:
            continue

        # "1/2 of 1%" is a half of a percent, while in "10 of 50%" the first number is unrelated
        start: int = match.start("text")
        if match.group("share"):
            share: Decimal | None = _get_single_amount(match.group("share"), float_digits=0)
            if share is not None and 0 < share < 1:
                val = val * share
                if float_digits:
                    val = quantize_by_float_digit(amount=val, float_digits=float_digits)
            else:
                start = match.start("number")

        percent_item: str = " ".join(match.group("unit").lower().split())
        fraction: Decimal = PERCENT_UNIT_MAP[percent_item] * val

        if float_digits:
            fraction: Decimal = quantize_by_float_digit(amount=fraction, float_digits=float_digits)

        yield PercentAnnotation(
            coords=(start, match.end("text")),
            text=text[start : match.end("text")].lower(),
            amount=val,
            fraction=fraction,
            sign=percent_item,
        )


def get_percent_annotation_list(
    text: str,
    float_digits: int = 4,
) -> list[PercentAnnotation]:
    """ """
    return list(get_percent_annotations(text, float_digits))
