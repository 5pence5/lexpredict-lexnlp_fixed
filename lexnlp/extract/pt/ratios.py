"""Ratios and multiples in Portuguese text: "3:1", "2 para 1", "3 vezes o salário"."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from collections.abc import Iterator
from decimal import Decimal

from lexnlp.extract.common.annotations.ratio_annotation import RatioAnnotation
from lexnlp.extract.common.numbers.extractors import find_ratios


def get_ratio_annotations(text: str, float_digits: int = 4, region: str | None = None) -> Iterator[RatioAnnotation]:
    """
    :param float_digits: decimals kept of a number that does not end, such as 1/3
    :param region: country of the text, such as "BR", if known
    """
    yield from find_ratios(text, "pt", float_digits, region)


def get_ratio_annotation_list(text: str, float_digits: int = 4, region: str | None = None) -> list[RatioAnnotation]:
    return list(get_ratio_annotations(text, float_digits, region))


def get_ratios(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> Iterator[tuple[Decimal, Decimal, Decimal] | tuple[Decimal, Decimal, Decimal, str]]:
    """Yield (left, right, ratio), with ``return_sources`` also the text."""
    for ant in get_ratio_annotations(text, float_digits):
        yield (ant.left, ant.right, ant.ratio, ant.text) if return_sources else (ant.left, ant.right, ant.ratio)


def get_ratio_list(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> list[tuple[Decimal, Decimal, Decimal] | tuple[Decimal, Decimal, Decimal, str]]:
    return list(get_ratios(text, return_sources, float_digits))


__all__ = [
    "get_ratio_annotation_list",
    "get_ratio_annotations",
    "get_ratio_list",
    "get_ratios",
]
