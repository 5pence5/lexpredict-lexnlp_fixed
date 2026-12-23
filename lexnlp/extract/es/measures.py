"""Lengths, areas, volumes, masses and energy in Spanish text: "50 metros cuadrados"."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from collections.abc import Iterator
from decimal import Decimal

from lexnlp.extract.common.annotations.measure_annotation import MeasureAnnotation
from lexnlp.extract.common.numbers.extractors import find_measures


def get_measure_annotations(text: str, float_digits: int = 4, region: str | None = None) -> Iterator[MeasureAnnotation]:
    """
    :param float_digits: decimals kept of a number that does not end, such as 1/3
    :param region: country of the text, such as "MX", if known
    """
    yield from find_measures(text, "es", float_digits, region)


def get_measure_annotation_list(text: str, float_digits: int = 4, region: str | None = None) -> list[MeasureAnnotation]:
    return list(get_measure_annotations(text, float_digits, region))


def get_measures(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> Iterator[tuple[Decimal, str] | tuple[Decimal, str, str]]:
    """Yield (amount, unit), with ``return_sources`` also the text."""
    for ant in get_measure_annotations(text, float_digits):
        yield (ant.amount, ant.unit, ant.text) if return_sources else (ant.amount, ant.unit)


def get_measure_list(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> list[tuple[Decimal, str] | tuple[Decimal, str, str]]:
    return list(get_measures(text, return_sources, float_digits))


__all__ = [
    "get_measure_annotation_list",
    "get_measure_annotations",
    "get_measure_list",
    "get_measures",
]
