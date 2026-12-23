"""Lengths and distances in Portuguese text: "50 (cinquenta) metros"."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from collections.abc import Iterator
from decimal import Decimal

from lexnlp.extract.common.annotations.distance_annotation import DistanceAnnotation
from lexnlp.extract.common.numbers.extractors import find_distances


def get_distance_annotations(
    text: str, float_digits: int = 4, region: str | None = None
) -> Iterator[DistanceAnnotation]:
    """
    :param float_digits: decimals kept of a number that does not end, such as 1/3
    :param region: country of the text, such as "BR", if known
    """
    yield from find_distances(text, "pt", float_digits, region)


def get_distance_annotation_list(
    text: str, float_digits: int = 4, region: str | None = None
) -> list[DistanceAnnotation]:
    return list(get_distance_annotations(text, float_digits, region))


def get_distances(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> Iterator[tuple[Decimal, str] | tuple[Decimal, str, str]]:
    """Yield (amount, distance_type), with ``return_sources`` also the text."""
    for ant in get_distance_annotations(text, float_digits):
        yield (ant.amount, ant.distance_type, ant.text) if return_sources else (ant.amount, ant.distance_type)


def get_distance_list(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> list[tuple[Decimal, str] | tuple[Decimal, str, str]]:
    return list(get_distances(text, return_sources, float_digits))


__all__ = [
    "get_distance_annotation_list",
    "get_distance_annotations",
    "get_distance_list",
    "get_distances",
]
