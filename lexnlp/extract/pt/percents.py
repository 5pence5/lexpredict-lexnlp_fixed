"""Percentages in Portuguese text: "5%", "cinco por cento", "2 pontos percentuais".

``amount`` is in the unit that was written, ``fraction`` is what to multiply with: 25 and 0.0025 for 25 basis points.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from collections.abc import Iterator

from lexnlp.extract.common.annotations.percent_annotation import PercentAnnotation
from lexnlp.extract.common.numbers.extractors import find_percents


def get_percent_annotations(text: str, float_digits: int = 4, region: str | None = None) -> Iterator[PercentAnnotation]:
    """
    :param float_digits: decimals kept of a number that does not end, such as 1/3
    :param region: country of the text, such as "BR", if known
    """
    yield from find_percents(text, "pt", float_digits, region)


def get_percent_annotation_list(text: str, float_digits: int = 4, region: str | None = None) -> list[PercentAnnotation]:
    return list(get_percent_annotations(text, float_digits, region))


def get_percents(text: str, float_digits: int = 4) -> Iterator[dict]:
    for ant in get_percent_annotations(text, float_digits):
        yield {
            "location_start": ant.coords[0],
            "location_end": ant.coords[1],
            "source_text": ant.text,
            "unit_name": ant.sign,
            "amount": ant.amount,
            "real_amount": ant.fraction,
        }


def get_percent_list(text: str, float_digits: int = 4) -> list[dict]:
    return list(get_percents(text, float_digits))


__all__ = [
    "get_percent_annotation_list",
    "get_percent_annotations",
    "get_percent_list",
    "get_percents",
]
