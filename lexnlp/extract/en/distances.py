"""Distance extraction for English.

This module implements basic distance extraction functionality in English.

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

from lexnlp.extract.common.annotations.distance_annotation import DistanceAnnotation
from lexnlp.extract.en.amounts import NUM_CORE_PTN, get_amounts

DISTANCE_SYMBOL_MAP = {
    "km": "kilometer",
    "mi": "mile",
}

DISTANCE_TOKEN_MAP = {
    "kilometers": "kilometer",
    "kilometer": "kilometer",
    "kilometres": "kilometer",
    "kilometre": "kilometer",
    "miles": "mile",
    "mile": "mile",
}

DISTANCE_PTN = rf"""
(?P<text>
    (?P<number>{NUM_CORE_PTN})
    (?:\s*\(\s*(?P<number_in_digits>{NUM_CORE_PTN})\s*\)|\s*\))?          # twenty-five (25) miles
    [\s-]*(?P<unit>{"|".join([*DISTANCE_TOKEN_MAP, *DISTANCE_SYMBOL_MAP])})
)(?!\w)
"""
DISTANCE_PTN_RE = re.compile(DISTANCE_PTN, re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)


def get_distances(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> Generator[tuple[Decimal, str] | tuple[Decimal, str, str]]:
    for ant in get_distance_annotations(text, float_digits):
        if return_sources:
            yield ant.amount, ant.distance_type, ant.text
        else:
            yield ant.amount, ant.distance_type


def get_distance_list(
    text: str,
    return_sources: bool = False,
    float_digits: int = 4,
) -> list[tuple[Decimal, str] | tuple[Decimal, str, str]]:
    """ """
    return list(get_distances(text, return_sources, float_digits))


def get_distance_annotations(text: str, float_digits: int = 4) -> Generator[DistanceAnnotation]:
    for match in DISTANCE_PTN_RE.finditer(text):
        number_text = match.group("number_in_digits") or match.group("number")
        amount = list(get_amounts(number_text, extended_sources=False, float_digits=float_digits))
        if len(amount) != 1:
            continue
        distance_item = match.group("unit").lower()
        distance_type = DISTANCE_SYMBOL_MAP.get(distance_item) or DISTANCE_TOKEN_MAP.get(distance_item)
        yield DistanceAnnotation(
            coords=match.span("text"),
            amount=amount[0],
            distance_type=distance_type,
            text=match.group("text").lower(),
        )


def get_distance_annotation_list(
    text: str,
    float_digits: int = 4,
) -> list[DistanceAnnotation]:
    """ """
    return list(get_distance_annotations(text, float_digits))
