"""Numbers in Spanish text, in digits and in words: "1.500,50", "dos millones"."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from collections.abc import Iterator
from decimal import Decimal

from lexnlp.extract.common.annotations.amount_annotation import AmountAnnotation
from lexnlp.extract.common.numbers.expressions import POINT_DECIMAL_REGIONS
from lexnlp.extract.common.numbers.reader import find_decimal_separator, read_numbers
from lexnlp.extract.common.numbers.rounding import round_value


def get_amount_annotations(text: str, float_digits: int = 4, region: str | None = None) -> Iterator[AmountAnnotation]:
    """
    :param float_digits: decimals kept of a number that does not end, such as 1/3
    :param region: country of the text. "1.500,50" is usual in Spain and South America, "1,500.50" in Mexico. Without
        it the text itself is looked at.
    """
    decimal = find_decimal_separator(text)
    if region:
        decimal = "." if region.upper() in POINT_DECIMAL_REGIONS else ","
    for number in read_numbers(text, "es", decimal):
        yield AmountAnnotation(
            coords=(number.start, number.end),
            text=text[number.start : number.end],
            value=round_value(number.value, float_digits, "es"),
            locale="es",
        )


def get_amount_annotation_list(text: str, float_digits: int = 4, region: str | None = None) -> list[AmountAnnotation]:
    return list(get_amount_annotations(text, float_digits, region))


def get_amounts(text: str, float_digits: int = 4) -> Iterator[Decimal]:
    for ant in get_amount_annotations(text, float_digits):
        yield ant.value


def get_amount_list(text: str, float_digits: int = 4) -> list[Decimal]:
    return list(get_amounts(text, float_digits))


__all__ = ["get_amount_annotation_list", "get_amount_annotations", "get_amount_list", "get_amounts"]
