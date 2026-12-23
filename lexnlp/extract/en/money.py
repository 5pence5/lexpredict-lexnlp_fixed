"""Sums of money in English text: "USD 5 million", "five dollars and fifty cents".

"One Million Dollars ($1,000,000)" is one sum, and its position covers both. A sum without a country, such as "$5", is
read with the help of the region and of the text itself, for example "all amounts are in Canadian dollars".
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from collections.abc import Iterator
from decimal import Decimal

from lexnlp.extract.common.annotations.money_annotation import MoneyAnnotation
from lexnlp.extract.common.numbers.extractors import find_money


def get_money_annotations(text: str, float_digits: int = 4, region: str | None = None) -> Iterator[MoneyAnnotation]:
    """
    :param float_digits: decimals kept of a number that does not end, such as 1/3
    :param region: country of the text, such as "CA", if known
    """
    yield from find_money(text, "en", float_digits, region)


def get_money_annotation_list(text: str, float_digits: int = 4, region: str | None = None) -> list[MoneyAnnotation]:
    return list(get_money_annotations(text, float_digits, region))


def get_money(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> Iterator[tuple[Decimal, str] | tuple[Decimal, str, str]]:
    """Yield (amount, currency), with ``return_sources`` also the text."""
    for ant in get_money_annotations(text, float_digits):
        yield (ant.amount, ant.currency, ant.text) if return_sources else (ant.amount, ant.currency)


def get_money_list(
    text: str, return_sources: bool = False, float_digits: int = 4
) -> list[tuple[Decimal, str] | tuple[Decimal, str, str]]:
    return list(get_money(text, return_sources, float_digits))


__all__ = [
    "get_money",
    "get_money_annotation_list",
    "get_money_annotations",
    "get_money_list",
]
