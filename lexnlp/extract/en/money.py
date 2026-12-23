"""
Money extraction for English.
This module implements basic money extraction functionality in English.
Todo:
  * Improved unit tests and case coverage
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections import OrderedDict
from collections.abc import Generator

from lexnlp.extract.common.annotations.money_annotation import MoneyAnnotation
from lexnlp.extract.common.money_detector import MoneyDetector
from lexnlp.extract.en.amounts import (
    CURRENCY_PREFIX_MAP,
    CURRENCY_SYMBOL_MAP,
    NUM_CORE_PREFIXED_PTN,
    NUM_CORE_PTN,
    get_amounts,
)

CURRENCY_TOKEN_MAP = OrderedDict(
    [
        ("chinese yuans", "CNY"),
        ("chinese yuan", "CNY"),
        ("us dollars", "USD"),
        ("us dollar", "USD"),
        ("u.s. dollars", "USD"),
        ("u.s. dollar", "USD"),
        ("united states dollars", "USD"),
        ("australian dollars", "AUD"),
        ("canadian dollars", "CAD"),
        ("hong kong dollars", "HKD"),
        ("new zealand dollars", "NZD"),
        ("singapore dollars", "SGD"),
        ("dollars", "USD"),
        ("dollar", "USD"),
        ("euros", "EUR"),
        ("euro", "EUR"),
        ("pounds sterling", "GBP"),
        ("british pounds", "GBP"),
        ("pounds", "GBP"),
        ("pound", "GBP"),
        ("swiss francs", "CHF"),
        ("swiss franc", "CHF"),
        ("indian rupees", "INR"),
        ("indian rupee", "INR"),
        ("rupees", "INR"),
        ("rupee", "INR"),
        ("renminbi", "CNY"),
        ("yens", "JPY"),
        ("yen", "JPY"),
        ("yuans", "CNY"),
        ("yuan", "CNY"),
    ]
)

TRIGGER_WORDS = ["price", "cost"]

# ISO codes without a symbol of their own in CURRENCY_SYMBOL_MAP
CURRENCY_CODES = ("AUD", "BRL", "CAD", "DKK", "HKD", "MXN", "NOK", "NZD", "SEK", "SGD", "ZAR")

# After "price" and "cost" a bare number is money, unless it is a reference or has a unit:
# "the cost set forth in Section 5", "the price shall be paid within 30 days"
NOT_MONEY_BEFORE = r"sections?|articles?|clauses?|paragraphs?|exhibits?|schedules?|annex|appendix|no\.|§"
NOT_MONEY_AFTER = (
    r"%|per\s?cent|basis\s+points?|bps|"
    r"(?:(?:calendar|business|working|trading|banking|consecutive)\s+)?"
    r"(?:seconds?|minutes?|hours?|days?|weeks?|months?|quarters?|years?)(?!\w)"
)

money_detector = MoneyDetector(
    "en",
    "USD",
    CURRENCY_TOKEN_MAP,
    CURRENCY_SYMBOL_MAP,
    CURRENCY_PREFIX_MAP,
    NUM_CORE_PTN,
    TRIGGER_WORDS,
    get_amounts,
    prefixed_num_ptn=NUM_CORE_PREFIXED_PTN,
    currency_codes=CURRENCY_CODES,
    not_money_before=NOT_MONEY_BEFORE,
    not_money_after=NOT_MONEY_AFTER,
)


def get_money(
    text: str,
    return_sources: bool = False,
    float_digits: int = 4,
) -> Generator[tuple[str, str, str] | tuple[str, str]]:
    """
    Finds usages of money in input text.

    Args:
        text (str):
        return_sources (bool=False):
        float_digits (int=4):

    Yields:
        Union[Tuple[str, str, str], Tuple[str, str]]
    """
    yield from money_detector.get_money(text, return_sources, float_digits)


def get_money_list(
    text: str,
    return_sources: bool = False,
    float_digits: int = 4,
) -> list[tuple[str, str, str] | tuple[str, str]]:
    """
    Gets a list of usages of money found in input text.

    Args:
        text (str):
        return_sources (bool=False):
        float_digits (int=4):

    Returns:
       A list of Union[Tuple[str, str, str], Tuple[str, str]]
    """
    return list(get_money(text, return_sources, float_digits))


def get_money_annotations(
    text: str,
    float_digits: int = 4,
) -> Generator[MoneyAnnotation]:
    """
    Gets MoneyAnnotations found in input text.

    Args:
        text (str):
        float_digits (int=4):

    Yields:
        MoneyAnnotation
    """
    yield from money_detector.get_money_annotations(text, float_digits)


def get_money_annotation_list(
    text: str,
    float_digits: int = 4,
) -> list[MoneyAnnotation]:
    """
    Gets a list of MoneyAnnotations found in input text.

    Args:
        text (str):
        float_digits (int=4):

    Returns:
        A list of MoneyAnnotations.
    """
    return list(get_money_annotations(text, float_digits))
