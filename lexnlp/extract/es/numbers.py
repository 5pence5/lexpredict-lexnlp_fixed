"""Amounts, money and percentages in Spanish text.

Only numbers in digits are read. Their separators are those of the region: "1.500,50" in Spain and most of South
America, "1,500.50" in Mexico and its neighbours.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator
from decimal import Decimal, InvalidOperation

import regex as re

from lexnlp.extract.common.annotations.amount_annotation import AmountAnnotation
from lexnlp.extract.common.annotations.money_annotation import MoneyAnnotation
from lexnlp.extract.common.annotations.percent_annotation import PercentAnnotation

POINT_DECIMAL_REGIONS = frozenset(["MX", "GT", "HN", "NI", "SV", "PA", "DO", "PR", "US", "CU"])

_COMMA_DECIMAL_PTN = r"(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?"
_POINT_DECIMAL_PTN = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

_MULTIPLIERS = {
    "mil": 10**3,
    "millón": 10**6,
    "millon": 10**6,
    "millones": 10**6,
    "billón": 10**12,
    "billon": 10**12,
    "billones": 10**12,
}
_MULTIPLIER_PTN = "|".join(sorted(_MULTIPLIERS, key=len, reverse=True))

_CURRENCIES = {
    "us$": "USD",
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "euro": "EUR",
    "euros": "EUR",
    "dólar": "USD",
    "dolar": "USD",
    "dólares": "USD",
    "dolares": "USD",
    "libra esterlina": "GBP",
    "libras esterlinas": "GBP",
    "yen": "JPY",
    "yenes": "JPY",
}
_CURRENCY_CODES = ("EUR", "USD", "GBP", "JPY", "CHF", "MXN", "ARS", "CLP", "COP", "PEN", "UYU")
_CURRENCY_NAME_PTN = "|".join(
    re.escape(name) for name in sorted([*_CURRENCIES, *_CURRENCY_CODES], key=len, reverse=True) if name[-1].isalpha()
)


class _Patterns:
    def __init__(self, number_ptn: str, decimal_separator: str):
        self.decimal_separator = decimal_separator
        quantity = (
            rf"(?<![\w.,])(?P<number>{number_ptn})(?![.,]?\d)(?P<multipliers>(?:\s+(?:{_MULTIPLIER_PTN})(?!\w)){{0,2}})"
        )
        prefixed_quantity = quantity.replace(r"(?<![\w.,])", "")
        self.amount = re.compile(quantity, re.IGNORECASE)
        self.percent = re.compile(rf"{quantity}\s*(?P<sign>%|por\s+cien(?:to)?(?!\w))", re.IGNORECASE)
        self.money = re.compile(
            rf"(?<!\w)(?P<currency>US\$|[$€£¥]|(?:{'|'.join(_CURRENCY_CODES)}))\s*{prefixed_quantity}"
            rf"|{quantity}\s*(?:de\s+)?(?P<currency>[€£¥$]|(?:{_CURRENCY_NAME_PTN})(?!\w))",
            re.IGNORECASE,
        )

    def get_value(self, match: re.Match) -> Decimal:
        number = match.group("number")
        thousands_separator = "." if self.decimal_separator == "," else ","
        value = Decimal(number.replace(thousands_separator, "").replace(self.decimal_separator, "."))
        for multiplier in match.group("multipliers").lower().split():
            value *= _MULTIPLIERS[multiplier]
        return value


_COMMA_DECIMAL = _Patterns(_COMMA_DECIMAL_PTN, ",")
_POINT_DECIMAL = _Patterns(_POINT_DECIMAL_PTN, ".")


def _get_patterns(region: str) -> _Patterns:
    return _POINT_DECIMAL if region.upper() in POINT_DECIMAL_REGIONS else _COMMA_DECIMAL


def _round(value: Decimal, float_digits: int | None) -> Decimal:
    try:
        return round(value, float_digits) if float_digits else value
    except InvalidOperation:  # more digits than the decimal context holds
        return value


def get_amount_annotations(text: str, float_digits: int = 4, region: str = "ES") -> Generator[AmountAnnotation]:
    """Yield the numbers of a Spanish text."""
    patterns = _get_patterns(region)
    for match in patterns.amount.finditer(text):
        yield AmountAnnotation(
            coords=match.span(), text=match.group(), value=_round(patterns.get_value(match), float_digits), locale="es"
        )


def get_money_annotations(text: str, float_digits: int = 4, region: str = "ES") -> Generator[MoneyAnnotation]:
    """Yield the sums of money of a Spanish text."""
    patterns = _get_patterns(region)
    for match in patterns.money.finditer(text):
        currency = " ".join(match.group("currency").lower().split())
        yield MoneyAnnotation(
            coords=match.span(),
            text=match.group(),
            amount=_round(patterns.get_value(match), float_digits),
            currency=_CURRENCIES.get(currency, currency.upper()),
            locale="es",
        )


def get_percent_annotations(text: str, float_digits: int = 4, region: str = "ES") -> Generator[PercentAnnotation]:
    """Yield the percentages of a Spanish text."""
    patterns = _get_patterns(region)
    for match in patterns.percent.finditer(text):
        amount = patterns.get_value(match)
        yield PercentAnnotation(
            coords=match.span(),
            text=match.group(),
            amount=_round(amount, float_digits),
            sign="%" if match.group("sign") == "%" else "por ciento",
            fraction=_round(amount / 100, float_digits),
            locale="es",
        )
