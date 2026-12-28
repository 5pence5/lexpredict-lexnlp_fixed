# ruff: noqa: RUF001 - digit separators include the Swiss apostrophe
"""Digit groups and decimal separators, shared by prose and table readers."""

from __future__ import annotations

import re
from decimal import Decimal

__all__ = ["LONGEST_NUMBER", "read_digits"]

LONGEST_NUMBER = 40  # characters. Longer runs of digits are identifiers or damaged text.
_WESTERN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_INDIAN = re.compile(r"\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?")
_CENTS_AFTER_COMMA = re.compile(r"\d{1,3}(?:,\d{3})+,\d{2}")
_CONTINENTAL = re.compile(r"\d{1,3}(?:\.\d{3})+,\d{1,2}|\d{1,3}(?:\.\d{3}){2,}")
_SWISS = re.compile(r"\d{1,3}(?:['’]\d{3})+(?:\.\d+)?")
_POINT = re.compile(r"\d*\.\d+|\d+")
_POINTS_ONLY = re.compile(r"\d{1,3}(?:\.\d{3})+\.\d{2}")
_COMMA_DECIMAL = re.compile(r"\d+,\d{1,2}")


def read_digits(
    text: str, comma_decimal: bool
) -> tuple[Decimal, tuple[Decimal, ...], tuple[str, ...]] | None:
    """Return the value of a digit string, other readings, and anything odd about it."""
    if len(text) > LONGEST_NUMBER:
        return None
    if _POINT.fullmatch(text):
        value = Decimal(text)
        whole, _, tail = text.partition(".")
        if len(tail) == 3 and whole not in {"", "0"} and len(whole) <= 3 and comma_decimal:
            return Decimal(whole + tail), (value,), ()
        return value, (), ()
    if _WESTERN.fullmatch(text):
        value = Decimal(text.replace(",", ""))
        if comma_decimal and text.count(",") == 1 and "." not in text:
            return value, (Decimal(text.replace(",", ".")),), ()
        return value, (), ()
    if _INDIAN.fullmatch(text):
        return Decimal(text.replace(",", "")), (), ()
    if _CONTINENTAL.fullmatch(text):
        return Decimal(text.replace(".", "").replace(",", ".")), (), ()
    if _SWISS.fullmatch(text):
        return Decimal(text.replace("'", "").replace("’", "")), (), ()
    if _COMMA_DECIMAL.fullmatch(text):
        return Decimal(text.replace(",", ".")), (), ()
    if _POINTS_ONLY.fullmatch(text):  # "$80.000.00"
        whole, _, cents = text.rpartition(".")
        return Decimal(f"{whole.replace('.', '')}.{cents}"), (), ("irregular_digit_grouping",)
    if _CENTS_AFTER_COMMA.fullmatch(text):  # "$250,000,00"
        whole, _, cents = text.rpartition(",")
        return Decimal(f"{whole.replace(',', '')}.{cents}"), (), ("irregular_digit_grouping",)
    plain = text.replace(",", "")
    if _POINT.fullmatch(plain):
        return Decimal(plain), (), ("irregular_digit_grouping",)
    return None
