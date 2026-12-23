"""Money and number terms: what each amount is worth, what it is for, and how it is worked out.

Example:
    >>> from lexnext.extractors.money import analyse, money
    >>> found = analyse("Liability is capped at the greater of $1,000,000 and 10% of the Fees.")
    >>> cap = found.terms[0].term
    >>> cap.purpose, cap.is_cap
    ('liability', True)
    >>> str(cap.evaluate({"Fees": money(25_000_000, "USD")}))
    'USD 2,500,000.00'
"""

from __future__ import annotations

from .analysis import FoundSchedule, FoundTerm, MoneyAnalysis, MoneyTerm, analyse
from .expr import (
    CurrencyMismatchError,
    Expr,
    FormulaError,
    MissingInputError,
    Quantity,
    UnitMismatchError,
    evaluate,
    from_dict,
    money,
    percent,
    to_dict,
    to_text,
    variables,
)
from .read import Mention
from .schedule import Payment, PaymentSchedule

__all__ = [
    "CurrencyMismatchError",
    "Expr",
    "FormulaError",
    "FoundSchedule",
    "FoundTerm",
    "Mention",
    "MissingInputError",
    "MoneyAnalysis",
    "MoneyTerm",
    "Payment",
    "PaymentSchedule",
    "Quantity",
    "UnitMismatchError",
    "analyse",
    "evaluate",
    "from_dict",
    "money",
    "percent",
    "to_dict",
    "to_text",
    "variables",
]
