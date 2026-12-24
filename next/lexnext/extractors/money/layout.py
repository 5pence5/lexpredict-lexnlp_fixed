"""What the two table readers share: how a table names its currency and its scale."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

__all__ = [
    "CODES",
    "FIGURE",
    "HEADING_UNIT",
    "LONGEST_LINE",
    "NOT_MONEY",
    "NUMBER",
    "PRICED",
    "SCALE_WORDS",
    "SENTENCE",
    "UNIT",
    "Cell",
    "heading_unit",
    "scale_of",
]

CODES = {"$": None, "us$": "USD", "usd": "USD", "£": "GBP", "gbp": "GBP", "€": "EUR", "eur": "EUR"}
CODES |= {"¥": "JPY", "jpy": "JPY", "cad": "CAD", "c$": "CAD", "aud": "AUD", "a$": "AUD"}
CODES |= {"chf": "CHF", "rmb": "CNY", "inr": "INR", "₹": "INR", "hk$": "HKD", "s$": "SGD"}
CODES |= {
    "pence": "GBP",
    "cents": None,
    "dollars": None,
    "pounds": "GBP",
    "euros": "EUR",
    "euro": "EUR",
}
UNIT = r"US\$|C\$|A\$|HK\$|S\$|[$£€¥₹]|\b(?:USD|GBP|EUR|JPY|CAD|AUD|CHF|RMB|INR)\b"
_WORDS = r"\b(?:dollars|pounds|euros?)\b"
NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+"
_SCALE = {"thousand": 3, "million": 6, "billion": 9}
_NOUGHTS = r"['\u2019]?000s?\b"  # "£'000"
_SHORT_SCALE = rf"(?:{_NOUGHTS}|(?:thousand|million|billion)s?\b|mm?\b|k\b)"
SCALE_WORDS = re.compile(
    rf"\bin[ \t]+(?:(?:{UNIT}|US|U\.S\.)[ \t]*)?(?P<scale>thousand|million|billion)s?\b"
    rf"|(?:{UNIT})[ \t]*(?P<short>{_SHORT_SCALE})",
    re.IGNORECASE,
)
HEADING_UNIT = re.compile(
    rf"\((?:(?:in|all figures in|amounts in)[ \t]+)?(?P<inside>{UNIT})[ \t]*(?:{_SHORT_SCALE})?\)"
    rf"|(?P<short>{UNIT})[ \t]*{_SHORT_SCALE}"
    rf"|(?P<open>{UNIT})(?=[\s:)]|$)(?![ \t]*[\d(.])"
    r"|\bin[ \t]+(?:(?:thousands|millions|billions)[ \t]+of[ \t]+)?(?:U\.?S\.?[ \t]+)?"
    rf"(?P<word>{_WORDS})"
    r"|\bin[ \t]+(?P<minor>pence|cents)\b"
    r"|\((?:in[ \t]+)?(?P<hundredth>pence|cents)\b[^()]{0,30}\)"
    r"|(?P<share>\((?:%|percent|per cent)[^()]{0,40}\))",
    re.IGNORECASE,
)
NOT_MONEY = re.compile(
    r"\b(?:quantity|qty|units?|number|no\.|shares?|hours?|days?|months?|year|percent(?:age)?|rate|"
    r"volume|sq|square|feet|weight|headcount|item)\b|%|#",
    re.IGNORECASE,
)
FIGURE = re.compile(
    rf"\(?(?P<sign>{UNIT})?[ \t]*\(?(?P<number>{NUMBER})\)?[*\u2020\u2021]*"
    r"(?P<rest>[ \t]*(?:$|/(?!\d)|\(|(?:per|each|a|an|p\.a\.|pcm|plus|\+)(?![^\W\d_])).*)?$",
    re.IGNORECASE,
)
PRICED = re.compile(
    r"\b(?:prices?|fees?|costs?|amounts?|charges?|rents?|payments?|salary|premiums?|budget|"
    r"deposits?|instal?lments?|sums?|grants?|funding)\b",
    re.IGNORECASE,
)
SENTENCE = re.compile(
    r"\b(?:shall|will|must|(?-i:may)|is|are|was|were|has|have|agrees?)\b", re.IGNORECASE
)
LONGEST_LINE = 400


@dataclass(frozen=True, slots=True)
class Cell:
    """A figure in a table that is money because of what the table says elsewhere.

    ``value`` is ``None`` when the figure already has its currency beside it and only ``scale``,
    from "in thousands", is new.
    """

    start: int
    end: int
    value: Decimal | None
    code: str | None
    """The ISO code, or ``None`` for a bare "$"."""
    scale: int = 0
    form: str = "money"  # or "percent"


def scale_of(caption: str) -> int:
    """Return the power of ten that "in thousands" or "£m" stands for, or 0."""
    if (unit := HEADING_UNIT.search(caption)) and (unit["hundredth"] or unit["minor"]):
        return -2
    found = SCALE_WORDS.search(caption)
    if not found:
        return 0
    word = (found["scale"] or found["short"]).lower().rstrip("s")
    return _SCALE.get(word) or (6 if word in {"m", "mm"} else 3)


def heading_unit(mark: re.Match[str]) -> str:
    """Return the currency sign, code or name that :data:`HEADING_UNIT` found."""
    kinds = ("inside", "short", "open", "word", "minor", "hundredth")
    return next(mark[kind] for kind in kinds if mark[kind]).lower()
