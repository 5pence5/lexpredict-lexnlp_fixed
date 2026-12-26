"""Check the edges of a quoted amount against the money reader's currency names."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import cache
from typing import Final

_SPACE: Final = r"[^\S\r\n\f]"
_SIGN: Final = r"[-+\u2212]"
_SIGNED: Final = re.compile(rf"({_SIGN}|\b(?:negative|minus)\b){_SPACE}*$", re.IGNORECASE)
_RATE: Final = re.compile(r"\d[\d.,]*\s*(?:%|per\s?cent\b|bps\b)", re.IGNORECASE)
_INTRODUCES: Final = re.compile(
    r"\b(?:is|be|was|are|of|at|by|to|from|equals?|plus|and|or)\b$", re.IGNORECASE
)
_NUMBER: Final = re.compile(rf"{_SPACE}*(?:{_SIGN}{_SPACE}*)?(?:\({_SPACE}*)?\.?\d")
_TAIL: Final = re.compile(rf"{_SPACE}*\(?{_SPACE}*$")
_AMOUNT: Final = re.compile(r"\d[\d., \t\u00a0\u2009\u202f]*$")
_ABBREVIATED: Final = re.compile(rf"{_SPACE}+(?:k|m|b|tn|mln|mio|bln)\b(?!\))", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class _Units:
    before: re.Pattern[str]
    after: re.Pattern[str]
    dollar: re.Pattern[str]


@cache
def _units() -> _Units:
    # Checking an ordinary sentence should not load the money reader.
    from lexnext.extractors.money import currencies as c  # noqa: PLC0415

    def alternatives(words: set[str]) -> str:
        return "|".join(re.escape(word) for word in sorted(words, key=lambda x: (-len(x), x)))

    codes = (set(c.CURRENCIES) - c.WORD_LIKE_CODES) | set(c.ALIASES)
    code = f"(?:{alternatives(codes - c.COMMON_CODES)}|(?i:{alternatives(set(c.COMMON_CODES))}))"
    names = {
        " ".join(words)
        for words, currency in c.names_index().items()
        if currency in c.COMMON_CODES or currency.startswith("?")
    }
    # A single free-standing letter is often a list label, as in "A $100 fee".
    prefixes = {p for p in c.DOLLAR_PREFIXES if len(p) > 1 and p.isupper()}
    return _Units(
        re.compile(rf"(?<!\w){code}$"),
        re.compile(
            rf"(?:{code}|{alternatives(set(c.WORD_LIKE_CODES))}|(?i:{alternatives(names)}))\b"
        ),
        re.compile(rf"(?<!\w)(?:{alternatives(prefixes)})$"),
    )


def _symbol(char: str) -> bool:
    return bool(char) and unicodedata.category(char) == "Sc"


def _unit_before(words: str) -> bool:
    if not words:
        return False
    if _symbol(words[-1]):
        return True
    return (words[-1].isalpha() or words[-1] == ".") and bool(_units().before.search(words))


def _suffix(unit: str) -> bool:
    """Distinguish the currency of this amount from the start of the next one."""
    if not unit:
        return False
    if _symbol(unit[0]):
        return not _NUMBER.match(unit, 1)
    if unit[0].isalpha() and (name := _units().after.match(unit)):
        return not _NUMBER.match(unit, name.end())
    return False


def _signed(before: str, head: str) -> bool:
    """Distinguish a lone sign from subtraction, dash leaders and list markers."""
    sign = _SIGNED.search(before)
    if not sign:
        return False
    left = before[: sign.start()].rstrip(" \t\u00a0\u2009\u202f")
    if left[-1:].isdigit() or left.endswith(("%", "\u2030")):
        return False  # $5,250 minus $1,500
    if sign[1].casefold() not in {"-", "minus"} or sign.end(1) == len(before):
        return True
    if _unit_before(left):
        return not _RATE.match(head)  # a "$ -" table cell followed by a percentage
    # A label can introduce a figure ("Delivery fee - $5") or name an input
    # to a calculation ("selling price minus $4.25").
    if left.endswith(("\n", "\r", "-", ")", "]")):
        return False
    return not left[-1:].isalpha() or bool(_INTRODUCES.search(left))


def cut_before(before: str, head: str, *, number: bool) -> bool:
    """Check a sign, symbol or currency code just outside the quote."""
    if not before or not head:
        return False
    if number and _suffix(head):
        return True
    signed = _signed(before, head)
    if _NUMBER.match(head):
        prefix = _TAIL.sub("", before)
        if _unit_before(prefix) or signed:
            return True
    if _symbol(head[0]):
        if signed:
            return True
        if head[0] == "$" and _units().dollar.search(before.rstrip()):
            return True
    if signed and (fields := head.split(maxsplit=1)):
        code = fields[0]
        return _unit_before(code) and bool(_NUMBER.match(head[len(code) :]))
    return False


def cash_at_end(tail: str) -> bool:
    """Check for a number preceded by its own currency, as in USD 250,000."""
    number = _AMOUNT.search(tail)
    return number is not None and _unit_before(tail[: number.start()].rstrip())


def cut_after(tail: str, after: str, *, number: bool) -> bool:
    """Keep a currency together with its amount, in either order."""
    if not tail or not after:
        return False
    if _NUMBER.match(after) and _unit_before(tail):
        return True
    if not number:
        return False
    if _ABBREVIATED.match(after) and cash_at_end(tail):
        return True
    return _suffix(after.lstrip(" \t\u00a0\u2009\u202f"))
