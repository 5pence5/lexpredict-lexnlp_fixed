# SPDX-License-Identifier: MIT
"""Reading clause numbers: decimals, letters, roman numerals and number words."""

from __future__ import annotations

import re

_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_ROMAN_FORM = re.compile(r"(?=[ivxlc])(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")
_WORDS = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
NUMBER_WORDS = {word: n for n, word in enumerate(_WORDS, 1)}
NUMBER_WORDS.update({f"twenty-{word}": 20 + n for n, word in enumerate(_WORDS[:9], 1)})


def roman(text: str) -> int | None:
    """Value of a roman numeral up to 99, or ``None``."""
    low = text.lower()
    if not low or not _ROMAN_FORM.fullmatch(low):
        return None
    total = 0
    for here, after in zip(low, low[1:] + " ", strict=True):
        value = _ROMAN[here]
        total += -value if _ROMAN.get(after, 0) > value else value
    return total


def letters(text: str) -> int | None:
    """Value of a letter mark: a=1, z=26, aa=27, bb=28. ``None`` for anything else."""
    low = text.lower()
    if not low.isascii() or not low.isalpha() or len(set(low)) != 1 or len(low) > 3:
        return None
    return ord(low[0]) - 96 + 26 * (len(low) - 1)


def readings(mark: str) -> list[tuple[str, int]]:
    """Every ``(style, value)`` a bracketed mark can have.

    Styles are ``1``, ``a``, ``A``, ``i`` and ``I``. "(i)" is both the ninth
    letter and the first roman numeral, and only its neighbours can tell.
    """
    if mark.isdigit():
        return [("1", int(mark))]
    out = []
    upper = mark.isupper()
    if not upper and not mark.islower():
        return []
    if (value := letters(mark)) is not None:
        out.append(("A" if upper else "a", value))
    if (value := roman(mark)) is not None:
        out.append(("I" if upper else "i", value))
    return out


def number(text: str) -> tuple[int, ...] | None:
    """Read "5.01", "IV", "FIVE" or "5" as a tuple of integers."""
    text = text.strip().rstrip(".")
    if re.fullmatch(r"\d{1,4}(?:\.\d{1,4})*", text):
        parts = [int(part) for part in text.split(".")]
        return tuple(
            parts[:-1] if len(parts) > 1 and parts[-1] == 0 else parts
        )  # "7.0" heads clause 7
    if text.lower() in NUMBER_WORDS:
        return (NUMBER_WORDS[text.lower()],)
    if text.isupper() and (value := roman(text)) is not None:
        return (value,)
    if (m := re.fullmatch(r"([IVXL]+)((?:\.\d{1,3})+)", text)) and (
        value := roman(m[1])
    ) is not None:
        return (value, *(int(part) for part in m[2][1:].split(".")))
    return None


_REPEATED = re.compile(r"\((\d{1,2})\)")
_WORD_BEFORE = re.compile(
    r"(?<![\w-])(?:(?P<ten>[a-z]+ty)[- ]?)?(?P<unit>[a-z]+)?\s+$", re.IGNORECASE
)
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def repeats_a_word(text: str, start: int) -> bool:
    """Tell whether a number in brackets says the word before it again: "four (4) years"."""
    digits = _REPEATED.match(text, start)
    word = _WORD_BEFORE.search(text, max(0, start - 30), start) if digits else None
    if digits is None or word is None:
        return False
    ten, unit = (word["ten"] or "").lower(), (word["unit"] or "").lower()
    if (ten and ten not in _TENS) or not (ten or unit):
        return False
    ones = NUMBER_WORDS.get(unit) if unit else 0
    tens = 10 * (_TENS.index(ten) + 2) if ten else 0
    return ones is not None and tens + ones == int(digits[1])
