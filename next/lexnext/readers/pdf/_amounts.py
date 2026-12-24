"""Mends amounts that a bad scan broke, where only one reading makes sense.

On a fax, a comma looks like a full stop and "$" looks like "S". An amount with
two decimal points cannot exist, so "$31.218.60" must be "$31,218.60". What could
be right as it stands, such as "$1.125", is left alone.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from .ocr import OcrWord

_GROUPED: Final = re.compile(
    r"(?P<before>[(\[\"']*(?:US|A|C|NZ|HK)?)(?P<sign>[$£€S]?)"
    r"(?P<whole>\d{1,3}(?:[.,]\d{3})+)(?P<rest>[.,]\d{2})?(?P<after>[^\w.,]*[.,;:]?[^\w.,]*)"
)
_SMALL: Final = re.compile(r"[(\[\"']*S\d{1,3}\.\d{2}[)\]\"';:,.]*")
_SIGNS: Final = "$£€"


def mend(words: Sequence[OcrWord]) -> list[OcrWord]:
    """Return the words of a page with broken amounts mended."""
    dollars = sum("$" in w.text for w in words)
    out: list[OcrWord] = []
    for word in words:
        text = mended(word.text)
        if dollars > 1 and _SMALL.fullmatch(text):
            text = text.replace("S", "$", 1)
        out.append(word if text == word.text else replace(word, text=text))
    return out


def mended(text: str) -> str:
    """Return an amount with its sign and marks put right, or the text as it is."""
    found = _GROUPED.fullmatch(text)
    if not found:
        return text
    before, sign, whole, rest, after = found.groups(default="")
    marks = re.findall(r"[.,]", whole)
    if sign == "S":
        if "," not in marks and not rest:  # "S1.234" may be a section
            return text
        sign = "$"
    if len(set(marks)) > 1 or rest[:1] == marks[0]:
        whole = whole.replace(".", ",")
        rest = rest.replace(",", ".")
    if not sign:  # "4.123.12" may be a clause number
        return text
    return before + sign + whole + rest + after
