"""Recognize the same printed decimal numbers in the outline and in cross-references."""

from __future__ import annotations

import re
from typing import Final

DECIMAL: Final = re.compile(
    r"(?<![\w.,$\u00a3\u20ac/:#+-])(?P<id>\d{1,4}(?:\.\d{1,4}){0,5})(?P<dot>\.?)(?P<close>\)?)"
    r"(?:(?<=[.\d])(?<!(?<!\.)[\s(]\d)(?<!(?<!\.)[\s(]\d\d)(?=[A-Z][A-Za-z]{2})"
    r"|(?![\w%/,:-]|\.\d))"
)


def looks_dated(number: tuple[int, ...]) -> bool:
    """Recognize a printed month or day such as 1.2026 or 2026.01.31."""
    if len(number) not in {2, 3}:
        return False
    if 1500 <= number[0] <= 2199:
        return 1 <= number[1] <= 12 and (len(number) == 2 or 1 <= number[2] <= 31)
    if 1500 <= number[-1] <= 2199:
        return 1 <= min(number[:-1]) <= 12 and max(number[:-1]) <= 31
    return False


def starts_count(number: tuple[int, ...], printed: str, *, named: bool, followed: bool) -> bool:
    """Accept a late start in a contract excerpt only with evidence of a sequence.

    An explicit Section label, or a following number, suffices for low numbers.
    Higher numbers often identify years, page headers or statutes. Once the
    count is under way, its successors can pass 999 or even look like years.
    """
    if number[0] <= 40:
        return named or followed
    if not followed:
        return False
    if named:
        return True
    if 1500 <= number[0] <= 2199:
        return False
    return len(number) > 1 or printed.endswith((".", ")"))
