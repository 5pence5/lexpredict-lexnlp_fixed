"""How likely it is that something in a scan was read wrongly.

The OCR engine rates each letter, but its ratings are not probabilities. The
table here turns the worst rating of a word into the share of such words that
were wrong. It was measured on 67 pages of contracts that were printed, made to
look like poor scans and bad faxes, read, and compared with the originals: 21,700
words, 1,550 of them with digits. Words with and without digits came out alike.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import Final

from lexnext.core.document import Document

_RATINGS: Final = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995)
_WRONG: Final = (0.63, 0.38, 0.27, 0.19, 0.12, 0.06, 0.04, 0.004)
DOUBTFUL: Final = 0.19
"""From this risk on, a word gets the annotation ``reading.doubtful``."""


def checked_rating(rating: float) -> float:
    """Keep OCR scores in the range the error table was measured on."""
    if isinstance(rating, bool) or not 0 <= rating <= 1:
        raise ValueError("OCR confidence must be between 0 and 1")
    return float(rating)


def word_risk(rating: float) -> float:
    """Return the chance that a word is wrong, given the rating of its worst letter."""
    return _WRONG[bisect_right(_RATINGS, checked_rating(rating))]


def reading_risk(document: Document, start: int, end: int) -> float | None:
    """Return the chance that some of ``document.text[start:end]`` was read wrongly.

    Use it to lower the confidence of what was found in that text:
    ``confidence * (1 - risk)``. It says nothing about words that were missed.

    Returns:
        A number from 0 to 1, or ``None`` if none of the text comes from OCR.
    """
    right = None
    for origin in document.origins_of(start, end):
        rating = dict(origin.attributes).get("confidence")
        if isinstance(rating, int | float):
            right = (1.0 if right is None else right) * (1 - word_risk(rating))
    return None if right is None else round(1 - right, 3)
