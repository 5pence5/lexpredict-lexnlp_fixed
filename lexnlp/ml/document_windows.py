"""Building blocks that fix how much of a document a model reads.

A model trained on the start of a document gives poor answers when it is handed
the whole document. Keeping the rule inside the pipeline means that training and
prediction cannot disagree about it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from sklearn.base import BaseEstimator, TransformerMixin

_PADDING = re.compile(r"[\W_]+")
#: How far past the wanted length to look for words in a padded document.
_PADDING_ALLOWANCE = 10


class HeadText(TransformerMixin, BaseEstimator):
    """Keep the first ``characters`` characters of each document.

    Args:
        characters: How much to keep.
        words_only: First turn blank lines, rules and punctuation into single
            spaces. Many filings open with hundreds of blank lines, which would
            otherwise use up the space meant for the title.
    """

    def __init__(self, characters: int = 4000, words_only: bool = False) -> None:
        self.characters = characters
        self.words_only = words_only

    def fit(self, X: Iterable[str], y: object = None) -> HeadText:
        return self

    def transform(self, X: Iterable[str]) -> list[str]:
        if not self.words_only:
            return [text[: self.characters] for text in X]
        reach = self.characters * _PADDING_ALLOWANCE
        return [_PADDING.sub(" ", text[:reach]).strip()[: self.characters] for text in X]

    def __sklearn_is_fitted__(self) -> bool:
        return True


def text_windows(text: str, size: int = 4000, step: int = 3000) -> list[str]:
    """Split ``text`` into overlapping windows that together cover all of it."""
    if size <= 0 or not 0 < step <= size:
        raise ValueError(f"step must be between 1 and size, got size={size} step={step}")
    last_start = max(0, len(text) - size)
    starts = [*range(0, last_start, step), last_start]
    return [text[start : start + size] for start in starts]
