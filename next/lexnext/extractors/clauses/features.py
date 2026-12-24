"""Turns clause text into the features the linear model scores."""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Iterator
from typing import Final

_WORD: Final = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)?|[0-9]+")
LONGEST: Final = 400
OPENING: Final = 20


def words_of(
    text: str, start: int = 0, end: int | None = None, limit: int | None = LONGEST
) -> list[tuple[str, int, int]]:
    """Return the words the model sees and where they are.

    Words are in lower case and every number is ``0``. Only the first 400 count.
    """
    matches = _WORD.finditer(text, start, len(text) if end is None else end)
    return [
        (
            "0" if (word := match[0])[0].isdigit() else word.lower().replace("\u2019", "'"),
            *match.span(),
        )
        for match in itertools.islice(matches, limit)
    ]


def phrases_of(words: list[str]) -> Iterator[tuple[str, int, int]]:
    """Yield every feature with the first and last word it covers.

    Features are runs of one to three words, and separately the words and pairs
    that open the clause, marked with ``^``.
    """
    pairs = [f"{a} {b}" for a, b in itertools.pairwise(words)]
    for i, word in enumerate(words):
        yield word, i, i
        if i < OPENING:
            yield f"^{word}", i, i
    for i, pair in enumerate(pairs):
        yield pair, i, i + 1
        if i < OPENING - 1:
            yield f"^{pair}", i, i + 1
    for i, (pair, word) in enumerate(zip(pairs, words[2:], strict=False)):
        yield f"{pair} {word}", i, i + 2


def place_of(index: int, words: int) -> tuple[int, int]:
    """Return the first and last word of a feature, from its place in :func:`phrases_of`."""
    length = 1
    while True:
        # The marked ones stand between the others. Runs of three have none.
        runs = max(words - length + 1, 0)
        marked = min(runs, OPENING - length + 1) if length < 3 else 0
        if index < runs + marked:
            first = index // 2 if index < 2 * marked else index - marked
            return first, first + length - 1
        index -= runs + marked
        length += 1


def features_of(text: str) -> Counter[str]:
    """Count the features of a text."""
    return Counter(phrase for phrase, _, _ in phrases_of([w for w, _, _ in words_of(text)]))
