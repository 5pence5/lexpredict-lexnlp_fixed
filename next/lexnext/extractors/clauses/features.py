"""Turns clause text into the features the linear model scores."""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Iterator
from typing import Final

_WORD: Final = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)?|[0-9]+")
_LONGEST: Final = 400
_OPENING: Final = 20


def words_of(text: str, start: int = 0, end: int | None = None) -> list[tuple[str, int, int]]:
    """Return the words the model sees and where they are.

    Words are in lower case and every number is ``0``. Only the first 400 count.
    """
    found: list[tuple[str, int, int]] = []
    for match in _WORD.finditer(text, start, len(text) if end is None else end):
        word = match[0]
        shape = "0" if word[0].isdigit() else word.lower().replace("\u2019", "'")
        found.append((shape, match.start(), match.end()))
        if len(found) == _LONGEST:
            break
    return found


def phrases_of(words: list[str]) -> Iterator[tuple[str, int, int]]:
    """Yield every feature with the first and last word it covers.

    Features are runs of one to three words, and separately the words and pairs
    that open the clause, marked with ``^``.
    """
    pairs = [f"{a} {b}" for a, b in itertools.pairwise(words)]
    for i, word in enumerate(words):
        yield word, i, i
        if i < _OPENING:
            yield f"^{word}", i, i
    for i, pair in enumerate(pairs):
        yield pair, i, i + 1
        if i < _OPENING - 1:
            yield f"^{pair}", i, i + 1
    for i, (pair, word) in enumerate(zip(pairs, words[2:], strict=False)):
        yield f"{pair} {word}", i, i + 2


def phrases(words: list[str]) -> list[str]:
    """Return the features alone, in the order of :func:`phrases_of`. Much faster."""
    pairs = [f"{a} {b}" for a, b in itertools.pairwise(words)]
    found = [phrase for word in words[:_OPENING] for phrase in (word, f"^{word}")]
    found += words[_OPENING:]
    found += [phrase for pair in pairs[: _OPENING - 1] for phrase in (pair, f"^{pair}")]
    found += pairs[_OPENING - 1 :]
    found += [f"{pair} {word}" for pair, word in zip(pairs, words[2:], strict=False)]
    return found


def features_of(text: str) -> Counter[str]:
    """Count the features of a text."""
    return Counter(phrase for phrase, _, _ in phrases_of([w for w, _, _ in words_of(text)]))
