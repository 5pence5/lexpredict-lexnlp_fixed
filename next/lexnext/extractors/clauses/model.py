"""The clause model: a sparse linear classifier that needs only the standard library.

Each type has its own yes-or-no score, so a clause can be of several types or of
none. A score above zero leans towards yes. Scores are not probabilities.

The file is xz-compressed: one line of JSON, the phrases one per line, a blank
line, then arrays. For each phrase there is its rarity weight and a row of
(type, weight) pairs. Weights are whole numbers, multiplied by one scale per type.
"""

from __future__ import annotations

import json
import lzma
import math
import sys
from array import array
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
from typing import Final

from .features import phrases_of, words_of

FORMAT: Final = "clause-linear/1"


@dataclass(frozen=True, slots=True)
class Scored:
    """The scores of one text, and what is needed to explain them."""

    scores: tuple[float, ...]
    words: tuple[tuple[str, int, int], ...]
    counts: Counter[int]


class ClauseModel:
    """A loaded model. Safe to use from several threads."""

    def __init__(self, data: bytes) -> None:
        raw = lzma.decompress(data)
        header_end = raw.index(b"\n")
        header = json.loads(raw[:header_end])
        if header.get("format") != FORMAT:
            raise ValueError(f"the clause model is not in the {FORMAT!r} format")
        text_end = raw.index(b"\n\n", header_end)
        phrases = raw[header_end + 1 : text_end].decode("utf-8").split("\n")
        self.types: tuple[str, ...] = tuple(header["types"])
        self.name: str = header["name"]
        self._scales: list[float] = header["scales"]
        self._bias: list[float] = header["bias"]
        self._unseen: int = header["unseen"]
        self._index = {phrase: i for i, phrase in enumerate(phrases)}
        position = text_end + 2
        self._rarity, position = _read(raw, "H", len(phrases), position)
        lengths, position = _read(raw, "B", len(phrases), position)
        self._starts = array("I", [0])
        total = 0
        for length in lengths:
            total += length
            self._starts.append(total)
        self._which, position = _read(raw, "B", total, position)
        self._weights, position = _read(raw, "b", total, position)
        if position != len(raw):
            raise ValueError("the clause model file is damaged")

    @classmethod
    def bundled(cls) -> ClauseModel:
        """Load the model that comes with the package."""
        return cls(files(__package__).joinpath("clauses.model.xz").read_bytes())

    def score(self, text: str, start: int = 0, end: int | None = None) -> Scored:
        """Return a score for every type."""
        words = words_of(text, start, end)
        index = self._index
        counts: Counter[int] = Counter()
        for phrase, _, _ in phrases_of([word for word, _, _ in words]):
            found = index.get(phrase)
            if found is not None:
                counts[found] += 1
        totals = [0.0] * len(self.types)
        square = 0.0
        starts, which, weights, rarity = self._starts, self._which, self._weights, self._rarity
        for feature, count in counts.items():
            value = (1.0 + math.log(count)) * rarity[feature]
            square += value * value
            for i in range(starts[feature], starts[feature + 1]):
                totals[which[i]] += value * weights[i]
        # Words the model never learned make every score weaker. Without this, a
        # text about something else is judged by the few words that it does know.
        square += self._unseen * len({word for word, _, _ in words if word not in index})
        length = math.sqrt(square) or 1.0
        return Scored(
            tuple(
                total / length * scale + bias
                for total, scale, bias in zip(totals, self._scales, self._bias, strict=True)
            ),
            tuple(words),
            counts,
        )

    def reasons(self, scored: Scored, kind: int, limit: int = 3) -> list[tuple[int, int]]:
        """Return where the phrases are that speak most for a type, without overlaps."""
        gains: list[tuple[float, int, int]] = []
        seen: set[int] = set()
        for phrase, first, last in phrases_of([word for word, _, _ in scored.words]):
            feature = self._index.get(phrase)
            if feature is None or feature in seen:
                continue
            seen.add(feature)
            for i in range(self._starts[feature], self._starts[feature + 1]):
                if self._which[i] == kind and self._weights[i] > 0:
                    value = (1.0 + math.log(scored.counts[feature])) * self._rarity[feature]
                    gains.append((-value * self._weights[i], first, last))
        spans: list[tuple[int, int]] = []
        for _, first, last in sorted(gains):
            start, end = scored.words[first][1], scored.words[last][2]
            if all(end <= s or e <= start for s, e in spans):
                spans.append((start, end))
                if len(spans) == limit:
                    break
        return sorted(spans)


def _read(raw: bytes, code: str, count: int, position: int) -> tuple[array[int], int]:
    values: array[int] = array(code)
    end = position + count * values.itemsize
    values.frombytes(raw[position:end])
    if len(values) != count:
        raise ValueError("the clause model file is damaged")
    if sys.byteorder == "big":
        values.byteswap()
    return values, end
