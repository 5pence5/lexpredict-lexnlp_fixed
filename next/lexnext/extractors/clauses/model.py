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
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
from itertools import pairwise
from typing import Final

from .features import LONGEST, OPENING, place_of, words_of

FORMAT: Final = "clause-linear/1"

type Row = tuple[tuple[int, float], ...]


@dataclass(frozen=True, slots=True)
class Part:
    """What the model knows about a run of words."""

    words: list[tuple[str, int, int]]
    features: list[int | None]
    """What the model knows of :func:`phrases_of`, in the same order."""
    counts: Counter[int | None]
    unseen: int
    """How many different words the model never learned."""


@dataclass(frozen=True, slots=True)
class Scored:
    """The scores of one text, and what is needed to explain them."""

    scores: tuple[float, ...]
    part: Part


class Reading:
    """The words of a passage, looked up once for the passage and all its sentences."""

    __slots__ = ("_pairs", "_singles", "_starts", "_triples", "model", "text", "words")

    def __init__(self, model: ClauseModel, text: str, start: int = 0, end: int | None = None):
        self.model = model
        self.text = text
        self.words = words_of(text, start, end, None)
        self._starts = [first for _, first, _ in self.words]
        names = [word for word, _, _ in self.words]
        pairs = [f"{a} {b}" for a, b in pairwise(names)]
        known = model.index.get
        self._singles = [known(word) for word in names]
        self._pairs = [known(pair) for pair in pairs]
        self._triples = [
            known(f"{pair} {word}") for pair, word in zip(pairs, names[2:], strict=False)
        ]

    def score(self) -> Scored:
        """Score the whole passage."""
        part = self._part(0, len(self.words))
        return Scored(self.model.weigh(part), part)

    def between(self, start: int, end: int) -> Part:
        """Return a part of the passage, as if it stood alone."""
        words = self.words
        first = bisect_left(self._starts, start)
        last = bisect_left(self._starts, end, first)
        if (first and words[first - 1][2] > start) or (last > first and words[last - 1][2] > end):
            # The part begins or ends inside a word.
            alone = Reading(self.model, self.text, start, end)
            return alone._part(0, len(alone.words))
        return self._part(first, last)

    def _part(self, first: int, last: int) -> Part:
        last = min(last, first + LONGEST)
        words = self.words[first:last]
        singles = self._singles[first:last]
        pairs = self._pairs[first : max(first, last - 1)]
        known = self.model.index.get
        # The order is that of phrases_of. Sums of floats depend on it.
        features: list[int | None] = []
        opening = [word for word, _, _ in words[:OPENING]]
        for word, feature in zip(opening, singles, strict=False):
            features += (feature, known(f"^{word}"))
        features += singles[OPENING:]
        for a, b, feature in zip(opening, opening[1:], pairs, strict=False):
            features += (feature, known(f"^{a} {b}"))
        features += pairs[OPENING - 1 :]
        features += self._triples[first : max(first, last - 2)]
        unseen = {w for (w, _, _), known_as in zip(words, singles, strict=True) if known_as is None}
        counts = Counter(features)
        del counts[None]
        return Part(words, features, counts, len(unseen))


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
        self.index = {phrase: i for i, phrase in enumerate(phrases)}
        # Filled on first use. Two threads may both fill a row, with the same values.
        self._rows: list[Row | None] = [None] * len(phrases)
        position = text_end + 2
        self._rarity, position = _read(raw, "H", len(phrases), position)
        lengths, position = _read(raw, "B", len(phrases), position)
        self._starts = array("I", [0])
        total = 0
        for length in lengths:
            total += length
            self._starts.append(total)
        which, position = _read(raw, "B", total, position)
        self._which = which.tobytes()
        self._weights, position = _read(raw, "b", total, position)
        if position != len(raw):
            raise ValueError("the clause model file is damaged")

    @classmethod
    def bundled(cls) -> ClauseModel:
        """Load the model that comes with the package."""
        return cls(files(__package__).joinpath("clauses.model.xz").read_bytes())

    def score(self, text: str, start: int = 0, end: int | None = None) -> Scored:
        """Return a score for every type."""
        return Reading(self, text, start, end).score()

    def _row(self, feature: int) -> Row:
        """Return what a phrase that occurs once adds to each type."""
        row = self._rows[feature]
        if row is None:
            rarity = float(self._rarity[feature])
            between = slice(self._starts[feature], self._starts[feature + 1])
            gains = [rarity * weight for weight in self._weights[between]]
            row = tuple(zip(self._which[between], gains, strict=True))
            self._rows[feature] = row
        return row

    def weigh(self, part: Part) -> tuple[float, ...]:
        """Return a score for every type."""
        totals = [0.0] * len(self.types)
        square = 0.0
        rows, rarity = self._rows, self._rarity
        for feature, count in part.counts.items():
            if feature is None:
                continue
            if count == 1:
                rare = rarity[feature]
                square += rare * rare
                for kind, gain in rows[feature] or self._row(feature):
                    totals[kind] += gain
            else:
                value = (1.0 + math.log(count)) * rarity[feature]
                square += value * value
                between = slice(self._starts[feature], self._starts[feature + 1])
                for kind, weight in zip(self._which[between], self._weights[between], strict=True):
                    totals[kind] += value * weight
        # Words the model never learned make every score weaker. Without this, a
        # text about something else is judged by the few words that it does know.
        square += self._unseen * part.unseen
        length = math.sqrt(square) or 1.0
        return tuple(
            total / length * scale + bias
            for total, scale, bias in zip(totals, self._scales, self._bias, strict=True)
        )

    def leaning(self, scored: Scored, kind: int) -> float:
        """Return how much of what speaks for a type comes from its strongest word.

        A phrase counts for each of its words. 1.0 means that nothing speaks for the
        type without that word.
        """
        part = scored.part
        total, words = 0.0, dict[str, float]()
        seen: set[int] = set()
        for at, feature in enumerate(part.features):
            if feature is None or feature in seen:
                continue
            seen.add(feature)
            place = self._which.find(kind, self._starts[feature], self._starts[feature + 1])
            if place < 0 or self._weights[place] <= 0:
                continue
            value = (1.0 + math.log(part.counts[feature])) * self._rarity[feature]
            gain = value * self._weights[place]
            total += gain
            first, last = place_of(at, len(part.words))
            for word in {part.words[i][0] for i in range(first, last + 1)}:
                words[word] = words.get(word, 0.0) + gain
        return max(words.values()) / total if total else 0.0

    def reasons(self, scored: Scored, kind: int, limit: int = 3) -> list[tuple[int, int]]:
        """Return where the phrases are that speak most for a type, without overlaps."""
        gains: list[tuple[float, int, int]] = []
        part = scored.part
        for feature, count in part.counts.items():
            if feature is None:
                continue
            at = self._which.find(kind, self._starts[feature], self._starts[feature + 1])
            if at < 0:
                continue
            weight = self._weights[at]
            if weight > 0:
                value = (1.0 + math.log(count)) * self._rarity[feature]
                place = place_of(part.features.index(feature), len(part.words))
                gains.append((-value * weight, *place))
        spans: list[tuple[int, int]] = []
        for _, first, last in sorted(gains):
            start, end = part.words[first][1], part.words[last][2]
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
