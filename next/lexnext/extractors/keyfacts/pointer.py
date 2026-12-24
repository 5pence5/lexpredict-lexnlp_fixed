# SPDX-License-Identifier: MIT
"""A small model that points at the sentence that says when a contract ends.

Two networks work in turn. ``words`` is a table with one weight for each phrase.
It scores every sentence, which takes little time. ``encoder`` then reads the
likeliest sentences with the words around them, and ``points`` gives each a score,
to which the first score is added. Above zero, the sentence more likely states the end than not.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Final, final
from zlib import crc32

from lexnext import Span
from lexnext.models import LocalModel, ModelFileError, open_model

BUCKETS: Final = 1 << 18
LIKELY: Final = 14
"""How many sentences the encoder reads, besides those that the rules chose."""
_WORD: Final = re.compile(r"\w+|[^\w\s]")
_DIGIT: Final = re.compile(r"\d")
_LONGEST: Final = 1200
_BEFORE: Final = 150


@dataclass(frozen=True, slots=True)
class Pointed:
    """A sentence, and how much it looks like the one that states the end."""

    span: Span
    score: float


def phrases(text: str, before: str, place: float) -> list[int]:
    """Return the numbers of the phrases in a sentence and at the end of the one before it.

    ``place`` is how far into the contract the sentence starts, from 0 to 1.
    """
    names = _words(text[:_LONGEST])
    earlier = _words(before[-_BEFORE:])
    found = {" ".join(names[i : i + n]) for n in (1, 2, 3) for i in range(len(names) - n + 1)}
    found |= {
        "< " + " ".join(earlier[i : i + n]) for n in (1, 2) for i in range(len(earlier) - n + 1)
    }
    if place < 0.1:
        found.add("@ start")
    if place > 0.8:
        found.add("@ end")
    if len(text) > 500:
        found.add("@ long")
    return sorted({crc32(phrase.encode()) % BUCKETS for phrase in found})


def _words(text: str) -> list[str]:
    return _WORD.findall(_DIGIT.sub("0", text.lower()))


def single_spaced(text: str) -> str:
    """Return a text with one space wherever it has white space."""
    return " ".join(text.split())


def windows(
    text: str,
    spans: Sequence[Span],
    tokens: Callable[[str], list[int]],
    marks: tuple[int, int],
) -> Iterator[tuple[list[int], int, int]]:
    """Yield each sentence with the words around it as tokens, and its place in them.

    ``marks`` are the model's own tokens for the start of a text and the end of a part.
    """
    opening, closing = marks
    title = tokens(text[:300])[:16]
    for s in spans:
        before = tokens(text[max(0, s.start - 250) : s.start])[-28:]
        own = tokens(text[s.start : s.end][:1500])
        if len(own) > 130:
            own = own[:100] + own[-30:]
        after = tokens(text[s.end : s.end + 120])[:14]
        head = [opening, *title, closing, *before, closing]
        yield [*head, *own, closing, *after], len(head), len(head) + len(own)


@final
class EndPointer:
    """The model in a folder. Safe to use from several threads."""

    def __init__(self, folder: str | Path, *, expected_fingerprint: str | None = None) -> None:
        self._model: Final[LocalModel] = open_model(
            folder, expected_fingerprint=expected_fingerprint
        )
        if not {"words", "encoder", "points", "tokenizer"} <= {*self._model.manifest.files}:
            raise ModelFileError(f"{Path(folder)} does not hold a model for contract ends")
        self._numpy: Final[Any] = import_module("numpy")  # open_model has checked that it is there
        opening, *_, closing = self._model.tokenize([""])[0].ids
        self._marks: Final = (opening, closing)

    def point(
        self, text: str, sentences: Sequence[Span], also: Collection[int] = ()
    ) -> list[Pointed]:
        """Return the likeliest sentences with their scores, best first.

        ``also`` has the places in ``sentences`` of those to score in any case.
        """
        if not sentences:
            return []
        first = self._first(text, sentences)
        order = sorted(range(len(sentences)), key=lambda i: (-first[i], i))
        chosen = sorted({*order[:LIKELY], *also})
        spans = [sentences[i] for i in chosen]
        rows = list(windows(text, spans, self._tokens, self._marks))
        means = self._numpy.stack(self._model.map(self._read, rows))
        scores = self._model.run("points", means=means)[0].reshape(-1).tolist()
        found = [
            Pointed(sentences[i], score + first[i]) for i, score in zip(chosen, scores, strict=True)
        ]
        return sorted(found, key=lambda p: (-p.score, p.span.start))

    def _first(self, text: str, sentences: Sequence[Span]) -> list[float]:
        out = []
        before = ""
        for s in sentences:
            words = single_spaced(text[s.start : s.end])
            ids = phrases(words, before, s.start / len(text))
            out.append(float(self._model.run("words", ids=ids)[0]) / max(1, len(ids)) ** 0.5)
            before = words
        return out

    def _tokens(self, text: str) -> list[int]:
        pieces = self._model.tokenize([single_spaced(text)])
        return [i for piece in pieces for i in piece.ids[1:-1]]

    def _read(self, item: tuple[list[int], int, int]) -> Any:
        ids, start, end = item
        hidden = self._model.run("encoder", ids=[ids])[0][0]
        own = hidden[start:end].mean(0) if end > start else hidden[0]
        return self._numpy.concatenate([hidden[0], own])
