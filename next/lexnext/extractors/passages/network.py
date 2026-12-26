# SPDX-License-Identifier: MIT
"""Runs the network over a whole contract, and turns its marks into passages."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Final, final

from lexnext.models import LocalModel, ModelFileError, open_model

from .questions import NAMES

STEP: Final = 0.75
"""How far the next window starts, as a share of a window. The rest is read twice."""
EDGE: Final = 200
"""Tokens nearer than this to the edge of a window count less where two windows overlap."""
LOWEST: Final = 0.05
"""Tokens below this never belong to a passage."""
GAP: Final = 3
"""Marked tokens this near to each other are in one passage."""
FALL: Final = 0.33
"""A passage ends where the score falls below this share of its peak."""


@dataclass(frozen=True, slots=True)
class Passage:
    """Words that answer one question."""

    name: str
    start: int
    end: int
    score: float
    """The highest score of a token in it, from 0 to 1. Not a measured probability."""


@final
class PassageNetwork:
    """The network in a model folder. Safe to use from several threads.

    ``encoder`` turns tokens into ``hidden``, and ``marks`` turns that into one
    score from 0 to 1 for each token and question.
    """

    def __init__(
        self,
        folder: str | Path,
        threads: int | None = None,
        *,
        expected_fingerprint: str | None = None,
    ) -> None:
        self._model: Final[LocalModel] = open_model(
            folder, threads=threads, expected_fingerprint=expected_fingerprint
        )
        manifest = self._model.manifest
        self.names: Final = tuple(manifest.labels.get("marks", ()))
        required = {"encoder", "marks", "tokenizer"}
        if not required.issubset(manifest.files) or sorted(self.names) != sorted(NAMES):
            raise ModelFileError(f"{Path(folder)} does not hold a passage model for this version")
        self._size: Final = manifest.max_tokens - 2
        self._numpy: Final[Any] = import_module("numpy")  # open_model has checked that it is there

    def passages(self, text: str, names: Collection[str] = NAMES) -> list[Passage]:
        """Return the passages that answer the questions in ``names``, in text order."""
        columns = [i for i, name in enumerate(self.names) if name in names]
        if not columns:
            return []
        places, scores = self._scores(text, columns)
        found = [
            Passage(self.names[column], places[first][0], places[last][1], peak)
            for i, column in enumerate(columns)
            for first, last, peak in self._runs(scores[:, i])
        ]
        return sorted(found, key=lambda p: (p.start, p.end, p.name))

    def _scores(self, text: str, columns: list[int]) -> tuple[list[tuple[int, int]], Any]:
        """Return where each token is, and its score for each question.

        A window has a start mark and no end mark, as in training.
        """
        np = self._numpy
        pieces = self._model.tokenize([text])
        mark = pieces[0].ids[0]
        ids = [i for piece in pieces for i in piece.ids[1:-1]]
        places = [place for piece in pieces for place in piece.spans[1:-1]]
        windows = list(cut(len(ids), self._size))

        def read(window: tuple[int, int]) -> Any:
            start, end = window
            hidden = self._model.run("encoder", ids=[[mark, *ids[start:end]]])[0]
            marks = self._model.run("marks", hidden=hidden[0, 1:])[0]
            # Otherwise NumPy can spread one score over every token or every question.
            if marks.shape != (end - start, len(self.names)):
                raise ModelFileError("marks must give one score per token and question")
            if not (marks.min() >= 0 and marks.max() <= 1):
                raise ModelFileError("marks must give scores from 0 to 1")
            # Keep only the requested columns while combining windows over a long document.
            return marks if len(columns) == len(self.names) else marks[:, columns]

        total = np.zeros((len(ids), len(columns)))
        weight = np.zeros((len(ids), 1))
        for (start, end), marks in zip(windows, self._model.map(read, windows), strict=True):
            near = np.arange(1, end - start + 1)
            share = np.minimum(np.minimum(near, near[::-1]), EDGE)[:, None]
            total[start:end] += marks * share
            weight[start:end] += share
        total /= weight  # Every token belongs to at least one window.
        # White space between paragraphs is a token too, but no passage starts or ends with it.
        words = [i for i, (start, end) in enumerate(places) if start < end]
        if len(words) == len(places):
            return places, total
        return [places[i] for i in words], total[words]

    def _runs(self, scores: Any) -> Iterator[tuple[int, int, float]]:
        """Yield the first token, the last token and the peak of each passage."""
        np = self._numpy
        for run in _near(np, np.flatnonzero(scores >= LOWEST)):
            peak = scores[run].max()
            for part in _near(np, run[scores[run] >= FALL * peak]):
                yield int(part[0]), int(part[-1]), float(scores[part].max())


def _near(np: Any, tokens: Any) -> list[Any]:
    """Cut a row of token numbers where more than ``GAP`` are missing."""
    if not len(tokens):
        return []
    parts: list[Any] = np.split(tokens, np.flatnonzero(np.diff(tokens) > GAP) + 1)
    return parts


def cut(count: int, size: int) -> Iterator[tuple[int, int]]:
    """Yield windows of ``size`` tokens that cover all of them and overlap by a quarter."""
    start = 0
    while count:
        yield start, min(count, start + size)
        if start + size >= count:
            return
        start += max(1, int(size * STEP))
