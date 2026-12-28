# SPDX-License-Identifier: MIT
"""An optional small model that finds the terms and references that the rules miss.

The rules find a term by its quotation marks or by set words. The model was
trained on contracts whose quotation marks had been taken away, so it goes by
the sentence instead. It only says where terms and references are. The rules
still work out what a term means and which clause a reference points at.

No model comes with the package. ``lexnext.models`` says what one needs. Without
one, everything else here works as before.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, Protocol

from lexnext.models import ModelFileError, open_model

from .model import Range

type SightingKind = Literal["term", "reference", "outside"]

KINDS: tuple[SightingKind, ...] = ("term", "reference", "outside")
WINDOW = 510
"""How many tokens the model reads at once. It was trained on such pieces."""
STEP = 380
FLOOR = 0.15
"""A span scored lower is not reported at all."""


@dataclass(frozen=True, slots=True)
class Sighting:
    """A defined term or a reference that the model sees.

    ``outside`` is a reference to a law or to another document.
    """

    start: int
    end: int
    kind: SightingKind
    score: float


class Reader(Protocol):
    """Anything that can point out the defined terms and references of a text."""

    def read(self, text: str) -> list[Sighting]:
        """Return the sightings in text order."""


@dataclass(frozen=True, slots=True)
class Settings:
    """When to believe the model. Chosen on contracts that were not used for training."""

    add: float = 0.85
    """A term or reference that the rules missed is added from this score on."""
    keep: float = 0.2
    """A term without quotation marks that only the rules found is dropped below this score."""


class OnnxReader:
    """Runs the trained model from its folder, which ``lexnext.models`` checks first."""

    def __init__(
        self,
        folder: str | Path,
        threads: int | None = None,
        *,
        expected_fingerprint: str | None = None,
    ) -> None:
        self._model = open_model(folder, threads=threads, expected_fingerprint=expected_fingerprint)

    def read(self, text: str) -> list[Sighting]:
        """Return every term and reference that the model considers possible."""
        pieces = self._model.tokenize([text])
        # Each piece has the model's own mark at either end.
        ids = [i for piece in pieces for i in piece.ids[1:-1]]
        spans = [s for piece in pieces for s in piece.spans[1:-1]]
        if not ids:
            return []
        scores = self._scores(ids, pieces[0].ids[0], pieces[0].ids[-1])
        return sorted(_spans(spans, scores), key=lambda s: (s.start, s.end))

    def _scores(self, ids: list[int], first: int, last: int) -> Any:
        """Score every token, in the window where it stands furthest from an edge."""
        np = import_module("numpy")
        starts = range(0, max(1, len(ids) - WINDOW + STEP), STEP)

        def score(at: int) -> Any:
            window = [first, *ids[at : at + WINDOW], last]
            scores = self._model.run("tagger", ids=[window])[0]
            if (
                scores.shape != (1, len(window), 1 + 2 * len(KINDS))
                or not np.isfinite(scores).all()
            ):
                raise ModelFileError("tagger must give seven finite scores per token")
            return scores[0, 1:-1]

        found = self._model.map(score, starts)
        if len(found) == 1:
            return found[0]
        # Each window keeps the nearer half of the overlap. Copy the scores only once.
        half = (WINDOW - STEP) // 2
        middle = [row[half : half + STEP] for row in found[1:-1]]
        return np.concatenate([found[0][: half + STEP], *middle, found[-1][half:]])


def _spans(places: Sequence[Range], scores: Any) -> Iterator[Sighting]:
    """Join tokens to spans. The scores are outside, then first and inner for each kind."""
    starts = scores[:, 1::2].argmax(axis=1).tolist()
    i = 0
    while i < len(places):
        k = starts[i]
        inner = scores[:, 2 + 2 * k]
        head = float(scores[i, 1 + 2 * k])
        if head < FLOOR or head < 0.6 * inner[i]:
            i += 1
            continue
        end = i + 1
        while end < len(places) and (
            inner[end] > 0.4
            # a line break inside "clause 4.1"
            or (_blank(places[end]) and end + 1 < len(places) and inner[end + 1] > 0.4)
        ):
            end += 1
        solid = [place for place in places[i:end] if not _blank(place)]
        if solid:
            mean = (head + float(inner[i + 1 : end].sum())) / (end - i)
            yield Sighting(solid[0][0], solid[-1][1], KINDS[k], min(head, mean))
        i = end


def _blank(place: Range) -> bool:
    """Whether a token is only white space."""
    return place[0] >= place[1]


def touching(sightings: Sequence[Sighting], start: int, end: int) -> list[Sighting]:
    """Return the sightings that share a character with the range."""
    return [s for s in sightings if s.start < end and s.end > start]
