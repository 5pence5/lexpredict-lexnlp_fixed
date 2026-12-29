"""A small neural network beside the word model. It is optional and does not come with the package.

The network reads each clause once. The average of what it says about the words
of the clause, or of one sentence, goes through a small second network that gives
one score for each type. That score is then joined with the word model's. The
word model also says which words speak for a type.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from importlib import import_module
from importlib.resources import files
from pathlib import Path
from typing import Any, Final, final

from lexnext import LazyResource, Registry, Span
from lexnext.models import LocalModel, ModelFileError, Tokens, open_model, read_manifest

from .confidence import add_confidence
from .extractor import (
    SHORTEST_IN_SENTENCE,
    ClauseExtractor,
    ClauseValue,
    Limits,
    Scores,
    sentences_of,
)
from .model import Reading, Scored
from .segment import Clause
from .taxonomy import TYPES

VERSION: Final = "2.0.0"
SHARE: Final = 0.6
"""How much the network counts. The rest is the word model."""
SCALE: Final = (4.4, 1.6)
"""Puts the word model's scores on the scale of the network: times, plus."""
LIMITS: Final = Limits(whole=-1.0, sentence=2.5, heading=0.8, needs=False)


@dataclass(frozen=True, slots=True)
class _Text:
    """A clause with single spaces, as in training, and its sentences in it."""

    text: str
    sentences: tuple[tuple[Span, int, int], ...]
    """Where each is in the document, and in ``text``."""


@final
class ClauseNetwork:
    """The network in a model folder. Safe to use from several threads."""

    def __init__(self, folder: str | Path, *, expected_fingerprint: str | None = None) -> None:
        self._model: Final[LocalModel] = open_model(
            folder, expected_fingerprint=expected_fingerprint
        )
        self.types: Final = tuple(self._model.manifest.labels.get("types", ()))
        if not self.types or not {"encoder", "types", "tokenizer"} <= {*self._model.manifest.files}:
            raise ModelFileError(f"{Path(folder)} does not hold a clause model")
        if sorted(self.types) != sorted(TYPES):
            raise ModelFileError(f"{Path(folder)} knows other clause types than this version")
        self._numpy: Final[Any] = import_module("numpy")  # open_model has checked that it is there

    def read(self, texts: Sequence[_Text]) -> list[list[tuple[float, ...]]]:
        """Return the scores of each text, then of its sentences."""
        pieces: list[list[Tokens]] = [[] for _ in texts]
        for piece in self._model.tokenize([text.text for text in texts]):
            pieces[piece.text].append(piece)
        return self._model.map(self._scores, list(zip(texts, pieces, strict=True)))

    def _scores(self, item: tuple[_Text, list[Tokens]]) -> list[tuple[float, ...]]:
        text, pieces = item
        hidden = [self._model.run("encoder", ids=[piece.ids])[0][0] for piece in pieces]
        spans = [span for piece in pieces for span in piece.spans]
        words = self._numpy.concatenate(hidden)
        rows = [words.mean(0)]
        # Sentences and tokens are in text order. Each chunk has empty spans for its markers.
        token = 0
        for _, start, end in text.sentences:
            inside = []
            while token < len(spans) and spans[token][0] < end:
                left, right = spans[token]
                if start <= left < right:
                    inside.append(token)
                token += 1
            rows.append(words[inside].mean(0) if inside else rows[0])
        found = self._model.run("types", means=self._numpy.stack(rows))[0]
        if found.shape != (len(rows), len(self.types)) or not self._numpy.isfinite(found).all():
            raise ModelFileError("types must give one finite score per row and clause type")
        return [tuple(row) for row in found.tolist()]


class NeuralClauseExtractor(ClauseExtractor):
    """Labels clauses like ``ClauseExtractor``, with a neural network beside the word model.

    Register it instead of ``ClauseExtractor``, or every clause is labelled twice.
    """

    limits = LIMITS

    def __init__(self, folder: str | Path) -> None:
        super().__init__()
        fingerprint = read_manifest(folder).fingerprint
        self.fingerprint: Final = fingerprint
        self.spec = replace(
            ClauseExtractor.spec,
            id="clauses.model",
            version=f"{VERSION}+{fingerprint[:8]}",
        )
        self._network = LazyResource(
            lambda: ClauseNetwork(folder, expected_fingerprint=fingerprint)
        )

    def load(self) -> None:
        """Load both models now instead of on first use."""
        super().load()
        self._network.get()

    def _read(self, text: str, clauses: list[Clause]) -> Iterator[Scores]:
        model, network = self._model.get(), self._network.get()
        texts = [_prepare(text, clause) for clause in clauses]
        order = [network.types.index(kind) for kind in model.types]
        for clause, prepared, rows in zip(clauses, texts, network.read(texts), strict=True):
            reading = Reading(model, text, clause.body, clause.end)
            scores = [[row[i] for i in order] for row in rows]
            inside = []
            for (span, _, _), new in zip(prepared.sentences, scores[1:], strict=True):
                part = reading.between(span.start, span.end)
                if len(part.words) >= SHORTEST_IN_SENTENCE:
                    inside.append((span, _blend(new, Scored(model.weigh(part), part))))
            yield Scores(_blend(scores[0], reading.score()), inside)


def _prepare(text: str, clause: Clause) -> _Text:
    """Write a clause with single spaces, and find its sentences in that."""
    sentences = list(sentences_of(text, clause.body, clause.end))
    parts = [" ".join(text[s.start : s.end].split()) for s in sentences]
    places, start = [], 0
    for sentence, part in zip(sentences, parts, strict=True):
        places.append((sentence, start, start + len(part)))
        start += len(part) + 1
    return _Text(" ".join(parts), tuple(places) if len(places) > 1 else ())


def _blend(scores: Sequence[float], words: Scored) -> Scored:
    """Join the scores of both models."""
    times, plus = SCALE
    return replace(
        words,
        scores=tuple(
            SHARE * new + (1 - SHARE) * (old * times + plus)
            for new, old in zip(scores, words.scores, strict=True)
        ),
    )


def register_with(registry: Registry, folder: str | Path) -> None:
    """Add the extractor to a registry that has no clause extractor yet.

    Confidence was measured for one model. With any other it stays empty.
    """
    extractor = NeuralClauseExtractor(folder)
    registry.add_value("clause.label", ClauseValue)
    registry.add(extractor)
    table = json.loads(files(__package__).joinpath("calibration_neural.json").read_text("utf-8"))
    if table["fingerprint"] == extractor.fingerprint:
        add_confidence(registry, table, extractor.spec.version)
