"""What an amount is for, by a small language model that you supply.

It reads the words around each amount and replaces the opinion of the linear model in
:mod:`.purpose`. No model comes with the package. See the README for what it needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import exp
from pathlib import Path
from typing import Final, final

from lexnext.models import LocalModel, ModelFileError, find_model, open_model

__all__ = ["MODEL_NAME", "PurposeEncoder"]

MODEL_NAME: Final = "money-purpose"
_NETWORK: Final = "encoder"
_HEADS: Final = ("start", "amount", "all")
"""One output for each view of the passage: its first token, the amount, and every token."""

# The model was trained on passages cut in exactly this way.
_CHARS_BEFORE, _CHARS_AFTER = 900, 350
_BEFORE, _INSIDE, _AFTER = 150, 30, 60


@final
class PurposeEncoder:
    """Says what amounts are for, using a model folder made with ``lexnext.models``."""

    def __init__(self, folder: str | Path | None = None, *, threads: int | None = None) -> None:
        """Open ``folder``, or the folder ``money-purpose`` inside ``LEXNEXT_MODELS``."""
        self.model: Final[LocalModel] = open_model(find_model(MODEL_NAME, folder), threads=threads)
        manifest = self.model.manifest
        self.labels: Final = tuple(manifest.labels.get("purpose", ()))
        if manifest.id != MODEL_NAME or not self.labels or _NETWORK not in manifest.files:
            raise ModelFileError(f"{self.model.folder} is not a {MODEL_NAME} model")

    @property
    def version(self) -> str:
        """The version of the model, with the start of its fingerprint."""
        manifest = self.model.manifest
        return f"{manifest.version}.{manifest.fingerprint[:8]}"

    def __call__(self, text: str, amounts: Sequence[tuple[int, int]]) -> list[tuple[str, float]]:
        """Return a purpose and its probability for each amount, given by its place in ``text``."""
        if not amounts:
            return []
        pieces: list[str] = []
        for start, end in amounts:
            pieces.append(" ".join(text[max(0, start - _CHARS_BEFORE) : start].split()))
            pieces.append(f" >>{text[start:end]}<<")
            pieces.append(text[end : end + _CHARS_AFTER])
        first: dict[int, tuple[int, ...]] = {}
        for piece in self.model.tokenize(pieces):
            first.setdefault(piece.text, piece.ids)
        passages = []
        for k in range(0, len(pieces), 3):
            opening, closing = first[k][0], first[k][-1]
            before, inside, after = (first[k + n][1:-1] for n in range(3))
            before, inside, after = before[-_BEFORE:], inside[:_INSIDE], after[:_AFTER]
            ids = (opening, *before, *inside, *after, closing)
            passages.append((ids, 1 + len(before), 1 + len(before) + len(inside)))
        return self.model.map(self._decide, passages)

    def _decide(self, passage: tuple[tuple[int, ...], int, int]) -> tuple[str, float]:
        ids, begin, end = passage
        start, amount, everything = self.model.run(_NETWORK, ids=[ids])[-len(_HEADS) :]
        views = (start[0][:1], amount[0][begin:end], everything[0])
        scores = [sum(parts) for parts in zip(*map(_mean, views), strict=True)]
        best = max(range(len(scores)), key=scores.__getitem__)
        return self.labels[best], 1 / sum(exp(score - scores[best]) for score in scores)


def _mean(rows: Sequence[Sequence[float]]) -> list[float]:
    return [float(sum(column)) / len(rows) for column in zip(*rows, strict=True)]
