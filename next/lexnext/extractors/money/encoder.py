"""What an amount is for, by a small language model that you supply.

It reads the words around each amount and replaces the opinion of the linear model in
:mod:`.purpose`. No model comes with the package. See the README for what it needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import exp, isfinite
from pathlib import Path
from typing import Final, Protocol, final

from lexnext.models import LocalModel, ModelFileError, find_model, open_model

from .setting import headings, title

__all__ = ["MODEL_NAME", "NamedReader", "PurposeEncoder"]

MODEL_NAME: Final = "money-purpose"
_NETWORK: Final = "encoder"
_HEADS: Final = ("start", "amount", "all")
"""One output for each view of the passage: its first token, the amount, and every token."""

# The model was trained on passages cut in exactly this way.
_CHARS_BEFORE, _CHARS_AFTER = 900, 350
_BEFORE, _INSIDE, _AFTER = 150, 30, 60
_TITLE, _HEADING, _LEAD = 32, 14, 45  # the most tokens of each line from further up
_CONTEXT: Final = "context"
"""A model that lists this among its labels also reads the title, the headings and the lead-in."""


class NamedReader(Protocol):
    """Anything that says what amounts are for, with a version to put on the results."""

    @property
    def version(self) -> str:
        """What gave the answers."""
        ...

    def __call__(self, text: str, amounts: Sequence[tuple[int, int]]) -> list[tuple[str, float]]:
        """Return a purpose and its probability for each amount."""
        ...


@final
class PurposeEncoder:
    """Says what amounts are for, using a model folder made with ``lexnext.models``."""

    def __init__(self, folder: str | Path | None = None, *, threads: int | None = None) -> None:
        """Open ``folder``, or the folder ``money-purpose`` inside ``LEXNEXT_MODELS``."""
        self.model: Final[LocalModel] = open_model(find_model(MODEL_NAME, folder), threads=threads)
        manifest = self.model.manifest
        self._reads_context: Final = _CONTEXT in manifest.labels
        self.labels: Final = tuple(manifest.labels.get("purpose", ()))
        if manifest.id != MODEL_NAME or not self.labels or _NETWORK not in manifest.files:
            raise ModelFileError(f"{self.model.folder} is not a {MODEL_NAME} model")
        if len(set(self.labels)) != len(self.labels):
            raise ModelFileError("The model lists the same purpose twice")

    @property
    def version(self) -> str:
        """The version of the model, with the start of its fingerprint."""
        manifest = self.model.manifest
        return f"{manifest.version}.{manifest.fingerprint[:8]}"

    def __call__(self, text: str, amounts: Sequence[tuple[int, int]]) -> list[tuple[str, float]]:
        """Return a purpose and its probability for each amount, given by its place in ``text``."""
        return [
            max(zip(self.labels, chances, strict=True), key=lambda pair: pair[1])
            for chances in self.chances(text, amounts)
        ]

    def chances(self, text: str, amounts: Sequence[tuple[int, int]]) -> list[tuple[float, ...]]:
        """Return the probability of every label, in the order of ``labels``, for each amount."""
        if not amounts:
            return []
        opening = title(text) if self._reads_context else ""
        pieces: list[str] = []
        above: list[list[str]] = []  # for each amount: title, headings, lead-in
        for start, end in amounts:
            before = " ".join(text[max(0, start - _CHARS_BEFORE) : start].split())
            inside, after = text[start:end], text[end : end + _CHARS_AFTER]
            if self._reads_context:
                inside, after = " ".join(inside.split()), " " + " ".join(after.split())
                above.append(_above(text, start, opening, before))
            pieces += (before, f" >>{inside}<<", after)
        lines = list(dict.fromkeys(line for group in above for line in group if line))
        first: dict[int, tuple[int, ...]] = {}
        for piece in self.model.tokenize([*pieces, *lines]):
            first.setdefault(piece.text, piece.ids)
        place = {line: len(pieces) + n for n, line in enumerate(lines)}
        passages = []
        for k in range(0, len(pieces), 3):
            begin, close = first[k][0], first[k][-1]
            told: list[int] = []
            if above:
                name, *heads, lead = (
                    first[place[line]][1:-1] if line else () for line in above[k // 3]
                )
                told = [*name[:_TITLE], close]
                for heading in heads:
                    told += (*heading[:_HEADING], close)
                if lead:
                    told += (*lead[-_LEAD:], close)
            left, middle, right = (first[k + n][1:-1] for n in range(3))
            left, middle, right = left[-_BEFORE:], middle[:_INSIDE], right[:_AFTER]
            ids = (begin, *told, *left, *middle, *right, close)
            amount = 1 + len(told) + len(left)
            passages.append((ids, amount, amount + len(middle)))
        return self.model.map(self._decide, passages)

    def _decide(self, passage: tuple[tuple[int, ...], int, int]) -> tuple[float, ...]:
        ids, begin, end = passage
        outputs = self.model.run(_NETWORK, ids=[ids])[-len(_HEADS) :]
        if len(outputs) != len(_HEADS):
            raise ModelFileError("The purpose model must score all three views")
        start, amount, everything = outputs
        views = (start[0][:1], amount[0][begin:end], everything[0])
        means = [_mean(view) for view in views]
        if any(len(row) != len(self.labels) or not all(map(isfinite, row)) for row in means):
            raise ModelFileError("Each view must give one finite score per purpose")
        scores = [sum(parts) for parts in zip(*means, strict=True)]
        top = max(scores)
        powers = [exp(score - top) for score in scores]
        total = sum(powers)
        return tuple(power / total for power in powers)


def _mean(rows: Sequence[Sequence[float]]) -> list[float]:
    return [float(sum(column)) / len(rows) for column in zip(*rows, strict=True)]


def _above(text: str, start: int, opening: str, before: str) -> list[str]:
    """Return the title, the headings and the lead-in of an amount. The last may be empty."""
    found, lead = headings(text, start)
    near = " ".join(before.split()[-90:])
    return [opening, *found, "" if lead[-40:] in near else lead]
