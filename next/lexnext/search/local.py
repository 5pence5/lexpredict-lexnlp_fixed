# SPDX-License-Identifier: MIT
"""A small trained model that reads each clause with the question, on this machine."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Final, final

from lexnext.models import LocalModel, find_model, open_model
from lexnext.models.runtime import FOLDER_VARIABLE

NAME: Final = "clause-search"
LONGEST: Final = 320
"""Tokens in a question and a passage together, as in training. What is over is not read."""
_QUESTION: Final = 96
_OURS: Final = Path(__file__).with_name("model")


@final
class LocalRanker:
    """Scores passages with the model that comes with the package, or the one in ``folder``.

    A folder ``clause-search`` in the folder that ``LEXNEXT_MODELS`` gives goes before
    the package's own. Needs ``onnxruntime``, ``numpy`` and ``tokenizers``, and raises
    ``ModelUnavailableError`` if one is missing.
    """

    def __init__(self, folder: str | Path | None = None, *, threads: int | None = None) -> None:
        root = os.environ.get(FOLDER_VARIABLE)
        if folder is None and not (root and (Path(root) / NAME).is_dir()):
            folder = _OURS
        self._model: Final[LocalModel] = open_model(find_model(NAME, folder), threads=threads)

    def __repr__(self) -> str:
        return f"LocalRanker({self._model.manifest.id} {self._model.manifest.version})"

    @property
    def fingerprint(self) -> str:
        """Changes whenever the model does. Keep it with stored results."""
        return self._model.manifest.fingerprint

    def scores(self, question: str, passages: Sequence[str]) -> list[float]:
        """Return one score for each passage. Only their order and distance mean something."""
        asked = self._ids([question])[0]
        if len(asked) > _QUESTION:
            asked = (*asked[: _QUESTION - 1], asked[-1])

        def read(passage: tuple[int, ...]) -> float:
            # Each text comes with a start mark and an end mark; a pair has one start mark.
            rest = passage[1:]
            if len(asked) + len(rest) > LONGEST:
                rest = (*rest[: LONGEST - len(asked) - 1], rest[-1])
            hidden = self._model.run("encoder", ids=[[*asked, *rest]])[0]
            return float(self._model.run("head", first=hidden[:, 0])[0][0][0])

        return self._model.map(read, self._ids(passages))

    def _ids(self, texts: Sequence[str]) -> list[tuple[int, ...]]:
        """Return the tokens of each text. Of a text over the model's limit, the first part."""
        first: dict[int, tuple[int, ...]] = {}
        for piece in self._model.tokenize(texts):
            first.setdefault(piece.text, piece.ids)
        return [first[number] for number in range(len(texts))]
