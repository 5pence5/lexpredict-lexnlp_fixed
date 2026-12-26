# SPDX-License-Identifier: MIT
"""A small trained model that reads each clause with the question, on this machine."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Final, final

from lexnext.models import LocalModel, ModelFileError, find_model, open_model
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
        manifest = self._model.manifest
        labels = manifest.labels.get("score")
        if not {"encoder", "head"} <= manifest.files.keys() or labels != ("needed",):
            raise ModelFileError("This is not a model for clause search")
        self._limit: Final = min(LONGEST, manifest.max_tokens)

    def __repr__(self) -> str:
        return f"LocalRanker({self._model.manifest.id} {self._model.manifest.version})"

    @property
    def fingerprint(self) -> str:
        """Changes whenever the model does. Keep it with stored results."""
        return self._model.manifest.fingerprint

    def scores(self, question: str, passages: Sequence[str]) -> list[float]:
        """Return one score for each passage. Only their order and distance mean something."""
        if len(passages) == 0:
            return []
        distinct = dict.fromkeys(passages)
        first, *rest = self._model.first_ids([question, *distinct])
        asked = _prefix(first, min(_QUESTION, self._limit - 2))
        # Each text has a start and an end mark. A pair uses just one start mark.
        room = self._limit - len(asked) + 1
        pairs = {
            text: (*asked, *_prefix(tokens, room)[1:])
            for text, tokens in zip(distinct, rest, strict=True)
        }
        # Different passages can have the same first tokens. Read each pair once.
        unique = dict.fromkeys(pairs.values())
        values = dict(zip(unique, self._model.map(self._score, unique), strict=True))
        return [values[pairs[text]] for text in passages]

    def _score(self, pair: tuple[int, ...]) -> float:
        encoded = self._model.run("encoder", ids=[pair])
        if (
            len(encoded) != 1
            or encoded[0].ndim != 3
            or encoded[0].shape[:2] != (1, len(pair))
            or not encoded[0].shape[2]
        ):
            raise ModelFileError("the clause search encoder must return one vector per token")
        outputs = self._model.run("head", first=encoded[0][:, 0])
        if len(outputs) != 1 or outputs[0].shape != (1, 1) or not math.isfinite(outputs[0][0, 0]):
            raise ModelFileError("the clause search head must return one finite score per pair")
        return float(outputs[0][0, 0])


def _prefix(ids: tuple[int, ...], limit: int) -> tuple[int, ...]:
    """Keep the beginning and the end mark, as in training."""
    if len(ids) < 2:
        raise ModelFileError("the clause search tokenizer must add start and end marks")
    return ids if len(ids) <= limit else (*ids[: limit - 1], ids[-1])
