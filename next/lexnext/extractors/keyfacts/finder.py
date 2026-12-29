# SPDX-License-Identifier: MIT
"""A small model that marks which sentences state each of the rules that apply to a whole contract.

It reads the contract once, in windows, and gives every sentence or list item one score for each
kind. Above zero, the sentence more likely states such a rule than not.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, final

from lexnext import Span
from lexnext.models import LocalModel, ModelFileError, open_model

MODEL_NAME: Final = "contract-rules"
_LONGEST_UNIT: Final = 1100
_MOST_TOKENS: Final = 300
_WINDOW: Final = 512

_CUT: Final = re.compile(
    r"(?<=[.;:?!])[\"\u201d\u2019)]*\s+(?=[\"\u201c\u2018(]*[A-Z0-9(])|\n\s*\n\s*"
    r"|\n(?=[^\S\n]*(?:\(?[a-zA-Z0-9]{1,4}[.)]|\d+(?:\.\d+)+)\s)"
)
_SHORT_FORM: Final = re.compile(
    r"(?:\b(?:No|Inc|Ltd|Co|Corp|Mr|Mrs|Ms|Dr|St|Sec|Art|vs?|e\.g|i\.e|U\.S|L\.P|N\.A|[A-Z])\."
    r"|^\s*\(?[\divxA-Za-z]{1,5}[.)]|\d+\.)[\"\u201d\u2019)]*$"
)


def units(text: str) -> list[Span]:
    """Cut a contract into sentences and list items, as the model learned them."""
    found: list[Span] = []
    start = 0
    for cut in [*_CUT.finditer(text), None]:
        end = cut.start() if cut else len(text)
        if (
            cut
            and "\n" not in cut[0]
            and (end - start < 25 or _SHORT_FORM.search(text[max(start, end - 12) : end]))
        ):
            continue
        while end - start > _LONGEST_UNIT:
            low, high = start + 500, start + 1000
            at = max(text.rfind(",", low, high), text.rfind("\n", low, high))
            at = at + 1 if at > 0 else (text.rfind(" ", low, high) + 1 or high)
            found += _trimmed(text, start, at)
            start = at
        found += _trimmed(text, start, end)
        start = cut.end() if cut else end
    return found


def _trimmed(text: str, start: int, end: int) -> list[Span]:
    words = text[start:end]
    first = start + len(words) - len(words.lstrip())
    return [Span(first, start + len(words.rstrip()))] if words.strip() else []


@final
class RuleFinder:
    """The model in a folder. Safe to use from several threads."""

    def __init__(self, folder: str | Path, *, expected_fingerprint: str | None = None) -> None:
        self._model: Final[LocalModel] = open_model(
            folder, expected_fingerprint=expected_fingerprint
        )
        manifest = self._model.manifest
        self.kinds: Final = tuple(manifest.labels.get("kinds", ()))
        if not self.kinds or not {"encoder", "tokenizer"} <= {*manifest.files}:
            raise ModelFileError(f"{Path(folder)} does not hold a model for contract rules")
        opening, *_, closing = self._model.tokenize([""])[0].ids
        self._marks: Final = (opening, closing)

    def scores(self, text: str, spans: Sequence[Span]) -> list[dict[str, float]]:
        """Return the score of every kind for each of ``spans``, which come from :func:`units`."""
        ids: list[int] = []
        places: list[tuple[int, int]] = []
        for words in self._tokens([" ".join(text[s.start : s.end].split()) for s in spans]):
            places.append((len(ids), len(ids) + len(words)))
            ids += words
        opening, closing = self._marks
        windows = list(_windows(places))
        rows = [
            ([opening, *ids[places[a][0] : places[b - 1][1]], closing], a, b) for a, b in windows
        ]
        read = self._model.map(lambda row: self._read(row, places), rows)
        out: list[dict[str, float]] = [{} for _ in spans]
        deepest = [-1] * len(spans)
        for (a, b), values in zip(windows, read, strict=True):
            for n in range(a, b):
                depth = min(n - a if a else 99, b - 1 - n if b < len(spans) else 99)
                if depth > deepest[n]:
                    deepest[n] = depth
                    out[n] = dict(zip(self.kinds, values[n - a], strict=True))
        return out

    def _tokens(self, texts: Sequence[str]) -> list[list[int]]:
        return [[*ids[1:-1]][:_MOST_TOKENS] or [0] for ids in self._model.first_ids(texts)]

    def _read(self, row: tuple[list[int], int, int], places: list[tuple[int, int]]) -> Any:
        ids, a, b = row
        opens, every = (found[0] for found in self._model.run("encoder", ids=[ids])[-2:])
        offset = places[a][0] - 1
        return [
            (opens[s - offset] + every[s - offset : e - offset].mean(0)).tolist()
            for s, e in places[a:b]
        ]


def _windows(places: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return windows of whole units that overlap by about half."""
    out: list[tuple[int, int]] = []
    first = 0
    while first < len(places):
        last = first
        while last < len(places) and places[last][1] - places[first][0] <= _WINDOW - 2:
            last += 1
        last = max(last, first + 1)
        out.append((first, last))
        if last >= len(places):
            break
        following = first + 1
        while following < last and places[following][0] - places[first][0] < _WINDOW // 2:
            following += 1
        first = following
    return out
