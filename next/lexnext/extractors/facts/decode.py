# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Turns the numbers a tagging model gives for each token into stretches of text.

Pure Python. Every layer has its own scores: "outside" first, then "start" and
"inside" for each of the layer's tags.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

type Range = tuple[int, int]
type Row = Sequence[float]

_NEVER: Final = -99.0
_AGAIN: Final = -1.0
"""Cost of starting a find right after another one, so that one find is not cut in two."""
_BEFORE: Final = " \n\r\t,;:.)]”\"'’"
_AFTER: Final = " \n\r\t,;:([“\"'‘"


@dataclass(frozen=True, slots=True)
class Stretch:
    """A run of tokens that belong together, and its place in the text."""

    start: int
    end: int
    first: int
    """The first and the last token."""
    last: int
    score: float
    """How sure the model is that this is a find, from 0 to 1. Not a measured confidence."""
    shares: tuple[float, ...]
    """How the score divides over the tags of the layer. They add up to 1."""


def softmax(row: Row) -> list[float]:
    """Turn raw scores into shares that add up to 1."""
    top = max(row)
    powers = [math.exp(x - top) for x in row]
    total = sum(powers)
    return [p / total for p in powers]


def best_path(rows: Sequence[Row]) -> list[int]:
    """Return the most likely tag of each token, where "inside" never comes first."""
    if not rows:
        return []
    size = len(rows[0])
    logs = [[math.log(max(p, 1e-9)) for p in row] for row in rows]
    # Before the text begins is the same as "outside".
    score = [x + (_NEVER if s and s % 2 == 0 else 0.0) for s, x in enumerate(logs[0])]
    back: list[list[int]] = []
    for row in logs[1:]:
        top = max(range(size), key=score.__getitem__)
        came, now = [], []
        for s in range(size):
            if s and s % 2 == 0:  # inside: only after its own start or inside
                source = s if score[s] > score[s - 1] else s - 1
                cost = 0.0
            elif s:
                source = 0 if score[0] >= score[top] + _AGAIN else top
                cost = 0.0 if source == 0 else _AGAIN
            else:
                source, cost = top, 0.0
            came.append(source)
            now.append(score[source] + cost + row[s])
        back.append(came)
        score = now
    state = max(range(size), key=score.__getitem__)
    path = [state]
    for came in reversed(back):
        state = came[state]
        path.append(state)
    return path[::-1]


def stretches(text: str, places: Sequence[Range], rows: Sequence[Row]) -> list[Stretch]:
    """Read one layer. ``rows`` are shares, as ``softmax`` gives them."""
    runs: list[list[int]] = []
    before = 0
    for i, state in enumerate(best_path(rows)):
        if state % 2 == 1:
            runs.append([i, i])
        elif state and before:
            runs[-1][1] = i
        before = state
    found = (_stretch(text, places, rows, first, last) for first, last in runs)
    return [one for one in found if one is not None]


def _stretch(
    text: str, places: Sequence[Range], rows: Sequence[Row], first: int, last: int
) -> Stretch | None:
    place = _whole_words(text, places[first][0], places[last][1])
    if place is None:
        return None
    part = rows[first : last + 1]
    sure = sum(1 - row[0] for row in part)
    tags = (len(part[0]) - 1) // 2
    by_tag = [sum(row[1 + 2 * t] + row[2 + 2 * t] for row in part) for t in range(tags)]
    return Stretch(*place, first, last, sure / len(part), tuple(x / (sure or 1.0) for x in by_tag))


def _whole_words(text: str, start: int, end: int) -> Range | None:
    """Tokens can end inside a word. Widen to the word, then drop loose punctuation."""
    if start >= end:
        return None
    while start > 0 and text[start - 1].isalnum() and text[start].isalnum():
        start -= 1
    while end < len(text) and text[end].isalnum() and text[end - 1].isalnum():
        end += 1
    while start < end and (text[start] in _BEFORE or text[start].isspace()):
        start += 1
    while end > start and (text[end - 1] in _AFTER or text[end - 1].isspace()):
        end -= 1
    return (start, end) if start < end else None


@dataclass(slots=True)
class Form:
    """One way in which the text writes a party, over all its uses."""

    text: str
    uses: int
    start: int
    end: int
    score: float
    vector: list[float]


_NOT_A_NAME: Final = re.compile(
    r"(?:the )?(?:party|parties)|it|they|both|(?:we|us) both|their|its|"
    r"(?:either|each|other|any) party|insert|witness|and|of|the|[\W\d_]*",
    re.IGNORECASE,
)
_JOIN_WRITTEN_ALIKE: Final = 6.0


def key(name: str) -> str:
    """Return a name without case, punctuation or a leading "the"."""
    return " ".join(re.sub(r"\W+", " ", name.lower().removeprefix("the ")).split())


def forms(
    text: str, found: Sequence[tuple[Stretch, Sequence[float]]], *, keep: float, alone: float
) -> list[Form]:
    """Gather equal wordings. A wording the model marks only now and then is dropped."""
    flat = " ".join(text.split()).lower()
    groups: dict[str, list[tuple[str, Stretch, Sequence[float]]]] = {}
    for one, vector in found:
        name = " ".join(text[one.start : one.end].split())
        if len(name) > 1 and not _NOT_A_NAME.fullmatch(name):
            groups.setdefault(key(name) or name, []).append((name, one, vector))
    out = []
    for uses in groups.values():
        name = uses[0][0]
        written = len(re.findall(rf"(?<!\w){re.escape(name.lower())}(?!\w)", flat))
        total = max(written, len(uses))
        enters = sum(one.score * one.shares[0] for _, one, _ in uses) / total
        other = sum(one.score * (1 - one.shares[0]) for _, one, _ in uses) / total
        if enters < keep or enters < other or (len(uses) == 1 and enters < alone):
            continue
        middle = [sum(column) for column in zip(*(vector for *_, vector in uses), strict=True)]
        first = min((one for _, one, _ in uses), key=lambda one: one.start)
        out.append(Form(name, len(uses), first.start, first.end, enters, _unit(middle)))
    return out


def _unit(vector: Sequence[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]


def same_party(found: Sequence[Form], scale: float, shift: float) -> list[list[Form]]:
    """Join the wordings that mean one party, the surest pair first."""
    groups = [[form] for form in found]
    alike: Mapping[tuple[int, int], float] = {
        (id(a), id(b)): _alike(a, b, scale, shift) for a in found for b in found if a is not b
    }

    def score(a: list[Form], b: list[Form]) -> float:
        pairs = [alike[id(x), id(y)] for x in a for y in b]
        return sum(pairs) / len(pairs)

    while len(groups) > 1:
        best, i, k = max(
            (score(groups[i], groups[k]), i, k) for i in range(len(groups)) for k in range(i)
        )
        if best < 0:
            break
        groups[k] += groups.pop(i)
    return sorted(groups, key=lambda group: min(form.start for form in group))


def _alike(a: Form, b: Form, scale: float, shift: float) -> float:
    score = sum(x * y for x, y in zip(a.vector, b.vector, strict=True)) * scale + shift
    short, long = sorted((a.text.lower(), b.text.lower()), key=len)
    inside = re.search(rf"(?<!\w){re.escape(short)}(?!\w)", long)
    if inside or key(short).rstrip("s") == key(long).rstrip("s"):
        score += _JOIN_WRITTEN_ALIKE
    return score
