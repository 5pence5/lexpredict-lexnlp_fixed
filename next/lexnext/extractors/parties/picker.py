# SPDX-License-Identifier: MIT
"""A small learned reader that picks the parties when the rules are on thin ice.

The rules read company contracts well. In grants, terms of use, leases and agreements
between public bodies they often miss. There, this picker looks at every name in the
contract (``candidates.py``) and gives each a chance of being a party, with a few hundred
small decision trees. The weights are in ``picker.json``. It needs no download and no
other package, and takes some hundredths of a second.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any, Final

from .candidates import FEATURES, Candidate, find_candidates, key_of
from .introduction import Draft, clean, kind_of
from .joining import join
from .names import has_form
from .records import Alias
from .roles import is_role, only_role

# A leaf is a number. A branch is (figure, limit, tree when at most the limit, other tree).
type Tree = float | tuple[int, float, Tree, Tree]

_OFFICE: Final = re.compile(
    r"(?i)^(?:the\s+)?(?:governments?|republic|state|commonwealth|city|county|town|office"
    r"|department|board|bureau|commissioner|comptroller|secretary)\s+(?:of|for)\s+(?:the\s+)?"
)
# The picker learned from whole contracts. It is no use on a shorter excerpt.
_SHORTEST: Final = 1500
_SMALL_WORDS: Final = frozenset({"of", "the", "and", "for"})


@dataclass(frozen=True, slots=True)
class Weights:
    """The trees, and the chances from which a name is taken."""

    trees: tuple[Tree, ...]
    take: float
    """Any name with at least this chance is a party."""
    least: float
    """The first two names need only this, since a contract has two sides."""


def _tree(data: Any) -> Tree:
    if isinstance(data, list):
        return (data[0], data[1], _tree(data[2]), _tree(data[3]))
    return float(data)


def read_weights(data: dict[str, Any]) -> Weights:
    """Return the weights that ``tools/parties/train_picker.py`` wrote."""
    if tuple(data["features"]) != FEATURES:
        raise ValueError("the party picker's weights were made for other figures: train it again")
    return Weights(tuple(map(_tree, data["trees"])), data["take"], data["least"])


@cache
def _weights() -> Weights:
    file = files(__package__).joinpath("picker.json")
    return read_weights(json.loads(file.read_text(encoding="utf-8")))


def chance(weights: Weights, row: Sequence[float]) -> float:
    """Return how likely it is that a candidate with these figures is a party."""
    total = 0.0
    for tree in weights.trees:
        node = tree
        while isinstance(node, tuple):
            node = node[2] if row[node[0]] <= node[1] else node[3]
        total += node
    return 1 / (1 + math.exp(-total))


def _initials(name: str) -> str:
    words = re.findall(r"[A-Za-z]+", name)
    return "".join(w[0] for w in words if w.lower() not in _SMALL_WORDS).lower()


def _same_party(a: Candidate, b: Candidate) -> bool:
    """Tell whether two names can't both be parties, as one is part or label of the other."""
    core = key_of(_OFFICE.sub("", a.name))
    if len(core) > 3 and core == key_of(_OFFICE.sub("", b.name)):
        return True
    if a.key.startswith(b.key) or b.key.startswith(a.key):
        return True
    if (a.label_key and a.label_key in (b.key, b.label_key)) or (
        b.label_key and b.label_key == a.key
    ):
        return True
    if a.start < b.end and b.start < a.end:
        return True
    if min(len(a.key), len(b.key)) > 4 and (a.key in b.key or b.key in a.key):
        return True
    first, second = _initials(a.name), _initials(b.name)
    return (len(first) > 1 and first == b.key) or (len(second) > 1 and second == a.key)


def choose(
    candidates: Sequence[Candidate], chances: Sequence[float], take: float, least: float
) -> list[tuple[Candidate, float]]:
    """Take the likeliest names, and never two for one party."""
    out: list[tuple[Candidate, float]] = []
    for i in sorted(range(len(candidates)), key=lambda i: (-chances[i], i)):
        if chances[i] < take and (len(out) >= 2 or chances[i] < least):
            break
        if not any(_same_party(candidates[i], c) for c, _ in out):
            out.append((candidates[i], chances[i]))
    return out


def _draft(candidate: Candidate, sure: float) -> Draft:
    name: str | None = clean(candidate.name)
    aliases: list[Alias] = []
    if name and (only_role(name) or name[0].islower()):
        role = name.lower() not in {"you", "we", "us", "i"}
        aliases.append(Alias(name, candidate.start, candidate.end, role))
        name = None
    if candidate.label_span and (label := clean(candidate.label)) not in {
        name,
        *(a.text for a in aliases),
    }:
        aliases.append(Alias(label, *candidate.label_span, is_role(label)))
    return Draft(
        name,
        candidate.start,
        candidate.end,
        kind=kind_of(name, described=False) if name else "other",
        aliases=aliases,
        source="model",
        score=round(6 * sure, 1),
        sure=True,
    )


def _is_clear(drafts: list[Draft]) -> bool:
    """Tell whether the rules read an opening in full, so that their list is the better one."""
    labelled = len(drafts) > 1 and all(d.aliases for d in drafts)
    return labelled or sum(has_form(d.name) for d in drafts if d.name) > 1


def pick(text: str, drafts: list[Draft], weights: Weights | None = None) -> list[Draft]:
    """Return the parties: the rules' own list, or a better one from the picker."""
    if len(text) < _SHORTEST or _is_clear(drafts):
        return drafts
    weights = weights or _weights()
    candidates = find_candidates(text, drafts)
    chances = [chance(weights, c.row()) for c in candidates]
    chosen = choose(candidates, chances, weights.take, weights.least)
    if not chosen:
        return drafts
    return join([_draft(c, p) for c, p in chosen], drafts)
