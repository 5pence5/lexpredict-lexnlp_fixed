"""Score the obligations extractor against the labelled contract passages.

Run ``python -m scripts.score_obligations dev`` while tuning. The ``test`` half
is for one confirmation at the end: print totals only and never tune on it.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lexnext.extractors.obligations import Norm, extract
from lexnext.extractors.obligations.plugin import KINDS

DATA = Path(__file__).parent.parent / "tests/extractors/obligations/data/contracts.jsonl"
LISTS = {
    "counterparties": "counterparties",
    "conditions": "conditions",
    "exceptions": "exceptions",
    "timing": "timing",
}
_LEAD = re.compile(r"^(?:the|a|an|each of|both|each|by|either|any|no|neither|such)\s+", re.I)

type Range = tuple[int, int]


@dataclass(frozen=True)
class Score:
    """Hits against what was labelled and what was found."""

    hits: int
    gold: int
    found: int

    @property
    def precision(self) -> float:
        """The share of what was found that is right."""
        return self.hits / self.found if self.found else 0.0

    @property
    def recall(self) -> float:
        """The share of what is there that was found."""
        return self.hits / self.gold if self.gold else 0.0

    @property
    def f1(self) -> float:
        """The harmonic mean of the two."""
        return 2 * self.hits / (self.gold + self.found) if self.gold + self.found else 0.0


def _touch(a: Range, b: Range) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0])


def _iou(a: Range, b: Range) -> float:
    shared = min(a[1], b[1]) - max(a[0], b[0])
    return max(0, shared) / (max(a[1], b[1]) - min(a[0], b[0]))


def _plain(text: str, r: Range) -> str:
    return _LEAD.sub("", " ".join(text[r[0] : r[1]].split()).strip(" ,.").lower())


def _found(n: Norm) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kind": KINDS[n.kind],
        "trigger": (n.trigger.start, n.trigger.end),
        "verb": (n.verb.start, n.verb.end),
        "action": (n.action.start, n.action.end),
        "actor": (n.bearer.start, n.bearer.end) if n.bearer else None,
    }
    for name in LISTS:
        row[name] = [(s.start, s.end) for s in getattr(n, name)]
    return row


def _pairs(gold: list[dict[str, Any]], found: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Pair norms one to one, best overlap first."""
    options = []
    for i, g in enumerate(gold):
        start = g["action"][0]
        for j, f in enumerate(found):
            trigger = _touch(g["trigger"], f["trigger"])
            verb = _touch(g["verb"], f["verb"]) or _touch((start, start + 12), f["verb"])
            action = _iou(g["action"], f["action"])
            if (trigger and (verb or action > 0.3)) or (verb and action > 0.5):
                options.append((2 * trigger + 2 * verb + action, i, j))
    used_g: set[int] = set()
    used_f: set[int] = set()
    out = []
    for _, i, j in sorted(options, reverse=True):
        if i not in used_g and j not in used_f:
            used_g.add(i)
            used_f.add(j)
            out.append((i, j))
    return out


def _same(text: str, a: Range | None, b: Range | None) -> bool:
    if a is None or b is None:
        return a is b
    return _plain(text, a) == _plain(text, b) or _iou(a, b) > 0.5


def score(split: str) -> dict[str, Score]:
    """Scores for one half of the labels, ``dev`` or ``test``."""
    c: Counter[str] = Counter()
    for line in DATA.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["split"] != split:
            continue
        text, gold = row["text"], row["norms"]
        found = [_found(n) for n in extract(text).norms]
        c["gold"] += len(gold)
        c["found"] += len(found)
        for i, j in _pairs(gold, found):
            g, f = gold[i], found[j]
            kind = g["kind"] == f["kind"]
            actor = _same(text, g["actor"], f["actor"])
            c["find"] += 1
            c["find and kind"] += kind
            c["kind and actor"] += kind and actor
            c["kind, actor and action"] += kind and actor and _iou(g["action"], f["action"]) >= 0.5
            for name in LISTS:
                c[f"{name} gold"] += len(g[name])
                c[f"{name} found"] += len(f[name])
                left = list(f[name])
                for a in g[name]:
                    hit = next(
                        (
                            b
                            for b in left
                            if _iou(a, b) >= 0.5
                            or (name == "counterparties" and _plain(text, a) == _plain(text, b))
                        ),
                        None,
                    )
                    if hit is not None:
                        left.remove(hit)
                        c[f"{name} hits"] += 1
    whole = ("find", "find and kind", "kind and actor", "kind, actor and action")
    out = {name: Score(c[name], c["gold"], c["found"]) for name in whole}
    for name in LISTS:
        out[name] = Score(c[f"{name} hits"], c[f"{name} gold"], c[f"{name} found"])
    return out


if __name__ == "__main__":
    for title, s in score(sys.argv[1] if len(sys.argv) > 1 else "dev").items():
        print(
            f"{title:24} P {s.precision:.3f}  R {s.recall:.3f}  F1 {s.f1:.3f}  ({s.gold} labelled)"
        )
