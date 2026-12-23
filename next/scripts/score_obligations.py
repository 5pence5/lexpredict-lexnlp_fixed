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
LISTS = ("counterparties", "conditions", "exceptions", "timing")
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
    passive = n.action.text[:3].lower().strip() == "be"
    row: dict[str, Any] = {
        "kind": KINDS[n.kind],
        "trigger": (n.trigger.start, n.trigger.end),
        "verb": (n.verb.start, n.verb.end),
        # The labels start at the main verb, and leave out "be".
        "action": (max(n.action.start, n.verb.start) if passive else n.action.start, n.action.end),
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


type Row = dict[str, Any]
"""One norm: ``kind``, the ranges ``trigger``, ``verb``, ``action`` and ``actor``, and the lists."""
WHOLE = ("find", "find and kind", "kind and actor", "kind, actor and action")


def predict(text: str) -> list[Row]:
    """Run the extractor and return its norms in the shape of the labels."""
    return [_found(n) for n in extract(text).norms]


def load(split: str) -> list[Row]:
    """Read the labelled passages of one half, ``dev`` or ``test``."""
    rows = (json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines())
    return [row for row in rows if row["split"] == split]


def count(text: str, gold: list[Row], found: list[Row]) -> dict[str, Score]:
    """Compare one document's predictions with its labels: labelled, predicted and correct."""
    hits: Counter[str] = Counter()
    listed: Counter[str] = Counter()
    given: Counter[str] = Counter()
    for i, j in _pairs(gold, found):
        g, f = gold[i], found[j]
        kind = g["kind"] == f["kind"]
        actor = kind and _same(text, g["actor"], f["actor"])
        hits["find"] += 1
        hits["find and kind"] += kind
        hits["kind and actor"] += actor
        hits["kind, actor and action"] += actor and _iou(g["action"], f["action"]) >= 0.5
        for name in LISTS:
            listed[name] += len(g[name])
            given[name] += len(f[name])
            left = list(f[name])
            for a in g[name]:
                hit = next((b for b in left if _part_matches(name, text, a, b)), None)
                if hit is not None:
                    left.remove(hit)
                    hits[name] += 1
    out = {name: Score(hits[name], len(gold), len(found)) for name in WHOLE}
    return out | {name: Score(hits[name], listed[name], given[name]) for name in LISTS}


def _part_matches(name: str, text: str, a: Range, b: Range) -> bool:
    return _iou(a, b) >= 0.5 or (name == "counterparties" and _plain(text, a) == _plain(text, b))


def score_documents(
    rows: list[Row], predictions: dict[str, list[Row]] | None = None
) -> dict[str, dict[str, Score]]:
    """Count for every document, by its ``id``. Without predictions, the extractor makes them.

    The parts, such as conditions, are counted on the norms that both sides found.
    """
    return {
        row["id"]: count(
            row["text"],
            row["norms"],
            predict(row["text"]) if predictions is None else predictions.get(row["id"], []),
        )
        for row in rows
    }


def total(documents: dict[str, dict[str, Score]]) -> dict[str, Score]:
    """Add up the counts of all documents."""
    return {
        name: Score(
            sum(d[name].hits for d in documents.values()),
            sum(d[name].gold for d in documents.values()),
            sum(d[name].found for d in documents.values()),
        )
        for name in (*WHOLE, *LISTS)
    }


if __name__ == "__main__":
    results = total(score_documents(load(sys.argv[1] if len(sys.argv) > 1 else "dev")))
    for title, s in results.items():
        print(
            f"{title:24} P {s.precision:.3f}  R {s.recall:.3f}  F1 {s.f1:.3f}  ({s.gold} labelled)"
        )
