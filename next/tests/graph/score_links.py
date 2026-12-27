# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Score the links against the gold contracts: ``python score_links.py [dev|holdout] [-v]``."""

import json
import os
import sys
from pathlib import Path

from lexnext.graph.build import build_graph
from lexnext.graph.facts import Facts

# GOLD=gold2 scores the second set of contracts.
GOLD = Path(__file__).parent / os.environ.get("GOLD", "gold")
KINDS = (
    "bound",
    "due",
    "amount",
    "on_breach",
    "on_breach:specific",
    "on_breach:shown",
    "overrides",
    "limits",
)


def gold_pairs(links, kind):
    if kind.startswith("on_breach"):
        return {
            (duty, item["norm"])
            for duty, items in links["on_breach"].items()
            for item in items
            if kind == "on_breach" or item["scope"] != "agreement"
        }
    return {(a, b) for a, targets in links[kind].items() for b in targets}


def made_pairs(graph, kind):
    name, _, narrow = kind.partition(":")
    return {
        (e.source, e.target)
        for e in graph.edges(name)
        if (not narrow or e.attrs.get("scope") != "agreement")
        # Links shown only as something to check are not claims, so they are not scored.
        and (narrow == "shown" or e.attrs.get("certain", True))
    }


def score(names):
    links = json.loads((GOLD / "links.json").read_text(encoding="utf-8"))
    totals = dict.fromkeys(KINDS, (0, 0, 0))
    errors = {kind: [] for kind in KINDS}
    for name in names:
        facts = Facts.from_json((GOLD / f"{name}.facts.json").read_text(encoding="utf-8"))
        graph = build_graph(facts)
        for kind in KINDS:
            gold, found = gold_pairs(links[name], kind), made_pairs(graph, kind)
            if kind == "on_breach":  # general breach of a duty that names nobody is not scored
                unnamed = set(links[name].get("implied_bound", {}))
                specific = gold_pairs(links[name], "on_breach:specific")
                gold = {g for g in gold if g[0] not in unnamed or g in specific}
                found = {g for g in found if g[0] not in unnamed or g in specific}
            right, made, want = totals[kind]
            totals[kind] = (right + len(gold & found), made + len(found), want + len(gold))
            errors[kind].extend((name, "missed", *p) for p in sorted(gold - found))
            errors[kind].extend((name, "extra", *p) for p in sorted(found - gold))
    rows = {}
    for kind, (right, made, want) in totals.items():
        precision = right / made if made else 0.0
        recall = right / want if want else 0.0
        f1 = 2 * precision * recall / (precision + recall) if right else 0.0
        rows[kind] = (precision, recall, f1, want, errors[kind])
    return rows


if __name__ == "__main__":
    split = next((a for a in sys.argv[1:] if not a.startswith("-")), "dev")
    chosen = json.loads((GOLD / "split.json").read_text(encoding="utf-8"))[split]
    print(f"{split}: {len(chosen)} contracts")
    if not chosen:
        sys.exit(0)
    for kind, (p, r, f1, n, misses) in score(chosen).items():
        print(f"{kind:20} P {p:.3f}  R {r:.3f}  F1 {f1:.3f}  n={n}")
        if "-v" in sys.argv:
            for miss in misses:
                print("   ", *miss)
