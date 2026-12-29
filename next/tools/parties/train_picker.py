# SPDX-License-Identifier: MIT
"""Train the party picker and write ``lexnext/extractors/parties/picker.json``.

Run it from ``next/`` with lightgbm, scikit-learn and numpy installed::

    python tools/parties/train_picker.py contracts.jsonl picker.json

Each line of ``contracts.jsonl`` is one contract::

    {"id": "...", "text": "...", "parties": [{"name": "...", "aliases": ["..."], "role": "..."}]}

The chances from which a name is taken are chosen on contracts that the trees of that
round have not seen. The contracts of version 1 are listed in the package's SOURCES.md.
They are not in this repository.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.append(str(Path(__file__).parents[2]))
from lexnext.extractors.parties.candidates import FEATURES, Candidate, find_candidates, key_of
from lexnext.extractors.parties.extract import find_drafts, prepare
from lexnext.extractors.parties.picker import choose

ROUNDS = 300
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.04,
    "num_leaves": 15,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,
    "verbose": -1,
}


def read(contract: dict[str, Any]) -> list[Candidate]:
    """Find the names in one contract."""
    text = prepare(contract["text"])
    return find_candidates(text, find_drafts(text))


def keys(party: dict[str, Any]) -> set[str]:
    """Return every form a party is known by."""
    said = [party.get("name"), party.get("role"), *(party.get("aliases") or [])]
    return {key_of(s) for s in said} - {""}


def alike(a: str, b: str) -> bool:
    """Tell whether one name is the start of the other."""
    return min(len(a), len(b)) > 2 and (a.startswith(b) or b.startswith(a))


def answers(candidates: list[Candidate], parties: list[dict[str, Any]]) -> list[int]:
    """Mark one name for each party: the closest to its full name, or else its labels."""
    out = [0] * len(candidates)
    for party in parties:
        name = key_of(party.get("name"))
        named = [i for i, c in enumerate(candidates) if alike(c.key, name)]
        if not named:
            for i, c in enumerate(candidates):
                out[i] |= c.key in keys(party)
            continue
        best = min(abs(len(candidates[i].key) - len(name)) for i in named)
        for i in named:
            out[i] |= abs(len(candidates[i].key) - len(name)) <= best + 1
    return out


def count(chosen: list[Candidate], parties: list[dict[str, Any]]) -> int:
    """Count the parties that were found."""
    left = list(chosen)
    for party in parties:
        name = key_of(party.get("name"))
        hit = next((c for c in left if alike(c.key, name)), None) or next(
            (c for c in left if {c.key, c.label_key} & keys(party)), None
        )
        if hit:
            left.remove(hit)
    return len(chosen) - len(left)


def grow(rows: np.ndarray, right: np.ndarray, seed: int) -> lgb.Booster:
    """Train the trees."""
    return lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(rows, right), ROUNDS)


def plain(node: dict[str, Any]) -> Any:
    """Return a tree as nested lists."""
    if "leaf_value" in node:
        return round(node["leaf_value"], 5)
    if node["decision_type"] != "<=":
        raise ValueError(node["decision_type"])
    limit = float(f"{node['threshold']:.9g}")
    return [node["split_feature"], limit, plain(node["left_child"]), plain(node["right_child"])]


def main() -> None:
    """Train, choose the limits and write the weights."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("contracts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    options = parser.parse_args()
    contracts = [json.loads(line) for line in options.contracts.open(encoding="utf-8")]
    with ProcessPoolExecutor() as pool:
        found = list(pool.map(read, contracts, chunksize=4))
    rows = np.array([c.row() for group in found for c in group])
    right = np.array(
        [y for c, group in zip(contracts, found, strict=True) for y in answers(group, c["parties"])]
    )
    owner = np.repeat(np.arange(len(found)), [len(group) for group in found])
    unseen = np.zeros(len(right))
    for train, rest in GroupKFold(4, shuffle=True, random_state=options.seed).split(
        rows, right, owner
    ):
        unseen[rest] = grow(rows[train], right[train], options.seed).predict(rows[rest])

    def f1(take: float, least: float) -> float:
        hits = listed = true = 0
        for i, (contract, group) in enumerate(zip(contracts, found, strict=True)):
            chosen = [c for c, _ in choose(group, unseen[owner == i].tolist(), take, least)]
            hits += count(chosen, contract["parties"])
            listed += len(chosen)
            true += len(contract["parties"])
        return 2 * hits / (listed + true)

    best = max(
        (f1(take, least), take, least)
        for take in (0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
        for least in (0.05, 0.1, 0.15, 0.2)
        if least < take
    )
    print(f"{len(contracts)} contracts, {len(right)} names, F1 on unseen ones {best[0]:.3f}")
    trees = grow(rows, right, options.seed).dump_model()["tree_info"]
    data = {
        "version": "1.0.0",
        "features": FEATURES,
        "take": best[1],
        "least": best[2],
        "trees": [plain(tree["tree_structure"]) for tree in trees],
    }
    options.out.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"take {best[1]}, least {best[2]}, {options.out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
