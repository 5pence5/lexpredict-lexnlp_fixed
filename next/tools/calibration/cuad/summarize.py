# SPDX-License-Identifier: MIT
"""Print counts and precision per source and kind, and items per contract."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from common import read_jsonl


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()

    docs = [row for row in read_jsonl(args.out / "docs.jsonl") if row["split"] == args.split]
    gold_kinds: dict[str, set[str]] = defaultdict(set)
    for row in read_jsonl(args.out / "gold.jsonl"):
        if row["split"] == args.split:
            gold_kinds[row["kind"]].add(row["gold_id"])
    names = [f"candidates_{args.split}"]
    if args.split == "test":
        names.append("candidates_test_loto")
    print("contracts per type:", dict(sorted(Counter(row["group"] for row in docs).items())))
    for name in names:
        rows = read_jsonl(args.out / f"{name}.jsonl")
        share = sum(row["correct"] for row in rows) / len(rows)
        print(f"\n{name}: {len(rows)} rows, precision {share:.3f}")
        per_doc = Counter(row["doc"] for row in rows)
        counts = [per_doc[row["doc"]] for row in docs]
        print(f"items per contract: median {median(counts)}, min {min(counts)}, max {max(counts)}")
        table: dict[tuple[str, str], list[bool]] = defaultdict(list)
        found: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in rows:
            key = (row["source"], row["kind"])
            table[key].append(row["correct"])
            found[key].update(row["gold_ids"])
        print(f"{'source':58}{'kind':36}{'n':>6}{'prec':>7}{'recall':>8}")
        for key in sorted(table):
            hits, gold = table[key], gold_kinds[key[1]]
            recall = len(found[key]) / len(gold) if gold else 0.0
            precision = sum(hits) / len(hits)
            print(f"{key[0]:58}{key[1]:36}{len(hits):6}{precision:7.3f}{recall:8.3f}")


if __name__ == "__main__":
    main()
