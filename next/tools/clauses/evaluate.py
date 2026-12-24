"""Measure the clause labels against labels.jsonl.

    python evaluate.py --cuad CUAD_v1.json --split test

Each line of ``labels.jsonl`` points to a clause in a CUAD contract by title and
position. The labels were made by AI readers, two for each test clause, so the
result is agreement with those readers.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import lexnext


def main() -> None:
    """Print precision, share found and calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuad", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--set", type=int, default=6, help="which sample: 1 to 4, or 6")
    options = parser.parse_args()
    gold = [json.loads(s) for s in Path(__file__).with_name("labels.jsonl").open(encoding="utf-8")]
    wanted = defaultdict(list)
    for item in gold:
        if item["split"] == options.split and item["set"] == options.set:
            wanted[item["title"]].append(item)
    pairs = []
    for contract in json.loads(options.cuad.read_text("utf-8"))["data"]:
        items = wanted.get(contract["title"])
        if not items:
            continue
        text = contract["paragraphs"][0]["context"]
        result = lexnext.extract(text, extractors=["clauses.linear"], locale="en")
        for item in items:
            found: dict[str, float] = {}
            for e in result:
                shared = min(e.end, item["end"]) - max(e.start, item["start"])
                # The splitter has changed since the labels were made, so a labelled
                # clause can now be several, or part of a longer one.
                if shared * 2 < min(e.end - e.start, item["end"] - item["start"]):
                    continue
                if e.kind != "clause.unknown" and e.confidence is not None:
                    kind = e.kind.removeprefix("clause.")
                    found[kind] = max(found.get(kind, 0.0), e.confidence)
            pairs.append((item, list(found.items())))
    for number in range(len(pairs[0][0]["readers"])):
        for least in (0.0, 0.7, 0.9):
            answers, right, wanted_types, bins = 0, 0, 0, defaultdict(list)
            mains = typed = 0
            for item, found in pairs:
                reader = item["readers"][number]
                types = set(reader["main"] + reader["also"]) - {"none"}
                kept = [(kind, p) for kind, p in found if p >= least]
                answers += len(kept)
                right += sum(kind in types for kind, _ in kept)
                wanted_types += len(types)
                if reader["main"] != ["none"]:
                    typed += 1
                    mains += any(kind in reader["main"] for kind, _ in kept)
                for kind, p in kept:
                    bins[int(p * 10)].append(p - (kind in types))
            gap = sum(abs(sum(b)) for b in bins.values()) / max(1, answers)
            print(
                f"reader {number + 1}, confidence {least} or more: {answers} labels, "
                f"{right / answers:.1%} right; {right / wanted_types:.1%} of all types and "
                f"{mains / typed:.1%} of main types found; calibration error {gap:.3f}"
            )


if __name__ == "__main__":
    main()
