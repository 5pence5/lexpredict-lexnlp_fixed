# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Measure passage retrieval on the existing development questions.

Run python -m tests.graph.score_picks [-v] from next/. The picker sees only
the raw contract. A passage hits a labelled duty or specific consequence when
it contains at least half the action, or half the norm if the action is missing.
This measures retrieval. It does not check the interpretation of a passage.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from lexnext import extract
from lexnext.graph import FactPicker, Facts, PickedFact

GOLD = Path(__file__).parent / os.environ.get("GOLD", "gold")


def measure(
    targets: dict[str, tuple[int, int]], picks: tuple[PickedFact, ...]
) -> tuple[Counter[str], list[str]]:
    count = Counter(questions=1, characters=sum(len(p.text) for p in picks))
    if not targets:
        count["unanswerable"] = 1
        count["empty"] = int(not picks)
        return count, []
    found = set()
    for i, pick in enumerate(picks):
        hits = {
            key
            for key, (start, end) in targets.items()
            if 2 * (min(end, pick.end) - max(start, pick.start)) >= end - start
        }
        count["first"] += i == 0 and bool(hits)
        count["relevant"] += bool(hits)
        found.update(hits)
    count.update(
        answerable=1,
        picks=len(picks),
        any=int(bool(found)),
        complete=int(len(found) == len(targets)),
        found=len(found),
        targets=len(targets),
    )
    return count, sorted(targets.keys() - found)


def score(folder: Path, verbose: bool = False) -> Counter[str]:
    chosen = json.loads((folder / "split.json").read_text(encoding="utf-8"))["dev"]
    total: Counter[str] = Counter()
    if not chosen:
        return total
    questions = json.loads((folder / "questions.json").read_text(encoding="utf-8"))
    for name in chosen:
        facts = Facts.from_json((folder / f"{name}.facts.json").read_text(encoding="utf-8"))
        spans = {n.id: n.action or n.range for n in facts.norms}
        picker = FactPicker(extract(facts.text, locale="en"))
        for q in questions:
            if q["contract"] != name:
                continue
            wanted = set(q["duties"]) | set(q["consequences"] or ())
            if bool(wanted) != q["answerable"]:
                raise ValueError(f"Inconsistent targets for {name} {q['question']}")
            picks = picker.choose(q["question"], most=5)
            count, missed = measure({key: spans[key] for key in sorted(wanted)}, picks)
            total.update(count)
            if verbose and (missed or (not count["first"] and not count["empty"])):
                print(name, q["question"])
                print("  missing", missed, " picked clauses", [p.clause for p in picks])
    return total


def show(count: Counter[str]) -> None:
    print(f"dev  {count['questions']} questions")
    if not count["questions"]:
        return
    print(f"characters per question  {count['characters'] / count['questions']:.0f}")
    for name, field, denominator in (
        ("first pick relevant", "first", "answerable"),
        ("any hit in five", "any", "answerable"),
        ("all targets in five", "complete", "answerable"),
        ("targets retrieved", "found", "targets"),
        ("relevant picks on answerable questions", "relevant", "picks"),
        ("empty on unanswerable questions", "empty", "unanswerable"),
    ):
        result = f"{count[field]}/{count[denominator]}" if count[denominator] else "n/a"
        print(f"{name}  {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    show(score(GOLD, parser.parse_args().verbose))
