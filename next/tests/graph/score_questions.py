# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Score ``ask`` on the gold questions: ``python score_questions.py [dev|holdout] [-v]``."""

import json
import os
import sys
from pathlib import Path

from lexnext.graph.build import build_graph
from lexnext.graph.facts import Facts
from lexnext.graph.query import ask

# GOLD=gold2 scores the second set of contracts.
GOLD = Path(__file__).parent / os.environ.get("GOLD", "gold")


def _rate(numerator: int, denominator: int) -> str:
    return f"{numerator / denominator:.3f}" if denominator else "n/a"


def report(split: str, *, verbose: bool = False) -> None:
    chosen = json.loads((GOLD / "split.json").read_text(encoding="utf-8"))[split]
    if not chosen:
        print(f"{split}: no contracts in this split")
        return
    questions = json.loads((GOLD / "questions.json").read_text(encoding="utf-8"))
    graphs = {
        n: build_graph(Facts.from_json((GOLD / f"{n}.facts.json").read_text(encoding="utf-8")))
        for n in chosen
    }
    count = refused = answerable = complete = exact = hits = made = want = 0
    con_hits = con_want = 0
    for q in questions:
        if q["contract"] not in graphs:
            continue
        answer = ask(graphs[q["contract"]], q["question"])
        found = {m.duty for m in answer.matches} | {
            m.duty for m in answer.unnamed if m.duty in q["implied"]
        }
        gold = set(q["duties"])
        if not q["answerable"]:
            count += 1
            refused += not found
        else:
            answerable += 1
            complete += gold <= found
            exact += gold == found
            hits += len(gold & found)
            made += len(found)
            want += len(gold)
            if q["consequences"]:
                got = {c.duty for m in answer.matches + answer.unnamed for c in m.consequences}
                con_hits += len(got & set(q["consequences"]))
                con_want += len(q["consequences"])
        if verbose and gold != found:
            print(
                f"{q['contract']}: {q['question']}"
                f"\n    want {sorted(gold)}\n    got  {sorted(found)}"
                f"\n    {sorted(answer.query.topic)} {answer.query.party} {answer.query.within}"
                f" {answer.reason}"
            )
    print(f"{split}: answerable {answerable}, unanswerable {count}")
    print(
        f"all duties found   {_rate(complete, answerable)}"
        f"   exactly right {_rate(exact, answerable)}"
    )
    print(f"duty precision     {_rate(hits, made)}   recall {_rate(hits, want)}")
    print(f"consequence recall {_rate(con_hits, con_want)}")
    refusals = f"{refused}/{count}" if count else "n/a"
    print(f"rightly refused    {refusals}")


if __name__ == "__main__":
    report(
        next((a for a in sys.argv[1:] if not a.startswith("-")), "dev"), verbose="-v" in sys.argv
    )
