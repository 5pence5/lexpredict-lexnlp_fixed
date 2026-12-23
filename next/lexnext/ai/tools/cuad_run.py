"""Ask a model the questions made by ``cuad_build.py`` and score the answers.

    python -m lexnext.ai.tools.cuad_run DATA OUT --model qwen3:4b-instruct
    python -m lexnext.ai.tools.cuad_run DATA OUT --score

Results go to OUT one line at a time, so an interrupted run carries on. OUT
holds contract text.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from lexnext.ai import Asker, Ollama


def run(data: Path, out: Path, model: str, context: int) -> None:
    """Ask every question that is not in ``out`` yet."""
    done = set()
    if out.exists():
        done = {json.loads(line)["key"] for line in out.read_text("utf-8").splitlines()}
    asker = Asker(Ollama(model, context_tokens=context))
    for line in data.read_text("utf-8").splitlines():
        contract = json.loads(line)
        prefix = contract["sha256"][:12]
        todo = [q for q in contract["questions"] if f"{prefix}/{q['category']}" not in done]
        started = time.monotonic()
        answers = asker.ask_many(contract["text"], [q["question"] for q in todo])
        seconds = round((time.monotonic() - started) / max(len(todo), 1), 1)
        with out.open("a", encoding="utf-8") as file:
            for question, answer in zip(todo, answers, strict=True):
                row = {
                    "key": f"{prefix}/{question['category']}",
                    "category": question["category"],
                    "answerable": question["answerable"],
                    "gold": question["gold"],
                    "seconds": seconds,
                    "answer": answer.to_dict(),
                }
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(row["key"], answer.status, seconds, flush=True)


def touches(row: dict[str, Any]) -> bool:
    """Return whether any quote overlaps any labelled span."""
    quotes = [q for s in row["answer"]["statements"] for q in s["quotes"]]
    return any(q["start"] < g["end"] and g["start"] < q["end"] for q in quotes for g in row["gold"])


def score(data: Path, out: Path) -> None:
    """Print the results."""
    texts = {}
    for line in data.read_text("utf-8").splitlines():
        contract = json.loads(line)
        texts[contract["sha256"][:12]] = contract["text"]
    rows = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    for wanted in (True, False):
        some = [r for r in rows if r["answerable"] is wanted]
        statuses = Counter(r["answer"]["status"] for r in some)
        print(f"{'labelled' if wanted else 'no label'}: {len(some)} questions, {dict(statuses)}")
        if wanted:
            print(f"  answered with a quote that overlaps the label: {sum(map(touches, some))}")
    quotes = [
        (texts[r["key"].split("/")[0]], q)
        for r in rows
        for s in r["answer"]["statements"]
        for q in s["quotes"]
    ]
    wrong = sum(text[q["start"] : q["end"]] != q["text"] for text, q in quotes)
    print(f"quotes returned: {len(quotes)}, not word for word in the contract: {wrong}")
    print("issues:", dict(Counter(i["code"] for r in rows for i in r["answer"]["issues"])))
    calls = [c for r in rows for c in r["answer"]["calls"]]
    print("requests:", dict(Counter(c["purpose"] for c in calls)))
    print("seconds per question:", round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 1))


def main() -> None:
    """Run from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", default="qwen3:4b-instruct")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        run(args.data, args.out, args.model, args.context)
    score(args.data, args.out)


if __name__ == "__main__":
    main()
