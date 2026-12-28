# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Score ``read_amendment`` against the gold labels: ``python score_amendments.py [dev|holdout]``.

An instruction is found when its range overlaps a labelled quote. Pairs are one
to one. The op and target are scored on found pairs, and wording counts when the
two ranges overlap by at least 0.9 (intersection over union).
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lexnext.graph.amend_read import Amendment, read_amendment

# GOLD can name another folder with the same files.
GOLD = Path(__file__).resolve().parent / os.environ.get("GOLD", "gold_amendments")
MEASURES = ("found", "op", "target", "op+target", "old", "new")
type Span = tuple[int, int]
type Counts = Counter[str]


def load(split: str) -> list[tuple[dict[str, Any], str]]:
    names = set(json.loads((GOLD / "split.json").read_text(encoding="utf-8"))[split])
    records = json.loads((GOLD / "labels.json").read_text(encoding="utf-8"))
    return [
        (r, (GOLD / r["file"]).read_bytes().decode("utf-8")) for r in records if r["file"] in names
    ]


def overlap(a: Span, b: Span) -> float:
    shared = min(a[1], b[1]) - max(a[0], b[0])
    return shared / (max(a[1], b[1]) - min(a[0], b[0])) if shared > 0 else 0.0


def place_quotes(record: dict[str, Any], text: str) -> list[Span]:
    """Quotes are given as strings, in document order. Equal ones in a row share a place."""
    out: list[Span] = []
    previous: tuple[str, str | None] = ("", None)
    at = 0
    for item in record["instructions"]:
        quote = item["quote"]
        key = (quote, item.get("part"))
        if key != previous:
            found = text.find(quote, at + (quote == previous[0]))
            at = found if found >= 0 else text.find(quote)
        previous = key
        out.append((at, at + len(quote)))
    return out


def wording_ok(text: str, wanted: str, quote: Span, got: Span) -> bool:
    """Is ``got`` one of the places near the instruction where the wanted words are?"""
    low = quote[0]
    near = text[low : quote[1] + len(wanted) + 12000]
    return any(
        overlap((low + m.start(), low + m.end()), got) >= 0.9
        for m in re.finditer(re.escape(wanted), near)
    )


def label(value: str | None) -> str | None:
    if value is None:
        return None
    return re.sub(r"\.0(?=$|\()", "", " ".join(value.split())).lower()


def pair_up(record: dict[str, Any], text: str, got: Amendment) -> list[tuple[int, int]]:
    """The largest one to one pairing of overlapping instructions, best agreement first."""
    options: list[list[int]] = []
    for item, quote in zip(record["instructions"], place_quotes(record, text), strict=True):
        ranked = sorted(
            (
                (
                    label(p.target) == label(item["target"]),
                    p.op == item["op"],
                    overlap(p.range, quote),
                    k,
                )
                for k, p in enumerate(got.instructions)
                if overlap(p.range, quote) > 0
            ),
            reverse=True,
        )
        options.append([r[-1] for r in ranked])
    owner: dict[int, int] = {}

    def assign(g: int, seen: set[int]) -> bool:
        for k in options[g]:
            if k not in seen:
                seen.add(k)
                if k not in owner or assign(owner[k], seen):
                    owner[k] = g
                    return True
        return False

    for g in range(len(options)):
        assign(g, set())
    return sorted((g, k) for k, g in owner.items())


def score(record: dict[str, Any], text: str, got: Amendment) -> Counts:
    c: Counts = Counter()
    gold: list[dict[str, Any]] = record["instructions"]
    quotes = place_quotes(record, text)
    pairs = pair_up(record, text, got)
    for name in ("found", "op", "target", "op+target"):
        c[f"{name}:gold"] = len(gold)
        c[f"{name}:got"] = len(got.instructions)
    c["found:ok"] = len(pairs)
    for name in ("old", "new"):
        c[f"{name}:gold"] = sum(1 for g in gold if g[name] is not None)
        c[f"{name}:got"] = sum(1 for p in got.instructions if getattr(p, name) is not None)
    for g, k in pairs:
        item, p = gold[g], got.instructions[k]
        same_op, same_target = item["op"] == p.op, label(item["target"]) == label(p.target)
        c["op:ok"] += same_op
        c["target:ok"] += same_target
        c["op+target:ok"] += same_op and same_target
        for name in ("old", "new"):
            span = getattr(p, name)
            if item[name] is not None and span is not None:
                c[f"{name}:ok"] += wording_ok(text, item[name], quotes[g], span)
    c["title"] = same_title(record["amends"]["title"], got.base_title)
    c["base_date"] = record["amends"]["date"] == got.base_date
    c["effective"] = record["effective_date"] == got.effective_date
    return c


def same_title(a: str | None, b: str | None) -> bool:
    def norm(x: str | None) -> str:
        return re.sub(r"[^a-z]+", " ", re.sub(r"TM\b|[™®]", "", x or "").lower()).strip()

    return norm(a) == norm(b)


def prf(ok: float, got: float, gold: float) -> tuple[float, float, float]:
    p = ok / got if got else float(not gold)
    r = ok / gold if gold else float(not got)
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def table(rows: dict[str, Counts]) -> str:
    if not rows:
        return "No documents to score."
    lines = [f"{'':12}{'micro P':>9}{'R':>7}{'F1':>7}{'doc-avg P':>12}{'R':>7}{'F1':>7}{'n':>6}"]
    total: Counts = Counter()
    for c in rows.values():
        total.update(c)
    for name in MEASURES:
        micro = prf(total[f"{name}:ok"], total[f"{name}:got"], total[f"{name}:gold"])
        each = [
            prf(c[f"{name}:ok"], c[f"{name}:got"], c[f"{name}:gold"])
            for c in rows.values()
            if c[f"{name}:got"] or c[f"{name}:gold"]
        ]
        mean = (
            [sum(column) / len(each) for column in zip(*each, strict=True)] if each else [0.0] * 3
        )
        left = "".join(f"{x:7.3f}" for x in micro)
        right = "".join(f"{x:7.3f}" for x in mean)
        lines.append(f"{name:12}  {left}     {right}{total[f'{name}:gold']:6}")
    for name in ("title", "base_date", "effective"):
        lines.append(f"{name:12}  {total[name]}/{len(rows)} = {total[name] / len(rows):.3f}")
    return "\n".join(lines)


def evaluate(records: Iterable[tuple[dict[str, Any], str]]) -> dict[str, Counts]:
    return {r["file"]: score(r, text, read_amendment(text)) for r, text in records}


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if split not in {"dev", "holdout"}:
        raise SystemExit("usage: score_amendments.py [dev|holdout]")
    rows = evaluate(load(split))
    print(f"{split}: {len(rows)} documents\n{table(rows)}")
    rest = {k: v for k, v in rows.items() if k != "ibm_msl.txt"}
    if len(rest) != len(rows):
        print(f"\nwithout ibm_msl: {len(rest)} documents\n{table(rest)}")


if __name__ == "__main__":
    main()
