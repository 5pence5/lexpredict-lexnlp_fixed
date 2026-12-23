"""Compare the deadlines extractor with the labelled passages.

    python scripts/score_deadlines.py                 # the half for tuning
    python scripts/score_deadlines.py --errors        # and every disagreement
    python scripts/score_deadlines.py --split test    # totals only, once per finished change

The labels were written by an AI and no person has checked them, so the figures
are agreement with AI labels, not accuracy.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lexnext import DateValue  # noqa: E402
from lexnext.extractors.deadlines.scan import scan  # noqa: E402

DATA = ROOT / "tests/extractors/deadlines/data/passages.jsonl"
type Item = dict[str, Any]
_IN_MONTHS = {"month": 1, "quarter": 3, "year": 12}


def _number(value: Decimal | None) -> int | float | None:
    if value is None:
        return None
    return int(value) if value == int(value) else float(value)


def _iso(value: DateValue | None) -> str | None:
    if value is None:
        return None
    text = f"{value.year:04}" if value.year else "-"
    for part in (value.month, value.day):
        text += f"-{part:02}" if part else ""
    return text


def predict(text: str) -> list[Item]:
    """Return what the extractor finds, in the form of the labels."""
    found = scan(text)
    items: list[Item] = []
    for period in found.periods:
        quantity, link = period.quantity, period.link
        if link and link.rule == "anniversary":
            continue  # the labelling guide leaves these out
        day_type = "business" if quantity.business else "calendar" if quantity.calendar else None
        items.append(
            {
                "kind": "period",
                "start": quantity.start,
                "end": quantity.end,
                "amount": _number(quantity.count),
                "amount_min": _number(quantity.low),
                "unit": quantity.unit,
                "day_type": day_type,
                "relation": link.relation if link else "none",
                "limit": link.limit if link else None,
                "trigger": text[slice(*link.trigger)] if link and link.trigger else None,
            }
        )
    items += [
        {
            "kind": "event",
            "start": cue.start,
            "end": cue.end,
            "limit": cue.link.limit,
            "trigger": text[slice(*cue.link.trigger)] if cue.link.trigger else None,
        }
        for cue in found.cues
    ]
    items += [
        {"kind": "date", "start": d.start, "end": d.end, "iso": _iso(d.value)} for d in found.dates
    ]
    items += [
        {
            "kind": "recurring",
            "start": r.start,
            "end": r.end,
            "freq": r.unit,
            "interval": r.interval,
        }
        for r in found.recurring
    ]
    return items


def _overlap(first: str | None, second: str | None) -> float:
    """Return the share of words that two event texts have in common (F1)."""
    a, b = (Counter(re.findall(r"\w+", (text or "").lower())) for text in (first, second))
    if not a and not b:
        return 1.0
    return 2 * (a & b).total() / (a.total() + b.total())


def _same_value(gold: Item, found: Item) -> bool:
    kind: str = gold["kind"]
    if kind == "period":
        keys = ("amount", "amount_min", "unit", "day_type")
        return all(gold.get(key) == found.get(key) for key in keys)
    if kind == "date":
        return bool(gold.get("iso") == found["iso"])
    if kind == "recurring":
        return _every(gold) == _every(found)
    return bool(gold.get("limit") == found["limit"])


def _every(item: Item) -> tuple[int, str]:
    if item["freq"] in _IN_MONTHS:
        return item["interval"] * _IN_MONTHS[item["freq"]], "month"
    return item["interval"], item["freq"]


def _pairs(gold: list[Item], found: list[Item]) -> list[tuple[int, int]]:
    """Pair each label with at most one result of the same kind, best overlap first."""
    options = []
    for a, x in enumerate(gold):
        for b, y in enumerate(found):
            shared = min(x["end"], y["end"]) - max(x["start"], y["start"])
            if x["kind"] == y["kind"] and shared > 0:
                longest = max(x["end"] - x["start"], y["end"] - y["start"])
                near = _overlap(x.get("trigger"), y.get("trigger")) / 9
                options.append((shared / longest + near, a, b))
    pairs: list[tuple[int, int]] = []
    for _, a, b in sorted(options, reverse=True):
        if all(a != c and b != d for c, d in pairs):
            pairs.append((a, b))
    return pairs


def _linked(item: Item) -> bool:
    return bool(item["kind"] == "period" and item.get("relation", "none") != "none")


def score(rows: list[Item], *, errors: bool = False) -> Counter[tuple[str, str]]:
    """Count labels, results and agreements for each kind."""
    counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        gold, found = row["items"], predict(row["text"])
        pairs = _pairs(gold, found)
        for name, items in (("gold", gold), ("found", found)):
            for item in items:
                counts[item["kind"], name] += 1
                counts["linked", name] += _linked(item)
        for a, b in pairs:
            x, y = gold[a], found[b]
            words = _overlap(x.get("trigger"), y.get("trigger"))
            right = _same_value(x, y) and words >= 0.5
            if x["kind"] == "period":
                right &= x["relation"] == y["relation"]
                right &= x["relation"] == "none" or x.get("limit") == y["limit"]
            kinds = [x["kind"], *(["linked"] if _linked(x) and _linked(y) else [])]
            for kind in kinds:
                counts[kind, "matched"] += 1
                counts[kind, "right"] += right
                counts[kind, "exact"] += right and words == 1
            if errors and not (right and words == 1):
                print(row["id"], "DIFFERENT\n   label ", x, "\n   result", y)
        if errors:
            for name, items, side in (("MISSED", gold, 0), ("EXTRA", found, 1)):
                paired = {pair[side] for pair in pairs}
                for index, item in enumerate(items):
                    if index not in paired:
                        print(row["id"], name, item)
    return counts


def main() -> None:
    """Print the scores."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--errors", action="store_true", help="list disagreements (dev only)")
    options = parser.parse_args()
    if options.errors and options.split == "test":
        parser.error("the test half gives totals only")
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    counts = score([r for r in rows if r["split"] == options.split], errors=options.errors)
    print("Agreement with AI labels (F1)")
    print(f"{'':10} labels results  found  fully right  and same trigger words")
    for kind in ("period", "linked", "event", "date", "recurring"):
        total = counts[kind, "gold"] + counts[kind, "found"]
        found, right, exact = (
            200 * counts[kind, name] / max(total, 1) for name in ("matched", "right", "exact")
        )
        print(
            f"{kind:10} {counts[kind, 'gold']:6} {counts[kind, 'found']:7} "
            f"{found:6.1f} {right:12.1f} {exact:12.1f}"
        )


if __name__ == "__main__":
    main()
