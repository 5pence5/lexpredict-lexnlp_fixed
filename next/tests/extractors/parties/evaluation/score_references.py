# SPDX-License-Identifier: MIT
# ruff: noqa: E501, T201 - a command line report
"""Score how well "it", "such party" and similar expressions are resolved.

    python score_references.py --contracts CUAD_v1.json --split dev [--errors]

Precision counts only expressions the extractor resolved. Coverage is the share
of expressions that do mean a party and were resolved correctly.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from score import same_name  # also puts the package on the path

from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.legal_forms import strip_form


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--contracts", required=True)
    args.add_argument("--split", choices=["dev", "test"], required=True)
    args.add_argument("--errors", action="store_true")
    opts = args.parse_args()
    data = json.loads(Path(opts.contracts).read_text(encoding="utf-8"))["data"]
    contracts = {d["title"]: d["paragraphs"][0]["context"] for d in data}
    lines = Path(__file__).with_name("references.jsonl").read_text(encoding="utf-8").splitlines()
    count: Counter[tuple[str, str]] = Counter()
    cache = {}
    for item in map(json.loads, lines):
        if item["split"] != opts.split:
            continue
        text = contracts[item["title"]]
        found = cache.setdefault(item["title"], extract_parties(text))
        low = item["text"].lower()
        group = (
            "pronoun"
            if low in {"it", "its", "itself"}
            else "collective"
            if low.split()[0] in {"each", "either", "neither", "both"}
            else "role or relative"
        )
        hit = next((r for r in found.references if r.start <= item["start"] < r.end), None)
        want = set(item["refers_to"])
        count[group, "total"] += bool(want)
        if hit is None:
            continue
        order = {
            p.id: next(
                (
                    i
                    for i, n in enumerate(item["names"])
                    if n
                    and p.name
                    and (same_name(n, p.name) or same_name(strip_form(n), strip_form(p.name)))
                ),
                -1,
            )
            for p in found.parties
        }
        got = {order[i] for i in hit.party_ids}
        count[group, "resolved"] += 1
        count[group, "right"] += got == want
        if got != want and opts.errors:
            a, b = item["start"], item["end"]
            print(
                f"{hit.kind} {got} should be {want}: …{text[max(0, a - 230) : a]}>>>{text[a:b]}<<<{text[b : b + 50]}…\n".replace(
                    "\n\n", " "
                )
            )
    for group in ("collective", "role or relative", "pronoun"):
        right, resolved, total = (count[group, k] for k in ("right", "resolved", "total"))
        print(
            f"{group:18} precision {right / max(1, resolved):.3f}  coverage {right / max(1, total):.3f}  resolved {resolved}  expressions {total}"
        )


if __name__ == "__main__":
    main()
