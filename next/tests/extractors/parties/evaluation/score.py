# SPDX-License-Identifier: MIT
# ruff: noqa: E501, PLR0915, T201 - a command line report
"""Score the party extractor against the labelled contracts.

    python score.py --contracts CUAD_v1.json --gold gold.jsonl --split dev [--errors]

CUAD is CC BY 4.0 and is not copied here; ``gold.jsonl`` holds our labels, keyed
by CUAD title, with windows given as character ranges.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from lexnext.extractors.parties import PartyResult, extract_parties
from lexnext.extractors.parties.legal_forms import strip_form
from lexnext.extractors.parties.places import place_code


def norm(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def same_name(a: str | None, b: str | None) -> bool:
    left, right = re.sub("^the ", "", norm(a)), re.sub("^the ", "", norm(b))
    return bool(left) and (left == right or left.replace(" ", "") == right.replace(" ", ""))


def same_person(a: str, b: str) -> bool:
    drop = {"mr", "mrs", "ms", "dr", "ph", "d", "phd", "md", "m", "jr", "sr"}
    x, y = (
        [w for w in norm(a).split() if w not in drop],
        [w for w in norm(b).split() if w not in drop],
    )
    return bool(x and y) and x[0][0] == y[0][0] and x[-1] == y[-1]


def match(gold: list[dict], found: PartyResult) -> dict[int, int]:
    """Pair labelled parties with extracted ones: by name, then core name, then label."""
    pairs: dict[int, int] = {}

    def labels(p) -> set[str]:
        return {norm(a.text) for a in p.aliases if a.stated}

    tests = [
        lambda g, p: same_name(g["name"], p.name),
        lambda g, p: (
            g["name"] and p.name and norm(strip_form(g["name"])) == norm(strip_form(p.name))
        ),
        lambda g, p: not g["name"] and not p.name and {norm(a) for a in g["aliases"]} & labels(p),
    ]
    for test in tests:
        for i, g in enumerate(gold):
            for j, p in enumerate(found.parties):
                if i not in pairs and j not in pairs.values() and test(g, p):
                    pairs[i] = j
    return pairs


class Tally:
    def __init__(self) -> None:
        self.hit = self.found = self.gold = 0

    def add(self, hit: int, found: int, gold: int) -> None:
        self.hit, self.found, self.gold = self.hit + hit, self.found + found, self.gold + gold

    def row(self) -> dict[str, float | int]:
        p = self.hit / self.found if self.found else 0.0
        r = self.hit / self.gold if self.gold else 0.0
        return {
            "precision": round(p, 3),
            "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "gold": self.gold,
            "found": self.found,
        }


def surface_hits(
    text: str, window: list[int], items: list[dict]
) -> dict[tuple[int, int], set[int]]:
    """Turn labelled surface forms into character ranges; the longest form wins."""
    a, b = window
    out: dict[tuple[int, int], set[int]] = {}
    taken: list[tuple[int, int]] = []
    for item in sorted(items, key=lambda x: -len(x["text"])):
        flex = r"\s+".join(map(re.escape, item["text"].split()))
        blocked = [
            m.span()
            for e in item.get("except") or []
            for m in re.finditer(r"\s+".join(map(re.escape, e.split())), text[a:b])
        ]
        for m in re.finditer(rf"(?<!\w){flex}(?!\w)", text[a:b]):
            if any(s <= m.start() and m.end() <= e for s, e in blocked):
                continue
            span = (a + m.start(), a + m.end())
            if span in out:
                out[span].add(item["party"])
            elif not any(s < span[1] and span[0] < e for s, e in taken):
                out[span] = {item["party"]}
                taken.append(span)
    return out


def score(
    records: list[dict], contracts: dict[str, str], *, errors: bool = False
) -> dict[str, dict[str, float | int]]:
    tally: dict[str, Tally] = defaultdict(Tally)
    whole = 0
    for record in records:
        text = contracts[record["title"]]
        found = extract_parties(text)
        gold = record["parties"]
        pairs = match(gold, found)
        notes: list[str] = []
        tally["party"].add(len(pairs), len(found.parties), len(gold))
        whole += len(pairs) == len(gold) == len(found.parties)
        notes += [f"missed party {g['name']!r}" for i, g in enumerate(gold) if i not in pairs]
        notes += [
            f"extra party {p.name!r}"
            for j, p in enumerate(found.parties)
            if j not in pairs.values()
        ]
        for i, g in enumerate(gold):
            p = found.parties[pairs[i]] if i in pairs else None
            tally["exact name"].add(
                bool((p and same_name(g["name"], p.name)) or (p and not g["name"])), bool(p), 1
            )
            if p and g["name"] and not same_name(g["name"], p.name):
                notes.append(f"name {p.name!r} should be {g['name']!r}")
            want = {norm(a) for a in g["aliases"]}
            got = {norm(a.text) for a in p.aliases if a.stated} if p else set()
            tally["alias"].add(len(want & got), len(got), len(want))
            if want != got and p:
                notes.append(f"{g['name']}: aliases {got} should be {want}")
            simple = {
                "role": (g["role"], p and p.role),
                "entity type": (g["entity_type"], p and p.entity_type and p.entity_type.text),
                "capacity": (g["capacity"], p and p.capacity),
            }
            for field, (w, h) in simple.items():
                good = bool(
                    w
                    and h
                    and (
                        norm(w) == norm(h)
                        or (field == "entity type" and (norm(w) in norm(h) or norm(h) in norm(w)))
                    )
                )
                tally[field].add(good, bool(h), bool(w))
                if (w or h) and not good and p:
                    notes.append(f"{g['name']}: {field} {h!r} should be {w!r}")
            w, h = g["jurisdiction"], p.jurisdiction.text if p and p.jurisdiction else None
            good = bool(
                w
                and h
                and (norm(w) == norm(h) or (place_code(w) and place_code(w) == place_code(h)))
            )
            tally["jurisdiction"].add(good, bool(h), bool(w))
            if (w or h) and not good and p:
                notes.append(f"{g['name']}: jurisdiction {h!r} should be {w!r}")
            w, h = g["address"], p.address.text if p and p.address else None
            a, b = norm(w).split(), norm(h).split()
            common = len(set(a) & set(b))
            good = bool(a and b) and common / len(set(a)) >= 0.75 and common / len(set(b)) >= 0.75
            if g.get("address_withheld") or (h and not w and p.address.source == "notices"):
                # Private people's addresses are not kept, and labellers saw only part of the notices.
                counted = False
            else:
                counted = True
                tally["address"].add(good, bool(h), bool(w))
            if counted and (w or h) and not good and p:
                notes.append(f"{g['name']}: address {h!r} should be {w!r}")
            people, signed = g["signatories"], list(p.signatories) if p else []
            hits = [(x, y) for x in people for y in signed if same_person(x["name"], y.name)]
            tally["signatory"].add(len(hits), len(signed), len(people))
            if len(hits) != len(people) or len(hits) != len(signed):
                notes.append(
                    f"{g['name']}: signatories {[s.name for s in signed]} should be {[x['name'] for x in people]}"
                )
            for x, y in hits:
                w, h = norm(x["title"]), norm(y.title)
                tally["signatory title"].add(bool(w and w == h), bool(h), bool(w))
                if w != h:
                    notes.append(f"{g['name']}: title {y.title!r} should be {x['title']!r}")
        for key, window in record["windows"].items():
            want_spans = surface_hits(text, window, record["mentions"].get(key, []))
            back = {found.parties[j].id: i for i, j in pairs.items()}
            got_spans = {
                (m.start, m.end): {back.get(x, -1) for x in m.party_ids}
                for m in found.mentions
                if window[0] <= m.start and m.end <= window[1]
            }
            hits = sum(
                any(w == g and s < e2 and s2 < e for (s2, e2), g in got_spans.items())
                for (s, e), w in want_spans.items()
            )
            tally["mention"].add(hits, len(got_spans), len(want_spans))
            for s, w in want_spans.items():
                if not any(w == g and s[0] < e2 and s2 < s[1] for (s2, e2), g in got_spans.items()):
                    notes.append(
                        f"{key} missed mention {text[max(0, s[0] - 25) : s[1] + 25]!r} {w}"
                    )
            for s, g in got_spans.items():
                if not any(
                    w == g and s[0] < e2 and s2 < s[1] for (s2, e2), w in want_spans.items()
                ):
                    notes.append(f"{key} wrong mention {text[max(0, s[0] - 25) : s[1] + 25]!r} {g}")
        if errors and notes:
            print(record["id"], record["title"][:70])
            for note in notes[:30]:
                print("   ", note)
    out = {k: t.row() for k, t in tally.items()}
    out["all parties right"] = {"share": round(whole / len(records), 3), "gold": len(records)}
    return out


def main() -> None:
    args = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    args.add_argument("--contracts", required=True)
    args.add_argument("--gold", default=str(Path(__file__).with_name("gold.jsonl")))
    args.add_argument("--split", choices=["dev", "test", "test2"], required=True)
    args.add_argument("--errors", action="store_true")
    opts = args.parse_args()
    data = json.loads(Path(opts.contracts).read_text(encoding="utf-8"))["data"]
    contracts = {d["title"]: d["paragraphs"][0]["context"] for d in data}
    records = [
        r
        for r in map(json.loads, Path(opts.gold).read_text(encoding="utf-8").splitlines())
        if r["split"] == opts.split
    ]
    for name, row in score(records, contracts, errors=opts.errors).items():
        print(f"{name:18}", "  ".join(f"{k} {v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
