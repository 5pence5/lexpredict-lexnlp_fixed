# ruff: noqa: E501
"""Score the pack against the labelled passages in ``tests/packs/eu/gold``.

    python -m lexnext.packs.eu.tools.score_gold --lang de --split dev --show 20

``--show`` lists mistakes, and is refused for the test half, so that nobody
tunes on it by accident.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from lexnext.packs.eu.entities import companies, identifiers
from lexnext.packs.eu.references import references
from lexnext.packs.eu.values import iso, values

GOLD = Path(__file__).resolve().parents[4] / "tests" / "packs" / "eu" / "gold"
type Row = tuple[int, int, str, Any]


def same_id(code: str, work: str | None) -> str | None:
    """Bring the identifiers of gold and prediction to one spelling."""
    if work is None:
        return None
    work = work.split("/TXT")[0]
    work = {
        "celex:12012E": "celex:12016E",
        "celex:12012M": "celex:12016M",
        "celex:12012P": "celex:12016P",
    }.get(work, work)
    match = re.fullmatch(r"((?:es|pt)leg:[a-z-]+/[\w-]+)/(\d\d)", work)
    if match:
        work = f"{match[1]}/{'19' if int(match[2]) > 40 else '20'}{match[2]}"
    law = references(code)._by_id.get(work)
    return (law.id if law else work).casefold()


def same_pinpoint(pairs: Any) -> tuple[tuple[str, str], ...]:
    """Compare pinpoints without regard to letter/point and case."""
    return tuple(("point" if u == "letter" else u, str(v).casefold()) for u, v in pairs)


def predict(code: str, text: str) -> dict[str, list[Row]]:
    """Run every reader over one passage."""
    out: dict[str, list[Row]] = defaultdict(list)
    reader = references(code)
    for m in reader.find(text):
        ecli = dict(m.value.fields).get("ecli", "").removeprefix("ECLI:")
        ids = {same_id(code, m.value.work_id), f"ecli:{ecli}".casefold() if ecli else None}
        out["ref"].append((m.start, m.end, m.kind, (ids, same_pinpoint(m.value.pinpoint))))
    out["court"] = [(c.start, c.end, "", c.name) for c in reader.courts(text)]
    if code == "en":
        out["identifier"] = [(i.start, i.end, "", i.value.value) for i in identifiers().find(text)]
        return out
    v = values(code)
    out["money"] = [(f.start, f.end, "", (f.value.amount, f.value.currency)) for f in v.money(text)]
    out["percent"] = [(f.start, f.end, "", f.value.percent) for f in v.percents(text)]
    out["date"] = [(f.start, f.end, "", iso(f.value)) for f in v.dates(text)]
    out["company"] = [(c.start, c.end, "", c.name.casefold()) for c in companies(code).find(text)]
    numbers: dict[tuple[int, int], Row] = {}
    for reader_ in (identifiers(), identifiers(code)):
        for i in reader_.find(text):
            numbers.setdefault((i.start, i.end), (i.start, i.end, "", i.value.value))
    out["identifier"] = list(numbers.values())
    return out


def correct(code: str, kind: str, gold: dict[str, Any], value: Any) -> bool:
    """Say whether a prediction that overlaps the label also has its value."""
    if kind == "ref":
        ids, pinpoint = value
        work = same_id(code, gold.get("work_id"))
        others = {
            same_id(code, x) for x in [*gold.get("alt_ids", []), gold.get("alt_work_id")] if x
        }
        return pinpoint == same_pinpoint(gold["pinpoint"]) and (
            work is None or bool(ids & {work, *others})
        )
    wanted = gold["value"]
    if kind == "money":
        amount, currency = value
        return bool(
            str(currency) == wanted["currency"] and amount == type(amount)(str(wanted["amount"]))
        )
    if kind == "percent":
        return bool(value == type(value)(str(wanted)))
    if kind == "company":
        return fold(wanted["name"]) == fold(value)
    if kind == "identifier":
        return fold(wanted["value"]).removeprefix("hrb") in fold(value)
    if kind == "court":
        return True
    return bool(str(wanted) == value)


def fold(text: str) -> str:
    """Keep letters and digits only."""
    return "".join(c for c in text.casefold() if c.isalnum())


def main() -> None:
    """Print a table of scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", action="append")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--show", type=int, default=0)
    parser.add_argument("--kind", action="append", help="limit --show to these kinds")
    args = parser.parse_args()
    if args.split == "test" and args.show:
        parser.error("mistakes on the test half stay hidden")
    print(
        f"{'':16}{'labels':>7}{'found':>7}{'right':>7}{'false':>7}{'recall':>9}{'value':>8}{'precision':>11}"
    )
    for code in args.lang or ["de", "fr", "es", "pt", "en"]:
        score(code, args)


def score(code: str, args: argparse.Namespace) -> None:
    """Score one language."""
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    notes: list[tuple[str, str]] = []
    for line in (GOLD / f"{code}.{args.split}.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        text = row["text"]
        labels = [("ref", r) for r in row["refs"]] + [(e["type"], e) for e in row["entities"]]
        skip = [(x["start"], x["end"]) for x in row.get("ignore", [])]
        predicted = predict(code, text)
        used: set[tuple[str, int]] = set()
        joint: list[tuple[int, int]] = []
        for kind, gold in labels:
            if kind not in predicted and not (code != "en" or kind in ("ref", "court")):
                continue
            pool = predicted.get(kind, [])
            near = [i for i, p in enumerate(pool) if p[0] < gold["end"] and gold["start"] < p[1]]
            near.sort(
                key=lambda i: (
                    not correct(code, kind, gold, pool[i][3]),
                    (kind, i) in used,
                    abs(pool[i][0] - gold["start"]),
                )
            )
            used |= {(kind, i) for i in near[:1]}
            if gold.get("optional") or any(a < gold["end"] and gold["start"] < b for a, b in skip):
                used |= {(kind, i) for i in near}
                continue
            hit = bool(near)
            if kind == "ref" and len(re.findall(r"\d/\d\d(?!\d)", gold["text"])) > 1:
                joint.append((gold["start"], gold["end"]))  # one label for several joined cases
            right = hit and correct(code, kind, gold, pool[near[0]][3])
            totals[kind][0] += 1
            totals[kind][1] += hit
            totals[kind][2] += right
            if not right:
                got = pool[near[0]] if hit else None
                notes.append(
                    (
                        kind,
                        f"{'WRONG' if hit else 'MISS '} {row['id']} {kind} {gold['text']!r} want {gold.get('work_id', gold.get('value'))} {gold.get('pinpoint', '')} got {got and (text[got[0] : got[1]], got[3])}",
                    )
                )
        for kind, pool in predicted.items():
            for i, (start, end, sort, value) in enumerate(pool):
                if (kind, i) in used or any(a < end and start < b for a, b in skip):
                    continue
                if kind == "ref" and sort == "other":
                    continue
                if sort == "case" and any(a <= start and end <= b for a, b in joint):
                    continue
                totals[kind][3] += 1
                notes.append(
                    (
                        kind,
                        f"FALSE {row['id']} {kind} {text[start:end]!r} {value} in …{text[max(0, start - 30) : end + 30]!r}",
                    )
                )
    for kind, (labels_, hits, rights, false) in sorted(totals.items()):
        recall = hits / labels_ if labels_ else 0
        value = rights / labels_ if labels_ else 0
        precision = hits / (hits + false) if hits + false else 0
        print(
            f"{code} {kind:13}{labels_:7}{hits:7}{rights:7}{false:7}{recall:9.1%}{value:8.1%}{precision:11.1%}"
        )
    for _, note in [n for n in notes if not args.kind or n[0] in args.kind][: args.show]:
        print("  ", note)


if __name__ == "__main__":
    main()
