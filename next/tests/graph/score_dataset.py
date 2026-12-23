# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Score the graph on the labelled real contracts in ``next/dataset``.

    python score_dataset.py DATASET               # links on the labelled facts, dev split
    python score_dataset.py DATASET --from-text   # everything from the text, dev split
    python score_dataset.py DATASET --split test  # totals only
    python score_dataset.py DATASET -v            # each error, for dev only

DATASET is the folder that holds ``labels/`` and ``texts/``. The labels say who
bears a duty, but not which words say so. The converter gives the graph the
subject before "shall" and nothing about who that is. It gives no hint of which
deadline belongs to which duty either. So both are the graph's own work.
"""

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lexnext.graph import (
    Amount,
    Clause,
    Deadline,
    Facts,
    Norm,
    Party,
    Reference,
    Term,
    facts_from_result,
)

sys.path.insert(0, str(Path(__file__).parent))
from score_end_to_end import PARTS, measure, show

UNTYPED = {"until": "during"}  # the graph has no "until"
UNITS = {"quarter": ("month", 3)}
PER = {"hour", "day", "week", "month", "year", "business_day"}
JOINS = re.compile(r"\b(?:and|or|nor|but|then|also)[\s,;]*(?:\([a-z0-9]+\)\s*)?$", re.I)
STOP = re.compile(r"[.;:](?=\s)|\n\s*\n")
BREAK = re.compile(r"[,;:]|\n\s*\n|\.\s|\b(?:and|but|that|then|provided)\b", re.I)


def place(at):
    return (at["start"], at["end"])


def subject(text, left, trigger):
    """Return the words before "shall", back to the last break that leaves any."""
    end = left + len(text[left:trigger].rstrip(" \t\n,"))
    words = text[left:end]
    # "The Supplier, at its own cost, shall": the subject is before the aside.
    if words.endswith(")") or (words.count(",") and text[left:trigger].rstrip().endswith(",")):
        words = re.sub(r"(?:,[^,]{1,80}|\s*\([^()]*\))$", "", words)
        end = left + len(words)
    start = left
    for cut in BREAK.finditer(words):
        joint = cut[0].lower() == "and" and left + cut.start() - start < 60
        if re.search(r"\w{2}", words[cut.end() :]) and not joint:  # "the Buyer and the Agent"
            start = left + cut.end()
    start += len(text[start:end]) - len(text[start:end].lstrip(' \t\n"\u201c('))
    return (start, end) if start < end else None


def convert(data, text):
    """Return the labelled facts, and the links that the labels say they have."""
    for layer in ("clauses", "norms", "deadlines", "conditions", "amounts"):
        for item in data.get(layer, ()):
            at = item.get("at") or item["action"]
            if text[at["start"] : at["end"]] != at["quote"]:
                raise ValueError(f"{data['id']}: {item['id']} is not where its label says")
    places = {
        i["id"]: place(i["at"])
        for layer in ("conditions", "deadlines", "times", "amounts")
        for i in data.get(layer, ())
    }
    clauses = {c["id"] for c in data["clauses"]}
    times = {t["id"]: t for t in data.get("times", ())}
    amounts = {a["id"]: a for a in data.get("amounts", ())}
    facts = Facts(
        doc=data["id"],
        text=text,
        title=data.get("title", ""),
        clauses=tuple(
            Clause(
                id=c["id"], start=c["at"]["start"], end=c["at"]["end"], label=c["label"],
                heading=c.get("heading", ""), parent=c.get("parent"),
            )
            for c in data["clauses"]
        ),
        parties=tuple(
            Party(
                id=p["id"], start=p["at"]["start"], end=p["at"]["end"], name=p["name"],
                aliases=tuple(dict.fromkeys(filter(None, [*p.get("aliases", ()), p.get("role")]))),
                mentions=tuple(place(m) for m in p.get("mentions", ())),
            )
            for p in data["parties"]
        ),
        terms=tuple(term(d) for d in data.get("definitions", ())),
        references=tuple(
            Reference(
                id=r["id"], start=r["at"]["start"], end=r["at"]["end"], relation=r["relation"],
                targets=tuple(t for t in r.get("targets", ()) if t in clauses),
            )
            for r in data.get("references", ())
        ),
        norms=tuple(norms(data, text, places)),
        deadlines=tuple(deadline(d, times) for d in data.get("deadlines", ())),
        amounts=tuple(amount(a, amounts) for a in data.get("amounts", ())),
    )  # fmt: skip
    facts.check()
    return facts, links(data, facts)


def term(d):
    spots = [place(d["term"])] + ([] if d.get("party") else [place(d["meaning"])])
    start, end = min(s for s, _ in spots), max(e for _, e in spots)
    if end - start > 1500:  # a label far from what it names
        start, end = place(d["term"])
    uses = tuple(place(u) for u in d.get("uses", ()) if place(u) != place(d["term"]))
    return Term(id=d["id"], start=start, end=end, term=d["term"]["quote"], uses=uses)


def norms(data, text, places):
    """Yield the duties, each from its subject to where its sentence or the next duty begins."""
    actions = sorted(n["action"]["start"] for n in data["norms"])
    first = {}
    for n in sorted(data["norms"], key=lambda n: n["action"]["start"]):
        if n.get("trigger"):
            first.setdefault(n["trigger"]["start"], n["id"])
    kinds = {x["id"]: x["kind"] for x in data.get("conditions", ())}
    last = (0, None)
    for n in sorted(data["norms"], key=lambda n: (n.get("trigger") or n["action"])["start"]):
        act = place(n["action"])
        around = [places[x] for x in n.get("conditions", ())]
        who = None
        start, end = act
        if n.get("trigger"):
            said = place(n["trigger"])
            stops = [m.end() for m in STOP.finditer(text, max(0, said[0] - 600), said[0])]
            sentence = max([0, said[0] - 600, *stops])
            left = max([sentence, *(e for _, e in around if e <= said[0])])
            who = subject(text, left, said[0])
            # "The Buyer shall inspect the Goods and shall pay": the same subject again.
            if last[0] >= sentence and JOINS.search(text[sentence : said[0]]):
                who = last[1]
            last = (act[1], who)
            if first[said[0]] == n["id"]:
                # Words that open the sentence, "During the Term, ...", belong to its first duty.
                opens = not any(sentence <= a < said[0] for a in actions)
                start = min(start, sentence if opens else who[0] if who else said[0])
        for s, e in around:
            gap = text[e:start] if e <= start else text[end:s] if s >= end else ""
            if len(gap) < 80 and not STOP.search(gap):
                start, end = min(start, s), max(end, e)
        stop = STOP.search(text, end)
        limit = min([len(text), *(a for a in actions if a >= end)])
        if stop:
            limit = min(limit, stop.start())
        yield Norm(
            id=n["id"], start=start, end=max(end, limit), kind=n["type"],
            bearer=who, action=act,
            conditions=tuple(places[x] for x in n.get("conditions", ()) if kinds[x] == "condition"),
            exceptions=tuple(places[x] for x in n.get("conditions", ()) if kinds[x] == "exception"),
        )  # fmt: skip


def deadline(d, times):
    value = unit = day = None
    for t in (times[i] for i in d.get("times", ()) if "value" in times[i]):
        if t["kind"] == "date":
            day = day or t["value"]
        elif unit is None and "unit" in t:
            unit, by = UNITS.get(t["unit"], (t["unit"], 1))
            value = float(t["value"]) * by
    return Deadline(
        id=d["id"], start=d["at"]["start"], end=d["at"]["end"],
        relation=UNTYPED.get(d["relation"], d["relation"]), value=value, unit=unit,
        date=day if value is None else None, trigger=place(d["anchor"]) if "anchor" in d else None,
    )  # fmt: skip


def amount(a, amounts):
    top = amounts.get(a.get("cap"), {})
    base = a.get("base")
    return Amount(
        id=a["id"], start=a["at"]["start"], end=a["at"]["end"], kind=a["kind"],
        value=a.get("value"), currency=a.get("currency"),
        per=a["per"] if a.get("per") in PER else None,
        base=place(base) if isinstance(base, dict) else None, cap=top.get("value"),
        cap_unit=("currency" if top.get("currency") else "percent") if top.get("value") else None,
    )  # fmt: skip


def links(data, facts):
    out = {"bound": {}, "due": {}, "amount": {}, "on_breach": {}}
    for n in data["norms"]:
        for key, name in (("bound", "bearers"), ("due", "deadlines"), ("amount", "amounts")):
            out[key][n["id"]] = list(n.get(name, ()))
    within = {c.id: c.range for c in facts.clauses}
    for q in data.get("consequences", ()):
        if q["scope"] == "duty":
            duties = [q["duty"]]
        elif q["scope"] == "clause":
            s, e = within[q["clause"]]
            duties = [
                n.id for n in facts.norms
                if s <= n.start < e and n.id != q["norm"]
                and n.kind in {"obligation", "prohibition"}
            ]  # fmt: skip
        else:
            duties = ["any"]
        for duty in duties:
            out["on_breach"].setdefault(duty, []).append({"norm": q["norm"], "scope": q["scope"]})
    return out


def one(job):
    path, from_text = job
    data = json.loads(path.read_text(encoding="utf-8"))
    text = (path.parent.parent / "texts" / f"{data['id']}.txt").read_text(encoding="utf-8")
    gold, key = convert(data, text)
    if from_text:
        import lexnext

        facts = facts_from_result(lexnext.extract(lexnext.Document(text), locale="en"))
        return data["id"], *measure(gold, key, facts, PARTS)
    return data["id"], *measure(gold, key, gold, PARTS, {n.id: n.id for n in gold.norms})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--from-text", action="store_true")
    parser.add_argument("-v", action="store_true", dest="verbose")
    args = parser.parse_args()
    if args.verbose and args.split != "dev":
        parser.error("errors are shown for the dev split only")
    jobs = [
        (path, args.from_text)
        for path in sorted((args.dataset / "labels").glob("*.json"))
        if json.loads(path.read_text(encoding="utf-8"))["split"] == args.split
    ]
    total = Counter()
    with ProcessPoolExecutor() as pool:
        for name, count, errors in pool.map(one, jobs):
            total.update(count)
            if args.verbose:
                for error in errors:
                    print(name, *error)
    print(f"{args.split}: {len(jobs)} contracts")
    show(total)


if __name__ == "__main__":
    main()
