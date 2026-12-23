# SPDX-License-Identifier: MIT
# ruff: noqa: E501, N806, T201
"""Turn the hand-made labels into Facts files, and check every answer key.

    python build.py            # write <name>.facts.json for every contract
    python build.py --check    # write nothing, fail if a file is out of date
    python build.py --only dev # just one side of split.json
    python build.py --folder gold2 # another set, in a folder beside this one

Standard library only. ``labels/<name>.json`` holds the labels of one contract,
in a file each so that work on "dev" never puts "holdout" on the screen. Labels
hold no offsets. Each piece of text is an *anchor*:

    {"clause": "5.1(b)", "quote": "Supplier", "in": "If the Supplier fails"}

The quote must occur exactly once in "in", and "in" exactly once in the clause.
Without "in", the quote itself must be unique in the clause. A null clause is
the text before the first clause. Anything missing or ambiguous stops the build.
Uses of terms and mentions of parties are every whole-word, case-sensitive,
longest match of the listed forms outside headings, and the label states how
many there must be.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOLDER = HERE  # the set being built; --folder changes it


def _load_facts():
    """Load facts.py by path, so nothing else in the package is imported."""
    path = HERE.parents[2] / "lexnext" / "graph" / "facts.py"
    spec = importlib.util.spec_from_file_location("_gold_facts", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


F = _load_facts()


class LabelError(ValueError):
    pass


def occurrences(text, quote, start, end):
    found, at = [], text.find(quote, start, end)
    while at >= 0:
        found.append(at)
        at = text.find(quote, at + 1, end)
    return found


def only(text, quote, start, end, where):
    found = occurrences(text, quote, start, end)
    if len(found) != 1:
        raise LabelError(f"{where}: {quote!r} occurs {len(found)} times, must be exactly 1")
    return found[0]


def line_start(text, quote, start, end, where):
    found = [i for i in occurrences(text, quote, start, end) if i == 0 or text[i - 1] == "\n"]
    if len(found) != 1:
        raise LabelError(f"{where}: {quote!r} starts {len(found)} lines, must be exactly 1")
    return found[0]


class Builder:
    def __init__(self, name):
        self.name = name
        self.text = (FOLDER / f"{name}.txt").read_text(encoding="utf-8")
        self.labels = json.loads((FOLDER / "labels" / f"{name}.json").read_text(encoding="utf-8"))
        self.spans = {}

    def anchor(self, a, where):
        if a["clause"] is None:
            lo, hi = 0, self.first_clause
        else:
            lo, hi = self.spans[a["clause"]]
        where = f"{self.name} {where} in clause {a['clause']}"
        if "in" in a:
            lo = only(self.text, a["in"], lo, hi, where)
            hi = lo + len(a["in"])
        at = only(self.text, a["quote"], lo, hi, where)
        return (at, at + len(a["quote"]))

    def clauses(self):
        out, self.headings = [], []
        labels = {c["id"]: c["label"] for c in self.labels["clauses"]}
        for c in self.labels["clauses"]:
            where = f"{self.name} clause {c['label']}"
            lo, hi = self.spans[labels[c["parent"]]] if c["parent"] else (0, len(self.text))
            start = line_start(self.text, c["starts"], lo, hi, where)
            end = only(self.text, c["ends"], start, hi, where) + len(c["ends"])
            if c["label"] in self.spans:
                raise LabelError(f"{where}: label used twice")
            self.spans[c["label"]] = (start, end)
            if c["heading"]:
                at = self.text.find(c["heading"], start, end)
                if at < 0:
                    raise LabelError(f"{where}: heading not found")
                self.headings.append((at, at + len(c["heading"])))
            out.append(
                F.Clause(
                    id=c["id"],
                    start=start,
                    end=end,
                    label=c["label"],
                    heading=c["heading"],
                    parent=c["parent"],
                )
            )
        self.first_clause = min(s for s, _ in self.spans.values())
        return tuple(out)

    def scan(self, form_owner):
        """Longest whole-word match of every form, outside headings."""
        forms = sorted(form_owner, key=len, reverse=True)
        pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, forms)) + r")(?!\w)")
        hits = {}
        for m in pattern.finditer(self.text):
            if any(s <= m.start() < e for s, e in self.headings):
                continue
            for owner in form_owner[m.group()]:
                hits.setdefault(owner, []).append(m.span())
        return hits

    def build(self):
        L = self.labels
        clauses = self.clauses()
        owners = {}
        for p in L["parties"]:
            for form in p["forms"]:
                owners.setdefault(form, []).append(p["id"])
        for t in L["terms"]:
            for form in t["forms"]:
                owners.setdefault(form, []).append(t["id"])
        hits = self.scan(owners)

        def counted(item, spans):
            if len(spans) != item["count"]:
                raise LabelError(
                    f"{self.name} {item['id']}: found {len(spans)} matches, label says {item['count']}"
                )
            return tuple(spans)

        def one(item, key):
            return self.anchor(item[key], f"{item['id']} {key}") if item.get(key) else None

        def many(item, key):
            return tuple(self.anchor(a, f"{item['id']} {key}") for a in item.get(key, ()))

        parties, terms, refs, norms, deadlines, amounts = [], [], [], [], [], []
        for p in L["parties"]:
            s, e = one(p, "at")
            parties.append(
                F.Party(
                    id=p["id"],
                    start=s,
                    end=e,
                    name=p["name"],
                    aliases=tuple(p["aliases"]),
                    mentions=counted(p, hits.get(p["id"], [])),
                )
            )
        for t in L["terms"]:
            s, e = one(t, "at")
            uses = [h for h in hits.get(t["id"], []) if not s <= h[0] < e]
            terms.append(F.Term(id=t["id"], start=s, end=e, term=t["term"], uses=counted(t, uses)))
        label_id = {c.label: c.id for c in clauses}
        for r in L["references"]:
            s, e = one(r, "at")
            refs.append(
                F.Reference(
                    id=r["id"],
                    start=s,
                    end=e,
                    relation=r["relation"],
                    targets=tuple(label_id[x] for x in r["targets"]),
                )
            )
        for n in L["norms"]:
            s, e = one(n, "at")
            norms.append(
                F.Norm(
                    id=n["id"],
                    start=s,
                    end=e,
                    kind=n["kind"],
                    bearer=one(n, "bearer"),
                    action=one(n, "action"),
                    **{
                        k: many(n, k)
                        for k in ("counterparties", "conditions", "exceptions", "timing")
                    },
                )
            )
        for d in L["deadlines"]:
            s, e = one(d, "at")
            deadlines.append(
                F.Deadline(
                    id=d["id"],
                    start=s,
                    end=e,
                    relation=d["relation"],
                    value=d.get("value"),
                    unit=d.get("unit"),
                    date=d.get("date"),
                    trigger=one(d, "trigger"),
                )
            )
        for a in L["amounts"]:
            s, e = one(a, "at")
            amounts.append(
                F.Amount(
                    id=a["id"],
                    start=s,
                    end=e,
                    base=one(a, "base"),
                    **{
                        k: a.get(k) for k in ("kind", "value", "currency", "per", "cap", "cap_unit")
                    },
                )
            )
        facts = F.Facts(
            doc=self.name,
            text=self.text,
            title=L["title"],
            date=L["date"],
            clauses=clauses,
            parties=tuple(parties),
            terms=tuple(terms),
            references=tuple(refs),
            norms=tuple(norms),
            deadlines=tuple(deadlines),
            amounts=tuple(amounts),
        )
        facts.check()
        return facts


def check_keys(facts, links, questions):
    """Every id in links.json and questions.json must be a fact of the right kind."""
    ids = {
        k: {f.id for f in getattr(facts, k)}
        for k in ("norms", "parties", "deadlines", "amounts", "clauses")
    }

    def need(kind, values, where):
        bad = set(values) - ids[kind]
        if bad:
            raise LabelError(f"{facts.doc} {where}: not in {kind}: {sorted(bad)}")

    for key, kind in (
        ("bound", "parties"),
        ("implied_bound", "parties"),
        ("due", "deadlines"),
        ("amount", "amounts"),
    ):
        need("norms", links[key], key)
        for v in links[key].values():
            need(kind, v, key)
    if set(links["bound"]) != ids["norms"]:
        raise LabelError(
            f"{facts.doc}: every norm needs a 'bound' entry, empty if the text names no one"
        )
    need("norms", links["on_breach"], "on_breach")
    for source, targets in links["on_breach"].items():
        need("norms", [t["norm"] for t in targets], "on_breach")
        if any(
            t["scope"] not in ("duty", "clause", "agreement") or t["norm"] == source
            for t in targets
        ):
            raise LabelError(f"{facts.doc} on_breach {source}: bad scope or self link")
    need("clauses", links["overrides"], "overrides")
    for v in links["overrides"].values():
        need("clauses", v, "overrides")
    need("amounts", links["limits"], "limits")
    for v in links["limits"].values():
        need("norms", v, "limits")
    for q in questions:
        for key in ("duties", "consequences", "general_consequences", "implied"):
            need("norms", q[key] or (), f"question {q['question']!r}")
        if not q["answerable"] and (q["duties"] or q["consequences"]):
            raise LabelError(
                f"{facts.doc} question {q['question']!r}: unanswerable but has an answer"
            )


def lines(data):
    """Write each record on a line of its own, so that a change shows as one line."""
    out = []
    for key, value in data.items():
        if isinstance(value, list | tuple) and value:
            rows = ",\n".join(f"  {json.dumps(v, ensure_ascii=False)}" for v in value)
            out.append(f" {json.dumps(key)}: [\n{rows}\n ]")
        else:
            out.append(f" {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}")
    return "{\n" + ",\n".join(out) + "\n}\n"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", choices=("dev", "holdout"))
    ap.add_argument("--folder", default=HERE.name, help="a set beside this folder, such as gold2")
    args = ap.parse_args()
    global FOLDER  # noqa: PLW0603 - set once, before anything is read
    FOLDER = HERE.parent / args.folder
    split = json.loads((FOLDER / "split.json").read_text(encoding="utf-8"))
    links = json.loads((FOLDER / "links.json").read_text(encoding="utf-8"))
    questions = json.loads((FOLDER / "questions.json").read_text(encoding="utf-8"))
    for side in (args.only,) if args.only else ("dev", "holdout"):
        for name in split[side]:
            facts = Builder(name).build()
            check_keys(facts, links[name], [q for q in questions if q["contract"] == name])
            out, target = lines(facts.to_dict()), FOLDER / f"{name}.facts.json"
            if F.Facts.from_json(out) != facts:
                raise LabelError(f"{name}: does not survive saving and loading")
            if args.check:
                if not target.exists() or target.read_text(encoding="utf-8") != out:
                    raise LabelError(f"{target.name} is out of date, run build.py")
            else:
                target.write_text(out, encoding="utf-8")
            print(
                f"{side:8} {name:20}",
                " ".join(
                    f"{k}={len(getattr(facts, k))}"
                    for k in (
                        "clauses",
                        "parties",
                        "terms",
                        "references",
                        "norms",
                        "deadlines",
                        "amounts",
                    )
                ),
            )


if __name__ == "__main__":
    try:
        main()
    except LabelError as error:
        sys.exit(f"LABEL ERROR: {error}")
