# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Score the graph from raw text, with every extractor that is installed.

    python score_end_to_end.py           # totals
    python score_end_to_end.py --swap    # and what each layer costs, by using gold for it
    python score_end_to_end.py -v NAME   # what went wrong in one contract

A duty is found when an extracted one covers at least half of its action. Each
extracted duty can match one labelled duty only, and the best overlaps go first.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import lexnext
from lexnext.graph import Facts, build_graph, facts_from_result

HERE = Path(__file__).parent
FOLDERS = ("gold", "gold2")
LAYERS = {
    "norms": ("norms",),
    "parties": ("parties",),
    "deadlines": ("deadlines",),
    "amounts": ("amounts",),
    "terms": ("terms",),
    # References point at clause ids, so those two change together.
    "clauses": ("clauses", "references"),
}
DETAILS = {  # of the duties that were found, not the ones that were missed
    "norm actors": ("bearer",),
    "norm conditions": ("conditions", "exceptions"),
    "norm timing": ("timing",),
}
PARTS = ("bearer", "deadlines", "amounts", "on_breach", "any_breach")


def shared(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def match(gold, made):
    """Pair ranges one to one: ``{id: range}`` twice, gives ``{gold id: made id}``."""
    pairs = []
    for g, want in gold.items():
        for m, got in made.items():
            both = shared(want, got)
            if both * 2 >= want[1] - want[0]:
                joined = max(want[1], got[1]) - min(want[0], got[0])
                pairs.append((-both / joined, g, m))
    out, used = {}, set()
    for _, g, m in sorted(pairs):
        if g not in out and m not in used:
            out[g] = m
            used.add(m)
    return out


def action(norm):
    return norm.action or norm.range


def same_party(party, others):
    """Return the labelled party that an extracted one is, by any shared name."""

    def names(p):
        return {n.lower().removeprefix("the ") for n in (p.name, *p.aliases)}

    return {o.id for o in others if names(party) & names(o)}


def limit_of(d):
    return d.date or (d.value, d.unit)


def measure(gold, links, facts, want=PARTS, pair=None):  # noqa: PLR0915
    """Count what came out right. ``links`` holds the answer key for ``gold``."""
    graph = build_graph(facts)
    count = Counter()
    errors = []
    if pair is None:
        pair = match({n.id: action(n) for n in gold.norms}, {n.id: action(n) for n in facts.norms})
    back = {m: g for g, m in pair.items()}
    count["norms want"], count["norms made"] = len(gold.norms), len(facts.norms)
    count["norms right"] = len(pair)
    who = {p.id: same_party(p, gold.parties) for p in facts.parties}
    good = {n.id: n.id in pair for n in gold.norms}
    lost = [n for n in gold.norms if not good[n.id]]
    errors += [("norm missed", n.id, gold.text[n.start : n.end]) for n in lost]

    bound = links["bound"]
    for norm in gold.norms if "bearer" in want else ():
        expected = set(bound.get(norm.id, ()))
        if not expected:
            continue
        count["bearer want"] += 1
        got = {g for e in graph.out(pair.get(norm.id, ""), "bound") for g in who.get(e.target, ())}
        count["bearer made"] += bool(got)
        if got == expected:
            count["bearer right"] += 1
        else:
            good[norm.id] = False
            if norm.id not in pair:
                count["bearer lost, norm missed"] += 1
            else:
                mine = next(n for n in facts.norms if n.id == pair[norm.id])
                cause = "wrong party" if got else "party unknown" if mine.bearer else "no actor"
                count[f"bearer lost, {cause}"] += 1
                errors.append(("bearer", cause, norm.id, sorted(got), sorted(expected)))

    for name, key, golds, mades, value in (
        ("deadlines", "due", gold.deadlines, facts.deadlines, limit_of),
        ("amounts", "amount", gold.amounts, facts.amounts, lambda a: (a.value, a.currency)),
    ):
        if name not in want:
            continue
        there, here = {g.id: g for g in golds}, {m.id: m for m in mades}
        for norm in gold.norms:
            expected = [there[i] for i in links[key].get(norm.id, ()) if i in there]
            got = [here[e.target] for e in graph.out(pair.get(norm.id, ""), key)]
            got = list({m.id: m for m in got}.values())
            count[f"{name} want"] += len(expected)
            count[f"{name} made"] += len(got)
            for one in expected:
                near = [m for m in got if shared(m.range, one.range)]
                hit = next((m for m in near if value(m) == value(one)), None)
                if hit:
                    got.remove(hit)
                    count[f"{name} right"] += 1
                    continue
                good[norm.id] = False
                if norm.id not in pair:
                    cause = "norm missed"
                elif near:
                    cause = "wrong value"
                elif any(shared(m.range, one.range) and value(m) == value(one) for m in mades):
                    cause = "not linked"
                else:
                    cause = "not extracted"
                count[f"{name} lost, {cause}"] += 1
                if cause != "norm missed":
                    errors.append((name, cause, norm.id, gold.text[one.start : one.end]))
            errors += [(name, "extra", norm.id, facts.text[m.start : m.end]) for m in got]
            if got:
                good[norm.id] = False

    if "on_breach" in want:
        expected = {
            (duty, item["norm"])
            for duty, items in links["on_breach"].items()
            for item in items
            if item["scope"] != "agreement"
        }
        got = {
            (back.get(e.source, e.source), back.get(e.target, e.target))
            for e in graph.edges("on_breach")
            if e.attrs.get("scope") != "agreement" and e.attrs.get("certain", True)
        }
        count["on_breach want"], count["on_breach made"] = len(expected), len(got)
        count["on_breach right"] = len(expected & got)
        for a, b in expected - got:
            cause = "not linked" if a in pair and b in pair else "norm missed"
            count[f"on_breach lost, {cause}"] += 1
            good[a] = False
            errors.append(("on_breach", cause, a, b))
        errors += [("on_breach", "extra", a, b) for a, b in got - expected]
        for a, _ in got - expected:
            if a in good:
                good[a] = False
    if "any_breach" in want:  # remedies for breach of the whole contract, whichever duty it is
        expected = {
            i["norm"] for items in links["on_breach"].values() for i in items
            if i["scope"] == "agreement"
        }  # fmt: skip
        got = {
            back.get(e.target, e.target)
            for e in graph.edges("on_breach")
            if e.attrs.get("scope") == "agreement"
        }
        count["any_breach want"], count["any_breach made"] = len(expected), len(got)
        count["any_breach right"] = len(expected & got)
        errors += [("any_breach", "missed", n) for n in expected - got]
        errors += [("any_breach", "extra", n) for n in got - expected]
    count["whole want"], count["whole right"] = len(good), sum(good.values())
    count["whole made"] = len(facts.norms)
    return count, errors


def with_details(gold, facts, fields):
    pair = match({n.id: action(n) for n in gold.norms}, {n.id: action(n) for n in facts.norms})
    theirs = {m: next(n for n in gold.norms if n.id == g) for g, m in pair.items()}
    norms = tuple(
        replace(n, **{f: getattr(theirs[n.id], f) for f in fields}) if n.id in theirs else n
        for n in facts.norms
    )
    return replace(facts, norms=norms)


def rate(count, name):
    right, made, want = (count[f"{name} {k}"] for k in ("right", "made", "want"))
    p, r = right / made if made else 0.0, right / want if want else 0.0
    return p, r, 2 * p * r / (p + r) if right else 0.0


def show(count):
    for name in ("norms", *PARTS, "whole"):
        if count[f"{name} want"]:
            p, r, f1 = rate(count, name)
            print(
                f"  {name:10} right {count[f'{name} right']:4} of {count[f'{name} want']:4}"
                f"   P {p:.3f}  R {r:.3f}  F1 {f1:.3f}"
            )
    for key, number in sorted(count.items()):
        if " lost, " in key:
            print(f"    {key}: {number}")


def one(job):
    folder, name, swap = job
    place = HERE / folder
    gold = Facts.from_json((place / f"{name}.facts.json").read_text(encoding="utf-8"))
    links = json.loads((place / "links.json").read_text(encoding="utf-8"))[name]
    facts = facts_from_result(lexnext.extract(lexnext.Document(gold.text), locale="en"))
    counts = {"": measure(gold, links, facts)}
    for layer, fields in LAYERS.items() if swap else ():
        better = replace(facts, **{f: getattr(gold, f) for f in fields})
        counts[layer] = measure(gold, links, better)
    for layer, fields in DETAILS.items() if swap else ():
        counts[layer] = measure(gold, links, with_details(gold, facts, fields))
    return folder, name, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("-v", action="store_true", dest="verbose")
    args = parser.parse_args()
    jobs = [
        (folder, path.name.removesuffix(".facts.json"), args.swap)
        for folder in FOLDERS
        for path in sorted((HERE / folder).glob("*.facts.json"))
    ]
    jobs = [j for j in jobs if not args.names or j[1] in args.names]
    totals = {}
    with ProcessPoolExecutor() as pool:
        for folder, name, counts in pool.map(one, jobs):
            for layer, (count, errors) in counts.items():
                for group in (folder, "all") if not layer else ("all",):
                    totals.setdefault((group, layer), Counter()).update(count)
                if args.verbose and not layer:
                    for error in errors:
                        print(name, *error)
    for folder in (*FOLDERS, "all"):
        if (folder, "") in totals:
            print(f"{folder}:")
            show(totals[folder, ""])
    if args.swap:
        print("F1 when one layer comes from the labels:")
        for layer in ("", *LAYERS, *DETAILS):
            row = "  ".join(
                f"{n} {rate(totals['all', layer], n)[2]:.3f}" for n in ("norms", *PARTS)
            )
            whole = rate(totals["all", layer], "whole")[1]
            print(f"  {layer or 'as extracted':15} {row}  whole {whole:.3f}")


if __name__ == "__main__":
    main()
