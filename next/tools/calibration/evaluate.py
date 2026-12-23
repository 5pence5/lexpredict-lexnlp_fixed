"""Check confidences and promises on contracts that took no part in making them.

Reads what ``cuad/run.sh`` wrote. Everything is measured and certified on dev.

    python tools/calibration/evaluate.py OUT --split check   # inside dev, for development
    python tools/calibration/evaluate.py OUT --split test    # once, at the end
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[2]))

from lexnext import Span
from lexnext.calibration import (
    Claim,
    ConfidenceModel,
    Fact,
    Observation,
    Quality,
    Scored,
    Source,
    build_reviewer,
    certify,
    fit,
    interval,
    limit_missed,
    mix_change,
    quality,
    reliability,
    split_units,
)
from lexnext.calibration.algebra import logit, sigmoid
from lexnext.calibration.certify import Per, Policy, tally
from lexnext.calibration.observations import MAX_SUPPORT, overlapping

ERRORS = (0.05, 0.1, 0.15, 0.2)
PER: tuple[Per, ...] = ("all", "kind")


def read(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines file."""
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def observe_rows(rows: Iterable[dict[str, Any]]) -> list[Observation]:
    """Turn labelled candidates into observations. The company is the unit."""
    items = []
    for row in rows:
        family, _, rule = row["source"].partition("/")
        source = Source(family.split(":")[0] if rule else family, "1", row["kind"], "en")
        place = (row["doc"], row["start"], row["end"])
        items.append(
            Observation(
                row["company"],
                source,
                rule or None,
                row["score"],
                0,
                row["group"],
                row["correct"],
                place,
            )
        )
    groups: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for i, item in enumerate(items):
        groups[(rows_doc(item), item.source.kind)].append(i)
    finders: list[set[object]] = [set() for _ in items]
    for members in groups.values():
        spans = [Span(*(items[i].place or ("", 0, 0))[1:]) for i in members]
        for a, b in overlapping(spans):
            one, other = members[a], members[b]
            finders[one].add((items[other].source, items[other].rule_id))
            finders[other].add((items[one].source, items[one].rule_id))
    return [
        replace(o, support=min(MAX_SUPPORT, len(f - {(o.source, o.rule_id)})))
        for o, f in zip(items, finders, strict=True)
    ]


def rows_doc(item: Observation) -> str:
    """Return the document of an observation."""
    return item.place[0] if item.place else ""


def score_claims(claims: Iterable[Claim]) -> list[Scored]:
    """Pair confidences with outcomes."""
    return [Scored(c.confidence, bool(c.item.correct), c.item.unit) for c in claims]


def platt(items: Sequence[Observation]) -> Callable[[float], float]:
    """Fit the usual two-number correction of one model's scores."""
    a, b = 1.0, 0.0
    data = [(logit(o.raw_score or 0.0), float(bool(o.correct))) for o in items]
    for _ in range(25):
        g = [0.0, 0.0]
        h = [1e-6, 0.0, 1e-6]
        for x, y in data:
            p = sigmoid(a * x + b)
            g[0] += (y - p) * x
            g[1] += y - p
            w = p * (1 - p)
            h[0] += w * x * x
            h[1] += w * x
            h[2] += w
        det = h[0] * h[2] - h[1] ** 2
        a += (h[2] * g[0] - h[1] * g[1]) / det
        b += (h[0] * g[1] - h[1] * g[0]) / det
    return lambda s: sigmoid(a * logit(s) + b)


def show(name: str, items: Sequence[Scored]) -> Quality:
    """Print one line of quality measures."""
    q = quality(items)
    low, high = interval(items, lambda x: quality(x).calibration_error, draws=100)
    print(
        f"{name:42} n={q.count:6} gap={q.calibration_error:.3f} [{low:.3f}, {high:.3f}] "
        f"brier={q.brier:.4f} log={q.log_loss:.4f}"
    )
    return q


def by_part(items: Iterable[Scored], part: Callable[[int], str]) -> dict[str, Quality]:
    """Return the quality of each part of the claims."""
    groups: defaultdict[str, list[Scored]] = defaultdict(list)
    for i, item in enumerate(items):
        groups[part(i)].append(item)
    return {name: quality(group, 5) for name, group in sorted(groups.items())}


def promise(policy: Policy, claims: Sequence[Claim]) -> str:
    """Describe what a policy did on new contracts."""
    accepted = [c for c in claims if policy.accepts(c)]
    proven = sum(c.threshold is not None for c in policy.certificates)
    if not accepted:
        return "refused: " + policy.certificates[0].reason
    cap = policy.certificates[0].cap
    promised = weight = 0.0
    for t in tally(accepted, 0.0, lambda c: c.item.unit):
        count = min(t.accepted, cap)
        promised += count * t.wrong / t.accepted
        weight += count
    wrong = sum(not c.item.correct for c in accepted)
    good = sum(bool(c.item.correct) for c in claims)
    return (
        f"{proven} proven, cap {cap:g}, accepted {len(accepted)} of {len(claims)}, "
        f"wrong {wrong / len(accepted):.3f}, as promised {promised / weight:.3f}, "
        f"right claims accepted {(len(accepted) - wrong) / good:.3f}"
    )


def unseen_type(
    name: str, dev: Sequence[Observation], test: Sequence[Observation]
) -> dict[str, Any]:
    """Measure and certify without a contract type, then apply to it."""
    rest = [o for o in dev if o.contract_type != name]
    new = [o for o in test if o.contract_type == name]
    out: dict[str, Any] = {"name": name, "error": {}}
    fitting, checking = split_units(rest)
    model = fit(fitting, dataset="cuad-dev", date="")
    tuning, proving, claims = (model.claims(items) for items in (fitting, checking, new))
    out["scored"] = score_claims(claims)
    for error in ERRORS:
        policy = certify(tuning, proving, error=error)
        accepted = [c for c in claims if policy.accepts(c)]
        out["error"][error] = (len(accepted), sum(not c.item.correct for c in accepted))
    return out


def facts_of(
    model: ConfidenceModel,
    items: Sequence[Observation],
    rows: Sequence[dict[str, Any]],
    gold: Sequence[dict[str, Any]],
) -> list[Fact]:
    """Give every labelled span the confidence of the best right claim about it."""
    found: dict[str, float] = {}
    right = {(row["doc"], row["start"], row["end"], row["kind"]): row["gold_ids"] for row in rows}
    for claim in model.claims(items):
        if claim.item.place is not None:
            for gold_id in right.get((*claim.item.place, claim.item.source.kind), ()):
                found[gold_id] = max(found.get(gold_id, 0.0), claim.confidence)
    return [Fact(g["company"], found.get(g["gold_id"])) for g in gold]


def check_honesty(dev: Sequence[Observation], new: Sequence[Observation]) -> None:
    """Compare stated and actual, for raw scores, the usual correction and ours."""
    model = fit(dev, dataset="cuad-dev", date="")
    for extractor in ("model:clause_tfidf", "model:gliner"):
        mine = [o for o in new if o.source.extractor_id == extractor]
        curve = platt([o for o in dev if o.source.extractor_id == extractor])
        show(
            f"{extractor}: raw score",
            [Scored(o.raw_score or 0.0, bool(o.correct), o.unit) for o in mine],
        )
        show(
            f"{extractor}: Platt",
            [Scored(curve(o.raw_score or 0.0), bool(o.correct), o.unit) for o in mine],
        )
        show(f"{extractor}: ours", alone(model, mine))
    show("rules: ours", alone(model, [o for o in new if o.source.extractor_id == "rule"]))
    claims = model.claims(new)
    scored = score_claims(claims)
    show("all places: ours", scored)
    show_bins(scored)
    for label, part in (
        ("type", lambda i: claims[i].item.contract_type or ""),
        ("kind", lambda i: claims[i].item.source.kind),
    ):
        for name, q in by_part(scored, part).items():
            print(f"   {label} {name:36} n={q.count:5} gap={q.calibration_error:.3f}")


def alone(model: ConfidenceModel, items: Iterable[Observation]) -> list[Scored]:
    """Rate every claim by itself."""
    return [
        Scored(e.confidence, bool(o.correct), o.unit) for o in items if (e := model.estimate(o))
    ]


def show_bins(items: Sequence[Scored]) -> None:
    """Print stated against actual."""
    for b in reliability(items):
        print(f"   says {b.stated:.3f}  is {b.actual:.3f}  ({b.count})")


def check_promises(
    dev: Sequence[Observation],
    new: Sequence[Observation],
    out: Path,
    new_rows: Sequence[dict[str, Any]],
) -> None:
    """Certify on dev and count what happens on new contracts."""
    fitting, checking = split_units(dev)
    model = fit(fitting, dataset="cuad-dev", date="")
    tuning, proving, claims = (model.claims(items) for items in (fitting, checking, new))
    for per in PER:
        for error in ERRORS:
            policy = certify(tuning, proving, error=error, per=per)
            print(f"per {per}, error {error}: {promise(policy, claims)}")
    print("== Promise for the average unseen contract type")
    for error in ERRORS:
        reviewer = build_reviewer(
            dev, dataset="cuad-dev", date="", error=error, unit="contract_type"
        )
        print(f"error {error}: {reviewer.policy.certificates[0].reason}")

    print("== Missed facts")
    kinds = {o.source.kind for o in new}
    gold = [g for g in read(out / "gold.jsonl") if g["kind"] in kinds]
    known, fresh = ({o.unit for o in items} for items in (checking, new))
    dev_facts = facts_of(
        model,
        checking,
        read(out / "candidates_dev.jsonl"),
        [g for g in gold if g["company"] in known],
    )
    new_facts = facts_of(model, new, new_rows, [g for g in gold if g["company"] in fresh])
    for missed in (0.2, 0.25, 0.3, 0.4):
        limit = limit_missed(dev_facts, fitted_units={o.unit for o in fitting}, missed=missed)
        if limit.threshold is None:
            print(f"limit {missed}: refused; up to {limit.never_found:.3f} is never found")
            continue
        units: defaultdict[str, list[bool]] = defaultdict(list)
        for f in new_facts:
            units[f.unit].append(f.confidence is None or f.confidence < limit.threshold)
        lost = sum(sum(u) / len(u) for u in units.values()) / len(units)
        kept = sum(c.confidence >= limit.threshold for c in claims)
        print(
            f"limit {missed}: threshold {limit.threshold}, lost on new contracts {lost:.3f}, "
            f"{kept} of {len(claims)} claims left to look at"
        )
    print("== Same mix?", mix_change(proving, claims, draws=199))


def check_unseen_types(dev: Sequence[Observation], new: Sequence[Observation]) -> None:
    """Keep every contract type out in turn."""
    types = sorted({o.contract_type or "" for o in new})
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(partial(unseen_type, dev=dev, test=new), types))
    pooled = [s for r in results for s in r["scored"]]
    show("unseen types: ours", pooled)
    show_bins(pooled)
    for error in ERRORS:
        rates = {r["name"]: r["error"][error] for r in results if r["error"][error][0]}
        if not rates:
            print(f"error {error}: refused everywhere")
            continue
        accepted = sum(a for a, _ in rates.values())
        wrong = sum(w for _, w in rates.values())
        each = {name: w / a for name, (a, w) in rates.items()}
        worst = max(each, key=each.__getitem__)
        print(
            f"error {error}: accepted {accepted}, wrong {wrong / accepted:.3f}, average type "
            f"{sum(each.values()) / len(each):.3f}, above the limit "
            f"{sum(e > error for e in each.values())} of {len(each)} types, "
            f"worst {worst} {rates[worst]}"
        )


def main() -> None:
    """Run the evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=["check", "test"], required=True)
    args = parser.parse_args()
    rows = read(args.out / "candidates_dev.jsonl")
    dev = observe_rows(rows)
    if args.split == "check":
        dev, new = split_units(dev, 0.6, seed="evaluate")
        loto = new
    else:
        rows = read(args.out / "candidates_test.jsonl")
        new = observe_rows(rows)
        loto = observe_rows(
            [r for r in rows if r["source"] != "model:clause_tfidf"]
            + read(args.out / "candidates_test_loto.jsonl")
        )
    print(
        f"== Honesty: measured on {len({o.unit for o in dev})} companies, "
        f"tested on {len({o.unit for o in new})}"
    )
    check_honesty(dev, new)
    print("== Promises for new contracts of the same mix, risk 0.1")
    check_promises(dev, new, args.out, rows)
    print("== Every contract type in turn unseen")
    check_unseen_types(dev, loto)


if __name__ == "__main__":
    main()
