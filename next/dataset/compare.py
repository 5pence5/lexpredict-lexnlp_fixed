# SPDX-License-Identifier: MIT
"""Compare two label files for one contract, links included.

Used twice: to measure how far two labellers agree, and to score a program's
output against the set. Records are paired one to one, best overlap first.
A pair needs at least half of their joined length in common. Fields and links
are then compared on the pairs, and a link counts only if both ends pair up.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from .records import LAYERS, links, main_span

type Labels = Mapping[str, Any]

FIELDS = {
    "parties": ("kind",),
    "conditions": ("kind",),
    "times": ("kind", "value", "unit"),
    "deadlines": ("relation",),
    "amounts": ("kind", "value", "currency"),
    "norms": ("type",),
    "references": ("relation",),
    "consequences": ("scope",),
}
ENOUGH = 0.5


def overlap(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    shared = min(a["end"], b["end"]) - max(a["start"], b["start"])
    return max(0, shared) / (max(a["end"], b["end"]) - min(a["start"], b["start"]))


def _place(layer: str, record: dict[str, Any]) -> dict[str, Any]:
    """A clause is placed by where it starts, since its end depends on its neighbours."""
    span = main_span(layer, record)
    return {"start": span["start"], "end": span["start"] + 1} if layer == "clauses" else span


def _names(party: dict[str, Any]) -> set[str]:
    return {
        name.casefold().removeprefix("the ")
        for name in [party["name"], party.get("role", ""), *party.get("aliases", [])]
        if name
    }


def _alike(layer: str, x: dict[str, Any], y: dict[str, Any]) -> float:
    if layer == "parties":  # a party is introduced in several places, so its names decide
        shared = len(_names(x) & _names(y))
        return 0.5 + shared / 100 if shared else overlap(x["at"], y["at"])
    score = overlap(_place(layer, x), _place(layer, y))
    if layer == "norms":  # two norms can share one action, so prefer the same type
        score += 0.01 * (x["type"] == y["type"])
    if layer == "consequences":  # one failure can lead to several norms
        norms = x.get("_norm"), y.get("_norm")
        score = min(score, overlap(*norms)) if all(norms) else score  # type: ignore[arg-type]
    return score


def pair(layer: str, a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, str]:
    """Ids in ``a`` to ids in ``b``."""
    scores = [(_alike(layer, x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)]
    found: dict[str, str] = {}
    taken: set[int] = set()
    for score, i, j in sorted(scores, key=lambda s: (-s[0], s[1], s[2])):
        if score < ENOUGH:
            break
        if a[i]["id"] not in found and j not in taken:
            found[a[i]["id"]] = b[j]["id"]
            taken.add(j)
    return found


def pairs(a: Labels, b: Labels) -> dict[str, dict[str, str]]:
    out = {}
    for layer in LAYERS:
        x, y = a[layer], b[layer]
        if layer == "consequences":
            x, y = _with_norms(a), _with_norms(b)
        out[layer] = pair(layer, x, y)
    return out


def _with_norms(labels: Labels) -> list[dict[str, Any]]:
    actions = {n["id"]: n["action"] for n in labels["norms"]}
    return [{**q, "_norm": actions.get(q["norm"])} for q in labels["consequences"]]


def compare(a: Labels, b: Labels) -> Counter[str]:
    """Counts for one contract. Add the counts of many contracts, then call ``report``.

    ``<name>.both``, ``.a`` and ``.b`` are how many records or links are in both,
    in ``a`` at all, and in ``b`` at all. ``<layer>.<field>.same`` of ``.of``
    compares a field over the pairs. ``<layer>.exact`` counts equal spans.
    """
    counts: Counter[str] = Counter()
    matched = pairs(a, b)
    everything = {old: new for found in matched.values() for old, new in found.items()}
    for layer in LAYERS:
        x = {r["id"]: r for r in a[layer]}
        y = {r["id"]: r for r in b[layer]}
        counts[f"{layer}.both"] += len(matched[layer])
        counts[f"{layer}.a"] += len(x)
        counts[f"{layer}.b"] += len(y)
        for old, new in matched[layer].items():
            one, two = _place(layer, x[old]), _place(layer, y[new])
            counts[f"{layer}.exact"] += (one["start"], one["end"]) == (
                two["start"],
                two["end"],
            )
            for field in FIELDS.get(layer, ()):
                counts[f"{layer}.{field}.same"] += _same(x[old].get(field), y[new].get(field))
                counts[f"{layer}.{field}.of"] += 1
        for field in LAYERS[layer][4]:
            left = {
                (everything.get(i), everything.get(t)) if i in everything and t in everything else (i, t, "a")
                for i, t in _edges(layer, field, x.values())
            }
            right = set(_edges(layer, field, y.values()))
            counts[f"{layer}.{field}.both"] += len(left & right)
            counts[f"{layer}.{field}.a"] += len(left)
            counts[f"{layer}.{field}.b"] += len(right)
    return counts


def _edges(layer: str, field: str, records: Iterable[dict[str, Any]]) -> Iterable[tuple[str, str]]:
    return ((r["id"], target) for r in records for name, target in links(layer, r) if name == field)


def _same(x: Any, y: Any) -> bool:
    try:
        return float(x) == float(y)
    except (TypeError, ValueError):
        return x == y


def f1(counts: Mapping[str, int], name: str) -> float | None:
    total = counts[f"{name}.a"] + counts[f"{name}.b"]
    return 2 * counts[f"{name}.both"] / total if total else None


def report(counts: Counter[str]) -> str:
    """A Markdown table of agreement, or of accuracy if ``b`` is the checked answer."""

    def percent(value: float | None) -> str:
        return "" if value is None else f"{100 * value:.1f}"

    rows = [
        "| | In A | In B | In both | F1 | Same edges | Fields that agree |",
        "| --- | --: | --: | --: | --: | --: | --- |",
    ]
    for layer in LAYERS:
        both = counts[f"{layer}.both"]
        fields = ", ".join(
            f"{f} {percent(counts[f'{layer}.{f}.same'] / counts[f'{layer}.{f}.of'])}"
            for f in FIELDS.get(layer, ())
            if counts[f"{layer}.{f}.of"]
        )
        exact = percent(counts[f"{layer}.exact"] / both) if both else ""
        rows.append(
            f"| **{layer}** | {counts[f'{layer}.a']} | {counts[f'{layer}.b']} | {both} | {percent(f1(counts, layer))} | {exact} | {fields} |"
        )
        for field in LAYERS[layer][4]:
            name = f"{layer}.{field}"
            if counts[f"{name}.a"] + counts[f"{name}.b"]:
                rows.append(
                    f"| {layer} → {field} | {counts[f'{name}.a']} | {counts[f'{name}.b']} | {counts[f'{name}.both']} | {percent(f1(counts, name))} | | |"
                )
    return "\n".join(rows)


def differences(a: Labels, b: Labels) -> str:
    """Where two label files part ways, for whoever has to settle it."""

    def brief(layer: str, record: dict[str, Any]) -> str:
        words = " ".join(main_span(layer, record)["quote"].split())
        words = words if len(words) < 160 else words[:100] + " ... " + words[-50:]
        rest = {
            k: v
            for k, v in record.items()
            if k not in {"id", "at", "mentions", "uses"} and k != {"definitions": "term", "norms": "action"}.get(layer)
        }
        rest = {k: v["quote"][:120] if isinstance(v, dict) else v for k, v in rest.items()}
        return f"{record['id']} «{words}» {rest}"

    matched = pairs(a, b)
    everything = {old: new for found in matched.values() for old, new in found.items()}
    lines = []
    for layer in LAYERS:
        x = {r["id"]: r for r in a[layer]}
        y = {r["id"]: r for r in b[layer]}
        lines.append(f"## {layer}")
        lines += [f"ONLY A  {brief(layer, r)}" for i, r in x.items() if i not in matched[layer]]
        lines += [f"ONLY B  {brief(layer, r)}" for i, r in y.items() if i not in matched[layer].values()]
        for old, new in matched[layer].items():
            one, two = x[old], y[new]
            wrong = [f for f in FIELDS.get(layer, ()) if not _same(one.get(f), two.get(f))]
            if (
                _place(layer, one)["start"] != _place(layer, two)["start"]
                or _place(layer, one)["end"] != _place(layer, two)["end"]
            ):
                wrong.append("edges")
            for field in LAYERS[layer][4]:
                left = {everything.get(t, f"A:{t}") for name, t in links(layer, one) if name == field}
                if left != {t for name, t in links(layer, two) if name == field}:
                    wrong.append(field)
            if wrong:
                lines += [
                    f"DIFFER on {', '.join(wrong)}",
                    f"    A {brief(layer, one)}",
                    f"    B {brief(layer, two)}",
                ]
    return "\n".join(lines)


def against_cuad(labels: Labels, answers: Mapping[str, list[dict[str, Any]]]) -> Counter[str]:
    """How many of CUAD's human labels we cover.

    Dates must overlap a labelled date, and party names a party's mention or
    label. CUAD marks whole clauses for the rest, so for those this only shows
    that we labelled something inside the clause, not that we read it right.
    """
    dates = [t["at"] for t in labels["times"]]
    parties = [m for p in labels["parties"] for m in p["mentions"]] + [
        d[k] for d in labels["definitions"] for k in ("term", "meaning")
    ]
    inside = [n["action"] for n in labels["norms"]] + [
        r["at"] for layer in ("times", "amounts", "deadlines") for r in labels[layer]
    ]
    counts: Counter[str] = Counter()
    for category, found in answers.items():
        if category in {"Document Name", "Governing Law"}:  # not things we label
            continue
        pool = (
            parties if category == "Parties" else dates if category in {"Agreement Date", "Effective Date"} else inside
        )
        for answer in found:
            span = {
                "start": answer["answer_start"],
                "end": answer["answer_start"] + len(answer["text"]),
            }
            counts[f"{category}.of"] += 1
            counts[f"{category}.found"] += any(overlap(span, item) > 0 for item in pool)
    return counts
