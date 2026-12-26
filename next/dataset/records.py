# SPDX-License-Identifier: MIT
"""The label format: what each record holds, and checks no file may fail.

Labels exist in two forms. A **draft** is what a labeller writes: spans are
``unit|quote`` strings. A **label file** is what everyone else reads: spans are
``{"start", "end", "quote"}`` with half-open Unicode code point offsets.
``build`` turns the first into the second, and ``check`` tests the second.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from typing import Any

from .spans import QuoteError, Quotes

FORMAT = "1.0"

NORMS = {"obligation", "prohibition", "right", "exemption"}
UNITS = {"hour", "day", "business_day", "week", "month", "quarter", "year"}
CHOICES: dict[tuple[str, str], set[str]] = {
    ("parties", "kind"): {"company", "public_body", "person", "class", "other"},
    ("parties", "standing"): {"contracting", "other"},
    ("norms", "type"): NORMS,
    ("conditions", "kind"): {"condition", "exception"},
    ("times", "kind"): {"date", "duration"},
    ("times", "role"): {
        "agreement",
        "effective",
        "expiry",
        "term",
        "renewal",
        "notice",
        "deadline",
        "signature",
        "period",
        "other",
    },
    ("times", "unit"): UNITS,
    ("deadlines", "relation"): {
        "within",
        "before",
        "after",
        "by",
        "on",
        "at_least_before",
        "during",
        "until",
    },
    ("amounts", "kind"): {"fixed", "percent", "rate", "cap", "floor", "formula"},
    ("references", "relation"): {
        "refers_to",
        "subject_to",
        "notwithstanding",
        "breach_of",
    },
    ("consequences", "scope"): {"duty", "clause", "agreement"},
}
# layer -> (required spans, optional spans, required values, optional values, links to layers)
LAYERS: dict[str, tuple[set[str], set[str], set[str], set[str], dict[str, str]]] = {
    "clauses": ({"at"}, set(), {"label"}, {"heading"}, {"parent": "clauses"}),
    "parties": ({"at"}, set(), {"name", "kind"}, {"role", "standing", "aliases", "not_in"}, {}),
    "definitions": ({"term", "meaning"}, set(), set(), set(), {"party": "parties"}),
    "conditions": ({"at"}, set(), {"kind"}, set(), {}),
    "times": ({"at"}, set(), {"kind"}, {"value", "unit", "role"}, {}),
    "deadlines": ({"at"}, {"anchor"}, {"relation"}, set(), {"times": "times"}),
    "amounts": (
        {"at"},
        {"base", "measure"},
        {"kind"},
        {"value", "currency", "per", "role"},
        {"cap": "amounts"},
    ),
    "norms": (
        {"action"},
        {"trigger"},
        {"type"},
        set(),
        {
            "bearers": "parties",
            "counterparties": "parties",
            "conditions": "conditions",
            "deadlines": "deadlines",
            "amounts": "amounts",
        },
    ),
    "references": ({"at"}, set(), {"relation"}, {"external"}, {"targets": "clauses"}),
    "consequences": (
        {"at"},
        set(),
        {"scope"},
        set(),
        {"duty": "norms", "clause": "clauses", "norm": "norms"},
    ),
}
MANY = {
    "times",
    "bearers",
    "counterparties",
    "conditions",
    "deadlines",
    "amounts",
    "targets",
}
MAIN = {
    "definitions": "term",
    "norms": "action",
}  # the span that places a record; "at" for the rest


def main_span(layer: str, record: dict[str, Any]) -> dict[str, Any]:
    return record[MAIN.get(layer, "at")]


def links(layer: str, record: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """Each (field, id) a record points at."""
    for field in LAYERS[layer][4]:
        value = record.get(field)
        if value:
            if isinstance(value, list):
                for target in value:
                    yield field, target
            else:
                yield field, value


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _value_problem(layer: str, record: dict[str, Any]) -> str | None:
    value = record.get("value")
    if layer == "times" and value is not None:
        if record.get("kind") == "date":
            if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])", str(value)):
                return f"date value {value!r} is not YYYY-MM-DD"
        elif not re.fullmatch(r"\d+(\.\d+)?", str(value)) or not record.get("unit"):
            return "a duration needs a number as value, and a unit"
    if layer == "amounts" and value is not None:
        try:
            Decimal(str(value))
        except InvalidOperation:
            return f"amount value {value!r} is not a plain number"
        if record["kind"] == "fixed" and not record.get("currency"):
            return "a fixed amount with a value needs a currency"
        if record.get("currency") and not re.fullmatch("[A-Z]{3}", record["currency"]):
            return f"currency {record['currency']!r} is not a three-letter code"
    return None


def _shape(layer: str, record: Any) -> list[str]:
    """What is wrong with one record's fields, before looking at the text."""
    if not isinstance(record, dict) or not isinstance(record.get("id"), str):
        return ["needs an id"]
    needed, optional, values, extra, targets = LAYERS[layer]
    problems = [f"needs {field!r}" for field in sorted((needed | values) - record.keys())]
    known = (
        needed
        | optional
        | values
        | extra
        | targets.keys()
        | {"id", "note", "found_by", "checked", "disputed", "mentions", "uses"}
    )
    problems += [f"has an unknown field {field!r}" for field in sorted(record.keys() - known)]
    for (where, field), allowed in CHOICES.items():
        if where == layer and record.get(field) is not None and record[field] not in allowed:
            problems.append(f"{field} is {record[field]!r}, not one of {', '.join(sorted(allowed))}")
    for field in targets:
        value = record.get(field)
        if value is not None and isinstance(value, list) != (field in MANY):
            problems.append(f"{field} must be {'a list of ids' if field in MANY else 'one id'}")
    if not problems and (problem := _value_problem(layer, record)):
        problems.append(problem)
    return problems


def _subtrees(clauses: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    """Number each clause just before its descendants, without relying on source order.

    Parents that are absent are reported by the link check. Treat their
    children as roots here. The only unreachable clauses then lead to a cycle.
    """
    parents = {c["id"]: c.get("parent") for c in clauses}
    children: dict[str, list[str]] = {}
    pending: list[tuple[str, int | None]] = []
    for name, parent in parents.items():
        if parent in parents:
            children.setdefault(parent, []).append(name)
        else:
            pending.append((name, None))
    ranges: dict[str, tuple[int, int]] = {}
    position = 0
    while pending:
        name, start = pending.pop()
        if start is None:
            pending.append((name, position))
            position += 1
            pending.extend((child, None) for child in children.get(name, ()))
        else:
            ranges[name] = (start, position)
    return ranges


def _graph(data: dict[str, Any], subtrees: dict[str, tuple[int, int]] | None = None) -> list[str]:
    """Ids used twice, links to nothing, and clauses inside themselves."""
    problems = []
    ids: dict[str, str] = {}
    for layer in LAYERS:
        for record in data[layer]:
            if record["id"] in ids:
                problems.append(f"{layer} {record['id']}: id already used in {ids[record['id']]}")
            ids[record["id"]] = layer
    for layer in LAYERS:
        targets = LAYERS[layer][4]
        if not targets:
            continue
        for record in data[layer]:
            for field, target in links(layer, record):
                if ids.get(target) != targets[field]:
                    problems.append(
                        f"{layer} {record['id']}: {field} points at {target!r}, not found in {targets[field]}"
                    )
    if subtrees is None:
        subtrees = _subtrees(data["clauses"])
    for clause in data["clauses"]:
        if clause["id"] not in subtrees:
            problems.append(f"clauses {clause['id']}: is inside itself")
    for link in data["consequences"]:
        if not link.get("norm"):
            problems.append(f"consequences {link['id']}: needs the norm that follows")
        needed = {"duty": "duty", "clause": "clause"}.get(link["scope"])
        if needed and not link.get(needed):
            problems.append(f"consequences {link['id']}: scope {link['scope']} needs {needed!r}")
    return problems


def build(draft: dict[str, Any], text: str) -> tuple[dict[str, Any], list[str]]:
    """Turn a draft into label layers. Returns the layers and every problem found."""
    quotes = Quotes(text)
    problems = [f"unknown layer {name!r}" for name in sorted(draft.keys() - LAYERS.keys() - {"end", "notes"})]
    out: dict[str, Any] = {layer: [] for layer in LAYERS}

    def span(reference: Any, where: str) -> dict[str, Any] | None:
        try:
            start, end = quotes.find(reference if isinstance(reference, str) else str(reference))
        except QuoteError as error:
            problems.append(f"{where}: {error}")
            return None
        return {"start": start, "end": end, "quote": text[start:end]}

    for layer, (needed, optional, *_rest) in LAYERS.items():
        for raw in draft.get(layer, []):
            name = raw.get("id") if isinstance(raw, dict) else None
            if wrong := _shape(layer, raw):
                problems += [f"{layer} {name}: {problem}" for problem in wrong]
                continue
            record = {key: value for key, value in raw.items() if value not in (None, [], "")}
            good = True
            for field in needed | optional:
                if field in record:
                    record[field] = span(record[field], f"{layer} {name} {field}")
                    good = good and record[field] is not None
            if good:
                out[layer].append(record)
    end = len(text.rstrip())
    if draft.get("end") and (stop := span(draft["end"], "end")):
        end = stop["start"]
    if problems:
        return out, problems
    subtrees = _subtrees(out["clauses"])
    problems += _graph(out, subtrees)
    if problems:
        return out, problems
    _clause_ends(out["clauses"], text, end, subtrees)
    _mentions(out, quotes)
    for layer in LAYERS:
        out[layer].sort(
            key=lambda r: (
                main_span(layer, r)["start"],
                main_span(layer, r)["end"],
                r["id"],
            )
        )
    return out, problems


def _clause_ends(clauses: list[dict[str, Any]], text: str, end: int, subtrees: dict[str, tuple[int, int]]) -> None:
    """A clause runs to the next clause that isn't inside it."""
    opened: list[dict[str, Any]] = []
    last = len(text.rstrip())

    def close(next_start: int) -> None:
        clause = opened.pop()
        start = clause["at"]["start"]
        stop = end if start < end else last
        if next_start > start:
            stop = min(stop, next_start)
        body = text[start:stop].rstrip()
        clause["at"] = {"start": start, "end": start + len(body), "quote": body}

    # At any point the still-open clauses form a chain of ancestors.
    # Close each once, even on a long run of nested paragraphs.
    for clause in sorted(clauses, key=lambda c: c["at"]["start"]):
        here = subtrees[clause["id"]][0]
        while opened:
            first, after = subtrees[opened[-1]["id"]]
            if first <= here < after:
                break
            close(clause["at"]["start"])
        opened.append(clause)
    while opened:
        close(last)


def _mentions(out: dict[str, Any], quotes: Quotes) -> None:
    """Every use of each party's names and each defined term, found by matching words."""
    owner = {alias: p for p in out["parties"] for alias in [p["name"], *p.get("aliases", [])]}
    for party in out["parties"]:
        party["mentions"] = []
    # Longer phrases that only contain a name ("Group Company") are found first, then dropped.
    # A phrase that is another party's own name stays a mention of that party.
    masks = {phrase for p in out["parties"] for phrase in p.get("not_in", [])} - owner.keys()
    for start, end, word in quotes.every([*owner, *masks]):
        if word in masks:
            continue
        owner[word]["mentions"].append({"start": start, "end": end, "quote": quotes.text[start:end]})
    terms: dict[str, list[dict[str, Any]]] = {}
    for definition in sorted(out["definitions"], key=lambda d: d["term"]["start"]):
        definition["uses"] = []
        terms.setdefault(definition["term"]["quote"].strip("\"“”'‘’ "), []).append(definition)
    tops = [c["at"] for c in out["clauses"] if not c.get("parent")]
    for start, end, word in quotes.every([t for t in terms if t]):
        meant = _meant(terms[word], start, tops)
        meant["uses"].append({"start": start, "end": end, "quote": quotes.text[start:end]})


def _meant(same: list[dict[str, Any]], at: int, tops: list[dict[str, Any]]) -> dict[str, Any]:
    """Which definition of a term a use means: its own, else one in the same clause or schedule, else the first."""
    own = [d for d in same if d["term"]["start"] <= at < d["term"]["end"]]
    here = [top for top in tops if top["start"] <= at < top["end"]]
    near = [d for d in same if any(top["start"] <= d["term"]["start"] < top["end"] for top in here)]
    before = [d for d in near if d["term"]["start"] <= at]
    return (own or before[-1:] or near or same)[0]


def spans_of(record: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for field, value in record.items():
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict) and "start" in item:
                yield field, item


def check(data: dict[str, Any], text: str) -> list[str]:
    """Everything wrong with a finished label file. An empty list means it can be used."""
    problems = []
    if data.get("sha256") != digest(text):
        problems.append("sha256 does not match the text")
    if data.get("labelled_by") not in {"ai", "ai+human", "human"}:
        problems.append("labelled_by must be ai, ai+human or human")
    for layer in LAYERS:
        for record in data[layer]:
            problems += [f"{layer} {record.get('id')}: {p}" for p in _shape(layer, record)]
            for field, item in spans_of(record):
                if (
                    not 0 <= item["start"] < item["end"] <= len(text)
                    or text[item["start"] : item["end"]] != item["quote"]
                ):
                    problems.append(f"{layer} {record['id']} {field}: quote is not what the text says there")
    problems += _graph(data)
    if data.get("labelled_by") != "ai":
        for layer in LAYERS:
            problems += [f"{layer} {r['id']}: no person has checked this" for r in data[layer] if not r.get("checked")]
        if not (data.get("review") or {}).get("by"):
            problems.append("a file checked by a person must say who")
    return problems
