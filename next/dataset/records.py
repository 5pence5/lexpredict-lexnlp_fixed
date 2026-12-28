# SPDX-License-Identifier: MIT
"""The label format: what each record holds, and checks no file may fail.

Labels exist in two forms. A **draft** is what a labeller writes: spans are
``unit|quote`` strings. A **label file** is what everyone else reads: spans are
``{"start", "end", "quote"}`` with half-open Unicode code point offsets.
``build`` turns the first into the second, and ``check`` tests the second.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from datetime import date
from typing import Any

from .spans import QuoteError, Quotes

FORMAT = "1.0"

# Decimal() alone accepts NaN, infinity, underscores and exponents.
PLAIN_AMOUNT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)")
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


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _day(value: Any) -> bool:
    try:
        return isinstance(value, str) and date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _value_problem(layer: str, record: dict[str, Any]) -> str | None:
    value = record.get("value")
    if layer == "times" and value is not None:
        if record.get("kind") == "date":
            if not _day(value):
                return f"date value {value!r} is not YYYY-MM-DD or is not a calendar date"
        elif not re.fullmatch(r"[0-9]+(\.[0-9]+)?", str(value)) or not record.get("unit"):
            return "a duration needs a number as value, and a unit"
    if layer == "amounts":
        currency = record.get("currency")
        if currency is not None and (not isinstance(currency, str) or not re.fullmatch("[A-Z]{3}", currency)):
            return f"currency {currency!r} is not a three-letter code"
        if value is not None:
            if not PLAIN_AMOUNT.fullmatch(str(value)):
                return f"amount value {value!r} is not a plain number"
            if record["kind"] == "fixed" and not currency:
                return "a fixed amount with a value needs a currency"
    return None


def _shape(layer: str, record: Any, *, draft: bool = False) -> list[str]:
    """What is wrong with one record's fields, before looking at the text."""
    if not isinstance(record, dict) or not _text(record.get("id")):
        return ["needs an id"]
    needed, optional, values, extra, targets = LAYERS[layer]
    problems = [f"needs {field!r}" for field in sorted(needed | values) if field not in record]
    known = needed | optional | values | extra | targets.keys() | {"id", "note"}
    if not draft:
        known |= {"found_by", "checked", "disputed", "mentions", "uses"}
    problems += [f"has an unknown field {field!r}" for field in sorted(record.keys() - known)]
    for field, value in record.items():
        if draft and value is None and field not in needed | values:
            continue
        if field in values and not _text(value):
            problems.append(f"{field} must be nonempty text")
        elif (allowed := CHOICES.get((layer, field))) and (not isinstance(value, str) or value not in allowed):
            problems.append(f"{field} is {value!r}, not one of {', '.join(sorted(allowed))}")
        elif draft and field in needed | optional and not _text(value):
            problems.append(f"{field} needs a unit|quote reference")
        elif field in targets:
            if field in MANY:
                if not isinstance(value, list) or not all(_text(key) for key in value):
                    problems.append(f"{field} must be a list of ids")
            elif not _text(value):
                problems.append(f"{field} must be one id")
        elif field in ("aliases", "not_in"):
            if not isinstance(value, list) or not all(_text(word) for word in value):
                problems.append(f"{field} must be a list of names")
        elif field == "external" and not isinstance(value, bool):
            problems.append("external must be true or false")
        elif field in ("note", "heading", "role", "per", "found_by", "disputed") and not isinstance(value, str):
            problems.append(f"{field} must be text")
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


def build(
    draft: dict[str, Any],
    text: str,
    *,
    suggest: bool = False,
    quote_issues: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Turn a draft into label layers. Returns the layers and every problem found.

    Pass an empty list for quote_issues to receive failed field paths and any
    suggested excerpts separately, without formatting excerpts into messages.
    Paths use zero-based indices in the original draft, even for duplicate ids.
    """
    out: dict[str, Any] = {layer: [] for layer in LAYERS}
    if not isinstance(draft, dict):
        return out, ["a draft must be a JSON object"]
    quotes = Quotes(text)
    problems = [f"unknown layer {name!r}" for name in sorted(draft.keys() - LAYERS.keys() - {"end", "notes"})]
    if not draft.keys() & LAYERS.keys():
        return out, problems or ["a draft needs at least one label layer"]

    def span(reference: Any, where: str, path: list[str | int]) -> dict[str, Any] | None:
        try:
            start, end = quotes.find(reference if isinstance(reference, str) else str(reference))
        except QuoteError as error:
            message = f"{where}: {error}"
            excerpts = []
            if suggest and isinstance(reference, str):
                for candidate, a, b in quotes.candidates(reference):
                    # Short passages can fit several matches in the same excerpt.
                    before, after = text[max(a - 24, 0) : a], text[b : b + 24]
                    if quote_issues is None:
                        message += f"\n  Inspect {json.dumps(candidate, ensure_ascii=False)} at [{a}, {b})"
                        message += f"\n    Before {json.dumps(before, ensure_ascii=False)}"
                        message += f"  After {json.dumps(after, ensure_ascii=False)}"
                    else:
                        excerpts.append(
                            {"reference": candidate, "start": a, "end": b, "before": before, "after": after}
                        )
            if quote_issues is not None:
                quote_issues.append({"path": path, "problem": len(problems), "candidates": excerpts})
            problems.append(message)
            return None
        return {"start": start, "end": end, "quote": text[start:end]}

    for layer, (needed, optional, *_rest) in LAYERS.items():
        rows = draft.get(layer, [])
        if not isinstance(rows, list):
            problems.append(f"{layer} must be a list of records")
            continue
        fields = sorted(needed | optional)
        for index, raw in enumerate(rows):
            name = raw.get("id") if isinstance(raw, dict) else None
            if wrong := _shape(layer, raw, draft=True):
                problems += [f"{layer} {name}: {problem}" for problem in wrong]
                continue
            record = {key: value for key, value in raw.items() if value not in (None, [], "")}
            good = True
            for field in fields:
                if field in record:
                    record[field] = span(record[field], f"{layer} {name} {field}", [layer, index, field])
                    good = good and record[field] is not None
            if good:
                out[layer].append(record)
    end = len(text.rstrip())
    if draft.get("end") is not None and not _text(draft["end"]):
        problems.append("end needs a unit|quote reference")
    elif draft.get("end") and (stop := span(draft["end"], "end", ["end"])):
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


def _matches(item: Any, text: str) -> bool:
    """Check every part of a span before subscripting the source."""
    if not isinstance(item, dict):
        return False
    start, end = item.get("start"), item.get("end")
    return (
        type(start) is int
        and type(end) is int
        and 0 <= start < end <= len(text)
        and text[start:end] == item.get("quote")
    )


def _bad_quotes(layer: str, record: dict[str, Any], text: str) -> Iterator[str]:
    needed, optional, *_ = LAYERS[layer]
    for field in sorted(needed | (optional & record.keys())):
        if not _matches(record.get(field), text):
            yield field
    for field in ("mentions", "uses"):
        places = record.get(field, [])
        if not isinstance(places, list) or not all(_matches(place, text) for place in places):
            yield field


def review_problem(summary: Any) -> str | None:
    """Check the reviewer list and optional counts before using them in a rebuild."""
    people = summary.get("by") if isinstance(summary, dict) else None
    if not isinstance(people, list) or not people or not all(_text(p) for p in people):
        return "a file checked by a person must say who"
    contested = summary.get("contested", {})
    if not isinstance(contested, dict) or not all(_text(key) for key in contested):
        return "review.contested must identify the contested records"
    groups = list(contested.values())
    if "incomplete" in summary:
        groups.append(summary["incomplete"])
    for group in groups:
        if (
            not isinstance(group, dict)
            or not _text(group.get("print"))
            or type(group.get("reviewers")) is not int
            or not 0 < group["reviewers"] <= len(people)
        ):
            return "review contains an invalid reader count or fingerprint"
    return None


def check(data: dict[str, Any], text: str) -> list[str]:
    """Everything wrong with a finished label file. An empty list means it can be used."""
    if not isinstance(data, dict):
        return ["a label file must be a JSON object"]
    problems = []
    if not _text(data.get("id")):
        problems.append("a label file needs a contract id")
    if data.get("format", FORMAT) != FORMAT:
        problems.append(f"unknown label format {data['format']!r}")
    if data.get("sha256") != digest(text):
        problems.append("sha256 does not match the text")
    if data.get("labelled_by") not in ("ai", "ai+human", "human"):
        problems.append("labelled_by must be ai, ai+human or human")
    by_people = data.get("labelled_by") in ("ai+human", "human")
    good_shape = True
    for layer in LAYERS:
        rows = data.get(layer)
        if not isinstance(rows, list):
            problems.append(f"{layer} must be a list of records")
            good_shape = False
            continue
        for i, record in enumerate(rows, 1):
            name = record.get("id") if isinstance(record, dict) else None
            where = f"{layer} {name or f'#{i}'}"
            if wrong := _shape(layer, record):
                problems += [f"{where}: {issue}" for issue in wrong]
                good_shape = False
                continue
            for field in _bad_quotes(layer, record, text):
                problems.append(f"{where} {field}: quote is not what the text says there")
            checked = record.get("checked")
            if by_people and not checked:
                problems.append(f"{where}: no person has checked this")
            elif checked is not None and (
                not isinstance(checked, dict) or not _text(checked.get("by")) or not _day(checked.get("on"))
            ):
                problems.append(f"{where}: checked needs a name and date")
    if good_shape:
        problems += _graph(data)
    review = data.get("review")
    if by_people or review is not None:
        if problem := review_problem(review):
            problems.append(problem)
        elif by_people and (review.get("contested") or review.get("incomplete")):
            problems.append("a fully reviewed file cannot have open objections")
    return problems
