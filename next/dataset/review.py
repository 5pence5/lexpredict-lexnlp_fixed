# SPDX-License-Identifier: MIT
"""A page for a person to check labels on, and what happens to their answers.

``page`` makes one self-contained HTML file for a contract. The reviewer marks
each record right or wrong, points out anything missed, and downloads a small
JSON file into ``reviews/``. ``apply`` adds those answers to a label file.

An answer is tied to the exact content of the record it was given for. If the
record changes later, the answer no longer counts and it needs checking again.
Only this module may write ``checked`` or change ``labelled_by``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .records import LAYERS, digest, main_span

TEMPLATE = Path(__file__).with_name("review.html")
OURS = {"found_by", "checked", "disputed", "mentions", "uses"}


def fingerprint(layer: str, record: dict[str, Any], names: dict[str, str]) -> str:
    """Changes when anything a reviewer judged changes. Linked records count by content."""
    plain = {k: v for k, v in record.items() if k not in OURS | {"id", "note"}}
    for field in LAYERS[layer][4]:
        if field in plain:
            value = plain[field]
            plain[field] = sorted(names[v] for v in value) if isinstance(value, list) else names[value]
    if layer in {"parties", "definitions"}:
        plain["found"] = [m["start"] for m in record.get("mentions", record.get("uses", []))]
    return hashlib.sha256(json.dumps(plain, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def fingerprints(data: dict[str, Any]) -> dict[str, str]:
    names = {
        r["id"]: f"{layer}:{main_span(layer, r)['start']}-{main_span(layer, r)['end']}"
        for layer in LAYERS
        for r in data[layer]
    }
    return {r["id"]: fingerprint(layer, r, names) for layer in LAYERS for r in data[layer]}


def embed(template: Path, content: Any) -> str:
    """Put data in a page. "<" is escaped so contract text can never close the script element."""
    safe = (
        json.dumps(content, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    # Bind saved browser progress to the whole page, including every question
    # and its source text. Insert the data last in case it contains a marker.
    template_text = template.read_text().replace("/*REVISION*/null", json.dumps(digest(safe)))
    return template_text.replace("/*DATA*/null", safe)


def page(data: dict[str, Any], text: str) -> str:
    content = {
        "labels": data,
        "text": text,
        "layers": {k: sorted(v[4]) for k, v in LAYERS.items()},
        "prints": fingerprints(data),
    }
    return embed(TEMPLATE, content)


def apply(data: dict[str, Any], reviews: list[dict[str, Any]]) -> list[str]:
    """Mark what people have checked. Returns what still stands in the way of a checked file."""
    prints = fingerprints(data)
    known = {r["id"]: r for layer in LAYERS for r in data[layer]}
    left: list[str] = []
    people: list[str] = []
    read_through = False
    for review in reviews:
        by, on = str(review.get("by", "")).strip(), str(review.get("on", ""))
        if not by or not re.fullmatch(r"\d{4}-\d\d-\d\d", on):
            raise ValueError("a review needs the reviewer's name and the date")
        if review.get("id") != data["id"] or review.get("sha256") != data["sha256"]:
            raise ValueError(f"this review is not for the current text of {data['id']}")
        people.append(by)
        for answer in review.get("answers", []):
            record = known.get(answer["record"])
            if record is None or prints[answer["record"]] != answer["print"]:
                continue
            if answer["right"] is None:
                left.append(f"{answer['record']} not sure: {answer.get('note', '')}".strip())
            elif answer["right"]:
                record["checked"] = {"by": by, "on": on}
            else:
                record.pop("checked", None)
                left.append(f"{answer['record']} marked wrong: {answer.get('note', '')}".strip())
        missed = review.get("missed", [])
        left += [
            f"missed: {item['quote'][:80]!r} {item.get('note', '')}".strip() for item in missed if not item.get("fixed")
        ]
        read_through |= bool(review.get("read_through")) and not missed
    unchecked = sum(not r.get("checked") for r in known.values())
    if unchecked:
        left.append(f"{unchecked} of {len(known)} records not checked yet")
    if reviews and not read_through:
        left.append("nobody has confirmed reading the whole contract with nothing missed")
    if people:
        data["review"] = {
            "by": sorted(set(people)),
            "checked": len(known) - unchecked,
            "of": len(known),
        }
    if people and not left:
        data["labelled_by"] = "ai+human"
    return left
