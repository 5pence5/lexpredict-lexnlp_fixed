"""Scores on the development half of the labelled passages must not drop.

The labels were written by an AI and no person has checked them, so this measures agreement.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from .only import extract

LABELS = Path(__file__).parent / "labels"
# kind: (labels found with the exact span and the right value, at least; other results, at most)
INTERNATIONAL = {"gb.iban", "lei", "isin"}  # left to the European pack
FLOORS = {
    "uk_dev.jsonl": {
        "citation.legislation": (110, 0),
        "citation.rule": (8, 0),
        "citation.case": (47, 0),
        "citation.court": (13, 0),
        "identifier": (35, 1),
    },
    "rules_dev.jsonl": {
        "citation.legislation": (43, 0),
        "citation.rule": (91, 0),
        "citation.case": (8, 0),
        "citation.court": (13, 0),
        "identifier": (49, 0),
    },
}


def _edges(text: str, start: int, end: int) -> tuple[int, int]:
    return (start + 4, end) if text[start : start + 4].lower() == "the " else (start, end)


def _agrees(kind: str, value: object, label: dict[str, object]) -> bool:
    if kind == "identifier":
        found = value.value.replace("-", "")
        if label["scheme"] == "gb.vat":
            found = found.removeprefix("GB")
        return (value.scheme, found, value.valid) == (
            label["scheme"], label["value"].replace("-", ""), label["valid"],
        )  # fmt: skip
    if kind == "citation.court":
        return value.status == "resolved"
    if label["work_id"] is None:
        return True
    if kind == "citation.case":
        # Divisions of the High Court share one run of numbers, so the pack leaves them out.
        if label["work_id"].startswith("ukncn:ewhc"):
            return value.work_id.split("/")[1:] == label["work_id"].split("/")[2:]
        return value.work_id == label["work_id"]
    return value.id == label["value"]


@pytest.mark.parametrize("name", FLOORS)
def test_scores_do_not_drop(name: str) -> None:
    right: Counter[str] = Counter()
    extra: Counter[str] = Counter()
    for line in (LABELS / name).read_text(encoding="utf-8").splitlines():
        passage = json.loads(line)
        text = passage["text"]
        spans = [s for s in passage["spans"] if s.get("scheme") not in INTERNATIONAL]
        labels = {(s["type"], *_edges(text, s["start"], s["end"])): s for s in spans}
        for item in extract(text, locale="en", kinds=["citation", "identifier"]):
            kind = "identifier" if item.kind.startswith("identifier") else item.kind
            if (
                item.provenance.rule_id == "courts-of-a-place"
                or getattr(item.value, "status", "") == "unresolved"
                or item.value.jurisdiction == "ie"
            ):
                continue  # the labels leave these out
            label = labels.get((kind, *_edges(text, item.start, item.end)))
            if label is None:
                overlaps = any(k == kind and a < item.end and item.start < b for k, a, b in labels)
                extra[kind] += not overlaps
            elif not label.get("ignore"):
                right[kind] += _agrees(kind, item.value, label)
    for kind, (least, most) in FLOORS[name].items():
        assert right[kind] >= least, (kind, right[kind])
        assert extra[kind] <= most, (kind, extra[kind])
