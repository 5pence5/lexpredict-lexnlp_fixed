# SPDX-License-Identifier: MIT
"""Where the files of the set live."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import quick, records, texts

HERE = Path(__file__).parent
TEXTS, LABELS, DRAFTS, REVIEWS = (
    HERE / "texts",
    HERE / "labels",
    HERE / "passes",
    HERE / "reviews",
)


def names() -> list[str]:
    return list(texts.sources())


def text(name: str) -> str:
    # newline="" because offsets count every character, and CUAD has some \r
    with (TEXTS / f"{name}.txt").open(encoding="utf-8", newline="") as file:
        return file.read()


def draft(name: str, side: str) -> dict[str, Any] | None:
    path = DRAFTS / f"{name}.{side}.json"
    return json.loads(path.read_text()) if path.exists() else None


def labels(name: str) -> dict[str, Any]:
    return json.loads((LABELS / f"{name}.json").read_text())


LABELLERS = {
    "a": "Claude Opus 5.6",
    "b": "Claude Sonnet 5.6",
    "settling": "Claude Opus 5.6",
    "third check": "Claude Sonnet 5.6",
}
KEPT = (
    "title",
    "jurisdiction",
    "kind",
    "type",
    "split",
    "group",
    "publisher",
    "page",
    "url",
    "licence",
    "retrieved",
)


GUIDE = "1.7"


def write(name: str, source: dict[str, Any], layers: dict[str, Any]) -> None:
    """Write a label file for records that only AI has seen."""
    data = {
        "format": records.FORMAT,
        "id": name,
        "language": "en",
        **{field: source[field] for field in KEPT if field in source},
        "sha256": records.digest(text(name)),
        "guide": disputes(name).get("guide", GUIDE),
        "labelled_by": "ai",
        "labellers": LABELLERS,
        "review": None,
        **layers,
    }
    save(data)


def save(data: dict[str, Any]) -> None:
    LABELS.mkdir(exist_ok=True)
    (LABELS / f"{data['id']}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def disputes(name: str) -> dict[str, Any]:
    """What the third AI check questioned in one contract, and what it never saw."""
    path = DRAFTS / f"{name}.check.json"
    return json.loads(path.read_text()) if path.exists() else {"not_shown": [], "disputed": {}}


def quick_reviews() -> list[dict[str, Any]]:
    return [json.loads(path.read_text()) for path in sorted(REVIEWS.glob("quick.*.json"))]


def reviews(name: str) -> list[dict[str, Any]]:
    """People's answers for one contract, oldest first."""
    found = [json.loads(path.read_text()) for path in sorted(REVIEWS.glob(f"{name}.*.json"))]
    found += [one for given in quick_reviews() for one in quick.split(given) if one["id"] == name]
    return sorted(found, key=lambda r: r.get("on", ""))
