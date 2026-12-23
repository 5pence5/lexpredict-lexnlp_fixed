"""Checks on the label files that are published with the scoreboard."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

LABELS = Path(__file__).parents[1] / "labels"


def rows(name: str) -> list[dict]:
    lines = (LABELS / name).read_text(encoding="utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]


def test_party_labels_match_their_text():
    for row in rows("cuad-party-roles.jsonl"):
        assert hashlib.sha256(row["text"].encode()).hexdigest() == row["sha256"], row["id"]
        for span in row["spans"]:
            label = row["text"][span["start"] : span["end"]]
            assert label and label == label.strip(), row["id"]


def test_contact_details_are_masked():
    phone = r"(?i)\b(?:tel|telephone|fax|phone|facsimile)\b[ .:\s]*[+(]?\d[\d ()/.-]{6,}"
    international = r"\+\d[\d ().-]{8,}\d"
    email = r"[\w.+-]*[a-wyz\d][\w.+-]*@[\w-]+\.\w+"
    for row in rows("cuad-party-roles.jsonl"):
        for pattern in (phone, international, email):
            assert not re.search(pattern, row["text"]), row["id"]


def test_every_label_says_it_is_ai_made_and_credits_its_source():
    for name in ("cuad-party-roles.jsonl", "contract-structure-positions.jsonl"):
        for row in rows(name):
            assert row["labelled_by"] == "ai"
            assert row["licence"] == "CC BY 4.0"
            assert row["source"].startswith("CUAD v1")


def test_companies_stay_in_one_half():
    for name in ("cuad-party-roles.jsonl", "contract-structure-positions.jsonl"):
        halves: dict[str, set[str]] = {}
        for row in rows(name):
            halves.setdefault(row["group"], set()).add(row["split"])
        assert all(len(split) == 1 for split in halves.values())


def test_clause_positions_hold_no_text():
    assert all("text" not in row for row in rows("contract-structure-positions.jsonl"))
