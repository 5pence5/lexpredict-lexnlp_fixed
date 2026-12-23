"""Turn lawyers' labels from CUAD into training rows, for the development half only.

    python cuad.py --cuad CUAD_v1.json --split cuad_split.csv --out experts.jsonl

``cuad_split.csv`` has the columns ``title`` and ``split`` (``dev`` or ``test``).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from lexnext.extractors.clauses.segment import split_clauses

TYPES = {
    "Governing Law": "governing_law",
    "Anti-Assignment": "assignment",
    "Insurance": "insurance",
    "Cap On Liability": "limitation_of_liability",
    "Uncapped Liability": "limitation_of_liability",
    "License Grant": "license_grant",
    "Non-Compete": "non_compete",
    "No-Solicit Of Employees": "non_solicit",
    "No-Solicit Of Customers": "non_solicit",
    "Exclusivity": "exclusivity",
    "Non-Disparagement": "non_disparagement",
    "Change Of Control": "change_of_control",
    "Termination For Convenience": "termination",
    "Audit Rights": "audit_records",
    "Third Party Beneficiary": "third_party_beneficiaries",
    "Rofr/Rofo/Rofn": "first_refusal",
    "Warranty Duration": "warranty",
    "Ip Ownership Assignment": "ip_ownership",
    "Renewal Term": "term",
}
# CUAD marks only some cases of these, so an unmarked clause can still be one.
PARTIAL = {
    "termination",
    "term",
    "license_grant",
    "ip_ownership",
    "warranty",
    "change_of_control",
    "limitation_of_liability",
}
COMPLETE = sorted(set(TYPES.values()) - PARTIAL)


def main() -> None:
    """Write one row per clause and one per marked passage."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cuad", "split", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    options = parser.parse_args()
    with options.split.open(encoding="utf-8", newline="") as file:
        allowed = {row["title"] for row in csv.DictReader(file) if row["split"] == "dev"}
    with options.out.open("w", encoding="utf-8") as out:
        for contract in json.loads(options.cuad.read_text("utf-8"))["data"]:
            if contract["title"] not in allowed:
                continue
            (paragraph,) = contract["paragraphs"]
            text = paragraph["context"]
            marks = [
                (a["answer_start"], a["answer_start"] + len(a["text"]), TYPES[name])
                for question in paragraph["qas"]
                if (name := question["id"].split("__")[-1]) in TYPES
                for a in question["answers"]
            ]
            rows = [(text[s:e], {kind}, set()) for s, e, kind in marks]
            for clause in split_clauses(text):
                yes = {
                    kind
                    for start, end, kind in marks
                    if min(end, clause.end) - max(start, clause.start) >= min(20, end - start)
                }
                rows.append((text[clause.body : clause.end], yes, set(COMPLETE) - yes))
            for body, yes, no in rows:
                if len(body.split()) >= 8:
                    row = {"text": body, "yes": sorted(yes), "no": sorted(no)}
                    out.write(json.dumps({**row, "group": contract["title"]}) + "\n")


if __name__ == "__main__":
    main()
