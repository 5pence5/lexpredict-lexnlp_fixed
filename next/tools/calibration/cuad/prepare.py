# SPDX-License-Identifier: MIT
"""Write docs.jsonl and gold.jsonl from CUAD."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator
from pathlib import Path

from common import Doc, Row, load_docs, map_types, write_jsonl

_ROLE_WORDS = frozenset(
    [
        "a",
        "affiliate",
        "affiliates",
        "agency",
        "agent",
        "and",
        "artist",
        "bank",
        "borrower",
        "business",
        "buyer",
        "buyers",
        "carrier",
        "client",
        "collectively",
        "company",
        "companies",
        "consultant",
        "contractor",
        "corporation",
        "customer",
        "designer",
        "developer",
        "distributor",
        "each",
        "employee",
        "endorser",
        "entities",
        "executive",
        "filer",
        "filers",
        "franchisee",
        "franchisor",
        "guarantor",
        "hereinafter",
        "individually",
        "investor",
        "investors",
        "issuer",
        "issuers",
        "lender",
        "licensee",
        "licensor",
        "maintenance",
        "manager",
        "manufacturer",
        "marketer",
        "member",
        "members",
        "operator",
        "or",
        "owner",
        "parent",
        "participant",
        "participants",
        "parties",
        "partner",
        "partners",
        "party",
        "promoter",
        "provider",
        "purchaser",
        "recipient",
        "referred",
        "reseller",
        "seller",
        "sellers",
        "service",
        "servicer",
        "servicers",
        "shareholder",
        "shareholders",
        "shipper",
        "sponsor",
        "stockholder",
        "sub",
        "subcontractor",
        "supplier",
        "talent",
        "the",
        "to",
        "together",
        "transporter",
        "trust",
        "trustee",
        "us",
        "vendor",
        "we",
        "with",
        "you",
    ]
)


def is_role_alias(text: str) -> bool:
    """Return whether a party answer is only a generic role such as 'Company'."""
    words = re.findall(r"[a-z]+", text.lower())
    return bool(words) and all(word in _ROLE_WORDS for word in words)


def gold_rows(doc: Doc) -> Iterator[Row]:
    """Yield one row per distinct gold span, with stable ids '<title>#<kind>#<n>'."""
    for kind, answers in doc.answers.items():
        for number, (start, text) in enumerate(sorted(set(answers))):
            if doc.text[start : start + len(text)] != text:
                raise ValueError(f"gold offset mismatch in {doc.title} / {kind}")
            row: Row = {
                "doc": doc.title,
                "group": doc.group,
                "company": doc.company,
                "split": doc.split,
                "kind": kind,
                "gold_id": f"{doc.title}#{kind}#{number}",
                "start": start,
                "end": start + len(text),
                "text": text,
            }
            if kind == "parties":
                row["role_alias"] = is_role_alias(text)
            yield row


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuad", type=Path, required=True, help="unzipped CUAD_v1 folder")
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    docs = load_docs(args.cuad, args.split_csv, ("dev", "test"))
    _, log = map_types(args.cuad, [doc.title for doc in docs])
    n_docs = write_jsonl(
        args.out / "docs.jsonl",
        (
            {
                "doc": doc.title,
                "group": doc.group,
                "company": doc.company,
                "split": doc.split,
                "n_chars": len(doc.text),
            }
            for doc in docs
        ),
    )
    n_gold = write_jsonl(args.out / "gold.jsonl", (row for doc in docs for row in gold_rows(doc)))
    print(json.dumps({"docs": n_docs, "gold": n_gold, "type_mapping_log": log}, indent=2))


if __name__ == "__main__":
    main()
