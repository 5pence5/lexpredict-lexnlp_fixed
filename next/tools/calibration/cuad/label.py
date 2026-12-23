# SPDX-License-Identifier: MIT
"""Merge raw candidates, add run-time signals, compare with gold, write the final files."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from common import Doc, InkCounter, Row, load_docs, read_jsonl, write_jsonl
from matching import agrees, is_correct
from prepare import gold_rows


def family(source: str) -> str:
    """Extractor behind a source: 'rule', 'clause_tfidf' or 'gliner'."""
    return "rule" if source.startswith("rule:") else source.split(":", 1)[1]


def finish(doc: Doc, rows: list[Row], context: list[Row]) -> list[Row]:
    """Label the rows of one contract. `context` holds other candidates used for agreement."""
    ink = InkCounter(doc.text)
    gold: dict[str, list[Row]] = defaultdict(list)
    for item in gold_rows(doc):
        gold[item["kind"]].append(item)
    peers: dict[str, list[Row]] = defaultdict(list)
    for row in [*rows, *context]:
        peers[row["kind"]].append(row)

    result = []
    for row in rows:
        kind, source = row["kind"], row["source"]
        span = (row["start"], row["end"])
        agreeing = {
            other["source"]
            for other in peers[kind]
            if other["source"] != source
            and agrees(ink, doc.text, kind, span, (other["start"], other["end"]))
        }
        signals: dict[str, float] = {
            "rel_pos": round(span[0] / max(1, len(doc.text)), 5),
            "match_chars": span[1] - span[0],
            "n_same_source": sum(other["source"] == source for other in peers[kind]),
            "n_same_kind": len(peers[kind]),
            "n_patterns_agree": sum(other.startswith("rule:") for other in agreeing),
            "n_extractors_agree": len({family(s) for s in agreeing} - {family(source)}),
            "doc_chars": len(doc.text),
        }
        for name in ("mentions", "rank"):
            if name in row:
                signals[name] = row[name]
        ids = [
            item["gold_id"]
            for item in gold[kind]
            if is_correct(ink, doc.text, kind, source, span, (item["start"], item["end"]))
        ]
        result.append(
            {
                "doc": doc.title,
                "group": doc.group,
                "company": doc.company,
                "split": doc.split,
                "kind": kind,
                "source": source,
                "score": row["score"],
                "signals": signals,
                "start": span[0],
                "end": span[1],
                "text": doc.text[slice(*span)][:200],
                "correct": bool(ids),
                "gold_ids": ids,
            }
        )
    return result


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuad", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    docs = load_docs(args.cuad, args.split_csv, (args.split,))
    raw = args.out / "raw"

    def by_doc(*names: str) -> dict[str, list[Row]]:
        """Group raw candidates by contract; a missing GLiNER file is allowed."""
        grouped: dict[str, list[Row]] = defaultdict(list)
        for name in names:
            path = raw / f"{name}.jsonl"
            if not path.exists() and name.startswith("gliner"):
                print(f"{path} not found, continuing without it")
                continue
            for row in read_jsonl(path):
                grouped[row["doc"]].append(row)
        return grouped

    others = by_doc(f"rules_{args.split}", f"gliner_{args.split}")
    clauses = by_doc(f"clauses_{args.split}")
    path = args.out / f"candidates_{args.split}.jsonl"
    rows = (r for d in docs for r in finish(d, others[d.title] + clauses[d.title], []))
    print(path, write_jsonl(path, rows))
    if args.split == "test":
        loto = by_doc("clauses_test_loto")
        path = args.out / "candidates_test_loto.jsonl"
        rows = (r for d in docs for r in finish(d, loto[d.title], others[d.title]))
        print(path, write_jsonl(path, rows))


if __name__ == "__main__":
    main()
