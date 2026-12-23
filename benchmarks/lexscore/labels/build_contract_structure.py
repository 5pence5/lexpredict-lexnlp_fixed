"""Rebuild the contract-structure label files from CUAD and the published positions.

    python build_contract_structure.py CUAD_v1.json contract-structure-positions.jsonl OUT_DIR

The positions file holds no contract text. Every rebuilt text is checked against its sha256.
CUAD v1 is by The Atticus Project, licensed CC BY 4.0.
"""

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cuad", type=Path)
    parser.add_argument("positions", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    cuad = json.loads(args.cuad.read_text(encoding="utf-8"))
    contracts = {item["title"]: item["paragraphs"][0]["context"] for item in cuad["data"]}
    datasets: dict[str, list[str]] = {}
    for line in args.positions.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        start, end = record.pop("cuad_span")
        text = contracts[record.pop("cuad_title")][start:end]
        if hashlib.sha256(text.encode()).hexdigest() != record["sha256"]:
            raise SystemExit(f"{record['id']}: the text differs from the one that was labelled")
        record["text"] = text
        datasets.setdefault(record.pop("dataset"), []).append(json.dumps(record, ensure_ascii=False))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, lines in datasets.items():
        (args.out / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{name}: {len(lines)} documents")


if __name__ == "__main__":
    main()
