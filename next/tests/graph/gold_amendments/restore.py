# SPDX-License-Identifier: MIT
"""Rebuild the amendment texts and quoted labels from a CUAD v1 download.

The contracts name real people, so this repository holds only positions into
them. ``python restore.py CUAD_v1.json`` writes the ``.txt`` files and
``labels.json`` here, both ignored by git. ``--pack`` goes the other way.
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUOTED = {"quote", "old", "new", "unchanged_clause_quote", "new_ref"}
SECTIONS = {"instructions", "parts"}


def _convert(record, change):
    out = {}
    for key, value in record.items():
        if key in SECTIONS:
            out[key] = [_convert(item, change) for item in value]
        elif key == "amends" and value is not None:
            out[key] = _convert(value, change)
        elif key in QUOTED and value is not None:
            out[key] = change(value)
        elif key != "note":
            out[key] = value
    return out


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def pack():
    """Write positions.json from labels.json. Instructions are found in reading order."""
    records = []
    for record in json.loads((HERE / "labels.json").read_text(encoding="utf-8")):
        with (HERE / record["file"]).open(encoding="utf-8", newline="") as handle:
            text = handle.read()

        def position(quote, text=text):
            start = text.index(quote)
            return [start, start + len(quote)]

        records.append({**_convert(record, position), "sha256": _digest(text)})
    body = ",\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    (HERE / "positions.json").write_text(f"[\n{body}\n]\n", encoding="utf-8")


def restore(source):
    """Write the texts and labels.json from the dataset file."""
    data = json.loads(Path(source).read_text(encoding="utf-8"))["data"]
    texts = {}
    for item in data:
        texts.setdefault(item["title"], item["paragraphs"][0]["context"])
    records = []
    for record in json.loads((HERE / "positions.json").read_text(encoding="utf-8")):
        text = texts[record["cuad_title"]]
        if _digest(text) != record.pop("sha256"):
            raise SystemExit(f"{record['file']}: the dataset text differs from the labelled one")
        with (HERE / record["file"]).open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        records.append(_convert(record, lambda r, text=text: text[r[0] : r[1]]))
    (HERE / "labels.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--pack"]:
        pack()
    elif len(sys.argv) == 2:
        restore(sys.argv[1])
    else:
        raise SystemExit(__doc__)
