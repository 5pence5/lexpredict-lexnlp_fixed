"""Build the training set for the clause model from public filings.

Reads parquet files of tokenised agreements, splits them into clauses with the
package's own splitter, and labels each by the heading its drafter gave it.

    python collect.py --filings DIR --tokenizer tokenizer.json --prose DIR \
        --held-out held_out.jsonl --out clauses.jsonl

``held_out.jsonl`` has one ``{"text": ...}`` for each text the model must not
have seen. A training clause is dropped when more than half of its runs of 13
words occur there. See lexnext/extractors/clauses/SOURCES.md for the sources.
Needs pyarrow and tokenizers below version 1. The output holds real contract text: do not commit it.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import zlib
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from lexnext.extractors.clauses.captions import types_of
from lexnext.extractors.clauses.segment import split_clauses

DEFINITION = re.compile(
    r"(?:\(?[a-z0-9]{1,4}[.)] ?)?[\"\u201c][^\"\u201d]{2,70}[\"\u201d][^.;]{0,40}? "
    r"(?:means?|mean:|has the (?:same )?meanings?|have the (?:same )?meanings?|refers? to|"
    r"is defined) "
)
RECITAL = re.compile(r"WHEREAS|Whereas,|NOW,? THEREFORE")
PREAMBLE = re.compile(
    r"(?:THIS|This) [^.]{0,120}?(?:is (?:made|entered|dated)|dated|made (?:and|as)|entered into)"
    r"[^.]{0,250}?(?:between|among|by and)"
)
RUN = 13


def shape_of(text: str, words: int) -> list[str] | None:
    """Label text that needs no heading: definitions, recitals, and things that are no clause."""
    if DEFINITION.match(text):
        return ["definitions"]
    if RECITAL.match(text):
        return ["recitals"]
    if words < 140 and PREAMBLE.match(text) and "WHEREAS" not in text:
        return []
    if words < 150 and re.search(r"\bBy: ?_*", text) and re.search(r"\b(?:Name|Title|Its):", text):
        return []
    if len(re.findall(r"(?:\.{4,}|(?:\. ){4,}) ?\d+", text)) > 3:
        return []
    return None


def runs(text: str) -> set[int]:
    """Return hashes of all runs of 13 words."""
    words = re.findall(r"\w+", text.lower())
    return {
        zlib.crc32(" ".join(words[i : i + RUN]).encode())
        for i in range(max(1, len(words) - RUN + 1))
    }


def clauses(path: Path, tokenizer: Tokenizer) -> Iterator[dict[str, object]]:
    """Yield the labelled clauses of one parquet file, each distinct text once."""
    seen: set[int] = set()
    for batch in pq.ParquetFile(path).iter_batches(64):
        for name, tokens in zip(
            batch["identifier"].to_pylist(), batch["tokens"].to_pylist(), strict=True
        ):
            text = tokenizer.decode(tokens[:120_000]).replace("\xa0", " ")
            text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)*", "\n\n", text)
            filing = name.rstrip("/").split("/")[-1]
            shaped: Counter[str] = Counter()
            for clause in split_clauses(text):
                body = " ".join(text[clause.body : clause.end].split())
                words = body.count(" ") + 1
                key = hash(re.sub(r"\W+", " ", body.lower()))
                if not 12 <= words <= 1200 or key in seen:
                    continue
                types = shape_of(body, words)
                by_shape = types is not None
                if types is not None:
                    shaped[str(types)] += 1
                    if shaped[str(types)] > 4:
                        continue
                elif clause.caption is None or clause.body - clause.start < len(clause.caption):
                    continue  # no heading, or only that of the clause around it
                elif (named := types_of(clause.caption)) is None:
                    continue
                else:
                    types = sorted(named)
                seen.add(key)
                yield {
                    "group": filing,
                    "types": types,
                    "by_shape": by_shape,
                    "text": body[:4000],
                }


def prose(folder: Path) -> Iterator[dict[str, object]]:
    """Yield paragraphs of public domain books, as examples of no clause at all."""
    chooser = random.Random(5)
    for path in sorted(folder.glob("*.txt")):
        text = path.read_text("utf-8-sig")
        text = text[text.find("*** START") : text.find("*** END")]
        found = [" ".join(p.split()) for p in re.split(r"\r?\n\s*\r?\n", text)[30:]]
        found = [p for p in found if 12 <= len(p.split()) <= 300]
        for paragraph in chooser.sample(found, min(500, len(found))):
            yield {"group": "prose", "types": [], "by_shape": True, "text": paragraph}


def main() -> None:
    """Write the training set."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("filings", "tokenizer", "prose", "held-out", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    options = parser.parse_args()
    held_out: set[int] = set()
    for line in options.held_out.open(encoding="utf-8"):
        held_out |= runs(json.loads(line)["text"])
    tokenizer = Tokenizer.from_file(str(options.tokenizer))
    counts: Counter[str] = Counter()
    with options.out.open("w", encoding="utf-8") as out:
        for path in sorted(options.filings.glob("*.parquet")):
            for row in clauses(path, tokenizer):
                bucket = zlib.crc32(str(row["group"]).encode()) % 20
                row["part"] = {0: "test", 1: "check"}.get(bucket, "train")
                own = runs(str(row["text"]))
                if row["part"] == "train" and len(own & held_out) > len(own) / 2:
                    counts["dropped"] += 1
                    continue
                counts[str(row["part"])] += 1
                out.write(json.dumps(row) + "\n")
        for row in prose(options.prose):
            out.write(json.dumps({**row, "part": "train"}) + "\n")
            counts["prose"] += 1
    print(dict(counts))


if __name__ == "__main__":
    main()
