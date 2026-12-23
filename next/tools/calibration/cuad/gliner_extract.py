# SPDX-License-Identifier: MIT
"""Extractor 3: zero-shot GLiNER for parties, agreement date and governing law (CPU)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
from common import Doc, Row, load_docs, write_jsonl
from gliner import GLiNER

CHECKPOINT = "urchade/gliner_medium-v2.1"
REVISION = "40ec419335d09393f298636f471328b722c6da9e"
LABELS = {
    "party to the agreement": "parties",
    "agreement date": "agreement_date",
    "governing law jurisdiction": "governing_law",
}
_HEAD_CHUNKS = 3
_LAW_CUE = re.compile(r"governed|laws?\s+of", re.I)


def chunks(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Cut text into windows of `size` word or punctuation tokens, as (start, end) offsets."""
    tokens = [match.span() for match in re.finditer(r"\w+(?:[-_]\w+)*|\S", text)]
    result = []
    for first in range(0, len(tokens), size - overlap):
        window = tokens[first : first + size]
        result.append((window[0][0], window[-1][1]))
        if first + size >= len(tokens):
            break
    return result


def extract(model: GLiNER, doc: Doc, threshold: float, size: int, overlap: int) -> list[Row]:
    """Extract from one contract; a value found several times keeps its best-scored mention."""
    best: dict[tuple[str, str], Row] = {}
    seen: set[tuple[str, int, int]] = set()
    for number, (start, end) in enumerate(chunks(doc.text, size, overlap)):
        piece = doc.text[start:end]
        in_head = number < _HEAD_CHUNKS
        if not in_head and not _LAW_CUE.search(piece):
            continue
        labels = list(LABELS) if in_head else ["governing law jurisdiction"]
        for entity in model.predict_entities(piece, labels, threshold=threshold):
            kind = LABELS[entity["label"]]
            lo, hi = start + entity["start"], start + entity["end"]
            key = (kind, " ".join(doc.text[lo:hi].lower().split()))
            row = best.get(key)
            mentions = 0 if row is None else row["mentions"]
            if (kind, lo, hi) not in seen:  # chunks overlap, so do not count a span twice
                mentions += 1
                seen.add((kind, lo, hi))
            if row is None or entity["score"] > row["score"]:
                row = {
                    "doc": doc.title,
                    "kind": kind,
                    "source": "model:gliner",
                    "score": round(float(entity["score"]), 6),
                    "start": lo,
                    "end": hi,
                }
                best[key] = row
            row["mentions"] = mentions
    return list(best.values())


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuad", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--chunk-tokens", type=int, default=320)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    model = GLiNER.from_pretrained(
        CHECKPOINT, revision=REVISION, cache_dir=args.out / "models" / "hf"
    )
    model.eval()
    rows: list[Row] = []
    docs = load_docs(args.cuad, args.split_csv, (args.split,))
    for number, doc in enumerate(docs, 1):
        rows += extract(model, doc, args.threshold, args.chunk_tokens, args.overlap)
        if number % 25 == 0:
            print(f"{number}/{len(docs)} contracts", flush=True)
    path = args.out / "raw" / f"gliner_{args.split}.jsonl"
    print(path, write_jsonl(path, rows))


if __name__ == "__main__":
    main()
