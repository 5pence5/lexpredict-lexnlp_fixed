# mypy: disable-error-code="import-untyped, import-not-found, no-any-return"
"""Run the reader over a folder of PDFs and write its output in the benchmark format.

python -m lexnext.readers.pdf.tools.evaluate PDF_DIR OUT_DIR [--only REGEX] [--ocr auto]
"""

from __future__ import annotations

import argparse
import json
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from lexnext.core.document import Block, Document

from ..ocr import RapidOcr
from ..reader import read_pdf


def as_prediction(doc: Document) -> dict[str, Any]:
    """Convert a document to the benchmark format."""
    text = doc.text

    def page(block: Block) -> int:
        origins = doc.origins_of(block.start, max(block.end, block.start + 1))
        return int(dict(origins[0].attributes)["page"]) if origins else 0  # type: ignore[arg-type]

    labelled = [b for b in doc.blocks if b.kind.startswith(("clause", "attachment"))]
    clauses = []
    for block in labelled:
        assert block.label is not None
        parent = block.parent
        while parent and not doc.block(parent).label:
            parent = doc.block(parent).parent
        title = next((c for c in doc.children(block.id)[:1] if c.kind == "heading"), None)
        line = text[block.start : text.find("\n", block.start)]
        words = line.rsplit("\t", 1)[-1] if line.count("\t") == 1 else line.split("\t", 1)[-1]
        clauses.append(
            {
                "label": block.label.text,
                "full": block.label.full,
                "parent": doc.block(parent).label.full if parent else None,  # type: ignore[union-attr]
                "title": text[title.start : title.end] if title else None,
                "starts": " ".join(words.split()[:8]),
                "page": page(block),
            }
        )
    tables = [b for b in doc.blocks if b.kind == "table"]
    tail = {"header", "footer", "stamp", "footnote"}
    ends = min((b.start for b in doc.blocks if b.kind in tail), default=len(text))
    plain = list(text)
    for mark in doc.annotations:  # the truth leaves footnote marks out of the text
        if mark.kind == "footnote.ref":
            plain[mark.start : mark.end] = " " * (mark.end - mark.start)
    body: list[str] = []
    here = 0
    for start, end in [*((t.start, t.end) for t in tables), (ends, ends)]:
        pieces = "".join(plain[here:start]).split("\n")
        body += [" ".join(p.split()) for p in pieces if p.strip()]
        here = end
    return {
        "body": body,
        "clauses": clauses,
        "headings": [
            {"text": text[b.start : b.end], "page": page(b)}
            for b in doc.blocks
            if b.kind == "heading"
            and not (b.parent and doc.children(b.parent)[0] is b and doc.block(b.parent).label)
        ],
        "furniture": [
            {"page": page(b), "kind": b.kind, "text": text[b.start : b.end]}
            for b in doc.blocks
            if b.kind in {"header", "footer"}
        ],
        "footnotes": [
            {
                "page": page(b),
                "mark": b.label.text,
                "text": text[b.start : b.end].split("\t", 1)[-1],
            }
            for b in doc.blocks
            if b.kind == "footnote" and b.label
        ],
        "tables": [
            {
                "page": page(t),
                "rows": [
                    [text[c.start : c.end] for c in doc.children(r.id)] for r in doc.children(t.id)
                ],
            }
            for t in tables
        ],
    }


def _is_scan(source: Path) -> bool:
    truth = source.with_suffix(".json")
    return truth.exists() and bool(json.loads(truth.read_text()).get("scan"))


def _one(job: tuple[Path, Path, str]) -> str:
    source, target, ocr = job
    begun = time.perf_counter()
    engine = RapidOcr(threads=2) if ocr != "never" and _is_scan(source) else None
    try:
        doc = read_pdf(source, ocr=ocr, engine=engine, limits=None)  # type: ignore[arg-type]
        out = as_prediction(doc)
        out["issues"] = [i.message for i in doc.issues]
    except Exception:
        return f"{source.name}\n{traceback.format_exc()}"
    out["seconds"] = time.perf_counter() - begun
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return ""


def main() -> None:
    """Run from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--only", default="")
    parser.add_argument("--ocr", default="auto")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    jobs = [
        (p, args.target / f"{p.stem}.json", args.ocr)
        for p in sorted(args.source.glob("*.pdf"))
        if re.search(args.only, p.stem)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        for error in pool.map(_one, jobs):
            if error:
                print(error)


if __name__ == "__main__":
    main()
