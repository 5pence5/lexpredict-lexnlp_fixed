#!/usr/bin/env python
"""Train the bundled model of defined terms.

    python scripts/train_definition_model.py --cuad CUAD_v1.json --split cuad_split.csv

Three sources are used, and nothing from the ``test`` half:

* the ``dev`` passages in ``benchmarks/labels/definitions-cuad.jsonl`` (labelled by AI)
* the sentences in ``test_data/lexnlp/ml/en/layered_definitions_train_data.jsonl`` (labelled by people)
* other ``dev`` contracts of CUAD, labelled by the rules in ``definition_structure``

``--cuad`` is CUAD v1 by The Atticus Project (CC BY 4.0). ``--split`` is a CSV with the columns
``title`` and ``split``, as in ``benchmarks/lexscore/src/lexscore/splits/cuad.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections.abc import Iterator
from pathlib import Path

import numpy
from sklearn.model_selection import GroupKFold

from lexnlp.extract.ml.en.definitions.definition_candidate_detector import (
    BUNDLED_MODEL_PATH,
    DefinitionCandidateDetector,
)
from lexnlp.extract.ml.en.definitions.definition_candidates import find_candidates, get_features

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "benchmarks/labels/definitions-cuad.jsonl"
SENTENCES = ROOT / "test_data/lexnlp/ml/en/layered_definitions_train_data.jsonl"
# labels may include a space or a quote mark
EDGE_TOLERANCE = 2
CONTRACT_LENGTH = 60_000

Labelled = tuple[str, list[tuple[int, int]], str]


def read_labels(path: Path) -> Iterator[Labelled]:
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["split"] == "dev":
            yield row["text"], [(s["start"], s["end"]) for s in row["spans"]], row["group"]


def read_sentences(path: Path) -> Iterator[Labelled]:
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        # neighbouring sentences come from one contract
        yield row["text"], [(a, b) for a, b, kind in row["labels"] if kind == "term"], f"sentences-{i // 10}"


def read_contracts(cuad: Path, split: Path, labels: Path, count: int) -> Iterator[str]:
    """Contracts of the ``dev`` half, without those which were labelled."""
    with split.open(encoding="utf-8", newline="") as stream:
        half = {row["title"]: row["split"] for row in csv.DictReader(stream)}
    labelled = labels.read_text(encoding="utf-8")
    contracts = [
        item
        for item in json.loads(cuad.read_text(encoding="utf-8"))["data"]
        if half.get(item["title"]) == "dev" and json.dumps(item["title"], ensure_ascii=False)[1:-1] not in labelled
    ]
    contracts.sort(key=lambda item: item["title"])
    for item in random.Random(1).sample(contracts, min(count, len(contracts))):
        yield item["paragraphs"][0]["context"][:CONTRACT_LENGTH]


def make_rows(text: str, terms: list[tuple[int, int]]) -> list[tuple[dict[str, float | str], bool]]:
    return [
        (get_features(text, candidate), any(_same(candidate.span, term) for term in terms))
        for candidate in find_candidates(text)
    ]


def _same(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return all(abs(a - b) <= EDGE_TOLERANCE for a, b in zip(first, second, strict=True))


def cross_validate(documents: list[Labelled], extra: list, folds: int = 5) -> dict[str, float]:
    """Score documents by models which saw no other document of the same group."""
    found = right = 0
    groups = [group for _, _, group in documents]
    for train, held_out in GroupKFold(folds).split(numpy.zeros(len(documents)), groups=groups):
        detector = DefinitionCandidateDetector()
        detector.train([row for i in train for row in make_rows(*documents[i][:2])] + extra)
        for i in held_out:
            text, terms, _ = documents[i]
            spans = [span.term_span for span in detector.find_definition_spans(text)]
            found += len(spans)
            right += sum(any(_same(span, term) for span in spans) for term in terms)
    precision = right / max(found, 1)
    recall = right / max(sum(len(terms) for _, terms, _ in documents), 1)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-9)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cuad", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--contracts", type=int, default=120, help="contracts to label with the rules")
    parser.add_argument("--output", type=Path, default=Path(BUNDLED_MODEL_PATH))
    args = parser.parse_args()

    by_rules = [
        (get_features(text, candidate), candidate.structure is not None)
        for text in read_contracts(args.cuad, args.split, LABELS, args.contracts)
        for candidate in find_candidates(text)
    ]
    documents = [*read_labels(LABELS), *read_sentences(SENTENCES)]
    scores = cross_validate(documents, by_rules)
    print("cross-validated:", ", ".join(f"{name} {value:.3f}" for name, value in scores.items()))

    detector = DefinitionCandidateDetector()
    detector.train([row for text, terms, _ in documents for row in make_rows(text, terms)] + by_rules)
    path = detector.save(args.output)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
