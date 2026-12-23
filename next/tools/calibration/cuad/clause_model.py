# SPDX-License-Identifier: MIT
"""Extractor 2: TF-IDF + one-vs-rest logistic regression over sentence-like segments.

dev:  scores are out of fold (folds grouped by company).
test: scores come from a model trained on all dev contracts. A second file holds
      leave-one-type-out scores: contracts of type g are scored by a model that saw no
      dev contract of type g.
"""

from __future__ import annotations

import argparse
import pickle
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from common import SHORT_KINDS, Doc, InkCounter, Row, load_docs, segments, write_jsonl
from matching import clause_overlap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

MIN_POSITIVES = 5


@dataclass
class SegmentedDoc:
    """A contract, its segments and, for training, the kinds present in each segment."""

    doc: Doc
    spans: list[tuple[int, int]]
    labels: dict[str, set[int]] = field(default_factory=dict)

    @property
    def texts(self) -> list[str]:
        """Segment texts in order."""
        return [self.doc.text[a:b] for a, b in self.spans]


def segment_doc(doc: Doc, *, with_labels: bool) -> SegmentedDoc:
    """Segment a contract and mark which segments match gold spans of each clause kind."""
    result = SegmentedDoc(doc, segments(doc.text))
    if with_labels:
        ink = InkCounter(doc.text)
        for kind, answers in doc.answers.items():
            if kind in SHORT_KINDS:
                continue
            gold = [(start, start + len(text)) for start, text in answers]
            result.labels[kind] = {
                i
                for i, span in enumerate(result.spans)
                if any(clause_overlap(ink, span, other) for other in gold)
            }
    return result


@dataclass
class ClauseModel:
    """A fitted vectoriser and one logistic regression per kind."""

    vectorizer: TfidfVectorizer
    classifiers: dict[str, LogisticRegression]

    @classmethod
    def fit(cls, docs: list[SegmentedDoc], kinds: list[str]) -> ClauseModel:
        """Train on segmented contracts. Kinds with too few positives get no classifier."""
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True, dtype=np.float64
        )
        matrix = vectorizer.fit_transform([text for doc in docs for text in doc.texts])
        classifiers = {}
        for kind in kinds:
            target = np.array(
                [i in doc.labels[kind] for doc in docs for i in range(len(doc.spans))], dtype=int
            )
            if target.sum() >= MIN_POSITIVES:
                model = LogisticRegression(C=10.0, solver="liblinear", random_state=0)
                classifiers[kind] = model.fit(matrix, target)
        return cls(vectorizer, classifiers)

    def candidates(self, item: SegmentedDoc, floor: float, top: int) -> Iterator[Row]:
        """Yield the best segments per kind with a probability of at least `floor`."""
        matrix = self.vectorizer.transform(item.texts)
        for kind, model in self.classifiers.items():
            scores = model.predict_proba(matrix)[:, 1]
            order = np.argsort(-scores, kind="stable")[:top]
            for rank, index in enumerate(order, 1):
                if scores[index] < floor:
                    break
                start, end = item.spans[index]
                yield {
                    "doc": item.doc.title,
                    "kind": kind,
                    "source": "model:clause_tfidf",
                    "score": round(float(scores[index]), 6),
                    "start": start,
                    "end": end,
                    "rank": rank,
                }


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuad", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--floor", type=float, default=0.02)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    dev_docs = load_docs(args.cuad, args.split_csv, ("dev",))
    dev = [segment_doc(doc, with_labels=True) for doc in dev_docs]
    kinds = sorted(set(dev_docs[0].answers) - SHORT_KINDS)
    raw = args.out / "raw"

    def run(train: list[SegmentedDoc], score: list[SegmentedDoc]) -> list[Row]:
        model = ClauseModel.fit(train, kinds)
        missing = sorted(set(kinds) - set(model.classifiers))
        if missing:
            print(f"no classifier (under {MIN_POSITIVES} positive segments): {missing}")
        return [row for item in score for row in model.candidates(item, args.floor, args.top)]

    if args.split == "dev":
        folds = GroupKFold(n_splits=args.folds)
        parts = folds.split(dev, groups=[item.doc.company for item in dev])
        jobs = [([dev[i] for i in fit], [dev[i] for i in held]) for fit, held in parts]
        with ThreadPoolExecutor(args.jobs) as pool:
            results = list(pool.map(lambda job: run(*job), jobs))
        path = raw / "clauses_dev.jsonl"
        print(path, write_jsonl(path, (row for rows in results for row in rows)))
        return

    test_docs = load_docs(args.cuad, args.split_csv, ("test",))
    test = [segment_doc(doc, with_labels=False) for doc in test_docs]
    full = ClauseModel.fit(dev, kinds)
    model_path = args.out / "models" / "clause_tfidf_dev.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(pickle.dumps((full.vectorizer, full.classifiers)))
    path = raw / "clauses_test.jsonl"
    rows = (row for item in test for row in full.candidates(item, args.floor, args.top))
    print(path, write_jsonl(path, rows))

    by_type: dict[str, list[SegmentedDoc]] = defaultdict(list)
    for item in test:
        by_type[item.doc.group].append(item)
    loto = [([d for d in dev if d.doc.group != name], held) for name, held in by_type.items()]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda job: run(*job), loto))
    path = raw / "clauses_test_loto.jsonl"
    print(path, write_jsonl(path, (row for rows in results for row in rows)))


if __name__ == "__main__":
    main()
