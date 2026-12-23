#!/usr/bin/env python3
"""Train the contract models that ship inside the package.

Both models use word and word-pair counts with a linear classifier, so they give
the same answer every time, need no gensim, and run on any supported Python.

Training data:
    * LexPredict's released corpora, as listed in the asset manifest.
    * The ``dev`` half of the held-out sets (CUAD, court opinions and Federal
      Register notices). The ``test`` half is never read here.

ContraxSuite samples are never used for training: their licence asks for
share-alike, and keeping them out makes them an independent check.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tarfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from lexnlp.extract.en.contracts.runtime_model import CONTRACT_TYPE_CORPUS_TAG, ensure_tag_downloaded
from lexnlp.ml.calibration import expected_calibration_error, fit_score_scale
from lexnlp.ml.linear_text_model import TextBlock, build_features, save_linear_text_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.contract_benchmark import UNCLEAR_TYPES, Document, load_contracts, load_not_contracts

DATA = Path(__file__).resolve().parent.parent / "lexnlp" / "extract" / "en" / "contracts" / "data"
NEGATIVE_TAGS = (
    "corpus/uspto-sample/0.1",
    "corpus/sec-edgar-forms-3-4-5-8k-10k-sample/0.1",
    "corpus/arxiv-abstracts-with-agreement/0.1",
    "corpus/eurlex-sample-10000/0.1",
)
NOT_A_CONTRACT = "NOT A CONTRACT"
OTHER = "OTHER CONTRACT"
HEAD = 4000
TITLE = 300
MIN_EXAMPLES = 5
SEED = 7


def read_corpus(tag: str, *, limit: int | None = None, characters: int = 60000) -> list[tuple[str, str]]:
    """Return ``(member name, text)`` pairs, a random ``limit`` of them if given."""
    with tarfile.open(ensure_tag_downloaded(tag), mode="r:*") as archive:
        members = [m for m in archive.getmembers() if m.isfile() and m.name.lower().endswith(".txt")]
        members.sort(key=lambda member: member.name)
        if limit is not None and len(members) > limit:
            members = random.Random(SEED).sample(members, limit)
        documents = []
        # Archive order: seeking back in a compressed stream starts it again.
        for member in sorted(members, key=lambda member: member.offset):
            file = archive.extractfile(member)
            text = file.read(characters * 2).decode("utf-8", errors="ignore").strip() if file else ""
            if len(text) > 200:
                documents.append((member.name, text[:characters]))
    return documents


def near_duplicate_groups(texts: Sequence[str], similarity: float = 0.85) -> np.ndarray:
    """Give near-identical documents one group number, so a split keeps them together."""
    vectors = TfidfVectorizer(sublinear_tf=True, min_df=2).fit_transform([text[:HEAD] for text in texts])
    return connected_components((vectors @ vectors.T) >= similarity, directed=False)[1]


def merge_rare_labels(labels: Sequence[str]) -> list[str]:
    """Fold types with too few examples to learn into the catch-all type."""
    counts = Counter(labels)
    return [label if counts[label] >= MIN_EXAMPLES else OTHER for label in labels]


CONTRACT_TYPE_BLOCKS = (TextBlock("title", TITLE, 8000), TextBlock("body", HEAD, 20000))
IS_CONTRACT_BLOCKS = (TextBlock("body", HEAD, 20000, min_df=3),)


def contract_type_pipeline() -> Pipeline:
    """Read the title area on its own as well as the first page or so."""
    return Pipeline(
        [("features", build_features(CONTRACT_TYPE_BLOCKS)), ("classifier", LinearSVC(C=0.5, class_weight="balanced"))]
    )


def train_contract_type(development: Sequence[Document]) -> tuple[Pipeline, dict[str, float]]:
    """Fit the contract-type model and calibrate it on documents each fold left out."""
    # The corpus files some letters of agreement under "NOT A CONTRACT". Learning
    # that as a type made the model reject real amendments and letters. Whether a
    # text is a contract at all is the other model's job.
    corpus = [
        (name.split("/")[-2], text)
        for name, text in read_corpus(CONTRACT_TYPE_CORPUS_TAG)
        if NOT_A_CONTRACT not in name
    ]
    corpus += [(d.label, d.text) for d in development if d.source == "cuad" and d.label]
    labels = np.asarray(merge_rare_labels([label for label, _ in corpus]))
    texts = np.asarray([text for _, text in corpus], dtype=object)
    classes, answers = np.unique(labels, return_inverse=True)
    scores = np.full((len(texts), len(classes)), -30.0)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train, held_out in folds.split(texts, labels, near_duplicate_groups(texts)):
        fitted = contract_type_pipeline().fit(texts[train], labels[train])
        columns = np.searchsorted(classes, fitted.classes_)
        scores[np.ix_(held_out, columns)] = fitted.decision_function(texts[held_out])
    scale = fit_score_scale(scores, answers)
    scaled = np.exp(scale * (scores - scores.max(axis=1, keepdims=True)))
    confidence = 1.0 / scaled.sum(axis=1)
    correct = scores.argmax(axis=1) == answers
    report = {
        "documents": len(texts),
        "types": len(classes),
        "score_scale": scale,
        "cross_validated_accuracy": float(correct.mean()),
        "cross_validated_calibration_error": expected_calibration_error(confidence, correct),
    }
    return contract_type_pipeline().fit(texts, labels), report


def rename_agreement(text: str, chooser: random.Random) -> str:
    """Replace "agreement" with other names for a contract.

    Without these copies the model leans on that one word and misses deeds,
    leases and terms of service.
    """
    names = ("deed", "contract", "terms", "lease", "indenture", "charter")

    def replace(match: re.Match[str]) -> str:
        name, word = chooser.choice(names), match.group()
        return name.upper() if word.isupper() else name.capitalize() if word[0].isupper() else name

    return re.sub(r"\bagreement\b", replace, text, flags=re.IGNORECASE)


def augment(texts: Sequence[str], *, contracts: bool, chooser: random.Random) -> list[str]:
    """Add later passages, short openings and, for contracts, renamed copies."""
    examples = [text[:HEAD] for text in texts]
    for text in texts:
        if len(text) > 2 * HEAD:
            start = chooser.randrange(len(text) - HEAD)
            examples.append(text[start : start + HEAD])
        examples.append(text[: chooser.choice((400, 800, 1500))])
        if contracts:
            examples.append(rename_agreement(text[:HEAD], chooser))
    return examples


def train_is_contract(
    development: Sequence[Document], not_contracts: Sequence[Document]
) -> tuple[Pipeline, dict[str, float]]:
    """Fit the is-contract model."""
    positives = [text for name, text in read_corpus(CONTRACT_TYPE_CORPUS_TAG) if NOT_A_CONTRACT not in name]
    positives += [d.text[:60000] for d in development if d.source == "cuad" and d.label not in UNCLEAR_TYPES]
    negatives = [text for tag in NEGATIVE_TAGS for _, text in read_corpus(tag, limit=1000)]
    negatives += [document.text for document in not_contracts]
    chooser = random.Random(SEED)
    contract_texts = augment(positives, contracts=True, chooser=chooser)
    other_texts = augment(negatives, contracts=False, chooser=chooser)
    pipeline = Pipeline(
        [
            ("features", build_features(IS_CONTRACT_BLOCKS)),
            ("classifier", LogisticRegression(C=30.0, class_weight="balanced", max_iter=1000)),
        ]
    ).fit(contract_texts + other_texts, [True] * len(contract_texts) + [False] * len(other_texts))
    return pipeline, {"contracts": len(positives), "not_contracts": len(negatives)}


def save(pipeline: Pipeline, path: Path, *, scale: float = 1.0) -> Path:
    """Write a trained pipeline in the format the package loads."""
    classifier = pipeline.named_steps["classifier"]
    return save_linear_text_model(
        path,
        features=pipeline.named_steps["features"],
        classes=classifier.classes_,
        coefficients=classifier.coef_ * scale,
        intercepts=classifier.intercept_ * scale,
    )


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "lexnlp-benchmark")
    args = parser.parse_args(argv)
    development = load_contracts("dev", args.cache)
    contract_type, type_report = train_contract_type(development)
    is_contract, is_report = train_is_contract(development, load_not_contracts("dev", args.cache))
    save(contract_type, args.output / "contract_type.npz", scale=type_report["score_scale"])
    save(is_contract, args.output / "is_contract.npz")
    report = json.dumps({"contract_type": type_report, "is_contract": is_report}, indent=2, sort_keys=True)
    (args.output / "training_report.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
