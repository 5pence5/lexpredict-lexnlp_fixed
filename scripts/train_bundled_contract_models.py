#!/usr/bin/env python3
"""Train the contract models that ship inside the package.

Both models use word and word-pair counts with a linear classifier, so they give
the same answer every time, need no gensim, and run on any supported Python.

Every source allows this use:
    * KL3M EDGAR agreements by the ALEA Institute (CC BY 4.0): contracts filed
      with the US SEC. They carry no types, so the type is read from the title.
    * The ``dev`` half of the held-out sets: CUAD (CC BY 4.0), GOV.UK documents
      (Open Government Licence v3.0), court opinions and Federal Register
      notices (public domain). The ``test`` half is never trained on.
    * KL3M samples of other SEC filings and US government publications
      (CC BY 4.0), as documents that are not contracts.

ContraxSuite samples are never used for training: their licence asks for
share-alike, and keeping them out makes them an independent check. Filings that
also appear in any held-out set are left out.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from lexnlp.extract.en.contracts.predictors import MIN_CONTRACT_TYPE_PROBABILITY, OTHER_CONTRACT
from lexnlp.ml.calibration import expected_calibration_error, fit_scale_and_none_score
from lexnlp.ml.linear_text_model import TextBlock, build_features, save_linear_text_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.contract_benchmark import (
    Document,
    _download,
    load_contracts,
    load_not_contracts,
    load_uk_documents,
)
from scripts.contract_titles import UNLISTED, type_from_title

DATA = Path(__file__).resolve().parent.parent / "lexnlp" / "extract" / "en" / "contracts" / "data"
KL3M = "https://huggingface.co"
AGREEMENTS = "datasets/alea-institute/kl3m-data-edgar-agreements/resolve/main/data/train-{:05d}-of-00352.parquet"
#: Every sixth file, spread over the filing years.
AGREEMENT_FILES = tuple(AGREEMENTS.format(number) for number in range(1, 352, 6))
OTHER_FILES = tuple(
    f"datasets/alea-institute/kl3m-data-{name}-sample/resolve/main/data/train-00000-of-00001.parquet"
    for name in ("edgar", "govinfo")
)
TOKENIZER = "alea-institute/kl3m-004-128k-cased/resolve/main/tokenizer.json"
#: Words that open a report or an ownership filing, to pick filings that are surely not contracts.
REPORT = re.compile(
    r"form (?:10-?[kq]|8-?k)|schedule 1[34]|prospectus|press release|(?:quarterly|annual) report|proxy statement"
    r"|n-?sar|net (?:income|sales)|statement of",
    re.IGNORECASE,
)
HEAD = 4000
TITLE = 300
MAX_EXAMPLES = 350
#: UK documents are few, so the is-contract model counts each one this many times.
UK_COPIES = 4
MIN_EXAMPLES = 15
#: Share of documents, when calibrating, whose type the model does not know.
UNKNOWN_SHARE = 0.2
FOLDS = 5
SEED = 7

CONTRACT_TYPE_BLOCKS = (TextBlock("title", TITLE, 8000), TextBlock("body", HEAD, 20000, min_df=3))
IS_CONTRACT_BLOCKS = (TextBlock("body", HEAD, 20000, min_df=3),)


def byte_alphabet() -> dict[str, int]:
    """Return the byte that each character of a byte-level tokenizer stands for."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    alphabet = {chr(byte): byte for byte in plain}
    hidden = [byte for byte in range(256) if byte not in plain]
    return alphabet | {chr(256 + place): byte for place, byte in enumerate(hidden)}


def load_tokens(path: Path) -> dict[int, bytes]:
    """Return the bytes of every token, so that texts can be decoded without the tokenizer library."""
    tokenizer = json.loads(path.read_text(encoding="utf-8"))
    alphabet = byte_alphabet()
    tokens = {
        number: bytes(alphabet[character] for character in token)
        for token, number in tokenizer["model"]["vocab"].items()
        if all(character in alphabet for character in token)
    }
    added = {token["id"]: b"" if token["special"] else token["content"].encode() for token in tokenizer["added_tokens"]}
    return tokens | added


def read_filings(path: Path, tokens: dict[int, bytes], *, length: int = 2200) -> Iterator[str]:
    """Yield the opening of every plain-text document in a KL3M file."""
    from pyarrow.parquet import ParquetFile

    for batch in ParquetFile(path).iter_batches(256, columns=["mime_type", "tokens"]):
        for mime_type, numbers in zip(batch["mime_type"], batch["tokens"], strict=True):
            if mime_type.as_py() in ("text/plain", "text/markdown"):
                opening = numbers.values[:length].to_pylist() if len(numbers) else []
                yield b"".join(tokens.get(number, b"") for number in opening).decode("utf-8", errors="ignore").strip()


def phrases(text: str) -> set[int]:
    """Return a fingerprint of a text's opening: every run of eight words."""
    words = re.findall(r"[a-z]+", text[:5000].lower())
    return {hash(tuple(words[start : start + 8])) for start in range(max(1, len(words) - 8))}


class HeldOutFilter:
    """Recognises filings that are also in a held-out set, or were seen before."""

    def __init__(self, held_out: Sequence[str]) -> None:
        self.owners: dict[int, list[int]] = defaultdict(list)
        for number, text in enumerate(held_out):
            for phrase in phrases(text):
                self.owners[phrase].append(number)
        self.seen: set[int] = set()

    def rejects(self, text: str) -> bool:
        """Contracts share stock phrases, so only a large overlap means the same document."""
        found = phrases(text)
        shared = Counter(number for phrase in found for number in self.owners.get(phrase, ()))
        if shared and max(shared.values()) > 0.4 * len(found):
            return True
        middle = hash(tuple(re.findall(r"[a-z]+", text.lower())[60:200]))
        repeated = middle in self.seen
        self.seen.add(middle)
        return repeated


def collect_agreements(cache: Path, tokens: dict[int, bytes], held_out: HeldOutFilter) -> list[tuple[str, str]]:
    """Return ``(type, text)`` pairs, at most ``MAX_EXAMPLES`` per type.

    The pairs are drawn from all files. The first two files alone hold enough
    loans and leases, but a model taught on those hesitates over other years'.
    """
    found = []
    for name in AGREEMENT_FILES:
        for text in read_filings(_download(f"{KL3M}/{name}", cache / "kl3m" / name.replace("/", "_")), tokens):
            kind = type_from_title(text) if len(text) >= 500 else ""
            if kind and kind != UNLISTED:
                found.append((kind, text[:7000]))
    random.Random(SEED).shuffle(found)
    counts: Counter[str] = Counter()
    examples = []
    for kind, text in found:
        if counts[kind] < MAX_EXAMPLES and not held_out.rejects(text):
            counts[kind] += 1
            examples.append((kind, text))
    return examples


def collect_other_filings(cache: Path, tokens: dict[int, bytes]) -> list[str]:
    """Return SEC reports and government publications, which are not contracts."""
    edgar, govinfo = (
        [
            text
            for text in read_filings(_download(f"{KL3M}/{name}", cache / "kl3m" / name.replace("/", "_")), tokens)
            if len(text) > 600
        ]
        for name in OTHER_FILES
    )
    reports = [
        text for text in edgar if REPORT.search(text[:1500]) and not re.search(r"\bagreement\b", text[:600].lower())
    ]
    return reports + govinfo


def fit_classifier(features: object, labels: np.ndarray) -> LinearSVC:
    """Fit one separate "this type or not" score per type."""
    return LinearSVC(C=0.5, class_weight="balanced").fit(features, labels)


def train_contract_type(examples: Sequence[tuple[str, str]]) -> tuple[FeatureUnion, LinearSVC, float, float, dict]:
    """Fit the contract-type model and learn when to answer "none of these".

    Each round hides a fifth of the types and a fifth of the other documents. The
    model of that round has never seen the hidden types, so the score it gives
    them shows what a contract of an unknown type looks like.
    """
    counts = Counter(kind for kind, _ in examples)
    kept = [(kind, text) for kind, text in examples if counts[kind] >= MIN_EXAMPLES]
    labels = np.asarray([kind for kind, _ in kept])
    features = build_features(CONTRACT_TYPE_BLOCKS)
    matrix = features.fit_transform([text for _, text in kept]).tocsr()
    chooser = np.random.default_rng(SEED)
    types = chooser.permutation(np.unique(labels))
    fold = chooser.integers(0, FOLDS, len(labels))
    rounds = []
    for number in range(FOLDS):
        hidden = np.isin(labels, types[number::FOLDS])
        tested = hidden | (fold == number)
        fitted = fit_classifier(matrix[~tested], labels[~tested])
        truth = np.where(hidden[tested], -1, np.searchsorted(fitted.classes_, labels[tested]))
        rounds.append((fitted.decision_function(matrix[tested]), truth))
    settings = [fit_scale_and_none_score(scores, truth, _balance(truth)) for scores, truth in rounds]
    scale, none_score = (float(value) for value in np.mean(settings, axis=0))
    report = _report(rounds, settings) | {
        "documents": len(labels),
        "types": len(types),
        "score_scale": scale,
        "none_score": none_score,
        "examples": {str(kind): int(counts[kind]) for kind in sorted(types)},
    }
    return features, fit_classifier(matrix, labels), scale, none_score, report


def _balance(truth: np.ndarray) -> np.ndarray:
    """Weigh documents so that ``UNKNOWN_SHARE`` of the total has an unknown type."""
    unknown = truth < 0
    weight = UNKNOWN_SHARE / (1 - UNKNOWN_SHARE) * (~unknown).sum() / max(unknown.sum(), 1)
    return np.where(unknown, weight, 1.0)


def _report(rounds: Sequence[tuple[np.ndarray, np.ndarray]], settings: Sequence[tuple[float, float]]) -> dict:
    """Measure each round with the settings learned from the other rounds."""
    chances, others, right, unknown = [], [], [], []
    for number, (scores, truth) in enumerate(rounds):
        scale, none_score = np.mean([pair for place, pair in enumerate(settings) if place != number], axis=0)
        odds = np.exp(np.column_stack([scale * scores, np.full(len(scores), none_score)]))
        odds /= odds.sum(axis=1, keepdims=True)
        chances.append(odds[:, :-1].max(axis=1))
        others.append(odds[:, -1])
        right.append(scores.argmax(axis=1) == truth)
        unknown.append(truth < 0)
    chance, other, correct, new = (np.concatenate(part) for part in (chances, others, right, unknown))
    named = (chance >= MIN_CONTRACT_TYPE_PROBABILITY) & (chance > other)
    return {
        "known_types_accuracy": float(correct[~new].mean()),
        "known_types_calibration_error": expected_calibration_error(chance[~new], correct[~new]),
        "known_types_answered": float(named[~new].mean()),
        "known_types_accuracy_when_answered": float(correct[named & ~new].mean()),
        "unknown_types_given_a_type": float(named[new].mean()),
        "unknown_against_known_auc": float(roc_auc_score(~new, chance)),
    }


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
        if len(text) > 1.5 * HEAD:
            start = chooser.randrange(len(text) - HEAD)
            examples.append(text[start : start + HEAD])
        examples.append(text[: chooser.choice((400, 800, 1500))])
        if contracts:
            examples.append(rename_agreement(text[:HEAD], chooser))
    return examples


def train_is_contract(
    contracts: Sequence[str], others: Sequence[str]
) -> tuple[FeatureUnion, LogisticRegression, dict[str, int]]:
    """Fit the is-contract model."""
    chooser = random.Random(SEED)
    contract_texts = augment(contracts, contracts=True, chooser=chooser)
    other_texts = augment(others, contracts=False, chooser=chooser)
    pipeline = Pipeline(
        [
            ("features", build_features(IS_CONTRACT_BLOCKS)),
            ("classifier", LogisticRegression(C=30.0, class_weight="balanced", max_iter=1000)),
        ]
    ).fit(contract_texts + other_texts, [True] * len(contract_texts) + [False] * len(other_texts))
    report = {"contracts": len(contracts), "not_contracts": len(others)}
    return pipeline.named_steps["features"], pipeline.named_steps["classifier"], report


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "lexnlp-benchmark")
    args = parser.parse_args(argv)
    development = [*load_contracts("dev", args.cache), *load_uk_documents("dev", args.cache)]
    held_out = [*load_contracts("test", args.cache), *load_uk_documents("test", args.cache)]
    trainable: list[Document] = [d for d in development if d.source != "contraxsuite-samples"]
    seen = HeldOutFilter([document.text for document in (*development, *held_out)])
    tokens = load_tokens(_download(f"{KL3M}/{TOKENIZER}", args.cache / "kl3m" / "tokenizer.json"))
    agreements = collect_agreements(args.cache, tokens, seen)

    features, types, scale, none_score, type_report = train_contract_type(
        [*agreements, *((d.label, d.text[:7000]) for d in trainable if d.label)]
    )
    save_linear_text_model(
        args.output / "contract_type.npz",
        features=features,
        classes=np.append(types.classes_, OTHER_CONTRACT),
        coefficients=np.vstack([types.coef_ * scale, np.zeros((1, types.coef_.shape[1]))]),
        intercepts=np.append(types.intercept_ * scale, none_score),
    )

    contracts = [text for kind, text in agreements if kind != "BENEFIT PLAN"]
    contracts = random.Random(SEED).sample(contracts, min(4000, len(contracts)))
    contracts += [d.text[:60000] for d in trainable if d.source == "cuad"]
    contracts += [d.text[:60000] for d in trainable if d.source == "gov.uk" and d.label] * UK_COPIES
    others = collect_other_filings(args.cache, tokens)
    others += [d.text for d in trainable if d.source == "gov.uk" and not d.label] * UK_COPIES
    others += [d.text for d in load_not_contracts("dev", args.cache)]
    features, classifier, contract_report = train_is_contract(contracts, others)
    save_linear_text_model(
        args.output / "is_contract.npz",
        features=features,
        classes=classifier.classes_,
        coefficients=classifier.coef_,
        intercepts=classifier.intercept_,
    )

    report = json.dumps({"contract_type": type_report, "is_contract": contract_report}, indent=2, sort_keys=True)
    (args.output / "training_report.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
