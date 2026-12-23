#!/usr/bin/env python3
"""Score the contract models on documents they were not trained on.

The repository holds labels, links and checksums only. Document text is
downloaded from its publisher when the benchmark runs, because it names people
and companies.

Sources:
    * CUAD v1 (CC BY 4.0), with the contract type taken from CUAD's folders.
    * LexPredict's ContraxSuite samples (CC BY-SA 4.0).
    * US court opinions from the Caselaw Access Project (public domain).
    * US Federal Register documents from GovInfo (public domain).
    * Contracts, templates and other documents from GOV.UK (Open Government
      Licence v3.0). Reading its PDF files needs the ``pdftotext`` program.

Documents of one company share a ``group`` and never straddle the ``dev`` and
``test`` halves. Tune on ``dev``. Run ``test`` to confirm a finished change.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

HELD_OUT = Path(__file__).resolve().parent.parent / "test_data" / "model_quality" / "held_out"
CUAD_URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"
SAMPLES_COMMIT = "2e01728e21e2ba8181e6cdb25c180dc29d311449"
SAMPLES_URL = f"https://codeload.github.com/LexPredict/lexpredict-contraxsuite-samples/tar.gz/{SAMPLES_COMMIT}"
#: Benefit plans are neither clearly contracts nor clearly not.
UNCLEAR_TYPES = frozenset({"retirement-plan"})
#: ContraxSuite sorts its samples into wide folders. These narrower types are
#: right answers too: its employment folder holds many severance agreements, and
#: its construction folder many construction loans.
ALSO_RIGHT = {
    "EMPLOYMENT AGREEMENT": frozenset({"SEVERANCE AGREEMENT", "SEPARATION AGREEMENT"}),
    "construction": frozenset({"CONSTRUCTION CONTRACT", "LOAN AGREEMENT"}),
    "retirement-plan": frozenset({"BENEFIT PLAN"}),
}
NOT_CONTRACT_CHARACTERS = 8000

#: Metric name to value. ``accuracy_interval`` is a pair, everything else a number.
Scores = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Document:
    """One benchmark document. ``label`` is empty when its type is not known."""

    source: str
    name: str
    label: str
    group: str
    split: str
    text: str


def _name_key(name: str) -> str:
    """Compare CUAD titles and file names, which differ in punctuation."""
    return re.sub(r"[^A-Z0-9]", "", re.sub(r"\.(pdf|txt)$", "", name, flags=re.IGNORECASE).upper())


def _sample_key(path: str) -> str:
    """Sample file names can hold people's names, so labels refer to a hash."""
    return hashlib.sha256(path.encode()).hexdigest()[:20]


def _read_rows(name: str, split: str) -> list[dict[str, str]]:
    with (HELD_OUT / name).open(encoding="utf-8", newline="") as file:
        return [row for row in csv.DictReader(file) if row["split"] == split]


def _open_archive(path: Path) -> Iterator[tuple[str, Callable[[], bytes]]]:
    """Yield the name of every file with a function that reads it.

    Archive order matters, because seeking back in a compressed tar is slow.
    """
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                yield name, partial(archive.read, name)
        return
    with tarfile.open(path, mode="r:*") as archive:
        for member in archive:
            file = archive.extractfile(member) if member.isfile() else None
            if file is not None:
                yield member.name, file.read


def _read_archive(path: Path, key: Callable[[str], str], wanted: set[str]) -> dict[str, str]:
    """Read the wanted text files."""
    return {
        key(name): read().decode("utf-8", errors="ignore").strip()
        for name, read in _open_archive(path)
        if name.lower().endswith(".txt") and key(name) in wanted
    }


def _download(url: str, destination: Path) -> Path:
    """Download ``url`` once and keep it in the cache folder."""
    if destination.exists():
        return destination
    from lexnlp.ml.catalog.download import build_retry_session

    response = build_retry_session().get(url, timeout=120, headers={"User-Agent": "lexnlp-benchmark"})
    response.raise_for_status()
    destination.parent.mkdir(parents=True, exist_ok=True)
    unfinished = destination.with_name(destination.name + ".part")
    unfinished.write_bytes(response.content)
    unfinished.replace(destination)
    return destination


def load_contracts(split: str, cache: Path) -> list[Document]:
    """Load the labelled contracts of one half."""
    rows = _read_rows("contracts.csv", split)
    keys = {
        "cuad": {_name_key(row["name"]) for row in rows if row["source"] == "cuad"},
        "contraxsuite-samples": {row["name"] for row in rows if row["source"] != "cuad"},
    }
    texts = {
        "cuad": _read_archive(
            _download(CUAD_URL, cache / "cuad-v1.zip"),
            lambda name: _name_key(PurePosixPath(name).name),
            keys["cuad"],
        ),
        "contraxsuite-samples": _read_archive(
            _download(SAMPLES_URL, cache / f"contraxsuite-samples-{SAMPLES_COMMIT}.tar.gz"),
            lambda name: _sample_key(name.partition("/")[2]),
            keys["contraxsuite-samples"],
        ),
    }
    documents = []
    for row in rows:
        name = _name_key(row["name"]) if row["source"] == "cuad" else row["name"]
        text = texts[row["source"]].get(name)
        if text:
            documents.append(
                Document(row["source"], row["name"], row["contract_type"], row["group"], row["split"], text)
            )
    _require_most(documents, rows, "contracts")
    return documents


def clean_public_document(source: str, raw: str) -> str:
    """Turn a downloaded opinion or notice into the text the checksums describe."""
    if source == "case-law":
        body = json.loads(raw)["casebody"]
        text = (body.get("head_matter") or "") + "\n" + "\n".join(opinion["text"] for opinion in body["opinions"])
    else:
        text = html.unescape(re.sub(r"<[^>]+>", "", raw))
        text = re.split(r"-{40,}\n", text, maxsplit=1)[-1]
    return text.strip()[:NOT_CONTRACT_CHARACTERS]


def load_not_contracts(split: str, cache: Path) -> list[Document]:
    """Load court opinions and government notices, half of which say "agreement"."""
    rows = _read_rows("not_contracts.csv", split)

    def load(row: dict[str, str]) -> Document | None:
        try:
            path = _download(row["url"], cache / row["source"] / f"{row['sha256']}.raw")
        except OSError as error:
            print(f"Could not download {row['url']}: {error}", file=sys.stderr)
            return None
        text = clean_public_document(row["source"], path.read_bytes().decode("utf-8", errors="ignore"))
        if hashlib.sha256(text.encode()).hexdigest() != row["sha256"]:
            print(f"Changed since it was labelled, skipped: {row['url']}", file=sys.stderr)
            return None
        return Document(row["source"], row["id"], "", row["id"], row["split"], text)

    with ThreadPoolExecutor(max_workers=6) as pool:
        documents = [document for document in pool.map(load, rows) if document is not None]
    _require_most(documents, rows, "documents that are not contracts")
    return documents


def read_office_file(path: Path) -> str:
    """Return the text of a PDF, Word or OpenDocument file. Long PDFs are cut."""
    if path.read_bytes()[:5] == b"%PDF-":
        result = subprocess.run(["pdftotext", "-l", "12", str(path), "-"], capture_output=True, check=True, timeout=120)
        return result.stdout.decode("utf-8", errors="ignore").strip()
    with zipfile.ZipFile(path) as archive:
        name = "content.xml" if "content.xml" in archive.namelist() else "word/document.xml"
        xml = archive.read(name).decode("utf-8", errors="ignore")
    xml = re.sub(r"</(?:w:p|text:p|text:h)>", "\n", xml)
    xml = re.sub(r"<(?:w:tab|text:tab|text:s)\b[^>]*/>", " ", xml)
    return html.unescape(re.sub(r"<[^>]+>", "", xml)).strip()


def load_uk_documents(split: str, cache: Path) -> list[Document]:
    """Load GOV.UK documents. ``label`` is empty for those that are not contracts."""
    rows = _read_rows("uk_documents.csv", split)

    def load(row: dict[str, str]) -> Document | None:
        try:
            path = _download(row["url"], cache / row["source"] / row["sha256"])
        except OSError as error:
            print(f"Could not download {row['url']}: {error}", file=sys.stderr)
            return None
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            print(f"Changed since it was labelled, skipped: {row['url']}", file=sys.stderr)
            return None
        return Document(
            row["source"], row["url"], row["contract_type"], row["group"], row["split"], read_office_file(path)
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        documents = [document for document in pool.map(load, rows) if document is not None]
    _require_most(documents, rows, "UK documents")
    return documents


def is_right(answers: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    """Tell which answers match their label or one of the narrower types it covers."""
    return np.array(
        [answer == label or answer in ALSO_RIGHT.get(label, ()) for answer, label in zip(answers, labels, strict=True)],
        dtype=bool,
    )


def _require_most(documents: Sequence[Document], rows: Sequence[object], what: str) -> None:
    """Refuse to report a score when many documents are missing."""
    if len(documents) < 0.95 * len(rows):
        raise RuntimeError(f"Only {len(documents)} of {len(rows)} {what} could be loaded")


def score_contract_type(
    probabilities: np.ndarray, classes: Sequence[str], answers: Sequence[str], labels: Sequence[str]
) -> Scores:
    """Summarise predictions.

    Args:
        probabilities: One row per document, one column per class.
        classes: Class name of each column.
        answers: What ``detect_contract_type`` returned: a type, "OTHER CONTRACT"
            for none of them, or empty for "unsure".
        labels: The right contract types.
    """
    from lexnlp.extract.en.contracts.predictors import OTHER_CONTRACT
    from lexnlp.ml.calibration import expected_calibration_error

    given = np.asarray(answers)
    known = np.asarray(classes) != OTHER_CONTRACT
    names, chances = np.asarray(classes)[known], probabilities[:, known]
    order = np.argsort(-chances, axis=1)
    ranked = np.column_stack([is_right(names[order[:, place]], labels) for place in range(min(3, len(names)))])
    named = (given != "") & (given != OTHER_CONTRACT)
    return {
        "documents": len(given),
        "accuracy_top1": float(ranked[:, 0].mean()),
        "accuracy_top3": float(ranked.any(axis=1).mean()),
        "calibration_error": expected_calibration_error(chances.max(axis=1), ranked[:, 0]),
        "answered": float(named.mean()),
        "accuracy_when_answered": float(is_right(given, labels)[named].mean()) if named.any() else 0.0,
        "said_other": float((given == OTHER_CONTRACT).mean()),
    }


def score_is_contract(probabilities: Sequence[float], labels: Sequence[bool]) -> Scores:
    """Summarise is-contract probabilities at the default threshold of 0.5."""
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    scores, truth = np.asarray(probabilities, dtype=float), np.asarray(labels, dtype=bool)
    predicted = scores >= 0.5
    return {
        "documents": len(truth),
        "accuracy": float((predicted == truth).mean()),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, scores)),
    }


def accuracy_interval(correct: Sequence[bool], groups: Sequence[str], *, resamples: int = 2000) -> list[float]:
    """Return the 95% range of the accuracy, resampling companies rather than documents.

    Contracts of one company resemble each other, so they are not independent.
    """
    _, group = np.unique(np.asarray(groups), return_inverse=True)
    hits = np.bincount(group, weights=np.asarray(correct, dtype=float))
    sizes = np.bincount(group)
    drawn = np.random.default_rng(0).integers(0, len(sizes), (resamples, len(sizes)))
    low, high = np.percentile(hits[drawn].sum(axis=1) / sizes[drawn].sum(axis=1), [2.5, 97.5])
    return [float(low), float(high)]


def check_floors(scores: dict[str, Scores], floors: dict[str, Scores]) -> list[str]:
    """Return a message for every score below its floor.

    Scores named ``calibration_error`` are errors, so their floor is a ceiling.
    """
    problems = []
    for task, limits in floors.items():
        for metric, limit in limits.items():
            if task not in scores or metric not in scores[task]:
                problems.append(f"{task}.{metric} was not measured")
                continue
            value = scores[task][metric]
            failed = value > limit if metric == "calibration_error" else value < limit
            if failed:
                problems.append(f"{task}.{metric} is {value:.3f}, limit {limit:.3f}")
    return problems


def run(split: str, cache: Path, tasks: Iterable[str]) -> tuple[dict[str, Scores], list[dict[str, object]]]:
    """Score the default models, or those named by the usual environment variables.

    Returns:
        The scores of each task, and one record per document that says whether the
        top answer was right. The records support significance tests. Do not use
        those of the ``test`` half to improve a model.
    """
    from lexnlp.extract.en.contracts.predictors import (
        OTHER_CONTRACT,
        ProbabilityPredictorContractType,
        ProbabilityPredictorIsContract,
    )

    contracts = load_contracts(split, cache)
    uk_documents = load_uk_documents(split, cache)
    scores: dict[str, Scores] = {}
    outcomes: list[dict[str, object]] = []

    def record(task: str, documents: Sequence[Document], correct: Sequence[bool]) -> None:
        scores[task]["accuracy_interval"] = accuracy_interval(correct, [document.group for document in documents])
        outcomes.extend(
            {"task": task, "source": document.source, "name": document.name, "group": document.group, "correct": hit}
            for document, hit in zip(documents, map(bool, correct), strict=True)
        )

    if "contract-type" in tasks:
        predictor = ProbabilityPredictorContractType()
        for source in ("cuad", "contraxsuite-samples", "gov.uk"):
            typed = [d for d in (*contracts, *uk_documents) if d.source == source and d.label]
            texts = [document.text for document in typed]
            labels = [document.label for document in typed]
            probabilities = predictor.pipeline.predict_proba(texts)
            classes = np.asarray(predictor.pipeline.classes_)
            task = f"contract-type/{source}"
            answers = [predictor.detect_contract_type(text) for text in texts]
            scores[task] = score_contract_type(probabilities, classes, answers, labels)
            known = classes != OTHER_CONTRACT
            record(task, typed, is_right(classes[known][probabilities[:, known].argmax(axis=1)], labels))
    if "is-contract" in tasks:
        is_contract = ProbabilityPredictorIsContract()
        positives = [document for document in contracts if document.label not in UNCLEAR_TYPES]
        negatives = load_not_contracts(split, cache)
        uk_contracts = [document for document in uk_documents if document.label]
        uk_others = [document for document in uk_documents if not document.label]
        for task, yes, no in (
            ("is-contract", positives, negatives),
            ("is-contract/gov.uk", uk_contracts, uk_others),
        ):
            documents = [*yes, *no]
            truth = [True] * len(yes) + [False] * len(no)
            given = [is_contract.is_contract(document.text, return_probability=True)[1] for document in documents]
            scores[task] = score_is_contract(given, truth)
            record(task, documents, (np.asarray(given) >= 0.5) == np.asarray(truth))
    return scores, outcomes


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--tasks", nargs="+", choices=("contract-type", "is-contract"), default=None)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "lexnlp-benchmark")
    parser.add_argument("--floors", type=Path, help="JSON file of limits. Exit with an error if a score misses one.")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--outcomes-json", type=Path, help="Also write whether each document was answered correctly.")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)
    scores, outcomes = run(args.split, args.cache, args.tasks or ("contract-type", "is-contract"))
    report = {"split": args.split, "scores": scores}
    print(json.dumps(report, indent=2, sort_keys=True))
    for path, content in ((args.output_json, report), (args.outcomes_json, outcomes)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    problems = check_floors(scores, json.loads(args.floors.read_text(encoding="utf-8"))) if args.floors else []
    for problem in problems:
        print(f"FAILED: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
