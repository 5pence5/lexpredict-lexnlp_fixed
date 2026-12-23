"""Build a small contract question set from CUAD v1. Standard library only.

    python lexnext/ai/tools/cuad_build.py [--out DIR] [--split CSV]

Source: Contract Understanding Atticus Dataset (CUAD) v1, The Atticus Project, CC BY 4.0,
https://zenodo.org/records/4595826. The data is written outside the repository and never committed.

What the output can and cannot support:

* "Unanswerable" means only that CUAD has no label for the category. Its annotators missed
  clauses, and some categories have narrow definitions, so a correct answer to an "unanswerable"
  question is possible.
* Contracts are short and chosen to be rich in labels and varied in type. They are not a random
  sample.
* Only the "dev" side of the shared split is used. The "test" side stays unseen.

Every question is ours; CUAD's own prompt text is not used. Offsets count Unicode code points.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

URL = "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content"
ZIP_MD5 = "c38f490a984420b8a62600db401fafd5"  # as published by Zenodo
JSON_SHA256 = "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae"
MEMBER = "CUAD_v1/CUAD_v1.json"

SEED = 20261223
CONTRACTS = 24
MAX_CHARS = 16_000
MIN_CHARS = 2_000  # shorter files are signature stubs and one-line amendments
PER_CONTRACT = 6
ANSWERABLE_TOTAL = 86  # of 144, so 60%
MIN_LABELS = 4

QUESTIONS = {
    "Governing Law": "Which law governs this agreement?",
    "Agreement Date": "What date is this agreement dated or signed?",
    "Effective Date": "On what date does this agreement take effect?",
    "Expiration Date": "When does the initial term of this agreement end?",
    "Renewal Term": (
        "After the initial term, does this agreement renew or extend, and for how long?"
    ),
    "Notice Period To Terminate Renewal": "How much notice must a party give to stop a renewal?",
    "Parties": "Who are the parties to this agreement?",
    "Cap On Liability": "Is there a limit on how much, or for what losses, a party can be liable?",
    "Anti-Assignment": (
        "Does a party need consent, or have to give notice, to assign this agreement?"
    ),
    "Termination For Convenience": "Can a party end this agreement without giving a reason?",
    "Non-Compete": "Is a party restricted from competing with the other party?",
    "Exclusivity": "Does this agreement commit a party to deal exclusively with the other?",
    "Audit Rights": "Can a party audit or inspect the other party's books, records or premises?",
    "Insurance": "Is a party required to carry insurance?",
}

# Every contract has parties, so a missing Parties label is a labelling gap and never a fair
# negative.
NEVER_UNANSWERABLE = {"Parties"}

# Matched in order against the end of the CUAD title, where the filing's own document name sits.
TYPES = (
    "joint filing", "non-competition", "co-branding", "hosting", "franchise", "reseller",
    "distribut", "outsourcing", "endorsement", "sponsorship", "license", "maintenance",
    "strategic alliance", "affiliate", "agency", "promotion", "manufactur", "supply",
    "intellectual property", "consulting", "collaboration", "joint venture",
    "transportation", "marketing", "development", "service",
)  # fmt: skip


def fetch(folder: Path) -> list[dict[str, Any]]:
    """Download CUAD into ``folder`` if needed, check its hashes and return its contracts."""
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "CUAD_v1.zip"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as response, partial.open("wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        partial.replace(archive)
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    if digest != ZIP_MD5:
        raise SystemExit(f"{archive} has md5 {digest}, expected {ZIP_MD5}; delete it and try again")
    with zipfile.ZipFile(archive) as bundle:
        raw = bundle.read(MEMBER)
    if hashlib.sha256(raw).hexdigest() != JSON_SHA256:
        raise SystemExit(f"{MEMBER} is not the file this script was written for")
    data: list[dict[str, Any]] = json.loads(raw)["data"]
    return data


def contract_type(title: str) -> str:
    """Guess the type of a contract from the end of its title."""
    tail = title.lower()[-70:]
    return next((name for name in TYPES if name in tail), "other")


def gold_spans(answers: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Return the distinct labelled spans in order, after checking them against ``text``."""
    unique = sorted(
        {(a["answer_start"], a["answer_start"] + len(a["text"]), a["text"]) for a in answers}
    )
    for start, end, quote in unique:
        assert quote, start
        assert text[start:end] == quote, (start, end, quote)
    return [{"start": start, "end": end, "text": quote} for start, end, quote in unique]


def load_candidates(data: list[dict[str, Any]], split_csv: Path) -> list[dict[str, Any]]:
    """Return the development contracts of suitable length that have enough labels."""
    with split_csv.open(encoding="utf-8", newline="") as handle:
        split = {row["title"]: row for row in csv.DictReader(handle)}
    found = []
    for item in data:
        row = split.get(item["title"])
        if row is None or row["split"] != "dev":
            continue
        (paragraph,) = item["paragraphs"]
        text = paragraph["context"]
        if not MIN_CHARS <= len(text) < MAX_CHARS:
            continue
        answers = {qa["id"].rsplit("__", 1)[1]: qa["answers"] for qa in paragraph["qas"]}
        gold = {category: gold_spans(answers[category], text) for category in QUESTIONS}
        labelled = [category for category in QUESTIONS if gold[category]]
        if len(labelled) >= MIN_LABELS:
            found.append(
                {
                    "id": item["title"],
                    "group": row["group"],
                    "type": contract_type(item["title"]),
                    "text": text,
                    "gold": gold,
                    "labelled": labelled,
                }
            )
    return found


def choose_contracts(candidates: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Take one contract per company, least-used type first, then the one with the rarest labels."""
    pool = sorted(candidates, key=lambda c: c["id"])
    rng.shuffle(pool)
    frequency = Counter(category for c in pool for category in c["labelled"])
    types: Counter[str] = Counter()
    chosen: list[dict[str, Any]] = []
    while pool and len(chosen) < CONTRACTS:
        best = min(
            pool, key=lambda c: (types[c["type"]], -sum(1 / frequency[k] for k in c["labelled"]))
        )
        chosen.append(best)
        types[best["type"]] += 1
        pool = [c for c in pool if c["group"] != best["group"]]
    if len(chosen) < CONTRACTS:
        raise SystemExit(f"only {len(chosen)} contracts qualify, {CONTRACTS} wanted")
    return chosen


def choose_questions(
    chosen: list[dict[str, Any]], rng: random.Random
) -> dict[str, dict[str, bool]]:
    """Pick categories per contract, keeping both classes balanced.

    Each category's share of both classes is as even as the labels allow.
    """
    base, extra = divmod(ANSWERABLE_TOTAL, CONTRACTS)
    richest = sorted(chosen, key=lambda c: -len(c["labelled"]))
    supply = Counter(category for c in chosen for category in c["labelled"])
    used: dict[bool, Counter[str]] = {True: Counter(), False: Counter()}
    picks: dict[str, dict[str, bool]] = {}
    for position, contract in enumerate(richest):
        wanted = base + (position < extra)
        labelled = contract["labelled"]
        missing = [k for k in QUESTIONS if k not in labelled and k not in NEVER_UNANSWERABLE]
        picks[contract["id"]] = {}
        for answerable, options, count in (
            (True, labelled, wanted),
            (False, missing, PER_CONTRACT - wanted),
        ):
            tally = used[answerable]
            rng.shuffle(options)
            options.sort(key=lambda k: (tally[k], supply[k] if answerable else 0))
            if len(options) < count:
                raise SystemExit(f"{contract['id']}: not enough categories to ask about")
            for category in options[:count]:
                tally[category] += 1
                picks[contract["id"]][category] = answerable
    return picks


def build(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose contracts and questions and return them as records ready to write."""
    rng = random.Random(SEED)
    chosen = choose_contracts(candidates, rng)
    picks = choose_questions(chosen, rng)
    records = []
    for contract in sorted(chosen, key=lambda c: c["id"]):
        asked = picks[contract["id"]]
        questions = [
            {
                "category": category,
                "question": wording,
                "answerable": asked[category],
                "gold": contract["gold"][category],
            }
            for category, wording in QUESTIONS.items()
            if category in asked
        ]
        assert all(q["answerable"] == bool(q["gold"]) for q in questions)
        text = contract["text"]
        records.append(
            {
                "id": contract["id"],
                "type": contract["type"],
                "split": "dev",
                "text": text,
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "questions": questions,
            }
        )
    return records


def check(path: Path) -> list[dict[str, Any]]:
    """Read the written file back and check it, so the assertions cover what a reader will load."""
    with path.open(encoding="utf-8", newline="\n") as handle:
        records = [json.loads(line) for line in handle]
    assert len(records) == CONTRACTS
    for record in records:
        text = record["text"]
        assert len(text) < MAX_CHARS
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == record["sha256"]
        assert len(record["questions"]) == PER_CONTRACT
        for question in record["questions"]:
            for span in question["gold"]:
                assert text[span["start"] : span["end"]] == span["text"]
    return records


def report(records: list[dict[str, Any]]) -> None:
    """Print the size and make-up of the question set."""
    sizes = sorted(len(r["text"]) for r in records)
    asked = [q for r in records for q in r["questions"]]
    yes = Counter(q["category"] for q in asked if q["answerable"])
    no = Counter(q["category"] for q in asked if not q["answerable"])
    print(
        f"{len(records)} contracts, {len(asked)} questions, "
        f"{yes.total()} answerable, {no.total()} not"
    )
    quartiles = [round(q) for q in statistics.quantiles(sizes, n=4)]
    print(f"characters: min {sizes[0]}, quartiles {quartiles}, max {sizes[-1]}, total {sum(sizes)}")
    print("types:", dict(Counter(r["type"] for r in records).most_common()))
    for category in QUESTIONS:
        print(f"{category:36} answerable {yes[category]:3}  not {no[category]:3}")


def main() -> None:
    """Build the question set from the command line."""
    parser = argparse.ArgumentParser(description="Build the small CUAD question set.")
    parser.add_argument("--out", type=Path, default=Path("/tmp/evaldata"))
    parser.add_argument(
        "--split", type=Path, default=Path("/mnt/project-files/scoreboard/cuad_split.csv")
    )
    args = parser.parse_args()
    candidates = load_candidates(fetch(args.out / "raw"), args.split)
    path = args.out / "cuad_small.jsonl"
    # ASCII escapes keep characters such as U+2028 from being read as line ends.
    lines = [json.dumps(record, ensure_ascii=True) + "\n" for record in build(candidates)]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    print(f"{len(candidates)} contracts qualified; wrote {path}")
    report(check(path))


if __name__ == "__main__":
    main()
