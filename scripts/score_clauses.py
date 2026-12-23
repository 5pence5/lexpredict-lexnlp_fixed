#!/usr/bin/env python
"""Score definitions, conditions and constraints against the labelled contract passages.

    python scripts/score_clauses.py              # tune on this half
    python scripts/score_clauses.py --show       # and list its mistakes
    python scripts/score_clauses.py --split test # confirm once, totals only

The shared scoreboard compares whether terms are found. This script adds what it has no column for: the
meaning, the clause, the limit and the operator. The labels were made by AI (see
``benchmarks/labels/clauses/GUIDE.md``), so the scores are agreement with those labels and not accuracy.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

import regex as re

from lexnlp.extract.common.annotation_locator_type import AnnotationLocatorType
from lexnlp.extract.en.definitions import parser_ml_classifier

LABELS = Path(__file__).resolve().parents[1] / "benchmarks/labels"
LABEL_FILES = {
    "en": ("definitions-cuad.jsonl", "clauses/conditions-constraints-cuad.jsonl"),
    "de": ("clauses/german.jsonl",),
    "es": ("clauses/spanish.jsonl",),
    "pt": ("clauses/portuguese.jsonl",),
}
# type: (key of the labelled part, key of the labelled class)
PARTS = {
    "definition": ("meaning", "kind"),
    "condition": ("clause", "kind"),
    "constraint": ("limit", "operator"),
}
RE_WORD = re.compile(r"\w+|\[")

Span = tuple[int, int]


@dataclass
class Item:
    span: Span
    part: Span | None
    label: str | None


@dataclass
class Score:
    found: int = 0
    labelled: int = 0
    part_scores: list[float] = field(default_factory=list)
    right_labels: int = 0
    mistakes: list[str] = field(default_factory=list)

    @property
    def matched(self) -> int:
        return len(self.part_scores)

    @property
    def precision(self) -> float:
        return self.matched / max(self.found, 1)

    @property
    def recall(self) -> float:
        return self.matched / max(self.labelled, 1)

    @property
    def f1(self) -> float:
        return 2 * self.matched / max(self.found + self.labelled, 1)

    @property
    def part_f1(self) -> float:
        """Mean word overlap between the labelled and the extracted part, over the matched items."""
        return sum(self.part_scores) / max(self.matched, 1)

    @property
    def part_exact(self) -> float:
        return sum(score == 1 for score in self.part_scores) / max(self.matched, 1)

    @property
    def label_accuracy(self) -> float:
        return self.right_labels / max(self.matched, 1)


def extract(text: str, kind: str, use_model: bool = False, language: str = "en") -> Iterator[Item]:
    module = import_module(f"lexnlp.extract.{language}.{kind}s")
    if kind == "definition":
        if language != "en":
            for ant in module.get_definition_annotations(text):
                yield Item(ant.coords, ant.definition_coords, ant.kind)
            return
        locator = AnnotationLocatorType.MlWordVectorBased if use_model else AnnotationLocatorType.RegexpBased
        for ant in module.get_definition_annotations(text, locator_type=locator):
            yield Item(ant.coords, ant.definition_coords, ant.kind)
    elif kind == "condition":
        for ant in module.get_condition_annotations(text):
            yield Item(ant.cue_coords or ant.coords, ant.clause_coords, ant.kind)
    else:
        for ant in module.get_constraint_annotations(text):
            # phrases such as "within the Territory" are reported without an operator: they limit nothing
            if ant.operator:
                yield Item(ant.cue_coords or ant.coords, ant.value_coords, ant.operator)


def score(split: str, use_model: bool = False, language: str = "en", labels: Path = LABELS) -> dict[str, Score]:
    if use_model and not parser_ml_classifier.initialized:
        parser_ml_classifier.load_compressed()
    scores = {kind: Score() for kind in PARTS}
    for name in LABEL_FILES[language]:
        for line in (labels / name).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["split"] != split:
                continue
            for kind in row["types"]:
                part, label = PARTS[kind]
                gold = [
                    Item((s["start"], s["end"]), tuple(s[part]) if s.get(part) else None, s.get(label))
                    for s in row["spans"]
                    if s["type"] == kind
                ]
                _add(scores[kind], row["text"], gold, list(extract(row["text"], kind, use_model, language)), kind)
    return scores


def _add(total: Score, text: str, gold: list[Item], found: list[Item], kind: str) -> None:
    total.found += len(found)
    total.labelled += len(gold)
    left = list(found)
    for item in gold:
        match = next((other for other in left if _is_match(text, item.span, other.span, kind)), None)
        if match is None:
            total.mistakes.append(f"missed {kind}: {_quote(text, item.span)}")
            continue
        left.remove(match)
        total.part_scores.append(_get_overlap(text, item.part, match.part))
        total.right_labels += item.label == match.label
        if total.part_scores[-1] < 1:
            total.mistakes.append(
                f"{kind} {_quote(text, item.span, 0)}: {_quote(text, match.part, 0)} is not {_quote(text, item.part, 0)}"
            )
    total.mistakes.extend(f"wrong {kind}: {_quote(text, item.span)}" for item in left)


def _is_match(text: str, first: Span, second: Span, kind: str) -> bool:
    if first[0] >= second[1] or second[0] >= first[1]:
        return False
    return kind != "definition" or _get_words(text, first) == _get_words(text, second)


def _get_words(text: str, span: Span) -> list[Span]:
    return [match.span() for match in RE_WORD.finditer(text, *span)]


def _get_overlap(text: str, first: Span | None, second: Span | None) -> float:
    if not first or not second:
        return float(first == second)
    words, others = set(_get_words(text, first)), set(_get_words(text, second))
    return 2 * len(words & others) / max(len(words) + len(others), 1)


def _quote(text: str, span: Span | None, context: int = 50) -> str:
    return repr(text[max(0, span[0] - context) : span[1] + context]) if span else "nothing"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--language", choices=sorted(LABEL_FILES), default="en")
    parser.add_argument(
        "--labels",
        type=Path,
        default=LABELS,
        help="folder of the label files; only the English ones are in this repository",
    )
    parser.add_argument("--model", action="store_true", help="find definitions with the trained model")
    parser.add_argument("--show", action="store_true", help="list the mistakes (dev only)")
    args = parser.parse_args()
    if args.show and args.split == "test":
        parser.error("the mistakes on the test half are not shown, so that it stays unseen")

    scores = score(args.split, args.model, args.language, args.labels)
    print("| | Precision | Recall | F1 | Part: word F1 | Part: exact | Class right |")
    print("|---|---|---|---|---|---|---|")
    for kind, s in scores.items():
        values = (s.precision, s.recall, s.f1, s.part_f1, s.part_exact, s.label_accuracy)
        print(f"| {kind} |", " | ".join(f"{value:.3f}" for value in values), "|")
    if args.show:
        for s in scores.values():
            print("\n".join(s.mistakes))


if __name__ == "__main__":
    main()
