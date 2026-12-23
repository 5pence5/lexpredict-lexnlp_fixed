"""Compare predicted spans with labelled answers, and say how sure we are.

Every document yields a small set of counts. Totals, scores and uncertainty
are all computed from those counts, so a score can always be traced back to
the documents behind it.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

WHITESPACE = " \t\r\n\f\v\u00a0"
#: Characters at the edge of a name or date that nobody should lose marks for.
LOOSE_EDGES = WHITESPACE + ".,;:()[]\"'\u201c\u201d\u2018\u2019*_"

Span = tuple[int, int]


@dataclass(frozen=True)
class Answer:
    """One labelled fact. Any one of ``spans`` counts as finding it."""

    spans: tuple[Span, ...]
    #: Acceptable normalised values. Empty when the value is not labelled.
    values: tuple[str, ...] = ()


@dataclass
class Document:
    id: str
    group: str
    split: str
    text: str
    answers: list[Answer]
    #: Areas where a prediction is neither right nor wrong.
    ignore: list[Span] = field(default_factory=list)
    #: Country of the document, such as ``MX``. It decides what "$" means.
    region: str | None = None


@dataclass(frozen=True)
class Prediction:
    start: int
    end: int
    value: str | None = None
    #: How sure the tool is, from 0 to 1. None when it does not say.
    confidence: float | None = None


COUNTS = ("gold", "predicted", "exact", "overlap", "valued", "value_ok", "end_gold", "end_predicted", "end_ok")


def trim(text: str, span: Span, edges: str) -> Span | None:
    start, end = max(0, span[0]), min(len(text), span[1])
    while start < end and text[start] in edges:
        start += 1
    while end > start and text[end - 1] in edges:
        end -= 1
    return (start, end) if start < end else None


def lines_of(text: str, span: Span) -> list[Span]:
    """Cut a long span into the lines it covers."""
    start, end = max(0, span[0]), min(len(text), span[1])
    lines = []
    while start < end:
        stop = text.find("\n", start, end)
        stop = end if stop < 0 else stop
        if stop > start:
            lines.append((start, stop))
        start = stop + 1
    return lines


def _shared(a: Span, b: Span) -> int:
    return min(a[1], b[1]) - max(a[0], b[0])


def score_document(document: Document, predictions: Iterable[Prediction], edges: str = LOOSE_EDGES) -> dict[str, int]:
    """Count hits for one document.

    ``exact`` needs both edges right after trimming ``edges``. ``overlap``
    pairs each answer with at most one prediction, so one huge prediction
    cannot claim every answer it covers. Repeated predictions of the same
    span count once.
    """
    text = document.text
    answers: list[tuple[set[Span], tuple[str, ...]]] = []
    for answer in document.answers:
        spans = {s for s in (trim(text, span, edges) for span in answer.spans) if s}
        if spans:
            answers.append((spans, answer.values))

    predicted: dict[Span, set[str]] = defaultdict(set)
    for item in predictions:
        span = trim(text, (item.start, item.end), edges)
        if span:
            predicted[span].update([item.value] if item.value is not None else [])
    gold_spans = set().union(*(spans for spans, _ in answers)) if answers else set()
    kept = {
        span: values
        for span, values in predicted.items()
        if span in gold_spans
        or any(_shared(span, g) > 0 for g in gold_spans)
        or not any(_shared(span, area) > 0 for area in document.ignore)
    }

    counts = dict.fromkeys(COUNTS, 0)
    counts["gold"] = len(answers)
    counts["predicted"] = len(kept)
    counts["exact"] = sum(any(span in kept for span in spans) for spans, _ in answers)

    candidates = sorted(
        (
            (max(_shared(p, g) / (max(p[1], g[1]) - min(p[0], g[0])) for g in spans), index, p)
            for index, (spans, _) in enumerate(answers)
            for p in kept
            if any(_shared(p, g) > 0 for g in spans)
        ),
        key=lambda c: (-c[0], c[1], c[2]),
    )
    used_answers: set[int] = set()
    used_predictions: set[Span] = set()
    for _, index, span in candidates:
        if index not in used_answers and span not in used_predictions:
            used_answers.add(index)
            used_predictions.add(span)
    counts["overlap"] = len(used_answers)

    for spans, values in answers:
        if values:
            counts["valued"] += 1
            counts["value_ok"] += any(kept[p] & set(values) for p in kept if any(_shared(p, g) > 0 for g in spans))

    gold_ends = {max(end for _, end in spans) for spans, _ in answers}
    predicted_ends = {end for _, end in kept}
    counts["end_gold"] = len(gold_ends)
    counts["end_predicted"] = len(predicted_ends)
    counts["end_ok"] = len(gold_ends & predicted_ends)
    return counts


def judged(
    document: Document, predictions: Iterable[Prediction], edges: str = LOOSE_EDGES, exact: bool = True
) -> list[tuple[float, bool]]:
    """Each stated confidence, and whether that answer was right. Values count when both sides give one."""
    text = document.text
    answers = [
        ({s for span in answer.spans if (s := trim(text, span, edges))}, answer.values) for answer in document.answers
    ]
    out = []
    for item in predictions:
        span = trim(text, (item.start, item.end), edges)
        if span is None or item.confidence is None:
            continue
        near = [(spans, values) for spans, values in answers if any(_shared(span, g) > 0 for g in spans)]
        if not near and any(_shared(span, area) > 0 for area in document.ignore):
            continue
        right = any(
            (span in spans or not exact) and (item.value is None or not values or item.value in values)
            for spans, values in near
        )
        out.append((item.confidence, right))
    return out


def confidence_gap(items: Sequence[tuple[float, bool]], bins: int = 10) -> float | None:
    """Average distance between stated confidence and how often such answers are right.

    Answers are put in up to ``bins`` equally full groups of rising confidence. Equal confidences stay together.
    """
    levels: dict[float, list[bool]] = defaultdict(list)
    for confidence, right in items:
        levels[confidence].append(right)
    gap = stated = right_answers = 0.0
    done = closed = 0
    for confidence in sorted(levels):
        outcomes = levels[confidence]
        stated += confidence * len(outcomes)
        right_answers += sum(outcomes)
        done += len(outcomes)
        if done * bins >= len(items) * (closed + 1):
            gap += abs(stated - right_answers)
            stated = right_answers = 0.0
            closed = done * bins // len(items)
    return _ratio(gap, len(items))


def _ratio(top: float, bottom: float) -> float | None:
    return top / bottom if bottom else None


def _f1(hits: float, predicted: float, gold: float) -> float | None:
    return _ratio(2 * hits, predicted + gold)


METRICS = {
    "exact_precision": lambda c: _ratio(c["exact"], c["predicted"]),
    "exact_recall": lambda c: _ratio(c["exact"], c["gold"]),
    "exact_f1": lambda c: _f1(c["exact"], c["predicted"], c["gold"]),
    "overlap_precision": lambda c: _ratio(c["overlap"], c["predicted"]),
    "overlap_recall": lambda c: _ratio(c["overlap"], c["gold"]),
    "overlap_f1": lambda c: _f1(c["overlap"], c["predicted"], c["gold"]),
    "value_accuracy": lambda c: _ratio(c["value_ok"], c["valued"]),
    "end_f1": lambda c: _f1(c["end_ok"], c["end_predicted"], c["end_gold"]),
}


def total(rows: Iterable[dict[str, int]]) -> dict[str, int]:
    out = dict.fromkeys(COUNTS, 0)
    for row in rows:
        for key in COUNTS:
            out[key] += row[key]
    return out


def by_group(groups: Sequence[str], rows: Sequence[dict[str, int]]) -> list[dict[str, int]]:
    """Add up counts per group, in a stable order."""
    buckets: dict[str, list[dict[str, int]]] = defaultdict(list)
    for group, row in zip(groups, rows, strict=True):
        buckets[group].append(row)
    return [total(buckets[name]) for name in sorted(buckets)]


def _range(values: list[float]) -> tuple[float, float] | None:
    if not values:
        return None
    values.sort()
    return values[int(0.025 * (len(values) - 1))], values[round(0.975 * (len(values) - 1))]


def interval(grouped: Sequence[dict[str, int]], metric: str, rounds: int = 1000) -> tuple[float, float] | None:
    """95% range from resampling whole groups of related documents."""
    generator = random.Random(20261223)
    measure = METRICS[metric]
    samples = (measure(total(generator.choices(grouped, k=len(grouped)))) for _ in range(rounds))
    return _range([s for s in samples if s is not None])


def difference(
    first: Sequence[dict[str, int]], second: Sequence[dict[str, int]], metric: str, rounds: int = 1000
) -> tuple[float, float, float] | None:
    """``second`` minus ``first`` on the same documents, with its 95% range."""
    if len(first) != len(second):
        raise ValueError("both tools must be scored on the same documents")
    measure = METRICS[metric]
    a, b = measure(total(first)), measure(total(second))
    if a is None or b is None:
        return None
    generator = random.Random(20261223)
    gaps = []
    for _ in range(rounds):
        picks = generator.choices(range(len(first)), k=len(first))
        x, y = measure(total(first[i] for i in picks)), measure(total(second[i] for i in picks))
        if x is not None and y is not None:
            gaps.append(y - x)
    spread = _range(gaps)
    return (b - a, *spread) if spread else None
