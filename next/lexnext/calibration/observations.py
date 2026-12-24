"""The input of calibration: what an extractor said, and whether it was right."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

from lexnext import Extraction, ExtractionResult, Span

MAX_SUPPORT = 3


class Source(NamedTuple):
    """Who made a claim about what. Each source is calibrated on its own."""

    extractor_id: str
    extractor_version: str
    kind: str
    locale: str


class Opinion(NamedTuple):
    """What a second model said about a claim after reading it beside the text."""

    model: str
    """Its name and version. Scores of different models never mix."""
    score: float | None
    """From 0, surely wrong, to 1, surely right. It need not be a probability. ``None``
    if the model was asked but could not say, for example because the text was too long."""


@dataclass(frozen=True, slots=True)
class Observation:
    """One extraction, reduced to what calibration needs."""

    unit: str
    """What was sampled independently: the document, or the company if it sent several."""
    source: Source
    rule_id: str | None = None
    raw_score: float | None = None
    support: int = 0
    """How many other rules or extractors found the same kind in the same place."""
    contract_type: str | None = None
    correct: bool | None = None
    place: tuple[str, int, int] | None = None
    """Document, start and end. Lets overlapping claims count as one."""
    key: str = ""
    """Settles ties between claims that are alike in everything else."""
    opinion: Opinion | None = None

    def __post_init__(self) -> None:
        """Refuse a score that is not between 0 and 1."""
        score = None if self.opinion is None else self.opinion.score
        if score is not None and not 0 <= score <= 1:
            raise ValueError("a second opinion must be between 0 and 1")


def observe(
    result: ExtractionResult,
    *,
    unit: str,
    contract_type: str | None = None,
    correct: Collection[str] | None = None,
    opinions: Mapping[str, Opinion] | None = None,
) -> list[Observation]:
    """Turn a result into observations, in the order of its extractions.

    Extract with ``overlaps="all"``; otherwise agreement between extractors is
    lost before it can be counted. ``correct`` holds the ids of the right
    extractions. Leave it out for documents nobody has checked. ``opinions`` holds
    what a second model said, by the id of the extraction.
    """
    support = _support(result.extractions)
    document = result.document.source_id or result.document.sha256
    return [
        Observation(
            unit=unit,
            source=Source(
                e.provenance.extractor_id,
                e.provenance.extractor_version,
                e.kind,
                e.provenance.locale.lower(),
            ),
            rule_id=e.provenance.rule_id,
            raw_score=e.raw_score,
            support=support[e.id],
            contract_type=contract_type,
            correct=None if correct is None else e.id in correct,
            place=(document, e.start, e.end),
            key=e.id,
            opinion=None if opinions is None else opinions.get(e.id),
        )
        for e in result.extractions
    ]


def _support(extractions: Iterable[Extraction[object]]) -> dict[str, int]:
    by_kind: defaultdict[str, list[Extraction[object]]] = defaultdict(list)
    for extraction in extractions:
        by_kind[extraction.kind].append(extraction)
    support: dict[str, int] = {}
    for items in by_kind.values():
        finders: dict[str, set[tuple[str, str | None]]] = {e.id: set() for e in items}
        for one, other in overlapping([e.span for e in items]):
            finders[items[one].id].add(_finder(items[other]))
            finders[items[other].id].add(_finder(items[one]))
        for item in items:
            support[item.id] = min(MAX_SUPPORT, len(finders[item.id] - {_finder(item)}))
    return support


def _finder(extraction: Extraction[object]) -> tuple[str, str | None]:
    return extraction.provenance.extractor_id, extraction.provenance.rule_id


def overlapping(spans: Sequence[Span]) -> Iterable[tuple[int, int]]:
    """Yield the index pairs of spans that share a position."""
    order = sorted(range(len(spans)), key=lambda i: (spans[i].start, spans[i].end, i))
    active: list[int] = []
    for index in order:
        active = [i for i in active if spans[i].end > spans[index].start]
        yield from ((i, index) for i in active)
        active.append(index)


def split_units[T: Observation](
    observations: Iterable[T], share: float = 0.5, *, seed: str = "0"
) -> tuple[list[T], list[T]]:
    """Split by unit, so that no document or company is on both sides.

    The side depends only on the unit's name and the seed, never on the labels.
    """
    if not 0 < share < 1:
        raise ValueError("share must be between 0 and 1")
    items = list(observations)

    def draw(unit: str) -> str:
        return hashlib.sha256(f"{seed}\0{unit}".encode()).hexdigest()

    units = sorted({o.unit for o in items}, key=draw)
    first = set(units[: round(share * len(units))])
    return [o for o in items if o.unit in first], [o for o in items if o.unit not in first]


def without_type(observations: Iterable[Observation]) -> list[Observation]:
    """Forget the contract types, as if none had been recorded."""
    return [replace(o, contract_type=None) for o in observations]
