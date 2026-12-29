"""Decides which of several overlapping extractions of one kind to keep."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence

from lexnext.core.model import Extraction


def longest(
    extractions: Sequence[Extraction[object]], priorities: Mapping[str, int]
) -> list[Extraction[object]]:
    """Keep the longest of each overlapping group.

    Ties go to higher confidence, but only when every extraction has one, then
    to higher priority, then to extractor id, start and id. The order in which
    plug-ins were registered or ran never matters.
    """
    if len(extractions) < 2:
        return list(extractions)
    use_confidence = all(e.confidence is not None for e in extractions)
    ranked = sorted(
        extractions,
        key=lambda e: (
            e.start - e.end,
            -(e.confidence or 0.0) if use_confidence else 0.0,
            -priorities[e.provenance.extractor_id],
            e.provenance.extractor_id,
            e.start,
            e.id,
        ),
    )
    # Winners never overlap, so their starts and ends rise together.
    starts: list[int] = []
    ends: list[int] = []
    winners: list[Extraction[object]] = []
    for item in ranked:
        index = bisect_left(starts, item.end)
        if index and ends[index - 1] > item.start:
            continue
        starts.insert(index, item.start)
        ends.insert(index, item.end)
        winners.append(item)
    return winners


def settle(
    extractions: Sequence[Extraction[object]],
    spare: Sequence[Extraction[object]],
    priorities: Mapping[str, int],
) -> list[Extraction[object]]:
    """Keep the longest of each group, and fill the gaps with results of fallback extractors.

    A spare result also competes with references that could not be resolved, such as a
    bare "section 5".
    """
    winners = longest(extractions, priorities)
    if not spare:
        return winners
    firm = sorted(
        (w.start, w.end) for w in winners if getattr(w.value, "status", None) != "unresolved"
    )
    starts = [start for start, _ in firm]
    fitting = []
    for item in spare:
        index = bisect_left(starts, item.end)
        if not (index and firm[index - 1][1] > item.start):
            fitting.append(item)
    return longest([*winners, *fitting], priorities)
