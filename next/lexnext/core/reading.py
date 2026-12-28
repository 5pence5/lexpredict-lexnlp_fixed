"""Boundaries between fragments of one document that must be read independently."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import replace

from lexnext.core.document import Annotation, Block, Document, Origin


def continuous(document: Document) -> Iterator[tuple[int, Document]]:
    """Yield each continuous part of the text with its offset in the original document."""
    gaps = sorted((a.start, a.end) for a in document.annotations if a.kind == "reading.gap")
    if not gaps:
        yield 0, document
        return
    starts = [0]
    ends: list[int] = []
    for left, right in gaps:
        if left > starts[-1]:
            ends.append(left)
            starts.append(right)
        else:
            starts[-1] = max(starts[-1], right)
    ends.append(len(document.text))

    def group[T: (Annotation, Block, Origin)](items: tuple[T, ...]) -> list[list[T]]:
        # Place each item once even when the caller requested many short runs.
        groups: list[list[T]] = [[] for _ in starts]
        for item in items:
            i = bisect_right(starts, item.start) - 1
            if i < 0 or item.end > ends[i]:
                continue
            by = starts[i]
            groups[i].append(replace(item, start=item.start - by, end=item.end - by))
        return groups

    blocks = group(document.blocks)
    marks = group(tuple(a for a in document.annotations if a.kind != "reading.gap"))
    origins = group(document.origins)
    for i, start in enumerate(starts):
        end = ends[i]
        if end == start and i:
            continue
        ids = {b.id for b in blocks[i]}
        yield (
            start,
            Document(
                document.text[start:end],
                document.source_id,
                blocks=tuple(
                    replace(b, parent=None) if b.parent is not None and b.parent not in ids else b
                    for b in blocks[i]
                ),
                annotations=tuple(marks[i]),
                origins=tuple(origins[i]),
                issues=document.issues,
                metadata=document.metadata,
            ),
        )
