"""Reading discontinuous text without drawing conclusions across a missing page.

Each run of pages has its own text, structure and plug-in context. Positions used
for ids and returned to the caller must still refer to the original document.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

from lexnext.core.document import Annotation, Block, Document, Origin
from lexnext.core.model import Extraction, Issue, Part, Relation, Span
from lexnext.core.result import ExtractionResult
from lexnext.core.values import ValueCodec


def _sections(document: Document) -> Iterator[tuple[int, Document]]:
    gaps = sorted((a.start, a.end) for a in document.annotations if a.kind == "reading.gap")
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


@dataclass(frozen=True, slots=True)
class Shift:
    """Move positions from a continuous section to the whole document."""

    by: int
    codec: ValueCodec

    def value(self, value: object | None) -> object | None:
        """Move any positions held inside a plug-in value."""
        if value is None:
            return None
        shift = self.codec.by_class[type(value)].shift
        return value if shift is None else shift(value, self.by)

    def part(self, p: Part) -> Part:
        """Move a part and its value together."""
        return Part(p.role, p.start + self.by, p.end + self.by, self.value(p.value))

    def evidence(self, spans: tuple[Span, ...]) -> tuple[Span, ...]:
        """Move a fact's or relation's supporting spans."""
        return tuple(Span(s.start + self.by, s.end + self.by) for s in spans)

    def extraction(self, item: Extraction[object]) -> Extraction[object]:
        """Restore the original positions of an extraction and all its parts."""
        return replace(
            item,
            start=item.start + self.by,
            end=item.end + self.by,
            parts=tuple(self.part(p) for p in item.parts),
            value=self.value(item.value),
            alternatives=tuple(self.value(v) for v in item.alternatives),
            evidence=self.evidence(item.evidence),
        )


def read_sections(
    document: Document,
    codec: ValueCodec,
    read: Callable[[Document, Shift | None], ExtractionResult],
) -> ExtractionResult:
    """Read the sections in order. Links use the ids made with whole-document positions."""
    found: list[Extraction[object]] = []
    links: list[Relation] = []
    issues = [Issue("reading_gap", "read the text on each side of a gap separately")]
    for start, section in _sections(document):
        shift = Shift(start, codec) if start else None
        result = read(section, shift)
        issues.extend(result.issues)
        if shift is None:
            found.extend(result)
            links.extend(result.relations)
        else:
            found.extend(shift.extraction(e) for e in result)
            links.extend(replace(r, evidence=shift.evidence(r.evidence)) for r in result.relations)
    return replace(
        result,
        document=document,
        extractions=tuple(found),
        relations=tuple(links),
        issues=tuple(dict.fromkeys(issues)),
    )
