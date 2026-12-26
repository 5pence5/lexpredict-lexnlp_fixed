"""Reading discontinuous text without drawing conclusions across a missing page.

Each run of pages has its own text, structure and plug-in context. Positions used
for ids and returned to the caller must still refer to the original document.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from lexnext.core.document import Document
from lexnext.core.model import Extraction, Issue, Part, Relation, Span
from lexnext.core.reading import continuous
from lexnext.core.result import ExtractionResult
from lexnext.core.values import ValueCodec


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
    for start, section in continuous(document):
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
