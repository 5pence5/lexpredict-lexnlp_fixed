"""US legal references: cases, statutes, regulations, court rules and courts."""

from __future__ import annotations

from lexnext import ReferenceValue

from ._finder import find
from ._ref import Ref

__all__ = ["find_references", "to_value"]


def find_references(text: str) -> list[tuple[int, int, str, ReferenceValue]]:
    """Start, end, kind and meaning of every US legal reference, in order."""
    return [(r.start, r.end, f"citation.{r.kind}", to_value(r)) for r in find(text)]


def to_value(ref: Ref) -> ReferenceValue:
    """Return the public form of a reference."""
    return ReferenceValue(
        jurisdiction=ref.jurisdiction,
        form=ref.form,  # type: ignore[arg-type]
        status=ref.status,  # type: ignore[arg-type]
        id=ref.id,
        work_id=ref.work_id,
        pinpoint=ref.pinpoint,
        candidates=ref.candidates,
        title=ref.title,
        court=ref.court,
        date=ref.date,
        url=ref.url,
        fields=tuple(ref.fields.items()),
    )
