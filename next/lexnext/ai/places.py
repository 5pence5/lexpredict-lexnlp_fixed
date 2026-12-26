"""The names of the clauses in which pieces of a document stand.

A model that is asked which clause deals with something finds the right place but often gives
the number that the piece has in the request, or the number of the clause above. So the model
only points, and the names are read from the outline of the document.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Final

from lexnext.core.model import Span

if TYPE_CHECKING:
    from lexnext.structure.numbering import Clause, Outline

_LONGEST_HEADING: Final = 80
_MOST_PARTS: Final = 2
"""More parts of one clause than this are named together, as that clause."""


class Places:
    """Names clauses. The outline is worked out when it is first needed."""

    def __init__(self, text: str) -> None:
        self._text: Final = text

    @cached_property
    def _outline(self) -> Outline:
        # Loaded late, because only questions about places need the outline.
        from lexnext.structure.mentions import find_mentions  # noqa: PLC0415
        from lexnext.structure.numbering import outline_text  # noqa: PLC0415

        return outline_text(self._text, find_mentions(self._text))

    def name(self, spans: Sequence[Span]) -> str | None:
        """Return such as "Clause 14 (Insurance) and Schedule 3 (Policies)", if there is one."""
        found = {c.id: c for c in map(self._clause, spans) if c is not None}
        if not found:
            return None
        parts: dict[str | None, int] = {}
        for clause in found.values():
            parts[clause.parent] = parts.get(clause.parent, 0) + 1
        for parent, count in parts.items():
            whole = self._outline.by_id.get(parent or "")
            if count > _MOST_PARTS and whole is not None and whole.kind != "attachment":
                found[whole.id] = whole
        named = [
            self._named(clause)
            for clause in sorted(found.values(), key=lambda c: c.start)
            # A part says nothing new next to its whole.
            if not any(above.id in found for above in self._outline.chain(clause)[1:])
        ]
        named = list(dict.fromkeys(named))
        return " and ".join([", ".join(named[:-1]), named[-1]] if named[1:] else named)

    def around(self, spans: Sequence[Span], most: int) -> tuple[Span, ...]:
        """Return the clauses that hold these spans, each as large as fits into ``most``."""
        found = set()
        for span in spans:
            fits = [
                Span(clause.start, clause.end)
                for clause in self._outline.chain(self._clause(span))
                if clause.kind == "clause" and clause.end - clause.start <= most
            ]
            found |= set(fits[-1:])
        return tuple(sorted(found))

    def continues(self, span: Span, following: Span) -> bool:
        """Whether the next piece in the request follows directly in the same clause."""
        clause = self._clause(span)
        return (
            clause is not None
            and span.end <= following.start < following.end <= clause.end
            and not self._text[span.end : following.start].strip()
        )

    def _clause(self, span: Span) -> Clause | None:
        start = span.start
        while start < span.end and self._text[start].isspace():
            start += 1
        # A sentence can begin with the title that stands above the number of its clause.
        clauses = self._outline.clauses
        first = bisect_right(clauses, start, key=lambda c: c.start)
        end = min(span.end, start + _LONGEST_HEADING)
        for index in range(first, len(clauses)):
            clause = clauses[index]
            if clause.start >= end:
                break
            before = self._text[start : clause.start]
            if before.isupper() and "." not in before:
                return clause
        return self._outline.at(start)

    def _named(self, clause: Clause) -> str:
        chain = self._outline.chain(clause)
        word = clause.label.split()[0].capitalize()
        word = word if word in ("Section", "Article", "Paragraph") else "Clause"
        name = f"{word} {clause.full}" if clause.kind == "clause" else clause.full
        outer = self._outline.container(clause)
        if outer is not None and outer is not clause:
            name += f" of {outer.full}"
        for one in chain:
            if one.heading is None:
                continue
            after = self._text[one.heading[1] : one.end].lstrip(" .")
            if not after.strip() or after[0] == ":":
                continue  # a whole sentence, or the start of one, and no title
            heading = " ".join(self._text[one.heading[0] : one.heading[1]].split()).strip(" .:")
            if 0 < len(heading) <= _LONGEST_HEADING:
                return f"{name} ({heading})"
        return name
