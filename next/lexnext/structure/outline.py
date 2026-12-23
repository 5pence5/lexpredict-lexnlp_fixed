"""The clauses of a document, in the same shape whether it was text, Word or PDF."""

from __future__ import annotations

from bisect import bisect_right
from typing import Final

from lexnext.core.document import Block, Document, Label
from lexnext.structure.mentions import find_mentions
from lexnext.structure.numbering import Clause, outline_text

KINDS: Final = (
    "clause",  # anything numbered, sub-clauses inside it; also clause.article and clause.part
    "attachment",  # a schedule, exhibit, annex or appendix
    "heading",
    "paragraph",
    "table",
    "table.row",
    "table.cell",
    "header",
    "footer",
    "footnote",
    "endnote",
    "textbox",
    "contents",  # a table of contents
    "signature",
)
"""The kinds of block that readers and :func:`outline` use."""

OUTSIDE_TEXT: Final = ("header", "footer", "footnote", "endnote", "contents", "table")
"""Clauses are not looked for inside these."""

_FORMS: Final = {"article": "clause.article", "part": "clause.part", "attachment": "attachment"}
_PREFIX: Final = "outline:"


def is_one_of(kind: str, wanted: tuple[str, ...]) -> bool:
    """Return whether a block kind is one of these, or a sub-kind of one."""
    return any(kind == name or kind.startswith(name + ".") for name in wanted)


def outline(document: Document) -> Document:
    """Return the document with its clauses as blocks.

    If a reader has already found numbered clauses, that is the document itself.
    Otherwise the numbers in the text are followed, and the reader's own blocks,
    such as paragraphs and tables, are kept. A clause holds its title as a
    ``heading``, its own words as a ``paragraph``, and its sub-clauses.
    The text and its positions never change.

    The work is done once per document, however many extractors ask. Blocks added
    here have ids that start with ``outline:``. They are not part of the caller's
    document, so an extraction cannot link to them by ``block_id``.
    """
    return document.derived("lexnext.outline", _outline)


def _outline(document: Document) -> Document:
    if any(b.label is not None and is_one_of(b.kind, ("clause",)) for b in document.blocks):
        return document
    clauses = _clauses(document)
    if not clauses:
        return document
    first_child: dict[str, int] = {}
    for clause in clauses:
        if clause.parent:
            first_child.setdefault(clause.parent, clause.start)
    found: list[Block] = []
    read = any(is_one_of(b.kind, ("paragraph",)) for b in document.blocks)
    headings = [(b.start, b.end) for b in document.blocks if b.kind == "heading"]
    for clause in clauses:
        found.append(_clause(clause))
        if clause.heading and not any(
            a < clause.heading[1] and clause.heading[0] < b for a, b in headings
        ):
            start, end = clause.heading
            found.append(
                Block(f"{_PREFIX}{clause.id}.heading", "heading", start, end, _PREFIX + clause.id)
            )
        if not read:
            start = clause.heading[1] if clause.heading else clause.label_end
            own = _own_text(document.text, start, first_child.get(clause.id, clause.end))
            if own:
                found.append(
                    Block(f"{_PREFIX}{clause.id}.text", "paragraph", *own, _PREFIX + clause.id)
                )
    return Document(
        document.text,
        document.source_id,
        blocks=(*found, *_placed(document, clauses)),
        annotations=document.annotations,
        origins=document.origins,
        issues=document.issues,
        metadata=document.metadata,
    )


def _clauses(document: Document) -> list[Clause]:
    text = document.text
    for block in document.blocks:
        if is_one_of(block.kind, OUTSIDE_TEXT):
            # Blanked, not cut, so that positions stay the same.
            hidden = "".join(c if c.isspace() else " " for c in text[block.start : block.end])
            text = text[: block.start] + hidden + text[block.end :]
    return outline_text(text, find_mentions(text)).clauses


def _clause(clause: Clause) -> Block:
    return Block(
        _PREFIX + clause.id,
        _FORMS.get(clause.kind, "clause"),
        clause.start,
        clause.end,
        _PREFIX + clause.parent if clause.parent else None,
        Label(clause.label, clause.full, clause.number, confidence=None),
    )


def _own_text(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Return the words of a clause without its number, title and sub-clauses."""
    while start < end and (text[start].isspace() or text[start] in ".:)-–—"):
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _placed(document: Document, clauses: list[Clause]) -> list[Block]:
    """Put the reader's top blocks inside the clauses that contain them."""
    by_id = {clause.id: clause for clause in clauses}
    starts = [clause.start for clause in clauses]
    placed: list[Block] = []
    for block in document.blocks:
        parent = block.parent
        if parent is None:
            index = bisect_right(starts, block.start) - 1
            here = clauses[index] if index >= 0 else None
            while here is not None and not (here.start <= block.start and block.end <= here.end):
                here = by_id.get(here.parent or "")
            parent = _PREFIX + here.id if here else None
        placed.append(
            Block(
                block.id, block.kind, block.start, block.end, parent, block.label, block.attributes
            )
        )
    return placed
