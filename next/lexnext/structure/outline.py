# ruff: noqa: RUF001
"""The clauses of a document, in the same shape whether it was text, Word or PDF."""

from __future__ import annotations

import re
from bisect import bisect_right
from typing import Final

from lexnext.core.document import Block, Document, Label
from lexnext.structure.contents import contents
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
    "stamp",  # sideways text and watermarks
)
"""The kinds of block that readers and :func:`outline` use."""

OUTSIDE_TEXT: Final = ("header", "footer", "footnote", "endnote", "contents", "table", "stamp")
"""Clauses are not looked for inside these."""

_GOES_ON: Final = re.compile(r"\s*(?:[,;]|[^\W\d_A-Z])")
_LIST_IN_LINE: Final = re.compile(r"[ \t\xa0]*\([a-zA-Z0-9]{1,4}\)\s*(\w)")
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
    listed = () if document.blocks_of("contents") else contents(document.text)
    clauses = _clauses(document, listed)
    if not clauses and not listed:
        return document
    first_child: dict[str, int] = {}
    for clause in clauses:
        if clause.parent:
            first_child.setdefault(clause.parent, clause.start)
    found = [
        Block(f"{_PREFIX}contents{index}", "contents", start, end)
        for index, (start, end) in enumerate(listed, 1)
    ]
    read = any(is_one_of(b.kind, ("paragraph",)) for b in document.blocks)
    headings = [(b.start, b.end) for b in document.blocks if b.kind == "heading"]
    for clause in clauses:
        found.append(_clause(clause))
        title = _title(document.text, clause)
        if title and not any(a < title[1] and title[0] < b for a, b in headings):
            start, end = title
            found.append(
                Block(f"{_PREFIX}{clause.id}.heading", "heading", start, end, _PREFIX + clause.id)
            )
        if not read:
            start = title[1] if title else clause.label_end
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


def _clauses(document: Document, listed: tuple[tuple[int, int], ...]) -> list[Clause]:
    text = document.text
    hidden = [(b.start, b.end) for b in document.blocks if is_one_of(b.kind, OUTSIDE_TEXT)]
    pieces: list[str] = []
    position = 0
    for start, end in sorted([*hidden, *listed]):
        # Blanked, not cut, so that positions stay the same.
        first = max(start, position)
        pieces.append(text[position:first])
        pieces.append("".join(c if c.isspace() else " " for c in text[first:end]))
        position = max(position, end)
    text = "".join([*pieces, text[position:]])
    return _without_stray_items(text, outline_text(text, find_mentions(text)).clauses)


def _without_stray_items(text: str, clauses: list[Clause]) -> list[Clause]:
    """Leave out "(i)" in the middle of a sentence that is in no clause, and all inside it."""
    dropped: set[str] = set()
    kept: list[Clause] = []
    for clause in clauses:
        stray = clause.parent is None and clause.full.startswith("(") and clause.start > 0
        if clause.parent in dropped or (
            stray and text[text.rfind("\n", 0, clause.start) + 1 : clause.start].strip()
        ):
            dropped.add(clause.id)
        else:
            kept.append(clause)
    return kept


def _clause(clause: Clause) -> Block:
    return Block(
        _PREFIX + clause.id,
        _FORMS.get(clause.kind, "clause"),
        clause.start,
        clause.end,
        _PREFIX + clause.parent if clause.parent else None,
        Label(clause.label, clause.full, clause.number, confidence=None),
    )


def _title(text: str, clause: Clause) -> tuple[int, int] | None:
    """Return the title, unless a sentence just runs on, as in "As used in this Agreement"."""
    if clause.heading is None:
        return None
    following = _GOES_ON.match(text, clause.heading[1])
    if following and (following[0][-1] in ",;" or following[0][-1].islower()):
        return None
    item = _LIST_IN_LINE.match(text, clause.heading[1])
    if item and item[1].islower():
        return None
    return clause.heading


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
