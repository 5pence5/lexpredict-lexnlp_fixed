"""Builds the text, the blocks and the annotations of a document from its laid-out stories."""

# ruff: noqa: RUF001

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Final

from lexnext import Annotation, Block, Label, Origin
from lexnext.core.document import LabelOrigin
from lexnext.readers.word.labels import (
    ATTACHMENT_WORDS,
    AttachmentTitle,
    Numeral,
    Reading,
    Shape,
    division_rank,
    dress_of,
    read_attachment,
    read_typed,
)
from lexnext.readers.word.numbering import ListItem
from lexnext.readers.word.outline import Entry, Open, Outline
from lexnext.readers.word.properties import Look
from lexnext.readers.word.story import (
    BlockItem,
    Change,
    Field,
    Mark,
    Place,
    Row,
    Table,
    Text,
)
from lexnext.readers.word.view import Grid, Line, Shown

_NUMERALS: Final[dict[str, Numeral]] = {
    "upperRoman": "ROMAN", "lowerRoman": "roman", "upperLetter": "LETTER",
    "lowerLetter": "letter", "ordinalText": "word", "cardinalText": "word",
}  # fmt: skip
_CONTENTS_STYLE: Final = re.compile(
    r"(?:toc (?:\d|heading)|table of (?:figures|authorities)|index \d)$", re.IGNORECASE
)
_CLOSING: Final = re.compile(
    r"\s*(?:in witness|as witness|signed\b|executed (?:as|by|on)|this (?:agreement|deed|contract)"
    r" (?:has been|is) (?:entered|executed|signed)|en foi de quoi|zu urkund|en fe de lo cual)",
    re.IGNORECASE,
)
_SENTENCE_END: Final = re.compile(r"[.;:,]\s*$")
_ATTACHMENT_LABEL: Final = re.compile(rf"\s*(?:{ATTACHMENT_WORDS})\b", re.IGNORECASE)
_BREAK_AFTER_TITLE: Final = re.compile(r"\s*(?:$|\n|\t|[:–—(\[-]|\s{2,})")
_NOWHERE: Final = Place("", -1, -1, 0)
_DOTTED: Final = re.compile(r"[0-9]{1,4}(?:\.[0-9]{1,4})+")
_EMPHASIS: Final = ("bold", "italic", "underline")
_CROSS_REFERENCES: Final = frozenset({"REF", "PAGEREF", "NOTEREF", "HYPERLINK"})


@dataclass(slots=True)
class Node:
    """A block while its end is still moving."""

    kind: str
    start: int
    end: int
    parent: int | None
    label: Label | None = None
    attributes: dict[str, str | int | float | bool | None] = field(default_factory=dict)


@dataclass(slots=True)
class Plan:
    """What the assembler worked out about a paragraph before writing it."""

    line: Line
    pieces: list[Text | Mark]
    text: str
    entry: Entry | None = None
    typed_end: int = 0
    attachment: AttachmentTitle | None = None
    number: ListItem | None = None
    bullet: str = ""
    contents: bool = False
    heading: bool = False
    outline: int | None = None


@dataclass(slots=True)
class Reference:
    """A cross-reference whose target may still lie ahead."""

    field: Field
    start: int
    end: int


@dataclass(slots=True)
class NoteCall:
    """A place in the text that points to a footnote or endnote."""

    kind: str
    id: str
    at: int
    custom: bool


@dataclass(slots=True)
class CommentRange:
    """The text a comment is about."""

    id: str
    start: int
    end: int | None = None


class Assembler:
    """Writes stories one after another into one text."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.annotations: list[Annotation] = []
        self.origins: list[Origin] = []
        self.references: list[Reference] = []
        self.calls: list[NoteCall] = []
        self.comments: dict[str, CommentRange] = {}
        self.bookmarks: dict[str, tuple[int, str | None]] = {}
        self.links: list[tuple[int, int, object]] = []
        """Links to other files and web pages: start, end, and where the file keeps the address."""
        self.pictures = 0
        self.before: dict[tuple[str, int], str] = {}
        """The number each paragraph had before the tracked changes."""
        self._parts: list[str] = []
        self._fields: dict[int, int] = {}
        self._targets: dict[int, object] = {}
        self._controls: dict[int, tuple[int, str | None, bool]] = {}
        self._boxes: list[object] = []
        self.position = 0

    @property
    def text(self) -> str:
        """The text so far."""
        return "".join(self._parts)

    # Writing

    def _write(self, text: str) -> None:
        self._parts.append(text)
        self.position += len(text)

    def _end_line(self) -> None:
        self._write("\n")

    def open(self, kind: str, parent: int | None) -> int:
        """Begin a block at the current position."""
        self.nodes.append(Node(kind, self.position, self.position, parent))
        return len(self.nodes) - 1

    def close(self, node: int | None) -> None:
        """Stretch a block and everything around it to the current position."""
        while node is not None:
            block = self.nodes[node]
            block.end = self.position
            node = block.parent

    # Stories

    def story(
        self,
        shown: list[Shown],
        container: int | None = None,
        *,
        in_cell: bool = False,
        context: Open | None = None,
    ) -> None:
        """Write paragraphs and tables, with their own tree of clauses.

        ``context`` is the clause around a cell, whose number belongs before those in the cell.
        """
        outline = Outline(context=context)
        plans = [i if isinstance(i, Grid) else self._plan(i, in_cell) for i in shown]
        if in_cell and len(plans) == 1 and isinstance(only := plans[0], Plan):
            _drop_lone_number(only)
        for position, plan in enumerate(plans):
            if isinstance(plan, Grid):
                before = plans[position - 1] if position else None
                led = isinstance(before, Plan) and before.text.endswith(":")
                outline.cut(outline.keep_for_table(plan.indent, introduced=led))
                parent = outline.parent()
                self._table(plan, container if parent is None else parent)
            else:
                self._paragraph(plan, plans, position, outline, container)

    # Understanding a paragraph

    def _plan(self, line: Line, in_cell: bool) -> Plan:
        pieces = _trim(_visible(line))
        text = "".join(p.text for p in pieces if isinstance(p, Text))
        plan = Plan(line, pieces, text)
        properties = line.properties
        outline = properties.outline
        plan.outline = outline if outline is not None and 0 <= outline <= 8 else None
        # Contents pages without a field are known by their style. A list number means that the
        # style was borrowed for real headings.
        plan.contents = line.source.in_contents or (
            line.number is None and bool(_CONTENTS_STYLE.match(line.style_name))
        )
        if plan.contents:
            return plan
        number = line.number
        unseen = line.mark_hidden and not line.has_visible_text()  # Its number counts all the same.
        if number is not None and not number.hidden and not unseen and number.text.strip():
            if number.bullet or not any(c.isalnum() for c in number.text):
                plan.bullet = number.text.strip()
            else:
                plan.number = number
        strong = plan.outline is not None or _is_strong(plan) or bool(properties.centred)
        if plan.number is not None:
            if _ATTACHMENT_LABEL.match(plan.number.text) and len(plan.text) < 300:
                found = read_attachment(plan.number.text.strip())
                word = found.word if found else "schedule"
                plan.attachment = AttachmentTitle(0, word, (plan.number.value,))
            else:
                plan.entry = _entry_from_list(plan)
        elif text and not plan.bullet:
            found = read_attachment(text)
            if (
                found is not None
                and (found.value or strong)
                and len(text) < 200
                and _BREAK_AFTER_TITLE.match(text, found.end)
                and (strong or properties.new_page or len(text) < found.end + 3)
            ):
                plan.attachment = found
            else:
                typed = read_typed(text)
                if typed is not None:
                    plan.typed_end = typed.end
                    plan.entry = Entry(
                        text[: typed.end],
                        typed.readings,
                        complete=typed.readings[0].shape.depth > 1
                        or typed.readings[0].shape.rank > 0,
                        number_left=line.left + line.first,
                        text_left=line.left,
                        outline=plan.outline,
                    )
        plan.heading = (
            plan.entry is None
            and plan.attachment is None
            and not plan.bullet
            and (plan.outline is not None or not in_cell)
            and _is_title(plan, text)
        )
        return plan

    # Writing a paragraph

    def _paragraph(
        self,
        plan: Plan,
        plans: list[Plan | Grid],
        position: int,
        outline: Outline,
        container: int | None,
    ) -> None:
        previous = plans[position - 1] if position else None
        continues = isinstance(previous, Plan) and previous.line.joined and bool(previous.text)
        if not plan.text and plan.number is None:
            self._silent(plan, container)
            return
        node: int | None = None
        content = plan.pieces
        if continues:
            parent = self._last_parent(outline, container)
        elif plan.contents:
            outline.cut(0)
            parent = container
        elif plan.attachment is not None:
            node = self._open_attachment(plan, plan.attachment, outline, container)
            parent = node
        elif plan.entry is not None:
            node, content = self._open_clause(plan, plan.entry, outline, container)
            parent = node
        else:
            outline.cut(self._keep(plan, plans, position, outline))
            above = outline.parent()
            parent = container if above is None else above
        if node is not None:
            self._history(plan, node)
        self._bookmarks(plan, node)
        if plan.contents:
            self._body(content, "contents", parent, plan)
        else:
            titled = self._titled(content, plan, parent, following=_next(plans, position))
            if plan.entry is not None:
                outline.stack[-1].bare = titled
            elif not continues and plan.attachment is None and not plan.heading:
                outline.add_text(plan.line.left)
        self.close(node)
        if not plan.line.joined or not plan.text:
            self._end_line()
        else:
            self._write(" ")
        self._flush_boxes(self._last_parent(outline, container))

    def _open_attachment(
        self, plan: Plan, title: AttachmentTitle, outline: Outline, container: int | None
    ) -> int:
        """Begin a schedule, exhibit, annex or appendix."""
        keep = outline.attachment_depth(title.word, title.value)
        outline.cut(keep)
        above = outline.parent()
        node = self.open("attachment", container if above is None else above)
        shown = plan.number.text.strip() if plan.number else plan.text[: title.end]
        origin: LabelOrigin = "automatic" if plan.number else "typed"
        shown = " ".join(shown.split())
        self.nodes[node].label = Label(shown, _tidy(shown), title.value, origin)
        self._write_number(plan, node)
        outline.attach(title.word, title.value, node, keep)
        return node

    def _open_clause(
        self, plan: Plan, entry: Entry, outline: Outline, container: int | None
    ) -> tuple[int, list[Text | Mark]]:
        """Begin a clause, and return it with what follows its number."""
        content = plan.pieces
        placement = outline.place(entry)
        outline.cut(placement.keep)
        above = outline.parent()
        node = self.open("clause", container if above is None else above)
        automatic = plan.number is not None or _is_generated(plan)
        self.nodes[node].label = Label(
            entry.text.strip(),
            placement.full,
            placement.value,
            "automatic" if automatic else "typed",
        )
        if plan.number is not None:
            self.nodes[node].attributes["level"] = plan.number.level + 1
        self._write_number(plan, node)
        if plan.typed_end:
            content = self._write_typed_number(plan)
        outline.push(entry, placement, node)
        return node, content

    def _last_parent(self, outline: Outline, container: int | None) -> int | None:
        parent = outline.parent()
        return container if parent is None else parent

    def _keep(self, plan: Plan, plans: list[Plan | Grid], position: int, outline: Outline) -> int:
        everything = len(outline.stack)
        if plan.bullet:
            return everything
        if _CLOSING.match(plan.text):
            return outline.keep_for_heading(None)
        if plan.heading:
            following = _next(plans, position)
            if following is not None and following.entry is not None:
                # A heading belongs beside the clause it introduces.
                return min(everything, outline.place(following.entry).keep)
            if plan.outline is not None or plan.line.properties.centred:
                return outline.keep_for_heading(plan.outline)
        return outline.keep_for_text(plan.line.left)

    def _history(self, plan: Plan, node: int) -> None:
        source = plan.line.sources[-1]
        before = self.before.get((source.part, source.index))
        now = plan.number.text.strip() if plan.number else None
        if before is not None and now is not None and before != now:
            self.nodes[node].attributes["label_before"] = before

    def _write_number(self, plan: Plan, node: int) -> None:
        """Write a number that Word computes, which has no characters in the file."""
        if plan.number is None:
            return
        start = self.position
        self._write(plan.number.text.strip())
        source = plan.line.source
        self.origins.append(
            Origin(
                start,
                self.position,
                f"docx:{source.part}#p={source.index}",
                (("generated", "number"), ("num_id", plan.number.num_id)),
            )
        )
        self.close(node)
        if plan.text:
            self._write("\t")

    def _write_typed_number(self, plan: Plan) -> list[Text | Mark]:
        """Write a number that is part of the text, and return what follows it."""
        head, rest = _split(plan.pieces, plan.typed_end)
        self._pieces(head)
        separator: list[Text | Mark] = []
        body = list(rest)
        gap = len(plan.text) - plan.typed_end - len(plan.text[plan.typed_end :].lstrip())
        if gap:
            separator, body = _split(rest, gap)
            for piece in separator:
                if isinstance(piece, Mark):
                    self._mark(piece)
            if any(isinstance(p, Text) for p in body):
                self._write("\t")
        return body

    def _titled(
        self,
        content: list[Text | Mark],
        plan: Plan,
        parent: int | None,
        following: Plan | None,
    ) -> bool:
        """Write the words of a paragraph, with its title as a block of its own.

        Returns whether there was nothing but a title.
        """
        text = "".join(p.text for p in content if isinstance(p, Text))
        if plan.bullet:
            node = self.open("paragraph", parent)
            self.nodes[node].attributes["bullet"] = plan.bullet
            start = self.position
            self._write(plan.bullet)
            source = plan.line.source
            where = f"docx:{source.part}#p={source.index}"
            self.origins.append(Origin(start, self.position, where, (("generated", "bullet"),)))
            if text:
                self._write("\t")
            self._style(node, plan)
            self._pieces(content)
            self.close(node)
            return False
        if not text:
            self._pieces(content)
            return True
        title = plan.attachment is not None or plan.heading
        if plan.entry is not None:
            deeper = (
                following is not None
                and following.entry is not None
                and following.entry.number_left >= plan.entry.number_left
                and following.entry.level > plan.entry.level
            )
            title = _is_title(plan, text) or (deeper and _is_short_title(text))
        if title or plan.line.joined:
            self._body(content, "heading", parent, plan)
            return not plan.line.joined
        cut = _run_in_title(content) if plan.entry is not None else 0
        if cut:
            head, rest = _split(content, cut)
            self._body(head, "heading", parent, plan)
            gap = len(text[cut:]) - len(text[cut:].lstrip())
            between, rest = _split(rest, gap)
            self._pieces(between)
            content = rest
        self._body(content, "paragraph", parent, plan)
        return False

    def _body(self, content: list[Text | Mark], kind: str, parent: int | None, plan: Plan) -> None:
        node = self.open(kind, parent)
        self._style(node, plan)
        self._pieces(content)
        self.close(node)

    def _style(self, node: int, plan: Plan) -> None:
        attributes = self.nodes[node].attributes
        if plan.line.style_name:
            attributes["style"] = plan.line.style_name
        if plan.outline is not None:
            attributes["outline_level"] = plan.outline + 1

    def _bookmarks(self, plan: Plan, node: int | None) -> None:
        if node is None:
            node = len(self.nodes)  # The paragraph block that is about to be opened.
        number: str | None = None
        for piece in plan.pieces:
            if not isinstance(piece, Mark):
                continue
            if piece.kind == "bookmark_start" and isinstance(piece.value, tuple):
                self.bookmarks.setdefault(piece.value[1], (node, number))

    def _silent(self, plan: Plan, container: int | None) -> None:
        """Handle a paragraph that prints nothing but may hold a picture or a comment."""
        self._bookmarks(plan, container if container is not None else None)
        self._pieces(plan.pieces)
        self._flush_boxes(container)

    def _flush_boxes(self, parent: int | None) -> None:
        """Write the text boxes of a paragraph after it."""
        boxes, self._boxes = self._boxes, []
        for box in boxes:
            if isinstance(box, list) and _has_text(box):
                node = self.open("textbox", parent)
                self.story(box, node)
                self._drop_line_end(node)
                self.close(node)
                self._end_line()

    def _drop_line_end(self, node: int) -> None:
        """Take back the line end that the last paragraph of a block wrote."""
        if self.position > self.nodes[node].start and self._parts[-1] == "\n":
            self._parts.pop()
            self.position -= 1

    # Tables and notes

    def _table(self, grid: Grid, parent: int | None) -> None:
        table = self.open("table", parent)
        numbers = self._numbered_rows(grid)
        outline = Outline()
        for number, (row, cells) in enumerate(grid.rows):
            if cells is None:
                for change, text in _removed_cells(row):
                    self._removed(text, (change,))
                continue
            plan = numbers.get(number)
            if plan is not None and plan.entry is not None:
                placement = outline.place(plan.entry)
                outline.cut(placement.keep)
                above = outline.parent()
                node = self.open("clause", table if above is None else above)
                self.nodes[node].label = Label(
                    plan.entry.text.strip(),
                    placement.full,
                    placement.value,
                    "typed" if plan.number is None else "automatic",
                )
                outline.push(plan.entry, placement, node)
            elif cells and cells[0].rows and _has_text(cells[0].lines):
                outline.cut(0)
            above = outline.parent()
            line = self.open("table.row", table if above is None else above)
            if row.header:
                self.nodes[line].attributes["header"] = True
            for index, cell in enumerate(cells):
                if index:
                    self._write("\t")
                if not cell.rows:
                    continue  # The cell above reaches down to here.
                node = self.open("table.cell", line)
                attributes = self.nodes[node].attributes
                attributes["row"] = number
                attributes["column"] = cell.source.column
                if cell.source.columns > 1:
                    attributes["columns"] = cell.source.columns
                if cell.rows > 1:
                    attributes["rows"] = cell.rows
                before = self.position
                if plan is not None and not index:
                    self._number_cell(plan, node)
                else:
                    context = outline.stack[-1] if outline.stack else None
                    self.story(cell.lines, node, in_cell=True, context=context)
                self._drop_line_end(node)
                for change in (*row.changes, *cell.source.changes):
                    if self.position > before:
                        self._change(change, before, self.position)
                self.close(node)
            self.close(line)
            self._end_line()

    def _numbered_rows(self, grid: Grid) -> dict[int, Plan]:
        """Find the clause numbers of a contract laid out as a table.

        Such a table has the numbers alone in its first column and the words beside them. An
        ordinary table can begin with numbers too, so most rows must hold real sentences.
        """
        found: dict[int, Plan] = {}
        for number, (_, cells) in enumerate(grid.rows):
            if not cells or len(cells) < 2:
                continue
            lines = [line for line in cells[0].lines if isinstance(line, Line)]
            lines = [line for line in lines if line.has_visible_text() or line.number is not None]
            if len(lines) != 1 or len(cells[0].lines) - len(lines) > 2:
                continue
            plan = self._plan(lines[0], in_cell=True)
            if plan.entry is None or plan.text[plan.typed_end :].strip():
                continue
            if plan.number is None and plan.entry.text.strip().isdecimal():
                continue
            found[number] = plan
        return found if len(found) >= 2 and _is_prose(grid, found) else {}

    def _number_cell(self, plan: Plan, cell: int) -> None:
        """Write a cell that holds nothing but the number of its row."""
        node = self.open("paragraph", cell)
        self._bookmarks(plan, node)
        if plan.number is not None:
            self._write_number(plan, node)
        self._pieces(plan.pieces)
        self.close(node)
        self._end_line()

    def note(self, call: NoteCall, number: str | None, shown: list[Shown]) -> None:
        """Write a footnote or endnote, and link its mark to it."""
        node = self.open(call.kind, None)
        if number is not None:
            self.nodes[node].label = Label(number, number, (), "automatic")
            start = self.position
            self._write(number)
            where = f"docx:note#{call.kind}={call.id}"
            self.origins.append(Origin(start, self.position, where, (("generated", "number"),)))
            self._write("\t")
        self.story(shown, node)
        self._drop_line_end(node)
        self.close(node)
        self._end_line()
        self.annotations.append(
            Annotation(f"{call.kind}.ref", call.at, call.at, number, (("target", block_id(node)),))
        )

    def region(self, kind: str, shown: list[Shown], attributes: dict[str, str | int]) -> None:
        """Write a header or footer."""
        node = self.open(kind, None)
        self.nodes[node].attributes.update(attributes)
        self.story(shown, node)
        self._drop_line_end(node)
        self.close(node)
        self._end_line()

    def blocks(self) -> list[Block]:
        """Return the finished blocks, in reading order."""
        return [
            Block(
                block_id(index),
                node.kind,
                node.start,
                node.end,
                None if node.parent is None else block_id(node.parent),
                node.label,
                tuple(node.attributes.items()),
            )
            for index, node in enumerate(self.nodes)
        ]

    # Fields

    def _open_field(self, found: Field) -> None:
        self._fields[id(found)] = self.position

    def _close_field(self, found: Field) -> None:
        start = self._fields.pop(id(found), None)
        if start is None:
            return
        if found.name == "HYPERLINK" and not found.option("l") and found.argument():
            self.links.append((start, self.position, found.argument()))
        elif found.name in _CROSS_REFERENCES:
            self.references.append(Reference(found, start, self.position))

    def _close_link(self, found: Field) -> None:
        start = self._fields.pop(id(found), None)
        where = self._targets.pop(id(found), None)
        if start is None:
            return
        if isinstance(where, tuple) and where[1]:
            self.links.append((start, self.position, where))
        elif found.argument():
            self.references.append(Reference(found, start, self.position))

    def _close_control(self, key: object) -> None:
        found = self._controls.pop(id(key), None)
        if found is None:
            return
        start, name, placeholder = found
        if placeholder and self.position > start:
            self.annotations.append(
                Annotation("placeholder", start, self.position, None, (("name", name),))
            )
        elif name:
            self.annotations.append(
                Annotation("control", start, self.position, None, (("name", name),))
            )

    # Writing characters

    def _pieces(self, pieces: list[Text | Mark]) -> None:
        """Write text and handle the marks between it."""
        changes: dict[Change, tuple[int, int]] = {}
        emphasis: dict[str, int] = {}
        for piece in pieces:
            if isinstance(piece, Mark):
                self._mark(piece)
                continue
            start = self.position
            self._write(piece.text)
            self._origin(piece, start)
            for name in _EMPHASIS:
                on = bool(getattr(piece.look, name))
                if on and name not in emphasis:
                    emphasis[name] = start
                elif not on and name in emphasis:
                    self._emphasis(name, emphasis.pop(name), start)
            for change in piece.changes:
                begun = changes.get(change)
                if begun is not None and begun[1] == start:
                    changes[change] = (begun[0], self.position)
                else:
                    if begun is not None:
                        self._change(change, *begun)
                    changes[change] = (start, self.position)
        for name, start in emphasis.items():
            self._emphasis(name, start, self.position)
        for change, (start, end) in changes.items():
            self._change(change, start, end)

    def _origin(self, piece: Text, start: int) -> None:
        place = piece.place
        if place.run < 0 and not piece.generated:
            return
        locator = f"docx:{place.part}#p={place.paragraph}"
        if place.run >= 0:
            locator += f";r={place.run}"
        if piece.generated:
            self.origins.append(Origin(start, self.position, locator, (("generated", "field"),)))
            return
        last = self.origins[-1] if self.origins else None
        if last is not None and last.end == start and last.locator == locator:
            begun = dict(last.attributes).get("offset")
            if isinstance(begun, int) and begun + last.end - last.start == place.offset:
                self.origins[-1] = replace(last, end=self.position)
                return
        self.origins.append(Origin(start, self.position, locator, (("offset", place.offset),)))

    def _emphasis(self, name: str, start: int, end: int) -> None:
        self.annotations.append(Annotation(f"emphasis.{name}", start, end))

    def _change(self, change: Change, start: int, end: int, text: str | None = None) -> None:
        self.annotations.append(
            Annotation(
                f"revision.{change.kind}",
                start,
                end,
                text,
                (("author", change.author), ("date", change.date), ("id", change.id)),
            )
        )

    def _mark(self, mark: Mark) -> None:
        value = mark.value
        kind = mark.kind
        if kind == "removed" and isinstance(value, Text):
            self._removed(value.text, value.changes)
        elif kind == "hidden" and isinstance(value, str):
            self.annotations.append(Annotation("hidden", self.position, self.position, value))
        elif kind == "note" and isinstance(value, tuple):
            self.calls.append(NoteCall(value[0], value[1], self.position, value[2]))
        elif kind == "comment_start" and isinstance(value, str):
            self.comments.setdefault(value, CommentRange(value, self.position))
        elif kind == "comment_end" and isinstance(value, str):
            if value in self.comments:
                self.comments[value].end = self.position
        elif kind == "comment_ref" and isinstance(value, str):
            found = self.comments.setdefault(value, CommentRange(value, self.position))
            if found.end is None:
                found.end = self.position
        elif kind == "field_start" and isinstance(value, Field):
            self._open_field(value)
        elif kind == "field_end" and isinstance(value, Field):
            self._close_field(value)
        elif kind == "link_start" and isinstance(value, tuple):
            self._open_field(value[0])
            self._targets[id(value[0])] = value[1]
        elif kind == "link_end" and isinstance(value, Field):
            self._close_link(value)
        elif kind == "control_start" and isinstance(value, tuple):
            self._controls[id(value[0])] = (self.position, value[1], value[2])
        elif kind == "control_end":
            self._close_control(value)
        elif kind == "picture":
            self.pictures += 1
        elif kind == "textbox":
            self._boxes.append(value)

    def _removed(self, text: str, changes: tuple[Change, ...]) -> None:
        if not changes:
            return
        last = self.annotations[-1] if self.annotations else None
        change = changes[-1]
        kind = f"revision.{change.kind}"
        if (
            last is not None
            and last.kind == kind
            and last.start == last.end == self.position
            and last.text is not None
            and dict(last.attributes).get("id") == change.id
        ):
            self.annotations[-1] = replace(last, text=last.text + text)
            return
        self._change(change, self.position, self.position, text)


def block_id(index: int) -> str:
    """Return the id of the block with this number."""
    return f"b{index}"


def _next(plans: list[Plan | Grid], position: int) -> Plan | None:
    """Return the next paragraph that prints, unless a table comes first."""
    for plan in plans[position + 1 : position + 6]:
        if isinstance(plan, Grid):
            return None
        if plan.text:
            return plan
    return None


def _has_text(shown: list[Shown]) -> bool:
    for item in shown:
        if isinstance(item, Grid):
            if any(_has_text(cell.lines) for _, cells in item.rows for cell in cells or ()):
                return True
        elif item.has_visible_text() or item.number is not None:
            return True
    return False


def _tidy(label: str) -> str:
    """Write ``SCHEDULE 1:`` as ``Schedule 1``, so that references find it in any capitals."""
    word, space, number = label.rstrip(" .:–-").partition(" ")
    return word.capitalize() + space + number


def _is_prose(grid: Grid, numbered: dict[int, Plan]) -> bool:
    """Return whether the cell after each number usually holds a sentence or a title."""
    lengths = sorted(
        len(plain_text(cells[1].lines))
        for number, (_, cells) in enumerate(grid.rows)
        if number in numbered and cells
    )
    return lengths[len(lengths) // 2] >= 60 and lengths[0] > 0


def _removed_cells(row: Row) -> list[tuple[Change, str]]:
    """Return the text of a deleted row."""
    if not row.changes:
        return []
    cells = ["\n".join(_raw_text(cell.items)) for cell in row.cells]
    text = "\t".join(cells)
    return [(row.changes[-1], text)] if text.strip() else []


def _raw_text(items: list[BlockItem]) -> list[str]:
    out: list[str] = []
    for item in items:
        if isinstance(item, Table):
            for row in item.rows:
                out.extend(line for cell in row.cells for line in _raw_text(cell.items))
        else:
            out.append("".join(i.text for i in item.items if isinstance(i, Text)))
    return out


def _drop_lone_number(plan: Plan) -> None:
    """Take a typed number with nothing after it as the plain content of its cell."""
    if plan.number is None and plan.entry and not plan.text[plan.typed_end :].strip():
        plan.entry = None
        plan.typed_end = 0


def _visible(line: Line) -> list[Text | Mark]:
    """Settle hidden text, number fields and page breaks."""
    out: list[Text | Mark] = []
    for item in line.items:
        if isinstance(item, Text):
            if not item.look.hidden:
                out.append(item)
            elif out and isinstance(last := out[-1], Mark) and last.kind == "hidden":
                out[-1] = Mark("hidden", str(last.value) + item.text)
            else:
                out.append(Mark("hidden", item.text))
        elif item.kind == "list_number" and isinstance(item.value, tuple):
            text = line.inline_numbers.get(id(item), "")
            if text:
                out.append(Text(text, item.value[1], item.value[2], item.changes, True))
        elif item.kind == "page_break":
            place = replace(_NOWHERE, part=line.source.part)
            out.append(Text("\n", place, Look(), item.changes))
        else:
            out.append(item)
    return out


def _trim(pieces: list[Text | Mark]) -> list[Text | Mark]:
    """Drop white space at both ends of a paragraph."""
    out = list(pieces)
    for index, piece in enumerate(out):
        if isinstance(piece, Text):
            left = piece.text.lstrip()
            cut = len(piece.text) - len(left)
            moved = replace(piece.place, offset=piece.place.offset + cut)
            out[index] = replace(piece, text=left, place=moved)
            if left:
                break
    for index in range(len(out) - 1, -1, -1):
        piece = out[index]
        if isinstance(piece, Text):
            right = piece.text.rstrip()
            out[index] = replace(piece, text=right)
            if right:
                break
    return [piece for piece in out if isinstance(piece, Mark) or piece.text]


def _split(pieces: list[Text | Mark], at: int) -> tuple[list[Text | Mark], list[Text | Mark]]:
    """Cut a paragraph after a number of characters."""
    head: list[Text | Mark] = []
    for index, piece in enumerate(pieces):
        if at <= 0:
            return head, pieces[index:]
        if isinstance(piece, Text) and len(piece.text) > at:
            moved = replace(piece.place, offset=piece.place.offset + at)
            rest = replace(piece, text=piece.text[at:], place=moved)
            return [*head, replace(piece, text=piece.text[:at])], [rest, *pieces[index + 1 :]]
        head.append(piece)
        if isinstance(piece, Text):
            at -= len(piece.text)
    return head, []


def _entry_from_list(plan: Plan) -> Entry:
    """Describe a number that Word computed."""
    number = plan.number
    if number is None:
        raise ValueError("the paragraph has no number")
    label = number.text.strip()
    shown = sorted(number.shown)
    values = tuple(number.path[i] for i in shown) or (number.value,)
    numeral: Numeral = _NUMERALS.get(number.format, "decimal")
    if len(shown) > 1:
        numeral = "decimal"
    printed = _DOTTED.search(label)
    if printed is not None and numeral == "decimal":
        # Some lists type the parent's number into the level instead of asking for it.
        values = tuple(int(part) for part in printed[0].split("."))
    depth = max(1, len(values))
    shape = Shape(numeral, dress_of(label), depth, division_rank(label))
    return Entry(
        label,
        (Reading(shape, values),),
        number.list_id,
        number.level,
        complete=depth > 1 or (number.level not in number.shown and bool(shown)),
        number_left=plan.line.left + plan.line.first,
        text_left=plan.line.left,
        outline=plan.outline,
    )


def _is_generated(plan: Plan) -> bool:
    """Return whether a number at the start of the text comes from a number field."""
    first = next((p for p in plan.pieces if isinstance(p, Text)), None)
    return first is not None and first.generated


def _is_strong(plan: Plan) -> bool:
    """Return whether a whole paragraph is bold, underlined or in capitals."""
    looks = [p.look for p in plan.pieces if isinstance(p, Text) and not p.text.isspace()]
    if not looks:
        return False
    return (
        all(look.bold for look in looks)
        or all(look.underline for look in looks)
        or all(look.caps for look in looks)
        or (plan.text.isupper() and len(plan.text) > 3)
    )


def _is_title(plan: Plan, text: str) -> bool:
    words = text.split()
    if not any(char.isalpha() for char in text) or len(text) > 200:
        return False
    if plan.outline is not None or plan.line.style_name.lower() in {"title", "subtitle"}:
        return len(words) <= 25 and (not _SENTENCE_END.search(text) or len(words) <= 8)
    return _is_strong(plan) and len(words) <= 15 and not _SENTENCE_END.search(text)


def _is_short_title(text: str) -> bool:
    return len(text.split()) <= 10 and text[:1].isupper() and not _SENTENCE_END.search(text)


def _run_in_title(content: list[Text | Mark]) -> int:
    """Return the length of a title such as ``Supply.`` that begins a paragraph, or 0."""
    texts = [p for p in content if isinstance(p, Text)]
    if len(texts) < 2:
        return 0
    first = texts[0].look
    for name in _EMPHASIS:
        if not getattr(first, name):
            continue
        length = 0
        for piece in texts:
            if not piece.text.isspace() and not getattr(piece.look, name):
                break
            length += len(piece.text)
        whole = "".join(p.text for p in texts)
        if length >= len(whole):
            continue
        title = whole[:length].rstrip()
        rest = whole[len(title) :]
        if title[-1:] not in {".", ":", "–", "—", "-"}:
            mark = re.match(r"\s*[.:–—]", rest)
            if mark is None:
                continue
            title += rest[: mark.end()]
        if 0 < len(title.split()) <= 15 and title[0].isalnum() and title[0].upper() == title[0]:
            return len(title)
    return 0


def plain_text(shown: list[Shown]) -> str:
    """Return only the text of a story, for comments."""
    out: list[str] = []
    for item in shown:
        if isinstance(item, Grid):
            out.extend(plain_text(cell.lines) for _, cells in item.rows for cell in cells or ())
        else:
            text = "".join(p.text for p in _trim(_visible(item)) if isinstance(p, Text))
            number = item.number.text.strip() + "\t" if item.number is not None else ""
            out.append(number + text)
    return "\n".join(line for line in out if line)
