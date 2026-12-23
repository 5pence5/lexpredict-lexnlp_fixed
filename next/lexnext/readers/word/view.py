"""Shows a story as it is before or after its tracked changes, and numbers its paragraphs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import groupby
from typing import Final, Literal

from lexnext.readers.word.numbering import LEVELS, Counters, ListItem, Numbering
from lexnext.readers.word.numformat import format_number
from lexnext.readers.word.properties import EMPTY, PLAIN, ParagraphProperties, Styles
from lexnext.readers.word.story import (
    BlockItem,
    Cell,
    Change,
    Field,
    Item,
    Mark,
    Paragraph,
    Place,
    Row,
    Table,
    Text,
    is_range,
    range_marks,
    raw_text,
)

type Revisions = Literal["final", "original", "all"]
type Shown = Line | Grid

_GONE: Final = {
    "final": frozenset({"delete", "move_from"}),
    "original": frozenset({"insert", "move_to"}),
    "all": frozenset[str](),
}
_FILLING: Final = frozenset({"note", "picture", "textbox", "list_number"})
_MEMORY: Final = frozenset({"removed", "removed_note", "removed_part", "break"})
NOWHERE: Final = Place("", -1, -1, 0)
_BUILT_IN: Final = {
    "NUMBERDEFAULT": (
        ("decimal", ")"), ("lowerLetter", ")"), ("lowerRoman", ")"), ("decimal", "()"),
        ("lowerLetter", "()"), ("lowerRoman", "()"), ("decimal", "."), ("lowerLetter", "."),
        ("lowerRoman", "."),
    ),
    "OUTLINEDEFAULT": (
        ("upperRoman", "."), ("upperLetter", "."), ("decimal", "."), ("lowerLetter", ")"),
        ("decimal", "()"), ("lowerLetter", "()"), ("lowerRoman", "()"), ("lowerLetter", "()"),
        ("lowerRoman", "()"),
    ),
}  # fmt: skip


@dataclass(slots=True)
class Line:
    """A paragraph as one view of the file shows it."""

    items: list[Item]
    properties: ParagraphProperties
    """Direct properties over those of the style."""
    source: Paragraph
    lead: Paragraph
    """The first of the sources that still has text."""
    style_name: str = ""
    style_id: str | None = None
    number: ListItem | None = None
    left: int = 0
    """Where the text begins, in twentieths of a point."""
    first: int = 0
    joined: bool = False
    """Whether the next paragraph continues on the same line."""
    mark_hidden: bool = False
    gone: bool = False
    """Whether the paragraph was deleted. Only happens when all changes are shown."""
    filled: bool = False
    """Whether the paragraph holds anything that prints or takes up space."""
    ghost: bool = False
    """Whether nothing of the paragraph is left but what must be remembered about it."""
    inline_numbers: dict[int, str] = field(default_factory=dict)
    """Numbers of ``LISTNUM`` and similar fields, by the id of their mark."""

    def is_empty(self) -> bool:
        """Return whether the paragraph holds nothing at all."""
        return not self.filled

    def has_visible_text(self) -> bool:
        """Return whether any text prints."""
        return any(
            not item.look.hidden and not item.text.isspace()
            if isinstance(item, Text)
            else item.kind == "list_number"
            for item in self.items
        )


@dataclass(slots=True)
class GridCell:
    """A table cell as shown."""

    lines: list[Shown]
    source: Cell
    rows: int = 1


@dataclass(slots=True)
class Grid:
    """A table as shown."""

    rows: list[tuple[Row, list[GridCell] | None]]
    """The cells are ``None`` for a row that is not in this view."""
    indent: int = 0
    lost: dict[int, list[tuple[int, list[Mark]]]] = field(default_factory=dict)
    """For each row, what must be remembered about cells that are not in this view, and how many
    shown cells stand before it."""

    def is_gone(self) -> bool:
        """Return whether no row is in this view."""
        return all(cells is None for _, cells in self.rows)

    def memory(self) -> list[Mark]:
        """Return everything that must be remembered about what is not in this view."""
        return [mark for row in self.lost.values() for _, marks in row for mark in marks]


def remains(items: list[BlockItem], part: str, changes: tuple[Change, ...]) -> list[Mark]:
    """Return marks for a whole part, such as a cell or a note, that is not in this view."""
    text = "\n".join(line for line in raw_text(items) if line)
    return [*range_marks(items), Mark("removed_part", (part, text), changes),
        *_inner_changes(items, changes)]  # fmt: skip


def _row_remains(row: Row) -> list[Mark]:
    """Return marks for a table row that is not in this view."""
    out = [mark for cell in row.cells for mark in range_marks(cell.items)]
    text = "\t".join("\n".join(raw_text(cell.items)) for cell in row.cells)
    out.append(Mark("removed_part", ("row", text if text.strip() else ""), row.changes))
    for cell in row.cells:
        own = _others(cell.changes, row.changes)
        out.extend(remains(cell.items, "cell", own) if own else ())
        out.extend(() if own else _inner_changes(cell.items, row.changes))
    return out


def _others(changes: tuple[Change, ...], outer: tuple[Change, ...]) -> tuple[Change, ...]:
    """Return the changes that say something the ones around them do not."""
    known = {(change.kind, change.author, change.date) for change in outer}
    return tuple(c for c in changes if (c.kind, c.author, c.date) not in known)


def _inner_changes(items: list[BlockItem], outer: tuple[Change, ...]) -> list[Mark]:
    """Return marks for the changes and notes inside a part that is not in this view."""
    out: list[Mark] = []
    for item in items:
        if isinstance(item, Table):
            for row in item.rows:
                own = _others(row.changes, outer)
                if own:
                    out.extend(_row_remains(replace(row, changes=own)))
                    continue
                for cell in row.cells:
                    out.extend(_inner_changes(cell.items, (*outer, *cell.changes)))
            continue
        for changes, group in groupby(item.items, lambda i: _others(i.changes, outer)):
            same = list(group)
            text = "".join(i.text for i in same if isinstance(i, Text))
            if text and changes:
                out.append(Mark("removed", Text(text, NOWHERE, PLAIN, changes)))
            for mark in same:
                if isinstance(mark, Text):
                    continue
                every = (*mark.changes, *_others(outer, mark.changes))
                if mark.kind == "note":
                    out.append(Mark("removed_note", mark.value, every))
                elif mark.kind == "textbox" and isinstance(mark.value, list):
                    out.extend(remains(mark.value, "textbox", every))
        own = _others(item.mark_changes, outer)
        if own:
            out.append(Mark("break", None, own))
    return out


def is_gone(changes: tuple[Change, ...], revisions: Revisions) -> bool:
    """Return whether these changes remove something from a view."""
    if not changes:
        return False
    gone = _GONE[revisions]
    return any(change.kind in gone for change in changes)


class View:
    """Lays out stories for one choice of revisions."""

    def __init__(
        self,
        styles: Styles,
        numbering: Numbering,
        revisions: Revisions,
        report: Callable[[str], None],
    ) -> None:
        self._styles = styles
        self._numbering = numbering
        self.revisions = revisions
        self._report = report

    def counters(self) -> StoryCounters:
        """Return fresh counters for a story."""
        return StoryCounters(self._numbering, self._styles, self._report)

    def lay_out(self, items: list[BlockItem], counters: StoryCounters) -> list[Shown]:
        """Apply the tracked changes and number what is left."""
        shown = self._show(items)
        self._number(shown, counters)
        return shown

    def _show(self, items: list[BlockItem]) -> list[Shown]:
        out: list[Shown] = []
        waiting: Line | None = None
        for item in items:
            if isinstance(item, Table):
                grid = self._show_table(item)
                if waiting is not None and grid.is_gone():
                    waiting.items.extend(grid.memory())
                    continue
                if waiting is not None:
                    # A deleted paragraph mark cannot join its text to a table.
                    out.append(waiting)
                    waiting.ghost = waiting.is_empty()
                    waiting = None
                out.append(grid)
                continue
            line = self._show_paragraph(item)
            if waiting is not None:
                line = self._merge(waiting, line)
                waiting = None
            if is_gone(item.mark_changes, self.revisions):
                waiting = line
            else:
                out.append(line)
        if waiting is not None:
            out.append(waiting)
            waiting.ghost = waiting.is_empty()
        return out

    @staticmethod
    def _merge(first: Line, second: Line) -> Line:
        """Join two paragraphs whose dividing mark is not in this view.

        The mark that is left holds the properties, so the last paragraph gives its style and
        number to the whole.
        """
        second.lead = first.lead if first.filled else second.lead
        first.items.extend(second.items)  # In place, because redlines can join thousands.
        second.items = first.items
        second.filled = first.filled or second.filled
        return second

    def _show_paragraph(self, item: Paragraph) -> Line:
        direct = item.properties
        if self.revisions == "original" and item.old_properties is not None:
            direct = item.old_properties
        style = self._styles.get(direct.style) or self._styles.get(self._styles.default_style)
        base = style.paragraph if style else EMPTY
        gone = self.revisions == "all" and is_gone(item.mark_changes, "final")
        items = self._visible(item.items)
        if item.mark_changes:
            items.append(Mark("break", None, item.mark_changes))
        return Line(
            items=items,
            properties=replace(direct, style=style.id if style else None)
            .over(base)
            .over(self._styles.default_paragraph),
            source=replace(item, properties=direct) if direct is not item.properties else item,
            lead=item,
            style_name=style.name if style else "",
            style_id=style.id if style else None,
            mark_hidden=bool(item.mark_look.hidden),
            gone=gone,
            filled=any(isinstance(i, Text) or i.kind in _FILLING for i in items),
        )

    def _visible(self, items: list[Item]) -> list[Item]:
        """Replace text that is not in this view by a mark that remembers it."""
        out: list[Item] = []
        for item in items:
            if not is_gone(item.changes, self.revisions):
                if isinstance(item, Mark) and item.kind == "textbox":
                    boxed = item.value if isinstance(item.value, list) else []
                    shown = self.lay_out(boxed, self.counters())  # Each box counts alone.
                    out.append(Mark("textbox", shown, item.changes))
                else:
                    out.append(item)
            elif isinstance(item, Text):
                out.append(Mark("removed", item))
            elif is_range(item):
                out.append(item)
            elif item.kind == "page_break":
                out.append(Mark("removed", Text("\n", NOWHERE, PLAIN, item.changes)))
            elif item.kind == "note":
                out.append(Mark("removed_note", item.value, item.changes))
            elif item.kind == "textbox" and isinstance(item.value, list):
                out.extend(remains(item.value, "textbox", item.changes))
        return out

    def _show_table(self, table: Table) -> Grid:
        rows: list[tuple[Row, list[GridCell] | None]] = []
        grid = Grid(rows, table.indent)
        open_cells: dict[int, GridCell] = {}
        for row in table.rows:
            if is_gone(row.changes, self.revisions):
                grid.lost[len(rows)] = [(0, _row_remains(row))]
                rows.append((row, None))
                for cell in row.cells:
                    if cell.merge != "continue":
                        open_cells.pop(cell.column, None)
                continue
            cells: list[GridCell] = []
            lost: list[tuple[int, list[Mark]]] = []
            for cell in row.cells:
                if is_gone(cell.changes, self.revisions):
                    lost.append((len(cells), remains(cell.items, "cell", cell.changes)))
                    if cell.merge != "continue":
                        open_cells.pop(cell.column, None)
                    continue
                above = open_cells.get(cell.column)
                if cell.merge == "continue" and above is not None:
                    above.rows += 1
                    lost.append((len(cells), self._covered(cell.items)))
                    cells.append(GridCell([], cell, 0))
                    continue
                shown = GridCell(self._show(cell.items), cell)
                if cell.merge is None:
                    open_cells.pop(cell.column, None)
                else:
                    open_cells[cell.column] = shown
                cells.append(shown)
            rows.append((row, cells))
            grid.lost[len(rows) - 1] = lost
        return grid

    def _covered(self, items: list[BlockItem]) -> list[Mark]:
        """Return marks for the text of a cell that the cell above it covers."""
        lines: list[str] = []
        out = range_marks(items)
        for item in self._show(items):
            if isinstance(item, Grid):
                rows = [row for row, cells in item.rows if cells is not None]
                lines.extend(raw_text([Table(rows)]))
                out.extend(item.memory())
                continue
            lines.append("".join(i.text for i in item.items if isinstance(i, Text)))
            out.extend(i for i in item.items if isinstance(i, Mark) and i.kind in _MEMORY)
        text = "\n".join(line for line in lines if line)
        return [*out, Mark("hidden", text)] if text else out

    def _number(self, shown: list[Shown], counters: StoryCounters) -> None:
        previous: Line | None = None
        for item in shown:
            if isinstance(item, Grid):
                previous = None
                for _, cells in item.rows:
                    for cell in cells or ():
                        self._number(cell.lines, counters)
                continue
            if item.ghost:
                continue
            counters.count(item)
            if previous is not None and not item.properties.new_page:
                previous.joined = True
            else:
                previous = None
            begun = previous is not None or item.has_visible_text()
            previous = item if item.mark_hidden and begun else None


class StoryCounters:
    """All running numbers of one story: lists and number fields."""

    def __init__(
        self,
        numbering: Numbering,
        styles: Styles,
        report: Callable[[str], None],
    ) -> None:
        self._numbering = numbering
        self._styles = styles
        self._report = report
        self._lists = Counters(numbering, styles.language)
        self._built_in: dict[int, int] = {}
        self._auto: dict[int, int] = {}
        self._heading = -1

    def count(self, line: Line) -> None:
        """Give a paragraph its number and its indents."""
        properties = line.properties
        direct = line.source.properties
        num_id = properties.num_id
        level = properties.level or 0
        definition = None
        if num_id:
            level = self._numbering.fit(num_id, level)
        if num_id and 0 <= level < LEVELS:
            definition = self._numbering.level(num_id, level)
        self._place(line, direct, definition)
        outline = properties.outline
        if line.gone:
            return
        if outline is not None and 0 <= outline < LEVELS:
            self._heading = outline
        if num_id and definition is None and num_id > 0 and level < LEVELS:
            self._report("word.missing_list")
        bare_break = line.source.section_end and line.is_empty()  # Takes no number.
        if num_id and definition is not None and not bare_break:
            line.number = self._lists.advance(num_id, level)
            if self._lists.met_unknown_format:
                self._report("word.unknown_format")
        for item in line.items:
            if isinstance(item, Mark) and item.kind == "list_number":
                line.inline_numbers[id(item)] = self._field_number(item, outline)

    @staticmethod
    def _place(line: Line, direct: ParagraphProperties, definition: object) -> None:
        properties = line.properties
        level = getattr(definition, "paragraph", EMPTY)
        left, first = properties.left, properties.first
        if direct.num_id is not None:
            # Numbering applied to the paragraph itself is stronger than the style.
            left = direct.left if direct.left is not None else level.left or left
            first = direct.first if direct.first is not None else level.first or first
        else:
            left = level.left if left is None else left
            first = level.first if first is None else first
        line.left = left or 0
        line.first = first or 0

    def _field_number(self, mark: Mark, outline: int | None) -> str:
        value = mark.value
        if not isinstance(value, tuple) or not isinstance(value[0], Field):
            return ""
        found = value[0]
        if found.name != "LISTNUM":
            return self._auto_number(found, outline)
        name = found.argument()
        asked = found.option("l")
        level = int(asked) - 1 if asked and asked.isdecimal() else None
        begin = found.option("s")
        force = int(begin) if begin and begin.isdecimal() and len(begin) < 9 else None
        if level is None:
            level = outline if outline is not None else self._heading + 1
        level = max(0, min(level, LEVELS - 1))
        if name and name.upper() not in {"NUMBERDEFAULT", "OUTLINEDEFAULT", "LEGALDEFAULT"}:
            num_id = self._numbering.named(name)
            if num_id is not None:
                item = self._lists.advance(num_id, level, force=force)
                return item.text if item else ""
        counters = self._built_in
        counters[level] = force if force is not None else counters.get(level, 0) + 1
        for deeper in [i for i in counters if i > level]:
            del counters[deeper]
        for higher in range(level):
            counters.setdefault(higher, 1)
        key = (name or "NUMBERDEFAULT").upper()
        if key == "LEGALDEFAULT":
            return "".join(f"{counters[i]}." for i in range(level + 1))
        return _built_in_label(key, level, counters[level])

    def _auto_number(self, found: Field, outline: int | None) -> str:
        level = outline if outline is not None else self._heading + 1
        level = max(0, min(level, LEVELS - 1))
        counters = self._auto
        counters[level] = counters.get(level, 0) + 1
        for deeper in [i for i in counters if i > level]:
            del counters[deeper]
        for higher in range(level):
            counters.setdefault(higher, 1)
        if found.name == "AUTONUMOUT":
            return _built_in_label("OUTLINEDEFAULT", level, counters[level])
        if found.name == "AUTONUMLGL":
            text = "".join(f"{counters[i]}." for i in range(level + 1))
            return text[:-1] if "e" in found.switches else text
        return f"{counters[level]}{found.option('s') or '.'}"


def _built_in_label(name: str, level: int, value: int) -> str:
    style, dress = _BUILT_IN.get(name, _BUILT_IN["NUMBERDEFAULT"])[level]
    text = format_number(value, "decimal" if style == "decimal" else style)
    return f"({text})" if dress == "()" else text + dress


__all__ = [
    "NOWHERE", "Grid", "GridCell", "Line", "Place", "Revisions", "Shown", "StoryCounters", "View",
     "is_gone", "remains",
]  # fmt: skip
