"""Reads the XML of one story, such as the body or a footnote, into paragraphs and tables.

Nothing is left out here. Inserted, deleted and hidden text is all kept and marked, so that one
reading of the file can show the contract before and after its tracked changes.
"""

# ruff: noqa: RUF001

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal
from xml.etree import ElementTree as ET

from lexnext.readers.word.properties import (
    EMPTY,
    PLAIN,
    Look,
    ParagraphProperties,
    Styles,
    int_child,
    is_on,
    read_look,
    read_paragraph_properties,
    to_int,
)

type ChangeKind = Literal["insert", "delete", "move_from", "move_to"]
type Item = Text | Mark
type BlockItem = Paragraph | Table

_CHANGES: Final[dict[str, ChangeKind]] = {
    "w_ins": "insert",
    "w_del": "delete",
    "w_moveFrom": "move_from",
    "w_moveTo": "move_to",
}
_THROUGH: Final = frozenset(
    {"w_smartTag", "w_customXml", "w_dir", "w_bdo", "w_sdtContent", "w_rubyBase"}
)
_XML_SPACE: Final = " \t\r\n"
_ODD_SPACE: Final = str.maketrans("\t\r\n", "   ")
_SYMBOL_FONTS: Final = {
    "wingdings": {0x6F: "☐", 0xA8: "☐", 0x78: "☒", 0xFD: "☒", 0xFE: "☑", 0xFC: "✓", 0xFB: "✗",
        0xE0: "→", 0xA7: "▪", 0x6C: "●", 0x6E: "■"},
    "wingdings 2": {0xA3: "☐", 0x52: "☑", 0x53: "☒", 0x54: "☒", 0x50: "✓", 0x4F: "✗", 0x2A: "☐"},
    "symbol": {0xB7: "•", 0xB0: "°", 0xB1: "±", 0xA3: "≤", 0xB3: "≥", 0xB4: "×", 0xD2: "®",
        0xD3: "©", 0xD4: "™", 0xE2: "®", 0xE3: "©", 0xE4: "™", 0x2D: "−", 0xAE: "→", 0xB9: "≠",
        0xDE: "⇒"},
}  # fmt: skip
_FIELD_WORDS: Final = re.compile(r'"((?:[^"\\]|\\.)*)"?|(\\[^\s"])|([^\s"\\]\S*)|(\\)')
_CONTENTS: Final = frozenset({"TOC", "TOA", "INDEX"})
MAX_NESTING: Final = 120


@dataclass(frozen=True, slots=True)
class Change:
    """One tracked change."""

    kind: ChangeKind
    id: str
    author: str | None
    date: str | None


@dataclass(frozen=True, slots=True)
class Place:
    """A position in the XML: the nth paragraph and nth run of a part, and a character in it."""

    part: str
    paragraph: int
    run: int
    offset: int


@dataclass(frozen=True, slots=True)
class Text:
    """A stretch of text from one run."""

    text: str
    place: Place
    look: Look
    changes: tuple[Change, ...] = ()
    generated: bool = False
    """Whether Word shows this text without storing it, as for a form's tick box."""


@dataclass(slots=True)
class Field:
    """A field, such as a cross-reference."""

    code: str = ""
    result: bool = False
    """Whether the reader has passed the code and is inside the result."""
    shown: bool = False
    tick: bool | None = None
    choice: str | None = None
    words: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        """The first word, such as ``REF`` or ``TOC``."""
        return self.words[0].upper() if self.words else ""

    @property
    def switches(self) -> str:
        """The letters of all switches, such as ``rh``."""
        return "".join(word[1:].lower() for word in self.words if word[:1] == "\\")

    def argument(self) -> str | None:
        """Return the first word that is not a switch."""
        for word in self.words[1:]:
            if word[:1] != "\\":
                return word
        return None

    def option(self, switch: str) -> str | None:
        """Return the word after a switch."""
        for index, word in enumerate(self.words[:-1]):
            if word.lower() == "\\" + switch and self.words[index + 1][:1] != "\\":
                return self.words[index + 1]
        return None

    def settle(self) -> None:
        """Split the code into words once it is complete."""
        self.words = tuple(
            quoted or switch or word or slash
            for quoted, switch, word, slash in _FIELD_WORDS.findall(self.code[:4000])
            if quoted or switch or word or slash
        )


@dataclass(frozen=True, slots=True)
class Mark:
    """Something at a position between characters."""

    kind: str
    value: object = None
    changes: tuple[Change, ...] = ()


@dataclass(slots=True)
class Paragraph:
    """One ``w:p`` element."""

    part: str
    index: int
    items: list[Item]
    properties: ParagraphProperties = EMPTY
    old_properties: ParagraphProperties | None = None
    """The properties before a tracked change to them."""
    mark_look: Look = PLAIN
    mark_changes: tuple[Change, ...] = ()
    section_end: bool = False
    in_contents: bool = False
    """Whether the paragraph lies in a table of contents."""


@dataclass(slots=True)
class Cell:
    """A table cell."""

    items: list[BlockItem]
    column: int = 0
    columns: int = 1
    merge: str | None = None
    """``restart`` or ``continue`` for cells joined over several rows."""
    changes: tuple[Change, ...] = ()


@dataclass(slots=True)
class Row:
    """A table row."""

    cells: list[Cell]
    changes: tuple[Change, ...] = ()
    header: bool = False


@dataclass(slots=True)
class Table:
    """A table."""

    rows: list[Row]
    indent: int = 0


def _control_properties(element: ET.Element) -> tuple[str | None, bool]:
    """Return the name of a content control, and whether it still asks to be filled in."""
    properties = element.find("w_sdtPr")
    if properties is None:
        return None, False
    names = [
        found.get("w_val") for tag in ("w_alias", "w_tag") for found in properties.findall(tag)
    ]
    return next(filter(None, names), None), bool(is_on(properties.find("w_showingPlcHdr")))


def _mark_control(element: ET.Element, items: list[BlockItem]) -> None:
    """Mark where a control around whole paragraphs begins and ends."""
    if not items or not isinstance(first := items[0], Paragraph):
        return
    if not isinstance(last := items[-1], Paragraph):
        return
    key = object()
    first.items.insert(0, Mark("control_start", (key, *_control_properties(element))))
    last.items.append(Mark("control_end", key))


def _pick(element: ET.Element) -> ET.Element | None:
    """Choose one version of content that the file holds in several forms."""
    choice = element.find("mc_Choice")
    if choice is not None and len(choice):
        return choice
    return element.find("mc_Fallback")


def _change(element: ET.Element) -> Change:
    return Change(
        _CHANGES[element.tag], element.get("w_id", ""), element.get("w_author"),
        element.get("w_date"),
    )  # fmt: skip


def _property_changes(properties: ET.Element | None) -> tuple[Change, ...]:
    if properties is None:
        return ()
    return tuple(_change(child) for child in properties if child.tag in _CHANGES)


class StoryReader:
    """Reads the stories of one part."""

    def __init__(
        self, part: str, root: ET.Element, styles: Styles, report: Callable[[str], None]
    ) -> None:
        self._part = part
        self._root = root  # Keeps the elements alive, so that their ids stay unique.
        self._styles = styles
        self._report = report
        self._paragraphs = {id(p): i for i, p in enumerate(root.iter("w_p"))}
        self._runs = {id(r): i for i, r in enumerate(root.iter("w_r"))}
        self._fields: list[Field] = []
        self._looks: dict[tuple[str | None, str | None, Look], Look] = {}
        self._style: str | None = None
        self._paragraph = 0
        self._depth = 0

    # Blocks

    def blocks(self, container: ET.Element) -> list[BlockItem]:
        """Read the paragraphs and tables in an element."""
        out: list[BlockItem] = []
        self._blocks(container, out, ())
        return out

    def _enter(self) -> bool:
        """Go one level deeper, unless the file nests deeper than any real one does."""
        if self._depth >= MAX_NESTING:
            self._report("word.too_deep")
            return False
        self._depth += 1
        return True

    def _blocks(
        self, container: ET.Element, out: list[BlockItem], changes: tuple[Change, ...]
    ) -> None:
        if not self._enter():
            return
        for child in container:
            tag = child.tag
            if tag == "w_p":
                out.append(self._read_paragraph(child, changes))
            elif tag == "w_tbl":
                table = self._read_table(child)
                if table.rows:
                    out.append(table)
            elif tag == "w_sdt":
                content = child.find("w_sdtContent")
                if content is not None:
                    begin = len(out)
                    self._blocks(content, out, changes)
                    _mark_control(child, out[begin:])
            elif tag in _CHANGES:
                self._blocks(child, out, (*changes, _change(child)))
            elif tag in _THROUGH:
                self._blocks(child, out, changes)
            elif tag == "mc_AlternateContent":
                chosen = _pick(child)
                if chosen is not None:
                    self._blocks(chosen, out, changes)
            elif tag == "w_altChunk":
                self._report("word.embedded_document")
            elif tag == "w_subDoc":
                self._report("word.linked_document")
        self._depth -= 1

    def _read_paragraph(self, element: ET.Element, changes: tuple[Change, ...]) -> Paragraph:
        outer = (self._style, self._paragraph)
        properties = element.find("w_pPr")
        read = read_paragraph_properties(properties)
        self._style = read.style if self._styles.get(read.style) else self._styles.default_style
        self._paragraph = self._paragraphs[id(element)]
        in_contents = self._in_contents()
        paragraph = Paragraph(self._part, self._paragraph, [], read, in_contents=in_contents)
        if properties is not None:
            mark = properties.find("w_rPr")
            paragraph.mark_look = self._look(mark)
            paragraph.mark_changes = (*changes, *_property_changes(mark))
            paragraph.section_end = properties.find("w_sectPr") is not None
            old = properties.find("w_pPrChange/w_pPr")
            if properties.find("w_pPrChange") is not None:
                paragraph.old_properties = read_paragraph_properties(old)
        else:
            paragraph.mark_look = self._look(None)
            paragraph.mark_changes = changes
        self._inline(element, paragraph.items, changes)
        paragraph.in_contents = (
            in_contents
            or self._in_contents()
            or any(
                isinstance(i, Mark) and isinstance(i.value, Field) and i.value.name in _CONTENTS
                for i in paragraph.items
            )
        )
        self._style, self._paragraph = outer
        return paragraph

    def _in_contents(self) -> bool:
        return any(f.result and f.name in _CONTENTS for f in self._fields)

    def _read_table(self, element: ET.Element) -> Table:
        rows: list[Row] = []
        self._rows(element, rows, ())
        indent = element.find("w_tblPr/w_tblInd")
        return Table(rows, 0 if indent is None else to_int(indent.get("w_w")) or 0)

    def _rows(self, element: ET.Element, rows: list[Row], changes: tuple[Change, ...]) -> None:
        if not self._enter():
            return
        for child in element:
            if child.tag == "w_tr":
                properties = child.find("w_trPr")
                before = int_child(properties, "w_gridBefore") or 0
                row = Row([], (*changes, *_property_changes(properties)))
                row.header = bool(
                    is_on(properties.find("w_tblHeader")) if properties is not None else None
                )
                self._cells(child, row, max(0, min(before, 1000)))
                rows.append(row)
            elif child.tag in _CHANGES:
                self._rows(child, rows, (*changes, _change(child)))
            elif child.tag == "w_sdt":
                content = child.find("w_sdtContent")
                if content is not None:
                    self._rows(content, rows, changes)
            elif child.tag in _THROUGH:
                self._rows(child, rows, changes)
        self._depth -= 1

    def _cells(self, element: ET.Element, row: Row, column: int) -> int:
        if not self._enter():
            return column
        for child in element:
            if child.tag == "w_tc":
                properties = child.find("w_tcPr")
                span = max(1, min(int_child(properties, "w_gridSpan") or 1, 1000))
                cell = Cell(self.blocks(child), column, span)
                if properties is not None:
                    merge = properties.find("w_vMerge")
                    if merge is not None:
                        cell.merge = merge.get("w_val", "continue")
                    marks: list[Change] = []
                    for tag, kind in (("w_cellIns", "w_ins"), ("w_cellDel", "w_del")):
                        found = properties.find(tag)
                        if found is not None:
                            marks.append(
                                Change(
                                    _CHANGES[kind],
                                    found.get("w_id", ""),
                                    found.get("w_author"),
                                    found.get("w_date"),
                                )
                            )
                    cell.changes = tuple(marks)
                row.cells.append(cell)
                column += span
            elif child.tag == "w_sdt":
                content = child.find("w_sdtContent")
                if content is not None:
                    begin = len(row.cells)
                    column = self._cells(content, row, column)
                    _mark_control(child, [i for cell in row.cells[begin:] for i in cell.items])
            elif child.tag in _THROUGH:
                column = self._cells(child, row, column)
        self._depth -= 1
        return column

    # Inline content

    def _inline(self, parent: ET.Element, out: list[Item], changes: tuple[Change, ...]) -> None:
        if not self._enter():
            return
        for child in parent:
            tag = child.tag
            if tag == "w_r":
                self._run(child, out, changes)
            elif tag in _CHANGES:
                self._inline(child, out, (*changes, _change(child)))
            elif tag in _THROUGH:
                self._inline(child, out, changes)
            elif tag == "w_hyperlink":
                target = Field(words=("HYPERLINK", child.get("w_anchor", "")))
                link = child.get("r_id")
                value = (self._part, link, child.get("w_anchor"))
                out.append(Mark("link_start", (target, value), changes))
                self._inline(child, out, changes)
                out.append(Mark("link_end", target, changes))
            elif tag == "w_fldSimple":
                self._simple_field(child, out, changes)
            elif tag == "w_sdt":
                self._control(child, out, changes)
            elif tag == "mc_AlternateContent":
                chosen = _pick(child)
                if chosen is not None:
                    self._inline(chosen, out, changes)
            elif tag in {"w_bookmarkStart", "w_bookmarkEnd"}:
                kind = "bookmark_start" if tag == "w_bookmarkStart" else "bookmark_end"
                out.append(Mark(kind, (child.get("w_id", ""), child.get("w_name", "")), changes))
            elif tag in {"w_commentRangeStart", "w_commentRangeEnd"}:
                kind = "comment_start" if tag == "w_commentRangeStart" else "comment_end"
                out.append(Mark(kind, child.get("w_id", ""), changes))
            elif tag in {"m_oMath", "m_oMathPara"}:
                self._formula(child, out, changes)
        self._depth -= 1

    def _control(self, element: ET.Element, out: list[Item], changes: tuple[Change, ...]) -> None:
        content = element.find("w_sdtContent")
        if content is None:
            return
        name, placeholder = _control_properties(element)
        key = object()
        out.append(Mark("control_start", (key, name, placeholder), changes))
        self._inline(content, out, changes)
        out.append(Mark("control_end", key, changes))

    def _formula(self, element: ET.Element, out: list[Item], changes: tuple[Change, ...]) -> None:
        text = "".join(t.text or "" for t in element.iter("m_t"))
        if text and self._showing():
            place = Place(self._part, self._paragraph, -1, 0)
            out.append(Text(text.translate(_ODD_SPACE), place, self._look(None), changes, True))

    def _simple_field(
        self, element: ET.Element, out: list[Item], changes: tuple[Change, ...]
    ) -> None:
        found = Field(element.get("w_instr", ""), result=True, shown=True)
        found.settle()
        self._fields.append(found)
        out.append(Mark("field_start", found, changes))
        self._inline(element, out, changes)
        self._end_field(out, changes, Place(self._part, self._paragraph, -1, 0), PLAIN)

    def _showing(self) -> bool:
        return all(f.result for f in self._fields)

    def _look(self, properties: ET.Element | None) -> Look:
        direct = read_look(properties)
        character = None if properties is None else properties.find("w_rStyle")
        name = None if character is None else character.get("w_val")
        key = (self._style, name, direct)
        found = self._looks.get(key)
        if found is None:
            paragraph_style = self._styles.get(self._style)
            character_style = self._styles.get(name)
            styled = paragraph_style.look if paragraph_style else PLAIN
            if character_style:
                styled = character_style.look.toggled(styled)
            found = direct.over(styled.over(self._styles.default_look))
            self._looks[key] = found
        return found

    def _run(self, element: ET.Element, out: list[Item], changes: tuple[Change, ...]) -> None:
        look = self._look(element.find("w_rPr"))
        run = self._runs[id(element)]
        self._run_content(element, out, changes, look, run, 0)

    def _run_content(
        self,
        element: ET.Element,
        out: list[Item],
        changes: tuple[Change, ...],
        look: Look,
        run: int,
        offset: int,
    ) -> int:
        for child in element:
            tag = child.tag
            text = None
            if tag in {"w_t", "w_delText"}:
                text = (child.text or "").translate(_ODD_SPACE)
                if child.get("xml_space") != "preserve":
                    text = text.strip(_XML_SPACE)
            elif tag in {"w_tab", "w_ptab"}:
                text = "\t"
            elif tag in {"w_br", "w_cr"}:
                text = "\n" if child.get("w_type", "textWrapping") == "textWrapping" else "\f"
            elif tag == "w_noBreakHyphen":
                text = "-"
            elif tag == "w_sym":
                text = _symbol(child)
            elif tag in {"w_instrText", "w_delInstrText"}:
                if self._fields and not self._fields[-1].result:
                    self._fields[-1].code += child.text or ""
            elif tag == "w_fldChar":
                self._field_char(child, out, changes, Place(
                    self._part, self._paragraph, run, offset), look)  # fmt: skip
            elif tag in {"w_footnoteReference", "w_endnoteReference"}:
                kind = "footnote" if tag == "w_footnoteReference" else "endnote"
                custom = bool(is_on_attribute(child.get("w_customMarkFollows")))
                out.append(Mark("note", (kind, child.get("w_id", ""), custom), changes))
            elif tag == "w_commentReference":
                out.append(Mark("comment_ref", child.get("w_id", ""), changes))
            elif tag == "mc_AlternateContent":
                chosen = _pick(child)
                if chosen is not None:
                    offset = self._run_content(chosen, out, changes, look, run, offset)
            elif tag == "w_ruby":
                base = child.find("w_rubyBase")
                if base is not None:
                    self._inline(base, out, changes)
            elif tag in {"w_drawing", "w_pict", "w_object"}:
                self._drawing(child, out, changes)
            if text is not None:
                if text == "\f":
                    # A page or column break is layout. It only separates words.
                    out.append(Mark("page_break", None, changes))
                elif text and self._showing():
                    place = Place(self._part, self._paragraph, run, offset)
                    out.append(Text(text, place, look, changes))
                    self._mark_shown()
                elif text and self._fields:
                    self._feed_code(text)
                offset += len(text)
        return offset

    def _mark_shown(self) -> None:
        for item in self._fields:
            item.shown = True

    def _feed_code(self, text: str) -> None:
        """Add the result of a nested field to the code around it."""
        for item in reversed(self._fields):
            if not item.result:
                item.code += text
                return

    def _drawing(self, element: ET.Element, out: list[Item], changes: tuple[Change, ...]) -> None:
        boxes = _text_boxes(element)
        for box in boxes:
            fields, self._fields = self._fields, []
            content = self.blocks(box)
            self._fields = fields
            if content:
                out.append(Mark("textbox", content, changes))
        if not boxes:
            out.append(Mark("picture", None, changes))

    def _field_char(
        self,
        element: ET.Element,
        out: list[Item],
        changes: tuple[Change, ...],
        place: Place,
        look: Look,
    ) -> None:
        kind = element.get("w_fldCharType")
        if kind == "begin":
            found = Field()
            _read_form(element, found)
            self._fields.append(found)
        elif not self._fields:
            return
        elif kind == "separate":
            found = self._fields[-1]
            if not found.result:
                found.settle()
                found.result = True
                out.append(Mark("field_start", found, changes))
        elif kind == "end":
            found = self._fields[-1]
            if not found.result:
                found.settle()
                found.result = True
                out.append(Mark("field_start", found, changes))
            self._end_field(out, changes, place, look)

    def _end_field(
        self, out: list[Item], changes: tuple[Change, ...], place: Place, look: Look
    ) -> None:
        found = self._fields.pop()
        if self._showing():
            text = None
            if found.name in {"LISTNUM", "AUTONUM", "AUTONUMLGL", "AUTONUMOUT"}:
                out.append(Mark("list_number", (found, place, look), changes))
            elif found.name == "FORMCHECKBOX" and found.tick is not None:
                text = "☒" if found.tick else "☐"
            elif found.name == "FORMDROPDOWN" and not found.shown:
                text = found.choice
            elif found.name == "MACROBUTTON" and not found.shown:
                text = " ".join(found.words[2:])
            if text:
                out.append(Text(text, place, look, changes, True))
        out.append(Mark("field_end", found, changes))


def is_on_attribute(value: str | None) -> bool:
    """Return the state of an on/off attribute."""
    return value is not None and value.lower() in {"1", "true", "on"}


def _read_form(element: ET.Element, found: Field) -> None:
    box = element.find("w_ffData/w_checkBox")
    if box is not None:
        ticked = is_on(box.find("w_checked"))
        found.tick = bool(is_on(box.find("w_default")) if ticked is None else ticked)
    menu = element.find("w_ffData/w_ddList")
    if menu is not None:
        entries = [entry.get("w_val", "") for entry in menu.findall("w_listEntry")]
        index = int_child(menu, "w_result") or 0
        if 0 <= index < len(entries):
            found.choice = entries[index]


def _symbol(element: ET.Element) -> str:
    try:
        code = int(element.get("w_char", ""), 16)
    except ValueError:
        return ""
    if code >= 0xF000:
        code -= 0xF000
        table = _SYMBOL_FONTS.get(element.get("w_font", "").strip().lower())
        return "�" if table is None else table.get(code, "�")
    table = _SYMBOL_FONTS.get(element.get("w_font", "").strip().lower(), {})
    if code in table:
        return table[code]
    return chr(code) if 0x20 <= code <= 0x10FFFF and not 0xD800 <= code < 0xE000 else ""


def _text_boxes(element: ET.Element) -> list[ET.Element]:
    """Find the outermost text boxes in a drawing, without reading any of them twice."""
    found: list[ET.Element] = []
    waiting = [element]
    while waiting:
        current = waiting.pop()
        if current.tag == "w_txbxContent":
            found.append(current)
        elif current.tag == "mc_AlternateContent":
            chosen = _pick(current)
            if chosen is not None:
                waiting.append(chosen)
        else:
            waiting.extend(reversed(current))
    return found


__all__ = [
    "BlockItem",
    "Cell",
    "Change",
    "Field",
    "Item",
    "Mark",
    "Paragraph",
    "Place",
    "Row",
    "StoryReader",
    "Table",
    "Text",
]
