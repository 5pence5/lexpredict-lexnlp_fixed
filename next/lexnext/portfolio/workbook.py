# SPDX-License-Identifier: MIT
"""Writes an Excel workbook (.xlsx) with the standard library alone.

Text from contracts is only ever written as text. A cell that starts like a formula also
gets the mark that Excel gives to typed text, so it stays text when somebody edits it.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import IntEnum
from pathlib import Path
from typing import Final
from urllib.parse import quote

MOST_ROWS: Final = 1_048_576
MOST_LINKS: Final = 65_530
"""What Excel allows on one sheet."""
_MOST_TEXT: Final = 32_767
_MOST_TIP: Final = 250
_FIRST_DAY: Final = date(1900, 3, 1)
"""Excel takes 1900 for a leap year, so earlier days would be one off."""
_DAY_ZERO: Final = date(1899, 12, 30)
_DIGITS: Final = 15
_FORMULA_STARTS: Final = tuple("=+-@\t\r\n|%\uff1d\uff0b\uff0d\uff20")
_NOT_XML: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_ESCAPED: Final = re.compile(r"_(?=x[0-9A-Fa-f]{4}_)")


class Look(IntEnum):
    """How a cell is shown."""

    PLAIN = 0
    HEAD = 1
    CHECK = 2
    BLANK = 3
    MISSING = 4
    FAILED = 5
    TITLE = 6


@dataclass(frozen=True, slots=True)
class Link:
    """Where a click leads: a cell of this workbook, or a file next to it."""

    target: str
    outside: bool = False
    tip: str = ""


@dataclass(frozen=True, slots=True)
class Item:
    """One cell."""

    value: str | int | Decimal | date | None
    look: Look = Look.PLAIN
    link: Link | None = None
    formula: str | None = None
    """Our own formula, never text from a contract. ``value`` is its result."""


@dataclass(slots=True)
class Sheet:
    """One page of the workbook."""

    name: str
    widths: Sequence[int]
    rows: list[Sequence[Item]] = field(default_factory=list)
    frozen: tuple[int, int] = (1, 0)
    """How many rows and columns stay in view."""
    filtered: bool = True
    notes: int = 0
    """How many rows stand above the one with the titles. Each runs across the page."""


def starts_like_formula(text: str) -> bool:
    """Return whether a spreadsheet could take the text for a formula."""
    return text.startswith(_FORMULA_STARTS) or text.lstrip().startswith(_FORMULA_STARTS)


def clean(text: str) -> str:
    """Return text that a cell can hold."""
    text = _NOT_XML.sub("\ufffd", text)
    return text if len(text) <= _MOST_TEXT else text[: _MOST_TEXT - 1] + "\u2026"


def write_workbook(sheets: Sequence[Sheet]) -> bytes:
    """Return the workbook as the bytes of an .xlsx file. Equal sheets give equal bytes."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:

        def add(name: str, text: str) -> None:
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o600 << 16
            archive.writestr(entry, (_XML + text).encode())

        numbers = range(1, len(sheets) + 1)
        add("[Content_Types].xml", _types(numbers))
        add("_rels/.rels", _RELS.format(_rel("rId1", "officeDocument", "xl/workbook.xml")))
        add("xl/workbook.xml", _book(sheets))
        pages = [_rel(f"rId{n}", "worksheet", f"worksheets/sheet{n}.xml") for n in numbers]
        styles = _rel(f"rId{len(sheets) + 1}", "styles", "styles.xml")
        add("xl/_rels/workbook.xml.rels", _RELS.format("".join((*pages, styles))))
        add("xl/styles.xml", _styles())
        for number, sheet in zip(numbers, sheets, strict=True):
            page, outside = _sheet(sheet)
            add(f"xl/worksheets/sheet{number}.xml", page)
            if outside:
                links = (
                    _rel(f"rId{n}", "hyperlink", target, ' TargetMode="External"')
                    for n, target in enumerate(outside, 1)
                )
                add(f"xl/worksheets/_rels/sheet{number}.xml.rels", _RELS.format("".join(links)))
        archive.comment = _mark(archive)
    return out.getvalue()


def _mark(archive: zipfile.ZipFile) -> bytes:
    """Remember the names and checksums of the parts without reopening the worksheets."""
    digest = hashlib.sha256()
    for item in archive.infolist():
        digest.update(f"{item.filename}\0{item.file_size}\0{item.CRC}\n".encode())
    return b"lexnext-workbook/1 " + digest.hexdigest().encode()


def untouched_workbook(path: Path) -> bool:
    """Return whether this is still the workbook the report writer saved."""
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.comment == _mark(archive)
    except (OSError, ValueError, NotImplementedError, zipfile.BadZipFile):
        return False


# -- the parts of the file -----------------------------------------------------------

_XML: Final = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_MAIN: Final = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_OFFICE: Final = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE: Final = "http://schemas.openxmlformats.org/package/2006"
_RELS: Final = f'<Relationships xmlns="{_PACKAGE}/relationships">{{}}</Relationships>'
_SHEET_TYPE: Final = "application/vnd.openxmlformats-officedocument.spreadsheetml"


def _rel(name: str, kind: str, target: str, more: str = "") -> str:
    return (
        f'<Relationship Id="{name}" Type="{_OFFICE}/{kind}" Target="{_attribute(target)}"{more}/>'
    )


def _types(numbers: Iterable[int]) -> str:
    pages = "".join(
        f'<Override PartName="/xl/worksheets/sheet{n}.xml" '
        f'ContentType="{_SHEET_TYPE}.worksheet+xml"/>'
        for n in numbers
    )
    return (
        f'<Types xmlns="{_PACKAGE}/content-types">'
        '<Default Extension="rels"'
        ' ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'<Override PartName="/xl/workbook.xml" ContentType="{_SHEET_TYPE}.sheet.main+xml"/>'
        f'<Override PartName="/xl/styles.xml" ContentType="{_SHEET_TYPE}.styles+xml"/>'
        f"{pages}</Types>"
    )


def _book(sheets: Sequence[Sheet]) -> str:
    pages, names = [], []
    for number, sheet in enumerate(sheets, 1):
        pages.append(
            f'<sheet name="{_attribute(sheet.name)}" sheetId="{number}" r:id="rId{number}"/>'
        )
        if sheet.filtered and sheet.rows:
            last = f"${_letters(len(sheet.rows[sheet.notes]) - 1)}${len(sheet.rows)}"
            names.append(
                f'<definedName name="_xlnm._FilterDatabase" localSheetId="{number - 1}" hidden="1">'
                f"'{_text(sheet.name)}'!$A${sheet.notes + 1}:{last}</definedName>"
            )
    named = f"<definedNames>{''.join(names)}</definedNames>" if names else ""
    return (
        f'<workbook xmlns="{_MAIN}" xmlns:r="{_OFFICE}"><sheets>{"".join(pages)}</sheets>{named}'
        '<calcPr calcId="191029" fullCalcOnLoad="1"/></workbook>'
    )


class _Format(IntEnum):
    TEXT = 0
    TYPED = 1  # text that starts like a formula
    DAY = 2
    NUMBER = 3
    COUNT = 4


_FORMATS: Final = {
    _Format.TEXT: 'numFmtId="49"',
    _Format.TYPED: 'numFmtId="49" quotePrefix="1"',
    _Format.DAY: 'numFmtId="164"',
    _Format.NUMBER: 'numFmtId="4"',
    _Format.COUNT: 'numFmtId="1"',
}
_FONTS: Final = (
    '<font><sz val="11"/><color rgb="FF1F1F1F"/><name val="Calibri"/><family val="2"/></font>'
    '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/><family val="2"/></font>'
    '<font><i/><sz val="11"/><color rgb="FF6B6B6B"/><name val="Calibri"/><family val="2"/></font>'
    '<font><b/><sz val="14"/><color rgb="FF1F1F1F"/><name val="Calibri"/><family val="2"/></font>'
)
_FILLS: Final = ("FF243B53", "FFFFE8A3", "FFD6E4F0", "FFF7C6C0")
_LOOKS: Final = {
    # font, fill
    Look.PLAIN: (0, 0),
    Look.HEAD: (1, 2),
    Look.CHECK: (0, 3),
    Look.BLANK: (0, 4),
    Look.MISSING: (2, 0),
    Look.FAILED: (0, 5),
    Look.TITLE: (3, 0),
}


def _styles() -> str:
    solid = "".join(
        f'<fill><patternFill patternType="solid"><fgColor rgb="{c}"/><bgColor indexed="64"/>'
        "</patternFill></fill>"
        for c in _FILLS
    )
    line = '<{0} style="thin"><color rgb="FFD0D0D0"/></{0}>'
    border = "".join(line.format(side) for side in ("left", "right", "top", "bottom"))
    cells = []
    for look in Look:
        font, fill = _LOOKS[look]
        edge = 0 if look is Look.TITLE else 1
        cells += [
            f'<xf {_FORMATS[form]} fontId="{font}" fillId="{fill}" borderId="{edge}" xfId="0"'
            ' applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">'
            '<alignment vertical="top" wrapText="1"/></xf>'
            for form in _Format
        ]
    return (
        f'<styleSheet xmlns="{_MAIN}">'
        '<numFmts count="1"><numFmt numFmtId="164" formatCode="d\\ mmm\\ yyyy"/></numFmts>'
        f'<fonts count="4">{_FONTS}</fonts>'
        f'<fills count="{2 + len(_FILLS)}"><fill><patternFill patternType="none"/></fill>'
        f'<fill><patternFill patternType="gray125"/></fill>{solid}</fills>'
        '<borders count="2"><border><left/><right/><top/><bottom/><diagonal/></border>'
        f"<border>{border}<diagonal/></border></borders>"
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>'
        "</cellStyleXfs>"
        f'<cellXfs count="{len(cells)}">{"".join(cells)}</cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        "</styleSheet>"
    )


def _sheet(sheet: Sheet) -> tuple[str, list[str]]:
    """Return the page and the addresses outside the workbook that it links to."""
    if len(sheet.rows) > MOST_ROWS:
        raise ValueError(f"the sheet {sheet.name!r} has more rows than Excel allows")
    rows: list[str] = []
    links: list[str] = []
    outside: list[str] = []
    for r, row in enumerate(sheet.rows, 1):
        cells = []
        for c, item in enumerate(row):
            place = f"{_letters(c)}{r}"
            cells.append(_item(place, item))
            if item.link is None or len(links) >= MOST_LINKS:
                continue
            tip = f' tooltip="{_attribute(_clip(item.link.tip))}"' if item.link.tip else ""
            if item.link.outside:
                outside.append(item.link.target)
                links.append(f'<hyperlink ref="{place}" r:id="rId{len(outside)}"{tip}/>')
            else:
                target = _attribute(item.link.target)
                links.append(f'<hyperlink ref="{place}" location="{target}"{tip}/>')
        rows.append(f'<row r="{r}">{"".join(cells)}</row>')
    widths = "".join(
        f'<col min="{n}" max="{n}" width="{width}" customWidth="1"/>'
        for n, width in enumerate(sheet.widths, 1)
    )
    last = f"{_letters(max((len(row) for row in sheet.rows), default=1) - 1)}{len(sheet.rows) or 1}"
    filtered = ""
    if sheet.filtered and sheet.rows:
        corner = f"{_letters(len(sheet.rows[sheet.notes]) - 1)}{len(sheet.rows)}"
        filtered = f'<autoFilter ref="A{sheet.notes + 1}:{corner}"/>'
    return (
        f'<worksheet xmlns="{_MAIN}" xmlns:r="{_OFFICE}"><dimension ref="A1:{last}"/>'
        f'<sheetViews><sheetView workbookViewId="0">{_frozen(*sheet.frozen)}'
        "</sheetView></sheetViews>"
        f'<sheetFormatPr defaultRowHeight="15"/><cols>{widths}</cols>'
        f"<sheetData>{''.join(rows)}</sheetData>{filtered}{_merged(sheet)}"
        f"{f'<hyperlinks>{"".join(links)}</hyperlinks>' if links else ''}"
        '<pageMargins left="0.4" right="0.4" top="0.5" bottom="0.5" header="0.3" footer="0.3"/>'
        '<pageSetup orientation="landscape" fitToHeight="0"/></worksheet>'
    ), outside


def _merged(sheet: Sheet) -> str:
    if not sheet.notes:
        return ""
    last = _letters(len(sheet.widths) - 1)
    lines = "".join(f'<mergeCell ref="A{n}:{last}{n}"/>' for n in range(1, sheet.notes + 1))
    return f'<mergeCells count="{sheet.notes}">{lines}</mergeCells>'


def _frozen(rows: int, columns: int) -> str:
    if not rows and not columns:
        return ""
    pane = {(True, True): "bottomRight", (True, False): "bottomLeft", (False, True): "topRight"}[
        bool(rows), bool(columns)
    ]
    across = f' xSplit="{columns}"' if columns else ""
    down = f' ySplit="{rows}"' if rows else ""
    corner = f"{_letters(columns)}{rows + 1}"
    return f'<pane{across}{down} topLeftCell="{corner}" activePane="{pane}" state="frozen"/>'


def _item(place: str, item: Item) -> str:
    value = item.value
    if value is None or value == "":
        return f'<c r="{place}" s="{_style(item.look, _Format.TEXT)}"/>'
    formula = f"<f>{_text(item.formula)}</f>" if item.formula else ""
    if isinstance(value, date):
        if value >= _FIRST_DAY:
            days = (value - _DAY_ZERO).days
            return f'<c r="{place}" s="{_style(item.look, _Format.DAY)}">{formula}<v>{days}</v></c>'
        value = value.isoformat()
    elif isinstance(value, int):
        return f'<c r="{place}" s="{_style(item.look, _Format.COUNT)}">{formula}<v>{value}</v></c>'
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("a workbook number must be finite")
        # normalize() rounds in the active decimal context. Count the original digits.
        digits = value.as_tuple().digits
        if not any(digits[_DIGITS:]) and abs(value.adjusted()) < 300:
            style = _style(item.look, _Format.NUMBER)
            return f'<c r="{place}" s="{style}">{formula}<v>{value:f}</v></c>'
        value = str(value) if abs(value.adjusted()) >= _MOST_TEXT else f"{value:,f}"
    form = _Format.TYPED if starts_like_formula(value) else _Format.TEXT
    return (
        f'<c r="{place}" s="{_style(item.look, form)}" t="inlineStr">'
        f'<is><t xml:space="preserve">{_text(clean(value))}</t></is></c>'
    )


def _style(look: Look, form: _Format) -> int:
    return look * len(_Format) + form


def _letters(column: int) -> str:
    name = ""
    column += 1
    while column:
        column, rest = divmod(column - 1, 26)
        name = chr(65 + rest) + name
    return name


def _text(value: str) -> str:
    # "_x000D_" in a cell means a line end, so a literal one is written as "_x005F_x000D_".
    value = _ESCAPED.sub("_x005F_", _NOT_XML.sub("\ufffd", value))
    return (
        value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\r", "&#13;")
    )


def _attribute(value: str) -> str:
    value = _NOT_XML.sub("\ufffd", value).replace("&", "&amp;").replace("<", "&lt;")
    return (
        value.replace(">", "&gt;").replace('"', "&quot;").replace("\n", "&#10;").replace("\t", " ")
    )


def _clip(text: str) -> str:
    return text if len(text) <= _MOST_TIP else text[: _MOST_TIP - 1] + "\u2026"


def file_address(path: str) -> str:
    """Return a relative path as a link target. No part of it can be read as a web address."""
    return "/".join(quote(part, safe="", errors="surrogateescape") for part in path.split("/"))


__all__ = [
    "MOST_LINKS",
    "Item",
    "Link",
    "Look",
    "Sheet",
    "clean",
    "file_address",
    "starts_like_formula",
    "write_workbook",
]
