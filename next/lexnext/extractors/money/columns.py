"""Read tables whose columns are marked by bars or tabs.

Here the columns are known, so each can be judged on its own: a price stays a price when the
column after it says "per day", and a quantity between two prices is left alone. Tables without
such marks are read line by line in :mod:`.tables`.

A column holds money when its heading names a currency, when one of its own figures has a
currency sign, or when its heading is a word such as "Price" and the lines above the table say
which currency is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from .layout import (
    CODES,
    FIGURE,
    HEADING_UNIT,
    LONGEST_LINE,
    NOT_MONEY,
    PRICED,
    UNIT,
    Cell,
    heading_unit,
    scale_of,
)
from .loose import Currency

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

__all__ = ["column_tables"]

_RULE = re.compile(r"[\s|:=+\u2013\u2014-]+$")  # "|---|---|"
_CURRENCY_ABOVE = re.compile(
    rf"\b(?:in|figures|prices|amounts)\b[^.\n]{{0,40}}?(?P<unit>{UNIT}|"
    r"\b(?:US[ \t]+|U\.S\.[ \t]+)?(?:dollars|pounds|euros?)\b)",
    re.IGNORECASE,
)
_LINES_ABOVE = 3
_MOST_COLUMNS = 40


@dataclass(frozen=True, slots=True)
class _Box:
    start: int
    text: str


def column_tables(text: str, only: Currency | None = None) -> Iterator[tuple[int, int, list[Cell]]]:
    """Yield each table that could be read by its columns: where it is, and its money."""
    rows: list[list[_Box]] = []
    above: list[str] = []
    mark = ""
    begin = at = 0
    for line in [*text.splitlines(keepends=True), ""]:
        start, at = at, at + len(line)
        words = line.strip()
        own = "|" if "|" in words else "\t" if "\t" in words else ""
        if rows and words and own == mark and len(line) <= LONGEST_LINE:
            rows.append(_boxes(line, start, mark))
            continue
        if rows:
            if not words and line:
                continue  # a blank line between two rows
            cells = _read(rows, above[-_LINES_ABOVE:], only)
            if cells:
                yield begin, start, cells
            rows, above = [], []
        if own and len(line) <= LONGEST_LINE:
            rows, begin, mark = [_boxes(line, start, own)], start, own
        elif words:
            above.append(words[-LONGEST_LINE:])


def _boxes(line: str, start: int, mark: str) -> list[_Box]:
    """Cut a line at its marks. A bar at either edge is a border, not a column."""
    body = line.rstrip("\r\n") if mark == "\t" else line.rstrip()
    if mark == "|":
        first = len(body) - len(body.lstrip())
        if body[first:].startswith("|"):
            start, body = start + first + 1, body[first + 1 :]
        body = body.removesuffix("|")
    boxes: list[_Box] = []
    for part in body.split(mark):
        boxes.append(_Box(start + len(part) - len(part.lstrip()), part.strip()))
        start += len(part) + 1
    return boxes


def _read(rows: list[list[_Box]], above: list[str], only: Currency | None) -> list[Cell]:
    rows = [row for row in rows if not all(_RULE.match(box.text) or not box.text for box in row)]
    sizes = [len(row) for row in rows]
    size = max(set(sizes), key=lambda n: (sizes.count(n), n), default=0)
    by_row = list(_unit_rows(rows))
    if by_row:
        return by_row
    if len(rows) < 2 or not 2 <= size <= _MOST_COLUMNS:
        return []
    rows = [row for row in rows if len(row) == size]
    if len(rows) < 2 or len(rows) * 5 < len(sizes) * 4:
        return []  # the lines do not agree on the columns
    has_heading = not any(FIGURE.match(box.text) for box in rows[0])
    headings = [box.text for box in rows[0]] if has_heading else [""] * size
    body = rows[1:] if has_heading else rows
    found: list[Cell] = []
    caption = " ".join(above)
    for k, heading in enumerate(headings):
        found.extend(_column([row[k] for row in body], heading, caption, only))
    return sorted(found, key=lambda cell: cell.start)


def _unit_rows(rows: list[list[_Box]]) -> Iterator[Cell]:
    """Read rows that name the currency themselves: "Fee (£) | 1,000 | 1,100"."""
    for label, *boxes in rows:
        unit = HEADING_UNIT.search(label.text)
        figures = [(box, FIGURE.match(box.text)) for box in boxes if box.text]
        if not unit or unit["share"] or not figures or not all(m for _, m in figures):
            continue
        code, scale = CODES.get(heading_unit(unit)), scale_of(label.text)
        for box, m in figures:
            if m and not m["sign"]:
                value = Decimal(m["number"].replace(",", "")).scaleb(scale)
                start, end = box.start + m.start("number"), box.start + m.end("number")
                yield Cell(start, end, value, code, scale)


def _column(
    boxes: Sequence[_Box], heading: str, caption: str, only: Currency | None
) -> Iterator[Cell]:
    unit = HEADING_UNIT.search(heading)
    if unit and unit["share"]:
        unit = None
    figures = [(box, m) for box in boxes if (m := FIGURE.match(box.text))]
    signs = {m["sign"].lower() for _, m in figures if m["sign"]}
    if unit:
        code = CODES.get(heading_unit(unit))
    elif len(signs) == 1 and not NOT_MONEY.search(heading):
        code = CODES.get(next(iter(signs)))
    elif not signs and PRICED.search(heading) and not NOT_MONEY.search(heading):
        stated = _CURRENCY_ABOVE.search(caption)
        if not stated and not only:
            return
        code = _named(stated["unit"]) if stated else only.code if only else None
    else:
        return
    scale = scale_of(heading) or scale_of(caption)
    for box, m in figures:
        start, end = box.start + m.start("number"), box.start + m.end("number")
        if m["sign"]:
            if scale:
                yield Cell(box.start + m.start("sign"), end, None, code, scale)
        elif unit or len(m["number"]) > 1:  # a lone digit may be a footnote
            value = Decimal(m["number"].replace(",", ""))
            yield Cell(start, end, value.scaleb(scale), code, scale)


def _named(unit: str) -> str | None:
    word = unit.lower()
    return "USD" if word.startswith(("us ", "u.s.")) else CODES.get(word)
