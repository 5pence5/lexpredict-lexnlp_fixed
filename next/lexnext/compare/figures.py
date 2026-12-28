"""Signs, grouping and units that affect the value of a figure in a comparison."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal, localcontext
from operator import attrgetter

from lexnext import MoneyValue, PercentValue
from lexnext.extractors.money.layout import (
    CODES,
    HEADING_UNIT,
    LONGEST_LINE,
    NOT_MONEY,
    PRICED,
    SENTENCE,
    UNIT,
    heading_unit,
    scale_of,
)

DIGITS = (
    r"(?:\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?|\d{1,3}(?:[ \u00a0]\d{3}){2,}"
    r"|\d{1,3}(?:,\d{2,3})+(?:\.\d+)?"
    r"|\d+,\d{1,2}(?![\d,])|\d+(?:\.\d+)?|(?<![\d.])\.\d+)"
)
# A currency next to a single group of three makes "1 000" a price. In
# plain prose those could be separate figures or part of a numbered list.
GROUPED_PRICE = (
    r"\d{1,3}(?:\.\d{3})+,\d{1,2}(?!\d)"
    r"|\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d++)?(?!\d)"
)
_NEGATIVE = re.compile(r"(?<![\w\u2010\u2011-])negative[ \u00a0\u202f]+\Z", re.IGNORECASE)


def digits(raw: str) -> Decimal:
    """Read digits with the punctuation used in prices."""
    raw = re.sub(r"\s", "", raw)
    if raw.count(".") > 1 or 0 <= raw.find(".") < raw.rfind(","):
        raw = raw.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d+,\d{1,2}", raw):
        raw = raw.replace(",", ".")
    return Decimal(raw.replace(",", ""))


def signed_start(text: str, start: int, at: int) -> int:
    """Include a written or attached minus, leaving the dash in $10-$20 as a separator."""
    if negative := _NEGATIVE.search(text, max(start, at - 24), at):
        return negative.start()
    if at <= start or text[at - 1] not in "-\u2212":
        return at
    i = at - 2
    if i >= start and text[i].isalnum():
        return at
    # A tab ends the previous cell, even when it ends in a number.
    while i >= start and text[i] in " \u00a0\u202f":
        i -= 1
    return at if i >= start and (text[i].isdigit() or text[i] in "%)]") else at - 1


@dataclass(frozen=True, slots=True)
class Figure:
    """A complete table cell, including any accounting parentheses."""

    start: int
    end: int
    value: MoneyValue | PercentValue
    negative: bool


# Require the whole cell. Neither "ten (10)" nor "see Section (10)" is a loss.
_CELL = re.compile(
    r"(?P<amount>(?P<open>\(\s*)?(?:(?P<minus>[-\u2212]|negative\s+)|\+)?"
    rf"(?:(?P<unit>{UNIT})\s*(?P<inner>\(\s*)?(?:(?P<after>[-\u2212])|\+)?)?"
    rf"(?P<digits>{GROUPED_PRICE}|{DIGITS})(?(unit)|(?:\s*(?P<suffix>{UNIT}|%))?)"
    r"(?(inner)\s*\))(?(open)\s*\)))(?:\s*[*\u2020\u2021]+)?",
    re.IGNORECASE,
)
_RULE = re.compile(r"[\s|:=+\u2013\u2014-]+$")
type _Row = list[tuple[int, str]]


def _tables(text: str) -> Iterator[list[_Row]]:
    """Group consecutive rows of the same width, including Markdown and Word tables."""
    rows: list[_Row] = []
    previous = ""
    at = 0
    for line in text.splitlines(keepends=True):
        start, at = at, at + len(line)
        words = line.rstrip("\r\n")
        if not words.strip():
            continue
        mark = "|" if "|" in words else "\t" if "\t" in words else ""
        row: _Row = []
        if mark and len(line) <= LONGEST_LINE:
            if _RULE.fullmatch(words):
                continue
            if mark == "|":
                if words.lstrip().startswith("|"):
                    start += words.index("|") + 1
                    words = words[words.index("|") + 1 :]
                words = words.rstrip().removesuffix("|")
            for field in words.split(mark):
                row.append((start + len(field) - len(field.lstrip()), field.strip()))
                start += len(field) + 1
        # Two adjacent tables may have the same number of columns but different currencies.
        header = not any(_CELL.fullmatch(s) for _, s in row) and any(
            HEADING_UNIT.search(s) or NOT_MONEY.search(s) or PRICED.search(s) for _, s in row
        )
        if rows and (header or mark != previous or len(row) != len(rows[0])):
            if len(rows) >= 2:
                yield rows
            rows = []
        if len(row) >= 2:
            rows.append(row)
            previous = mark
    if len(rows) >= 2:
        yield rows


def _column(cells: tuple[tuple[int, str], ...], caption: str = "") -> Iterator[Figure]:
    heading = cells[0][1] if not _CELL.fullmatch(cells[0][1]) else caption
    unit = HEADING_UNIT.search(heading)
    rate = re.search(r"(?<!\S)%$", heading)
    matches = [(start, m) for start, words in cells if (m := _CELL.fullmatch(words))]
    # A tab after a list label does not make the following prose a price column.
    if SENTENCE.search(heading):
        return
    if not (unit or rate) and len(matches) < 2 and (len(cells) != 2 or not PRICED.search(heading)):
        return
    signs = {(m["unit"] or m["suffix"]).lower() for _, m in matches if m["unit"] or m["suffix"]}
    if unit:
        name = "%" if unit["share"] else heading_unit(unit)
    elif rate:
        name = "%"
    elif len(signs) == 1 and not NOT_MONEY.search(heading):
        name = next(iter(signs))
    else:
        name = ""
    scale = scale_of(heading)
    for start, m in matches:
        printed = (m["unit"] or m["suffix"] or "").lower()
        if not printed and not name:
            continue
        end = start + m.end("amount")
        n = digits(m["digits"])
        negative = bool(m["minus"] or m["after"] or m["inner"] or m["open"])
        if negative:
            n = n.copy_negate()
        if (printed or name) == "%":
            yield Figure(start, end, PercentValue(n), negative)
            continue
        code = CODES.get(printed or name)
        if printed == "$" and CODES.get(name) in {"USD", "CAD", "AUD", "HKD", "SGD"}:
            code = CODES[name]
        if scale:
            with localcontext(prec=len(m["digits"])):
                n = n.scaleb(scale)
        yield Figure(start, end, MoneyValue(n, code), negative)


def _figures(text: str, rows: list[_Row]) -> Iterator[Figure]:
    # "Fee (GBP) | 12 | (20)" names a unit on each row rather than over a column.
    if all(
        HEADING_UNIT.search(row[0][1]) and all(_CELL.fullmatch(s) for _, s in row[1:])
        for row in rows
    ):
        for row in rows:
            yield from _column(tuple(row))
        return
    caption = ""
    if len(rows[0]) == 2 and not _CELL.fullmatch(rows[0][0][1]):
        # A single price column may have its unit just above the first pair of cells.
        end = text.rfind("\n", 0, rows[0][0][0])
        if end > 0:
            line = text[text.rfind("\n", 0, end) + 1 : end].strip()
            if len(line) <= LONGEST_LINE and PRICED.search(line) and HEADING_UNIT.search(line):
                caption = line
    for i, cells in enumerate(zip(*rows, strict=True)):
        yield from _column(cells, caption if i == 1 else "")


def table_figures(text: str) -> list[Figure]:
    """Identify prices and percentages before a Word reader's cell boundaries split the rows."""
    if "\t" not in text and "|" not in text:
        return []
    figures = [item for rows in _tables(text) for item in _figures(text, rows)]
    return sorted(figures, key=attrgetter("start"))
