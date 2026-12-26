"""Read bare figures in tables whose currency or scale stands somewhere else.

A payment table often prints the currency once: beside the first figure of a column, in the
heading of the column ("Total ($)"), or in the caption ("in thousands of dollars"). The figures
below it are then plain numbers. This module finds such tables line by line and says which plain
numbers are money, in which currency, and at what scale.

A plain number is only called money when the table itself supports it. Columns that hold
percentages, years, quantities or item numbers are left alone.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import chain
from typing import TYPE_CHECKING

from .columns import column_tables
from .layout import (
    CODES,
    HEADING_UNIT,
    LONGEST_LINE,
    NOT_MONEY,
    NUMBER,
    SCALE_WORDS,
    SENTENCE,
    UNIT,
    Cell,
    heading_unit,
    scale_of,
)
from .loose import Currency, line_runs, stacked_tables

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["Cell", "table_cells"]

_SPACED = r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+"  # "127 197 491", where a bar marks the columns
_NOTHING = r"(?:N/A|NA|nil|none|TBD|TBC|not[ \t]+applicable)\b"
_CELL = re.compile(
    rf"(?:\+[ \t]*)?(?P<sign>{UNIT})?[ \t]*(?P<open>\()?(?P<sign2>{UNIT})?[ \t]*"
    rf"(?:(?P<number>{NUMBER})(?![\w,.]*\w)|(?P<dash>[-\u2013\u2014]+(?!\w)|{_NOTHING}))\)?"
    r"[ \t]*(?P<percent>%)?"
    r"[*\u2020\u2021]*(?=\s|\||$)",
    re.IGNORECASE,
)
_SPACED_CELL = re.compile(rf"(?P<number>{_SPACED})(?=[ \t]*(?:\||$))")
_LAST_CELL_END = re.compile(
    rf"(?:[\d)%\-\u2013\u2014*\u2020\u2021|]|{_NOTHING})[ \t|]*$", re.IGNORECASE
)
_YEAR = re.compile(r"(?:19|20)\d\d$")
_REFERENCE = re.compile(
    r"(?:\b(?:section|clause|paragraph|schedule|article|annex|page|exhibit)|§)$", re.IGNORECASE
)
_GROUPED = re.compile(r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+$|\d{1,3}(?:,\d{3})+(?:\.\d+)?$|\d+\.\d\d$")
_DOLLAR = re.compile(r"(?:US|HK|[CAS])?\$")
_SIGNS = (*"£€¥₹", "USD", "GBP", "EUR", "JPY", "CAD", "AUD", "CHF", "RMB", "INR")
_RATE_AFTER = re.compile(
    r"(?<=\d)[ \t]+(?:per|each|an?|/|p\.a\.|pcm)\b[^\d|]{0,30}$", re.IGNORECASE
)
_DECLARED = re.compile(
    rf"\b(?:prices|fees|charges|amounts|sums|figures|payments|rates|costs|rents|values)\b"
    rf"[^.]{{0,80}}\b(?:in|are)[ \t]+"
    rf"(?:US[ \t]+|U\.S\.[ \t]+)?(?P<unit>{UNIT}|dollars|pounds|euros?)",
    re.IGNORECASE,
)
_GOES_ON = re.compile(
    r"\b(?:the|in|of|by|for|from|since|until|during|january|february|march|april|may|june|july|"
    r"august|september|october|november|december)$|\b[A-Z][a-z]{2,8} \d{1,2},$",
    re.IGNORECASE,
)
_MOST_ROWS = 400
_HEADING_LINES = 10
_SHORT_LINE = 40  # a line between rows, such as "Later payments"


@dataclass(slots=True)
class _Figure:
    start: int
    end: int
    text: str
    sign: str | None
    percent: bool
    after_sign: int  # where the figure starts, past any sign


@dataclass(slots=True)
class _Row:
    start: int
    label: str
    figures: list[_Figure] = field(default_factory=list)
    rate: bool = False  # "£45 per hour"


def table_cells(text: str) -> Iterator[Cell]:
    """Yield the figures that a table shows to be money, in order."""
    only = _only_currency(text)
    tables = list(column_tables(text, only)) if "|" in text or "\t" in text else []
    if len(tables) == 1 and tables[0][:2] == (0, len(text)):
        yield from tables[0][2]
        return
    if tables or only:
        starts = [start for start, _, _ in tables]
        tables += [
            found for found in stacked_tables(text, only) if not _inside(tables, starts, found[0])
        ]
        tables.sort(key=lambda table: table[0])
    starts = [start for start, _, _ in tables]
    cells = {cell.start: cell for _, _, own in tables for cell in own}
    for cell in chain(_by_line(text), line_runs(text, only)):
        if not _inside(tables, starts, cell.start):
            cells.setdefault(cell.start, cell)
    yield from (cells[start] for start in sorted(cells))


def _inside(tables: list[tuple[int, int, list[Cell]]], starts: list[int], at: int) -> bool:
    k = bisect_right(starts, at) - 1
    return k >= 0 and at < tables[k][1]


def _is_word(code: str, text: str) -> bool:
    return bool(re.search(rf"\b{code}\b", text))


def _only_currency(text: str) -> Currency | None:
    """Return the currency of the document when it uses just one."""
    signs = [sign for sign in _SIGNS if sign in text]
    codes = {CODES[sign.lower()] for sign in signs if not sign.isalpha() or _is_word(sign, text)}
    # Look back from each "$": much quicker than looking for all the signs at once.
    before = {text[max(0, m.start() - 2) : m.end()] for m in re.finditer(r"\$", text)}
    codes |= {CODES[m[0].lower()] for sign in before if (m := _DOLLAR.search(sign))}
    if codes == {None, "USD"}:
        codes = {"USD"}
    return Currency(codes.pop()) if len(codes) == 1 else None


def _by_line(text: str) -> Iterator[Cell]:
    rows: list[_Row] = []
    heading: list[str] = []
    blank = 0
    at = 0
    for line in text.splitlines(keepends=True):
        begin, at = at, at + len(line)
        if not line.strip():
            blank += 1
            continue
        row = _row(line, begin)
        if not row and rows and blank <= 1 and _divides(line):
            blank = 0
            continue
        if row and (blank <= 1 or not rows) and len(rows) < _MOST_ROWS:
            rows.append(row)
        else:
            if rows:
                yield from _read(rows, heading)
                heading = []
                rows = []
            if row:
                rows = [row]
            else:
                # A full stop ends a sentence, and what a sentence says is not a heading.
                words = line.strip()
                stated = _DECLARED.search(words)
                if words[-1] != ".":
                    heading = [*heading[1 - _HEADING_LINES :], words]
                else:  # but "Fees are in US dollars." holds for the table below it
                    heading = [f"in {stated['unit']} ."] if stated else []
        blank = 0
    if rows:
        yield from _read(rows, heading)


def _divides(line: str) -> bool:
    """Tell a line that only splits a table into groups from one that ends it."""
    words = line.strip()
    return (
        len(words) <= _SHORT_LINE
        and words[-1] not in ".:;,"
        and not SENTENCE.search(words)
        and not HEADING_UNIT.search(words)
        and not SCALE_WORDS.search(words)
    )


def _row(line: str, begin: int) -> _Row | None:
    """Return a line that is a short label and then only figures."""
    line, rate = _RATE_AFTER.subn("", line.rstrip())
    if len(line) > LONGEST_LINE or not _LAST_CELL_END.search(line):
        return None
    figures: list[_Figure] = []
    label_end = 0
    at = 0
    while at < len(line):
        if line[at] in " \t|":
            at += 1
            continue
        spaced = _SPACED_CELL.match(line, at) if line[:at].rstrip(" ").endswith("|") else None
        if spaced:
            start, end = begin + at, begin + spaced.end()
            figures.append(_Figure(start, end, spaced["number"], None, False, start))
            at = spaced.end()
            continue
        found = _CELL.match(line, at)
        if found and found.end() > at:
            start = found.start("number") if found["number"] else found.start("dash")
            figures.append(
                _Figure(
                    begin + at,
                    begin + (found.end("number") if found["number"] else found.end("dash")),
                    found["number"] or "-",
                    found["sign"] or found["sign2"],
                    bool(found["percent"]),
                    begin + start,
                )
            )
            at = found.end()
            continue
        figures.clear()  # a word: everything so far belongs to the label
        while at < len(line) and line[at] not in " \t|":
            at += 1
        label_end = at
    # A year at the start is what the row is about, as in "2026 $5,000".
    while len(figures) > 1 and _YEAR.match(figures[0].text) and not figures[0].sign:
        label_end = figures.pop(0).end - begin
    label = line[:label_end].strip()
    if not any(f.text != "-" for f in figures) or SENTENCE.search(label):
        return None
    if len(figures) == 1 and not figures[0].sign and _REFERENCE.search(label):
        return None  # "See section 12" just above the first price
    lone_year = len(figures) == 1 and _YEAR.match(figures[0].text) and not figures[0].sign
    if lone_year and (not label or _GOES_ON.search(label)):
        return None  # "October 2015", or "a report for the 2015"
    return _Row(begin, label, figures, bool(rate))


def _read(rows: list[_Row], heading: list[str]) -> Iterator[Cell]:
    caption = " ".join(heading)
    if len(caption) > LONGEST_LINE and heading:
        caption = heading[-1][-LONGEST_LINE:]
    scale = scale_of(caption)
    signs = {f.sign.lower() for row in rows for f in row.figures if f.sign}
    if len(signs) == 1:
        yield from _by_example(rows, signs.pop(), scale)
    elif not signs:
        yield from _by_heading(rows, heading, scale)


def _by_example(rows: list[_Row], sign: str, scale: int) -> Iterator[Cell]:
    """Use the rows that print the currency to say which columns of the others are money."""
    if len(rows) < 2:
        return
    code = CODES.get(sign)
    shapes: dict[int, set[int]] = {}
    rates = all(row.rate for row in rows if any(f.sign for f in row.figures))
    pure = 0  # the most columns seen in a row that is money from side to side
    for row in rows:
        signed = {k for k, f in enumerate(reversed(row.figures)) if f.sign}
        if not signed:
            continue
        shapes.setdefault(len(row.figures), set()).update(signed)
        if all(
            f.sign or f.text == "-" or _is_note(row.figures, k) for k, f in enumerate(row.figures)
        ):
            pure = max(pure, len(signed))
    for row in rows:
        size = len(row.figures)
        columns = shapes.get(size)
        if columns is None and pure and len(_without_notes(row.figures)) <= pure:
            columns = {
                k for k, f in enumerate(reversed(row.figures)) if f in _without_notes(row.figures)
            }
        if rates and not row.rate:
            columns = None
        for k, figure in enumerate(row.figures):
            if figure.sign:
                if scale:
                    yield Cell(figure.start, figure.end, None, code, scale)
            elif columns and size - 1 - k in columns:
                cell = _cell(figure, code, scale)
                if cell:
                    yield cell


def _is_note(figures: list[_Figure], k: int) -> bool:
    """Tell a footnote mark, the "1" of "$3,150 1 $2,400", from a figure."""
    here = figures[k]
    return (
        bool(k)
        and not here.sign
        and len(here.text) == 1
        and bool(figures[k - 1].sign or _GROUPED.match(figures[k - 1].text))
    )


def _without_notes(figures: list[_Figure]) -> list[_Figure]:
    return [f for k, f in enumerate(figures) if not _is_note(figures, k)]


def _marks(line: str) -> list[re.Match[str]]:
    """Return the currencies a heading names. "In cents" may be about one column of several."""
    return [mark for mark in HEADING_UNIT.finditer(line) if not mark["minor"]]


def _by_heading(rows: list[_Row], heading: list[str], scale: int) -> Iterator[Cell]:
    """Use a currency in the heading or the caption when no figure has its own."""
    lines = list(heading)
    while len(lines) > 1 and _divides(lines[-1]):
        lines.pop()  # "First payment", over the first group of rows
    marks: list[re.Match[str]] = []
    columns = 0
    for line in reversed(lines):
        marks = [] if SENTENCE.search(line) else _marks(line)
        if marks:
            at_end = line is lines[-1] and not line[marks[-1].end() :].strip(" |)")
            columns = len(marks) if at_end else 0
            break
    if not marks:
        return
    kinds = ["percent" if m["share"] else "money" for m in marks]
    codes = {CODES.get(heading_unit(m)) for m in marks if not m["share"]}
    if len(codes) > 1 or (not codes and not columns):
        return
    code = next(iter(codes), None)
    mixed = bool(NOT_MONEY.search(" ".join(heading)))
    for row in rows:
        size = len(row.figures)
        for k, figure in enumerate(row.figures):
            form = None
            if columns and size >= columns and k >= size - columns:
                form = kinds[k - size + columns]
            elif codes and (_GROUPED.match(figure.text) or (scale and not mixed)):
                form = "money"
            cell = _cell(figure, code, scale, form) if form else None
            if cell:
                yield cell


def _cell(figure: _Figure, code: str | None, scale: int, form: str = "money") -> Cell | None:
    if figure.percent or len(figure.text) == 1:  # "Year 1", or a dash
        return None
    value = Decimal(re.sub(r"[,\s]", "", figure.text))
    if form == "percent":
        return Cell(figure.after_sign, figure.end, value, None, 0, form)
    return Cell(figure.after_sign, figure.end, value.scaleb(scale), code, scale)
