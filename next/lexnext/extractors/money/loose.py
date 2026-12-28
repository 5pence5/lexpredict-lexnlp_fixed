"""Read tables that have lost their shape.

Text taken from a PDF or a web page often keeps the cells of a table and loses its lines. The
cells then stand one below the other ("Item", "Price (£)", "Lamp", "45.00"), or all on one line.
This module finds the columns again by counting: when every third cell is a figure, the table had
three columns. It also reads figures that borrow the currency of the amount before them.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from .digits import LONGEST_NUMBER, read_digits
from .layout import (
    CODES,
    FIGURE,
    HEADING_UNIT,
    NOT_MONEY,
    PRICED,
    SENTENCE,
    UNIT,
    Cell,
    Figure,
    figure_pattern,
    heading_unit,
    scale_of,
)

__all__ = ["Currency", "line_runs", "stacked_tables"]

_LONGEST_CELL = 60
_MOST_COLUMNS = 8
_MOST_CELLS = 2000
_LARGE = re.compile(rf"{UNIT}|\d,\d{{3}}|\d\.\d\d(?!\d)", re.IGNORECASE)
_DASH = re.compile(r"(?:[-\u2013\u2014]+|n/?a|nil|none|tb[cd])$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Currency:
    """The one currency that a document uses. ``code`` is ``None`` for a bare "$"."""

    code: str | None


@dataclass(frozen=True, slots=True)
class _Line:
    start: int
    text: str


# ------------------------------------------------------------------------- cells below each other


def stacked_tables(text: str, only: Currency | None) -> Iterator[tuple[int, int, list[Cell]]]:
    """Yield each table whose cells stand on lines of their own: where it is, and its money."""
    run: list[_Line] = []
    at = 0
    for line in [*text.splitlines(keepends=True), "."]:
        start, at = at, at + len(line)
        words = line.strip()
        if not words:
            continue
        ends = len(words) > _LONGEST_CELL or words[-1] in ".;" or bool(SENTENCE.search(words))
        if not ends and len(run) < _MOST_CELLS:
            run.append(_Line(start + len(line) - len(line.lstrip()), words))
            continue
        yield from _stacked(run, only)
        run = []


def _stacked(run: list[_Line], only: Currency | None) -> Iterator[tuple[int, int, list[Cell]]]:
    figures = [FIGURE.match(line.text) for line in run]
    if sum(m is not None for m in figures) < 2:
        return
    i = 0
    while i < len(run):
        grid = _captioned(run, figures, i)
        if grid:
            end, inside = grid
            yield run[i].start, run[end - 1].start + len(run[end - 1].text), inside
            i = end
            continue
        priced = None if figures[i] else _money_heading(run[i].text, only)
        best = _best_shape(run, figures, i) if priced else None
        if best is None:
            i += 1
            continue
        first, size, rows = best
        body = first + size
        cells: list[Cell] = []
        columns = {
            k: _money_heading(run[first + k].text, only)
            for k in range(size)
            if _is_amounts(run, first, size, rows, k)
        }
        if any(heading and heading[1] for heading in columns.values()) and any(
            found and found["sign"] and not columns.get((place - body) % size)
            for place, found in enumerate(figures[body : body + size * rows], body)
        ):
            i += 1  # "(£'000)" would be about only some of the signed figures: the wrong shape
            continue
        for place in range(body, body + size * rows):
            found = figures[place]
            heading = columns.get((place - first) % size)
            if not found:
                continue
            start = run[place].start
            if heading and (cell := Figure.read(start, found).cell(*heading)):
                cells.append(cell)
        i = body + size * rows
        yield run[first].start, run[i - 1].start + len(run[i - 1].text), cells


_CAPTION = re.compile(
    rf"\(?(?:all figures |amounts )?(?:in )?(?:{UNIT})[ \t]*[a-z'\u20190]*\)?$", re.I
)
_YEAR = re.compile(r"(?:19|20)\d\d(?:[-/\u2013](?:\d\d|\d{4}))?$")


def _captioned(
    run: list[_Line], figures: Sequence[re.Match[str] | None], i: int
) -> tuple[int, list[Cell]] | None:
    """Read a table under the one line "($ million)", with a year or "Total" over each column.

    Return the line after the table, and its money. Every row is a name and as many figures as
    there are headings.
    """
    unit = HEADING_UNIT.search(run[i].text)
    if not unit or unit["share"] or not _CAPTION.match(run[i].text):
        return None
    body = i + 1
    while body < len(run) and (figures[body] is None or _YEAR.match(run[body].text)):
        body += 1
    body -= 1  # the name of the first row
    if body <= i or body >= len(run) or _YEAR.match(run[body].text):
        return None
    headings = [line.text for line in run[i + 1 : body]]
    code, scale = CODES.get(heading_unit(unit)), scale_of(run[i].text)
    for size in (len(headings), len(headings) - 1):  # the names may have a heading too
        if not 1 < size <= _MOST_COLUMNS or any(NOT_MONEY.search(h) for h in headings[-size:]):
            continue
        cells: list[Cell] = []
        place = body
        while place + size < len(run) and figures[place] is None:
            row = range(place + 1, place + size + 1)
            if any(figures[k] is None and not _DASH.match(run[k].text) for k in row):
                break
            for k in row:
                found = figures[k]
                if found and (cell := Figure.read(run[k].start, found).cell(code, scale)):
                    cells.append(cell)
            place += size + 1
        if place >= body + 2 * (size + 1):
            return place, cells
    return None


def _money_heading(words: str, only: Currency | None) -> tuple[str | None, int] | None:
    """Return the currency and the scale that a column with this heading has."""
    unit = HEADING_UNIT.search(words)
    if unit and not unit["share"]:
        return CODES.get(heading_unit(unit)), scale_of(words)
    if only and not unit and PRICED.search(words) and not NOT_MONEY.search(words):
        return only.code, scale_of(words)
    return None


def _names_money(words: str) -> bool:
    unit = HEADING_UNIT.search(words)
    return bool(unit and not unit["share"])


def _is_amounts(run: list[_Line], first: int, size: int, rows: int, k: int) -> bool:
    """Tell a column of small bare numbers, if a column beside it holds the larger figures."""

    def large(column: int) -> bool:
        places = range(first + size + column, first + size * (rows + 1), size)
        return any(_LARGE.search(run[place].text) for place in places)

    if large(k):
        return True
    named = HEADING_UNIT.search(run[first + k].text)
    return bool(named) and not any(
        large(j) for j in range(size) if not NOT_MONEY.search(run[first + j].text)
    )


def _best_shape(
    run: list[_Line], figures: Sequence[re.Match[str] | None], i: int
) -> tuple[int, int, int] | None:
    """Return where the headings start, how many there are, and how many rows follow."""
    best: tuple[int, int, int] | None = None
    most = 0
    for size in range(2, _MOST_COLUMNS + 1):
        for first in range(max(0, i - size + 1), i + 1):
            body = first + size
            if first and _names_money(run[first - 1].text):
                continue  # the row of headings starts further up
            if any(figures[k] for k in range(first, min(body, len(run)))):
                continue
            rows = _rows(run, figures, body, size, i - first)
            # Two rows of a two-column table also look like one row of four columns.
            doubled = best is not None and size > best[1] and size % best[1] == 0
            if rows >= 2 and rows * size >= most + doubled:
                best, most = (first, size, rows), rows * size
    return best


def _rows(
    run: list[_Line], figures: Sequence[re.Match[str] | None], body: int, size: int, money: int
) -> int:
    """Count the rows that agree: figures and words stand where they do in the first row."""

    def shape(place: int) -> list[bool | None]:
        return [
            None if _DASH.match(run[k].text) else figures[k] is not None
            for k in range(place, place + size)
        ]

    if body + size > len(run):
        return 0
    first = shape(body)
    if not first[money]:
        return 0
    rows = 0
    for place in range(body, len(run) - size + 1, size):
        same = all(
            a is None or b is None or a == b for a, b in zip(first, shape(place), strict=True)
        )
        if not same:
            break
        rows += 1
    return rows


# --------------------------------------------------------------------------- figures on one line

_BIG = r"\d{1,3}(?:,\d{3})+(?:\.\d\d)?|\d+\.\d\d"
_PLAIN = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_END = r"(?![\w%/]|[.,]\d)"
_LABEL = r"[A-Z][A-Za-z&/'\u2019-]*(?:[ \t]+(?:[A-Za-z&/'\u2019-]+|\d{1,2}(?=[ \t]))){0,5}"
_GROUP = re.compile(rf"[ \t]*(?P<label>{_LABEL}):?(?P<figures>(?:[ \t]+(?:{_PLAIN}){_END})+)")
_NUMBER = re.compile(rf"(?:{_PLAIN}){_END}")
_SIGNED = re.compile(rf"(?P<sign>{UNIT})[ \t]?(?:{_BIG}){_END}")
_BRACKET = re.compile(r"\((?=[^()\n]{1,30}\))")
_LABELLED = re.compile(rf"[ \t]+(?P<label>{_LABEL}):?[ \t]+(?P<number>{_BIG}){_END}")
_NEXT_LISTED = re.compile(rf",[ \t]+(?P<number>{_BIG})(?![\w%/]|\.\d)")
_LAST_LISTED = re.compile(
    rf",?[ \t]+(?:and|or)[ \t]+(?P<number>{_BIG}){_END}"
    r"(?=[ \t]*(?:[.,;)]|$)|[ \t]+(?:respectively|in|on|at|for|per|to|by)\b)",
    re.MULTILINE,
)
_CENTS = re.compile(rf",\d{{3}}\.\d\d{_END}")
_GROUPS_BEFORE = re.compile(r"(?<![\w.,$£€-])\d{1,3}(?:,\d{3})*$")
_MEASURE = re.compile(
    r"\s*(?:shares?|units?|sq|square|acres?|hectares?|feet|metres?|meters?|miles?|km|hours?|"
    r"kg|lbs?|tons?|tonnes?|barrels?|bbl|gallons?|litres?|liters?|ha|[kMG]Wh?)\b",
    re.IGNORECASE,
)


# "covering 1,250.00 acres, or 900.00 net", or "PhP 1,250.00" in a currency we do not know
_OTHER = re.compile(
    r"\b(?:acres?|hectares?|ha|shares?|feet|metres?|meters?|tons?|tonnes?|barrels?)\b"
    r"|(?:\b(?-i:[A-Z][A-Za-z]{1,2})\.?)[ \t]*$",
    re.IGNORECASE,
)
_AFTER = "per|in|for|and|or|on|to|plus|by|at|is|are|was|as|less|shall|will|has|due|from"
_WORD_AFTER = re.compile(rf"[ \t]+(?!(?:{_AFTER})\b)[a-z]{{3,}}")


def line_runs(text: str, only: Currency | None) -> Iterator[Cell]:
    """Yield figures that share a currency named earlier on the same line."""
    yield from _flattened(text)
    yield from _two_currencies(text)
    yield from _slashed(text)
    for signed in _SIGNED.finditer(text):
        code = CODES.get(signed["sign"].lower())
        yield from _after(text, signed.end(), code)
    if only:
        for found in _CENTS.finditer(text):
            head = _GROUPS_BEFORE.search(text, max(0, found.start() - 20), found.start())
            if not head:
                continue
            start = head.start()
            window = max(0, start - 200)
            line = text[max(window, text.rfind("\n", window, start) + 1) : start]
            if _MEASURE.match(text, found.end()) or _OTHER.search(line):
                continue
            if not _WORD_AFTER.match(text, found.end()):
                yield from _plain_cell(start, text[start : found.end()], only.code)


# Match the last twelve fields. The prefix already accepts any earlier fields.
_SLASHES = re.compile(r"^.*(?://[^/\n]*){12}$", re.MULTILINE)
_SLASHED = re.compile(r"(?<=// )\d{1,3}(?: \d{3})+(?= //|$)")
_SLASHED_UNIT = re.compile(rf"\((?P<unit>ECU|{UNIT})\)")


def _slashed(text: str) -> Iterator[Cell]:
    """Read "(ECU) // 1985 // 1986 // - staff // 1 152 // 24 002", as older EU laws print tables."""
    for line in _SLASHES.finditer(text) if " // " in text else ():
        units = {m["unit"].lower() for m in _SLASHED_UNIT.finditer(line[0])}
        if len(units) == 1:
            unit = units.pop()
            code = "XEU" if unit == "ecu" else CODES.get(unit)
            for found in _SLASHED.finditer(line[0]):
                start = line.start() + found.start()
                yield from _plain_cell(start, found[0], code)


_MARK = re.compile(rf"\((?P<unit>{UNIT})\)(?:\[\d\]|\d|\*)?", re.IGNORECASE)
_COLUMN_FIGURE = re.compile(figure_pattern(rf"(?P<number>{_BIG})"), re.IGNORECASE)


def _heading_codes(line: str) -> list[str | None]:
    """Read each marked column once, allowing a footnote after its unit."""
    codes: list[str | None] = []
    end = 0
    for match in _MARK.finditer(line):
        label = line[end : match.start()]
        if codes and (not label.startswith((" ", "\t")) or len(label) > 61):
            return []
        if len(label) > 120 or any(c.isdecimal() for c in label):
            return []
        codes.append(CODES.get(match["unit"].lower()))
        end = match.end()
    return [] if line[end:].strip() else codes


def _two_currencies(text: str) -> Iterator[Cell]:
    """Read rows that end in figures, under a line such as "Date Amount (USD)1 Amount (GBP)2"."""
    if "(" not in text:
        return
    units: list[str | None] = []
    at = 0
    for line in text.splitlines(keepends=True):
        base, at = at, at + len(line)
        if "(" in line and (new := _heading_codes(line)):
            units = new
            continue
        if not units or not line.strip():
            continue
        # Walk back over complete fields. A date or a row label is not a price.
        figures: list[Figure] = []
        end = len(line.rstrip())
        while end and len(figures) <= len(units):
            start = end
            while start and not line[start - 1].isspace():
                start -= 1
            found = _COLUMN_FIGURE.fullmatch(line, start, end)
            if not found:
                break
            figures.append(Figure.read(base, found))
            end = start
            while end and line[end - 1].isspace():
                end -= 1
        if len(figures) != len(units):
            units = []
            continue
        for figure, code in zip(reversed(figures), units, strict=True):
            if cell := figure.cell(code, 0):
                yield cell


def _after(text: str, at: int, code: str | None) -> Iterator[Cell]:
    listed = []
    end = at
    while found := _NEXT_LISTED.match(text, end):
        listed.append(found)
        end = found.end()
    last = _LAST_LISTED.match(text, end)
    if last:  # "$5,000, 6,000 and 7,500"
        for found in (*listed, last):
            yield from _plain_cell(found.start("number"), found["number"], code)
        return
    row = []
    end = at
    while found := _LABELLED.match(text, end):
        if SENTENCE.search(found["label"]) or NOT_MONEY.fullmatch(found["label"]):
            break
        row.append(found)
        end = found.end()
    if len(row) >= 2 and not _MEASURE.match(text, end):  # "Year 1 $10,000 Year 2 11,000 …"
        for found in row:
            yield from _plain_cell(found.start("number"), found["number"], code)


def _flattened(text: str) -> Iterator[Cell]:
    """Read "Item Count Price (£) Total (£) Lamps 12 45.00 540.00 Desks 5 120.00 600.00"."""
    found_marks = (HEADING_UNIT.match(text, m.start()) for m in _BRACKET.finditer(text))
    marks = [m for m in found_marks if m and m["inside"]]
    ends = [m.end() for m in marks]
    read = 0
    for k, mark in enumerate(marks):
        first = _GROUP.match(text, mark.end())
        if first is None or mark.end() < read:
            continue
        groups = []
        end = mark.end()
        size = 0
        while found := _GROUP.match(text, end):
            numbers = [
                (found.start("figures") + n.start(), n[0])
                for n in _NUMBER.finditer(found["figures"])
            ]
            size = size or len(numbers)
            if len(numbers) != size or SENTENCE.search(found["label"]):
                break
            groups.append(numbers)
            end = found.end()
        # The headings of one table stand close together, with no figure between them.
        begin = bisect_right(ends, mark.end() - 160)
        while begin < k and re.search(r"[\d\n]", text[ends[begin] : mark.start()]):
            begin += 1
        columns = k + 1 - begin
        codes = {CODES.get(heading_unit(m)) for m in marks[begin : k + 1]}
        if len(groups) < 2 or size < columns or len(codes) != 1:
            continue
        read = end
        scale = scale_of(mark[0])
        (code,) = codes
        for numbers in groups:
            for start, number in numbers[size - columns :]:
                yield from _plain_cell(start, number, code, scale)


def _plain_cell(start: int, number: str, code: str | None, scale: int = 0) -> Iterator[Cell]:
    if len(number) <= LONGEST_NUMBER:
        read = read_digits(number.replace(" ", ""), comma_decimal=False)
        if read:
            yield Cell(start, start + len(number), read[0].scaleb(scale), code, scale)
