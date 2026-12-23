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
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["Cell", "table_cells"]

_CODES = {"$": None, "us$": "USD", "usd": "USD", "£": "GBP", "gbp": "GBP", "€": "EUR", "eur": "EUR"}
_CODES |= {"¥": "JPY", "jpy": "JPY", "cad": "CAD", "c$": "CAD", "aud": "AUD", "a$": "AUD"}
_CODES |= {"chf": "CHF", "rmb": "CNY", "inr": "INR", "₹": "INR", "hk$": "HKD", "s$": "SGD"}
_CODES |= {"dollars": None, "pounds": "GBP", "euros": "EUR", "euro": "EUR"}
_UNIT = r"US\$|C\$|A\$|HK\$|S\$|[$£€¥₹]|\b(?:USD|GBP|EUR|JPY|CAD|AUD|CHF|RMB|INR)\b"
_WORDS = r"\b(?:dollars|pounds|euros?)\b"
_SPACED = r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+"  # "127 197 491", where a bar marks the columns
_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+"
_NOTHING = r"(?:N/A|NA|nil|none|TBD|TBC|not[ \t]+applicable)\b"
_CELL = re.compile(
    rf"(?:\+[ \t]*)?(?P<sign>{_UNIT})?[ \t]*(?P<open>\()?(?P<sign2>{_UNIT})?[ \t]*"
    rf"(?:(?P<number>{_NUMBER})(?![\w,.]*\w)|(?P<dash>[-\u2013\u2014]+(?!\w)|{_NOTHING}))\)?"
    r"[ \t]*(?P<percent>%)?"
    r"[*\u2020\u2021]*(?=\s|\||$)",
    re.IGNORECASE,
)
_SPACED_CELL = re.compile(rf"(?P<number>{_SPACED})(?=[ \t]*(?:\||$))")
_LAST_CELL_END = re.compile(
    rf"(?:[\d)%\-\u2013\u2014*\u2020\u2021|]|{_NOTHING})[ \t|]*$", re.IGNORECASE
)
_YEAR = re.compile(r"(?:19|20)\d\d$")
_GROUPED = re.compile(r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+$|\d{1,3}(?:,\d{3})+(?:\.\d+)?$|\d+\.\d\d$")
_SCALE = {"thousand": 3, "million": 6, "billion": 9}
_NOUGHTS = r"['\u2019]?000s?\b"  # "£'000"
_SHORT_SCALE = rf"(?:{_NOUGHTS}|(?:thousand|million|billion)s?\b|mm?\b|k\b)"
_SCALE_WORDS = re.compile(
    rf"\bin[ \t]+(?:(?:{_UNIT}|US|U\.S\.)[ \t]*)?(?P<scale>thousand|million|billion)s?\b"
    rf"|(?:{_UNIT})[ \t]*(?P<short>{_SHORT_SCALE})",
    re.IGNORECASE,
)
_HEADING_UNIT = re.compile(
    rf"\((?:(?:in|all figures in|amounts in)[ \t]+)?(?P<inside>{_UNIT})[ \t]*(?:{_SHORT_SCALE})?\)"
    rf"|(?P<short>{_UNIT})[ \t]*{_SHORT_SCALE}"
    rf"|(?P<open>{_UNIT})(?=\s|$)(?![ \t]*[\d(.])"
    r"|\bin[ \t]+(?:(?:thousands|millions|billions)[ \t]+of[ \t]+)?(?:U\.?S\.?[ \t]+)?"
    rf"(?P<word>{_WORDS})"
    r"|(?P<share>\((?:%|percent|per cent)[^()]{0,40}\))",
    re.IGNORECASE,
)
_SENTENCE = re.compile(
    r"\b(?:shall|will|must|(?-i:may)|is|are|was|were|has|have|agrees?)\b", re.IGNORECASE
)
_NOT_MONEY = re.compile(
    r"\b(?:quantity|qty|units?|number|no\.|shares?|hours?|days?|months?|year|percent(?:age)?|rate|"
    r"volume|sq|square|feet|weight|headcount|item)\b|%|#",
    re.IGNORECASE,
)
_MOST_ROWS = 400
_MOST_LINE = 400
_HEADING_LINES = 10
_SHORT_LINE = 40  # a line between rows, such as "Later payments"


@dataclass(frozen=True, slots=True)
class Cell:
    """A figure in a table that is money because of what the table says elsewhere.

    ``value`` is ``None`` when the figure already has its currency beside it and only ``scale``,
    from "in thousands", is new.
    """

    start: int
    end: int
    value: Decimal | None
    code: str | None
    """The ISO code, or ``None`` for a bare "$"."""
    scale: int = 0
    form: str = "money"  # or "percent"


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


def table_cells(text: str) -> Iterator[Cell]:
    """Yield the figures that a table shows to be money, in order."""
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
                heading = [] if words[-1] == "." else [*heading[1 - _HEADING_LINES :], words]
        blank = 0
    if rows:
        yield from _read(rows, heading)


def _divides(line: str) -> bool:
    """Tell a line that only splits a table into groups from one that ends it."""
    words = line.strip()
    return (
        len(words) <= _SHORT_LINE
        and words[-1] not in ".:;,"
        and not _SENTENCE.search(words)
        and not _HEADING_UNIT.search(words)
        and not _SCALE_WORDS.search(words)
    )


def _row(line: str, begin: int) -> _Row | None:
    """Return a line that is a short label and then only figures."""
    line = line.rstrip()
    if len(line) > _MOST_LINE or not _LAST_CELL_END.search(line):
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
    if not any(f.text != "-" for f in figures) or _SENTENCE.search(label):
        return None
    return _Row(begin, label, figures)


def _read(rows: list[_Row], heading: list[str]) -> Iterator[Cell]:
    caption = " ".join(heading)
    if len(caption) > _MOST_LINE and heading:
        caption = heading[-1][-_MOST_LINE:]
    scale = _scale(caption)
    signs = {f.sign.lower() for row in rows for f in row.figures if f.sign}
    if len(signs) == 1:
        yield from _by_example(rows, signs.pop(), scale)
    elif not signs:
        yield from _by_heading(rows, heading, scale)


def _scale(caption: str) -> int:
    found = _SCALE_WORDS.search(caption)
    if not found:
        return 0
    word = (found["scale"] or found["short"]).lower().rstrip("s")
    return _SCALE.get(word) or (6 if word in {"m", "mm"} else 3)


def _by_example(rows: list[_Row], sign: str, scale: int) -> Iterator[Cell]:
    """Use the rows that print the currency to say which columns of the others are money."""
    if len(rows) < 2:
        return
    code = _CODES.get(sign)
    shapes: dict[int, set[int]] = {}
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


def _by_heading(rows: list[_Row], heading: list[str], scale: int) -> Iterator[Cell]:
    """Use a currency in the heading or the caption when no figure has its own."""
    lines = list(heading)
    while len(lines) > 1 and _divides(lines[-1]):
        lines.pop()  # "First payment", over the first group of rows
    marks: list[re.Match[str]] = []
    columns = 0
    for line in reversed(lines):
        marks = [] if _SENTENCE.search(line) else list(_HEADING_UNIT.finditer(line))
        if marks:
            at_end = line is lines[-1] and not line[marks[-1].end() :].strip(" |)")
            columns = len(marks) if at_end else 0
            break
    if not marks:
        return
    kinds = ["percent" if m["share"] else "money" for m in marks]
    codes = {_CODES.get(_unit(m)) for m in marks if not m["share"]}
    if len(codes) > 1 or (not codes and not columns):
        return
    code = next(iter(codes), None)
    mixed = bool(_NOT_MONEY.search(" ".join(heading)))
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


def _unit(mark: re.Match[str]) -> str:
    return (mark["inside"] or mark["short"] or mark["open"] or mark["word"]).lower()


def _cell(figure: _Figure, code: str | None, scale: int, form: str = "money") -> Cell | None:
    if figure.percent or len(figure.text) == 1:  # "Year 1", or a dash
        return None
    value = Decimal(re.sub(r"[,\s]", "", figure.text))
    if form == "percent":
        return Cell(figure.after_sign, figure.end, value, None, 0, form)
    return Cell(figure.after_sign, figure.end, value.scaleb(scale), code, scale)
