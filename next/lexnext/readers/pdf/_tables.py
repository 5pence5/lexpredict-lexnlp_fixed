"""Finds tables, with printed borders or without."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence
from itertools import pairwise
from typing import Final

from ._furniture import rows_of
from ._page import Box, Line, Page, Rule, Table, Word, middle

_SNAP: Final = 3.0
_LEADERS: Final = re.compile(r"\.{4,}|(?:\. ){4,}|\u2026{2,}")


def cell_lines(words: Sequence[Word], left: float, right: float) -> list[Line]:
    """Turn the words of a cell into lines."""
    lines = [Line(r.words, left, right) for r in rows_of(words)]
    for line in lines:
        line.leading = 1.2 * line.size
    if len(lines) > 1:
        steps = [b.base - a.base for a, b in pairwise(lines)]
        for line in lines:
            line.leading = min(steps)
    return lines


# Tables with borders


def ruled_tables(page: Page) -> list[Table]:
    """Return the tables with printed borders and take their words off the page."""
    tables: list[Table] = []
    for across, down in _groups(page.rules):
        table, used = _grid(page, across, down)
        if table is not None:
            tables.append(table)
            page.words = [w for w in page.words if id(w) not in used]
    return tables


def words_in_tables(page: Page) -> set[int]:
    """Return the ``id`` of the words in bordered tables that take up some of the page.

    A small grid at the top or bottom edge can be a letterhead, and does not count.
    """
    inside: set[int] = set()
    for across, down in _groups(page.rules):
        table, used = _grid(page, across, down)
        if table and len(table.rows) > 2:
            top, low = 0.16 * page.height, 0.84 * page.height
            if table.box.y0 < low and table.box.y1 > top:
                inside |= used
    return inside


def _groups(rules: Sequence[Rule]) -> list[tuple[list[Rule], list[Rule]]]:
    """Group lines that touch, directly or through others."""
    if len(rules) > 3000:
        return []
    owner = list(range(len(rules)))

    def find(i: int) -> int:
        while owner[i] != i:
            owner[i] = owner[owner[i]]
            i = owner[i]
        return i

    across = [i for i, r in enumerate(rules) if r.horizontal]
    down = [i for i, r in enumerate(rules) if not r.horizontal]
    for i in across:
        h = rules[i]
        for j in down:
            v = rules[j]
            if (
                h.x0 - _SNAP <= v.x0 <= h.x1 + _SNAP
                and v.y0 - _SNAP <= h.y0 <= v.y1 + _SNAP
                and find(i) != find(j)
            ):
                owner[find(i)] = find(j)
    groups: dict[int, tuple[list[Rule], list[Rule]]] = {}
    for i in range(len(rules)):
        groups.setdefault(find(i), ([], []))[0 if rules[i].horizontal else 1].append(rules[i])
    return [g for g in groups.values() if len(g[0]) >= 2 and len(g[1]) >= 2]


def _levels(values: Sequence[float]) -> list[float]:
    out: list[float] = []
    for value in sorted(values):
        if not out or value - out[-1] > _SNAP:
            out.append(value)
    return out


def _grid(page: Page, across: list[Rule], down: list[Rule]) -> tuple[Table | None, set[int]]:
    xs = _levels([(r.x0 + r.x1) / 2 for r in down])
    # The sides of a table are often left open.
    west, east = middle([r.x0 for r in across]), middle([r.x1 for r in across])
    xs = ([west] if west < xs[0] - _SNAP else []) + xs + ([east] if east > xs[-1] + _SNAP else [])
    ys = _levels([(r.y0 + r.y1) / 2 for r in across])
    if len(xs) < 3 or len(ys) < 2:
        return None, set()
    box = Box(xs[0], ys[0], xs[-1], ys[-1])
    words = [
        w
        for w in page.words
        if box.x0 - 1 < (w.x0 + w.x1) / 2 < box.x1 + 1
        and box.y0 - 1 < (w.y0 + w.y1) / 2 < box.y1 + 1
    ]
    if not words:
        return None, set()
    places: dict[tuple[int, int], list[Word]] = {}
    for word in words:
        row = bisect_right(ys, (word.y0 + word.y1) / 2) - 1
        column = bisect_right(xs, (word.x0 + word.x1) / 2) - 1
        row, column = min(max(row, 0), len(ys) - 2), min(max(column, 0), len(xs) - 2)
        # Go to the first grid square of a cell that spans several.
        while column and not _wall(down, xs[column], ys[row], ys[row + 1]):
            column -= 1
        while row and not _floor(across, ys[row], xs[column], xs[column + 1]):
            row -= 1
        places.setdefault((row, column), []).append(word)
    rows = []
    for r in range(len(ys) - 1):
        cells = [cell_lines(places.get((r, c), []), xs[c], xs[c + 1]) for c in range(len(xs) - 1)]
        rows.append(cells)
    kept = [c for c in range(len(xs) - 1) if any(row[c] for row in rows)]
    closed = _floor(across, ys[-1], xs[0], xs[-1])
    rows = [[row[c] for c in kept] for row in rows if any(row)]
    if len(kept) < 2 or (len(rows) < 2 and len(places) < 2):
        return None, set()
    edges = [xs[c] for c in kept] + [xs[-1]]
    table = Table(page.number, box, edges, rows, ruled=True, keep_open=not closed)
    return table, {id(w) for w in words}


def _wall(down: Sequence[Rule], x: float, y0: float, y1: float) -> bool:
    middle_y = (y0 + y1) / 2
    return any(abs((r.x0 + r.x1) / 2 - x) <= _SNAP and r.y0 <= middle_y <= r.y1 for r in down)


def _floor(across: Sequence[Rule], y: float, x0: float, x1: float) -> bool:
    middle_x = (x0 + x1) / 2
    return any(abs((r.y0 + r.y1) / 2 - y) <= _SNAP and r.x0 <= middle_x <= r.x1 for r in across)


# Tables without borders


def _pieces(line: Line) -> list[list[Word]]:
    """Split a line where the space is much wider than between words."""
    space = middle([b.x0 - a.x1 for a, b in pairwise(line.words)]) if len(line.words) > 5 else 0.0
    least = max(0.8 * line.size, min(2.3 * space, 1.8 * line.size))
    pieces = [[line.words[0]]]
    for before, word in zip(line.words, line.words[1:], strict=False):
        blank = before.text.endswith("[") or word.text.startswith("]")  # "[     ]" to fill in
        if word.x0 - before.x1 > least and not blank:
            pieces.append([])
        pieces[-1].append(word)
    return pieces


def open_tables(items: list[Line | Table], label_like: re.Pattern[str]) -> list[Line | Table]:
    """Replace runs of lines that form a table without borders."""
    out: list[Line | Table] = []
    index = free = 0
    while index < len(items):
        found = _open_table(items, index, free, label_like)
        if found is None:
            out.append(items[index])
            index += 1
        else:
            table, index, with_head = found
            free = index
            if with_head:
                out.pop()
            out.append(table)
    return out


def _is_row(item: Line | Table, label_like: re.Pattern[str]) -> list[list[Word]] | None:
    if isinstance(item, Table) or _LEADERS.search(item.text):
        return None
    pieces = _pieces(item)
    value = len(pieces) == 2 and re.fullmatch(r"\W*[\d.,]+\W*", " ".join(w.text for w in pieces[1]))
    if len(pieces) >= 2 and not value and label_like.fullmatch(" ".join(w.text for w in pieces[0])):
        pieces = [pieces[0] + pieces[1], *pieces[2:]] if len(pieces) > 2 else []
    return pieces if len(pieces) >= 2 else None


def _open_table(
    items: list[Line | Table], start: int, free: int, label_like: re.Pattern[str]
) -> tuple[Table, int, bool] | None:
    first = _is_row(items[start], label_like)
    if first is None:
        return None
    spans = [(p[0].x0, p[-1].x1) for p in first]
    lines: list[Line] = [items[start]]  # type: ignore[list-item]
    split = 1
    last_good = 0
    for item in items[start + 1 :]:
        if isinstance(item, Table) or item.base - lines[-1].base > 3.2 * item.leading:
            break
        if len(lines) > 2 and _is_new_header(item, lines[-1]):
            break
        pieces = _pieces(item)
        merged = _fit(spans, [(p[0].x0, p[-1].x1) for p in pieces])
        if merged is None and len(lines) > 2:
            # A full cell can come within a space of the next column.
            pieces = _cut(pieces, [s for s, _ in spans[1:]])
            merged = _fit(spans, [(p[0].x0, p[-1].x1) for p in pieces], least=1)
        if merged is None:
            break
        lines.append(item)
        spans = merged
        if len(pieces) >= 2:
            split += 1
            last_good = len(lines) - 1
    # Wrapped text of the last row may follow it, if it stays inside its column.
    tail = last_good
    while (
        tail + 1 < len(lines)
        and lines[tail + 1].base - lines[tail].base < 1.25 * lines[tail].leading
    ):
        tail += 1
    lines = lines[: tail + 1]
    spans = _aligned(lines, _refined(lines, spans))
    if split < (2 if len(spans) > 2 else 3) or split < 0.34 * len(lines):
        return None
    starts = [s for s, _ in spans]
    if len(starts) == 2 and _reads_on(lines, starts[1]) and not _short_values(lines, starts[1]):
        return None
    if len(starts) == 2 and any(_is_item(line) for line in lines):
        return None
    if any(_OPENS.fullmatch(line.text) for line in lines):
        return None
    rows = _rows(lines, starts)
    head = _head_above(items[start - 1] if start > free else None, lines[0], starts)
    if head:
        rows.insert(0, head)
        lines.insert(0, items[start - 1])  # type: ignore[arg-type]
    rows, starts = _merged_columns(rows, starts)
    if len(rows) < 2 or len(starts) < 2 or _is_contents(rows):
        return None
    if len(rows) == 2 and min(b[0] - a[1] for a, b in pairwise(spans)) < 1.5 * lines[0].size:
        return None  # two lines of typed text can have a few spaces at the same place
    box = Box(min(row.x0 for row in lines), lines[0].y0, max(row.x1 for row in lines), lines[-1].y1)
    edges = [*starts, max(e for _, e in spans)]
    cells = [[cell_lines(c, edges[i], edges[i + 1]) for i, c in enumerate(row)] for row in rows]
    table = Table(lines[0].page, box, edges, cells, ruled=False, keep_open=True)
    return table, start + len(lines) - bool(head), bool(head)


_OPENS: Final = re.compile(
    r"(?:made )?between\W*|this .{0,60}\b(?:is )?(?:made|dated)\b.{0,40}|"
    r"(?:now )?it is (?:hereby )?agreed\b.{0,30}",
    re.IGNORECASE,
)
"""How a contract opens. A gap for the date is not a column."""


def _is_item(line: Line) -> bool:
    """Return whether this is a long line of a numbered list, such as one that names a party."""
    numbered = re.match(r"\((?:\d{1,2}|[A-Za-z])\)", line.text)
    return bool(numbered) and len(line.words) >= 8 and len(_pieces(line)) == 1


def _head_above(
    item: Line | Table | None, first: Line, starts: list[float]
) -> list[list[Word]] | None:
    """Return the cells of a header whose words are too close together to show its columns."""
    if not isinstance(item, Line) or not 0 < first.base - item.base < 2.2 * first.leading:
        return None
    if len(item.words) > 3 * len(starts) or item.text.endswith((".", ":", ";", ",")):
        return None
    cells: list[list[Word]] = [[] for _ in starts]
    for word in item.words:
        cells[max(0, bisect_right([s - 0.4 * word.size for s in starts], word.x0) - 1)].append(word)
    begins = sum(
        bool(c) and abs(c[0].x0 - s) < 0.6 * c[0].size for c, s in zip(cells, starts, strict=True)
    )
    return cells if all(cells) and begins >= max(2, len(starts) - 1) else None


def _is_new_header(line: Line, before: Line) -> bool:
    """Return whether a bold row after a gap starts the next table."""
    gap = line.base - before.base > 1.5 * line.leading
    return gap and all(w.bold for w in line.words) and not any(w.bold for w in before.words)


def _cut(pieces: list[list[Word]], starts: list[float]) -> list[list[Word]]:
    """Cut pieces before a word that begins where a column does."""
    out: list[list[Word]] = []
    for piece in pieces:
        out.append([piece[0]])
        for index, word in enumerate(piece[1:], 1):
            short = len(piece) - index <= 3
            if short and any(abs(word.x0 - s) < 0.25 * word.size for s in starts):
                out.append([word])
            else:
                out[-1].append(word)
    return out


def _aligned(lines: list[Line], spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Split columns where most rows have a word that begins at the same place after a gap."""
    out: list[tuple[float, float]] = []
    for left, right in spans:
        rows = [[w for w in row.words if left - 1 <= w.x0 and w.x1 <= right + 1] for row in lines]
        jumps = [
            b.x0
            for row in rows
            for a, b in pairwise(row)
            if b.x0 - a.x1 > (1.2 if a.confidence is None else 0.9) * a.size
        ]
        start = left
        for x in _levels(jumps):
            size = lines[0].size
            near = [j for j in jumps if abs(j - x) < 0.4 * size]
            begins = sum(any(abs(w.x0 - x) < 0.4 * size for w in row) for row in rows)
            across = sum(any(w.x0 < x - 0.4 * size and w.x1 > x + 2 for w in row) for row in rows)
            if len(near) >= 3 and begins >= 0.4 * len(lines) and across <= 1 and x > start + size:
                before = [w.x1 for row in rows for w in row if w.x0 < x - 0.4 * size]
                out.append((start, min(x - 1, max(before, default=x - 1))))
                start = x
        out.append((start, right))
    return out


def _refined(lines: list[Line], spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Split columns at narrow gaps that all lines share."""
    size = middle([row.size for row in lines])
    # Between typed letters, or in justified lines, every space is wide.
    space = middle([b.x0 - a.x1 for row in lines for a, b in pairwise(row.words)])
    # The height of scanned letters is that of the whole line, a fourth more than the type.
    kind = size if lines[0].words[0].confidence is None else 0.8 * size
    least = max(
        (0.4 if len(lines) > 3 else 0.75) * kind, 1.6 * space if space < 0.9 * size else 0.0
    )
    out: list[tuple[float, float]] = []
    for left, right in spans:
        words = sorted(
            (
                w
                for row in lines
                for w in row.words
                if left - 1 <= w.x0 and w.x1 <= right + 1 and any(c.isalnum() for c in w.text)
            ),
            key=lambda w: w.x0,
        )
        start = reach = left
        for word in words:
            if word.x0 - reach > least:
                cut = (reach + word.x0) / 2
                both = sum(
                    any(start <= w.x0 < cut for w in row.words)
                    and any(cut < w.x0 <= right for w in row.words)
                    for row in lines
                )
                if both >= max(2, 0.4 * len(lines)):
                    out.append((start, reach))
                    start = word.x0
            reach = max(reach, word.x1)
        out.append((start, right))
    return out


def _merged_columns(
    rows: list[list[list[Word]]], starts: list[float]
) -> tuple[list[list[list[Word]]], list[float]]:
    """Join neighbours that are never both filled, such as a heading and its numbers."""
    column = 0
    while column + 1 < len(starts):
        if any(row[column] and row[column + 1] for row in rows):
            column += 1
            continue
        for row in rows:
            row[column] += row.pop(column + 1)
        starts = starts[: column + 1] + starts[column + 2 :]
    return rows, starts


def _fit(
    spans: list[tuple[float, float]], pieces: list[tuple[float, float]], least: float = 3
) -> list[tuple[float, float]] | None:
    """Add a line to the columns. Return ``None`` if one of its pieces crosses two columns."""
    out = list(spans)
    for x0, x1 in pieces:
        room = least - 1
        hits = [i for i, (a, b) in enumerate(out) if x0 < b + room and x1 > a - room]
        if len(hits) > 1:
            return None
        if hits:
            a, b = out[hits[0]]
            out[hits[0]] = (min(a, x0), max(b, x1))
        else:
            out.append((x0, x1))
    out.sort()
    if any(b[0] - a[1] < least for a, b in pairwise(out)):
        return None
    return out


def _is_contents(rows: list[list[list[Word]]]) -> bool:
    """Return whether the last column holds rising page numbers and nothing else."""
    last = ["".join(w.text for w in row[-1]) for row in rows if row[-1]]
    if len(last) < 0.7 * len(rows) or not all(t.isdigit() and len(t) < 4 for t in last):
        return False
    numbers = [int(t) for t in last]
    return numbers == sorted(numbers)


def _short_values(lines: list[Line], edge: float) -> bool:
    """Return whether the right side holds single figures, not text that belongs to numbers."""
    right = [" ".join(w.text for w in row.words if w.x0 >= edge - 2) for row in lines]
    values = [t for t in right if t]
    figures = sum(any(c.isdigit() for c in t) and len(t) < 14 for t in values)
    return len(values) >= 3 and figures >= 0.7 * len(values)


def _reads_on(lines: list[Line], edge: float) -> bool:
    """Tell prose with one wide gap per line from a table: its left side is a number or sign."""
    left = [" ".join(w.text for w in row.words if w.x1 <= edge) for row in lines]
    short = [t for t in left if t]
    return bool(short) and middle([len(t) for t in short]) <= 4


def _rows(lines: list[Line], starts: list[float]) -> list[list[list[Word]]]:
    edges = [s - 2 for s in starts]

    def place(line: Line) -> list[list[Word]]:
        cells: list[list[Word]] = [[] for _ in starts]
        for word in line.words:
            cells[max(0, bisect_right(edges, word.x0) - 1)].append(word)
        return cells

    placed = [place(line) for line in lines]
    gaps = [b.base - a.base for a, b in pairwise(lines)]
    low = min(gaps, default=0.0)
    wide = [g > 1.22 * low for g in gaps]
    spaced = any(wide) and not all(wide)
    rows = [placed[0]]
    for index, cells in enumerate(placed[1:]):
        full = sum(bool(c) for c in cells)
        fresh = wide[index] or full == len(starts) if spaced else bool(cells[0]) and full >= 2
        if fresh:
            rows.append(cells)
        else:
            for column, words in enumerate(cells):
                rows[-1][column].extend(words)
    return rows
