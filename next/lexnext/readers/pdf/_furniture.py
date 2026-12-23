"""Takes out what is printed on a page but is not part of the running text.

That is headers and footers, page numbers, line numbers in the margin, and
watermarks. What repeats from page to page in the same place is furniture.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

from ._page import Page, Word, middle

_EDGE_ROWS: Final = 6
_LEADERS: Final = re.compile(r"(?:\.\s?){6,}")
_PAGE_NUMBER: Final = re.compile(
    r"[-\u2013\u2014~\[(|\s.]*(?:page|pg\.?|p\.)?\s*"
    r"(?P<number>\d{1,4}|[ivxl]{1,7}|[A-Z]{1,2}[-\u2013 ]?\d{1,3})"
    r"(?:\s*(?:of|/)\s*\d{1,4})?[-\u2013\u2014~\])|\s.]*",
    re.IGNORECASE,
)


@dataclass(slots=True, eq=False)
class Row:
    """All words at one height of a page, whatever column they are in."""

    words: list[Word]
    y0: float
    y1: float
    base: float

    @property
    def text(self) -> str:
        """The words from left to right."""
        return " ".join(w.text for w in self.words)


@dataclass(slots=True, eq=False)
class Furniture:
    """A header, footer or stamp that was taken off a page."""

    kind: str
    page: int
    words: list[Word]


def rows_of(words: Sequence[Word]) -> list[Row]:
    """Group words that stand side by side."""
    rows: list[Row] = []
    for word in sorted(words, key=lambda w: (w.base, w.x0)):
        best: Row | None = None
        for row in reversed(rows[-6:]):
            shared = min(row.y1, word.y1) - max(row.y0, word.y0)
            near = abs(row.base - word.base) < 0.35 * max(word.size, 1.0)
            low = min(row.y1 - row.y0, word.y1 - word.y0)
            if near or (shared > 0.6 * low and abs(row.base - word.base) < 0.55 * word.size):
                best = row
                break
        if best is None:
            rows.append(Row([word], word.y0, word.y1, word.base))
        else:
            best.words.append(word)
            if word.size > 0.8 * middle([w.size for w in best.words]):
                best.y0, best.y1 = min(best.y0, word.y0), max(best.y1, word.y1)
    for row in rows:
        row.words.sort(key=lambda w: w.x0)
        row.base = middle([w.base for w in row.words])
    rows.sort(key=lambda r: r.base)
    return rows


def take_furniture(pages: Sequence[Page]) -> list[Furniture]:
    """Remove furniture from the pages and return it in page order."""
    found: list[Furniture] = []
    body_size = middle([w.size for p in pages for w in p.words])
    for page in pages:
        found += _watermarks(page, body_size)
    counted = {p.number: _line_numbers(p) for p in pages}
    edges = [middle([w.x1 for w in words]) for words in counted.values() if words]
    for page in pages:
        numbers = counted[page.number]
        if not numbers and edges and 2 * len(edges) >= len(pages) - 2:
            numbers = _few_line_numbers(page, middle(edges))
        if numbers:
            found.append(Furniture("line_number", page.number, numbers))
            _drop(page, numbers)
    rows = {p.number: rows_of(p.words) for p in pages}
    for page in pages:
        for kind in ("header", "footer"):
            edge = _repeated_edge(page, pages, rows, header=kind == "header")
            for row in edge:
                found.append(Furniture(kind, page.number, row.words))
                _drop(page, row.words)
    found.sort(key=lambda f: (f.page, f.kind != "header"))
    return found


def _drop(page: Page, words: Sequence[Word]) -> None:
    gone = {id(w) for w in words}
    page.words = [w for w in page.words if id(w) not in gone]


def _watermarks(page: Page, body_size: float) -> list[Furniture]:
    huge = [w for w in page.words if w.size > 3.5 * body_size]
    if huge:
        others = [w for w in page.words if w.size <= 3.5 * body_size]
        huge = [w for w in huge if sum(_touch(w, o) for o in others) >= 3]
        _drop(page, huge)
    words = page.stray + huge
    return [Furniture("stamp", page.number, words)] if words else []


def _touch(a: Word, b: Word) -> bool:
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def _line_numbers(page: Page) -> list[Word]:
    """Find a column of rising numbers next to the text, as on court papers."""
    digits = [w for w in page.words if w.text.isdigit() and len(w.text) <= 4]
    for left in (True, False):
        edge = (min if left else max)((w.x1 for w in digits), default=0.0)
        near = [w for w in digits if abs(w.x1 - edge) < 1.2 * w.size]
        if len(near) < 8:
            continue
        near.sort(key=lambda w: w.base)
        values = [int(w.text) for w in near]
        steps = [b - a for a, b in pairwise(values)]
        usual = middle(steps)
        if usual not in {1, 5, 10} or sum(s == usual for s in steps) < 0.85 * len(steps):
            continue
        rest = [w for w in page.words if w not in near]
        if not rest:
            continue
        clear = min(w.x0 for w in rest) if left else max(w.x1 for w in rest)
        beside = [w for w in rest if ((w.x0 < edge) if left else (w.x1 > near[0].x0))]
        # The heading of a column of item numbers stands right above them.
        pitch = middle([b.base - a.base for a, b in pairwise(near)])
        headed = any(0 < near[0].base - w.base < 2.5 * pitch for w in beside)
        walls = [
            r
            for r in page.rules
            if not r.horizontal and r.y0 < near[-1].base and r.y1 > near[0].base
        ]
        if (
            len(beside) <= 0.02 * len(rest)
            and not headed
            and len(walls) < 3
            and (clear > edge if left else clear < near[0].x0)
        ):
            return near
    return []


def _few_line_numbers(page: Page, edge: float) -> list[Word]:
    """Find the line numbers of a short page, given where they end on other pages."""
    near = [w for w in page.words if w.text.isdigit() and abs(w.x1 - edge) < w.size]
    near.sort(key=lambda w: w.base)
    values = [int(w.text) for w in near]
    rising = all(a < b for a, b in pairwise(values))
    return near if rising else []


def _shape(text: str) -> str:
    """Return the text with numbers blanked out, so that page numbers compare equal."""
    low = re.sub(r"\d+", "#", text.casefold())
    return re.sub(
        r"\b[ivxl]{1,6}\b(?=\W*$)", "#", re.sub(r"\s+", "", low) if len(low) > 12 else low
    )


def _repeated_edge(
    page: Page, pages: Sequence[Page], rows: dict[int, list[Row]], *, header: bool
) -> list[Row]:
    mine = rows[page.number]
    order = mine if header else mine[::-1]
    limit = min(_EDGE_ROWS, max(1, len(mine) // 2) if len(mine) > 3 else len(mine))
    others = [p for p in pages if p.number != page.number and abs(p.height - page.height) < 40]
    flags: list[bool] = []
    for depth, row in enumerate(order[:limit]):
        flags.append(_is_furniture(row, depth, page, others, rows, header=header, order=order))
    # A row between furniture and the edge of the page is furniture as well.
    last = max((i for i, flag in enumerate(flags) if flag), default=-1)
    if last < 0:
        return []
    taken = order[: last + 1]
    if sum(flags[: last + 1]) * 2 < last + 1:
        taken = [r for r, flag in zip(order, flags, strict=False) if flag]
    return taken if header else taken[::-1]


def _is_furniture(
    row: Row,
    depth: int,
    page: Page,
    others: Sequence[Page],
    rows: dict[int, list[Row]],
    *,
    header: bool,
    order: Sequence[Row],
) -> bool:
    if _LEADERS.search(row.text):
        return False
    shape = _shape(row.text)
    place = row.base if header else page.height - row.base
    hits = 0
    shift = 14.0 if page.source == "ocr" else 6.0  # sheets move in a scanner
    for other in others:
        theirs = rows[other.number]
        edge = theirs[:_EDGE_ROWS] if header else theirs[-_EDGE_ROWS:]
        for candidate in edge:
            there = candidate.base if header else other.height - candidate.base
            apart = abs(there - place)
            # Two long lines of a contract are easily alike, two short ones are not.
            limit = 0.9 if len(shape) > 60 else 0.6 if apart < 2 else 0.82
            if apart < shift and _alike(shape, _shape(candidate.text), limit):
                hits += 1
                break
    margin = 0.16 * page.height
    outside = place < margin
    number = _PAGE_NUMBER.fullmatch(row.text)
    if number and outside:
        beyond = order[depth + 1] if depth + 1 < len(order) else None
        gap = abs(beyond.base - row.base) if beyond else 99.0
        if hits or (
            gap > 1.3 * middle([w.size for w in row.words]) and not number[0].endswith(")")
        ):
            return True
    if number and depth == 0 and _counts_up(row, page, others, rows, header=header):
        return True
    if len(others) < 1 or not outside:
        return False
    need = 1 if len(others) <= 4 else max(2, len(others) // 8)
    if any(ch.isalnum() for ch in shape):
        # "1." alone at the top of two pages is a clause number, not a header.
        return hits >= need and not re.fullmatch(r"\W*#?\W*", shape)
    return hits >= need


def _counts_up(
    row: Row, page: Page, others: Sequence[Page], rows: dict[int, list[Row]], *, header: bool
) -> bool:
    """Return whether this is a number that rises by one from page to page."""
    mine = _PAGE_NUMBER.fullmatch(row.text)
    if mine is None or not mine["number"].isdigit():
        return False
    hits = 0
    for other in others:
        if rows[other.number]:
            theirs = _PAGE_NUMBER.fullmatch(rows[other.number][0 if header else -1].text)
            if theirs and theirs["number"].isdigit():
                hits += int(theirs["number"]) - int(mine["number"]) == other.number - page.number
    return hits >= max(1, len(others) // 2)


def _alike(a: str, b: str, limit: float) -> bool:
    if a == b:
        return True
    if min(len(a), len(b)) < 8 or abs(len(a) - len(b)) > (1 - limit) * max(len(a), len(b)):
        return False
    pairs_a, pairs_b = _pairs(a), _pairs(b)
    shared = sum(min(count, pairs_b.get(pair, 0)) for pair, count in pairs_a.items())
    return 2 * shared / (sum(pairs_a.values()) + sum(pairs_b.values())) > limit


def _pairs(text: str) -> dict[str, int]:
    counts: defaultdict[str, int] = defaultdict(int)
    for i in range(len(text) - 1):
        counts[text[i : i + 2]] += 1
    return counts
