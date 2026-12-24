"""Takes out what is printed on a page but is not part of the running text.

That is headers and footers, page numbers, line numbers in the margin, and
watermarks. What repeats from page to page in the same place is furniture.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence, Set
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
class _Edge:
    """A row near the top or bottom of a page, prepared for comparison."""

    row: Row
    text: str
    shape: str
    numbers: list[int]
    pairs: dict[str, int]
    place: float
    """The distance from that end of the page."""
    fixed: bool
    """Whether it is known to be content, such as a row of a table."""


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
            limit = 0.55 * word.size
            enough = 0.6
            size = middle([w.size for w in row.words])
            if word.confidence is None and min(word.size, size) < 0.85 * max(word.size, size):
                small = word if word.size < size else row.words[0]
                if small.text.isdecimal() and len(small.text) < 4:
                    # The mark of a footnote can stand high.
                    limit, enough = 0.55 * max(word.size, size), 0.35
            if near or (shared > enough * low and abs(row.base - word.base) < limit):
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


def take_furniture(pages: Sequence[Page], fixed: Set[int] = frozenset()) -> list[Furniture]:
    """Remove furniture from the pages and return it in page order.

    ``fixed`` has the ``id`` of words that are known to be content.
    """
    found: list[Furniture] = []
    body_size = middle([w.size for p in pages for w in p.words])
    for page in pages:
        found += _watermarks(page, body_size)
        found += _typed_rules(page)
    counted = {p.number: _line_numbers(p) for p in pages}
    edges = [middle([w.x1 for w in words]) for words in counted.values() if words]
    for page in pages:
        numbers = counted[page.number]
        if not numbers and edges and 2 * len(edges) >= len(pages) - 2:
            numbers = _few_line_numbers(page, middle(edges))
        if numbers and not any(id(w) in fixed for w in numbers):
            found.append(Furniture("line_number", page.number, numbers))
            _drop(page, numbers)
    rows = {p.number: rows_of(p.words) for p in pages}
    edges_of = {
        header: {p.number: _edges(p, rows[p.number], fixed, header=header) for p in pages}
        for header in (True, False)
    }
    for index, page in enumerate(pages):
        near = [*pages[max(0, index - _NEAR) : index], *pages[index + 1 : index + 1 + _NEAR]]
        others = [p for p in near if abs(p.height - page.height) < 40]
        for kind in ("header", "footer"):
            header = kind == "header"
            for row in _repeated_edge(page, others, rows, edges_of[header], header=header):
                found.append(Furniture(kind, page.number, row.words))
                _drop(page, row.words)
    found += _loose_numbers(pages, rows, fixed)
    found.sort(key=lambda f: (f.page, f.kind != "header"))
    return found


_DASHES: Final = re.compile(r"[-=\u2013\u2014]{3,}")
_LOOSE: Final = re.compile(r"(?:page )?[-\u2013\u2014~\s]*(\d{1,3})[-\u2013\u2014~.\s]*")
_DASHED: Final = re.compile(r"[-\u2013\u2014~]\s*\d{1,3}\s*[-\u2013\u2014~]")


def _loose_numbers(
    pages: Sequence[Page], rows: dict[int, list[Row]], fixed: Set[int]
) -> list[Furniture]:
    """Find page numbers inside a page, left by a contract that was typed on other sheets."""
    seen: list[tuple[int, Page, Row]] = []
    for page in pages:
        here = {id(w) for w in page.words}
        left = [r for r in rows[page.number] if id(r.words[0]) in here]
        if not left:
            continue
        edge = min(r.words[0].x0 for r in left)
        far = max(r.words[-1].x1 for r in left)
        for before, row, after in zip([None, *left], left, [*left[1:], None], strict=False):
            number = _LOOSE.fullmatch(row.text)
            if number is None or id(row.words[0]) in fixed:
                continue
            if row.words[0].x0 < edge + 0.25 * (far - edge):
                continue
            size = row.words[0].size
            if all(abs(r.base - row.base) > 1.05 * size for r in (before, after) if r):
                seen.append((int(number[1]), page, row))
    # Numbers that rise by one are page numbers. So is a single one between dashes.
    best: list[tuple[int, Page, Row]] = []
    for start in range(len(seen)):
        run = [seen[start]]
        for item in seen[start + 1 :]:
            if item[0] - run[-1][0] in {0, 1}:
                run.append(item)
        if len(run) > len(best):
            best = run
    # Two on one page of a digital file can also be values that a form asks for.
    sure = len(best) > 2 or len({id(page) for _, page, _ in best}) > 1
    sure |= any(page.source == "ocr" for _, page, _ in best)
    kept = best if sure and best[-1][0] > best[0][0] else []
    # The next sheet may begin with its own number, at the left.
    for value, page, row in list(kept):
        order = rows[page.number]
        for near in order[order.index(row) + 1 :][:1]:
            number = _LOOSE.fullmatch(near.text)
            known = any(near is r for _, _, r in kept)
            if number and int(number[1]) == value + 1 and not known:
                kept.append((value + 1, page, near))
    kept += [s for s in seen if s not in kept and _DASHED.fullmatch(s[2].text)]
    for _, page, row in kept:
        _drop(page, row.words)
    return [Furniture("footer", page.number, row.words) for _, page, row in kept]


def _typed_rules(page: Page) -> list[Furniture]:
    """Read rows of typed dashes below words as underlines, and take them off the page."""
    if not any(_DASHES.fullmatch(w.text) for w in page.words):
        return []
    dashes: list[Word] = []
    rows = rows_of(page.words)
    for above, row in zip([None, *rows], rows, strict=False):
        if not all(_DASHES.fullmatch(w.text) for w in row.words):
            continue
        dashes += row.words
        if above and row.base - above.base < 1.6 * row.words[0].size:
            for word in above.words:
                middle_x = (word.x0 + word.x1) / 2
                word.underline |= any(d.x0 - 1 < middle_x < d.x1 + 1 for d in row.words)
    if not dashes:
        return []
    _drop(page, dashes)
    return [Furniture("typed_rule", page.number, dashes)]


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
    digits = [w for w in page.words if w.text.isdecimal() and len(w.text) <= 4]
    for left in (True, False):
        edge = (min if left else max)((w.x1 for w in digits), default=0.0)
        near = [w for w in digits if abs(w.x1 - edge) < 1.2 * w.size]
        if len(near) < 8:
            continue
        near.sort(key=lambda w: w.base)
        values = [int(w.text) for w in near]
        steps = [b - a for a, b in pairwise(values)]
        usual = middle(steps)
        steady = usual in {1, 5, 10} and sum(s == usual for s in steps) >= 0.85 * len(steps)
        if not steady and not (page.source == "ocr" and _count_the_lines(near)):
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
            and _beside_prose(near, rest)
        ):
            return near
    return []


def _count_the_lines(numbers: Sequence[Word]) -> bool:
    """Return whether half of the numbers fit their height, as when a scan misreads the others."""
    pitch = middle([b.base - a.base for a, b in pairwise(numbers)])
    if pitch <= 0:
        return False
    first = [int(w.text) - round((w.base - numbers[0].base) / pitch) for w in numbers]
    return max(first.count(f) for f in first) >= 0.5 * len(first)


def _beside_prose(numbers: Sequence[Word], rest: Sequence[Word]) -> bool:
    """Return whether some numbers stand beside the middle of a sentence, so count lines."""
    rows = rows_of(rest)
    inside = 0
    for number in numbers:
        row = next((r for r in rows if abs(r.base - number.base) < 0.5 * number.size), None)
        inside += row is None or row.words[0].text[:1].islower()
    return inside >= 0.15 * len(numbers)


def _few_line_numbers(page: Page, edge: float) -> list[Word]:
    """Find the line numbers of a short page, given where they end on other pages."""
    near = [
        w
        for w in page.words
        if w.text.isdecimal() and len(w.text) <= 4 and abs(w.x1 - edge) < w.size
    ]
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


def _edges(page: Page, rows: Sequence[Row], fixed: Set[int], *, header: bool) -> list[_Edge]:
    out: list[_Edge] = []
    for row in rows[:_EDGE_ROWS] if header else rows[: -_EDGE_ROWS - 1 : -1]:
        text = row.text
        shape = _shape(text)
        out.append(
            _Edge(
                row,
                text,
                shape,
                [int(n) for n in re.findall(r"[0-9]{1,9}", text)],
                _pairs(shape),
                row.base if header else page.height - row.base,
                any(id(w) in fixed for w in row.words),
            )
        )
    return out


def _repeated_edge(
    page: Page,
    others: Sequence[Page],
    rows: dict[int, list[Row]],
    edges: dict[int, list[_Edge]],
    *,
    header: bool,
) -> list[Row]:
    mine = rows[page.number]
    order = mine if header else mine[::-1]
    limit = min(_EDGE_ROWS, max(1, len(mine) // 2) if len(mine) > 3 else len(mine))
    flags = [
        not edge.fixed
        and _is_furniture(edge, depth, page, others, rows, edges, header=header, order=order)
        for depth, edge in enumerate(edges[page.number][:limit])
    ]
    # A row between furniture and the edge of the page is furniture as well.
    last = max((i for i, flag in enumerate(flags) if flag), default=-1)
    if last < 0:
        return []
    known = sum(flags[: last + 1]) * 2 >= last + 1
    taken = [
        edge.row
        for edge, flag in zip(edges[page.number], flags, strict=False)
        if flag
        or (known and edge.row in order[:last] and not edge.fixed and not _CLAUSE.match(edge.text))
    ]
    return taken if header else taken[::-1]


def _same_numbers(mine: _Edge, theirs: _Edge, apart: int, *, scanned: bool) -> bool:
    """Return whether two rows have the same numbers, but for one that counts the pages."""
    if len(mine.numbers) != len(theirs.numbers):
        return scanned or not mine.numbers or not theirs.numbers
    changed = [(a, b) for a, b in zip(mine.numbers, theirs.numbers, strict=True) if a != b]
    if not changed:
        return True
    if _PAGE_NUMBER.fullmatch(mine.text) or _PAGED.search(mine.text):
        return True  # pages can be missing, and each schedule can count its own
    return (scanned and len(changed) == 1) or all(b - a == apart for a, b in changed)


def _is_furniture(
    edge: _Edge,
    depth: int,
    page: Page,
    others: Sequence[Page],
    rows: dict[int, list[Row]],
    edges: dict[int, list[_Edge]],
    *,
    header: bool,
    order: Sequence[Row],
) -> bool:
    row, text, shape = edge.row, edge.text, edge.shape
    if _LEADERS.search(text) or _TO_SIGN.search(text):
        return False
    hits = 0
    nearest = _NEAR
    scanned = page.source == "ocr"
    shift = 14.0 if scanned else 6.0  # sheets move in a scanner
    named = _NAMED_ROW.match(text)
    same = 0
    clause = _CLAUSE.match(text)  # also in the contents
    for other in others:
        for candidate in edges[other.number]:
            apart = abs(candidate.place - edge.place)
            # Two long lines of a contract are easily alike, two short ones are not.
            limit = 0.9 if len(shape) > 60 else 0.6 if apart < 2 else 0.82
            if named:  # "Schedule 2" and "Schedule 3" at the top of two pages are titles
                theirs_named = _NAMED_ROW.match(candidate.text)
                if theirs_named is None or theirs_named[0] != named[0]:
                    continue
            same += not clause and candidate.text == text and depth < 3 and len(text) > 12
            if (
                apart < shift
                and _same_numbers(edge, candidate, other.number - page.number, scanned=scanned)
                and _alike(edge, candidate, limit)
            ):
                hits += 1
                nearest = min(nearest, abs(other.number - page.number))
                break
    outside = edge.place < 0.16 * page.height
    number = _PAGE_NUMBER.fullmatch(text)
    beyond = order[depth + 1] if depth + 1 < len(order) else None
    gap = abs(beyond.base - row.base) if beyond else 99.0
    if number and outside:
        listed = header and re.search(r"[A-Za-z0-9][.)]$", text)  # "II." is the label of a clause
        apart = gap > 1.3 * middle([w.size for w in row.words]) and not text.endswith(")")
        if not listed and (hits or apart):
            return True
    if number and depth == 0 and _counts_up(row, page, others, rows, header=header):
        return True
    if len(others) > 1 and same >= max(1, len(others) // 2):
        return True  # the sheet is smaller than the page, or ends early
    if others and _lonely(row, depth, order) and header is False:
        close = [
            theirs
            for theirs in (rows[o.number][::-1] for o in others)
            if len(theirs) > 2
            and abs(theirs[0].base - row.base) < 12
            and abs(theirs[0].words[0].x0 - row.words[0].x0) < 12
            and _lonely(theirs[0], 0, theirs)
        ]
        if len(close) >= max(1, len(others) // 2):
            return True
    if len(others) < 1 or not outside:
        return False
    if nearest > _APART or _opens_clause(text, beyond):
        return False  # two versions of a clause, or two annexes that begin alike
    need = 1 if len(others) <= 4 else max(2, len(others) // 8)
    if any(ch.isalnum() for ch in shape):
        # "1." alone at the top of two pages is a clause number, not a header.
        return hits >= need and not re.fullmatch(r"\W*#?\W*", shape)
    return hits >= need


_CLAUSE: Final = re.compile(r"\W*\d+(?:\.\d+)*[.)]?\s+[A-Za-z]")
_NEAR: Final = 15
"""How many pages before and after are compared. More would only take longer."""
_APART: Final = 3
"""A header or footer is also on a page at most this far away."""
_PAGED: Final = re.compile(r"\bpage\W*\d|\bpg\.?\W*\d|\b\d+\s*(?:of|/)\s*\d+\W*$", re.IGNORECASE)
_TO_SIGN: Final = re.compile(r"_{4,}|\.{8,}|:\s*$|\bsign(?:ed|ature)\b", re.IGNORECASE)
_NAMED_ROW: Final = re.compile(
    r"(?:schedule|exhibit|annex\w*|appendix|attachment|article|part)\s+\w{1,4}\b", re.IGNORECASE
)


def _opens_clause(text: str, below: Row | None) -> bool:
    """Return whether this is ``1. Background`` above ``1.1 This annex``."""
    number = re.match(r"(\d{1,2})\.?\s+[A-Za-z]", text)
    return bool(number and below and below.text.startswith(f"{number[1]}.1"))


def _lonely(row: Row, depth: int, order: Sequence[Row]) -> bool:
    """Return whether a short row, such as a document number, stands far below the text."""
    if depth or len(row.words) > 3 or len(row.text) > 24 or len(order) < 3:
        return False
    if not any(c.isdigit() for c in row.text):
        return False
    gap = abs(order[1].base - row.base)
    return gap > max(2.6 * row.words[0].size, 1.8 * abs(order[2].base - order[1].base))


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


def _alike(a: _Edge, b: _Edge, limit: float) -> bool:
    if a.shape == b.shape:
        return True
    long, short = max(len(a.shape), len(b.shape)), min(len(a.shape), len(b.shape))
    if short < 8 or long - short > (1 - limit) * long:
        return False
    shared = sum(min(count, b.pairs.get(pair, 0)) for pair, count in a.pairs.items())
    return 2 * shared / (long + short - 2) > limit


def _pairs(text: str) -> dict[str, int]:
    counts: defaultdict[str, int] = defaultdict(int)
    for i in range(len(text) - 1):
        counts[text[i : i + 2]] += 1
    return counts
