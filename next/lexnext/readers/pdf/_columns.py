"""Finds columns and puts the text of a page into reading order.

A column gap is a strip without words that runs down past many lines, with
running text on both sides. The gap after a clause number and the gaps in a
table are strips too, but one side of them is narrow or mostly empty.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

from ._furniture import rows_of
from ._page import Box, Line, Table, Word, middle

_STEP: Final = 2.0
_SIGNING: Final = re.compile(
    r"_{4,}|\b(?:by|name|title|signed|signature|witness|date|its|"
    r"print name|for and on behalf)\b\s*:?",
    re.IGNORECASE,
)


@dataclass(slots=True, eq=False)
class Region:
    """One column of text, or a part of one."""

    items: list[Line | Table]


type _Thing = Word | Table


def read_regions(words: Sequence[Word], tables: Sequence[Table]) -> list[Region]:
    """Return the columns of a page in reading order, each split into lines."""
    if not words and not tables:
        return []
    things: list[_Thing] = [*words, *tables]
    size = middle([w.size for w in words]) or 10.0
    outer = min(_box(t).x0 for t in things), max(_box(t).x1 for t in things)
    regions = [_region(*part) for part in _split(things, size, 0, (outer[0], outer[1]))]
    return [r for r in regions if r.items]


def _box(thing: _Thing) -> Box:
    if isinstance(thing, Table):
        return thing.box
    return Box(thing.x0, thing.y0, thing.x1, thing.y1)


type _Edges = tuple[float | None, float | None]
type _Part = tuple[list[_Thing], _Edges]
"""The content of a column, and its edges if its words may not show them."""


def _split(things: list[_Thing], size: float, depth: int, edges: _Edges) -> list[_Part]:
    cut = _best_gap(things, size) if depth < 4 else None
    if cut is None:
        return [(things, edges)]
    x, top, bottom = cut
    above = [t for t in things if _middle_y(t) < top]
    below = [t for t in things if _middle_y(t) > bottom]
    inside = [t for t in things if top <= _middle_y(t) <= bottom]
    left = [t for t in inside if (_box(t).x0 + _box(t).x1) / 2 < x]
    right = [t for t in inside if (_box(t).x0 + _box(t).x1) / 2 >= x]
    if not left or not right:
        return [(things, edges)]
    out: list[_Part] = []
    west, east = edges
    if west is None:
        west = min(_box(t).x0 for t in things)
    if east is None:
        east = max(_box(t).x1 for t in things)
    few = len(rows_of([t for t in inside if isinstance(t, Word)])) < 12
    inner = min(_box(t).x0 for t in right) - size if few else None
    limits: tuple[tuple[list[_Thing], _Edges], ...] = (
        (above, (west, east)),
        (left, (None, inner)),
        (right, (None, east if few else None)),
        (below, (west, east)),
    )
    for part, limit in limits:
        if part:
            out += _split(part, size, depth + 1, limit)
    return out


def _middle_y(thing: _Thing) -> float:
    box = _box(thing)
    return (box.y0 + box.y1) / 2


def _best_gap(things: list[_Thing], size: float) -> tuple[float, float, float] | None:
    boxes = sorted((_box(t) for t in things), key=lambda b: b.y0)
    left, right = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
    width = right - left
    if width < 12 * size:
        return None
    half = 0.4 * size
    words = [(t, _middle_y(t)) for t in things if isinstance(t, Word)]
    lowest = max(b.y1 for b in boxes)
    best: tuple[float, float, float, float] | None = None
    x = left + 0.2 * width
    step = max(_STEP, width / 400)
    while x < right - 0.2 * width:
        blocks = [b for b in boxes if b.x0 < x + half and b.x1 > x - half]
        for top, bottom in _free(blocks, boxes[0].y0, lowest):
            if bottom - top < 4 * size:
                continue
            score = _score(words, x, top, bottom, left, right, size)
            if score and (best is None or score > best[0]):
                best = (score, x, top, bottom)
        x += step
    return best[1:] if best else None


def _free(blocks: Sequence[Box], top: float, bottom: float) -> list[tuple[float, float]]:
    gaps: list[tuple[float, float]] = []
    here = top
    for block in blocks:
        if block.y0 > here:
            gaps.append((here, block.y0))
        here = max(here, block.y1)
    if bottom > here:
        gaps.append((here, bottom))
    return gaps


def _score(
    words: Sequence[tuple[Word, float]],
    x: float,
    top: float,
    bottom: float,
    left: float,
    right: float,
    size: float,
) -> float:
    inside = [word for word, middle_y in words if top <= middle_y <= bottom]
    west = [w for w in inside if w.x1 <= x]
    east = [w for w in inside if w.x0 >= x]
    if len(west) < 6 or len(east) < 6:
        return 0.0
    rows_w, rows_e = rows_of(west), rows_of(east)
    shared_top = max(rows_w[0].y0, rows_e[0].y0)
    shared_bottom = min(rows_w[-1].y1, rows_e[-1].y1)
    overlap = shared_bottom - shared_top
    if min(len(rows_w), len(rows_e)) < 3 or overlap < 3 * size:
        return 0.0
    edge_w, edge_e = max(w.x1 for w in west), min(w.x0 for w in east)
    full_w = _fullness([r.words for r in rows_w], left, edge_w)
    full_e = _fullness([r.words for r in rows_e], edge_e, right)
    signing = _is_signing(west) and _is_signing(east)
    if not signing:
        if min(len(rows_w), len(rows_e)) < 5 or min(full_w, full_e) < 0.55:
            return 0.0
        if min(edge_w - left, right - edge_e) < 0.25 * (right - left):
            return 0.0
        if min(middle([len(r.words) for r in rows]) for rows in (rows_w, rows_e)) < 4:
            return 0.0
        if _is_grid([r.words for r in rows_w], size) or _is_grid([r.words for r in rows_e], size):
            return 0.0
    gap = min(edge_e - edge_w, 4 * size)
    return overlap * (1 + 0.2 * gap / size) * (1.0 if signing else min(full_w, full_e))


def _fullness(rows: Sequence[Sequence[Word]], left: float, right: float) -> float:
    """Return how much of the width the usual row covers."""
    width = max(1.0, right - left)
    shares = sorted((max(w.x1 for w in row) - min(w.x0 for w in row)) / width for row in rows)
    return shares[len(shares) // 2]


def _is_grid(rows: Sequence[Sequence[Word]], size: float) -> bool:
    """Return whether most rows have wide gaps in them, as the rows of a table do."""
    gapped = 0
    for row in rows:
        gaps = [b.x0 - a.x1 for a, b in pairwise(row)]
        # The first gap may follow a clause number.
        gapped += any(g > 1.3 * size for g in gaps[1 if len(row[0].text) < 7 else 0 :])
    return gapped > 0.4 * len(rows)


def _is_signing(words: Sequence[Word]) -> bool:
    text = " ".join(w.text for w in words)
    return len(text) < 600 and len(_SIGNING.findall(text)) >= 2


def _region(things: list[_Thing], edges: _Edges) -> Region:
    words = [t for t in things if isinstance(t, Word)]
    items: list[Line | Table] = [t for t in things if isinstance(t, Table)]
    if words:
        left, right = min(w.x0 for w in words), max(w.x1 for w in words)
        left = left if edges[0] is None else min(left, edges[0])
        right = right if edges[1] is None else max(right, edges[1])
        lines = [Line(r.words, left, right) for r in rows_of(words)]
        for line in lines:
            _mark_raised(line)
        _set_leading(lines)
        items += lines
    items.sort(key=lambda i: i.box.y0 if isinstance(i, Table) else i.y0)
    return Region(items)


def _mark_raised(line: Line) -> None:
    size = max(w.size for w in line.words)
    base = middle([w.base for w in line.words if w.size >= 0.82 * size])
    for word in line.words:
        word.raised = word.size < 0.82 * size and base - word.base > 0.15 * size


def _set_leading(lines: list[Line]) -> None:
    """Measure the usual line distance from lines that clearly continue a sentence."""
    steps = [
        b.base - a.base
        for a, b in pairwise(lines)
        if b.words[0].text[:1].islower()
        and not a.text.endswith((".", ":", ";"))
        and b.base - a.base < 4 * a.size
    ]
    if len(steps) < 2:
        steps = [b.base - a.base for a, b in pairwise(lines)]
        steps = sorted(s for s in steps if s > 0.8 * lines[0].size)[: max(1, len(steps) // 4)]
    leading = middle(steps) or 1.2 * lines[0].size
    for line in lines:
        line.leading = min(leading, 2.5 * line.size)
