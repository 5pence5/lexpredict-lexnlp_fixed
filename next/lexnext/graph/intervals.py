# SPDX-License-Identifier: MIT
"""Indexes for overlapping and enclosing passages in a contract."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import pairwise
from operator import itemgetter
from typing import Final

from .facts import Range

_MAX_DEPTH: Final = 12  # keep a short list of the open spans at each boundary
_START: Final = itemgetter(0)


class Within[T]:
    """Find overlapping facts in reading order, even alongside a very long fact."""

    def __init__(self, items: Iterable[tuple[int, int, T]]) -> None:
        self._items = sorted(items, key=lambda i: (i[0], i[1]))
        self._starts = [i[0] for i in self._items]
        self._ends = [i[1] for i in self._items]
        # Usually both ends are in order, so two binary searches suffice.
        # When facts nest, keep the furthest end in each half of the list.
        self._last: list[int] = []
        if any(a > b for a, b in pairwise(self._ends)):
            size = 1 << (len(self._items) - 1).bit_length()
            self._last = [-1] * (2 * size)
            self._last[size : size + len(self._ends)] = self._ends
            for i in range(size - 1, 0, -1):
                self._last[i] = max(self._last[2 * i], self._last[2 * i + 1])

    def overlapping(self, start: int, end: int) -> list[tuple[int, int, T]]:
        """Return spans sharing at least one character with a nonempty range."""
        stop = bisect_left(self._starts, end)
        if not self._last:
            return self._items[bisect_right(self._ends, start) : stop]
        out = []
        pending = [(1, 0, len(self._last) // 2)]
        while pending:
            node, lo, hi = pending.pop()
            if lo >= stop or self._last[node] <= start:
                continue
            if hi - lo == 1:
                out.append(self._items[lo])
            else:
                mid = (lo + hi) // 2
                pending.append((2 * node + 1, mid, hi))
                pending.append((2 * node, lo, mid))
        return out


class Smallest[T]:
    """Return the shortest containing span. Ties follow input order."""

    def __init__(self, items: Sequence[tuple[int, int, T]]) -> None:
        """Take ranges, the preferred one of two equally long ones first."""
        self._by_size = sorted(items, key=lambda i: i[1] - i[0])
        opens: dict[int, list[int]] = defaultdict(list)
        closes: dict[int, list[int]] = defaultdict(list)
        for i, (start, end, _) in enumerate(self._by_size):
            if start < end:
                opens[start].append(i)
                closes[end].append(i)
        self._cuts = sorted(opens.keys() | closes.keys())
        self._around: list[tuple[int, ...]] = []
        self._dense: _Dense[T] | None = None
        now: set[int] = set()
        for cut in self._cuts:
            now.difference_update(closes.get(cut, ()))
            now.update(opens.get(cut, ()))
            if len(now) > _MAX_DEPTH:
                # Copying every open span at every boundary would take
                # quadratic space in a deeply nested document.
                self._around.clear()
                self._cuts.clear()
                del opens, closes
                self._dense = _Dense(self._by_size)
                return
            self._around.append(tuple(sorted(now)))

    def around(self, start: int, end: int) -> T | None:
        """Return the smallest range that holds this one, which must not be empty."""
        if self._dense is not None:
            return self._dense.around(start, end)
        place = bisect_right(self._cuts, start) - 1
        if place >= 0:
            for i in self._around[place]:
                if end <= self._by_size[i][1]:
                    return self._by_size[i][2]
        return None


class _Dense[T]:
    """Index a dense collection of spans in preference order.

    Each branch records whether a span can cover the query. At each start,
    keep the furthest end reached so far. This takes at most O(n log n) space even
    for a contract nested many levels deep.
    """

    def __init__(self, items: Sequence[tuple[int, int, T]]) -> None:
        self._by_size = items
        self._size = 1 << max(0, len(self._by_size) - 1).bit_length()
        self._coverage: list[list[Range]] = [[] for _ in range(2 * self._size)]
        positions = [(s, -e, i) for i, (s, e, _) in enumerate(self._by_size)]
        for start, neg_end, i in sorted(positions):
            place = start, -neg_end
            node = self._size + i
            while node:
                seen = self._coverage[node]
                if seen and seen[-1][1] >= place[1]:
                    break  # a previous span already covers this one in all ancestors too
                seen.append(place)
                node //= 2

    def _covers(self, node: int, start: int, end: int) -> bool:
        ranges = self._coverage[node]
        pos = bisect_right(ranges, start, key=_START)
        return pos > 0 and ranges[pos - 1][1] >= end

    def around(self, start: int, end: int) -> T | None:
        """Return the smallest range that holds this one, which must not be empty."""
        node = 1
        if not self._covers(node, start, end):
            return None
        while node < self._size:
            node *= 2
            if not self._covers(node, start, end):
                node += 1
        return self._by_size[node - self._size][2]
