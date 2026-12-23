"""Finds text that stayed where it was while the lines or clauses around it broke elsewhere.

Two files of one contract seldom break their lines at the same places. Then the
end of one clause turns up at the start of the next, and each clause seems to
have lost or gained words. Reading both documents as one long text shows that
those words did not go anywhere.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import pairwise, zip_longest

from lexnext.compare.hunks import Hunk, changed_ranges
from lexnext.compare.tokens import Token

_STEADY = 3
"""Content words in a row that must agree before a passage counts as unmoved."""


_SMALL = 4
"""With no more than this changed around them, fewer words are enough."""


def _heavy(tokens: Sequence[Token]) -> int:
    return sum(1 for t in tokens if not t.light)


def unmoved(
    old: Sequence[Sequence[Token]], new: Sequence[Sequence[Token]], old_text: str, new_text: str
) -> dict[int, int]:
    """Return where words of the old text are in the new one, by start position."""
    a = [t for unit in old for t in unit]
    b = [t for unit in new for t in unit]
    pairs: dict[int, int] = {}
    ranges = [[0, 0, 0, 0], *changed_ranges(a, b, old_text, new_text)]
    ranges.append([len(a), len(a), len(b), len(b)])
    for left, right in pairwise(ranges):
        same = a[left[1] : right[0]]
        heavy = _heavy(same)
        nearby = [_heavy(side[r[k] : r[k + 1]])
                  for r in (left, right) for side, k in ((a, 0), (b, 2))]  # fmt: skip
        if heavy >= _STEADY or (heavy and max(nearby) <= _SMALL):
            pairs.update(
                (x.start, y.start) for x, y in zip(same, b[left[3] : right[2]], strict=False)
            )
    return pairs


def without(hunk: Hunk, old_starts: set[int], new_starts: set[int]) -> list[Hunk]:
    """Return what is left of a difference once the unmoved words are taken out."""
    if not any(t.start in old_starts for t in hunk.before) and not any(
        t.start in new_starts for t in hunk.after
    ):
        return [hunk]
    olds = list(_runs(hunk.old, hunk.i1, hunk.i2, old_starts))
    news = list(_runs(hunk.new, hunk.j1, hunk.j2, new_starts))
    return [
        Hunk(hunk.old, hunk.new, *(o or (hunk.i2, hunk.i2)), *(n or (hunk.j2, hunk.j2)))
        for o, n in zip_longest(olds, news)
    ]


def _runs(
    tokens: Sequence[Token], start: int, end: int, dropped: set[int]
) -> Iterable[tuple[int, int]]:
    first = None
    for n in range(start, end):
        if tokens[n].start in dropped:
            if first is not None:
                yield first, n
            first = None
        elif first is None:
            first = n
    if first is not None:
        yield first, end
