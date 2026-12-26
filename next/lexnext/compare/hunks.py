"""Finds the smallest passages that differ between two token sequences."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from lexnext.compare.tokens import Token


@dataclass(slots=True, eq=False)
class Hunk:
    """A run of old tokens that became a run of new tokens. Either may be empty."""

    old: Sequence[Token]
    new: Sequence[Token]
    i1: int
    i2: int
    j1: int
    j2: int

    @property
    def before(self) -> Sequence[Token]:
        """The old tokens that changed."""
        return self.old[self.i1 : self.i2]

    @property
    def after(self) -> Sequence[Token]:
        """The new tokens that changed."""
        return self.new[self.j1 : self.j2]


def _heavy(tokens: Sequence[Token]) -> int:
    return sum(1 for t in tokens if not t.light)


def _last_mark(text: str, position: int) -> str:
    return text[max(0, position - 12) : position].rstrip()[-1:]


def _slide(tokens: Sequence[Token], start: int, end: int, low: int, text: str) -> int:
    """Return how far left to move a one-sided passage so that it starts with a sentence.

    "A. B. C." against "A. C." can be read as dropping "B. " or ". B". The
    shift is valid while the token before the passage equals its last one.
    """
    steps = 0
    while True:
        before = _last_mark(text, tokens[start - steps].start)
        if before in {"", ".", ";", ":"}:
            return steps
        if start - steps - 1 < low or tokens[start - steps - 1].key != tokens[end - steps - 1].key:
            return 0
        steps += 1


_COSTLY = 2_000_000
"""Pairs of equal tokens above which a passage is compared by sentence first."""


def changed_ranges(
    old: Sequence[Token], new: Sequence[Token], old_text: str, new_text: str
) -> Iterator[list[int]]:
    """Yield the ranges that differ as ``[i1, i2, j1, j2]``.

    The matcher takes time in proportion to the pairs of equal tokens, so very
    repetitive text is first compared sentence by sentence.
    """
    a, b = [t.key for t in old], [t.key for t in new]
    if _cost(a, b) <= _COSTLY:
        yield from _ranges(a, b)
        return
    size = min(len(a), len(b))
    head = next((n for n in range(size) if a[n] != b[n]), size)
    left = size - head
    tail = next((n for n in range(left) if a[-1 - n] != b[-1 - n]), left)
    middle = a[head : len(a) - tail], b[head : len(b) - tail]
    if _cost(*middle) <= _COSTLY:
        yield from ([i1 + head, i2 + head, j1 + head, j2 + head]
                    for i1, i2, j1, j2 in _ranges(*middle))  # fmt: skip
        return
    parts_old = _sentences(old, old_text, head, len(a) - tail)
    parts_new = _sentences(new, new_text, head, len(b) - tail)
    whole_old = [tuple(a[x:y]) for x, y in parts_old]
    whole_new = [tuple(b[x:y]) for x, y in parts_new]
    ends = (len(a) - tail, len(b) - tail)
    for i1, i2, j1, j2 in _ranges(whole_old, whole_new):
        x1, y1 = (p[n][0] if n < len(p) else e
                  for p, n, e in ((parts_old, i1, ends[0]), (parts_new, j1, ends[1])))  # fmt: skip
        x2 = parts_old[i2 - 1][1] if i2 > i1 else x1
        y2 = parts_new[j2 - 1][1] if j2 > j1 else y1
        if _cost(a[x1:x2], b[y1:y2]) > _COSTLY:
            yield [x1, x2, y1, y2]
            continue
        for p1, p2, q1, q2 in _ranges(a[x1:x2], b[y1:y2]):
            yield [x1 + p1, x1 + p2, y1 + q1, y1 + q2]


def _cost(a: Sequence[str], b: Sequence[str]) -> int:
    count = Counter(b)
    return sum(count[key] for key in a)


def _ranges[T: (str, tuple[str, ...])](a: Sequence[T], b: Sequence[T]) -> Iterator[list[int]]:
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            yield [i1, i2, j1, j2]


def _sentences(tokens: Sequence[Token], text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split a range of tokens where a full stop or semicolon stands between two of them."""
    found = []
    first = start
    for n in range(start, end):
        last = n + 1 == end
        if last or set(".;") & set(text[tokens[n].end : tokens[n + 1].start]):
            found.append((first, n + 1))
            first = n + 1
    return found


def _between(
    old: Sequence[Token],
    new: Sequence[Token],
    old_text: str,
    new_text: str,
    pinned: Sequence[tuple[int, int]],
) -> Iterator[list[int]]:
    """Yield the ranges that differ between words that are known to be the same."""
    i = j = 0
    for a, b in (*pinned, (len(old), len(new))):
        if a > i or b > j:
            for i1, i2, j1, j2 in changed_ranges(old[i:a], new[j:b], old_text, new_text):
                yield [i + i1, i + i2, j + j1, j + j2]
        i, j = a + 1, b + 1


def shared(
    old: Sequence[Token],
    new: Sequence[Token],
    old_text: str,
    new_text: str,
    pinned: Sequence[tuple[int, int]],
) -> Iterator[tuple[int, int]]:
    """Yield matching token positions between edits, respecting a redline's known pairs."""
    i = j = 0
    for i1, i2, j1, j2 in _between(old, new, old_text, new_text, pinned):
        yield from zip(range(i, i1), range(j, j1), strict=True)
        i, j = i2, j2
    yield from zip(range(i, len(old)), range(j, len(new)), strict=True)


def diff(
    old: Sequence[Token],
    new: Sequence[Token],
    old_text: str,
    new_text: str,
    *,
    slide: bool = True,
    pinned: Sequence[tuple[int, int]] = (),
) -> list[Hunk]:
    """Return the differing passages, joining those split by chance matches.

    ``pinned`` holds the positions of words that are known to be the same.
    """
    raw = _between(old, new, old_text, new_text, pinned)
    slide = slide and not pinned
    joined: list[list[int]] = []
    for item in raw:
        if joined:
            last = joined[-1]
            gap = old[last[1] : item[0]]
            size = _heavy(gap)
            around = min(
                max(_heavy(old[last[0] : last[1]]), _heavy(new[last[2] : last[3]])),
                max(_heavy(old[item[0] : item[1]]), _heavy(new[item[2] : item[3]])),
            )
            valued = any(t.value or t.refs for t in gap)
            if (size == 0 and len(gap) <= 3) or (size <= 2 and around > 2 * size and not valued):
                last[1], last[3] = item[1], item[3]
                continue
        joined.append(list(item))
    if slide:
        low_old = low_new = 0
        for item in joined:
            i1, i2, j1, j2 = item
            shift = 0
            if i1 == i2:
                shift = min(_slide(new, j1, j2, low_new, new_text), i1 - low_old)
            elif j1 == j2:
                shift = min(_slide(old, i1, i2, low_old, old_text), j1 - low_new)
            item[:] = [n - shift for n in item]
            low_old, low_new = i2, j2
    return [Hunk(old, new, *item) for item in joined]


def in_order(a: Sequence[Token], b: Sequence[Token]) -> float:
    """Return the share of the smaller passage found in the other in runs of three or more words."""
    x, y = ([t.key for t in side if not t.light] for side in (a, b))
    if not x or not y or _cost(x, y) > _COSTLY:
        return overlap(a, b)
    blocks = SequenceMatcher(None, x, y, autojunk=False).get_matching_blocks()
    return sum(m.size for m in blocks if m.size >= 3) / min(len(x), len(y))


def overlap(a: Sequence[Token], b: Sequence[Token]) -> float:
    """Return the share of the smaller passage's content found in the other."""
    x = Counter(t.key for t in a if not t.light)
    y = Counter(t.key for t in b if not t.light)
    small = min(x.total(), y.total())
    return (x & y).total() / small if small else 0.0
