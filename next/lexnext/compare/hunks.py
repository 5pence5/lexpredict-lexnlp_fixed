"""Finds the smallest passages that differ between two token sequences."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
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


def diff(
    old: Sequence[Token], new: Sequence[Token], old_text: str | None = None, new_text: str = ""
) -> list[Hunk]:
    """Return the differing passages, joining those split by chance matches."""
    matcher = SequenceMatcher(None, [t.key for t in old], [t.key for t in new], autojunk=False)
    raw = [[i1, i2, j1, j2] for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal"]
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
    if old_text is not None:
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


def overlap(a: Sequence[Token], b: Sequence[Token]) -> float:
    """Return the share of the smaller passage's content found in the other."""
    x = Counter(t.key for t in a if not t.light)
    y = Counter(t.key for t in b if not t.light)
    small = min(x.total(), y.total())
    return (x & y).total() / small if small else 0.0
