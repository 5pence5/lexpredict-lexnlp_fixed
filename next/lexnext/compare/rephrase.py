"""Recognises sentences that were rebuilt but still say the same."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Sequence, Set
from itertools import groupby

from lexnext.compare.classify import Finding
from lexnext.compare.hunks import Hunk
from lexnext.compare.lexicon import GATE_FRAME, PREAMBLE
from lexnext.compare.tokens import Token, stem

_MODALS = frozenset({"shall", "may", "may not"})
_FRAME = frozenset(GATE_FRAME | {stem(w) for w in GATE_FRAME})
_OPENERS = frozenset(PREAMBLE | {stem(w) for w in PREAMBLE} | {"this agreement"})
_STOP = re.compile(r"[.;](?=\s)")


def rephrased(
    hunks: Sequence[Hunk], old_text: str, new_text: str, parties: Set[str]
) -> Iterator[tuple[list[Hunk], Finding]]:
    """Yield groups of differences in one sentence that together change nothing."""
    ends = [m.start() for m in _STOP.finditer(old_text, *_reach(hunks))] if hunks else []

    def sentence(hunk: Hunk) -> int:
        position = hunk.before[0].start if hunk.before else _anchor(hunk)
        return sum(1 for e in ends if e < position)

    for _, group in groupby(hunks, key=sentence):
        items = list(group)
        for test in (_voice, _gate, _reordered, _preamble):
            found = test(items, old_text, new_text, parties)
            if found:
                yield (
                    found,
                    Finding(
                        "wording",
                        "changed",
                        False,
                        f"words.{test.__name__.strip('_')}",
                        found[0].old[found[0].i1 : found[-1].i2],
                        found[0].new[found[0].j1 : found[-1].j2],
                    ),
                )
                break


def _reach(hunks: Sequence[Hunk]) -> tuple[int, int]:
    old = hunks[0].old
    return (min(t.start for t in old), max(t.end for t in old)) if old else (0, 0)


def _anchor(hunk: Hunk) -> int:
    if not hunk.old:
        return 0
    return hunk.old[hunk.i1].start if hunk.i1 < len(hunk.old) else hunk.old[-1].end


def _root(token: Token) -> str:
    key = token.key.removeprefix("term:")
    return key if token.value or token.refs or token.kind == "term" else key[:5]


def _runs(items: list[Hunk]) -> Iterator[list[Hunk]]:
    """Yield consecutive differences, longest runs first."""
    for size in range(len(items), 0, -1):
        for start in range(len(items) - size + 1):
            yield items[start : start + size]


def _bags(run: list[Hunk]) -> tuple[Counter[str], Counter[str]]:
    gone = Counter(_root(t) for h in run for t in h.before if not t.light)
    came = Counter(_root(t) for h in run for t in h.after if not t.light)
    return gone, came


def _voice(items: list[Hunk], _old: str, _new: str, parties: Set[str]) -> list[Hunk] | None:
    """Active turned passive or back: same words, and the same party still acts."""
    for run in _runs(items[:8]):
        gone, came = _bags(run)
        if not gone or gone != came:
            continue
        old, new = run[0].old, run[0].new
        i1, i2 = max(0, run[0].i1 - 3), min(len(old), run[-1].i2 + 4)
        j1, j2 = max(0, run[0].j1 - 3), min(len(new), run[-1].j2 + 4)
        was, now = _agent(old[i1:i2], parties), _agent(new[j1:j2], parties)
        if now and not was and _subject(old[i1:i2], parties) == now:
            return run
        if was and not now and _subject(new[j1:j2], parties) == was:
            return run
    return None


def _named(token: Token, parties: Set[str]) -> bool:
    return token.key.removeprefix("term:") in parties


def _agent(tokens: Sequence[Token], parties: Set[str]) -> str | None:
    """Return the party after "by"."""
    for n, token in enumerate(tokens):
        if token.key == "by":
            following = next((t for t in tokens[n + 1 : n + 4] if not t.light), None)
            if following and _named(following, parties):
                return following.key
    return None


def _subject(tokens: Sequence[Token], parties: Set[str]) -> str | None:
    """Return the party in front of the first verb of duty."""
    for n, token in enumerate(tokens):
        if token.key in _MODALS:
            named = [t for t in tokens[max(0, n - 3) : n] if _named(t, parties)]
            return named[-1].key if named else None
    return None


def _gate(items: list[Hunk], _old: str, _new: str, _parties: Set[str]) -> list[Hunk] | None:
    """Both forbid something unless a step is taken, in different words."""

    def gated(tokens: Sequence[Token]) -> bool:
        keys = {t.key for t in tokens}
        denies = bool(keys & {"not", "no", "neither", "may not", "nor"})
        opens = bool(keys & {"unless", "except", "without"})
        return (denies and opens) or ("only" in keys and not denies)

    gone, came = _bags(items)
    words = {t.key for h in items for t in (*h.before, *h.after) if not t.light}
    if not gone or not came or not words <= _FRAME:
        return None
    old, new = items[0].old, items[0].new
    a = old[max(0, items[0].i1 - 12) : items[-1].i2 + 12]
    b = new[max(0, items[0].j1 - 12) : items[-1].j2 + 12]
    return items if gated(a) and gated(b) else None


def _preamble(items: list[Hunk], _old: str, _new: str, _parties: Set[str]) -> list[Hunk] | None:
    """Find openers such as "the parties acknowledge and agree that"."""
    for run in _runs(items[:4]):
        keys = {t.key for h in run for t in (*h.before, *h.after)}
        if len(keys) >= 3 and keys <= _OPENERS:
            return run
    return None


def _reordered(
    items: list[Hunk], old_text: str, new_text: str, _parties: Set[str]
) -> list[Hunk] | None:
    """Find the same items of a list in another order."""

    def listed(tokens: Sequence[Token], text: str) -> bool:
        if not tokens:
            return True
        around = (
            text[max(0, tokens[0].start - 6) : tokens[0].start]
            + text[tokens[-1].end : tokens[-1].end + 5]
        )
        return bool(re.search(r",|\b(?:and|or)\b", around))

    for run in _runs(items[:8]):
        gone, came = _bags(run)
        joins = {"and", "or"}
        a = Counter({k: v for k, v in gone.items() if k not in joins})
        b = Counter({k: v for k, v in came.items() if k not in joins})
        if (
            a
            and a == b
            and all(listed(h.before, old_text) and listed(h.after, new_text) for h in run)
        ):
            return run
    return None
