"""Recognises sentences that were rebuilt but still say the same."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Sequence, Set
from itertools import groupby

from lexnext.compare.classify import Finding
from lexnext.compare.hunks import Hunk
from lexnext.compare.lexicon import ACKNOWLEDGING, COUNTERPARTS, GATE_FRAME, PREAMBLE
from lexnext.compare.tokens import Token, stem

_MODALS = frozenset({"shall", "may", "may not"})
_FRAME = frozenset(GATE_FRAME | {stem(w) for w in GATE_FRAME})
_OPENERS = frozenset(PREAMBLE | {stem(w) for w in PREAMBLE} | {"this agreement"})
_AGREES = frozenset(ACKNOWLEDGING | {stem(w) for w in ACKNOWLEDGING})
_SIGNING = frozenset(COUNTERPARTS | {stem(w) for w in COUNTERPARTS})
_RANKED = re.compile(r"(?i)\b(?:order|priorit|preced|prevail|first|sequence|applied|respectively)")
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
        for test in (_voice, _gate, _reordered, _preamble, _counterparts):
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
    whole = token.value or token.refs or token.kind == "term" or ":" in key
    return key if whole else key[:5]


def _runs(items: list[Hunk]) -> Iterator[list[Hunk]]:
    """Yield consecutive differences, longest runs first."""
    for size in range(len(items), 0, -1):
        for start in range(len(items) - size + 1):
            yield items[start : start + size]


def _weighty(token: Token) -> bool:
    return not token.light and token.key != "shall"


def _bags(run: list[Hunk]) -> tuple[Counter[str], Counter[str]]:
    gone = Counter(_root(t) for h in run for t in h.before if _weighty(t))
    came = Counter(_root(t) for h in run for t in h.after if _weighty(t))
    return gone, came


def _voice(items: list[Hunk], _old: str, _new: str, parties: Set[str]) -> list[Hunk] | None:
    """Active turned passive or back: same words, and the same party still acts."""
    for run in _runs(items[:8]):
        gone, came = _bags(run)
        if not gone or gone != came:
            continue
        old, new = run[0].old, run[0].new
        was = {a for h in run if (a := _agent(old, h.i1, h.i2, parties))}
        now = {a for h in run if (a := _agent(new, h.j1, h.j2, parties))}
        before = _subjects(old[max(0, run[0].i1 - 6) : run[-1].i2 + 4], parties)
        after = _subjects(new[max(0, run[0].j1 - 6) : run[-1].j2 + 4], parties)
        if (now and not was and now <= before) or (was and not now and was <= after):
            return run
        passive_old = any(t.key == "be" for h in run for t in h.before)
        passive_new = any(t.key == "be" for h in run for t in h.after)
        others = {t.key for h in items if h not in run for t in (*h.before, *h.after)}
        if not was and not now and passive_old != passive_new and "by" not in others:
            # "Records shall be kept" against "the Company shall keep records": nobody
            # named before is replaced, because the names on both sides are the same.
            return run
    return None


def _named(token: Token, parties: Set[str]) -> bool:
    return token.key.removeprefix("term:") in parties


def _agent(tokens: Sequence[Token], start: int, end: int, parties: Set[str]) -> str | None:
    """Return the party after a "by" that is part of the change."""
    for n in range(start, end):
        if tokens[n].key == "by":
            following = next((t for t in tokens[n + 1 : n + 4] if not t.light), None)
            if following and _named(following, parties):
                return following.key
    return None


def _subjects(tokens: Sequence[Token], parties: Set[str]) -> set[str]:
    """Return the parties just in front of a verb of duty."""
    found: set[str] = set()
    for n, token in enumerate(tokens):
        if token.key in _MODALS:
            found |= {t.key for t in tokens[max(0, n - 5) : n] if _named(t, parties)}
    return found


def _gate(items: list[Hunk], _old: str, _new: str, _parties: Set[str]) -> list[Hunk] | None:
    """Both forbid something unless a step is taken, in different words."""

    def denied(keys: Set[str]) -> bool:
        return bool(keys & {"not", "no", "neither", "may not", "nor"})

    def gated(changed: Set[str], around: Set[str]) -> bool:
        if denied(changed):
            return bool(changed & {"unless", "except", "without"})
        if denied(around):
            return False
        demands = {"written", "shall", "change"} <= around
        return demands or bool(changed & {"only", "requir", "need"})

    def bare(tokens: Sequence[Token]) -> Counter[str]:
        return Counter(_root(t) for t in tokens if not t.light and t.key not in _FRAME)

    gone, came = _bags(items)
    if not gone or not came:
        return None
    before = bare([t for h in items for t in h.before])
    after = bare([t for h in items for t in h.after])
    if before != after:
        return None
    old, new = items[0].old, items[0].new
    a = old[max(0, items[0].i1 - 12) : items[-1].i2 + 12]
    b = new[max(0, items[0].j1 - 12) : items[-1].j2 + 12]
    out = {t.key for h in items for t in h.before}
    into = {t.key for h in items for t in h.after}
    steps = {"or", "oral", "orally", "consent", "approval", "unreasonably", "withhold"}
    if (out ^ into) & steps:
        return None
    if not gated(out, {t.key for t in a}) or not gated(into, {t.key for t in b}):
        return None
    return items if denied(out) or denied(into) else None


def _counterparts(items: list[Hunk], _old: str, _new: str, parties: Set[str]) -> list[Hunk] | None:
    """Wording about signing in counterparts has no effect on what was agreed."""
    old, new = items[0].old, items[0].new
    a = old[max(0, items[0].i1 - 15) : items[-1].i2 + 15]
    b = new[max(0, items[0].j1 - 15) : items[-1].j2 + 15]
    changed = [t for h in items for t in (*h.before, *h.after)]
    plain = not any(t.value or t.refs or t.key in {"not", "no", "may not"} for t in changed)
    named = any(_named(t, parties) and t.key != "party" for t in changed)
    both = all(any(t.key == "counterpart" for t in side) for side in (a, b))
    known = all(t.light or t.key.removeprefix("term:") in _SIGNING for t in changed)
    heavy = {t.key for t in changed if not t.light} - {"any", "all", "each", "one", "number:1"}
    return items if both and plain and known and heavy and not named else None


_LEADS = frozenset({"on", "upon", "after", "before", "during", "within", "in", "at", "if", "for"})


def _adverbial(hunk: Hunk, parties: Set[str]) -> bool:
    """Return whether a passage is a phrase such as "upon termination" that can stand anywhere."""
    tokens = [*hunk.before, *hunk.after]
    return tokens[0].key in _LEADS and not any(_named(t, parties) for t in tokens)


def _preamble(items: list[Hunk], _old: str, _new: str, _parties: Set[str]) -> list[Hunk] | None:
    """Find openers such as "the parties acknowledge and agree that"."""
    for run in _runs(items[:4]):
        keys = {t.key for h in run for t in (*h.before, *h.after)}
        if len(keys) >= 3 and keys <= _OPENERS and keys & _AGREES:
            return run
    return None


def _reordered(
    items: list[Hunk], old_text: str, new_text: str, parties: Set[str]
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

    start = items[0].old[max(0, items[0].i1 - 30) : items[-1].i2 + 30]
    if start and _RANKED.search(old_text[start[0].start : start[-1].end]):
        return None
    for run in _runs(items[:8]):
        gone, came = _bags(run)
        joins = {"and", "or"}
        a = Counter({k: v for k, v in gone.items() if k not in joins})
        b = Counter({k: v for k, v in came.items() if k not in joins})
        if (
            a
            and a == b
            and all(
                (listed(h.before, old_text) and listed(h.after, new_text)) or _adverbial(h, parties)
                for h in run
            )
        ):
            return run
    return None
