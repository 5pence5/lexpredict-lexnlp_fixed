"""Find words that remain in both versions but are struck out in only one."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby

from lexnext import Document, Span
from lexnext.compare.describe import shorten
from lexnext.compare.hunks import shared
from lexnext.compare.known import Known
from lexnext.compare.model import Change, ClauseMatch, ClauseRef
from lexnext.compare.tokens import Token

# The usual comparison folds phrases and stems. Here the exact letters matter,
# including a single struck digit, currency sign or part of "shall not".
_WORD = re.compile(r"\w+|[^\w\s]")


def _marks(document: Document) -> bytearray:
    marks = bytearray(len(document.text))
    for a in document.annotations:
        if a.kind == "emphasis.strike":
            marks[a.start : a.end] = b"\1" * (a.end - a.start)
    return marks


def _words(text: str, refs: Sequence[ClauseRef]) -> tuple[list[Token], list[ClauseRef]]:
    words, clauses = [], []
    for ref in refs:
        for m in _WORD.finditer(text, ref.start, ref.end):
            words.append(Token(m.start(), m.end(), m[0], "word"))
            clauses.append(ref)
    return words, clauses


@dataclass(slots=True)
class _Run:
    old: ClauseRef
    new: ClauseRef
    before: Span
    after: Span
    added: bool

    def joins(self, other: _Run, old: str, new: str) -> bool:
        """Keep a phrase together even when each word has its own formatting run."""
        return (
            self.added == other.added
            and self.old == other.old
            and self.new == other.new
            and not old[self.before.end : other.before.start].strip()
            and not new[self.after.end : other.after.start].strip()
        )

    def change(self, old: str, new: str) -> Change:
        words = old[self.before.start : self.before.end]
        when = "now" if self.added else "no longer"
        return Change(
            kind="strike",
            direction="added" if self.added else "removed",
            substantive=True,
            old=self.before,
            new=self.after,
            old_text=words,
            new_text=new[self.after.start : self.after.end],
            old_value="plain" if self.added else "struck",
            new_value="struck" if self.added else "plain",
            old_clause=self.old,
            new_clause=self.new,
            summary=f"“{shorten(words)}” is {when} struck out.",
            rule="format.strike",
        )


def _runs(
    match: ClauseMatch,
    old: str,
    new: str,
    before: bytearray,
    after: bytearray,
    known: Known,
) -> Iterator[_Run]:
    left, a = _words(old, match.old)
    right, b = _words(new, match.new)
    pinned = known.pairs(left, right) if known else ()
    for i, j in shared(left, right, old, new, pinned):
        x, y = left[i], right[j]
        first = before[x.start : x.end]
        last = after[y.start : y.end]
        if first == last:
            continue
        start = 0
        for delta, group in groupby(range(len(first)), key=lambda k: last[k] - first[k]):
            end = max(group) + 1
            if delta:
                p = Span(x.start + start, x.start + end)
                q = Span(y.start + start, y.start + end)
                yield _Run(a[i], b[j], p, q, delta > 0)
            start = end


def strikes(
    old: Document, new: Document, matches: Sequence[ClauseMatch], known: Known
) -> Iterator[Change]:
    """Report changes to strikes separately from changes to the wording itself."""
    if not any(a.kind == "emphasis.strike" for d in (old, new) for a in d.annotations):
        return
    before, after = _marks(old), _marks(new)
    for match in matches:
        if not match.old or not match.new:
            continue
        if not any(
            bits.find(b"\1", ref.start, ref.end) >= 0
            for bits, refs in ((before, match.old), (after, match.new))
            for ref in refs
        ):
            continue
        pending = None
        for run in _runs(match, old.text, new.text, before, after, known):
            if pending and pending.joins(run, old.text, new.text):
                pending.before = Span(pending.before.start, run.before.end)
                pending.after = Span(pending.after.start, run.after.end)
            else:
                if pending:
                    yield pending.change(old.text, new.text)
                pending = run
        if pending:
            yield pending.change(old.text, new.text)
