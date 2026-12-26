# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001 - quotation marks and dashes are matched on purpose
"""Apply amendments to a contract, and keep track of where every word came from.

The rule is never to guess. When a clause or some wording cannot be found, or
could be in two places, the text stays as it was and the instruction is
reported as a problem. Quoted old wording may differ from the contract in white
space, in the style of its quotation marks and in how a redaction is written;
the change then says so. Any other difference is a problem.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import functools
import json
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, Literal

from .amend_find import in_contents, numbered, part
from .amend_read import Amendment, Instruction, Op, dates_in, labels_in, normal_label
from .amend_title import amended_title, clash, own_title
from .facts import Clause, Fact, Facts, Party, Range, Reference, Term
from .marked import Edit, find_edits

type Origin = tuple[str, int, int]  # document, start and end
type Code = Literal[
    "clause_not_found",
    "clause_ambiguous",
    "clause_exists",
    "old_wording_not_found",
    "old_wording_ambiguous",
    "old_wording_redacted",
    "term_not_found",
    "term_ambiguous",
    "term_exists",
    "place_unclear",
    "wording_elsewhere",
    "not_mechanical",
    "other_document",
    "not_in_effect",
    "no_effective_date",
]


@dataclass(frozen=True, slots=True)
class Segment:
    """A run of the consolidated text, copied from ``doc`` at ``source``.

    ``doc`` is ``None`` for white space that was added to join two pieces.
    """

    start: int
    end: int
    doc: str | None
    source: int = 0

    @property
    def generated(self) -> bool:
        """Whether this is white space that no document has."""
        return self.doc is None


@dataclass(frozen=True, slots=True, kw_only=True)
class Change:
    """An instruction that was applied."""

    instruction: Instruction
    doc: str  # the amending document
    clause: str | None  # id of the clause it changed or added
    label: str | None
    before: tuple[Origin, ...] = ()  # where the removed words came from
    after: tuple[Origin, ...] = ()  # where the new words came from
    at: Range | None = None  # the new words in the consolidated text, if they are still there
    loose: bool = False  # old wording matched apart from spacing, quote marks or redactions
    notes: tuple[str, ...] = ()
    touched: tuple[str, ...] = ()  # clause ids at the time of the edit, including parents
    written: tuple[Range, ...] = ()  # surviving runs of this edit, including joining space


@dataclass(frozen=True, slots=True, kw_only=True)
class Problem:
    """An instruction that was not applied, and why."""

    instruction: Instruction
    doc: str
    code: Code
    reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Consolidated:
    """The contract as amended."""

    doc: str  # id of the base contract
    text: str
    segments: tuple[Segment, ...]
    changes: tuple[Change, ...] = ()
    problems: tuple[Problem, ...] = ()
    clauses: tuple[Clause, ...] = ()  # with ranges in ``text``
    term_ranges: tuple[tuple[str, Range], ...] = ()  # candidates checked against the new wording
    _starts: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _sources: dict[str, _Sources] = field(init=False, repr=False, compare=False)
    _outline: _Outline | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_doc: dict[str, list[Segment]] = {}
        for s in self.segments:
            if s.doc is not None:
                by_doc.setdefault(s.doc, []).append(s)
        object.__setattr__(self, "_starts", tuple(s.start for s in self.segments))
        object.__setattr__(self, "_sources", {k: _Sources(v) for k, v in by_doc.items()})

    def origin(self, start: int, end: int) -> list[Origin]:
        """Where a range of the consolidated text was copied from. Added white space is left out."""
        if not 0 <= start <= end <= len(self.text):
            raise ValueError(f"range {start}:{end} is not inside the text")
        if start == end:
            return []
        out: list[Origin] = []
        first = max(0, bisect_right(self._starts, start) - 1)
        for index in range(first, len(self.segments)):
            s = self.segments[index]
            if s.start >= end:
                break
            low, high = max(start, s.start), min(end, s.end)
            if s.doc is not None and low < high:
                out.append((s.doc, s.source + low - s.start, s.source + high - s.start))
        return out

    def locate(self, doc: str, start: int, end: int) -> Range | None:
        """Where a range of a source document is now, or ``None`` if it is no longer there whole.

        Wording that was put in several places gives the first. ``places`` gives all.
        """
        return next(iter(self.places(doc, start, end)), None)

    def places(self, doc: str, start: int, end: int) -> list[Range]:
        """Every place where a range of a source document stands whole, in order."""
        sources = self._sources.get(doc)
        return sources.find(start, end) if sources and start < end else []

    def find(
        self, label: str | None, term: str | None = None, *, exact: bool = False
    ) -> Range | None:
        """Where a clause, or the definition of a term in it, stands now.

        For "9.2(c)" with no such paragraph this gives clause 9.2, unless ``exact``
        is set. ``None`` means that nothing fits, or that several places fit equally well.
        """
        work = self._outline
        if work is None:
            work = _Outline(self)
            object.__setattr__(self, "_outline", work)
        found: _Mark | None = None
        wanted = label or ""
        while wanted:
            marks = _look_up(work, wanted)
            if len(marks) > 1:
                return None
            if marks:
                found = marks[0]
                break
            if exact:
                return None
            shorter = re.sub(r"\s*\([^()]*\)$", "", wanted)
            wanted = shorter if shorter != wanted else ""
        if term:
            try:
                return _definition(work, term, found)
            except _NotApplied:
                pass
        return (found.start, found.end) if found else None


class _Sources:
    """The segments of one document in source order."""

    __slots__ = ("ends", "segments", "starts")

    def __init__(self, segments: Iterable[Segment]) -> None:
        self.segments = sorted(segments, key=lambda s: (s.source, s.start))
        self.starts = [s.source for s in self.segments]
        self.ends: list[int] = []  # the furthest source end so far
        for s in self.segments:
            end = s.source + s.end - s.start
            self.ends.append(max(end, self.ends[-1]) if self.ends else end)

    def find(self, start: int, end: int) -> list[Range]:
        out: list[Range] = []
        i = bisect_right(self.starts, start) - 1
        while i >= 0 and self.ends[i] >= end:
            s = self.segments[i]
            if s.source + s.end - s.start >= end:
                at = s.start + start - s.source
                out.append((at, at + end - start))
            i -= 1
        return sorted(out)


# ----------------------------------------------------------- text being changed


@dataclass(slots=True)
class _Piece:
    doc: str | None
    source: int
    text: str
    by: _Done | None = None


@dataclass(slots=True)
class _Mark:
    """A range that moves with the text: a clause, a definition, or new wording."""

    start: int
    end: int
    clause: Clause | None = None
    parent: _Mark | None = None
    term: str | None = None
    gone: bool = False

    @property
    def label(self) -> str:
        """The full label, such as ``5.1(b)`` for a clause recorded as ``(b)`` under ``5.1``."""
        own = self.clause.label if self.clause else ""
        if own.startswith("(") and self.parent is not None:
            return self.parent.label + own
        return own


class _NotApplied(Exception):  # noqa: N818  # it carries a result and is not an error
    def __init__(self, code: Code, reason: str) -> None:
        super().__init__(reason)
        self.code: Code = code
        self.reason = reason


class _Work:
    """The contract while it is being changed."""

    def __init__(self, base: Facts) -> None:
        self.text = base.text
        self.pieces = [_Piece(base.doc, 0, base.text)] if base.text else []
        self.clauses: list[_Mark] = []
        self.terms = [_Mark(t.start, t.end, term=t.term) for t in base.terms]
        self.spots: list[_Mark] = []
        self.add_clauses(base.clauses, lambda s, e: (s, e), None, "")
        self._free_the_body()

    def _free_the_body(self) -> None:
        """Take the contract itself out of an exhibit that was only named before it.

        The last line of a contents page, such as "Exhibit H Form of Note", can look like
        the start of that exhibit, which then seems to hold every clause that follows.
        """
        size = len(self.text)
        for m in self.clauses:
            if (
                m.clause
                and _ATTACHMENT.match(m.clause.label)
                and m.start < size * _EARLY
                and m.end - m.start > size * _HALF
            ):
                below = [c for c in self.clauses if c.parent is m]
                if not below:
                    continue
                for c in below:
                    c.parent = m.parent
                m.end = max(m.start + 1, _tight(self.text, m.start, below[0].start)[1])

    def add_clauses(
        self,
        clauses: Iterable[Clause],
        move: Callable[[int, int], Range | None],
        parent: _Mark | None,
        prefix: str,
    ) -> None:
        """Take over clause records whose text is now in this one."""
        taken = {m.clause.id for m in self.clauses if m.clause}
        made: dict[str, _Mark] = {}
        records = list(clauses)
        for c in records:
            at = move(c.start, c.end)
            if at is None:
                continue
            name = prefix + c.id
            count = 1
            while name in taken:
                count += 1
                name = f"{prefix}{c.id}~{count}"
            taken.add(name)
            record = c if name == c.id else dataclasses.replace(c, id=name)
            made[c.id] = _Mark(*at, clause=record, parent=parent)
        for c in records:
            if c.id in made and c.parent in made:
                made[c.id].parent = made[c.parent]
        self.clauses.extend(made.values())

    def note_clause(self, at: Range, label: str, parent: _Mark | None) -> _Mark:
        """Record a clause that the outline left out, and end the ones it cuts short."""
        for m in self.clauses:
            if m.start < at[0] < m.end and m is not parent and not (parent and _below(parent, m)):
                m.end = _tight(self.text, m.start, at[0])[1]
        count = sum(1 for m in self.clauses if m.clause and m.clause.id.startswith("found:"))
        clause = Clause(
            id=f"found:{count}:{label}", start=at[0], end=at[1], label=label, rule="amendment.found"
        )
        made = _Mark(*at, clause=clause, parent=parent)
        for m in self.clauses:
            if at[0] <= m.start and m.end <= at[1] and (m.parent is None or m.parent.end <= at[0]):
                m.parent = made
        self.clauses.append(made)
        return made

    def _split(self, at: int) -> int:
        """Make ``at`` a border between two pieces, and return the index of the second."""
        pos = 0
        for i, p in enumerate(self.pieces):
            if at == pos:
                return i
            if at < pos + len(p.text):
                cut = at - pos
                self.pieces[i : i + 1] = [
                    _Piece(p.doc, p.source, p.text[:cut], p.by),
                    _Piece(p.doc, p.source + cut, p.text[cut:], p.by),
                ]
                return i + 1
            pos += len(p.text)
        return len(self.pieces)

    def edit(
        self, start: int, end: int, new: Sequence[_Piece], inside: _Mark | None
    ) -> tuple[str, ...]:
        """Replace a range and return the ids of clauses whose wording it touches."""
        low = self._split(start)
        high = self._split(end)
        self.pieces[low:high] = [p for p in new if p.text]
        added = "".join(p.text for p in new)
        old = self.text
        self.text = self.text[:start] + added + self.text[end:]
        owners: set[int] = set()
        step = inside
        while step is not None:
            owners.add(id(step))
            step = step.parent
        if start == end:  # text added behind a clause is not part of that clause
            for m in (*self.clauses, *self.terms):
                if m.start < start < m.end and id(m) not in owners:
                    rest = _tight(old, start, m.end)
                    m.end = start if rest[0] == rest[1] else m.end
        touched = []
        for group in (self.clauses, self.terms):
            for m in group:
                owns = id(m) in owners
                if m.clause and (owns or (m.start < end and start < m.end)):
                    touched.append(m.clause.id)
                _move(m, start, end, len(added), owns=owns)
            group[:] = [m for m in group if not m.gone]
        shift = len(added) - (end - start)
        spots: list[_Mark] = []
        for m in self.spots:  # there can be thousands, one for each replaced word
            if m.start >= end:
                m.start += shift
                m.end += shift
            elif m.end > start:
                if start <= m.start and m.end <= end:
                    continue  # wording that was replaced as a whole is no longer there
                _move(m, start, end, len(added), owns=False)
                if m.gone:
                    continue
            spots.append(m)
        self.spots = spots
        return tuple(touched)

    def removed(self, start: int, end: int) -> tuple[Origin, ...]:
        """Where the text in a range came from."""
        out: list[Origin] = []
        pos = 0
        for p in self.pieces:
            if pos >= end:
                break
            low, high = max(start, pos), min(end, pos + len(p.text))
            if low < high and p.doc is not None:
                out.append((p.doc, p.source + low - pos, p.source + high - pos))
            pos += len(p.text)
        return tuple(out)

    def labelled(self, label: str) -> list[_Mark]:
        key = _key(label)
        return [m for m in self.clauses if _key(m.label) == key]

    def children(self, parent: _Mark | None) -> list[_Mark]:
        found = [m for m in self.clauses if m.parent is parent]
        return sorted(found, key=lambda m: (m.start, m.end))

    def drop_below(self, top: _Mark) -> None:
        """Forget the clauses inside one that is replaced or deleted."""
        for m in self.clauses:
            step = m.parent
            while step is not None and step is not top:
                step = step.parent
            m.gone = step is top
        self.clauses = [m for m in self.clauses if not m.gone]


class _Outline(_Work):
    """Look up labels repeatedly once the wording no longer moves."""

    def __init__(self, result: Consolidated) -> None:
        super().__init__(Facts(doc=result.doc, text=result.text, clauses=result.clauses))
        self.terms = [_Mark(*at, term=term) for term, at in result.term_ranges]
        self._labels: dict[str, list[_Mark]] = {}
        for m in self.clauses:
            self._labels.setdefault(_key(m.label), []).append(m)

    def labelled(self, label: str) -> list[_Mark]:
        return self._labels.get(_key(label), [])


def _move(m: _Mark, start: int, end: int, size: int, *, owns: bool) -> None:
    shift = size - (end - start)
    if m.start >= end and not (owns and m.start == start == end):
        m.start += shift
        m.end += shift
    elif m.end < start or (m.end == start and not (owns and start == end)):
        return
    elif m.start <= start and m.end >= end:
        m.end += shift
    elif m.start < start:
        m.end = start
    elif m.end > end:
        m.start, m.end = start + size, m.end + shift
    else:
        m.gone = True
    m.gone = m.gone or m.start >= m.end


# ------------------------------------------------------------- finding places

_KIND = re.compile(
    r"^(?:sub-?)?(?:section|clause|article|paragraph|para|item|part|§)s?\.?\s*(?=[\d(ivxlcIVXLC§])",
    re.IGNORECASE,
)
_ATTACHMENT = re.compile(
    r"^(?:exhibit|schedule|annex|annexure|appendix|attachment|supplement)\b", re.IGNORECASE
)


@functools.lru_cache(maxsize=8192)
def _key(label: str) -> str:
    """One spelling of a label, for comparing: ``Section 5.0`` and ``5`` are the same."""
    label = normal_label(_KIND.sub("", " ".join(label.split())))
    label = (
        re.sub(r"^([A-Za-z]+)(?=[\dA-Z(-])", r"\1 ", label) if _ATTACHMENT.match(label) else label
    )
    return re.sub(r"\.0(?=$|\()", "", label.replace(" ", "")).casefold()


def _in_attachment(m: _Mark) -> bool:
    step: _Mark | None = m
    while step is not None:
        if step.clause and _ATTACHMENT.match(step.clause.label):
            return True
        step = step.parent
    return False


def _below(m: _Mark, top: _Mark) -> bool:
    step = m.parent
    while step is not None:
        if step is top:
            return True
        step = step.parent
    return False


def _look_up(work: _Work, label: str) -> list[_Mark]:
    """Clauses that a cited label could mean."""
    direct = work.labelled(label)
    if " > " not in label:
        # Clause 4 of a schedule is not what "clause 4" of the agreement means.
        main = [m for m in direct if _ATTACHMENT.match(label) or not _in_attachment(m)]
        return main or direct
    if direct:
        return direct
    head, _, tail = label.rpartition(" > ")
    tops = _look_up(work, head)
    found = [m for m in work.labelled(tail) if any(_below(m, t) for t in tops)]
    return found or work.labelled(label.replace(" > ", ""))


def _clause(work: _Work, label: str) -> _Mark:
    found = _look_up(work, label) or _look_up(
        work, re.sub(r"^(\d[\d.]*)([a-z])$", r"\1(\2)", label)
    )
    if len(found) > 1:  # a contents page repeats the numbers
        found = [m for m in found if not in_contents(work.text, m.start, m.end)] or found
    if not found:
        found = _not_in_outline(work, label)
    if not found:
        if label.startswith("Amendment"):
            raise _NotApplied("clause_not_found", f"{label} is part of an earlier amendment")
        raise _NotApplied("clause_not_found", f"The contract has no clause {label}")
    if len(found) > 1:
        raise _NotApplied("clause_ambiguous", f"{len(found)} clauses are labelled {label}")
    return found[0]


def _not_in_outline(work: _Work, label: str) -> list[_Mark]:
    """Find a clause by its number in the text, or as an item of the clause that holds it."""
    twice = re.sub(r"(\([^()]+\))\1|^(.+) > (?=\2$)", r"\1", label)
    if twice != label:  # "Section 1.1(c) ... the following new subsection (c)"
        return [_clause(work, twice)]
    if at := numbered(work.text, _KIND.sub("", label)):
        stem = label.rpartition(".")[0]
        above = _look_up(work, stem)
        holds = [m for m in above if m.start <= at[0] and at[1] <= m.end]
        return [work.note_clause(at, label, holds[0] if len(holds) == 1 else None)]
    item = re.fullmatch(r"(.*[^(\s>])\s?\((\w{1,6})\)", label)
    if item is None:
        return []
    try:
        holder = _clause(work, item[1])
    except _NotApplied:
        return []
    at = part(work.text, holder.start, holder.end, item[2])
    return [work.note_clause(at, f"({item[2]})", holder)] if at else []


_LOOSE = re.compile(r"(?P<space>\s+)|(?P<redacted>\[\s*[*•●_]+\s*\])|(?P<quote>''|``|[\"“”'‘’`])")
_REDACTED = r"\[\s*[*•●_]+\s*\]"
_QUOTES = r"(?:''|``|[\"“”'‘’`])"
_ONLY_REDACTED = re.compile(rf"(?:\s*{_REDACTED}[\s.;,]*)+")


def _loose_pattern(wording: str) -> re.Pattern[str]:
    """Match wording apart from its spacing, quotation marks and redaction marks."""
    parts: list[str] = []
    pos = 0
    for m in _LOOSE.finditer(wording):
        parts.append(re.escape(wording[pos : m.start()]))
        parts.append({"space": r"\s+", "redacted": _REDACTED}.get(m.lastgroup or "", _QUOTES))
        pos = m.end()
    parts.append(re.escape(wording[pos:]))
    before = r"(?<!\w)" if wording[:1].isalnum() else ""
    after = r"(?!\w)" if wording[-1:].isalnum() else ""
    return re.compile(before + "".join(parts) + after)


def _find(text: str, wording: str, start: int, end: int) -> list[Range]:
    wording = wording.strip()
    if not wording:
        return []
    return [m.span() for m in _loose_pattern(wording).finditer(text, start, end)]


def _tight(text: str, start: int, end: int) -> Range:
    """Leave white space at both ends out of a range."""
    while end > start and text[end - 1].isspace():
        end -= 1
    while start < end and text[start].isspace():
        start += 1
    return start, end


def _number_end(text: str, m: _Mark) -> int:
    """Where the clause's own number ends, or its start if the text does not begin with it."""
    start, end = _tight(text, m.start, m.end)
    label = m.label.rsplit(" > ", 1)[-1]
    tail = re.search(r"\(?(\w+)\)$", label)
    options = [rf"(?:(?i:section|clause|article|paragraph)\s+)?{re.escape(label)}(?:\.0)?"]
    if tail:
        options += [rf"\(\s?{re.escape(tail[1])}\s?\)", rf"{re.escape(tail[1])}(?=[.)])"]
    found = re.compile(rf"(?:{'|'.join(options)})[.):]?(?!\w)\s*").match(text, start, end)
    return found.end() if found and found.end() < end else start


def _heading_end(text: str, m: _Mark) -> int:
    """Where the words of the clause start, after its number and heading."""
    pos = _number_end(text, m)
    heading = m.clause.heading if m.clause else ""
    if heading:
        found = re.compile(re.escape(heading) + r"[.:\s–—-]*").match(text, pos, m.end)
        if found:
            return found.end()
    return pos


_STOP = re.compile(r"[.?!][\"”’')\]]{0,3}(?=\s+[\"“'‘(\[]?[A-Z\[]|\s*$)")
_SHORT = re.compile(r"(?:\b(?:No|Nos|Inc|Corp|Ltd|Co|St|Mr|Mrs|Ms|Dr|Sec|Art|Cl|vs)|\b[A-Z])$")
_NTH = {
    word: n
    for n, words in enumerate(
        ("first 1st", "second 2nd", "third 3rd", "fourth 4th", "fifth 5th", "sixth 6th")
    )
    for word in words.split()
}
_NTH |= {"last": -1, "final": -1, "penultimate": -2}
_NTH_UNIT = re.compile(rf"\b(?:{'|'.join(_NTH)})\b")


def _unit(work: _Work, m: _Mark, unit: str) -> Range:
    """Find a sentence or paragraph named by its place, such as "last sentence"."""
    unit = unit.removeprefix("the ")
    unit = re.sub(r"^(?:second|next) to (?:the )?last\b", "penultimate", unit)
    found = re.fullmatch(r"(\w+)(?: full| complete)? (sentence|paragraph)", unit)
    if found is None or found[1] not in _NTH:
        if unit in {"proviso", "only proviso"}:
            return _proviso(work.text, m)
        if several := re.fullmatch(r"(first|last) (two|three|four) sentences", unit):
            ends = "first", {"two": "second", "three": "third", "four": "fourth"}[several[2]]
            if several[1] == "last":
                if several[2] != "two":
                    raise _NotApplied("not_mechanical", f"It changes the {unit} of the clause")
                ends = "penultimate", "last"
            return _unit(work, m, f"{ends[0]} sentence")[0], _unit(work, m, f"{ends[1]} sentence")[
                1
            ]
        if unit.endswith(("table", "grid", "chart")):
            return _table(work.text, m)
        raise _NotApplied("not_mechanical", f"It changes the {unit} of the clause")
    text = work.text
    n = _NTH[found[1]]
    start, end = _tight(text, _heading_end(text, m), m.end)
    below = work.children(m)
    if found[2] == "paragraph":
        return _paragraph(text, m, n, unit, below)
    if below:
        first = below[0].start
        if n < 0 or first <= start:
            raise _NotApplied(
                "place_unclear", "The clause has sub-clauses, so its sentences are unclear"
            )
        end = _tight(text, start, first)[1]
    sentences = _sentences(text, start, end)
    if len(sentences) > 1 and len(text[slice(*sentences[0])].split()) < _LEAST_SENTENCE:
        opening = text[slice(*sentences[0])]
        if not _has_heading(opening):
            raise _NotApplied(
                "place_unclear", "It is unclear whether the clause starts with a heading"
            )
        sentences = sentences[1:]
    if not -len(sentences) <= n < len(sentences):
        raise _NotApplied("old_wording_not_found", f"The clause has no {unit}")
    if n < 0 and len(sentences) == 1:
        raise _NotApplied("place_unclear", f"The clause has only one sentence, so no {unit}")
    if below and not _STOP.match(text, sentences[n][1] - 1):
        raise _NotApplied("place_unclear", f"The {unit} of the clause runs on into its sub-clauses")
    return sentences[n]


def _end_mark(text: str, m: _Mark, unit: str) -> Range:
    """Find the mark that closes a clause, if it is the one that is named."""
    end = _tight(text, m.start, m.end)[1]
    marks = {"period": ".", "full stop": ".", "comma": ",", "semicolon": ";", "semi-colon": ";"}
    named = marks.get(unit.removesuffix(" at the end").lower())
    if (named is None and text[end - 1] in ".,;") or (named and text[end - 1] == named):
        return end - 1, end
    raise _NotApplied("old_wording_not_found", f"The clause does not end with a {unit}")


_LEAST_SENTENCE = 5


def _sentences(text: str, start: int, end: int) -> list[Range]:
    cuts = [start]
    for stop in _STOP.finditer(text, start, end):
        if not _SHORT.search(text, max(start, stop.start() - 6), stop.start()):
            cuts.append(stop.end())
    if cuts[-1] < end:
        cuts.append(end)
    return [_tight(text, a, b) for a, b in pairwise(cuts)]


def _paragraph(text: str, m: _Mark, n: int, unit: str, below: Sequence[_Mark]) -> Range:
    """Find a paragraph by its place, if no lettered item makes the count unclear."""
    start, end = _tight(text, m.start, m.end)
    spans = [_tight(text, *g.span()) for g in re.compile(r"[^\n]+").finditer(text, start, end)]
    spans = [(a, b) for a, b in spans if len(re.findall(r"[^\W\d_]{2,}", text[a:b])) > 1]
    if len(spans) > 1 and len(text[slice(*spans[0])].split()) <= _HEADING_WORDS:
        spans[:2] = [(spans[0][0], spans[1][1])]  # a heading on a line of its own
    if not -len(spans) <= n < len(spans):
        raise _NotApplied("old_wording_not_found", f"The clause has no {unit}")
    counted = spans[: n + 1] if n >= 0 else spans[n:]
    items = [
        (a, b)
        for a, b in counted[0 if n < 0 else 1 :]
        if re.match(r"\(?\w{1,5}[.)]\s", text[a : a + 9]) or any(a == c.start for c in below)
    ]
    chosen = spans[n]
    if items or text[slice(*chosen)].endswith((":", ",", ";", " and", " or")):
        raise _NotApplied(
            "place_unclear", f"The clause has lettered parts, so its {unit} is unclear"
        )
    if len(spans) == 1:
        raise _NotApplied("place_unclear", "The clause has only one paragraph")
    return chosen


def _table(text: str, m: _Mark) -> Range:
    """Find the only table of a clause: lines with cells one after the other."""
    runs = [g.span() for g in _ROWS.finditer(text, m.start, m.end)]
    if len(runs) != 1:
        raise _NotApplied("place_unclear", f"The clause has {len(runs) or 'no'} tables")
    return _tight(text, *runs[0])


_ROWS = re.compile(r"(?:^|(?<=\n))[^\n\t]*\t[^\n]*(?:\n[^\n\t]*\t[^\n]*)+")


def _proviso(text: str, m: _Mark) -> Range:
    """Find the only proviso of a clause: from "provided" to the end of its sentence."""
    found = [
        g.start()
        for g in re.compile(r"(?i)\bprovided\b(?!\s+(?:by|for|to|in|under|herein))").finditer(
            text, m.start, m.end
        )
    ]
    if len(found) != 1:
        raise _NotApplied("place_unclear", f"The clause has {len(found)} provisos")
    line = text.find("\n", found[0], m.end)
    end = _sentences(text, found[0], m.end if line < 0 else line)[0][1]
    return found[0], end


def _definition(work: _Work, term: str, within: _Mark | None) -> Range:
    """Find the whole definition of a term, also if it is defined in the singular or plural."""
    try:
        return _definition_as_spelt(work, term, within)
    except _NotApplied as missing:
        if missing.code != "term_not_found":
            raise
        other = term[:-1] if term.endswith("s") else f"{term}s"
        if len(term) >= _LEAST_TERM:
            with contextlib.suppress(_NotApplied):
                return _definition_as_spelt(work, other, within)
        raise


_TERM_PREFIX = r"(?:(?:\(\w{1,5}\)|\d{1,4}(?:\.\d+)*[.)]?|[a-z][.)])[ \t]+)?"
_TERM_VERB = (
    r"(?:\s*(?:,\s*)?(?:in\s+(?:relation\s+to|respect\s+of)\s+[^.;:\n]{1,100}?,?\s+)?"
    r"(?:(?:shall|will)\s+)?(?:only\s+)?(?:means?|includes?|(?:has|have)\s+"
    r"(?:the\s+)?(?:same\s+)?(?:meaning|definition)|(?:is|be)\s+(?:defined|the|as\s+set\s+out)"
    r"|refers?\s+to|denotes?)\b|[ \t]*[:=])"
)
_TERM_HEAD = re.compile(
    rf"[ \t]*{_TERM_PREFIX}(?:(?:the\s+)?(?:term|expression|word)\s+)?"
    rf"(?:{_QUOTES}(?P<quoted>[^\"“”\n]{{1,150}}?){_QUOTES}"
    r"(?:\s+(?:of|as used|when used)\s+[^.;:\n]{1,80}?)?"
    r"|(?P<plain>[\w'’&./() -]{1,150}?))"
    rf"{_TERM_VERB}",
    re.IGNORECASE,
)


def _defines(text: str, start: int, end: int, term: str) -> bool:
    """Check the current wording. A recorded term can be an alias or have been renamed."""
    opening = _TERM_HEAD.match(text, start, end)
    if opening is None:
        return False
    name = _name(opening["quoted"] or opening["plain"]).rstrip(",").replace("’", "'")
    wanted = _name(term).replace("’", "'")
    return name in {wanted, f"the {wanted}"}


def _definition_as_spelt(work: _Work, term: str, within: _Mark | None) -> Range:
    text = work.text
    low, high = (within.start, within.end) if within else (0, len(text))
    wanted = _name(term)
    candidates = {
        (m.start, m.end)
        for m in work.terms
        if m.term and _name(m.term) == wanted and low <= m.start and m.end <= high
    }
    known = {(a, b) for a, b in candidates if _defines(text, a, b, term)}
    if candidates and not known:
        raise _NotApplied(
            "term_ambiguous", f'The recorded words do not start a definition of "{term}"'
        )
    if len(known) == 1:
        return _whole_definition(work, *known.pop(), high)
    if not known:
        opening = re.compile(
            rf"(?m)^[^\S\n]*{_TERM_PREFIX}{_QUOTES}{_loose_pattern(term).pattern}"
            rf"{_QUOTES}{_TERM_VERB}"
        )
        for m in opening.finditer(text, low, high):
            stop = _PARAGRAPH.search(text, m.end(), high)
            finish = stop.start() if stop else high
            finish = _before_next(text, m.end(), finish)
            follows = text[finish : finish + 40].lstrip()
            if follows[:1].islower() or re.match(r"\([a-z0-9]{1,4}\)", follows):
                raise _NotApplied(
                    "term_ambiguous", f'It is unclear where the definition of "{term}" ends'
                )
            known.add(_tight(text, m.start(), finish))
    if not known:
        raise _NotApplied("term_not_found", f'The contract has no definition of "{term}" there')
    if len(known) > 1:
        raise _NotApplied("term_ambiguous", f'"{term}" is defined {len(known)} times')
    return known.pop()


_LEAST_TERM = 4
_PARAGRAPH = re.compile(r"\n\s*\n|\n(?=[^\S\n]*[\"“])")
_NEXT_DEFINED = re.compile(
    r"(?im)^[^\S\n]*(?:"
    rf"{_TERM_PREFIX}[\"“'‘][^\"”\n]{{1,100}}[\"”'’]{_TERM_VERB}"
    r"|[a-z][\w'’& /-]{0,100}[ \t]+(?:(?:shall|will)[ \t]+)?"
    r"(?:means?|has the meaning|refers to|denotes?)\b)"
)
_GOES_ON = re.compile(r"\s*(?:\(\w{1,5}\)|[a-z]|\d{1,3}(?:\.\d+)?\s?%|[,;:])")
_SECTION_LINE = re.compile(
    r"(?im)^[^\S\n]*(?:(?:section|clause|article)[ \t]+)?\d+(?:\.\d+)*[.)]?[ \t]+\S"
)


def _before_next(text: str, start: int, end: int) -> int:
    """Stop before a following definition or numbered section, including on the next line."""
    if entry := _NEXT_DEFINED.search(text, start, end):
        end = entry.start()
    section = _SECTION_LINE.search(text, start, end)
    return section.start() if section else end


def _whole_definition(work: _Work, start: int, end: int, stop: int) -> Range:
    """Take in the parts of a definition that stand in paragraphs of their own.

    A recorded range that runs on into the next definitions ends where they start.
    """
    text = work.text
    boundary = _before_next(text, start + 1, end)
    if boundary < end:
        return _tight(text, start, boundary)
    line = text[text.rfind("\n", 0, start) + 1 : start]
    if line.strip(" \t\"“'‘"):
        return start, end  # in the middle of a sentence
    # A semicolon frequently ends an entry. It is not by itself a reason to
    # include everything up to the next quoted name, which can be pages away.
    if not _GOES_ON.match(text, end, stop) and text[start:end].rstrip()[-1:] not in {",", ":"}:
        return start, end
    following = _NEXT_DEFINED.search(text, end, stop)
    if (
        following is None
        or _SECTION_LINE.search(text, end, following.start())
        or re.match(r"\s*(?:means?|refers? to|has the meaning)\b", text[end : end + 100])
    ):
        raise _NotApplied("term_ambiguous", "It is unclear where the definition ends")
    return _tight(text, start, following.start())


# ----------------------------------------------------------- applying one change


_WHY_NOT = {
    "qualified_change": "The change is limited, conditional or has an exception",
    "conditional_change": "The change only happens on a condition",
    "invalid_date": "The stated effective date of the change is not a calendar date",
    "unclear_change": "It is unclear which words or which clause the change means",
    "other_document": "It changes another document and not this contract",
    "marked_copy": "The changes are only marked in a copy, as underlined and struck-out words, and "
    "the marks were not found in this file",
    "not_read": "It seems to change this clause, but in words that were not understood",
    "renumbered_rest": "Other clauses are renumbered, which was not done here",
}
_SINCE_RENUMBERED = (
    "An earlier amendment renumbered clauses, so check that this is the clause meant"
)


def _capitals(title: str) -> str:
    """Write "CREDIT AGREEMENT" as "Credit Agreement"."""
    return re.sub(r"\b(And|Of|To|For|The)\b", lambda m: m[0].lower(), title.title())


@dataclass(slots=True)
class _Done:
    clause: _Mark | None
    before: tuple[Origin, ...] = ()
    after: tuple[Origin, ...] = ()
    spot: _Mark | None = None
    loose: bool = False
    notes: list[str] = field(default_factory=list)
    instruction: Instruction | None = None  # when one instruction makes several changes
    touched: tuple[str, ...] = ()
    written: list[Range] = field(default_factory=list)


class _Applier:
    """Applies the instructions of one amendment to the text as it is now."""

    def __init__(self, work: _Work, facts: Facts, amendment: Amendment) -> None:
        self.work = work
        self.facts = facts
        self.amendment = amendment
        self.open: list[tuple[Instruction, Code, str]] = []  # parts that were not carried out
        said = facts.text[slice(*amendment.range)]
        self.other = amended_title(said)  # the agreement that its title names
        self.title = clash(work.text, self.other)
        self.new_title = own_title(said)

    def apply(self, i: Instruction) -> list[_Done]:
        if self.title and i.rule != "marked_copy":
            raise _NotApplied(
                "other_document",
                f"The amendment is to the {_capitals(self.other or '')}, and this contract is "
                f"called {_capitals(self.title)}",
            )
        if i.op == "restate_agreement":
            if i.attached and i.new is None:
                raise _NotApplied(
                    "wording_elsewhere", "The whole contract as amended is in an attachment"
                )
            return self._marked_copy(i) if i.rule == "marked_copy" else [self._restate(i)]
        item = self._item_named(i)
        if item is not None:
            return [self._item_of_definition(i, item)]
        if i.op == "other":
            raise _NotApplied(
                "other_document" if i.rule == "other_document" else "not_mechanical",
                _WHY_NOT.get(i.rule, "The amendment describes the effect, not the wording"),
            )
        if i.op in {"delete_clause", "delete_text"}:
            return self._delete_clause(i) if i.op == "delete_clause" else self._replace_text(i)
        if i.new is None:
            where = "in an attachment or another document" if i.attached else "missing"
            raise _NotApplied("wording_elsewhere", f"The new wording is {where}")
        if i.op == "replace_clause":
            return self._replace_clause(i)
        if i.op == "insert_clause":
            return [self._insert_clause(i, i.target)]
        if i.op == "replace_text":
            return self._replace_text(i)
        if i.op in {"replace_definition", "add_definition"} and i.term is None:
            raise _NotApplied("place_unclear", "It is unclear which term is defined")
        if i.op == "replace_definition":
            return [self._replace_definition(i)]
        if i.op == "add_definition":
            return [self._add_definition(i)]
        return [self._insert_text(i)]

    # -- pieces ------------------------------------------------------------

    def _new(self, i: Instruction) -> str:
        return self.facts.text[slice(*i.new)] if i.new else ""

    def _put(
        self,
        start: int,
        end: int,
        new: Range | None,
        inside: _Mark | None,
        before: str = "",
        after: str = "",
    ) -> _Done:
        """Put a range of the amendment in place of a range of the contract."""
        done = _Done(inside, before=self.work.removed(start, end))
        pieces = [_Piece(None, 0, before, done)]
        if new:
            pieces.append(_Piece(self.facts.doc, new[0], self.facts.text[slice(*new)], done))
        pieces.append(_Piece(None, 0, after, done))
        done.touched = self.work.edit(start, end, pieces, inside)
        if new:
            begin = start + len(before)
            done.after = ((self.facts.doc, *new),)
            done.spot = _Mark(begin, begin + new[1] - new[0])
            self.work.spots.append(done.spot)
        return done

    def _bring_clauses(self, new: Range, at: int, top: _Mark | None, own: str | None) -> None:
        """Clause records of the amendment that lie in the new wording come with it."""
        inside = [  # the last one may be recorded with the closing quotation mark
            dataclasses.replace(c, end=min(c.end, new[1]))
            for c in self.facts.clauses
            if new[0] <= c.start < new[1]
        ]
        records = [
            c for c in inside if own is None or c.start - new[0] >= 3 or _key(c.label) != _key(own)
        ]
        if own is not None and top is not None:
            records = self._relabelled(records, own)
        if top is not None and top.clause is not None:
            same = [
                c
                for c in self.facts.clauses
                if own is not None
                and new[0] - 3 <= c.start < new[0] + 3
                and _key(c.label) == _key(own)
            ]
            if same:
                top.clause = dataclasses.replace(top.clause, heading=same[0].heading)
        self.work.add_clauses(
            records,
            lambda s, e: (s - new[0] + at, e - new[0] + at),
            top,
            f"{self.facts.doc}:",
        )

    def _relabelled(self, records: Sequence[Clause], own: str) -> list[Clause]:
        """Give the parts of a new clause its number, not after the amendment's own item.

        ``(a)`` in the new wording of clause 3 may be recorded as ``1(a)``, when item
        1 of the amendment holds that wording.
        """
        known = {c.id: c for c in self.facts.clauses}
        kept = {c.id for c in records}
        out: list[Clause] = []
        for piece in records:
            step = piece
            while step.parent in kept:
                step = known[step.parent]
            outer = known[step.parent].label if step.parent in known else ""
            rest = piece.label.removeprefix(outer)
            moved = bool(outer) and rest != piece.label and rest.startswith("(")
            label = own.rsplit(" > ", 1)[-1] + rest if moved else piece.label
            out.append(dataclasses.replace(piece, label=label))
        return out

    # -- whole clauses -----------------------------------------------------

    def _delete_clause(self, i: Instruction) -> list[_Done]:
        if i.target is None:
            raise _NotApplied("clause_not_found", "No clause is named")
        m = _clause(self.work, i.target)
        text = self.work.text
        signing = _SIGNING.search(text, m.start, m.end)
        start, end = m.start, signing.start() if signing else m.end
        while end < len(text) and text[end].isspace():
            end += 1
        done = self._put(start, end, None, None)
        self.work.drop_below(m)
        done.clause = m
        return [done]

    def _same_opening(self, i: Instruction) -> _Mark:
        """Find the clause, or the only one of that number that opens like its new wording."""
        assert i.target is not None  # noqa: S101
        try:
            return _clause(self.work, i.target)
        except _NotApplied as missing:
            if missing.code != "clause_ambiguous":
                raise
            wanted = re.findall(r"[^\W\d_]{2,}", self._new(i)[:200])[:_ENOUGH_WORDS]
            alike = [
                m
                for m in _look_up(self.work, i.target)
                if not in_contents(self.work.text, m.start, m.end)
                and re.findall(r"[^\W\d_]{2,}", self.work.text[m.start : m.start + 200])[
                    :_ENOUGH_WORDS
                ]
                == wanted
            ]
            if len(wanted) < _ENOUGH_WORDS or len(alike) != 1:
                raise
            return alike[0]

    def _replace_clause(self, i: Instruction) -> list[_Done]:
        assert i.new is not None  # noqa: S101
        if i.target is None:
            raise _NotApplied("clause_not_found", "No clause is named")
        m = self._same_opening(i)
        text = self.work.text
        new = self._new(i)
        signing = _SIGNING.search(text, m.start, m.end)  # the last clause ends before it
        start, end = _tight(text, m.start, signing.start() if signing else m.end)
        number, body = _number_end(text, m), _heading_end(text, m)
        numbered = _number_end(new, _Mark(0, len(new), clause=m.clause, parent=m.parent)) > 0
        notes: list[str] = []
        whole, loose = True, False
        kept = start
        if i.old is not None and _ONLY_REDACTED.fullmatch(self.facts.text[slice(*i.old)]):
            notes.append("The old wording is redacted in the amendment, so it was not compared")
        elif i.old is not None:
            low, high, loose = self._old(i, m)
            whole = low <= body and high >= end
            if whole and not numbered:
                kept = low
            elif not whole:
                kept, end = low, high
                notes.append("Only the quoted part of the clause was replaced")
        if whole and not numbered and kept < number:
            kept = number
            notes.append("The new wording has no clause number, so the old number was kept")
            if number < body and not _has_heading(new):
                kept = min(body, end)
                notes.append("The new wording has no heading, so the old heading was kept")
        self._check_heading(i, m)
        shrinks = len(new) * _SHRINKS < end - kept and end - kept > _LONG
        if whole and i.old is None and shrinks and self.work.children(m) and not _is_reserved(new):
            raise _NotApplied(
                "place_unclear",
                f"The new wording is much shorter than clause {i.target}, so it may be only a part",
            )
        done = self._put(kept, end, i.new, m)
        if whole:
            self.work.drop_below(m)
        done.loose, done.notes = loose, notes
        if whole and m.clause is not None:
            if kept < body:
                m.clause = dataclasses.replace(m.clause, heading="")
            self._bring_clauses(i.new, kept, m, i.target)
        return [done]

    def _check_heading(self, i: Instruction, m: _Mark) -> None:
        """Refuse when the amendment gives another heading than the clause of that number has."""
        said = _NAMES_HEADING.search(self.facts.text, *i.range)
        heading = m.clause.heading if m.clause else ""
        if said is None or not heading:
            return
        theirs, ours = (
            {w[:5] for w in re.findall(r"[^\W\d_]{4,}", x.casefold())} for x in (said[1], heading)
        )
        if theirs and ours and not theirs & ours:
            raise _NotApplied(
                "clause_not_found",
                f'Clause {i.target} is headed "{heading}" and not "{said[1].strip()}"',
            )

    def _insert_clause(self, i: Instruction, label: str | None) -> _Done:
        assert i.new is not None  # noqa: S101
        work = self.work
        if label is None:
            raise _NotApplied("place_unclear", "The new clause has no number and no stated place")
        notes: list[str] = []
        side, _, beside = (i.position or "").partition(" ")
        there = _look_up(work, label)
        if len(there) == 1 and _is_reserved(work.text[there[0].start : there[0].end]):
            return self._replace_clause(dataclasses.replace(i, target=label))[0]
        if there:
            if side != "before" or beside != label:
                raise _NotApplied("clause_exists", f"The contract already has a clause {label}")
            notes.append(f"The old clause {label} follows it and still shows its old number")
        elif side == "before" and beside == label:
            side = ""
        next_to: _Mark | None
        if side == "in" and re.fullmatch(r"\d+(?:\.\d+)+", label):
            stem = re.match(r"\d+(?:\.\d+)*", beside)
            if stem and not label.startswith(f"{stem[0]}."):
                side = beside = ""  # "Section 1.3" held the last change, not this one
        if side in {"after", "before"} and beside:
            next_to = _clause(work, beside)
            parent = next_to.parent
            if side == "after":
                next_to = self._past_new(next_to, label)
        else:
            next_to, parent, note = self._by_number(label, beside if side == "in" else None)
            side = "after"
            if note:
                notes.append(note)
        text = work.text
        if next_to is None:
            at = _tight(text, parent.start, parent.end)[1] if parent else len(text.rstrip())
        elif side == "after":
            at = _tight(text, next_to.start, next_to.end)[1]
        else:
            at = _tight(text, next_to.start, next_to.end)[0]
        if side == "before":
            done = self._put(at, at, i.new, None, after="\n\n")
        else:
            done = self._put(at, at, i.new, parent, before="\n\n" if at else "")
        done.notes = notes
        assert done.spot is not None  # noqa: S101
        whole = Clause(
            id=f"{self.facts.doc}:new:{label}",
            start=done.spot.start,
            end=done.spot.end,
            label=label.rsplit(" > ", 1)[-1],
            confidence=i.confidence,
            rule=f"amendment.{i.rule}",
        )
        work.add_clauses([whole], lambda s, e: (s, e), parent, "")
        done.clause = work.clauses[-1]
        self._bring_clauses(i.new, done.spot.start, done.clause, label)
        return done

    def _past_new(self, after: _Mark, label: str) -> _Mark:
        """Step over clauses that amendments added there and that have a lower number."""
        order = _order(label)
        for m in self.work.children(after.parent):
            other = _order(m.label)
            if m.start < after.end or m is after:
                continue
            if m.clause is None or ":new:" not in m.clause.id or not order or not other:
                break
            if _key(other[0]) != _key(order[0]):
                break
            roman = len(order[1]) > 1 or len(other[1]) > 1
            if _rank(other[1], roman=roman) > _rank(order[1], roman=roman):
                break
            after = m
        return after

    def _by_number(
        self, label: str, holder: str | None
    ) -> tuple[_Mark | None, _Mark | None, str | None]:
        """Find the clause a new one follows, its parent, and a note, from the numbering alone."""
        work = self.work
        parent = _clause(work, holder) if holder else None
        order = _order(label)
        if order is None:
            raise _NotApplied("place_unclear", f"The number {label} does not show where it goes")
        stem, value = order
        level: list[tuple[str, _Mark]] = []
        for m in work.clauses:
            if parent is not None and not _below(m, parent):
                continue
            if parent is None and _in_attachment(m) != bool(_ATTACHMENT.match(label)):
                continue
            other = _order(m.label)
            if other and _key(other[0]) == _key(stem):
                level.append((other[1], m))
        roman = any(len(v) > 1 and v.lower() in _ROMAN for v in (value, *(v for v, _ in level)))
        rank = _rank(value, roman=roman)
        siblings = [(r, m) for v, m in level if (r := _rank(v, roman=roman)) < rank]
        if siblings:
            best = max(rank for rank, _ in siblings)
            last = [m for r, m in siblings if r == best]
            if len(last) > 1:
                raise _NotApplied("place_unclear", f"{len(last)} clauses could come before {label}")
            return last[0], last[0].parent, "Placed by its number"
        if parent is not None and not work.children(parent):
            return None, parent, None
        if _ATTACHMENT.match(label) and " > " not in label:
            return None, None, "Placed at the end of the contract"
        raise _NotApplied("place_unclear", f"There is no clause that {label} would follow")

    # -- words inside a clause ---------------------------------------------

    def _place_of_words(self, i: Instruction, quoted: Range | None) -> _Mark | None:
        """Find the clause, or the one around it if that has the quoted words only once."""
        if i.target is None:
            return None
        try:
            return _clause(self.work, i.target)
        except _NotApplied as missing:
            if i.term and missing.code == "clause_not_found" and not _ATTACHMENT.match(i.target):
                start, _ = _definition(self.work, i.term, None)
                if self._around(start):
                    raise
                return None  # a unique definition in an unnumbered list
            holder = re.sub(r"\([^()]*\)$", "", i.target)
            words = self.facts.text[slice(*quoted)].strip() if quoted else ""
            if (
                holder == i.target
                or not holder
                or len(words.split()) < _ENOUGH_WORDS
                or i.position == "end"
            ):
                raise
            around = _look_up(self.work, holder)
            if len(around) != 1:
                raise
            if len(_find(self.work.text, words, around[0].start, around[0].end)) != 1:
                raise
            return around[0]

    def _old(self, i: Instruction, m: _Mark | None) -> tuple[int, int, bool]:
        """Find the one place where the quoted old wording is."""
        spots, loose = self._all_old(i, m)
        if len(spots) > 1:
            where = f"clause {i.target}" if i.target else "the contract"
            raise _NotApplied(
                "old_wording_ambiguous", f"The old wording is in {where} {len(spots)} times"
            )
        return *spots[0], loose

    def _all_old(self, i: Instruction, m: _Mark | None) -> tuple[list[Range], bool]:
        assert i.old is not None  # noqa: S101
        quoted = self.facts.text[slice(*i.old)].strip()
        if _ONLY_REDACTED.fullmatch(quoted):
            raise _NotApplied(
                "old_wording_redacted", "The old wording is redacted in the amendment"
            )
        text = self.work.text
        low, high = (m.start, m.end) if m else (0, len(text))
        if i.term and _name(i.term) != _name(quoted):  # not a term that is renamed
            low, high = _definition(self.work, i.term, m)
        spots = _find(text, quoted, low, high)
        if spots and i.unit and m is not None and _NTH_UNIT.search(i.unit):
            try:  # "the word X in the second sentence"
                first, last = _unit(self.work, m, i.unit)
            except _NotApplied:
                if len(spots) > 1:
                    raise
                first, last = m.start, m.end  # it is there once, so the sentence does not matter
            spots = [s for s in spots if first <= s[0] and s[1] <= last]
        if i.position == "end" and i.anchor is None:
            last = _tight(text, low, high)[1]
            spots = [s for s in spots if not text[s[1] : last].strip(" \n\t.;")]
        if not spots:
            where = f"clause {i.target}" if i.target else "the contract"
            part = f"the {i.unit.removeprefix('the ')} of " if i.unit and i.target else ""
            raise _NotApplied("old_wording_not_found", f"The old wording is not in {part}{where}")
        return spots, any(text[a:b] != quoted for a, b in spots)

    def _replace_text(self, i: Instruction) -> list[_Done]:
        """Replace or delete words, a sentence, or a definition."""
        m = self._place_of_words(i, i.old)
        new = i.new if i.op == "replace_text" else None
        text = self.work.text
        loose = False
        if i.old is not None:
            spots, loose = self._all_old(i, m)
            if len(spots) > 1 and not i.everywhere:
                self._old(i, m)
        elif i.term is not None and i.rule == "part_of_definition" and i.unit:
            spots = [_unit(self.work, _Mark(*_definition(self.work, i.term, m)), i.unit)]
        elif i.term is not None:
            spots = [_definition(self.work, i.term, m)]
        elif i.rule == "end_mark" and m is not None:
            spots = [_end_mark(text, m, i.unit or "")]
        elif i.unit is not None and m is not None:
            spots = [_unit(self.work, m, i.unit)]
        else:
            raise _NotApplied(
                "not_mechanical", "The amendment does not say which words it replaces"
            )
        out: list[_Done] = []
        for spot in reversed(spots):
            start, end = spot if new else _with_space(text, *spot)
            done = self._put(start, end, new, None)
            done.clause = m or self._around(start)
            done.loose = loose
            out.append(done)
        return out[::-1]

    def _around(self, at: int) -> _Mark | None:
        """Find the innermost clause at a position."""
        holding = [m for m in self.work.clauses if m.start <= at < m.end]
        return min(holding, key=lambda m: m.end - m.start, default=None)

    def _insert_text(self, i: Instruction) -> _Done:
        """Add words at the end, at the start, or next to other words of a clause."""
        assert i.new is not None  # noqa: S101
        m = self._place_of_words(i, i.anchor)
        text = self.work.text
        new = self._new(i)
        if i.anchor is not None:
            quoted = self.facts.text[slice(*i.anchor)]
            low, high = (m.start, m.end) if m else (0, len(text))
            if i.term:
                low, high = _definition(self.work, i.term, m)
            spots = _find(text, quoted, low, high)
            if len(spots) != 1:
                code: Code = "old_wording_ambiguous" if spots else "old_wording_not_found"
                count = f"{len(spots)} times" if spots else "nowhere"
                raise _NotApplied(code, f"The words it goes next to are {count} in the clause")
            start, end = spots[0]
            done = self._beside(start, end, i, new, m)
            done.loose = text[start:end] != quoted
            return done
        if m is None and i.term and i.position == "end":
            m = self._around(_definition(self.work, i.term, None)[0])
        if m is None:
            raise _NotApplied("place_unclear", "No clause is named")
        side, _, unit = (i.position or "end").partition(" ")
        if unit and i.unit and side in {"after", "before"}:
            return self._beside(*_unit(self.work, m, i.unit), i, new, m)
        if (i.position or "").startswith("end of "):
            at = _unit(self.work, m, (i.position or "").removeprefix("end of "))[1]
            if new[:1].islower() or new[:1] in ",;":
                return self._carry_on(i, new, at, self._around(at - 1) or m)
            done = self._put(at, at, i.new, self._around(at - 1) or m, before=" ")
            done.clause = m
            return done
        if i.position == "start":
            if m.clause and not m.clause.heading:
                raise _NotApplied("place_unclear", "It is unclear whether the clause has a heading")
            at = _heading_end(text, m)
            return self._put(at, at, i.new, m, after=" ")
        low, high = m.start, m.end
        if i.term:
            low, high = _definition(self.work, i.term, m)
        at = _tight(text, low, high)[1]
        if new[:1].islower() or new[:1] in ",;":
            return self._carry_on(i, new, at, m)
        apart = (
            "\n" in new or bool(self.work.children(m)) or bool(re.match(r"\(?\w{1,3}[.)]\s", new))
        )
        done = self._put(at, at, i.new, m, before="\n\n" if apart else " ")
        if i.position is None:
            done.notes.append(
                "The amendment gives no place, so it was added at the end of the clause"
            )
        return done

    def _carry_on(self, i: Instruction, new: str, at: int, m: _Mark | None) -> _Done:
        """Add words that go on with the last sentence before the mark that closes it."""
        text = self.work.text
        end = at
        close = re.compile(r"(?:[.;,](?:\s+(?:and|or))?|\s(?:and|or))$").search(
            text, max(0, at - 6), at
        )
        if close:
            at = close.start()
            own = new.rstrip()[-1:] if new.rstrip()[-1:] in {".", ";", ","} else ""
            # its own mark takes the place of the old one
            instead = own and text[at] in ".;," and (own == "." or end - at == 1)
            end = end if instead else at
        space = "" if new[:1] in ",;" else " "
        done = self._put(at, end, i.new, m, before=space)
        done.clause = m or self._around(at)
        done.notes.append("Placed before the mark that ends the last sentence")
        return done

    def _beside(self, start: int, end: int, i: Instruction, new: str, m: _Mark | None) -> _Done:
        if (i.position or "").startswith("before"):
            space = "" if new[-1:].isspace() else " "
            done = self._put(start, start, i.new, None, after=space)
        else:
            space = "" if new[:1] in ",;.:)" or new[:1].isspace() else " "
            done = self._put(end, end, i.new, self._around(start) or m, before=space)
        done.clause = m or self._around(start)
        return done

    # -- definitions -------------------------------------------------------

    def _replace_definition(self, i: Instruction) -> _Done:
        assert i.new is not None and i.term is not None  # noqa: S101, PT018
        new = self._new(i)
        item = re.match(r"\s*\((\w{1,5})\)\s", new)
        if item and (i.target or "").endswith(f"({item[1]})"):
            return self._item_of_definition(i, item[1])
        if not _defines(new, 0, len(new), i.term):
            raise _NotApplied(
                "place_unclear", f'The new wording does not start with the term "{i.term}"'
            )
        m, elsewhere = self._holder(i)
        try:
            start, end = _definition(self.work, i.term, m)
        except _NotApplied as missing:
            named = re.search(
                rf"{_QUOTES}\s*{_loose_pattern(i.term).pattern}\s*{_QUOTES}", self.work.text
            )
            if missing.code != "term_not_found" or i.rule != "replace_definitions" or named:
                raise
            done = self._add_definition(i)
            done.notes.append("The contract had no such definition, so it was added")
            return done
        if i.target and m is None and self._around(start):
            raise _NotApplied("clause_not_found", f"The contract has no clause {i.target}")
        text = self.work.text
        own = re.match(r"\(?[\w.]{1,8}[.)]?\s+(?=[\"“'‘])", self._new(i))
        if own and text[:start].rstrip().endswith(own[0].strip()):
            start = text.rindex(own[0].strip(), 0, start)
        done = self._put(start, end, i.new, m)
        done.clause = m or self._around(start)
        done.notes += elsewhere
        assert done.spot is not None  # noqa: S101
        self.work.terms = [
            t
            for t in self.work.terms
            if not (t.start <= start and t.end >= start + 1 and t.term == i.term)
        ]
        self.work.terms.append(_Mark(done.spot.start, done.spot.end, term=i.term))
        return done

    def _item_named(self, i: Instruction) -> str | None:
        """Read "clause (b) of the definition of X is replaced", if the wording is that clause."""
        if not i.term or not i.new or i.op not in {"other", "replace_clause", "replace_definition"}:
            return None
        if i.op == "other" and i.rule != "unclear_change":
            return None
        opens = re.match(r"\s*\((\w{1,5})\)\s", self._new(i))
        said = self.facts.text[i.range[0] : min(i.range[1], i.new[0])]
        named = _ITEM_OF_TERM.findall(said)
        same = opens is not None and [x or y for x, y in named] == [opens[1]]
        return opens[1] if opens and same and _WHOLE_ITEM.search(said) else None

    def _item_of_definition(self, i: Instruction, value: str) -> _Done:
        """Replace clause (b) of a definition, which the outline gives to the whole list."""
        assert i.new is not None and i.term is not None  # noqa: S101, PT018
        above = (i.target or "").removesuffix(f"({value})")
        m, elsewhere = self._holder(dataclasses.replace(i, target=above or None))
        low, high = _definition(self.work, i.term, m)
        if above and m is None and self._around(low):
            raise _NotApplied("clause_not_found", f"The contract has no clause {above}")
        at = part(self.work.text, low, high, value)
        if at is None:
            raise _NotApplied(
                "clause_not_found", f"It is unclear where ({value}) of the definition is"
            )
        done = self._put(*at, i.new, None)
        done.clause = self._around(at[0])
        done.notes += elsewhere
        return done

    def _holder(self, i: Instruction) -> tuple[_Mark | None, list[str]]:
        """Return the clause that should hold a definition, if the contract has one by that number.

        The numbers of a contract cannot always be read. A term is defined once, and the
        definitions stand together, so the place is known without the number.
        """
        if not i.target:
            return None, []
        try:
            return _clause(self.work, i.target), []
        except _NotApplied as missing:
            if missing.code == "clause_ambiguous":
                with contextlib.suppress(_NotApplied):
                    home = self._home_of_definitions()
                    if any(home is m for m in _look_up(self.work, i.target)):
                        return home, []
            if missing.code != "clause_not_found" or _ATTACHMENT.match(i.target):
                raise
            return None, [f"{missing.reason}, so the place is that of its other definitions"]

    def _add_definition(self, i: Instruction) -> _Done:
        assert i.new is not None and i.term is not None  # noqa: S101, PT018
        work = self.work
        holder = (
            (i.position or "").removeprefix("in ") if (i.position or "").startswith("in ") else ""
        )
        if i.target and holder and i.target != holder:
            done = self._insert_clause(i, i.target)
        else:
            m, elsewhere = self._holder(i)
            if m is None:
                m = self._home_of_definitions(numbered=not elsewhere)
            try:
                _definition(work, i.term, m if _in_attachment(m) else None)
            except _NotApplied as missing:
                if missing.code != "term_not_found":
                    raise
            else:
                raise _NotApplied("term_exists", f'"{i.term}" is already defined there')
            at, note = self._alphabetical(m, i.term)
            if at is None and m.clause is None:
                raise _NotApplied("clause_not_found", f"The contract has no clause {i.target}")
            if at is None:
                end = _tight(work.text, m.start, m.end)[1]
                done = self._put(end, end, i.new, m, before="\n\n")
            else:
                holder_of_it = m if m.clause else None
                done = self._put(at, at, i.new, holder_of_it, after="\n\n")
                done.clause = holder_of_it
            done.notes += [note, *elsewhere]
        assert done.spot is not None  # noqa: S101
        work.terms.append(_Mark(done.spot.start, done.spot.end, term=i.term))
        return done

    def _alphabetical(self, m: _Mark, term: str) -> tuple[int | None, str]:
        """Where a definition goes in a list that is in alphabetical order.

        A few terms out of place do not matter: contracts seldom sort all of them.
        """
        text = self.work.text
        listed = [
            (text.rfind("\n", 0, start) + 1, _letters(name))
            for start, name in self._listed_terms()
            if m.start <= start < m.end
        ]
        names = [name for _, name in listed]
        ordered = sum(a <= b for a, b in pairwise(names))
        if len(names) > 1 and ordered >= _MOSTLY * (len(names) - 1):
            own = _letters(term)
            # Moving past one term puts it on either the right or the wrong
            # side. Keep the first position with the fewest mistakes.
            best = cost = lowest = 0
            for n, name in enumerate(names, 1):
                cost += 1 if name > own else -1
                if cost < lowest:
                    best, lowest = n, cost
            if best < len(names):
                return listed[best][0], "Placed in alphabetical order"
            last = self._definition_end(listed[-1][0], m.end)
            if last is not None and last < m.end:
                return last, "Placed in alphabetical order"
        return None, "Placed at the end of the clause"

    def _definition_end(self, start: int, stop: int) -> int | None:
        """Where the paragraph after a definition starts."""
        ends = [t.end for t in self.work.terms if start <= t.start < start + 12]
        if not ends:
            return None
        gap = re.compile(r"\s*\n\s*").match(self.work.text, max(ends), stop)
        return gap.end() if gap else None

    def _listed_terms(self) -> list[tuple[int, str]]:
        """Return the terms that are defined at the start of a line, in order."""
        text = self.work.text
        found = {
            t.start: t.term
            for t in self.work.terms
            if t.term
            and not text[text.rfind("\n", 0, t.start) + 1 : t.start].strip(" \t\"“'‘")
            and _defines(text, t.start, t.end, t.term)
        }
        return sorted(found.items())

    def _home_of_definitions(self, *, numbered: bool = True) -> _Mark:
        """Find the one clause that holds nearly all definitions, or else the list itself."""
        spots = [start for start, _ in self._listed_terms()]
        homes = [
            m
            for m in self.work.clauses
            if len(spots) >= _A_LIST
            and sum(m.start <= x < m.end for x in spots) >= _MOSTLY * len(spots)
        ]
        if not homes and not numbered and len(spots) >= _A_LIST:
            return _Mark(spots[0], len(self.work.text))
        if not homes:
            raise _NotApplied(
                "place_unclear", "The amendment does not say where the definition goes"
            )
        return min(homes, key=lambda m: m.end - m.start)

    # -- everything --------------------------------------------------------

    def _restate(self, i: Instruction, *, sure: bool = False) -> _Done:
        low, high = i.new or self.amendment.range
        if low >= high:
            low, high = 0, len(self.facts.text)
        work = self.work
        whole = len(work.text)
        if not sure:
            self._check_name(i)
            ours = clash(work.text, self.new_title) if i.new is None else None
            if ours:
                raise _NotApplied(
                    "other_document",
                    f"It restates the {_capitals(self.new_title or '')}, and this contract is "
                    f"called {_capitals(ours)}",
                )
        end = self._kept_attachments(i)
        if (high - low) * _LEAST_OF_WHOLE < end:
            # often a page that only says "[See attached]"
            raise _NotApplied(
                "wording_elsewhere",
                "What should take the place of the whole contract is far shorter than it",
            )
        replaced = tuple(m.clause.id for m in work.clauses if m.clause and m.start < end)
        work.clauses = [m for m in work.clauses if m.start >= end]
        for m in work.clauses:
            m.parent = m.parent if m.parent in work.clauses else None
        work.terms = [m for m in work.terms if m.start >= end]
        done = self._put(0, end, (low, high), None, after="\n\n" if end < whole else "")
        done.touched = replaced
        self._bring_clauses((low, high), 0, None, None)
        work.terms.extend(
            _Mark(t.start - low, t.end - low, term=t.term)
            for t in self.facts.terms
            if low <= t.start and t.end <= high
        )
        what = "A copy attached to the amendment" if i.new else "The amending document"
        kept = ", except the attachments that the instruction leaves alone"
        done.notes.append(
            f"{what} takes the place of the whole contract{kept if end < whole else ''}"
        )
        return done

    # -- a copy with marks -------------------------------------------------

    def _marked_copy(self, i: Instruction) -> list[_Done]:
        """Make the changes that an attached copy shows by striking out and underlining."""
        assert i.new is not None  # noqa: S101
        low, high = i.new
        marks = self.amendment.marks.within(low, high)
        found = find_edits(self.work.text, self.facts.text[low:high], marks)
        if found.known < _HALF:
            raise _NotApplied(
                "place_unclear",
                "The changes are marked in a copy of a contract that reads differently",
            )
        if found.placed < _MOSTLY:
            done = self._restate(i, sure=True)
            done.notes.append(
                "The copy was not made from this wording, so an earlier amendment may be missing"
            )
            return [done]
        out: list[_Done] = []
        for e in reversed(found.edits):
            new = (low + e.new[0], low + e.new[1])
            if e.at is None:
                part = dataclasses.replace(i, op="other", new=new if new[0] < new[1] else None)
                words = " ".join((e.struck or self.facts.text[slice(*new)]).split())
                short = words if len(words) <= _QUOTED else words[:_QUOTED] + "…"
                verb = "strikes out" if e.struck else "adds"
                self.open.append(
                    (part, "place_unclear", f"The copy {verb} “{short}”, and it is unclear where")
                )
                continue
            out.append(self._marked_change(i, e, e.at, new))
        out.reverse()
        self.open.reverse()
        if found.unmarked and out:
            out[0].notes.append(
                f"The copy differs from this contract in {found.unmarked} other places that it "
                "does not mark. They were left as they are."
            )
        return out

    def _marked_change(self, i: Instruction, e: Edit, at: Range, new: Range) -> _Done:
        start, end = at
        here = [
            m
            for m in self.work.clauses
            if m.start <= start and (start < m.end or (start == end == m.end))
        ]
        inside = max(here, key=lambda m: (m.start, -m.end), default=None)
        renamed = [m for m in self.work.clauses if start - 2 <= m.start <= end]
        for m in renamed:  # the number of the clause may be among the words that change
            m.clause = self._as_in_the_copy(m, new)
        op: Op = "replace_text" if e.struck and new[0] < new[1] else "insert_text"
        done = self._put(start, end, new if new[0] < new[1] else None, inside)
        if new[0] < new[1]:
            self._bring_marked_clauses(new, start, inside, renamed)
        else:
            op = "delete_text"
        done.instruction = dataclasses.replace(
            i, op=op, new=new if new[0] < new[1] else None, target=inside.label if inside else None
        )
        return done

    def _as_in_the_copy(self, m: _Mark, new: Range) -> Clause | None:
        if m.clause is None:
            return None
        near = [c for c in self.facts.clauses if new[0] - 2 <= c.start <= new[1]]
        if len(near) != 1 or _ATTACHMENT.match(near[0].label):
            return m.clause
        return dataclasses.replace(m.clause, label=near[0].label, heading=near[0].heading)

    def _bring_marked_clauses(
        self, new: Range, at: int, inside: _Mark | None, renamed: Sequence[_Mark]
    ) -> None:
        taken = {m.clause.label for m in renamed if m.clause}
        records = [
            dataclasses.replace(c, end=min(c.end, new[1]))
            for c in self.facts.clauses
            if new[0] <= c.start < new[1] and c.label not in taken
        ]
        self.work.add_clauses(
            records,
            lambda s, e: (s - new[0] + at, e - new[0] + at),
            inside,
            f"{self.facts.doc}:",
        )

    def _check_name(self, i: Instruction) -> None:
        """Refuse to replace this contract when the instruction names a different one."""
        said = _NAMED_CONTRACT.findall(self.facts.text[slice(*i.range)])
        name = " ".join((said[0] if said else self.amendment.base_title or "").split())
        name = re.sub(r"(?i)^(?:(?:amended|and|restated|original|existing|the)\s+)+", "", name)
        if len(name.split()) < 2:  # "Agreement" alone says nothing
            return
        words = r"\s+".join(re.escape(w) for w in name.split())
        # in the title, or in "this Credit Agreement"; not in "the Credit Agreement dated ..."
        title = rf"(?m)^[^\S\n]*(?:(?:[A-Z][\w&'’.,-]*|and|&|of|to)\s+)*(?i:{words})\b"
        if not re.search(
            rf"{title}|(?i:\bthis\s+(?:\w+\s+){{0,5}}?{words}\b)", self.work.text[:_TITLE_PART]
        ):
            raise _NotApplied(
                "place_unclear",
                f"It replaces the {name}, which is not what this contract is called",
            )

    def _kept_attachments(self, i: Instruction) -> int:
        """Return where the attachments start that a new contract does not replace."""
        text = self.work.text
        if not _NOT_THE_ATTACHMENTS.search(self.facts.text, *i.range):
            return len(text)
        starts = [
            m.start
            for m in self.work.clauses
            if m.parent is None and m.clause and _ATTACHMENT.match(m.clause.label)
        ]
        if not starts:
            raise _NotApplied(
                "place_unclear", "The attachments stay as they are, but none was found"
            )
        return min(starts)


def _is_reserved(clause: str) -> bool:
    """Tell whether a clause is only a number that is kept free."""
    return bool(
        re.fullmatch(
            r"(?i)\W*(?:(?:section|article|clause)\s+)?[\w.()]{1,12}[\s\W]*"
            r"(?:(?:intentionally\s+)?(?:reserved|omitted|deleted|(?:left\s+)?blank))[\s\W]*",
            clause,
        )
    )


def _has_heading(new: str) -> bool:
    """Tell whether wording starts with a few words that look like a heading."""
    first = re.match(r"\W*([^\n.:–—]{2,90})(?:[.:–—]|\n|$)", new)
    if first is None:
        return False
    words = re.findall(r"[^\W\d_][\w’'-]*", first[1])
    return 0 < len(words) <= _HEADING_WORDS and sum(w[0].isupper() for w in words) * 2 >= len(words)


_TITLE_PART = 6000
_NAMED_CONTRACT = re.compile(
    r"\b((?:[A-Z][\w&'’-]*\s+(?:(?:and|of|for)\s+)?){1,7}"
    r"(?:Agreement|AGREEMENT|Contract|CONTRACT|Lease|LEASE|Plan|PLAN|Deed|DEED))\b"
)
_LEAST_OF_WHOLE = 5  # a new contract is at least a fifth as long as the old one
_NOT_THE_ATTACHMENTS = re.compile(
    r"(?i)\b(?:excluding|other\s+than|except(?:ing)?(?:\s+for)?|but\s+not)\s+(?:any\s+of\s+)?"
    r"(?:the\s+|its\s+|any\s+)?(?:schedules?|exhibits?|annex(?:es)?|appendi(?:x|ces)|attachments?)\b"
)
_HEADING_WORDS = 12
_ENOUGH_WORDS = 3  # so that words found once are the ones that are meant
_MOSTLY = 0.8
_HALF = 0.5
_EARLY = 0.2
_ITEM_OF_TERM = re.compile(
    r"(?i)(?:sub-?)?(?:clause|paragraph|section|item|part)\s+\((\w{1,5})\)\s+(?:of|in|to)\s+"
    r"(?:the|such|said|that)\s+(?:defined\s+term|definition)"
    r"|definition\b[^.;]{0,160}?\bclause\s+\((\w{1,5})\)\s+there(?:of|in)"
)
_WHOLE_ITEM = re.compile(
    r"(?i)\b(?:amended\s+and\s+restated|amending\s+and\s+restating|replac\w+\s+(?:sub-?)?clause"
    r"|(?:in\s+its\s+entirety)|(?:is|are)\s+(?:hereby\s+)?replaced)\b"
)
_NAMES_HEADING = re.compile(  # Section 9 of the Plan ("Administration; Delegation")
    r"(?:^|\s)(?:(?i:section|clause|article|paragraph))\s+[\w.()]{1,14}(?:\s+(?:of|to)\s+(?:the|this)"
    r"(?:\s+[A-Z][\w-]*){1,4})?\s*\(?\s*[\"“]([^\"”()\n]{4,80})[\"”]\s*\)?\s*(?:is|are|shall|of)\b"
)
_SIGNING = re.compile(r"\n\s*(?:IN\s+WITNESS\s+WHEREOF|In\s+Witness\s+Whereof)\b")
_SHRINKS = 8  # a clause that is replaced seldom loses this much of its length
_LONG = 3000
_QUOTED = 60
_A_LIST = 5


def _letters(term: str) -> str:
    """Return a term as it is sorted in a list of definitions."""
    return re.sub(r"[^\w ]", "", " ".join(term.split())).casefold()


def _with_space(text: str, start: int, end: int) -> Range:
    """Take one space along with deleted words, so that two are not left."""
    if start and text[start - 1] == " " and (end == len(text) or text[end] in " .,;:)\n"):
        return start - 1, end
    if (start == 0 or text[start - 1].isspace()) and end < len(text) and text[end] == " ":
        return start, end + 1
    return start, end


def _order(label: str) -> tuple[str, str] | None:
    """Split a label into what it belongs to and its own number: ``15.11``, ``5A``, ``8(d)``."""
    head, _, last = label.rpartition(" > ")
    stem = f"{head} > " if head else ""
    last = _KIND.sub("", last)
    named = _ATTACHMENT.match(last)
    if named:
        stem += named[0] + " "
        last = last[named.end() :].strip()
    if m := re.fullmatch(r"(.*)\((\w{1,5})\)", last):
        return stem + m[1], m[2]
    if m := re.fullmatch(r"(?:(.*)\.)?(\d{1,4}[A-Z]{0,2})", last):
        return stem + (m[1] or ""), m[2]
    if m := re.fullmatch(r"[A-Z](?:-\d{1,3})?|[IVX]{2,5}", last):
        return stem, m[0]
    return None


_ROMAN = {
    v: n
    for n, v in enumerate(
        [
            "i",
            "ii",
            "iii",
            "iv",
            "v",
            "vi",
            "vii",
            "viii",
            "ix",
            "x",
            "xi",
            "xii",
            "xiii",
            "xiv",
            "xv",
            "xvi",
            "xvii",
            "xviii",
            "xix",
            "xx",
        ],
        1,
    )
}


def _rank(value: str, *, roman: bool) -> tuple[int, int, str]:
    """Rank a number among its siblings: 5 < 5A < 5AA < 6, (a) < (b), (i) < (ii)."""
    if roman and value.lower() in _ROMAN:
        return _ROMAN[value.lower()], 0, ""
    if m := re.fullmatch(r"(\d+)(\w*)", value):
        return int(m[1]), len(m[2]), m[2]
    letters, _, number = value.lower().partition("-")
    return len(letters) * 100 + ord(letters[0]), int(number or 0), letters


# -------------------------------------------------------------- entry points


def consolidate(
    base: Facts,
    amendments: Sequence[tuple[Facts, Amendment]],
    as_of: datetime.date | None = None,
) -> Consolidated:
    """Apply amendments in order of effective date, then in the order given.

    An amendment without a known date keeps its place after the one before it.
    With ``as_of``, amendments that take effect later, or whose date is not
    known, are not applied, and each of their instructions is reported. So is a
    single instruction with a later date of its own. That instruction acts
    on the wording in force on its own date, including intervening amendments.
    """
    texts = {base.doc: base.text}
    for facts, _ in amendments:
        if texts.setdefault(facts.doc, facts.text) != facts.text:
            raise ValueError(f"two documents have the id {facts.doc!r}")
    work = _Work(base)
    done: list[tuple[Instruction, str, _Done]] = []
    problems: list[Problem] = []
    renumbered = False
    for facts, amendment, date in _in_order(amendments):
        blocked: tuple[Code, str] | None = None
        if as_of is not None and date is None:
            blocked = "no_effective_date", "The date this amendment takes effect is not known"
        elif as_of is not None and date is not None and date > as_of.isoformat():
            blocked = "not_in_effect", f"It takes effect on {date}"
        if blocked:
            problems.extend(
                Problem(instruction=i, doc=facts.doc, code=blocked[0], reason=blocked[1])
                for i in amendment.instructions
            )
            continue
        applier = _Applier(work, facts, amendment)
        uncertain = renumbered
        for i in amendment.instructions:
            renumbered = renumbered or i.rule == "renumbered_rest"
            try:
                for d in applier.apply(i):
                    if uncertain and i.target:
                        d.notes.append(_SINCE_RENUMBERED)
                    done.append((d.instruction or i, facts.doc, d))
                problems += [
                    Problem(instruction=part, doc=facts.doc, code=code, reason=reason)
                    for part, code, reason in applier.open
                ]
                applier.open.clear()
            except _NotApplied as why:
                problems.append(
                    Problem(instruction=i, doc=facts.doc, code=why.code, reason=why.reason)
                )
    return _finish(base, work, done, problems)


def instruction_date(date: str | None, instruction: Instruction) -> str | None:
    """Return the first day both the amendment and its instruction apply."""
    if date and instruction.effective:
        return max(date, instruction.effective)
    return date


def _in_order(
    amendments: Sequence[tuple[Facts, Amendment]],
) -> list[tuple[Facts, Amendment, str | None]]:
    keyed: list[tuple[str, int, tuple[Facts, Amendment, str | None]]] = []
    previous = ""
    for n, (facts, amendment) in enumerate(amendments):
        date = amendment.effective_date or facts.date
        previous = date or previous
        groups: dict[str | None, list[Instruction]] = {}
        for i in amendment.instructions:
            groups.setdefault(instruction_date(date, i), []).append(i)
        for day, items in groups.items():
            part = amendment
            if len(groups) > 1:
                part = dataclasses.replace(amendment, instructions=tuple(items))
            keyed.append((day or previous, n, (facts, part, day)))
    keyed.sort(key=lambda k: k[:2])
    return [k[2] for k in keyed]


def _finish(
    base: Facts,
    work: _Work,
    done: Sequence[tuple[Instruction, str, _Done]],
    problems: Sequence[Problem],
) -> Consolidated:
    segments: list[Segment] = []
    pos = 0
    for p in work.pieces:
        end = pos + len(p.text)
        if p.by is not None:
            runs = p.by.written
            if runs and runs[-1][1] == pos:
                runs[-1] = (runs[-1][0], end)
            else:
                runs.append((pos, end))
        last = segments[-1] if segments else None
        joined = (
            last is not None
            and last.doc == p.doc
            and (p.doc is None or last.source + last.end - last.start == p.source)
        )
        if last is not None and joined:
            segments[-1] = Segment(last.start, end, last.doc, last.source)
        else:
            segments.append(Segment(pos, end, p.doc, p.source))
        pos = end
    alive = {id(m) for m in work.clauses}
    clauses: list[Clause] = []
    for m in sorted(work.clauses, key=lambda m: (m.start, -m.end)):
        assert m.clause is not None  # noqa: S101
        parent = m.parent
        while parent is not None and id(parent) not in alive:
            parent = parent.parent
        clauses.append(
            dataclasses.replace(
                m.clause,
                start=m.start,
                end=m.end,
                parent=parent.clause.id if parent and parent.clause else None,
            )
        )
    here = {id(s) for s in work.spots}
    changes = [
        Change(
            instruction=i,
            doc=doc,
            clause=d.clause.clause.id if d.clause and d.clause.clause else None,
            label=d.clause.label if d.clause else None,
            before=d.before,
            after=d.after,
            at=(d.spot.start, d.spot.end) if d.spot and id(d.spot) in here else None,
            loose=d.loose,
            notes=tuple(d.notes),
            touched=d.touched,
            written=tuple(d.written),
        )
        for i, doc, d in done
    ]
    return Consolidated(
        doc=base.doc,
        text=work.text,
        segments=tuple(segments),
        changes=tuple(changes),
        problems=tuple(problems),
        clauses=tuple(clauses),
        term_ranges=tuple((t.term, (t.start, t.end)) for t in work.terms if t.term),
    )


# ---------------------------------------------------------------- moving facts


def carry_facts(
    base: Facts, amendments: Sequence[tuple[Facts, Amendment]], consolidated: Consolidated
) -> Facts:
    """Move the facts of the contract and its amendments to the consolidated text.

    A fact of the contract stays when its text did. A fact of an amendment comes
    across when it lies inside new wording, with the id of its document in
    front. A fact whose text was altered is dropped, and its id is listed as JSON
    in ``metadata["dropped"]``. A party or a term only loses the mentions that
    were altered. References in new wording are matched to clauses again by
    number, because the amendment's own clauses have other numbers.
    """
    clauses = {c.id: c for c in consolidated.clauses}
    by_label: dict[str, list[str]] = {}
    for c in consolidated.clauses:
        by_label.setdefault(_key(_full_label(c, clauses)), []).append(c.id)
    dropped = [c.id for c in base.clauses if c.id not in clauses]
    out: dict[str, list[Any]] = {name: [] for name in _CARRIED}
    uses_left: dict[str, tuple[Range, ...]] = {}  # of terms whose definition was changed

    def from_base(start: int, end: int) -> Range | None:
        return consolidated.locate(base.doc, start, end)

    for name in _CARRIED:
        for fact in getattr(base, name):
            moved = _moved(fact, from_base)
            if moved is None:
                dropped.append(fact.id)
                if isinstance(fact, Term):
                    uses_left[_name(fact.term)] = _survivors(fact.uses, from_base)
            elif isinstance(moved, Reference):
                still = tuple(t for t in moved.targets if t in clauses)
                out[name].append(dataclasses.replace(moved, targets=still))
            else:
                out[name].append(moved)

    done = {base.doc}
    for facts, _ in amendments:
        if facts.doc in done:
            continue
        done.add(facts.doc)

        for name in _CARRIED:
            for fact in getattr(facts, name):
                spots = consolidated.places(facts.doc, fact.start, fact.end)
                copies = [_moved(fact, _beside(consolidated, facts.doc, at), f"{facts.doc}:")
                          for at in spots]  # fmt: skip
                if not any(copies) and isinstance(fact, Party | Term):
                    _add_mentions(out[name], fact, _beside(consolidated, facts.doc, None))
                for moved in copies:
                    if moved is None:
                        continue
                    if not isinstance(moved, Reference):
                        out[name].append(moved)
                        continue
                    cited = labels_in(facts.text[fact.start : fact.end])
                    found = [by_label.get(_key(x), []) for x in cited]
                    targets = tuple(dict.fromkeys(ids[0] for ids in found if len(ids) == 1))
                    out[name].append(dataclasses.replace(moved, targets=targets))
    for n, term in enumerate(out["terms"]):
        more = uses_left.pop(_name(term.term), ())
        if more:
            out["terms"][n] = dataclasses.replace(term, uses=_merged(term.uses, more))
    metadata = dict(base.metadata)
    metadata["dropped"] = json.dumps(dropped)
    metadata["amended_by"] = json.dumps(list(dict.fromkeys(c.doc for c in consolidated.changes)))
    result = Facts(
        doc=base.doc,
        text=consolidated.text,
        title=base.title,
        date=base.date,
        clauses=consolidated.clauses,
        metadata=metadata,
        **_unique(out, {c.id for c in consolidated.clauses}),
    )
    result.check()
    return result


_CARRIED = ("parties", "terms", "references", "norms", "deadlines", "amounts")
_NAMES_USED = {"mentions", "uses"}  # places where a name is used, which can go one by one
_ONE_RANGE = {"bearer", "action", "trigger", "base"}
_SOME_RANGES = {"counterparties", "conditions", "exceptions", "timing"}


def _moved(fact: Fact, where: Callable[[int, int], Range | None], prefix: str = "") -> Fact | None:
    """Move a fact to its new place, or give ``None`` if some of its text is not there whole."""
    own = where(fact.start, fact.end)
    if own is None:
        return None
    values: dict[str, Any] = {"id": prefix + fact.id, "start": own[0], "end": own[1]}
    for item in dataclasses.fields(fact):
        value = getattr(fact, item.name)
        if item.name in _NAMES_USED:
            values[item.name] = _survivors(value, where)
        elif item.name in _SOME_RANGES:
            values[item.name] = _survivors(value, where)
            if len(values[item.name]) < len(value):
                return None
        elif item.name in _ONE_RANGE and value is not None:
            values[item.name] = where(*value)
            if values[item.name] is None:
                return None
    return dataclasses.replace(fact, **values)


def _beside(
    consolidated: Consolidated, doc: str, near: Range | None
) -> Callable[[int, int], Range | None]:
    """Find ranges of a document, in the copy nearest to ``near`` when there are several."""

    def where(start: int, end: int) -> Range | None:
        places = consolidated.places(doc, start, end)
        if near is None:
            return next(iter(places), None)
        return min(places, key=lambda r: abs(r[0] - near[0]), default=None)

    return where


def _survivors(
    ranges: Iterable[Range], where: Callable[[int, int], Range | None]
) -> tuple[Range, ...]:
    return tuple(at for r in ranges if (at := where(*r)))


def _merged(a: Iterable[Range], b: Iterable[Range]) -> tuple[Range, ...]:
    return tuple(sorted({*a, *b}))


def _unique(facts: Mapping[str, Sequence[Any]], seen: set[str]) -> dict[str, tuple[Any, ...]]:
    """Give a second fact with the same id another one."""
    out: dict[str, tuple[Any, ...]] = {}
    for kind, items in facts.items():
        kept: list[Any] = []
        for fact in items:
            name, count = fact.id, 1
            while name in seen:
                count += 1
                name = f"{fact.id}~{count}"
            seen.add(name)
            kept.append(fact if name == fact.id else dataclasses.replace(fact, id=name))
        out[kind] = tuple(kept)
    return out


def _name(value: str) -> str:
    return " ".join(value.split()).casefold()


def _add_mentions(
    known: list[Any], fact: Party | Term, where: Callable[[int, int], Range | None]
) -> None:
    """Record that new wording names a party or a term that the contract already introduced."""
    given = (fact.name, *fact.aliases) if isinstance(fact, Party) else (fact.term,)
    names = {_name(x) for x in given}
    used = _survivors(fact.mentions if isinstance(fact, Party) else fact.uses, where)
    if not used:
        return
    for n, other in enumerate(known):
        if isinstance(other, Party) and names & {_name(x) for x in (other.name, *other.aliases)}:
            known[n] = dataclasses.replace(other, mentions=_merged(other.mentions, used))
            return
        if isinstance(other, Term) and _name(other.term) in names:
            known[n] = dataclasses.replace(other, uses=_merged(other.uses, used))
            return


def _full_label(clause: Clause, known: Mapping[str, Clause]) -> str:
    """``5.1(b)`` for a clause recorded as ``(b)`` under ``5.1``."""
    label = clause.label
    parent = clause.parent
    while label.startswith("(") and parent is not None:
        label = known[parent].label + label
        parent = known[parent].parent
    return label


# ------------------------------------------------------------ finding the base

_COMPANY_FORM = re.compile(
    r"\b(?:inc|incorporated|llc|l\.l\.c|ltd|limited|corp|corporation|plc|llp|l\.p|company|co|gmbh"
    r"|s\.a|n\.v|b\.v)\b\.?",
    re.IGNORECASE,
)
_CLOSE = 0.1


def _words(value: str, *, company: bool = False) -> frozenset[str]:
    value = _COMPANY_FORM.sub(" ", value) if company else value
    return frozenset(re.findall(r"\w+", value.casefold())) - {"the", "and", "of", "a"}


def match_base(
    amendment: Amendment, candidates: Sequence[Facts]
) -> list[tuple[str, float, tuple[str, ...]]]:
    """Which contract an amendment changes: candidates with a score and reasons, best first.

    Two candidates that fit about equally well both stay in the list, and their
    reasons say so. Candidates that share nothing with the amendment are left out.
    """
    scored: list[tuple[str, float, tuple[str, ...]]] = []
    for facts in candidates:
        score = 0.0
        reasons: list[str] = []
        opening = facts.text[:5000]
        if amendment.base_title:
            wanted = _words(amendment.base_title)
            titles = _words(facts.title)
            title = amendment.base_title
            if titles and wanted == titles:
                score += 0.3 if len(wanted) > 1 else 0.1
                reasons.append(f"same title: {facts.title}")
            elif len(wanted) > 1 and (
                wanted < titles
                or any(_find(opening, x, 0, 1500) for x in {title, title.upper(), title.title()})
            ):
                score += 0.2
                reasons.append(f"the title or opening has {title}")
        if amendment.base_date:
            if facts.date == amendment.base_date:
                score += 0.4
                reasons.append(f"same date: {facts.date}")
            elif facts.date is None and amendment.base_date in dates_in(opening):
                score += 0.3
                reasons.append(f"its opening gives the date {amendment.base_date}")
            elif facts.date is not None:
                score -= 0.2
                reasons.append(f"another date: {facts.date} and not {amendment.base_date}")
        shared, count = _shared_parties(amendment.parties, facts, opening)
        if shared:
            score += 0.3 * min(1.0, len(shared) / max(1, min(2, count)))
            reasons.append("same parties: " + ", ".join(shared))
        if score > 0:
            scored.append((facts.doc, round(min(score, 1.0), 3), tuple(reasons)))
    scored.sort(key=lambda s: -s[1])
    if len(scored) > 1:
        near = [s[0] for s in scored if s[1] >= scored[0][1] - _CLOSE]
        if len(near) > 1:
            note = "ambiguous: " + ", ".join(near) + " fit about equally well"
            scored = [(d, s, (*why, note)) if d in near else (d, s, why) for d, s, why in scored]
    return scored


def _shared_parties(names: Sequence[str], facts: Facts, opening: str) -> tuple[list[str], int]:
    """Names in the amendment that the contract also gives, and how many could have matched."""
    known = [_words(x, company=True) for p in facts.parties for x in (p.name, *p.aliases)]
    shared: dict[frozenset[str], str] = {}
    wanted = {_words(n, company=True): n for n in reversed(names)}
    for words, name in wanted.items():
        if not words:
            continue
        if words in known or (not known and _find(opening, name, 0, len(opening))):
            shared[words] = name
    return list(shared.values()), len(wanted)
