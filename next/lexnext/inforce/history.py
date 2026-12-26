# SPDX-License-Identifier: MIT
"""A contract and its amendments, and the wording in force on any date."""

from __future__ import annotations

import dataclasses
import datetime
import re
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from lexnext import extract
from lexnext.core.document import Document
from lexnext.files import open_document
from lexnext.graph.amend_apply import (
    Change,
    Consolidated,
    Origin,
    Problem,
    consolidate,
    instruction_date,
)
from lexnext.graph.amend_read import Amendment, dates_in, read_amendments
from lexnext.graph.facts import Facts
from lexnext.graph.marked import Marks, without_struck
from lexnext.graph.read_result import facts_from_result

type Range = tuple[int, int]
type Source = Document | Facts | str | Path
type Group = Literal["unclear", "beside", "other_document", "later"]

KINDS = ("clause.numbered", "term.definition", "reference.clause")
_BESIDE = frozenset({"standalone_term", "read_as"})


@dataclass(frozen=True, slots=True)
class Quote:
    """Words of one of the documents, with where they stand in it."""

    document: str
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class AppliedChange:
    """A change that is in the wording, and the instruction that made it."""

    number: int
    amendment: str
    effective: str | None  # ISO 8601
    instruction: Quote
    action: str  # such as "Clause replaced"
    clause: str | None  # its number, such as "5.1(b)"
    term: str | None
    before: str
    after: str
    at: Range | None  # the new words in ``Version.text``, if no later change removed them
    sources: tuple[Quote, ...]  # where the new words were copied from
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OpenPoint:
    """An instruction that is not in the wording, and why."""

    number: int
    group: Group
    amendment: str
    effective: str | None
    instruction: Quote
    reason: str
    clause: str | None
    term: str | None
    at: Range | None  # the clause or definition it may touch, in ``Version.text``


@dataclass(frozen=True, slots=True)
class Version:
    """The wording on one date. ``unclear`` lists what a person still has to settle."""

    contract: str
    date: datetime.date | None  # ``None`` with every amendment applied
    text: str
    changes: tuple[AppliedChange, ...]
    open_points: tuple[OpenPoint, ...]
    warnings: tuple[str, ...]
    consolidated: Consolidated

    def _group(self, group: Group) -> tuple[OpenPoint, ...]:
        return tuple(p for p in self.open_points if p.group == group)

    @property
    def unclear(self) -> tuple[OpenPoint, ...]:
        """Instructions that change this contract but could not be carried out safely."""
        return self._group("unclear")

    @property
    def beside(self) -> tuple[OpenPoint, ...]:
        """New terms that stand in an amendment only and change no clause."""
        return self._group("beside")

    @property
    def later(self) -> tuple[OpenPoint, ...]:
        """Changes that take effect after ``date``."""
        return self._group("later")

    @property
    def other_documents(self) -> tuple[OpenPoint, ...]:
        """Changes to another document than this contract."""
        return self._group("other_document")

    def source(self, start: int, end: int) -> list[Origin]:
        """Return the document and position each part of a range was copied from."""
        return self.consolidated.origin(start, end)

    def clause(self, label: str) -> str | None:
        """Return the wording of a clause, or ``None`` if there is no such clause."""
        place = self._exact(label)
        return self.text[slice(*place)].strip() if place else None

    def _exact(self, label: str) -> Range | None:
        return self.consolidated.find(label, exact=True)

    def doubts(self, label: str) -> tuple[OpenPoint, ...]:
        """Return the unclear instructions that may touch a clause or a part of it."""
        return self._doubts(self._exact(label))

    def _doubts(self, place: Range | None) -> tuple[OpenPoint, ...]:
        if place is None:
            return ()
        return tuple(p for p in self.unclear if p.at and p.at[0] < place[1] and place[0] < p.at[1])

    def to_dict(self) -> dict[str, Any]:
        """Return everything as plain data for JSON."""
        return {
            "schema": "in-force/1",
            "contract": self.contract,
            "date": self.date.isoformat() if self.date else None,
            "text": self.text,
            "changes": [dataclasses.asdict(c) for c in self.changes],
            "open_points": [dataclasses.asdict(p) for p in self.open_points],
            "warnings": list(self.warnings),
            "sources": [
                {"start": s.start, "end": s.end, "document": s.doc, "document_start": s.source}
                for s in self.consolidated.segments
                if s.doc is not None
            ],
        }


@dataclass(frozen=True, slots=True)
class ClauseVersion:
    """The wording of one clause from a date on, until the next one in the list."""

    since: str | None  # ``None`` for the contract as signed
    text: str | None  # ``None`` while there is no such clause
    changes: tuple[AppliedChange, ...]
    doubts: tuple[OpenPoint, ...]


@dataclass(frozen=True)
class History:
    """A contract with its amendments, read once and applied for any date."""

    base: Facts
    pairs: tuple[tuple[Facts, Amendment], ...]
    warnings: tuple[str, ...] = ()

    @cached_property
    def dates(self) -> tuple[datetime.date, ...]:
        """Every date on which something changes, in order."""
        found = {a.effective_date or f.date for f, a in self.pairs}
        found |= {
            instruction_date(a.effective_date or f.date, i)
            for f, a in self.pairs
            for i in a.instructions
            if i.effective
        }
        return tuple(sorted(datetime.date.fromisoformat(d) for d in found if d))

    @property
    def undated(self) -> tuple[str, ...]:
        """Amendments whose date is not known. ``on`` a date leaves them out."""
        return tuple(
            dict.fromkeys(f.doc for f, a in self.pairs if not (a.effective_date or f.date))
        )

    def on(self, date: datetime.date | str | None = None) -> Version:
        """Return the wording in force on ``date``, or with every amendment for ``None``."""
        if date is not None:
            date = _day(date)
        result = consolidate(self.base, self.pairs, date)
        texts = {f.doc: f.text for f, _ in self.pairs} | {self.base.doc: self.base.text}
        return _Views(self, texts, result).version(date)

    def clause(
        self, label: str, *, through: datetime.date | str | None = None
    ) -> tuple[ClauseVersion, ...]:
        """Return the clause as signed and its changes through the given day, inclusive."""
        limit = _day(through) if through is not None else None
        out: list[ClauseVersion] = []
        previous: Version | None = None
        earlier: Range | None = None
        for date in (None, *self.dates):
            if limit and date and date > limit:
                break
            version = self.on(date) if date else _original(self)
            place = version._exact(label)
            text = version.text[slice(*place)].strip() if place else None
            doubts = version._doubts(place)
            since = date.isoformat() if date else None
            made = _changes(previous, earlier, version, place, since) if previous and since else ()
            if (
                made
                or not out
                or text != out[-1].text
                or _issues(doubts) != _issues(out[-1].doubts)
            ):
                out.append(ClauseVersion(since, text, made, doubts))
            previous, earlier = version, place
        return tuple(out)


def _original(history: History) -> Version:
    return History(history.base, ()).on()


def _issues(points: tuple[OpenPoint, ...]) -> list[OpenPoint]:
    """Compare outstanding instructions independently of their position in a version."""
    return [dataclasses.replace(p, number=0, at=None) for p in points]


def _changes(
    previous: Version, earlier: Range | None, version: Version, place: Range | None, since: str
) -> tuple[AppliedChange, ...]:
    """Use the previous wording for deletions, never the clause beside the resulting gap."""
    if not earlier and not place:
        return ()
    # Two replacements can copy the same words from the same amendment. Use
    # the clauses at the time of the edit to tell the occurrences apart.
    inside = {
        c.id
        for v, bounds in ((previous, earlier), (version, place))
        if bounds
        for c in v.consolidated.clauses
        if (c.start, c.end) == bounds
    }
    out = []
    for change in version.changes:
        if change.effective != since:
            continue
        raw = version.consolidated.changes[change.number - 1]
        if (
            (change.at and place and change.at[0] < place[1] and place[0] < change.at[1])
            or not inside.isdisjoint(raw.touched)
            or (not raw.before and raw.clause in inside)
        ):
            out.append(change)
    return tuple(out)


def where_removed(version: Version, number: int) -> int | None:
    """Find where in the text the words stood that a change took out."""
    before = version.consolidated.changes[number - 1].before
    if not before:
        return None
    doc, start, _ = before[0]
    best: tuple[int, int] | None = None
    for s in version.consolidated.segments:
        if s.doc == doc and s.source < start:
            finish = min(start, s.source + s.end - s.start)
            if best is None or finish > best[0]:
                best = (finish, s.start + finish - s.source)
    if best is None and doc != version.contract:
        return None
    return best[1] if best else 0


_ACTIONS = {
    "restate_agreement": "Whole contract replaced",
    "replace_clause": "Clause replaced",
    "delete_clause": "Clause deleted",
    "insert_clause": "Clause added",
    "replace_text": "Words replaced",
    "delete_text": "Words deleted",
    "insert_text": "Words added",
    "append_text": "Words added at the end",
    "replace_definition": "Definition replaced",
    "add_definition": "Definition added",
}


class _Views:
    """Turns the result of ``consolidate`` into what a reader needs."""

    def __init__(self, history: History, texts: Mapping[str, str], result: Consolidated) -> None:
        self.history = history
        self.texts = texts
        self.result = result
        self.dated: dict[str, list[tuple[Range, str | None]]] = {}
        for facts, a in history.pairs:
            self.dated.setdefault(facts.doc, []).append((a.range, a.effective_date or facts.date))
        self.found: dict[tuple[str | None, str | None], Range | None] = {}

    def version(self, date: datetime.date | None) -> Version:
        return Version(
            contract=self.history.base.doc,
            date=date,
            text=self.result.text,
            changes=tuple(self.change(n, c) for n, c in enumerate(self.result.changes, 1)),
            open_points=tuple(self.point(n, p) for n, p in enumerate(self.result.problems, 1)),
            warnings=self.history.warnings,
            consolidated=self.result,
        )

    def quote(self, doc: str, start: int, end: int) -> Quote:
        return Quote(doc, start, end, self.texts[doc][start:end])

    def effective(self, doc: str, item: Change | Problem) -> str | None:
        at = item.instruction.range[0]
        parts = self.dated[doc]
        date = next((d for (a, b), d in parts if a <= at < b), parts[0][1])
        return instruction_date(date, item.instruction)

    def words(self, origins: Sequence[Origin]) -> str:
        return "".join(self.texts[doc][a:b] for doc, a, b in origins)

    def change(self, number: int, c: Change) -> AppliedChange:
        i = c.instruction
        action = _ACTIONS.get(i.op, "Changed")
        if i.op == "delete_text" and i.rule == "delete_definition":
            action = "Definition deleted"
        return AppliedChange(
            number=number,
            amendment=c.doc,
            effective=self.effective(c.doc, c),
            instruction=self.quote(c.doc, *i.range),
            action=action,
            clause=i.target or c.label,
            term=i.term,
            before=self.words(c.before),
            after=self.words(c.after),
            at=c.at,
            sources=tuple(self.quote(*o) for o in c.after),
            notes=c.notes,
        )

    def point(self, number: int, p: Problem) -> OpenPoint:
        i = p.instruction
        group: Group = "unclear"
        reason = p.reason
        if p.code == "not_in_effect":
            group = "later"
        elif p.code == "other_document":
            group = "other_document"
        elif i.rule in _BESIDE and p.code == "not_mechanical":
            group = "beside"
            reason = (
                "It says how words of the contract are to be read"
                if i.rule == "read_as"
                else "A term of the amendment itself, which changes no clause"
            )
        where = (i.target, i.term)
        if where not in self.found:
            self.found[where] = self.result.find(*where) if any(where) else None
        return OpenPoint(
            number=number,
            group=group,
            amendment=p.doc,
            effective=self.effective(p.doc, p),
            instruction=self.quote(p.doc, *i.range),
            reason=reason,
            clause=i.target,
            term=i.term,
            at=None if group == "other_document" else self.found[where],
        )


# ----------------------------------------------------------------- reading files


def _open(source: Source, name: str) -> tuple[Source, str, Marks]:
    """Open a file, take out the words that are struck out, and return where they were."""
    if isinstance(source, Path):
        document = open_document(source)
        name = source.name
    elif isinstance(source, Document):
        document = source
        name = source.source_id or name
    else:
        return source, name, Marks()
    clean, marks = without_struck(document)
    return clean, name, marks


def _read(source: Source, name: str, locale: str) -> Facts:
    if isinstance(source, Facts):
        return source
    document = source if isinstance(source, Document) else Document(str(source))
    return facts_from_result(extract(document, locale=locale, kinds=list(KINDS)), doc=name)


def read_history(
    contract: Source,
    amendments: Sequence[Source],
    *,
    dates: Mapping[str, datetime.date | str] | None = None,
    locale: str = "en",
    read: Callable[[Source, str], Facts] | None = None,
) -> History:
    """Read a contract and its amendments, oldest amendment first.

    A ``str`` is the text itself and a ``Path`` is a text, Word, PDF or HTML file. Texts are
    named "contract", "amendment 1" and so on, files by their name. ``dates`` gives the
    date an amendment takes effect, by that name, and goes before the date found in it.
    """
    reader = read or (lambda source, name: _read(source, name, locale))
    opened, name, struck = _open(contract, "contract")
    base = reader(opened, name)
    taken = {base.doc}
    pairs: list[tuple[Facts, Amendment]] = []
    given = {k: _day(v).isoformat() for k, v in (dates or {}).items()}
    names: list[str] = []
    for n, source in enumerate(amendments, 1):
        opened, name, marks = _open(source, f"amendment {n}")
        facts = reader(opened, name)
        if facts.doc in taken:
            suffix = n
            while f"{facts.doc} ({suffix})" in taken:
                suffix += 1
            facts = dataclasses.replace(facts, doc=f"{facts.doc} ({suffix})")
        taken.add(facts.doc)
        names.append(facts.doc)
        parts = read_amendments(facts.text, marks)
        if facts.doc in given:
            day = given[facts.doc]
            parts = tuple(dataclasses.replace(p, effective_date=day) for p in parts)
        pairs += [(facts, p) for p in parts]
    unknown = set(given) - set(names)
    if unknown:
        raise ValueError(f"no amendment is named {sorted(unknown)[0]!r}; there are {names}")
    warnings = _warnings(base, pairs, set(given))
    if struck.struck:
        warnings.append(
            f"{base.doc} has words that are struck out. They are left out as if they were deleted."
        )
    return History(base, tuple(pairs), tuple(warnings))


def _day(value: datetime.date | str) -> datetime.date:
    if isinstance(value, datetime.datetime):
        return value.date()
    return value if isinstance(value, datetime.date) else datetime.date.fromisoformat(value)


_NUMBERS = {
    word: n
    for n, words in enumerate(
        (
            "first one i",
            "second two ii",
            "third three iii",
            "fourth four iv",
            "fifth five v",
            "sixth six vi",
            "seventh seven vii",
            "eighth eight viii",
            "ninth nine ix",
            "tenth ten x",
            "eleventh eleven xi",
            "twelfth twelve xii",
        ),
        1,
    )
    for word in words.split()
}
_ORDINAL = re.compile(
    r"\b(?P<word>first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth"
    r"|\d{1,2}(?=(?:st|nd|rd|th)\b))\w{0,2}\s+(?:amendment|addendum|variation|supplemental)\b"
    r"|\b(?:amendment|addendum|variation)\s+(?:no\.?|number|#)?\s*(?P<number>\d{1,2}|[ivx]{1,4}|one"
    r"|two|three|four|five|six|seven|eight|nine|ten)\b",
    re.IGNORECASE,
)
_ON_CONDITIONS = re.compile(
    r"\b(?:this|the)\s+(?:\w+\s+){0,3}(?:amendment|agreement|addendum|letter)\s+(?:shall|will)\s+"
    r"(?:not\s+)?(?:be(?:come)?|take)\s+(?:effective|effect)\b[^.;:]{0,160}?"
    r"\b(?:upon|when|until|conditions?|satisf\w+|receipt|received)\b",
    re.IGNORECASE,
)
_HEAD = 700
_OPENING = 5000


def _ranges(numbers: Sequence[int]) -> str:
    """Write 1, 2, 3 and 5 as "1 to 3 or 5"."""
    runs: list[list[int]] = []
    for n in numbers:
        if runs and runs[-1][-1] == n - 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    said = [str(r[0]) if len(r) == 1 else f"{r[0]} to {r[-1]}" for r in runs]
    return " or ".join(said)


def _own_number(text: str) -> int | None:
    m = _ORDINAL.search(text[:_HEAD])
    if m is None:
        return None
    said = (m["word"] or m["number"]).lower()
    return int(said) if said.isdigit() else _NUMBERS.get(said)


def _warnings(base: Facts, pairs: Sequence[tuple[Facts, Amendment]], dated: set[str]) -> list[str]:
    """Say what may be missing or wrong in the set of documents."""
    out: list[str] = []
    numbers: dict[int, str] = {}
    for facts, a in pairs:
        number = _own_number(facts.text[slice(*a.range)])
        if number is not None:
            numbers.setdefault(number, facts.doc)
    if numbers:
        top = max(numbers)
        missing = [n for n in range(1, top) if n not in numbers]
        if missing:
            out.append(
                f"{numbers[top]} calls itself number {top}, but there is no amendment number "
                f"{_ranges(missing)} here. Its changes would be missing below."
            )
    seen: set[str] = set()
    known = set(dates_in(base.text[:_OPENING]))
    for facts, a in pairs:
        name = facts.doc
        if a.base_date and known and a.base_date not in known and a.base_date != base.date:
            out.append(
                f"{name} says that it changes a contract dated {a.base_date}, and {base.doc} does "
                "not start with that date. Check that they belong together."
            )
        said = facts.text[slice(*a.range)]
        date = a.effective_date or facts.date
        if not date:
            out.append(
                f"No date was found on which {name} takes effect, so it is left out on any date."
            )
        elif name not in dated and _ON_CONDITIONS.search(said):
            out.append(
                f"{name} takes effect when its conditions are met. The date used here, {date}, "
                "is the one it gives for itself, so check when that happened."
            )
        if not a.instructions and name not in seen:
            out.append(f"No instruction to change the contract was found in {name}.")
        seen.add(name)
    return list(dict.fromkeys(out))


def spans_by_document(version: Version, start: int, end: int) -> list[tuple[int, int, str | None]]:
    """Cut a range of the text into runs that come from one document each."""
    segments = version.consolidated.segments
    starts = [s.start for s in segments]
    out: list[tuple[int, int, str | None]] = []
    for s in segments[max(0, bisect_right(starts, start) - 1) :]:
        if s.start >= end:
            break
        low, high = max(start, s.start), min(end, s.end)
        if low < high:
            out.append((low, high, s.doc))
    return out
