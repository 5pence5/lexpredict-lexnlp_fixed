# SPDX-License-Identifier: MIT
"""What the graph needs from each extractor.

``Facts`` is the whole input for one document. Every record carries half-open
code point offsets into ``Facts.text`` as ``(start, end)`` pairs, an ``id``
unique within the document, and a confidence from 0 to 1. Records never point
at each other by anything but id or overlapping offsets, so an extractor can be
written, run and tested without the others.

Anything an extractor does not know stays ``None`` or empty. The graph keeps
"not known" visible in its answers and does not fill it with a guess.
"""

from __future__ import annotations

import dataclasses
import json
from bisect import bisect_left
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

type Range = tuple[int, int]

type NormKind = Literal["obligation", "prohibition", "permission", "right", "exemption"]
type Unit = Literal["hour", "day", "business_day", "week", "month", "year"]
type Relation = Literal[
    "within", "before", "after", "by", "on", "not_before", "at_least_before", "during"
]
type AmountKind = Literal["fixed", "percent", "rate", "cap", "floor", "formula"]
type RefRelation = Literal["refers_to", "subject_to", "notwithstanding", "breach_of"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Fact:
    """What every record has: an id, a position and a confidence."""

    id: str
    start: int
    end: int
    confidence: float = 1.0
    rule: str = ""

    @property
    def range(self) -> Range:
        """Return the position as a pair."""
        return (self.start, self.end)


@dataclass(frozen=True, slots=True, kw_only=True)
class Clause(Fact):
    """A numbered or titled unit. The range covers its sub-clauses too."""

    label: str  # full label as cited, such as "5.1(b)" or "Schedule 2"
    heading: str = ""
    parent: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Party(Fact):
    """One party. The range is where the contract introduces it."""

    name: str
    aliases: tuple[str, ...] = ()  # role names such as "Supplier"
    mentions: tuple[Range, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class Term(Fact):
    """A defined term. The range covers the defining text, meaning included."""

    term: str
    uses: tuple[Range, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class Reference(Fact):
    """A cross-reference. ``targets`` holds clause ids, empty if unresolved."""

    targets: tuple[str, ...] = ()
    relation: RefRelation = "refers_to"


@dataclass(frozen=True, slots=True, kw_only=True)
class Norm(Fact):
    """One obligation, prohibition, permission, right or exemption."""

    kind: NormKind
    bearer: Range | None = None
    counterparties: tuple[Range, ...] = ()
    action: Range | None = None
    conditions: tuple[Range, ...] = ()
    exceptions: tuple[Range, ...] = ()
    timing: tuple[Range, ...] = ()
    falls_on: tuple[str, ...] = ()
    """The parties who must, may or need not act, if a model worked them out. Holds party ids."""
    owed_to: tuple[str, ...] = ()
    """The parties on the other side, worked out in the same way."""


def joined_actions(norms: tuple[Norm, ...]) -> dict[str, Range]:
    """Find the local words of separate promises that quote the same opening.

    A later promise may quote every earlier one to include the subject. Keep
    each verb through its own deadline, stopping at the next verb even when
    both records quote the full sentence. Overlapping actions, such as two
    readings of "may, but need not, pay", are not separate promises.
    """
    groups: dict[int, list[Norm]] = {}
    for n in norms:
        if n.action and n.start <= n.action[0] < n.action[1] <= n.end:
            groups.setdefault(n.start, []).append(n)
    local = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        starts = sorted({n.action[0] for n in group if n.action})
        first_end = min(n.action[1] for n in group if n.action)
        for n in group:
            if n.action is None:
                continue
            start, end = n.action
            # Flattened lists can put a complete earlier action and a fresh
            # subject in the same bearer span. Prefer the verb's own words
            # only, as the trailing text can introduce the next item.
            if n.bearer and n.bearer[0] <= starts[0] and first_end < n.bearer[1] <= start:
                local[n.id] = n.action
                continue
            after = bisect_left(starts, end)
            if first_end <= start or after < len(starts):
                local[n.id] = (start, min(n.end, starts[after]) if after < len(starts) else n.end)
    return local


@dataclass(frozen=True, slots=True, kw_only=True)
class Deadline(Fact):
    """A time limit: a length of time, a calendar date, or both."""

    relation: Relation
    value: float | None = None
    unit: Unit | None = None
    trigger: Range | None = None  # the event the time runs from or to
    date: str | None = None  # the written ISO date, interpreted with relation
    caution: str | None = None  # e.g. the words and figures give different counts
    minimum: float | None = None
    """For a window, the shorter distance in the same unit as the longer one in value."""
    lower_open: bool = False
    upper_open: bool = False
    """Whether the shorter or longer distance is excluded."""
    clear_days: bool = False
    """A required gap omits both endpoint days."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Amount(Fact):
    """Money, a percentage, or a rate. Numbers are decimal strings, never floats."""

    kind: AmountKind
    value: str | None = None  # "250000", or "1.5" for 1.5%
    currency: str | None = None  # ISO 4217
    per: Unit | None = None  # "1% per day" has per="day"
    base: Range | None = None  # what a percentage is of
    cap: str | None = None  # the most a rate can reach
    cap_unit: Literal["percent", "currency"] | None = None
    cap_currency: str | None = None  # the cap may name a different currency
    cap_base: Range | None = None  # what the cap percentage is of
    caution: str | None = None  # a reason to read the wording before using the figure


_TYPES: dict[str, type[Fact]] = {
    "clauses": Clause,
    "parties": Party,
    "terms": Term,
    "references": Reference,
    "norms": Norm,
    "deadlines": Deadline,
    "amounts": Amount,
}
_RANGE_FIELDS = {"bearer", "action", "trigger", "base", "cap_base"}
_RANGE_LIST_FIELDS = {"mentions", "uses", "counterparties", "conditions", "exceptions", "timing"}


@dataclass(frozen=True, slots=True, kw_only=True)
class Facts:
    """Everything known about one document, ready to be linked."""

    doc: str
    text: str
    title: str = ""
    date: str | None = None  # ISO 8601 date the document takes effect
    clauses: tuple[Clause, ...] = ()
    parties: tuple[Party, ...] = ()
    terms: tuple[Term, ...] = ()
    references: tuple[Reference, ...] = ()
    norms: tuple[Norm, ...] = ()
    deadlines: tuple[Deadline, ...] = ()
    amounts: tuple[Amount, ...] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)

    def all(self) -> Iterator[Fact]:
        """Yield every record, clauses first."""
        for name in _TYPES:
            yield from getattr(self, name)

    def check(self) -> None:
        """Raise ``ValueError`` on the first record the graph could not trust."""
        seen: set[str] = set()
        clause_ids = {c.id for c in self.clauses}
        for fact in self.all():
            where = f"{type(fact).__name__} {fact.id!r}"
            if fact.id in seen:
                raise ValueError(f"{where}: id is used twice")
            seen.add(fact.id)
            if not 0.0 <= fact.confidence <= 1.0:
                raise ValueError(f"{where}: confidence {fact.confidence} is not between 0 and 1")
            for start, end in ranges_of(fact):
                if not 0 <= start < end <= len(self.text):
                    raise ValueError(f"{where}: range {start}:{end} is not inside the text")
            if isinstance(fact, Reference) and not clause_ids.issuperset(fact.targets):
                raise ValueError(f"{where}: points at a clause that does not exist")
            if (
                isinstance(fact, Clause)
                and fact.parent is not None
                and fact.parent not in clause_ids
            ):
                raise ValueError(f"{where}: parent {fact.parent!r} does not exist")
        parents = {c.id: c.parent for c in self.clauses}
        checked: set[str] = set()
        for clause_id, parent in parents.items():
            if clause_id in checked:
                continue
            path = {clause_id}
            step = parent
            while step is not None and step not in checked:
                if step in path:
                    raise ValueError(f"Clause {clause_id!r}: is its own ancestor")
                path.add(step)
                step = parents[step]
            checked.update(path)

    def to_dict(self) -> dict[str, Any]:
        """Return plain data that JSON can hold."""
        data = dataclasses.asdict(self)
        data["metadata"] = dict(self.metadata)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Facts:
        """Build from plain data, checking it."""
        values = dict(data)
        values["metadata"] = dict(values.get("metadata", {}))
        for name, kind in _TYPES.items():
            values[name] = tuple(kind(**_tupled(raw)) for raw in values.get(name, ()))
        facts = cls(**values)
        facts.check()
        return facts

    def to_json(self, **kwargs: Any) -> str:
        """Return the JSON text."""
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)

    @classmethod
    def from_json(cls, text: str) -> Facts:
        """Build from JSON text."""
        return cls.from_dict(json.loads(text))


def _tupled(raw: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for key, value in raw.items():
        if key in _RANGE_FIELDS and value is not None:
            out[key] = tuple(value)
        elif key in _RANGE_LIST_FIELDS:
            out[key] = tuple(tuple(item) for item in value)
        elif isinstance(value, list):
            out[key] = tuple(value)
    return out


def ranges_of(fact: Fact) -> Iterator[Range]:
    """Every range a record holds, its own first."""
    yield fact.range
    for item in dataclasses.fields(fact):
        value = getattr(fact, item.name)
        if item.name in _RANGE_FIELDS and value is not None:
            yield value
        elif item.name in _RANGE_LIST_FIELDS:
            yield from value
