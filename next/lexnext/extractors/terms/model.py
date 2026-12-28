# SPDX-License-Identifier: MIT
"""Result types.

Every position is a half-open range of Python string indexes into the text that
was analysed, so ``text[x.start:x.end]`` is always the thing itself. Records
point at each other by ``id``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

type Range = tuple[int, int]

type ClauseKind = Literal["article", "clause", "attachment", "part", "recital"]
type DefinitionKind = Literal["means", "includes", "inline", "pointer", "row"]
type ReferenceScope = Literal["internal", "external", "unknown"]
type ReferenceStatus = Literal[
    "resolved", "partial", "listed", "missing", "ambiguous", "external", "blank"
]
type ReferenceRelation = Literal[
    "refers_to", "subject_to", "notwithstanding", "breach_of", "defined_in"
]
type FindingKind = Literal[
    "undefined_term",
    "unused_term",
    "duplicate_definition",
    "misplaced_definition",
    "circular_definition",
    "used_outside_scope",
    "broken_reference",
    "blank_reference",
    "wrong_self_reference",
    "reference_title_mismatch",
    "missing_attachment",
    "unreferenced_attachment",
    "duplicate_number",
]
type Severity = Literal["error", "warning", "info"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Clause:
    """A numbered provision or an attachment. The range covers its sub-clauses."""

    id: str
    kind: ClauseKind
    label: str  # as printed: "(b)", "5.1", "ARTICLE IV", "Schedule 2"
    full: str  # as cited from the top of its container: "5.1(b)"
    start: int
    end: int
    label_end: int  # where the label stops and the text begins
    parent: str | None = None
    number: tuple[int, ...] = ()  # (5, 1) for "5.1", "5.01" and "Section 5.1"
    marks: tuple[str, ...] = ()  # ("b", "ii") for the bracketed part of "5.1(b)(ii)"
    heading: Range | None = None
    confidence: float = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Definition:
    """One place where a term is given its meaning. The range is the term itself."""

    id: str
    term: str
    start: int
    end: int
    kind: DefinitionKind
    body: Range  # the whole defining passage
    clause: str | None = None  # the clause that contains it
    scope: str | None = None  # the clause it is limited to; None means the whole document
    aliases: tuple[str, ...] = ()  # ids of other terms defined by the same passage
    source: str | None = None  # id of the Reference that a pointer definition relies on
    instrument: str = ""  # the other document that gives the meaning, "Facility Agreement"
    rule: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class Import:
    """A sentence that takes the meaning of every term not defined here from another document."""

    id: str
    start: int
    end: int
    instrument: str  # the other document, by the name used here
    clause: str | None = None
    within: str | None = None  # the schedule or exhibit it speaks for; None means the contract


@dataclass(frozen=True, slots=True, kw_only=True)
class Use:
    """One use of a defined term, linked to the definition that governs it."""

    id: str
    start: int
    end: int
    definition: str
    clause: str | None = None
    embedded: bool = False  # part of a longer capitalised phrase that is not itself defined


@dataclass(frozen=True, slots=True, kw_only=True)
class Reference:
    """One cited provision. "Sections 2 and 3" gives two records."""

    id: str
    start: int
    end: int
    mention: Range  # the whole phrase, such as "Sections 2 and 3 of Schedule 1"
    keyword: str  # "section", "clause", "schedule" and so on, always singular
    label: str  # the full label cited, such as "5.1(b)"
    scope: ReferenceScope
    status: ReferenceStatus
    targets: tuple[str, ...] = ()  # Clause ids; more than one for a span such as "3 to 7"
    target_definition: str | None = None  # for "clause (i) of the definition of X"
    within: str | None = (
        None  # id of the reference to its container: "Schedule 2" in "paragraph 3 of Schedule 2"
    )
    clause: str | None = None  # the clause that contains the reference
    relation: ReferenceRelation = "refers_to"
    this: bool = False  # written "this Section ..."
    title: Range | None = None  # the "(Termination)" in "clause 23 (Termination)"
    instrument: str = ""  # the other document, when the scope is external
    confidence: float = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """A possible drafting fault, for a person to check."""

    id: str
    kind: FindingKind
    severity: Severity
    start: int
    end: int
    message: str
    related: tuple[Range, ...] = ()
    subject: str = ""  # the term or label the finding is about
    likely: bool = False  # well supported by the text; the rest are only possible


type _Record = Clause | Definition | Use | Reference | Finding | Import


class _Lookups:
    """Keep lazy indexes out of the result fields, comparisons and saved data."""

    __slots__ = ("_by_id", "_by_term")
    _by_id: dict[str, _Record]
    _by_term: dict[str, tuple[Use, ...]]


@dataclass(frozen=True, slots=True, kw_only=True)
class Analysis(_Lookups):
    """Everything found in one document."""

    text: str = field(repr=False)
    clauses: tuple[Clause, ...] = ()
    definitions: tuple[Definition, ...] = ()
    uses: tuple[Use, ...] = ()
    references: tuple[Reference, ...] = ()
    findings: tuple[Finding, ...] = ()
    imports: tuple[Import, ...] = ()

    def get(self, id_: str) -> _Record:
        """Return the record with this id, or raise ``KeyError``."""
        if not hasattr(self, "_by_id"):
            records: dict[str, _Record] = {}
            for item in self:
                records.setdefault(item.id, item)
            object.__setattr__(self, "_by_id", records)
        return self._by_id[id_]

    def __iter__(self) -> Iterator[_Record]:
        yield from self.clauses
        yield from self.definitions
        yield from self.uses
        yield from self.references
        yield from self.findings
        yield from self.imports

    @property
    def likely_findings(self) -> tuple[Finding, ...]:
        """The well-supported findings, which are the ones to show first."""
        return tuple(f for f in self.findings if f.likely)

    def uses_of(self, term: str) -> tuple[Use, ...]:
        """Every use linked to any definition of ``term``."""
        if not hasattr(self, "_by_term"):
            names = {d.id: d.term for d in self.definitions}
            groups: dict[str, list[Use]] = {}
            for use in self.uses:
                name = names.get(use.definition)
                if name is not None:
                    groups.setdefault(name, []).append(use)
            object.__setattr__(self, "_by_term", {k: tuple(v) for k, v in groups.items()})
        return self._by_term.get(term, ())

    def to_dict(self) -> dict[str, Any]:
        """Plain data ready for JSON. The document text is not included."""
        names = ("clauses", "definitions", "uses", "references", "findings", "imports")
        return {
            "schema": "terms/1",
            "offset_unit": "codepoint",
            "length": len(self.text),
            **{name: [dataclasses.asdict(x) for x in getattr(self, name)] for name in names},
        }
