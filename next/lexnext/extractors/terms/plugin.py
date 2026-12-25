# SPDX-License-Identifier: MIT
"""The engine's view of :func:`~.analysis.analyze`: clauses, terms, references and faults."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from lexnext import (
    Candidate,
    Context,
    ExtractorSpec,
    Link,
    Part,
    Registry,
    Span,
    TextValue,
    TextView,
)
from lexnext.core.plugins import LazyResource
from lexnext.models import read_manifest

from .analysis import analyze
from .model import Analysis, Clause, Definition, Finding, Range, Reference, Use
from .reader import OnnxReader, Reader

CLAUSE = "clause.numbered"
DEFINITION = "term.definition"
USE = "term.use"
REFERENCE = "reference.clause"
FINDING = "finding.drafting"

PART_OF = "clause.part_of"
REFERS_TO = "term.refers_to"
POINTS_TO = "reference.points_to"


@dataclass(frozen=True, slots=True)
class ClauseValue:
    """A numbered clause or an attachment."""

    label: str
    """As cited from the top of its container, such as ``5.1(b)`` or ``Schedule 2``."""
    form: str
    """``article``, ``clause``, ``part`` or ``attachment``."""
    number: tuple[int, ...] = ()
    marks: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClauseReferenceValue:
    """A reference to a clause of the same contract."""

    keyword: str
    """``section``, ``clause``, ``schedule`` and so on, in the singular."""
    label: str
    status: str
    """``resolved``, ``partial``, ``listed``, ``missing``, ``blank`` or ``ambiguous``."""
    relation: str
    """How the sentence uses it: ``refers_to``, ``subject_to``, ``notwithstanding``, ``breach_of``
    or ``defined_in``."""


@dataclass(frozen=True, slots=True)
class DraftingFault:
    """A possible drafting fault, for a person to check."""

    fault: str
    severity: str
    message: str
    subject: str = ""
    likely: bool = False  # show these first; the rest are only possible


class TermsExtractor:
    """Finds and links clauses, defined terms and references, and flags drafting faults.

    Everything comes from one pass, because each part needs the others: a
    reference needs the clauses, and a definition may hold only in its clause.

    By default this uses the rules alone. Give it the folder of the trained
    model, or anything with a ``read`` method, to use both together. The version then
    ends in the first eight signs of the model's fingerprint.
    """

    spec = ExtractorSpec(
        id="terms.contract",
        version="1.1.0",
        kinds=frozenset({CLAUSE, DEFINITION, USE, REFERENCE, FINDING}),
        locales=frozenset({"en"}),
        relations=frozenset({PART_OF, REFERS_TO, POINTS_TO}),
        nested=True,
    )

    def __init__(self, reader: Reader | str | Path | None = None) -> None:
        self._reader: LazyResource[Reader] | None = None
        if reader is None:
            return
        version = self.spec.version
        if isinstance(reader, (str, Path)):
            # Confidence tables go by version, and each model needs its own.
            fingerprint = read_manifest(reader).fingerprint
            version += f"+{fingerprint[:8]}"
            self._reader = LazyResource(
                lambda: OnnxReader(reader, expected_fingerprint=fingerprint)
            )
        else:
            self._reader = LazyResource(lambda: reader)
        self.spec = replace(self.spec, id="terms.model", version=version)

    def load(self) -> None:
        """Load the model now, if there is one, instead of on first use."""
        if self._reader:
            self._reader.get()

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:  # noqa: ARG002
        """Analyse the document and return every record as a candidate."""
        faults = FINDING in context.wanted
        analysis = analyze(
            context.document,
            self._reader.get() if self._reader else None,
            uses=faults or USE in context.wanted,
            faults=faults,
        )
        text = context.document.text
        for c in _candidates(analysis):
            if text[c.start : c.end].strip():
                yield _trimmed(text, c)


def _candidates(analysis: Analysis) -> Iterator[Candidate]:
    yield from (_clause(c) for c in analysis.clauses)
    yield from (_definition(d) for d in analysis.definitions)
    yield from _uses(analysis)
    yield from (_reference(r) for r in analysis.references if r.scope == "internal")
    yield from _findings(analysis.findings)


def _trimmed(text: str, c: Candidate) -> Candidate:
    """Leave out white space at the ends, such as a line separator that Word put there."""

    def inner(start: int, end: int) -> Range:
        whole = text[start:end]
        first = start + len(whole) - len(whole.lstrip())
        return (first, start + len(whole.rstrip())) if first < end else (start, end)

    start, end = inner(c.start, c.end)
    parts = tuple(
        Part(p.role, *inner(p.start, p.end)) for p in c.parts if text[p.start : p.end].strip()
    )
    evidence = tuple(
        Span(*inner(e.start, e.end)) for e in c.evidence if text[e.start : e.end].strip()
    )
    if (start, end, parts, evidence) == (c.start, c.end, c.parts, c.evidence):
        return c
    return replace(c, start=start, end=end, parts=parts, evidence=evidence)


def _clause(c: Clause) -> Candidate:
    return Candidate(
        kind=CLAUSE,
        start=c.start,
        end=c.end,
        value=ClauseValue(c.full, c.kind, c.number, c.marks),
        raw_score=c.confidence,
        rule_id="outline",
        parts=(Part("heading", *c.heading),) if c.heading else (),
        key=c.id,
        links=(Link(kind=PART_OF, key=c.parent),) if c.parent else (),
    )


def _definition(d: Definition) -> Candidate:
    links = []
    if d.clause:
        links.append(Link(kind=PART_OF, key=d.clause))
    return Candidate(
        kind=DEFINITION,
        start=d.start,
        end=d.end,
        value=TextValue(" ".join(d.term.split())),
        rule_id=d.rule,
        parts=(Part("meaning", *d.body),),
        attributes={
            "form": d.kind,
            "limited": d.scope is not None,
            "source_document": d.instrument,
        },
        key=d.id,
        links=tuple(links),
    )


def _uses(analysis: Analysis) -> Iterator[Candidate]:
    terms = {d.id: " ".join(d.term.split()) for d in analysis.definitions}
    for u in analysis.uses:
        yield _use(u, terms[u.definition])


def _use(u: Use, term: str) -> Candidate:
    return Candidate(
        kind=USE,
        start=u.start,
        end=u.end,
        value=TextValue(term),
        rule_id="embedded" if u.embedded else "term",
        links=(Link(kind=REFERS_TO, key=u.definition),),
    )


def _reference(r: Reference) -> Candidate:
    targets = [Link(kind=POINTS_TO, key=t, raw_score=r.confidence) for t in r.targets]
    if r.target_definition:
        targets.append(Link(kind=POINTS_TO, key=r.target_definition, raw_score=r.confidence))
    return Candidate(
        kind=REFERENCE,
        start=r.start,
        end=r.end,
        value=ClauseReferenceValue(r.keyword, r.label, r.status, r.relation),
        raw_score=r.confidence,
        rule_id=r.status,
        parts=(Part("mention", *r.mention),),
        key=r.id,
        links=tuple(targets),
    )


def _findings(findings: Iterable[Finding]) -> Iterator[Candidate]:
    for f in findings:
        yield Candidate(
            kind=FINDING,
            start=f.start,
            end=f.end,
            value=DraftingFault(f.kind, f.severity, f.message, f.subject, f.likely),
            rule_id=f.kind,
            evidence=tuple(_span(x) for x in f.related),
        )


def _span(x: Range) -> Span:
    return Span(*x)


def register(registry: Registry, model: Reader | str | Path | None = None) -> None:
    """Add the extractor and its value types. With ``model``, it reads together with the rules."""
    registry.add_value("terms.clause", ClauseValue)
    registry.add_value("terms.reference", ClauseReferenceValue)
    registry.add_value("terms.fault", DraftingFault)
    registry.add(TermsExtractor(model))
