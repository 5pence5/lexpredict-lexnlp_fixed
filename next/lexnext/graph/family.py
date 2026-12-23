# SPDX-License-Identifier: MIT
"""A contract with its amendments: one graph of what is in force on a date."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .amend_apply import Change, Consolidated, Origin, Problem, carry_facts, consolidate
from .amend_read import Amendment, read_amendments
from .build import build_graph
from .facts import Clause, Facts
from .model import ContractGraph, Edge, Node, Span
from .query import Match, Quote, describe


@dataclass(frozen=True, slots=True)
class Effect:
    """One applied change, with the duties of the clause before and after it."""

    change: Change
    before: tuple[Match, ...]
    after: tuple[Match, ...]


@dataclass(frozen=True, slots=True)
class ContractFamily:
    """The contract as amended.

    ``graph`` is over the consolidated text. ``source`` traces any quote from it
    back to the document that really says it.
    """

    graph: ContractGraph
    original: ContractGraph
    consolidated: Consolidated

    @property
    def problems(self) -> tuple[Problem, ...]:
        """Instructions that were not applied. Read these before relying on an answer."""
        return self.consolidated.problems

    def source(self, quote: Quote) -> list[Origin]:
        """Where the words of a quote were written: (document id, start, end)."""
        if quote.span.doc != self.consolidated.doc:
            return [(quote.span.doc, quote.span.start, quote.span.end)]
        return self.consolidated.origin(quote.span.start, quote.span.end)

    def effects(self) -> list[Effect]:
        """Return what each applied change did to the duties of the clause it touched."""
        return [
            Effect(
                change,
                _duties_of(self.original, change.clause),
                _duties_of(self.graph, change.clause),
            )
            for change in self.consolidated.changes
        ]


def _duties_of(graph: ContractGraph, clause_id: str | None) -> tuple[Match, ...]:
    if clause_id is None or clause_id not in graph:
        return ()
    found, clauses = [], [clause_id]
    for clause in clauses:
        for node in graph.targets(clause, "contains"):
            if node.kind == "clause":
                clauses.append(node.id)
            elif node.kind == "duty":
                found.append(node)
    found.sort(key=lambda n: n.spans[0].start)
    return tuple(describe(graph, n.id) for n in found)


def build_family(
    base: Facts,
    amendments: Sequence[Facts],
    *,
    as_of: datetime.date | None = None,
    read: Callable[[str], Facts] | None = None,
) -> ContractFamily:
    """Apply the amendments in force on ``as_of`` and link the result.

    With ``read``, a function from text to facts, the consolidated text is read
    afresh. Without it, facts are carried over from the documents they were
    found in, and a fact whose words were partly changed is left out.
    """
    pairs: list[tuple[Facts, Amendment]] = [
        (a, part) for a in amendments for part in read_amendments(a.text)
    ]
    merged = consolidate(base, pairs, as_of)
    facts = carry_facts(base, pairs, merged)
    if read is not None:
        fresh = read(merged.text)
        facts = _with_known_clauses(fresh, facts)
    graph = build_graph(facts)
    _add_amendments(graph, facts, pairs, merged)
    return ContractFamily(graph, build_graph(base), merged)


def _with_known_clauses(fresh: Facts, carried: Facts) -> Facts:
    """Give freshly read clauses the ids they had before, so that changes still find them."""
    known: dict[str, list[str]] = {}
    for clause, label in zip(carried.clauses, _full_labels(carried), strict=True):
        known.setdefault(label, []).append(clause.id)
    taken = {f.id for f in fresh.all()} | {f.id for f in carried.all()}
    ids: dict[str, str] = {}
    for clause, label in zip(fresh.clauses, _full_labels(fresh), strict=True):
        same = known.get(label)
        if same:
            ids[clause.id] = same.pop(0)
            continue
        name = clause.id  # a new clause must not get the id of another one
        while name in taken:
            name = f"new:{name}"
        taken.add(name)
        ids[clause.id] = name
    others = {f.id for f in fresh.all()} - set(ids)
    renamed = {x: f"fact:{x}" for x in others & set(ids.values())}
    data = fresh.to_dict()
    for kind, items in data.items():
        if kind == "clauses" or not isinstance(items, list):
            continue
        for raw in items:
            raw["id"] = renamed.get(raw["id"], raw["id"])
    for raw in data["clauses"]:
        raw["id"] = ids[raw["id"]]
        raw["parent"] = ids.get(raw["parent"], raw["parent"])
    for raw in data["references"]:
        raw["targets"] = [ids.get(t, t) for t in raw["targets"]]
    data["doc"], data["title"] = carried.doc, carried.title
    data["date"], data["metadata"] = carried.date, dict(carried.metadata)
    return Facts.from_dict(data)


def _full_labels(facts: Facts) -> list[str]:
    """Give each clause its label with those of the clauses around it."""
    clauses = {c.id: c for c in facts.clauses}
    out: list[str] = []
    for clause in facts.clauses:
        parts: list[str] = []
        step: Clause | None = clause
        while step is not None and len(parts) < _DEEPEST:
            parts.append("".join(step.label.lower().split()))
            step = clauses.get(step.parent) if step.parent else None
        out.append(" > ".join(reversed(parts)))
    return out


_DEEPEST = 20


def _add_amendments(
    graph: ContractGraph,
    facts: Facts,
    pairs: Sequence[tuple[Facts, Amendment]],
    merged: Consolidated,
) -> None:
    contract = f"doc:{facts.doc}"
    seen: set[str] = set()
    dates: dict[str, set[str | None]] = {}
    for doc, amendment in pairs:
        dates.setdefault(doc.doc, set()).add(amendment.effective_date or doc.date)
    for doc, amendment in pairs:
        if doc.doc in seen:
            continue
        seen.add(doc.doc)
        graph.add_document(doc.doc, doc.text)
        node_id = f"doc:{doc.doc}"
        effective = amendment.effective_date or doc.date
        # A file with several amendments has no one date.
        attrs = {"effective": effective} if effective and len(dates[doc.doc]) == 1 else {}
        graph.add_node(Node(node_id, "document", doc.title or doc.doc, attrs=attrs))
        where = amendment.base_range
        named = (Span(doc.doc, *where),) if where else ()
        applied = any(c.doc == doc.doc for c in merged.changes)
        graph.add_edge(
            Edge(node_id, contract, "amends", "names_contract", named, attrs={"applied": applied})
        )
    outcomes: list[tuple[Change | Problem, bool]] = [
        *((c, True) for c in merged.changes),
        *((p, False) for p in merged.problems),
    ]
    for number, (item, applied) in enumerate(outcomes, 1):
        said = item.instruction
        node_id = f"change-{number}"
        span = Span(item.doc, *said.range)
        details: dict[str, object] = {"op": said.op, "applied": applied}
        if said.target:
            details["target"] = said.target
        if isinstance(item, Problem):
            details["reason"] = item.reason
        graph.add_node(
            Node(node_id, "change", graph.quote(span), (span,), said.confidence, details)
        )
        graph.add_edge(Edge(f"doc:{item.doc}", node_id, "makes", "read", (span,)))
        if isinstance(item, Change) and item.clause and item.clause in graph:
            graph.add_edge(Edge(node_id, item.clause, "changes", "applied", (span,)))
